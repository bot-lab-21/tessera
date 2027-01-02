//! Step delivery to a route, with metrics and cancellation.

#[cfg(test)]
mod steps_test;

use crate::{
    CACHED_SIZE, DECODE, FINISHED_ABORTED, FINISHED_LENGTH, FINISHED_STOP, MADE_SIZE, PROMPT_SIZE,
    TPOT, TTFT,
};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};
use tessera_tasks::api::{Finish, Step};

const STEP_PENDING: u8 = 0;
const STEP_ADMITTED: u8 = 1;
const STEP_ABORTED: u8 = 2;
const STEP_DONE: u8 = 3;

fn observe_us(hist: &tessera_engine::metrics::Histogram, elapsed: Duration) {
    hist.observe(u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX));
}

pub(crate) struct StepStats {
    state: AtomicU8,
    sample: OnceLock<Sample>,
}

struct Sample {
    prompt: Duration,
    decode: Duration,
    tokens: usize,
    cached: usize,
}

impl StepStats {
    pub(crate) fn report(&self, prompt_tokens: usize) -> Option<serde_json::Value> {
        let s = self.sample.get()?;
        let fresh = prompt_tokens.saturating_sub(s.cached);
        let mut t = serde_json::json!({
            "prompt_n": fresh,
            "cache_n": s.cached,
            "predicted_n": s.tokens,
            "prompt_ms": s.prompt.as_secs_f64() * 1000.0,
        });
        if fresh > 0 && !s.prompt.is_zero() {
            t["prompt_per_second"] = (fresh as f64 / s.prompt.as_secs_f64()).into();
        }
        if s.tokens > 1 && !s.decode.is_zero() {
            t["predicted_ms"] = (s.decode.as_secs_f64() * 1000.0).into();
            t["predicted_per_second"] = ((s.tokens - 1) as f64 / s.decode.as_secs_f64()).into();
        }
        Some(t)
    }
}

/// Arms abort counting once the generator accepts the request.
pub(crate) struct StepGuard(Option<Arc<StepStats>>);

impl StepGuard {
    /// Marks the generation admitted so aborts are counted.
    pub(crate) fn admit(mut self) -> Arc<StepStats> {
        let stats = self.0.take().expect("pending step guard");
        let state = &stats.state;
        let res = state.compare_exchange(
            STEP_PENDING,
            STEP_ADMITTED,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        if res == Err(STEP_ABORTED)
            && state
                .compare_exchange(STEP_ABORTED, STEP_DONE, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            FINISHED_ABORTED.add(1);
        }
        stats
    }
}

impl Drop for StepGuard {
    fn drop(&mut self) {
        if let Some(stats) = self.0.take() {
            stats.state.store(STEP_DONE, Ordering::Release);
        }
    }
}

/// Records timing, token and finish metrics for one generation.
struct StepMeter {
    started: Instant,
    first: Option<Instant>,
    prompt: usize,
    stats: Arc<StepStats>,
}

impl StepMeter {
    fn step(&mut self, step: &Step) {
        match step {
            Step::Token { .. } | Step::Text { .. } => {
                if self.first.is_none() {
                    let now = Instant::now();
                    self.first = Some(now);
                    observe_us(&TTFT, now.saturating_duration_since(self.started));
                }
            }
            Step::Done {
                finish,
                tokens,
                cached,
                ..
            } => {
                let prev = self.stats.state.swap(STEP_DONE, Ordering::AcqRel);
                if !matches!(prev, STEP_DONE | STEP_ABORTED) {
                    let end = Instant::now();
                    let first = self.first.unwrap_or(end);
                    let decode = end.saturating_duration_since(first);
                    let _ = self.stats.sample.set(Sample {
                        prompt: first.saturating_duration_since(self.started),
                        decode,
                        tokens: *tokens,
                        cached: *cached,
                    });
                    if self.first.is_some() && *tokens > 1 {
                        let per_tok = decode.as_micros() / ((*tokens - 1) as u128);
                        TPOT.observe(u64::try_from(per_tok).unwrap_or(u64::MAX));
                        observe_us(&DECODE, decode);
                    }
                    match finish {
                        Finish::Stop => FINISHED_STOP.add(1),
                        Finish::Length => FINISHED_LENGTH.add(1),
                    }
                    PROMPT_SIZE.observe(self.prompt as u64);
                    CACHED_SIZE.observe(*cached as u64);
                    MADE_SIZE.observe(*tokens as u64);
                }
            }
            Step::Error { .. } => self.abort(),
            _ => {}
        }
    }

    fn abort(&mut self) {
        let state = &self.stats.state;
        loop {
            match state.load(Ordering::Acquire) {
                STEP_DONE | STEP_ABORTED => return,
                STEP_ADMITTED => {
                    if state
                        .compare_exchange(
                            STEP_ADMITTED,
                            STEP_DONE,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        FINISHED_ABORTED.add(1);
                        return;
                    }
                }
                STEP_PENDING => {
                    if state
                        .compare_exchange(
                            STEP_PENDING,
                            STEP_ABORTED,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        return;
                    }
                }
                _ => return,
            }
        }
    }
}

impl Drop for StepMeter {
    fn drop(&mut self) {
        self.abort();
    }
}

/// Sets its cancel flag when an SSE stream drops.
pub(crate) struct CancelGuard(pub(crate) tessera_engine::Cancel);

impl Drop for CancelGuard {
    fn drop(&mut self) {
        self.0.set();
    }
}

/// Receives the next step while `stop` stays false.
pub(crate) fn recv_step(
    steps: &std::sync::mpsc::Receiver<Step>,
    mut stop: impl FnMut() -> bool,
) -> Option<Step> {
    loop {
        if stop() {
            return None;
        }
        match steps.recv_timeout(Duration::from_millis(50)) {
            Ok(step) => return Some(step),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return None,
        }
    }
}

/// Wraps a step sink with watcher hooks and metrics.
pub(crate) fn watch_steps<F: FnMut(Step) -> bool>(
    id: &str,
    route: &'static str,
    model: &str,
    prompt: usize,
    each: F,
) -> (impl FnMut(Step) -> bool + use<F>, StepGuard) {
    let mut inner = tessera_tasks::api::watch::watched(id, route, model, prompt, each);
    let stats = Arc::new(StepStats {
        state: AtomicU8::new(STEP_PENDING),
        sample: OnceLock::new(),
    });
    let guard = StepGuard(Some(stats.clone()));
    let mut meter = StepMeter {
        started: Instant::now(),
        first: None,
        prompt,
        stats,
    };
    let sink = move |step: Step| {
        meter.step(&step);
        let keep = inner(step);
        if !keep {
            meter.abort();
        }
        keep
    };
    (sink, guard)
}
