//! The order in which queued jobs start.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant};
use tessera_engine::turns::Asker;

use crate::stop::{Step, Steps, steps};

/// Minimum interval between idle host heap trims.
const IDLE_TRIM_COOLDOWN: Duration = Duration::from_secs(5);

/// Chooses the jobs a model starts before each step.
pub(crate) trait Intake<J> {
    /// `job` entered the queue.
    fn arrived(&mut self, job: J);
    /// Jobs to start now. `busy`: the model has work.
    fn start(&mut self, busy: bool) -> Vec<J>;
}

/// Starts every job in arrival order.
pub(crate) struct Arrival<J>(VecDeque<J>);

impl<J> Default for Arrival<J> {
    fn default() -> Self {
        Self(VecDeque::new())
    }
}

impl<J> Intake<J> for Arrival<J> {
    fn arrived(&mut self, job: J) {
        self.0.push_back(job);
    }

    fn start(&mut self, _busy: bool) -> Vec<J> {
        self.0.drain(..).collect()
    }
}

/// Wakes an idle `Feed::pull` when work or a flush arrives.
#[derive(Clone, Default)]
pub(super) struct Wake(Arc<(Mutex<bool>, Condvar)>);

impl Wake {
    /// Signals `Feed::pull` to wake up and check queues.
    pub fn notify(&self) {
        let mut pending = self.0.0.lock().unwrap_or_else(|e| e.into_inner());
        *pending = true;
        self.0.1.notify_one();
    }
}

/// Wakes a model's loop through its seat, else its feed.
#[derive(Clone)]
pub(super) enum Waker {
    Seat(Asker),
    Feed(Wake),
}

impl Waker {
    /// Work or a flush is waiting for the loop.
    pub fn asked(&self) {
        match self {
            Self::Seat(asker) => asker.asked(),
            Self::Feed(wake) => wake.notify(),
        }
    }
}

/// A job queue read through an intake policy.
pub(crate) struct Feed<J> {
    jobs: mpsc::Receiver<J>,
    intake: Box<dyn Intake<J>>,
    wake: Option<Wake>,
    pub steps: &'static Steps,
    /// The step of the last `pull`, until the next.
    step: Option<Step<'static>>,
    admit_wait: Duration,
    admit_cap: usize,
    last_trim: Option<Instant>,
}

impl<J> Feed<J> {
    pub fn new(jobs: mpsc::Receiver<J>, intake: Box<dyn Intake<J>>) -> Self {
        Self {
            jobs,
            intake,
            wake: None,
            steps: steps(),
            step: None,
            admit_wait: Duration::ZERO,
            admit_cap: 1,
            last_trim: None,
        }
    }

    pub(super) fn with_wake(
        jobs: mpsc::Receiver<J>,
        intake: Box<dyn Intake<J>>,
        wake: Wake,
    ) -> Self {
        Self {
            wake: Some(wake),
            ..Self::new(jobs, intake)
        }
    }

    /// Sets idle arrival coalescing window and slot cap.
    pub(crate) fn with_coalesce(mut self, wait: Duration, cap: usize) -> Self {
        self.admit_wait = wait;
        self.admit_cap = cap.max(1);
        self
    }

    /// Enables idle coalescing for multi-slot servers when `wait_ms > 0`.
    pub(crate) fn with_admit(self, slots: usize, wait_ms: usize) -> Self {
        match slots > 1 && wait_ms > 0 {
            true => self.with_coalesce(Duration::from_millis(wait_ms as u64), slots),
            false => self,
        }
    }

    /// Trims host heap on idle at most once per cooldown.
    fn maybe_trim_idle(&mut self) {
        let now = Instant::now();
        if self
            .last_trim
            .is_some_and(|t| now.saturating_duration_since(t) < IDLE_TRIM_COOLDOWN)
        {
            return;
        }
        self.last_trim = Some(now);
        tessera_engine::trim_heap();
    }

    /// Waits briefly from idle to batch simultaneous arrivals.
    fn coalesce(&mut self, mut jobs: Vec<J>) -> Vec<J> {
        if self.admit_wait.is_zero()
            || self.admit_cap <= 1
            || jobs.is_empty()
            || jobs.len() >= self.admit_cap
        {
            return jobs;
        }
        let deadline = Instant::now() + self.admit_wait;
        while jobs.len() < self.admit_cap {
            let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            if left.is_zero() {
                break;
            }
            match self.jobs.recv_timeout(left) {
                Ok(job) => {
                    self.intake.arrived(job);
                    for more in self.jobs.try_iter() {
                        self.intake.arrived(more);
                    }
                    jobs.extend(self.intake.start(false));
                }
                Err(mpsc::RecvTimeoutError::Timeout | mpsc::RecvTimeoutError::Disconnected) => {
                    break;
                }
            }
        }
        jobs
    }

    /// Jobs to start now. Coalesces simultaneous arrivals when idle.
    pub fn ready(&mut self, busy: bool) -> Vec<J> {
        for job in self.jobs.try_iter() {
            self.intake.arrived(job);
        }
        let jobs = self.intake.start(busy);
        if busy { jobs } else { self.coalesce(jobs) }
    }

    /// As `ready`, but waits when idle. `None`: the queue closed.
    pub fn pull(&mut self, busy: bool) -> Option<Vec<J>> {
        self.step = None;
        if self.steps.is_halted() {
            return None;
        }
        let jobs = self.wait(busy)?;
        self.step = Some(self.steps.begin()?);
        Some(jobs)
    }

    fn wait(&mut self, busy: bool) -> Option<Vec<J>> {
        let jobs = self.ready(busy);
        if busy || !jobs.is_empty() {
            return Some(jobs);
        }
        self.maybe_trim_idle();
        let Some(wake) = &self.wake else {
            let job = self.jobs.recv().ok()?;
            self.intake.arrived(job);
            return Some(self.ready(false));
        };
        let mut pending = wake.0.0.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match self.jobs.try_recv() {
                Ok(job) => {
                    *pending = false;
                    drop(pending);
                    self.intake.arrived(job);
                    return Some(self.ready(false));
                }
                Err(mpsc::TryRecvError::Disconnected) => return None,
                Err(mpsc::TryRecvError::Empty) => {}
            }
            if *pending {
                *pending = false;
                return Some(Vec::new());
            }
            pending = wake.0.1.wait(pending).unwrap_or_else(|e| e.into_inner());
        }
    }
}
