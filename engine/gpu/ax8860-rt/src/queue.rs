//! Completion token and pending task queue for native tasks.

use crate::driver::AxNpuStreamId;
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn check(c: c_int, op: &str) -> Result<(), String> {
    (c == 0)
        .then_some(())
        .ok_or_else(|| format!("{op}: {c:#x}"))
}

/// Cache-line-aligned completion flag signaled by `libax_interpreter.so`.
#[repr(C, align(64))]
pub(crate) struct CompletionToken(pub(crate) AtomicU32, AtomicI32);

impl CompletionToken {
    pub const fn new() -> Self {
        Self(AtomicU32::new(0), AtomicI32::new(0))
    }

    pub fn complete(&self, status: i32) {
        self.1.store(status, Ordering::Relaxed);
        self.0.store(1, Ordering::Release);
    }

    /// Waits for completion. Zero `timeout_ms` disables the timeout.
    pub fn wait(&self, spin_us: u64, timeout_ms: u64) -> Result<(), String> {
        let (t0, mut n) = (Instant::now(), 0u32);
        while self.0.load(Ordering::Acquire) == 0 {
            let y = spin_us == 0
                || (spin_us < u64::MAX
                    && (n & 63) == 0
                    && t0.elapsed().as_micros() as u64 >= spin_us);
            if y {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
            n = n.wrapping_add(1);
            let lim = timeout_ms > 0 && t0.elapsed().as_millis() as u64 >= timeout_ms;
            if (n & 4095) == 0 && lim {
                return Err("AX_NPU async task timed out".into());
            }
        }
        check(self.1.load(Ordering::Relaxed), "AX_NPU task")
    }
}

impl Default for CompletionToken {
    fn default() -> Self {
        Self::new()
    }
}

/// Completion callback passed into `AX_NPU_Create_task`.
pub(crate) unsafe extern "C" fn on_task_finish(_: u32, _: u32, _: u32, st: i32, ud: *mut c_void) {
    if !ud.is_null() {
        unsafe { Arc::from_raw(ud.cast::<CompletionToken>()) }.complete(st);
    }
}

pub(crate) struct QueueInner<T> {
    pub(crate) stream: Option<AxNpuStreamId>,
    pub(crate) tasks: Vec<(T, u32, Arc<CompletionToken>)>,
    pub(crate) spin_us: u64,
    pub(crate) timeout_ms: u64,
}

pub(crate) struct PendingQueue<T> {
    pub(crate) inner: Mutex<QueueInner<T>>,
    pub(crate) pending: AtomicUsize,
    drain_fails: AtomicU64,
}

impl<T> PendingQueue<T> {
    pub(crate) fn new(stream: Option<AxNpuStreamId>, spin_us: u64, timeout_ms: u64) -> Self {
        Self {
            inner: Mutex::new(QueueInner {
                stream,
                tasks: Vec::new(),
                spin_us,
                timeout_ms,
            }),
            pending: AtomicUsize::new(0),
            drain_fails: AtomicU64::new(0),
        }
    }

    #[cfg(test)]
    pub(crate) fn push(&self, item: T, tid: u32, tok: Arc<CompletionToken>) {
        let mut q = lock(&self.inner);
        q.tasks.push((item, tid, tok));
        self.pending.fetch_add(1, Ordering::Release);
    }

    pub(crate) fn drain_failures(&self) -> u64 {
        self.drain_fails.load(Ordering::Acquire)
    }

    pub(crate) fn drain(
        &self,
        close: bool,
        cancel: impl Fn(u32),
        destroy: impl Fn(&AxNpuStreamId),
    ) -> Result<(), String> {
        if !close && self.pending.load(Ordering::Acquire) == 0 {
            return Ok(());
        }
        let mut q = lock(&self.inner);
        let (tasks, mut first) = (std::mem::take(&mut q.tasks), None);
        for (_, tid, tok) in &tasks {
            if let Err(e) = tok.wait(q.spin_us, q.timeout_ms) {
                cancel(*tid);
                first = first.or(Some(e));
            }
        }
        self.pending.store(0, Ordering::Release);
        if close && let Some(sid) = q.stream.take() {
            destroy(&sid);
        }
        if let Some(e) = first {
            self.drain_fails.fetch_add(1, Ordering::AcqRel);
            return Err(e);
        }
        Ok(())
    }
}
