//! Pinned host staging buffers and fault latch for AXCL.

use crate::axcl::{AxclApi, Ptr, lock};
use std::ptr::null_mut;
use std::sync::Mutex;

/// Explicit fault latch for an AXCL context.
pub(crate) struct Fault(Mutex<Option<String>>);

impl Fault {
    pub(crate) fn new() -> Self {
        Self(Mutex::new(None))
    }

    pub(crate) fn is_faulted(&self) -> bool {
        lock(&self.0).is_some()
    }

    pub(crate) fn check(&self) -> Result<(), String> {
        match lock(&self.0).as_ref() {
            Some(reason) => Err(format!("AXCL context faulted: {reason}")),
            None => Ok(()),
        }
    }

    pub(crate) fn trip(&self, reason: &str) {
        let mut state = lock(&self.0);
        if state.is_none() {
            *state = Some(reason.to_string());
        }
    }
}

/// Maximum transfer size staged through pinned host buffers.
pub(crate) const STAGE_MAX: usize = 4 * 1024 * 1024;
/// Minimum pinned staging buffer capacity.
const STAGE_MIN: usize = 64 * 1024;

pub(crate) struct PinnedBuf {
    pub(crate) ptr: Ptr,
    cap: usize,
}

unsafe impl Send for PinnedBuf {}

#[derive(Default)]
pub(crate) struct HostStage {
    pub(crate) h2d: Option<PinnedBuf>,
    pub(crate) d2h: Option<PinnedBuf>,
    pub(crate) h2d_gen: Option<u64>,
}

impl HostStage {
    pub(crate) fn ensure_h2d(&mut self, api: &AxclApi, len: usize) -> Result<Ptr, String> {
        ensure_buf(api, &mut self.h2d, len)
    }

    pub(crate) fn ensure_d2h(&mut self, api: &AxclApi, len: usize) -> Result<Ptr, String> {
        ensure_buf(api, &mut self.d2h, len)
    }

    pub(crate) fn free_all(&mut self, api: &AxclApi) {
        let Some(free_host) = api.free_host else {
            return;
        };
        if let Some(b) = self.h2d.take() {
            let _ = unsafe { free_host(b.ptr) };
        }
        if let Some(b) = self.d2h.take() {
            let _ = unsafe { free_host(b.ptr) };
        }
    }
}

fn ensure_buf(api: &AxclApi, slot: &mut Option<PinnedBuf>, len: usize) -> Result<Ptr, String> {
    if let Some(buf) = slot.as_ref()
        && buf.cap >= len
    {
        return Ok(buf.ptr);
    }
    let malloc_host = api
        .malloc_host
        .ok_or_else(|| "axclrtMallocHost unavailable".to_string())?;
    let cap = len.next_power_of_two().clamp(STAGE_MIN, STAGE_MAX);
    let mut ptr: Ptr = null_mut();
    api.check(unsafe { malloc_host(&mut ptr, cap) }, "axclrtMallocHost")?;
    if ptr.is_null() {
        return Err("axclrtMallocHost returned null".to_string());
    }
    if let Some(old) = slot.replace(PinnedBuf { ptr, cap })
        && let Some(free_host) = api.free_host
    {
        let _ = unsafe { free_host(old.ptr) };
    }
    Ok(ptr)
}
