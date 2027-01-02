//! Copies between the host and a card.

use crate::axcl::{AxclDriver, CPtr, Ptr, lock};
use crate::axcl_stage::STAGE_MAX;
use std::sync::atomic::Ordering;

const MEMCPY_H2D: u32 = 1;
const MEMCPY_D2H: u32 = 2;
const MEMCPY_D2D: u32 = 3;

impl AxclDriver {
    pub fn upload(&self, ptr: u64, b: &[u8]) -> Result<(), String> {
        self.fault.check()?;
        if b.is_empty() {
            return Ok(());
        }
        self.resolve_span(ptr, b.len())?;
        if b.len() <= STAGE_MAX
            && self.ctx.api.malloc_host.is_some()
            && self.ctx.api.free_host.is_some()
        {
            loop {
                let mut stage = lock(&self.stage);
                let cur_gen = self.sync_gen.load(Ordering::Acquire);
                if stage.h2d_gen == Some(cur_gen) {
                    drop(stage);
                    self.drain(false)?;
                    continue;
                }
                self.bind()?;
                let dst = stage.ensure_h2d(self.ctx.api, b.len())?;
                unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), dst.cast(), b.len()) };
                let st = lock(&self.stream);
                let stream = st.stream.ok_or_else(|| "AXCL stream closed".to_string())?;
                let epoch = self.sync_gen.load(Ordering::Acquire);
                self.ctx.api.check(
                    unsafe {
                        (self.ctx.api.memcpy_async)(ptr as Ptr, dst, b.len(), MEMCPY_H2D, stream)
                    },
                    "axclrtMemcpyAsync(H2D)",
                )?;
                self.dirty.store(true, Ordering::Release);
                stage.h2d_gen = Some(epoch);
                return Ok(());
            }
        }
        self.drain(false)?;
        self.bind()?;
        self.ctx.api.check(
            unsafe { (self.ctx.api.memcpy)(ptr as Ptr, b.as_ptr().cast(), b.len(), MEMCPY_H2D) },
            "axclrtMemcpy(H2D)",
        )
    }

    pub fn download(&self, ptr: u64, b: &mut [u8]) -> Result<(), String> {
        self.fault.check()?;
        if b.is_empty() {
            return Ok(());
        }
        self.drain(false)?;
        self.read_now(ptr, b)
    }

    /// Reads while a kernel waits for the host.
    pub fn read_now(&self, ptr: u64, b: &mut [u8]) -> Result<(), String> {
        self.fault.check()?;
        self.resolve_span(ptr, b.len())?;
        self.bind()?;
        if b.len() <= STAGE_MAX
            && self.ctx.api.malloc_host.is_some()
            && self.ctx.api.free_host.is_some()
        {
            let mut stage = lock(&self.stage);
            let src = stage.ensure_d2h(self.ctx.api, b.len())?;
            self.ctx.api.check(
                unsafe { (self.ctx.api.memcpy)(src, ptr as CPtr, b.len(), MEMCPY_D2H) },
                "axclrtMemcpy(D2H)",
            )?;
            unsafe { std::ptr::copy_nonoverlapping(src.cast(), b.as_mut_ptr(), b.len()) };
            return Ok(());
        }
        self.ctx.api.check(
            unsafe {
                (self.ctx.api.memcpy)(b.as_mut_ptr().cast(), ptr as CPtr, b.len(), MEMCPY_D2H)
            },
            "axclrtMemcpy(D2H)",
        )
    }

    /// Writes while a kernel waits for the host.
    pub fn write_now(&self, ptr: u64, b: &[u8]) -> Result<(), String> {
        self.fault.check()?;
        self.resolve_span(ptr, b.len())?;
        self.bind()?;
        let api = self.ctx.api;
        let (at, mut stage) = (ptr as Ptr, lock(&self.stage));
        for (i, part) in b.chunks(STAGE_MAX).enumerate() {
            let src = match api.malloc_host.and(api.free_host) {
                Some(_) => {
                    let dst = stage.ensure_h2d(api, part.len())?;
                    unsafe { std::ptr::copy_nonoverlapping(part.as_ptr(), dst.cast(), part.len()) };
                    dst as CPtr
                }
                None => part.as_ptr().cast(),
            };
            let dst = at.wrapping_byte_add(i * STAGE_MAX);
            api.check(
                unsafe { (api.memcpy)(dst, src, part.len(), MEMCPY_H2D) },
                "axclrtMemcpy(H2D)",
            )?;
        }
        Ok(())
    }

    pub fn zero(&self, ptr: u64, size: usize) -> Result<(), String> {
        self.fault.check()?;
        if size == 0 {
            return Ok(());
        }
        self.bind()?;
        self.resolve_span(ptr, size)?;
        let st = lock(&self.stream);
        let stream = st.stream.ok_or_else(|| "AXCL stream closed".to_string())?;
        self.ctx.api.check(
            unsafe { (self.ctx.api.memset_async)(ptr as Ptr, 0, size, stream) },
            "axclrtMemsetAsync",
        )?;
        self.dirty.store(true, Ordering::Release);
        Ok(())
    }

    pub fn copy_d2d(&self, dst: u64, src: u64, n: usize) -> Result<(), String> {
        self.fault.check()?;
        if n == 0 || dst == src {
            return Ok(());
        }
        self.bind()?;
        self.resolve_span(dst, n)?;
        self.resolve_span(src, n)?;
        let st = lock(&self.stream);
        let stream = st.stream.ok_or_else(|| "AXCL stream closed".to_string())?;
        self.ctx.api.check(
            unsafe { (self.ctx.api.memcpy_async)(dst as Ptr, src as CPtr, n, MEMCPY_D2D, stream) },
            "axclrtMemcpyAsync(D2D)",
        )?;
        self.dirty.store(true, Ordering::Release);
        Ok(())
    }
}
