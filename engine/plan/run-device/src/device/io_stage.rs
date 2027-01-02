//! Pinned host staging for discrete GPU uploads and readbacks.

use super::{Runner, device_buf};
use crate::{Grid, pause_grid};
use tessera_gpukit::device::{Device, DeviceBuffer, OVERLAP_LANE};
use tessera_gpukit::launch::Launch;
use tessera_lower::Slot;
use tessera_mem::{Tensor, View, copy};
use tessera_run::Error;
use tessera_run::held::{Held, is_var_weight};

/// Minimum transfer size (64 KiB) staged through pinned memory.
pub(crate) const MIN_STAGE_BYTES: usize = 64 * 1024;
/// Maximum pinned host staging buffer size (128 MiB).
pub(crate) const MAX_STAGE_BYTES: usize = 128 * 1024 * 1024;
/// Parallel host staging copy threshold (4 MiB).
pub(crate) const PAR_COPY_BYTES: usize = 4 * 1024 * 1024;
/// Alignment between queued slices in the staging buffer.
const ALIGN: usize = 256;

/// Copies `src` into `dst`, parallelizing large transfers.
fn copy_staged(dst: &mut [u8], src: &[u8]) {
    if src.len() < PAR_COPY_BYTES {
        return dst.copy_from_slice(src);
    }
    let avail = std::thread::available_parallelism().map_or(1, usize::from);
    let nt = avail.min(8).min(src.len() / (PAR_COPY_BYTES / 2));
    if nt <= 1 {
        return dst.copy_from_slice(src);
    }
    let ch = src.len().div_ceil(nt).next_multiple_of(ALIGN);
    std::thread::scope(|s| {
        for (d, c) in dst.chunks_mut(ch).zip(src.chunks(ch)) {
            s.spawn(move || d.copy_from_slice(c));
        }
    });
}
/// Reusable pinned host staging buffer for discrete GPU async DMA.
pub(crate) struct IoStage<D: Device> {
    ctx: &'static D,
    pin: Option<DeviceBuffer<D>>,
    used: usize,
    max_cap: usize,
    used_overlap: bool,
    failed: bool,
}
impl<D: Device> IoStage<D> {
    pub(crate) fn new(ctx: &'static D) -> Self {
        Self {
            ctx,
            pin: None,
            used: 0,
            max_cap: MAX_STAGE_BYTES,
            used_overlap: false,
            failed: false,
        }
    }
    pub(crate) fn cap(&self) -> usize {
        self.pin.as_ref().map_or(0, |p| p.size())
    }
    pub(crate) fn has_pending(&self) -> bool {
        self.used > 0
    }
    pub(crate) fn has_pin(&self) -> bool {
        self.pin.is_some()
    }
    pub(crate) fn note_synced(&mut self) {
        (self.used, self.used_overlap) = (0, false);
    }
    pub(crate) fn note_work_synced(&mut self) {
        if !self.used_overlap {
            self.used = 0;
        }
    }
    pub(crate) fn note_active_synced(&mut self) {
        if self.ctx.active_lane() < OVERLAP_LANE {
            self.note_work_synced();
        } else {
            self.note_synced();
        }
    }
    /// Waits for any queued transfers using the staging buffer.
    pub(crate) fn drain(&mut self) -> Result<(), Error> {
        if self.used > 0 {
            if self.used_overlap {
                self.ctx.finish()?;
            } else {
                self.ctx.finish_work()?;
            }
            (self.used, self.used_overlap) = (0, false);
        }
        Ok(())
    }
    pub(crate) fn ensure(&mut self, want: usize, mut sum: Grid<'_>) -> Result<bool, Error> {
        if self.ctx.unified() || self.ctx.capturing() || self.failed {
            return Ok(false);
        }
        let m = self.max_cap;
        let need = want.clamp(MIN_STAGE_BYTES, m).next_power_of_two().min(m);
        if self.cap() >= need {
            return Ok(true);
        }
        pause_grid(&mut sum)?;
        self.drain()?;
        self.pin = None;
        let mut try_cap = need;
        while try_cap >= MIN_STAGE_BYTES {
            if let Ok(pin) = DeviceBuffer::pinned(self.ctx, try_cap) {
                self.max_cap = if try_cap < need { try_cap } else { m };
                self.pin = Some(pin);
                return Ok(true);
            }
            try_cap /= 2;
        }
        self.failed = true;
        Ok(false)
    }
    fn slice(&self, off: usize, len: usize) -> &[u8] {
        &self
            .pin
            .as_ref()
            .and_then(|p| p.mapped())
            .expect("pinned stage")[off..off + len]
    }
    fn slice_mut(&mut self, off: usize, len: usize) -> &mut [u8] {
        &mut self
            .pin
            .as_mut()
            .and_then(|p| p.mapped_mut())
            .expect("pinned stage")[off..off + len]
    }
    fn queue_bytes(&mut self, dev_ptr: u64, src: &[u8]) -> Result<(), Error> {
        let mut off = 0usize;
        while off < src.len() {
            let (rem, cap) = (src.len() - off, self.cap());
            let avail = cap.saturating_sub(self.used);
            if rem > avail && (rem <= cap || avail < MIN_STAGE_BYTES) {
                self.drain()?;
            }
            let (at, len) = (self.used, rem.min(cap - self.used));
            copy_staged(self.slice_mut(at, len), &src[off..off + len]);
            self.used = (at + len).next_multiple_of(ALIGN);
            self.used_overlap |= self.ctx.active_lane() >= OVERLAP_LANE;
            self.ctx
                .queue_upload(dev_ptr + off as u64, self.slice(at, len))?;
            off += len;
        }
        Ok(())
    }
    /// Queues a download and marks its stage range.
    fn queue_download(&mut self, dev_ptr: u64, off: usize, len: usize) -> Result<(), Error> {
        self.used = self.used.max((off + len).next_multiple_of(ALIGN));
        self.used_overlap |= self.ctx.active_lane() >= OVERLAP_LANE;
        self.ctx.queue_download(dev_ptr, self.slice_mut(off, len))?;
        Ok(())
    }
    /// Downloads plain `slots` via pinned async DMA with one sync.
    pub(crate) fn download_many(
        &mut self,
        held: &Held,
        slots: &[Slot],
        sum: Grid<'_>,
    ) -> Result<Option<Vec<Tensor>>, Error> {
        if self.ctx.unified() || self.ctx.capturing() || slots.is_empty() {
            return Ok(None);
        }
        let mut total = 0usize;
        for &s in slots {
            let f = s.form;
            if f.narrow() || f.block() != 1 || f.bytes(1) != f.dtype().bytes() {
                return Ok(None);
            }
            total += s.len * f.dtype().bytes();
        }
        if total < MIN_STAGE_BYTES {
            return Ok(None);
        }
        let mut out: Vec<_> = slots
            .iter()
            .map(|&s| Tensor::zeros(vec![s.len], s.form.dtype()))
            .collect();
        let mut sp: Vec<_> = slots
            .iter()
            .zip(&mut out)
            .map(|(&s, t)| (s, 0, t.bytes_mut()))
            .collect();
        Ok(self.download_spans(held, &mut sp, sum)?.then_some(out))
    }
    fn span_ptrs(
        &self,
        held: &Held,
        items: impl Iterator<Item = (Slot, usize, usize)>,
    ) -> Option<(Vec<u64>, usize)> {
        if self.ctx.unified() || self.ctx.capturing() {
            return None;
        }
        let (mut ptrs, mut aligned) = (Vec::new(), 0usize);
        for (slot, off, len) in items {
            let (buf, end) = (device_buf::<D>(held.get(slot)), off.checked_add(len)?);
            if buf.mapped().is_some()
                || end > held.span(slot)
                || slot.start().checked_add(end)? > buf.size()
            {
                return None;
            }
            ptrs.push(buf.device_ptr() + (slot.start() + off) as u64);
            aligned = aligned.saturating_add(len.next_multiple_of(ALIGN));
        }
        (!ptrs.is_empty()).then_some((ptrs, aligned))
    }
    /// Downloads arbitrary `(slot, byte_off, dst)` spans with batched pinned DMA.
    pub(crate) fn download_spans(
        &mut self,
        held: &Held,
        spans: &mut [(Slot, usize, &mut [u8])],
        sum: Grid<'_>,
    ) -> Result<bool, Error> {
        let it = spans.iter().map(|&(s, o, ref d)| (s, o, d.len()));
        let Some((ptrs, aligned)) = self.span_ptrs(held, it) else {
            return Ok(false);
        };
        if !self.ensure(aligned.max(MIN_STAGE_BYTES), sum)? {
            return Ok(false);
        }
        self.drain()?;
        let mut i = 0usize;
        while i < spans.len() {
            let (start, mut cursor, mut batch) = (i, 0usize, Vec::new());
            if spans[i].2.len() > self.cap() {
                let (ptr, dst, mut off) = (ptrs[i], &mut *spans[i].2, 0usize);
                while off < dst.len() {
                    let len = (dst.len() - off).min(self.cap());
                    self.queue_download(ptr + off as u64, 0, len)?;
                    self.drain()?;
                    copy_staged(&mut dst[off..off + len], self.slice(0, len));
                    off += len;
                }
                i += 1;
                continue;
            }
            while i < spans.len() {
                let (len, step) = (spans[i].2.len(), spans[i].2.len().next_multiple_of(ALIGN));
                if cursor + step > self.cap() {
                    break;
                }
                if len > 0 {
                    self.queue_download(ptrs[i], cursor, len)?;
                }
                batch.push((cursor, len));
                cursor += step;
                i += 1;
            }
            self.drain()?;
            for (k, (at, len)) in batch.into_iter().enumerate() {
                if len > 0 {
                    copy_staged(spans[start + k].2, self.slice(at, len));
                }
            }
        }
        Ok(true)
    }
    /// Uploads arbitrary `(slot, byte_off, src)` spans with batched pinned DMA.
    pub(crate) fn upload_spans(
        &mut self,
        held: &Held,
        spans: &[(Slot, usize, &[u8])],
        sum: Grid<'_>,
    ) -> Result<bool, Error> {
        let it = spans.iter().map(|&(s, o, d)| (s, o, d.len()));
        let Some((ptrs, aligned)) = self.span_ptrs(held, it) else {
            return Ok(false);
        };
        if !self.ensure(aligned.max(MIN_STAGE_BYTES), sum)? {
            return Ok(false);
        }
        for (&(_, _, src), ptr) in spans.iter().zip(ptrs) {
            self.queue_bytes(ptr, src)?;
        }
        Ok(true)
    }
}
impl<D: Device> Drop for IoStage<D> {
    fn drop(&mut self) {
        if self.pin.is_some()
            && self.used > 0
            && self.drain().is_err()
            && let Some(pin) = self.pin.take()
        {
            std::mem::forget(pin);
        }
    }
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    /// Waits on work lanes unless the active lane is overlap.
    pub(crate) fn finish_active(&self) -> Result<Option<f64>, Error> {
        if self.ctx.active_lane() < OVERLAP_LANE {
            Ok(self.ctx.finish_work()?)
        } else {
            Ok(self.ctx.finish()?)
        }
    }

    fn stage_upload(
        &mut self,
        slot: Slot,
        off: usize,
        raw: &[u8],
        sum: Grid<'_>,
    ) -> Result<bool, Error> {
        let mut io = self.io_stage.borrow_mut();
        if !io.upload_spans(&self.base.held, &[(slot, off, raw)], sum)? {
            return Ok(false);
        }
        self.base.held.mark_slot_written(slot);
        self.fence.mark(self.ctx, self.ctx.note_queued());
        Ok(true)
    }
    pub(crate) fn write_staged(
        &mut self,
        slot: Slot,
        src: View,
        mut sum: Grid<'_>,
    ) -> Result<(), Error> {
        self.check_ready()?;
        self.invalidate_slot(slot, 0, self.base.held.span(slot), &mut sum)?;
        let f = slot.form;
        if f.block() == 1 && src.dtype() == f.dtype() && f.bytes(1) == src.dtype().bytes() {
            let b = src.len() * src.dtype().bytes();
            let can = src.len() == slot.len && !self.ctx.unified() && !self.ctx.capturing();
            if can && (b >= MIN_STAGE_BYTES || (b > 0 && self.io_stage.borrow().has_pin())) {
                let raw = src.packed()?;
                if self.stage_upload(slot, 0, &raw, sum.as_deref_mut())? {
                    return Ok(());
                }
            }
            return Ok(copy(src, &mut self.base.held.view_mut(slot))?);
        }
        let (axes, dims) = slot.axes();
        let packed = f.pack_shape(&axes[..dims], &src.to_f32()?);
        if is_var_weight(f.name())
            && let Some(l) = self.base.plan.weights.iter().find(|l| l.slot == slot)
        {
            return self.upload_weight_impl(l.weight, slot, &packed, sum);
        }
        self.base.held.upload(slot, &packed)
    }
    /// Uploads raw bytes into `slot`, stream-ordered on discrete GPUs.
    pub(crate) fn write_at_staged(
        &mut self,
        slot: Slot,
        off: usize,
        bytes: &[u8],
        mut sum: Grid<'_>,
    ) -> Result<(), Error> {
        self.check_ready()?;
        let ok = off
            .checked_add(bytes.len())
            .is_some_and(|e| e <= self.base.held.span(slot));
        assert!(ok, "write_at past slot");
        if bytes.is_empty() {
            return Ok(());
        }
        self.invalidate_slot(slot, off, bytes.len(), &mut sum)?;
        if !self.ctx.unified() && !self.ctx.capturing() {
            if self.stage_upload(slot, off, bytes, sum.as_deref_mut())? {
                return Ok(());
            }
            pause_grid(&mut sum)?;
            self.io_stage.borrow_mut().drain()?;
            self.fence.sync(self.ctx)?;
        }
        self.base.held.upload_at(slot, off, bytes)
    }
    /// Zeroes a plain slot directly on device, stream-ordered when async.
    pub(crate) fn zero_slot_staged(
        &mut self,
        slot: Slot,
        mut sum: Grid<'_>,
    ) -> Result<bool, Error> {
        self.check_ready()?;
        let f = slot.form;
        if self.ctx.capturing() || f.block() != 1 || f.bytes(1) != f.dtype().bytes() {
            return Ok(false);
        }
        let bytes = slot.len * f.dtype().bytes();
        if bytes == 0 {
            return Ok(true);
        }
        let buf = device_buf::<D>(self.base.held.get(slot));
        let span = self.base.held.span(slot);
        let fit = slot
            .start()
            .checked_add(bytes)
            .is_some_and(|e| e <= buf.size());
        if !fit || bytes > span {
            return Ok(false);
        }
        let ptr = buf.device_ptr() + slot.start() as u64;
        self.invalidate_slot(slot, 0, span, &mut sum)?;
        self.ctx.queue_zero(ptr, bytes)?;
        self.base.held.mark_slot_written(slot);
        self.fence.mark(self.ctx, self.ctx.note_queued());
        Ok(true)
    }
    /// Reads a slot, draining staging on a cache miss.
    pub(crate) fn read_staged(&self, slot: Slot, sum: Grid<'_>) -> Result<Tensor, Error> {
        self.check_ready()?;
        let mut io = self.io_stage.borrow_mut();
        if let Some(mut v) = io.download_many(&self.base.held, &[slot], sum)? {
            return Ok(v.pop().expect("one output slot"));
        }
        io.drain()?;
        if !slot.form.narrow() {
            return Ok(self.base.held.view(slot).to_tensor()?);
        }
        let b = self.base.held.bytes(slot)?;
        Ok(Tensor::f32(vec![slot.len], slot.form.unpack_all(&b)))
    }
    pub(crate) fn read_many_staged(
        &self,
        slots: &[Slot],
        mut sum: Grid<'_>,
    ) -> Result<Vec<Tensor>, Error> {
        self.check_ready()?;
        let d =
            self.io_stage
                .borrow_mut()
                .download_many(&self.base.held, slots, sum.as_deref_mut())?;
        if let Some(v) = d {
            return Ok(v);
        }
        slots
            .iter()
            .map(|&s| self.read_staged(s, sum.as_deref_mut()))
            .collect()
    }
    /// Device-to-device copy with MX4 invalidation and optional grid pause.
    pub(crate) fn copy_from_impl(
        &mut self,
        dst: Slot,
        off: usize,
        src: u64,
        bytes: usize,
        mut sum: Grid<'_>,
    ) -> Result<(), Error> {
        self.check_ready()?;
        let ok = off
            .checked_add(bytes)
            .is_some_and(|e| e <= self.base.held.span(dst));
        assert!(ok, "copy_from past slot");
        let at = self.buffer(dst).device_ptr() + (dst.at(0) + off) as u64;
        self.invalidate_slot(dst, off, bytes, &mut sum)?;
        self.base.held.mark_slot_written(dst);
        self.ctx.copy_d2d(at, src, bytes)?;
        if bytes > 0 && at != src {
            self.fence.mark(self.ctx, self.ctx.note_queued());
        }
        Ok(())
    }
}
