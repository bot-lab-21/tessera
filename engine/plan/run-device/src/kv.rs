//! Device buffers for held state, and pinned KV page copies.

use crate::device::{Runner, device_buf};
use crate::paged::bound;
use std::sync::Arc;
use tessera_gpukit::backend::Backend;
use tessera_gpukit::device::{Device, DeviceBuffer, QueueFence};
use tessera_gpukit::launch::Launch;
use tessera_lower::Plan;
use tessera_lower::form::Load;
use tessera_mem::Buffer;
use tessera_run::held::{Held, Holds};
use tessera_run::zoned::Zoned;
use tessera_run::{Error, Run};

/// Whether `alloc_buf` runs an explicit zero pass.
pub(crate) fn should_zero_alloc(backend: Backend, _holds: Holds) -> bool {
    backend != Backend::Metal
}

/// Allocates a `zone` buffer for `holds`, zeroing when needed.
pub(crate) fn alloc_buf<D: Device>(
    ctx: &D,
    zone: u32,
    bytes: usize,
    holds: Holds,
    fence: &Arc<QueueFence>,
) -> Result<Buffer, Error> {
    let buffer = match holds {
        Holds::Weights if D::BACKEND == Backend::Metal => DeviceBuffer::weight(ctx, bytes)?,
        Holds::Weights | Holds::Control if ctx.unified() => DeviceBuffer::pinned(ctx, bytes)?,
        Holds::Kept => DeviceBuffer::kept(ctx, bytes)?,
        _ => DeviceBuffer::alloc(ctx, bytes)?,
    }
    .with_fence(Arc::clone(fence));
    if should_zero_alloc(D::BACKEND, holds) {
        buffer.zero()?;
    }
    Ok(Buffer::new(zone, Zoned(buffer)))
}
/// Default pinned host staging buffer size per rank (64 MiB).
const STAGE_BYTES: usize = 64 << 20;
const MAPPED: &str = "pinned buffer is host-mapped";
struct KeptTensor {
    dev_base: u64,
    span: usize,
    form: &'static dyn Load,
    elems: usize,
    page_off: usize,
    len: usize,
    linear: bool,
}
fn kept_tensors<D: Device>(held: &Held, plan: &Plan, page: usize) -> (Vec<KeptTensor>, usize) {
    let (mut out, mut page_off) = (Vec::new(), 0usize);
    for (&(_, slot), info) in plan.kept.iter().zip(&plan.kept_info) {
        if !info.paged(page) {
            continue;
        }
        let elems = page * info.width as usize;
        let len = slot.form.bytes(elems);
        let linear = slot.form.offset(0) == 0 && slot.form.offset(elems) == len;
        let dev_base =
            crate::device::device_buf::<D>(held.get(slot)).device_ptr() + slot.start() as u64;
        out.push(KeptTensor {
            dev_base,
            span: held.span(slot),
            form: slot.form,
            elems,
            page_off,
            len,
            linear,
        });
        page_off += len;
    }
    (out, page_off)
}
fn fits_all(tensors: &[KeptTensor], phys: &[u32]) -> bool {
    phys.iter().all(|&p| {
        tensors
            .iter()
            .all(|t| t.form.offset(p as usize * t.elems) + t.len <= t.span)
    })
}
fn page_runs(phys: &[u32]) -> Vec<(usize, u32, usize)> {
    let (mut out, mut i) = (Vec::new(), 0usize);
    while i < phys.len() {
        let (p0, mut len) = (phys[i], 1usize);
        while i + len < phys.len() && phys[i + len] == p0 + len as u32 {
            len += 1;
        }
        out.push((i, p0, len));
        i += len;
    }
    out
}
fn ensure_stage<'a, D: Device>(
    ctx: &'static D,
    stage: &'a mut Option<DeviceBuffer<D>>,
    page_bytes: usize,
) -> Option<&'a mut DeviceBuffer<D>> {
    if ctx.unified() {
        return None;
    }
    if stage.as_ref().is_none_or(|s| s.size() < page_bytes) {
        let want = STAGE_BYTES.max(page_bytes);
        let pin = |n| DeviceBuffer::pinned(ctx, n).ok();
        *stage = pin(want).or_else(|| pin(page_bytes));
    }
    stage.as_mut()
}
/// Page runs of `chunk`: merged when linear, else one each.
fn chunk_runs(chunk: &[u32]) -> [Vec<(usize, u32, usize)>; 2] {
    [
        chunk.iter().enumerate().map(|(i, &p)| (i, p, 1)).collect(),
        page_runs(chunk),
    ]
}

/// Uploads `phys` pages packed in `src` over pinned async DMA.
pub(crate) fn upload_pages<D: Device>(
    held: &mut Held,
    ctx: &'static D,
    stage: &mut Option<DeviceBuffer<D>>,
    plan: &Plan,
    phys: &[u32],
    page: usize,
    src: &[u8],
) -> Result<bool, Error> {
    if phys.is_empty() {
        return Ok(true);
    }
    let (tensors, page_bytes) = kept_tensors::<D>(held, plan, page);
    if page_bytes == 0 || src.len() != phys.len() * page_bytes || !fits_all(&tensors, phys) {
        return Ok(false);
    }
    let Some(buf) = ensure_stage(ctx, stage, page_bytes) else {
        for (i, &p) in phys.iter().enumerate() {
            if !held.upload_page(plan, p, page, &src[i * page_bytes..(i + 1) * page_bytes])? {
                return Ok(false);
            }
        }
        return Ok(true);
    };
    let chunk = (buf.size() / page_bytes).max(1);
    for (ci, p_chunk) in phys.chunks(chunk).enumerate() {
        let base = ci * chunk * page_bytes;
        let src_chunk = &src[base..base + p_chunk.len() * page_bytes];
        let runs = chunk_runs(p_chunk);
        let (mut spans, mut rem) = (Vec::new(), buf.mapped_mut().expect(MAPPED));
        for t in &tensors {
            for &(i0, p0, rlen) in &runs[t.linear as usize] {
                let bytes = rlen.checked_mul(t.len).expect("kv upload size overflow");
                let (dst, tail) = rem.split_at_mut(bytes);
                rem = tail;
                for k in 0..rlen {
                    let at = (i0 + k) * page_bytes + t.page_off;
                    dst[k * t.len..(k + 1) * t.len].copy_from_slice(&src_chunk[at..at + t.len]);
                }
                let elem = (p0 as usize)
                    .checked_mul(t.elems)
                    .expect("kv upload elems overflow");
                let v_off = t.form.offset(elem);
                bound("kv upload", v_off, bytes, t.span);
                spans.push((t.dev_base + v_off as u64, &*dst));
            }
        }
        ctx.upload_batch(&spans)?;
    }
    Ok(true)
}

/// Downloads `phys` pages packed into `dst` over pinned async DMA.
pub(crate) fn download_pages<D: Device>(
    held: &Held,
    ctx: &'static D,
    stage: &mut Option<DeviceBuffer<D>>,
    plan: &Plan,
    phys: &[u32],
    page: usize,
    dst: &mut [u8],
) -> Result<bool, Error> {
    if phys.is_empty() {
        return Ok(true);
    }
    let (tensors, page_bytes) = kept_tensors::<D>(held, plan, page);
    if page_bytes == 0 || dst.len() != phys.len() * page_bytes || !fits_all(&tensors, phys) {
        return Ok(false);
    }
    let Some(buf) = ensure_stage(ctx, stage, page_bytes) else {
        for (i, &p) in phys.iter().enumerate() {
            let s = &mut dst[i * page_bytes..(i + 1) * page_bytes];
            if !held.download_page(plan, p, page, s)? {
                return Ok(false);
            }
        }
        return Ok(true);
    };
    let chunk = (buf.size() / page_bytes).max(1);
    for (ci, p_chunk) in phys.chunks(chunk).enumerate() {
        let base = ci * chunk * page_bytes;
        let dst_chunk = &mut dst[base..base + p_chunk.len() * page_bytes];
        let runs = chunk_runs(p_chunk);
        {
            let (mut spans, mut rem) = (Vec::new(), buf.mapped_mut().expect(MAPPED));
            for t in &tensors {
                for &(_, p0, rlen) in &runs[t.linear as usize] {
                    let (slot, tail) = rem.split_at_mut(rlen * t.len);
                    rem = tail;
                    let dev = t.dev_base + t.form.offset(p0 as usize * t.elems) as u64;
                    spans.push((dev, slot));
                }
            }
            ctx.download_batch(&mut spans)?;
        }
        let (raw, mut cursor) = (buf.mapped().expect(MAPPED), 0usize);
        for t in &tensors {
            for &(i0, _, rlen) in &runs[t.linear as usize] {
                let bytes = rlen * t.len;
                let src = &raw[cursor..cursor + bytes];
                cursor += bytes;
                for k in 0..rlen {
                    let at = (i0 + k) * page_bytes + t.page_off;
                    dst_chunk[at..at + t.len].copy_from_slice(&src[k * t.len..(k + 1) * t.len]);
                }
            }
        }
    }
    Ok(true)
}

pub(crate) enum HostSnap<D: Device> {
    Bytes(Vec<u8>),
    Unified(DeviceBuffer<D>),
}
impl<D: Device> HostSnap<D> {
    fn len(&self) -> usize {
        match self {
            Self::Bytes(v) => v.len(),
            Self::Unified(b) => b.size(),
        }
    }
}
pub(crate) struct StateSnaps<D: Device> {
    pub(crate) device: Vec<[Option<DeviceBuffer<D>>; tessera_run::run::STATE_SNAPS]>,
    pub(crate) host: std::collections::HashMap<(u32, u32), HostSnap<D>>,
    /// One slot's state, staged for single host snapshot copies.
    pub(crate) stage: Option<DeviceBuffer<D>>,
}
/// A snapshot with the expected size.
enum SnapHeld<'a, D: Device> {
    Device(&'a DeviceBuffer<D>),
    Host(&'a HostSnap<D>),
}
impl<D: Device> StateSnaps<D> {
    /// Snapshot `snap` of slot `src`, if it holds `total` bytes.
    fn held(&self, src: u32, snap: u32, total: usize) -> Option<SnapHeld<'_, D>> {
        let s_idx = snap as usize;
        if s_idx < tessera_run::run::STATE_SNAPS
            && let Some(buf) = self
                .device
                .get(src as usize)
                .and_then(|v| v[s_idx].as_ref())
                .filter(|b| b.size() == total)
        {
            return Some(SnapHeld::Device(buf));
        }
        self.host
            .get(&(src, snap))
            .filter(|b| b.len() == total)
            .map(SnapHeld::Host)
    }
    pub(crate) fn device_bytes(&self) -> u64 {
        self.device
            .iter()
            .flatten()
            .flatten()
            .map(|b| b.size() as u64)
            .sum()
    }
    pub(crate) fn vram_bytes(&self, unified: bool) -> u64 {
        if unified { 0 } else { self.device_bytes() }
    }
    pub(crate) fn has_device_bufs(&self) -> bool {
        self.stage.is_some()
            || self.device.iter().flatten().any(Option::is_some)
            || self
                .host
                .values()
                .any(|s| matches!(s, HostSnap::Unified(_)))
    }
}
crate::device_default!(StateSnaps, device, host, stage);

/// Calls `io` per slice with its address and snap range.
fn host_snap_io(
    slices: &[(tessera_lower::Slot, usize, usize)],
    buf_len: usize,
    buf_of: impl Fn(tessera_lower::Slot) -> u64,
    mut io: impl FnMut(u64, std::ops::Range<usize>) -> Result<(), tessera_gpukit::Error>,
) -> Result<(), Error> {
    let mut at = 0usize;
    for &(s, off, len) in slices {
        bound("host snap slot", off, len, s.bytes());
        bound("host snap buf", at, len, buf_len);
        io(buf_of(s) + (s.at(0) + off) as u64, at..at + len)?;
        at += len;
    }
    Ok(())
}

/// Snap start `at` past `base`, panicking on overflow.
pub(crate) fn snap_at(base: u64, at: usize, len: usize) -> u64 {
    base.checked_add(at as u64)
        .filter(|start| start.checked_add(len as u64).is_some())
        .expect("dev snap past snap")
}

pub(crate) fn copy_dev_snap<D: Device>(
    ctx: &D,
    slices: &[(tessera_lower::Slot, usize, usize)],
    snap_base: u64,
    save: bool,
    buf_of: impl Fn(tessera_lower::Slot) -> u64,
) -> Result<(), Error> {
    let mut at = 0usize;
    for &(s, off, len) in slices {
        bound("dev snap", off, len, s.bytes());
        let live = buf_of(s) + (s.at(0) + off) as u64;
        let head = snap_at(snap_base, at, len);
        let (dst, src) = if save { (head, live) } else { (live, head) };
        ctx.copy_d2d(dst, src, len)?;
        at = at.checked_add(len).expect("dev snap past snap");
    }
    Ok(())
}

fn retire_dev_bufs<D: Device>(ctx: &D, bufs: Vec<DeviceBuffer<D>>) {
    if !bufs.is_empty() && ctx.finish().is_err() {
        std::mem::forget(bufs);
    }
}

/// Copies live state into `bytes`, through `stage` when it fits.
fn pull_state<D: Device>(
    ctx: &D,
    slices: &[(tessera_lower::Slot, usize, usize)],
    stage: Option<&DeviceBuffer<D>>,
    bytes: &mut [u8],
    buf_of: impl Fn(tessera_lower::Slot) -> u64,
) -> Result<(), Error> {
    match stage.filter(|b| b.size() >= bytes.len()) {
        Some(stage) => {
            copy_dev_snap(ctx, slices, stage.device_ptr(), true, buf_of)?;
            stage.read_bytes(bytes)?;
        }
        None => host_snap_io(slices, bytes.len(), buf_of, |live, r| {
            ctx.download(live, &mut bytes[r])
        })?,
    }
    Ok(())
}

/// Copies `bytes` into live state, through `stage` when it fits.
fn push_state<D: Device>(
    ctx: &D,
    slices: &[(tessera_lower::Slot, usize, usize)],
    stage: Option<&DeviceBuffer<D>>,
    bytes: &[u8],
    buf_of: impl Fn(tessera_lower::Slot) -> u64,
) -> Result<(), Error> {
    match stage.filter(|b| b.size() >= bytes.len()) {
        Some(stage) => {
            stage.write_bytes(bytes)?;
            copy_dev_snap(ctx, slices, stage.device_ptr(), false, buf_of)?;
        }
        None => host_snap_io(slices, bytes.len(), buf_of, |live, r| {
            ctx.upload(live, &bytes[r])
        })?,
    }
    Ok(())
}

fn save_host_snap<D: Device>(
    ctx: &D,
    slices: &[(tessera_lower::Slot, usize, usize)],
    total: usize,
    (slot, snap): (u32, u32),
    snaps: &mut StateSnaps<D>,
    buf_of: impl Fn(tessera_lower::Slot) -> u64,
) -> Result<bool, Error> {
    if let Some(HostSnap::Bytes(bytes)) = snaps.host.get_mut(&(slot, snap))
        && bytes.len() == total
    {
        pull_state(ctx, slices, snaps.stage.as_ref(), bytes, buf_of)?;
        return Ok(true);
    }
    // A nonzero fill faults the pages in before the copy.
    let staged = snaps.stage.as_ref().is_some_and(|b| b.size() >= total);
    let mut bytes = vec![u8::from(staged); total];
    pull_state(ctx, slices, snaps.stage.as_ref(), &mut bytes, buf_of)?;
    if let Some(HostSnap::Unified(old)) = snaps.host.insert((slot, snap), HostSnap::Bytes(bytes)) {
        retire_dev_bufs(ctx, vec![old]);
    }
    Ok(true)
}

pub(crate) fn save_dev_state<D: Device>(
    ctx: &D,
    base: &tessera_run::Base,
    slot: u32,
    snap: u32,
    snaps: &mut StateSnaps<D>,
    buf_of: impl Fn(tessera_lower::Slot) -> u64,
    allow_dev: impl FnOnce(usize) -> bool,
) -> Result<bool, Error> {
    if snap == u32::MAX {
        return Ok(false);
    }
    let (slices, total) = base.state_slices(slot);
    if total == 0 {
        return Ok(true);
    }
    let s_idx = snap as usize;
    if s_idx >= tessera_run::run::STATE_SNAPS {
        if ctx.unified() {
            let reuse = matches!(
                snaps.host.get(&(slot, snap)),
                Some(HostSnap::Unified(b)) if b.size() == total
            );
            if !reuse {
                if let Some(HostSnap::Unified(old)) = snaps.host.remove(&(slot, snap)) {
                    retire_dev_bufs(ctx, vec![old]);
                }
                let buf = match DeviceBuffer::alloc(ctx, total) {
                    Ok(buf) => buf,
                    Err(e) if crate::tap_stage::is_alloc_oom(&e) => return Ok(false),
                    Err(e) => return Err(e.into()),
                };
                snaps.host.insert((slot, snap), HostSnap::Unified(buf));
            }
            let Some(HostSnap::Unified(buf)) = snaps.host.get(&(slot, snap)) else {
                unreachable!("unified snap inserted");
            };
            copy_dev_snap(ctx, &slices, buf.device_ptr(), true, buf_of)?;
            return Ok(true);
        }
        return save_host_snap(ctx, &slices, total, (slot, snap), snaps, buf_of);
    }
    let idx = slot as usize;
    if snaps.device.len() <= idx {
        snaps
            .device
            .resize_with(idx + 1, || std::array::from_fn(|_| None));
    }
    if snaps.device[idx][s_idx]
        .as_ref()
        .is_none_or(|b| b.size() != total)
    {
        if let Some(old) = snaps.device[idx][s_idx].take() {
            retire_dev_bufs(ctx, vec![old]);
        }
        if !ctx.unified() {
            if !allow_dev(total) {
                return save_host_snap(ctx, &slices, total, (slot, snap), snaps, buf_of);
            }
            match DeviceBuffer::alloc(ctx, total) {
                Ok(buf) => {
                    snaps.host.remove(&(slot, snap));
                    snaps.device[idx][s_idx] = Some(buf);
                }
                Err(e) if crate::tap_stage::is_alloc_oom(&e) => {
                    return save_host_snap(ctx, &slices, total, (slot, snap), snaps, buf_of);
                }
                Err(e) => return Err(e.into()),
            }
        } else {
            match DeviceBuffer::alloc(ctx, total) {
                Ok(buf) => snaps.device[idx][s_idx] = Some(buf),
                // With a store, ranks vote and skip this snapshot.
                Err(e) if base.ring_state && crate::tap_stage::is_alloc_oom(&e) => {
                    return Ok(false);
                }
                Err(e) => return Err(e.into()),
            }
        }
    } else {
        snaps.host.remove(&(slot, snap));
    }
    let base = snaps.device[idx][s_idx]
        .as_ref()
        .expect("allocated")
        .device_ptr();
    copy_dev_snap(ctx, &slices, base, true, buf_of)?;
    Ok(true)
}

pub(crate) fn restore_dev_state<D: Device>(
    ctx: &D,
    base: &tessera_run::Base,
    dst: u32,
    src: u32,
    snap: u32,
    snaps: &StateSnaps<D>,
    buf_of: impl Fn(tessera_lower::Slot) -> u64,
) -> Result<bool, Error> {
    if snap == u32::MAX {
        return Ok(false);
    }
    let (slices, total) = base.state_slices(dst);
    if total == 0 {
        return Ok(true);
    }
    let Some(held) = snaps.held(src, snap, total) else {
        return Ok(false);
    };
    match held {
        SnapHeld::Device(buf) | SnapHeld::Host(HostSnap::Unified(buf)) => {
            copy_dev_snap(ctx, &slices, buf.device_ptr(), false, buf_of)?
        }
        SnapHeld::Host(HostSnap::Bytes(buf)) => {
            push_state(ctx, &slices, snaps.stage.as_ref(), buf, buf_of)?
        }
    }
    Ok(true)
}

pub(crate) fn clear_dev_snaps<D: Device>(
    ctx: &D,
    slot: u32,
    keep: &[u32],
    snaps: &mut StateSnaps<D>,
) {
    let mut drop_dev = Vec::new();
    snaps.host.retain(|&(s, id), v| {
        if s != slot || (id as usize) < tessera_run::run::STATE_SNAPS || keep.contains(&id) {
            return true;
        }
        if let HostSnap::Unified(buf) = std::mem::replace(v, HostSnap::Bytes(Vec::new())) {
            drop_dev.push(buf);
        }
        false
    });
    retire_dev_bufs(ctx, drop_dev);
}

pub(crate) fn has_dev_snap<D: Device>(
    base: &tessera_run::Base,
    dst: u32,
    src: u32,
    snap: u32,
    snaps: &StateSnaps<D>,
) -> bool {
    let total = base.state_slices(dst).1;
    if snap == u32::MAX || total == 0 {
        return snap != u32::MAX;
    }
    snaps.held(src, snap, total).is_some()
}

pub(crate) fn download_dev_state<D: Device>(
    ctx: &D,
    base: &tessera_run::Base,
    slot: u32,
    snap: Option<u32>,
    dst: &mut [u8],
    snaps: &StateSnaps<D>,
    buf_of: impl Fn(tessera_lower::Slot) -> u64,
) -> Result<bool, Error> {
    let (slices, total) = base.state_slices(slot);
    if total == 0 || dst.len() != total {
        return Ok(false);
    }
    if let Some(id) = snap {
        let Some(held) = snaps.held(slot, id, total) else {
            return Ok(false);
        };
        match held {
            SnapHeld::Device(buf) | SnapHeld::Host(HostSnap::Unified(buf)) => {
                ctx.download(buf.device_ptr(), dst)?;
            }
            SnapHeld::Host(HostSnap::Bytes(buf)) => dst.copy_from_slice(buf),
        }
        return Ok(true);
    }
    host_snap_io(&slices, total, buf_of, |live, r| {
        ctx.download(live, &mut dst[r])
    })?;
    Ok(true)
}

pub(crate) fn upload_dev_state<D: Device>(
    ctx: &D,
    base: &tessera_run::Base,
    slot: u32,
    src: &[u8],
    snaps: &StateSnaps<D>,
    buf_of: impl Fn(tessera_lower::Slot) -> u64,
) -> Result<bool, Error> {
    let (slices, total) = base.state_slices(slot);
    if total == 0 || src.len() != total {
        return Ok(false);
    }
    push_state(ctx, &slices, snaps.stage.as_ref(), src, buf_of)?;
    Ok(true)
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    /// Discrete VRAM held by `0..STATE_SNAPS` buffers.
    pub(crate) fn snap_vram(&self) -> u64 {
        self.snaps.vram_bytes(self.ctx.unified())
    }

    /// Saves or restores a recurrent snapshot, spilling under VRAM pressure.
    pub(crate) fn copy_state_dev(
        &mut self,
        slot: u32,
        snap: u32,
        save: bool,
    ) -> Result<bool, Error> {
        Run::check_ready(self)?;
        if !save {
            return Run::restore_state(self, slot, slot, snap);
        }
        let (ctx, base, extra) = (self.ctx, &self.base, self.extra_bytes());
        let paged = self.pager.is_some() || self.shelf.is_some();
        let headroom = base.budget.map_or(0, |b| (b / 16).min(2 << 30));
        let local = base.live_bytes(extra).saturating_sub(base.host_pool);
        let allow = |need: usize| {
            if paged {
                return false;
            }
            let want = (need as u64).saturating_add(headroom);
            if base.over_budget(local.saturating_add(want)).is_some() {
                return false;
            }
            if ctx.free_memory().is_some_and(|free| free < want) {
                return false;
            }
            base.try_reserve(local.saturating_add(need as u64)).is_ok()
        };
        let ptr = |s| device_buf::<D>(base.held.get(s)).device_ptr();
        let res = save_dev_state(ctx, base, slot, snap, &mut self.snaps, ptr, allow);
        self.sync_ledger();
        res
    }

    /// Spills discrete device snapshots to host RAM until `need` frees.
    pub(crate) fn demote_snaps(
        &mut self,
        need: u64,
        mut sum: crate::Grid<'_>,
    ) -> Result<u64, Error> {
        if self.ctx.unified() || need == 0 || self.snaps.device_bytes() == 0 {
            return Ok(0);
        }
        crate::pause_grid(&mut sum)?;
        self.drain_ctx()?;
        let mut freed = 0u64;
        // Spill rolling chunks first to keep prompt boundaries hot.
        'done: for s_idx in 0..tessera_run::run::STATE_SNAPS {
            for (slot, row) in self.snaps.device.iter_mut().enumerate() {
                let Some(buf) = row[s_idx].as_ref() else {
                    continue;
                };
                let len = buf.size();
                let mut bytes = vec![1u8; len];
                buf.read_bytes(&mut bytes)?;
                self.snaps
                    .host
                    .insert((slot as u32, s_idx as u32), HostSnap::Bytes(bytes));
                row[s_idx] = None;
                freed = freed.saturating_add(len as u64);
                if freed >= need {
                    break 'done;
                }
            }
        }
        self.sync_ledger();
        Ok(freed)
    }

    /// Spills discrete device snapshots when `used` exceeds `limit`.
    pub(crate) fn trim_snaps(
        &mut self,
        used: u64,
        limit: Option<u64>,
        sum: crate::Grid<'_>,
    ) -> Result<u64, Error> {
        match limit.filter(|&l| used > l) {
            Some(l) => self.demote_snaps(used - l, sum),
            None => Ok(0),
        }
    }

    /// Whether caches or discrete snapshots can reclaim on OOM.
    pub(crate) fn has_reclaimable(&self) -> bool {
        !self.graphs.is_empty()
            || !self.plans.is_empty()
            || self.has_idle_kn()
            || self.snap_vram() > 0
    }

    /// Drops idle tap/stash buffers and spills discrete snapshots past `limit`.
    pub(crate) fn trim_extras(
        &mut self,
        used: u64,
        limit: Option<u64>,
        mut sum: crate::Grid<'_>,
    ) -> Result<(), Error> {
        let Some(l) = limit.filter(|&l| used > l) else {
            return Ok(());
        };
        let before = self.stash.alloc_bytes() + self.tap_stage.alloc_bytes();
        self.stash.drop_idle();
        self.tap_stage.drop_idle(self.ctx, sum.as_deref_mut())?;
        let after = self.stash.alloc_bytes() + self.tap_stage.alloc_bytes();
        self.trim_snaps(used.saturating_sub(before - after), Some(l), sum)?;
        Ok(())
    }
}
