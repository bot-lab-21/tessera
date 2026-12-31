//! On-demand GPU repack cache for MXFP4 weights and compact scales.

use crate::device::{Runner, device_buf};
use crate::{Grid, pause_grid};
use std::collections::{HashMap, HashSet};
use tessera_gpukit::Error as GpuError;
use tessera_gpukit::backend::Backend;
use tessera_gpukit::device::{Device, DeviceBuffer, cached_source};
use tessera_gpukit::launch::{KernelArgs, Launch, launch_grid};
use tessera_lower::{Plan, Slot};
use tessera_run::Error;
use tessera_steps::mx4_kn::{
    CS_COUNT_ENTRY, CS_PACK_ENTRY, CS_SRC, CS_THREADS, CS_TILE_ROWS, Mx4Kind, Mx4KnReq,
    REPACK_ENTRY, REPACK_SRC, REPACK_THREADS, cs_plan, cs_req, plan_reqs, req_of, spans_overlap,
};

type Key = (Mx4Kind, u64, usize, u32, u32, u32);

/// Caches GPU repacks of MXFP4 weights and compact scales.
pub(crate) struct Mx4KnCache<D: Device> {
    pub(crate) kernel: Option<D::Kernel>,
    cs_count_k: Option<D::Kernel>,
    cs_pack_k: Option<D::Kernel>,
    pub(crate) entries: HashMap<Key, Option<DeviceBuffer<D>>>,
    reqs: Vec<Mx4KnReq>,
    pub(crate) mx4_gen: u64,
}

crate::device_default!(
    Mx4KnCache, kernel, cs_count_k, cs_pack_k, entries, reqs, mx4_gen
);

impl<D: Device> Mx4KnCache<D> {
    pub(crate) fn bind_plan(&mut self, plan: &Plan) {
        self.reqs = plan_reqs(plan);
    }
    pub(crate) fn ptr_kind(&self, kind: Mx4Kind, src_ptr: u64, slot: Slot) -> u64 {
        let req = match kind {
            Mx4Kind::Kn => req_of(slot),
            Mx4Kind::Cs => cs_req(slot),
        };
        req.and_then(|r| {
            self.entries
                .get(&(kind, src_ptr, r.bytes, r.count, r.n, r.k))
        })
        .and_then(|v| v.as_ref())
        .map_or(0, DeviceBuffer::device_ptr)
    }
    pub(crate) fn bytes(&self) -> u64 {
        self.entries
            .values()
            .flatten()
            .map(|b| b.size() as u64)
            .sum()
    }
    fn keys(&self, ptr: impl Fn(Slot) -> u64) -> HashSet<Key> {
        self.reqs
            .iter()
            .map(|r| (r.kind, ptr(r.slot), r.bytes, r.count, r.n, r.k))
            .collect()
    }
    pub(crate) fn take_overlapping(&mut self, base: u64, len: usize) -> Vec<DeviceBuffer<D>> {
        self.entries
            .extract_if(|&(_, s, b, ..), _| spans_overlap(s, b, base, len))
            .filter_map(|(_, v)| v)
            .collect()
    }
}

/// The kernel in `slot`, compiled on first use.
fn compiled<'a, D: Device>(
    slot: &'a mut Option<D::Kernel>,
    src: &'static str,
    entry: &'static str,
) -> Result<&'a D::Kernel, Error> {
    if slot.is_none() {
        *slot = Some(cached_source::<D>(src, entry)?);
    }
    Ok(slot.as_ref().expect("compiled above"))
}

fn decode_counts(raw: &[u8]) -> [u32; 4] {
    let (c, _) = raw.as_chunks::<4>();
    std::array::from_fn(|i| u32::from_le_bytes(c[i]))
}

fn prefix_sum_tiles(tile_bytes: &mut [u8]) -> u32 {
    let mut cur = 0u32;
    for chunk in tile_bytes.as_chunks_mut::<4>().0 {
        let n = u32::from_le_bytes(*chunk);
        *chunk = cur.to_le_bytes();
        cur = cur.saturating_add(n);
    }
    cur
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Mx4KnCache<D> {
    pub(crate) fn ensure_with(
        &mut self,
        ctx: &D,
        ptr_of: impl Fn(Slot) -> u64,
        span_of: impl Fn(Slot) -> usize,
        mut on_repack: impl FnMut() -> Result<(), Error>,
        mut allow_cs: impl FnMut((u64, u64)) -> bool,
    ) -> Result<bool, Error> {
        let mut ran = false;
        let mut cs_scratch: Option<DeviceBuffer<D>> = None;
        let reqs = self.reqs.clone();
        for r in reqs {
            if span_of(r.slot) < r.bytes {
                if r.kind == Mx4Kind::Cs {
                    continue;
                }
                return Err(GpuError::Gpu("mxfp4 repack requires contiguous weight").into());
            }
            let src = ptr_of(r.slot);
            let key = (r.kind, src, r.bytes, r.count, r.n, r.k);
            if self.entries.contains_key(&key) {
                continue;
            }
            if D::BACKEND != Backend::Cuda {
                return Err(GpuError::Gpu("mxfp4 repack requires CUDA").into());
            }
            if !ran {
                on_repack()?;
            }
            match r.kind {
                Mx4Kind::Kn => self.pack_kn(ctx, src, key, r)?,
                Mx4Kind::Cs => {
                    let dst = self.pack_cs(ctx, src, r, &mut cs_scratch, &mut allow_cs)?;
                    self.entries.insert(key, dst);
                }
            }
            ran = true;
        }
        if ran {
            ctx.finish()?;
        }
        Ok(ran)
    }

    fn pack_kn(&mut self, ctx: &D, src: u64, key: Key, r: Mx4KnReq) -> Result<(), Error> {
        let dst = DeviceBuffer::<D>::alloc(ctx, r.bytes)?;
        let k = compiled::<D>(&mut self.kernel, REPACK_SRC, REPACK_ENTRY)?;
        let across = (r.n as usize / 8).div_ceil(4) * (r.k as usize / 32);
        let mut a = KernelArgs::new();
        a.device_ptr(src)
            .device_ptr(dst.device_ptr())
            .u32(r.n)
            .u32(r.k);
        launch_grid(ctx, k, across, r.count as usize, REPACK_THREADS, 0, &mut a)?;
        self.entries.insert(key, Some(dst));
        Ok(())
    }

    fn pack_cs(
        &mut self,
        ctx: &D,
        src: u64,
        r: Mx4KnReq,
        cs_scratch: &mut Option<DeviceBuffer<D>>,
        allow_cs: &mut impl FnMut((u64, u64)) -> bool,
    ) -> Result<Option<DeviceBuffer<D>>, Error> {
        let tiles_per_exp = (r.n as usize).div_ceil(CS_TILE_ROWS as usize);
        let Some((num_tiles, need_scratch)) = (r.count as usize)
            .checked_mul(tiles_per_exp)
            .and_then(|t| t.checked_add(4)?.checked_mul(4).map(|b| (t, b)))
        else {
            return Ok(None);
        };
        if cs_scratch.as_ref().is_none_or(|b| b.size() < need_scratch) {
            *cs_scratch = None;
            if !allow_cs((0, need_scratch as u64)) {
                return Ok(None);
            }
            *cs_scratch = DeviceBuffer::<D>::alloc(ctx, need_scratch).ok();
        }
        let Some(b) = cs_scratch.as_ref() else {
            return Ok(None);
        };
        let (scratch_ptr, scratch_sz) = (b.device_ptr(), b.size() as u64);
        ctx.upload(scratch_ptr, &[0u8; 16])?;
        let count_k = compiled::<D>(&mut self.cs_count_k, CS_SRC, CS_COUNT_ENTRY)?;
        let mut a = KernelArgs::new();
        a.device_ptr(src)
            .device_ptr(scratch_ptr)
            .u32(r.count)
            .u32(r.n)
            .u32(r.k);
        launch_grid(ctx, count_k, num_tiles, 1, CS_THREADS, 0, &mut a)?;
        ctx.finish()?;
        let mut raw = vec![0u8; need_scratch];
        ctx.download(scratch_ptr, &mut raw)?;
        let counts = decode_counts(&raw[..16]);
        let total_ovf = prefix_sum_tiles(&mut raw[16..]);
        let Some((alloc, ovf_cap)) = (total_ovf == counts[2])
            .then(|| cs_plan(r.count, r.n, r.k, counts))
            .flatten()
        else {
            return Ok(None);
        };
        let Some(dst) = allow_cs((alloc as u64, scratch_sz))
            .then(|| DeviceBuffer::<D>::alloc(ctx, alloc).ok())
            .flatten()
        else {
            return Ok(None);
        };
        ctx.upload(scratch_ptr + 16, &raw[16..])?;
        let pack_k = compiled::<D>(&mut self.cs_pack_k, CS_SRC, CS_PACK_ENTRY)?;
        let mut pa = KernelArgs::new();
        pa.device_ptr(src)
            .device_ptr(dst.device_ptr())
            .device_ptr(scratch_ptr + 16)
            .u32(r.count)
            .u32(r.n)
            .u32(r.k)
            .u32(ovf_cap);
        launch_grid(ctx, pack_k, num_tiles, 1, CS_THREADS, 0, &mut pa)?;
        ctx.finish()?;
        Ok(Some(dst))
    }
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    pub(crate) fn mx4_ptr(&self, kind: Mx4Kind, slot: Slot) -> u64 {
        let src = device_buf::<D>(self.base.held.get(slot)).device_ptr() + slot.start() as u64;
        self.mx4_kn.ptr_kind(kind, src, slot)
    }
    pub(crate) fn ensure_mx4_kn(&mut self, mut sum: Grid<'_>) -> Result<(), Error> {
        let epoch = self.base.held.mx4_gen();
        if epoch != self.mx4_kn.mx4_gen {
            self.invalidate_mx4_kn(None, &mut sum)?;
            self.mx4_kn.mx4_gen = epoch;
        }
        let mut delta_kn = 0u64;
        if !self.mx4_kn.reqs.is_empty() {
            let keys = self.active_kn();
            delta_kn = keys
                .iter()
                .filter(|k| k.0 == Mx4Kind::Kn && !self.mx4_kn.entries.contains_key(*k))
                .map(|k| k.2 as u64)
                .sum();
            if delta_kn > 0 {
                if self.base.budget.is_some() {
                    // Pause before trim frees idle tap/stash under budget.
                    pause_grid(&mut sum)?;
                    sum = None;
                    self.trim_mx4_kn(&mut sum)?;
                }
                self.check_var_budget(delta_kn)?;
            }
        }
        let beside = self.pager_vram();
        let base_used = self
            .base
            .held
            .total()
            .saturating_add(beside)
            .saturating_add(self.base.stage)
            .saturating_add(self.extra_bytes())
            .saturating_add(delta_kn);
        let mut cs_spent = 0u64;
        let base = &self.base;
        let h = &self.base.held;
        let res = self.mx4_kn.ensure_with(
            self.ctx,
            |s| device_buf::<D>(h.get(s)).device_ptr() + s.start() as u64,
            |s| h.get(s).bytes().saturating_sub(s.start()),
            || pause_grid(&mut sum),
            |(perm, temp)| {
                let next = cs_spent.saturating_add(perm);
                let ok = base
                    .try_reserve(base_used.saturating_add(next).saturating_add(temp))
                    .is_ok();
                if ok {
                    cs_spent = next;
                }
                ok
            },
        );
        self.sync_ledger();
        res?;
        Ok(())
    }
    fn active_kn(&self) -> HashSet<Key> {
        // Failed binds can leave fewer slots than the plan references.
        if self.dirty {
            return HashSet::new();
        }
        self.mx4_kn
            .keys(|s| device_buf::<D>(self.base.held.get(s)).device_ptr() + s.start() as u64)
    }
    pub(crate) fn has_idle_kn(&self) -> bool {
        if self.mx4_kn.entries.is_empty() {
            return false;
        }
        let active = self.active_kn();
        self.mx4_kn.entries.keys().any(|key| !active.contains(key))
    }
    pub(crate) fn trim_mx4_kn(&mut self, sum: &mut Grid<'_>) -> Result<(), Error> {
        if self.mx4_kn.entries.is_empty() {
            return Ok(());
        }
        let active = self.active_kn();
        self.remove_kn(|key| !active.contains(key), sum)
    }
    pub(crate) fn invalidate_mx4_kn(
        &mut self,
        span: Option<(u64, usize)>,
        sum: &mut Grid<'_>,
    ) -> Result<(), Error> {
        self.remove_kn(
            |&(_, s, b, ..)| span.is_none_or(|(base, len)| spans_overlap(s, b, base, len)),
            sum,
        )
    }
    fn remove_kn(
        &mut self,
        remove: impl Fn(&Key) -> bool,
        sum: &mut Grid<'_>,
    ) -> Result<(), Error> {
        if self.mx4_kn.entries.keys().any(&remove) {
            pause_grid(sum)?;
            self.clear_graphs()?;
            self.finish_ctx()?;
            self.mx4_kn.entries.retain(|k, _| !remove(k));
            self.sync_ledger();
        }
        Ok(())
    }
}
