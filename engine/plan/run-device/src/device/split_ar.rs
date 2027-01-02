//! Split-phase async `AllReduce`, `GatherRows`, `AllGather`, and `ReduceScatter` on lane 0.

use super::Runner;
use super::fuse_ar::{DirectPlan, fusable_next, match_add_norm_pair};
use crate::lanes::LaneSync;
use std::collections::HashMap;
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::Launch;
use tessera_lower::kernels::{AllGather, AllReduce, CopyBytes, GatherRows, ReduceScatter};
use tessera_lower::{Slot, Step};
use tessera_mem::DType;
use tessera_run::fuse::{
    check_narrow_step, check_plain_add_with, io_bf16, rs_aligned, slot_overlaps, slot_same, wire,
};
use tessera_run::marks::{self, Stamps};
use tessera_run::rank::{Capture, GatherOp, SliceOp, Sum};
use tessera_run::{AddNorm, Error, SplitSum};
use tessera_steps::hazard::COMM_LANE;

/// Split-phase send kind recorded at each rewritten `COMM_LANE` step.
#[derive(Clone, Copy)]
enum SplitSend {
    Sum,
    GatherRows,
    AllGather,
    ReduceScatter,
}

/// Split-phase collective send positions paired with their lane-0 wait sites.
#[derive(Default)]
pub(super) struct SplitPlan {
    sends: HashMap<usize, SplitSend>,
    waits: HashMap<usize, usize>,
    after_waits: HashMap<usize, usize>,
}

impl SplitPlan {
    pub(super) fn is_send(&self, at: usize) -> bool {
        self.sends.contains_key(&at)
    }

    pub(super) fn wait_for(&self, at: usize) -> Option<usize> {
        self.waits.get(&at).copied()
    }

    pub(super) fn after_wait_for(&self, at: usize) -> Option<usize> {
        self.after_waits.get(&at).copied()
    }

    pub(super) fn wait_for_hazard(&self, at: usize) -> Option<usize> {
        self.wait_for(at).or_else(|| self.after_wait_for(at))
    }

    pub(super) fn lane_of(&self, at: usize, step: &Step) -> u8 {
        if self.is_send(at) { 0 } else { step.lane }
    }
}

fn gather_rows_op<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    step: &Step,
    from: Option<u64>,
) -> Option<SliceOp> {
    if step.kernel.name() != GatherRows::NAME || step.reads.len() != 1 || !step.also.is_empty() {
        return None;
    }
    let (src, dst) = (step.reads[0], step.write);
    if from.is_none() && slot_overlaps(src, dst) {
        return None;
    }
    let bf16 = match (src.form.name(), dst.form.name()) {
        ("f32", "f32") | ("u32", "u32") => false,
        ("bf16", "bf16") => true,
        _ => return None,
    };
    let start = *step.kernel.sizes().first()?;
    Some(SliceOp {
        from: from.unwrap_or_else(|| runner.slot_ptr(src)),
        to: runner.slot_ptr(dst),
        start,
        len: src.len,
        total: dst.len,
        wire: wire(step),
        bf16,
    })
}

fn reduce_scatter_op<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    step: &Step,
    from: Option<u64>,
) -> Option<SliceOp> {
    if step.kernel.name() != ReduceScatter::NAME || step.reads.len() != 1 || !step.also.is_empty() {
        return None;
    }
    let (src, dst) = (step.reads[0], step.write);
    let bf16 = match (src.form.name(), dst.form.name()) {
        ("f32", "f32") => false,
        ("bf16", "bf16") => true,
        _ => return None,
    };
    let sizes = step.kernel.sizes();
    if sizes.len() < 2 {
        return None;
    }
    let from_p = from.unwrap_or_else(|| runner.slot_ptr(src));
    let to_p = runner.slot_ptr(dst);
    let len_bytes = (dst.len * if bf16 { 2 } else { 4 }) as u64;
    if from.is_none()
        && slot_overlaps(src, dst)
        && (len_bytes == 0 || to_p < from_p || !(to_p - from_p).is_multiple_of(len_bytes))
    {
        return None;
    }
    Some(SliceOp {
        from: from_p,
        to: to_p,
        start: sizes[0],
        len: dst.len,
        total: sizes[1],
        wire: wire(step),
        bf16,
    })
}

fn all_gather_op<'a, D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    step: &Step,
    from: Option<u64>,
    widths_buf: &'a mut [usize; 8],
) -> Option<GatherOp<'a>> {
    if step.kernel.name() != AllGather::NAME || step.reads.len() != 1 || !step.also.is_empty() {
        return None;
    }
    let (src, dst) = (step.reads[0], step.write);
    if from.is_none() && slot_overlaps(src, dst) {
        return None;
    }
    let (bf16, op_wire) = match (src.form.name(), dst.form.name()) {
        ("f32", "f32") => (false, wire(step)),
        ("i32", "i32") | ("u32", "u32") => (false, DType::F32),
        ("bf16", "bf16") => (true, wire(step)),
        ("f16", "f16") => (true, DType::Bf16),
        _ => return None,
    };
    let sizes = step.kernel.sizes();
    let rows = *sizes.first()?;
    if rows == 0 || !src.len.is_multiple_of(rows) {
        return None;
    }
    let ranks = if sizes.len() > 1 {
        let ws = &sizes[1..];
        let cols = ws.iter().try_fold(0usize, |a, &v| a.checked_add(v))?;
        if !(2..=8).contains(&ws.len()) || cols.checked_mul(rows) != Some(dst.len) {
            return None;
        }
        widths_buf[..ws.len()].copy_from_slice(ws);
        ws.len()
    } else {
        if src.len == 0 || !dst.len.is_multiple_of(src.len) {
            return None;
        }
        let nr = dst.len / src.len;
        if !(2..=8).contains(&nr) {
            return None;
        }
        widths_buf[..nr].fill(src.len / rows);
        nr
    };
    Some(GatherOp {
        from: from.unwrap_or_else(|| runner.slot_ptr(src)),
        to: runner.slot_ptr(dst),
        part: src.len,
        total: dst.len,
        widths: &widths_buf[..ranks],
        rows,
        wire: op_wire,
        bf16,
    })
}

fn step_blocks_split(step: &Step, comm: &Step) -> bool {
    let touches_out = step.reads.iter().any(|&r| slot_overlaps(r, comm.write))
        || slot_overlaps(step.write, comm.write)
        || step.also.iter().any(|&w| slot_overlaps(w, comm.write));
    let clobbers_in = slot_overlaps(step.write, comm.reads[0])
        || step.also.iter().any(|&w| slot_overlaps(w, comm.reads[0]));
    touches_out || clobbers_in
}

fn scan_join<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    start: usize,
    comm: &Step,
) -> usize {
    let mut join = start;
    while join < order.len() {
        let (_, Some(ki), s) = order[join] else {
            break;
        };
        if s.lane != 0
            || s.kernel.crosses()
            || s.kernel.staged().is_some()
            || runner.resident[ki]
            || runner.step_marked[ki]
            || step_blocks_split(s, comm)
        {
            break;
        }
        join += 1;
    }
    join
}

fn split_kind<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    comm: &Step,
    grid: &dyn Sum,
) -> Option<SplitSend> {
    if let Some(op) = gather_rows_op(runner, comm, None) {
        return grid
            .supports_split_gather_rows(op)
            .then_some(SplitSend::GatherRows);
    }
    let mut widths = [0usize; 8];
    if let Some(op) = all_gather_op(runner, comm, None, &mut widths) {
        return grid
            .supports_split_gather(op)
            .then_some(SplitSend::AllGather);
    }
    if let Some(op) = reduce_scatter_op(runner, comm, None) {
        return grid
            .supports_split_reduce_scatter(op)
            .then_some(SplitSend::ReduceScatter);
    }
    if comm.kernel.name() != AllReduce::NAME
        || comm.reads.len() != 1
        || !comm.also.is_empty()
        || (slot_overlaps(comm.reads[0], comm.write) && !slot_same(comm.reads[0], comm.write))
    {
        return None;
    }
    let io_bf16 = io_bf16(comm.reads[0], comm.write)?;
    let (from_p, to_p) = (runner.slot_ptr(comm.reads[0]), runner.slot_ptr(comm.write));
    let bytes = comm.write.bytes() as u64;
    if (from_p < to_p && to_p - from_p < bytes)
        || !grid.supports_split_sum(comm.write.len, wire(comm), io_bf16)
    {
        return None;
    }
    Some(SplitSend::Sum)
}

/// Finds overlappable cross-rank collective windows on lane 0.
pub(super) fn plan_split<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    turns: bool,
    grid: Option<&dyn Sum>,
) -> SplitPlan {
    let Some(grid) = grid else {
        return SplitPlan::default();
    };
    if turns {
        return SplitPlan::default();
    }
    let mut plan = SplitPlan::default();
    let mut at = 0usize;
    while at < order.len() {
        let (_, Some(ci), comm) = order[at] else {
            at += 1;
            continue;
        };
        if comm.lane != COMM_LANE || runner.resident[ci] || runner.step_marked[ci] {
            at += 1;
            continue;
        }
        let Some(kind) = split_kind(runner, comm, grid) else {
            at += 1;
            continue;
        };
        let join = scan_join(runner, order, at + 1, comm);
        if join > at + 1 {
            let before_ok = join < order.len()
                && matches!(order[join], (_, Some(_), js) if js.lane == 0 || js.lane == COMM_LANE)
                && !plan.waits.contains_key(&join);
            plan.sends.insert(at, kind);
            if before_ok {
                plan.waits.insert(join, at);
            } else {
                plan.after_waits.insert(join - 1, at);
            }
            at = join;
        } else {
            at += 1;
        }
    }
    // Move off-lane join waits to trailing lane 0.
    let off_lane: Vec<usize> = plan
        .waits
        .keys()
        .copied()
        .filter(|&j| plan.lane_of(j, order[j].2) != 0)
        .collect();
    for j in off_lane {
        if let Some(s) = plan.waits.remove(&j) {
            plan.after_waits.insert(j - 1, s);
        }
    }
    plan
}

fn dispatch_split<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    direct: &DirectPlan,
    kind: SplitSend,
    at: usize,
    send: bool,
    grid: &mut dyn Sum,
) -> Result<(), Capture> {
    let (_, Some(_), step) = order[at] else {
        unreachable!("split position always names a collective step");
    };
    let from = direct.ar_from(at);
    let ok = match kind {
        SplitSend::Sum => {
            let addr = |s: Slot| runner.slot_ptr(s);
            let op = SplitSum {
                from: from.unwrap_or_else(|| addr(step.reads[0])),
                to: addr(step.write),
                len: step.write.len,
                wire: wire(step),
                bf16: step.reads[0].form.name() == "bf16",
            };
            if send {
                grid.sum_send(op)?
            } else {
                grid.sum_wait(op)?
            }
        }
        SplitSend::GatherRows => {
            let op = gather_rows_op(runner, step, from)
                .ok_or_else(|| Capture::Err(Error::Grid("split gather-rows missing op".into())))?;
            if send {
                grid.gather_rows_send(op)?
            } else {
                grid.gather_rows_wait(op)?
            }
        }
        SplitSend::AllGather => {
            let mut widths = [0usize; 8];
            let op = all_gather_op(runner, step, from, &mut widths)
                .ok_or_else(|| Capture::Err(Error::Grid("split all-gather missing op".into())))?;
            if send {
                grid.gather_send(op)?
            } else {
                grid.gather_wait(op)?
            }
        }
        SplitSend::ReduceScatter => {
            let op = reduce_scatter_op(runner, step, from).ok_or_else(|| {
                Capture::Err(Error::Grid("split reduce-scatter missing op".into()))
            })?;
            if send {
                grid.reduce_scatter_send(op)?
            } else {
                grid.reduce_scatter_wait(op)?
            }
        }
    };
    if !ok {
        return Err(Capture::Err(Error::Grid(
            if send {
                "split collective send declined"
            } else {
                "split collective wait declined"
            }
            .into(),
        )));
    }
    Ok(())
}

fn run_wait<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    sync: &LaneSync,
    split: &SplitPlan,
    direct: &DirectPlan,
    (send_at, at, allow_fuse): (usize, usize, bool),
    grid: &mut dyn Sum,
) -> Result<bool, Capture> {
    let Some(kind) = split.sends.get(&send_at).copied() else {
        return Ok(false);
    };
    if matches!(kind, SplitSend::Sum)
        && allow_fuse
        && !sync.has_wait(at)
        && direct.write_subst(at).is_none()
        && let Some((_, mut args)) = match_add_norm_pair(runner, order, send_at, at, true)?
    {
        if let Some(p) = direct.ar_from(send_at) {
            args.from = p;
        }
        if grid.sum_wait_add_norm(args)? {
            return Ok(true);
        }
    }
    dispatch_split(runner, order, direct, kind, send_at, false, grid)?;
    Ok(false)
}

/// Per-span execution state for launching steps with split-phase overlap.
pub(super) struct StepCtx<'a, D: Device> {
    pub(super) runner: &'a Runner<D>,
    pub(super) order: &'a [(usize, Option<usize>, &'a Step)],
    pub(super) ordered: &'a [&'a Step],
    pub(super) sync: &'a LaneSync,
    pub(super) split: &'a SplitPlan,
    pub(super) direct: &'a mut DirectPlan,
    pub(super) waves: &'a mut tessera_steps::hazard::Waves,
    pub(super) stamps: Option<&'a Stamps<D>>,
    pub(super) len: usize,
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> StepCtx<'_, D> {
    fn emit_wait(
        &mut self,
        send_at: usize,
        at: usize,
        allow_fuse: bool,
        grid: &mut dyn Sum,
    ) -> Result<bool, Capture> {
        let send_rel = self.order[send_at].0;
        if let Some(st) = self.stamps.filter(|_| self.sync.active) {
            st.emit(self.runner.ctx, send_rel, marks::LANE_BEGIN)?;
        }
        grid.set_pdl(self.runner.launching.pdl && self.runner.overlaps);
        let fused = run_wait(
            self.runner,
            self.order,
            self.sync,
            self.split,
            self.direct,
            (send_at, at, allow_fuse),
            grid,
        )?;
        if let Some(st) = self.stamps {
            let mode = if self.sync.active {
                marks::LANE_END
            } else {
                marks::STEP
            };
            st.emit(self.runner.ctx, send_rel, mode)?;
        }
        Ok(fused)
    }

    /// Runs one non-staged step with split overlap and stamps.
    pub(super) fn run_step(
        &mut self,
        at: usize,
        i: usize,
        mut sums: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<usize, Capture> {
        let (rel, _, step) = self.order[at];
        let sp = step.kernel.crosses()
            || step.kernel.staged().is_some()
            || step.kernel.name() == CopyBytes::NAME
            || self.runner.resident[i]
            || self.split.wait_for(at).is_some();
        if self.waves.before(self.ordered, at, sp) {
            self.runner.ctx.barrier()?;
        }
        let mut fused_next: Option<(usize, usize)> = None;
        let mut wait_fused = false;
        if let Some(send_at) = self.split.wait_for(at)
            && let Some(grid) = sums.as_deref_mut()
        {
            wait_fused = self.emit_wait(send_at, at, true, grid)?;
            if !wait_fused && self.waves.reset(at) {
                self.runner.ctx.barrier()?;
            }
        }
        if !wait_fused {
            if let Some(st) = self.stamps.filter(|_| self.sync.active) {
                st.emit(self.runner.ctx, rel, marks::LANE_BEGIN)?;
            }
            if self.split.is_send(at)
                && let Some(grid) = sums.as_deref_mut()
            {
                grid.set_pdl(self.runner.launching.pdl && self.runner.overlaps);
                if let Some(kind) = self.split.sends.get(&at).copied() {
                    dispatch_split(self.runner, self.order, self.direct, kind, at, true, grid)?;
                }
            } else if step.kernel.crosses()
                && let Some(grid) = sums.as_deref_mut()
            {
                grid.set_pdl(self.runner.launching.pdl && self.runner.overlaps);
                fused_next = super::fuse_ar::run_cross(
                    self.runner,
                    self.order,
                    self.sync,
                    self.split,
                    self.direct,
                    at,
                    grid,
                )?;
            } else if step.kernel.name() == CopyBytes::NAME {
                self.runner.run_copy_bytes(step)?;
            } else {
                let subst = self.direct.write_subst(at);
                for (k, launch) in self.runner.base.launches(i)?.iter().enumerate() {
                    if k > 0 && self.waves.reset(at) {
                        self.runner.ctx.barrier()?;
                    }
                    self.runner.launch_with(i, k, launch, subst)?;
                }
            }
        }
        let (advance, last_rel) = fused_next.map_or((1, None), |(s, r)| (1 + s, Some(r)));
        if sp && self.waves.reset(at + advance) {
            self.runner.ctx.barrier()?;
        }
        let trailing_wait = self.split.after_wait_for(at).is_some() && sums.is_some();
        if let Some(st) = self.stamps {
            if wait_fused {
                if !self.sync.active && !trailing_wait && rel + 1 == self.len {
                    st.emit(self.runner.ctx, self.len, marks::END)?;
                }
            } else {
                let is_last = rel + 1 == self.len && !trailing_wait;
                let mode = match (self.sync.active, is_last) {
                    (true, _) => marks::LANE_END,
                    (false, true) => marks::LAST_STEP,
                    (false, false) => marks::STEP,
                };
                st.emit(self.runner.ctx, rel, mode)?;
                if !self.sync.active
                    && !trailing_wait
                    && last_rel.is_some_and(|n| n + 1 == self.len)
                {
                    st.emit(self.runner.ctx, self.len, marks::END)?;
                }
            }
        }
        if let Some(send_at) = self.split.after_wait_for(at)
            && let Some(grid) = sums
        {
            if self.waves.reset(at + 1) {
                self.runner.ctx.barrier()?;
            }
            let _ = self.emit_wait(send_at, at, false, grid)?;
            if let Some(st) = self.stamps
                && !self.sync.active
                && rel + 1 == self.len
            {
                st.emit(self.runner.ctx, self.len, marks::END)?;
            }
            if self.waves.reset(at + 1) {
                self.runner.ctx.barrier()?;
            }
        }
        Ok(advance)
    }
}

/// Matches a crossing step followed by a plain `Add` map.
pub(super) fn match_cross_add<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    r: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    sync: &LaneSync,
    direct: &DirectPlan,
    at: usize,
    is_rs: bool,
) -> Option<(usize, usize, AddNorm)> {
    let (_, Some(_), step) = order[at] else {
        return None;
    };
    let plan = &r.base.plan;
    if (is_rs && !rs_aligned(plan, step))
        || (!is_rs && (step.kernel.name() != AllReduce::NAME || step.reads.len() != 1))
    {
        return None;
    }
    let ptr = |s: Slot| r.slot_ptr(s);
    if !sync.has_wait(at + 1)
        && direct.write_subst(at + 1).is_none()
        && let Some(&(nr, Some(ni), n)) = order.get(at + 1)
        && fusable_next(r, step, n, ni, false)
        && let Some(a) = check_plain_add_with(plan, step, (step.write, false), ni, is_rs, ptr)
    {
        return Some((1, nr, a));
    }
    if !sync.has_wait(at + 1)
        && !sync.has_wait(at + 2)
        && direct.write_subst(at + 1).is_none()
        && direct.write_subst(at + 2).is_none()
        && let Some(&(_, Some(ai), an)) = order.get(at + 1)
        && let Some(&(nr, Some(ni), n)) = order.get(at + 2)
        && fusable_next(r, step, an, ai, false)
        && fusable_next(r, step, n, ni, false)
        && let Some(nar) = check_narrow_step(plan, step, ai)
        && let Some(a) = check_plain_add_with(plan, step, (nar, true), ni, is_rs, ptr)
    {
        return Some((2, nr, a));
    }
    None
}
