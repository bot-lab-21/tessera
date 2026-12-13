//! `Run` trait implementation forwarding through `Rank`.

use super::{Inner, Rank, carried, gathered, gathered_rows, summed, summed_slice, wire};
use crate::{Backed, Base, Error, HostPool, Run, SavedKv, TapStageOp, TapStageOut};
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;
use tessera_codegen::Precision;
use tessera_engine_comm::Transport;
use tessera_gpukit::Platform;
use tessera_kv::Move;
use tessera_lower::kernels::{AllGather, GatherRows, ReduceScatter};
use tessera_lower::{Launching, Plan, Step};
use tessera_mem::{DType, Tensor};

const VOTE_HEAD: [u8; 6] = [0xFE, 0x54, 0x53, 0x56, 0x4F, 0x54];

pub(super) fn vote_frame(tag: u8) -> [u8; 7] {
    let [a, b, c, d, e, f] = VOTE_HEAD;
    [a, b, c, d, e, f, tag]
}

pub(super) fn is_vote(v: &[u8]) -> bool {
    v.len() == 7 && v[..6] == VOTE_HEAD && v[6] <= 2
}

impl<T: Transport> Rank<T> {
    fn sum_wait_barrier(&self, step: &Step) -> bool {
        self.base().profile.is_some()
            && !matches!(step.kernel.name(), AllGather::NAME | GatherRows::NAME)
    }

    fn abort_data(&mut self) {
        if self.transport.ranks() > 1 {
            let _ = self.transport.exchange(&[]);
        }
    }

    pub(super) fn exchange_data(&mut self, bytes: &[u8]) -> Result<Vec<Vec<u8>>, Error> {
        match self.transport.exchange(bytes) {
            Ok(parts) => Ok(parts),
            Err(e @ tessera_engine_comm::Error::Fit(_)) => {
                self.abort_data();
                Err(e.into())
            }
            Err(e) => Err(e.into()),
        }
    }

    /// Aborts one pending host-transport cross so peers exit together.
    fn abort_host_cross(&mut self, step: &Step) {
        if self.transport.ranks() <= 1 {
            return;
        }
        let payload: &[u8] = if self.sum_wait_barrier(step) {
            &[2]
        } else {
            &[]
        };
        let _ = self.transport.exchange(payload);
    }

    /// Runs one crossing step over host transport.
    pub(super) fn host_cross(&mut self, step: &Step) -> Result<(), Error> {
        match step.kernel.name() {
            AllGather::NAME => self.exchange_gather(step, false),
            GatherRows::NAME => self.exchange_gather(step, true),
            ReduceScatter::NAME => {
                let start = step.kernel.sizes()[0];
                let Some(end) = start.checked_add(step.write.len) else {
                    self.abort_host_cross(step);
                    return Err(Error::RankOrder);
                };
                self.exchange_sum(step, "reduce_scatter", Some(start..end))
            }
            _ => self.exchange_sum(step, "all_reduce", None),
        }
    }

    fn exchange_sum(
        &mut self,
        step: &Step,
        tag: &str,
        slice: Option<Range<usize>>,
    ) -> Result<(), Error> {
        let start = Instant::now();
        let part = match self.runner.run().read(step.reads[0]) {
            Ok(p) => p,
            Err(e) => {
                self.abort_host_cross(step);
                return Err(e);
            }
        };
        let dtype = part.dtype();
        let mut at = self.lap(&format!("{tag}: read"), start);
        if self.base().profile.is_some() {
            let wait_votes = self.transport.exchange(&[])?;
            if wait_votes.iter().any(|v| !v.is_empty()) {
                return Err(Error::RankOrder);
            }
            at = self.lap(&format!("{tag}: wait"), at);
        }
        let elem = dtype.bytes();
        let expected = part.bytes().len();
        if !matches!(dtype, DType::F32 | DType::Bf16)
            || expected == 0
            || elem == 0
            || !expected.is_multiple_of(elem)
        {
            self.abort_data();
            return Err(Error::RankOrder);
        }
        let parts = self.exchange_data(part.bytes())?;
        at = self.lap(&format!("{tag}: transfer"), at);
        if parts.iter().any(|p| p.len() != expected || is_vote(p)) {
            return Err(Error::RankOrder);
        }
        let count = expected / elem;
        let parts: Vec<Vec<f32>> = parts
            .iter()
            .map(|p| {
                Tensor::from_bytes(vec![count], dtype, p)
                    .view()
                    .to_f32()
                    .expect("floats")
            })
            .collect();
        let wire = wire(step);
        let iter = parts.iter().map(Vec::as_slice);
        let sum = match slice {
            Some(range) => {
                if range.end > count || range.len() != step.write.len {
                    return Err(Error::RankOrder);
                }
                summed_slice(iter, range, |x| wire.round(x))
            }
            None => {
                if count != step.write.len {
                    return Err(Error::RankOrder);
                }
                summed(iter, |x| wire.round(x))
            }
        };
        let sum = match step.write.form.name() {
            "bf16" => {
                let raw: Vec<u8> = sum
                    .into_iter()
                    .flat_map(|x| tessera_graph::Bf16::from(x).0.to_le_bytes())
                    .collect();
                Tensor::from_bytes(vec![step.write.len], DType::Bf16, &raw)
            }
            _ => Tensor::f32(vec![step.write.len], sum),
        };
        self.runner.run_mut().write(step.write, sum.view())?;
        self.lap(&format!("{tag}: sum"), at);
        self.lap(tag, start);
        Ok(())
    }

    fn exchange_gather(&mut self, step: &Step, by_rows: bool) -> Result<(), Error> {
        let start = Instant::now();
        let part = match self.runner.run().read(step.reads[0]) {
            Ok(p) => p,
            Err(e) => {
                self.abort_host_cross(step);
                return Err(e);
            }
        };
        if part.bytes().is_empty() || is_vote(part.bytes()) {
            self.abort_data();
            return Err(Error::RankOrder);
        }
        let parts = self.exchange_data(part.bytes())?;
        if parts.iter().any(|p| p.is_empty() || is_vote(p)) {
            return Err(Error::RankOrder);
        }
        let elem = part.dtype().bytes();
        let unit = if by_rows {
            (elem > 0).then_some(elem)
        } else {
            step.kernel.sizes()[0].checked_mul(elem).filter(|&u| u > 0)
        };
        let want = step.write.len.checked_mul(elem);
        let total: usize = parts.iter().map(Vec::len).sum();
        let Some((unit, want)) = unit.zip(want) else {
            return Err(Error::RankOrder);
        };
        if total != want || !parts.iter().all(|p| p.len().is_multiple_of(unit)) {
            return Err(Error::RankOrder);
        }
        let bytes = if by_rows {
            gathered_rows(&parts)
        } else {
            gathered(&parts, step.kernel.sizes()[0])
        };
        let whole = Tensor::from_bytes(vec![step.write.len], part.dtype(), &bytes);
        self.runner.run_mut().write(step.write, whole.view())?;
        self.lap(if by_rows { "gather_rows" } else { "all_gather" }, start);
        Ok(())
    }
}

macro_rules! fwd_run {
    (mut $f:ident($($a:ident: $t:ty),*) -> $r:ty) => {
        fn $f(&mut self, $($a: $t),*) -> $r { self.runner.run_mut().$f($($a),*) }
    };
    (ref $f:ident($($a:ident: $t:ty),*) -> $r:ty) => {
        fn $f(&self, $($a: $t),*) -> $r { self.runner.run().$f($($a),*) }
    };
    (pause $f:ident($($a:ident: $t:ty),*) -> $r:ty) => {
        fn $f(&mut self, $($a: $t),*) -> $r { self.pause_if(true)?; self.runner.run_mut().$f($($a),*) }
    };
}

impl<T: Transport> Run for Rank<T> {
    fwd_run!(ref base() -> &Base);
    fwd_run!(mut base_mut() -> &mut Base);
    fn replan(&mut self, plan: &Plan) -> Result<(), Error> {
        let res = carried(plan, self.grid.as_deref()).and_then(|()| match &mut self.runner {
            Inner::Device(dev) => dev.replan_with(plan, self.grid.as_deref_mut()),
            Inner::Plain(r) => r.replan(plan),
        });
        self.agree_replan(res)
    }
    fn replan_shared(&mut self, plan: Arc<Plan>) -> Result<(), Error> {
        let res = carried(&plan, self.grid.as_deref()).and_then(|()| match &mut self.runner {
            Inner::Device(dev) => dev.replan_shared_with(plan, self.grid.as_deref_mut()),
            Inner::Plain(r) => r.replan_shared(plan),
        });
        self.agree_replan(res)
    }
    fwd_run!(mut gather(plan: &Plan, jobs: &mut Vec<crate::kernels::Pending>) -> ());
    fwd_run!(pause build(jobs: Vec<crate::kernels::Pending>) -> Result<(), Error>);
    fwd_run!(pause stage_weights(plan: &Plan) -> Result<(), Error>);
    fwd_run!(pause drop_extra_weights(base: &Plan) -> Result<(), Error>);
    fn upload_weight(&mut self, w: u32, s: tessera_lower::Slot, b: &[u8]) -> Result<(), Error> {
        self.pause_if(crate::held::is_var_weight(s.form.name()))?;
        self.runner.run_mut().upload_weight(w, s, b)
    }

    fn upload_held_weight(
        &mut self,
        w: u32,
        p: Option<u8>,
        s: tessera_lower::Slot,
        n: usize,
        b: &[u8],
    ) -> Result<(), Error> {
        self.pause_if(p.is_none() && crate::held::is_var_weight(s.form.name()))?;
        self.runner.run_mut().upload_held_weight(w, p, s, n, b)
    }

    fwd_run!(mut download_kept_pages(p: &[u32], g: usize, dst: &mut [u8]) -> Result<bool, Error>);
    fwd_run!(mut upload_kept_pages(p: &[u32], g: usize, src: &[u8]) -> Result<bool, Error>);

    fn open_host_kv(&mut self, pages: usize, page: usize, by: Backed) -> Result<HostPool, Error> {
        let _ = self.pause_if(true);
        self.runner.run_mut().open_host_kv(pages, page, by)
    }

    fn take_host_kv(&mut self) -> Option<SavedKv> {
        let _ = self.pause_if(true);
        self.runner.run_mut().take_host_kv()
    }

    fwd_run!(mut stash_host_kv(pool: Option<SavedKv>) -> ());
    fwd_run!(mut move_kv_pages(kind: Move, pairs: &[(u32, u32)]) -> Result<bool, Error>);
    fwd_run!(mut copy_state(slot: u32, snap: u32, save: bool) -> Result<bool, Error>);
    fwd_run!(mut restore_state(dst_slot: u32, src_slot: u32, snap: u32) -> Result<bool, Error>);
    fwd_run!(ref has_state_snap(dst: u32, src: u32, snap: u32) -> bool);
    fwd_run!(mut clear_state_snaps(slot: u32, keep: &[u32]) -> ());

    fn trim_caches(&mut self) -> Result<(), Error> {
        match &mut self.runner {
            Inner::Device(dev) => dev.trim_caches_with(self.grid.as_deref_mut()),
            Inner::Plain(r) => r.trim_caches(),
        }
    }

    fn check_memory_pressure(&mut self, has_plans: bool) -> Result<bool, Error> {
        if self.any_integrated == Some(false) {
            return Ok(false);
        }
        let integrated = self.runner.run().platform().integrated;
        let local = match &self.runner {
            Inner::Device(dev) => dev.has_cache_pressure(has_plans),
            Inner::Plain(_) => false,
        };
        let trim = if self.transport.ranks() <= 1 {
            self.any_integrated = Some(integrated);
            local
        } else {
            let vote = u8::from(integrated) | (u8::from(local) << 1);
            let votes = self.transport.exchange(&[vote])?;
            let any_int = votes.iter().any(|v| v.first().is_some_and(|b| b & 1 != 0));
            self.any_integrated = Some(any_int);
            votes.iter().any(|v| v.first().is_some_and(|b| b & 2 != 0))
        };
        if !trim {
            return Ok(false);
        }
        let res = self.trim_caches();
        if self.transport.ranks() <= 1 {
            res?;
            return Ok(true);
        }
        let err = u8::from(res.is_err());
        let votes = self.transport.exchange(&[err])?;
        if votes.iter().any(|v| v.first() == Some(&1)) {
            return match res {
                Err(e) => Err(e),
                Ok(()) => Err(Error::RankOrder),
            };
        }
        Ok(true)
    }

    /// Runs these steps. Sums wait for every rank.
    fn submit(&mut self, steps: Range<usize>) -> Result<(), Error> {
        self.run_steps(steps, true)
    }
    fn agree_prep(&mut self, res: Result<(), Error>) -> Result<(), Error> {
        self.agree_outcome(res)
    }
    fn agree_range(&mut self, v: u64) -> Result<(u64, u64), Error> {
        self.agree_range(v)
    }
    fn agree_bytes(&mut self, bytes: &[u8]) -> Result<bool, Error> {
        self.agree_bytes(bytes)
    }
    /// Queues steps without trailing sync when using a device grid.
    fn queue(&mut self, steps: Range<usize>) -> Result<(), Error> {
        self.run_steps(steps, false)
    }
    fn supports_overlap(&self) -> bool {
        self.runner.run().supports_overlap()
            && (self.transport.ranks() <= 1 || self.grid.as_ref().is_some_and(|g| g.capturable()))
    }
    fwd_run!(mut set_lane(lane: u8) -> ());
    fwd_run!(mut record_lane(lane: u8, slot: usize) -> Result<(), Error>);
    fwd_run!(mut wait_lane(lane: u8, slot: usize) -> Result<(), Error>);
    fwd_run!(ref check_ready() -> Result<(), Error>);
    fwd_run!(ref address(slot: tessera_lower::Slot) -> Option<u64>);
    fwd_run!(mut copy_from(dst: tessera_lower::Slot, off: usize, src: u64, n: usize) -> Result<(), Error>);

    fn tap_stage(&mut self, op: TapStageOp<'_>) -> Result<TapStageOut, Error> {
        match op {
            TapStageOp::Alloc { slot, bytes } => {
                let local = (|| {
                    let hit = self.runner.run_mut().tap_stage(TapStageOp::Probe {
                        slot,
                        min_bytes: bytes,
                    })?;
                    self.pause_if(hit != TapStageOut::Done)?;
                    self.runner.run_mut().tap_stage(op)
                })();
                if self.transport.ranks() <= 1 {
                    return local;
                }
                let tag = match &local {
                    Ok(TapStageOut::Addr { .. }) => 1u8,
                    Ok(_) | Err(Error::OverBudget { .. }) => 0,
                    Err(_) => 2,
                };
                let votes = self.transport.exchange(&[tag])?;
                if votes.iter().all(|v| v.as_slice() == [1]) {
                    self.ever_staged = true;
                    return local;
                }
                if tag == 1 {
                    if let Some(grid) = &mut self.grid {
                        let _ = grid.pause();
                    }
                    let _ = self.runner.run_mut().tap_stage(TapStageOp::Drop { slot });
                }
                if votes
                    .iter()
                    .any(|v| v.as_slice() != [0] && v.as_slice() != [1])
                {
                    return match local {
                        Err(e) if !matches!(e, Error::OverBudget { .. }) => Err(e),
                        _ => Err(Error::RankOrder),
                    };
                }
                return Ok(TapStageOut::Unsupported);
            }
            TapStageOp::Drop { slot } => {
                let has = self
                    .runner
                    .run_mut()
                    .tap_stage(TapStageOp::Probe { slot, min_bytes: 0 })?;
                if has != TapStageOut::Done {
                    return Ok(TapStageOut::Done);
                }
                self.pause_if(true)?;
            }
            TapStageOp::Copy { .. } => {
                let res = self.runner.run_mut().tap_stage(op);
                let vote = match &res {
                    Ok(_) => Ok(()),
                    Err(Error::OverBudget { planned, budget }) => Err(Error::OverBudget {
                        planned: *planned,
                        budget: *budget,
                    }),
                    Err(_) => Err(Error::RankOrder),
                };
                return match self.agree_outcome(vote) {
                    Ok(()) => res,
                    Err(e @ Error::OverBudget { .. }) => match res {
                        Err(local @ Error::OverBudget { .. }) => Err(local),
                        _ => Err(e),
                    },
                    Err(e) => match res {
                        Err(local) if !matches!(local, Error::OverBudget { .. }) => Err(local),
                        _ => Err(e),
                    },
                };
            }
            _ => {}
        }
        self.runner.run_mut().tap_stage(op)
    }

    fn launching(&mut self, how: Launching) {
        self.pdl = how.pdl;
        if let Some(grid) = &mut self.grid {
            let _ = grid.pause();
            grid.set_pdl(how.pdl);
        }
        self.runner.run_mut().launching(how)
    }

    fwd_run!(mut knobs(knobs: &tessera_lower::Knobs, chip: &str) -> ());
    fwd_run!(mut persist(grid: Box<dyn crate::Grid>) -> Result<(), Error>);
    fwd_run!(mut profiling(on: bool) -> ());
    fwd_run!(mut take_profile() -> Option<crate::Profile>);
    fn repeat(&mut self, step: usize, times: usize) -> Result<f64, Error> {
        if self.runner.run().plan().steps[step].kernel.crosses() {
            let start = Instant::now();
            for _ in 0..times {
                self.submit(step..step + 1)?;
            }
            return Ok(start.elapsed().as_secs_f64() / times.max(1) as f64);
        }
        self.runner.run_mut().repeat(step, times)
    }
    fn clocked(&mut self, steps: Range<usize>) -> Result<Option<f64>, Error> {
        let has_cross = steps
            .clone()
            .any(|i| self.runner.run().plan().steps[i].kernel.crosses());
        if !has_cross {
            return self.runner.run_mut().clocked(steps);
        }
        self.submit(steps).map(|_| None)
    }
    fwd_run!(mut refresh() -> Result<Vec<crate::Reload>, Error>);
    fwd_run!(ref dump() -> Result<Vec<std::path::PathBuf>, Error>);
    fwd_run!(mut marks(step: usize) -> Result<Option<crate::Marks>, Error>);
    fwd_run!(ref step_attrs(step: usize) -> Option<tessera_gpukit::device::KernelAttrs>);
    fwd_run!(ref device() -> String);
    fwd_run!(ref compiled() -> (usize, usize));
    fwd_run!(ref platform() -> Platform);
    fwd_run!(ref precision() -> Precision);
}
