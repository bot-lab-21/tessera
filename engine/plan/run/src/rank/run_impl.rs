//! `Run` trait implementation forwarding through `Rank`.

use super::{Inner, Rank, carried};
use crate::{Backed, Base, Error, HostPool, Run, SavedKv, TapStageOp, TapStageOut};
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;
use tessera_codegen::Precision;
use tessera_engine_comm::Transport;
use tessera_gpukit::Platform;
use tessera_kv::Move;
use tessera_lower::{Launching, Plan};

macro_rules! fwd_run {
    (mut $f:ident($($a:ident: $t:ty),*) -> $r:ty) => {
        fn $f(&mut self, $($a: $t),*) -> $r { self.runner.run_mut().$f($($a),*) }
    };
    (ref $f:ident($($a:ident: $t:ty),*) -> $r:ty) => {
        fn $f(&self, $($a: $t),*) -> $r { self.runner.run().$f($($a),*) }
    };
}

impl<T: Transport> Run for Rank<T> {
    fn base(&self) -> &Base {
        self.runner.run().base()
    }

    fn base_mut(&mut self) -> &mut Base {
        self.runner.run_mut().base_mut()
    }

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

    fn gather(&mut self, plan: &Plan, jobs: &mut Vec<crate::kernels::Pending>) {
        self.runner.run_mut().gather(plan, jobs)
    }

    fn build(&mut self, jobs: Vec<crate::kernels::Pending>) -> Result<(), Error> {
        self.pause_if(true)?;
        self.runner.run_mut().build(jobs)
    }

    fn stage_weights(&mut self, plan: &Plan) -> Result<(), Error> {
        self.pause_if(true)?;
        self.runner.run_mut().stage_weights(plan)
    }

    fn drop_extra_weights(&mut self, base: &Plan) -> Result<(), Error> {
        self.pause_if(true)?;
        self.runner.run_mut().drop_extra_weights(base)
    }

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
    fwd_run!(ref can_sample_rows() -> bool);

    fn sample_rows(
        &mut self,
        slot: tessera_lower::Slot,
        vocab: usize,
        rows: &[crate::SampleRow],
    ) -> Result<Option<Vec<u32>>, Error> {
        self.pause_if(self.grid.as_ref().is_some_and(|g| !g.capturable()))?;
        let res = self.runner.run_mut().sample_rows(slot, vocab, rows);
        finish_sync(&mut self.queued_sums, self.grid.as_deref_mut(), res)
    }

    fn sample_rows_into(
        &mut self,
        slot: tessera_lower::Slot,
        vocab: usize,
        rows: &[crate::SampleRow],
        dst: u64,
        param_slot: (usize, usize),
    ) -> Result<bool, Error> {
        self.pause_if(self.grid.as_ref().is_some_and(|g| !g.capturable()))?;
        self.runner
            .run_mut()
            .sample_rows_into(slot, vocab, rows, dst, param_slot)
    }

    fn verify_rows(
        &mut self,
        slot: tessera_lower::Slot,
        vocab: usize,
        rows: &[crate::VerifyRow],
    ) -> Result<Option<Vec<crate::Drawn>>, Error> {
        self.pause_if(self.grid.as_ref().is_some_and(|g| !g.capturable()))?;
        let res = self.runner.run_mut().verify_rows(slot, vocab, rows);
        finish_sync(&mut self.queued_sums, self.grid.as_deref_mut(), res)
    }

    fwd_run!(mut copy_state(slot: u32, snap: u32, save: bool) -> Result<bool, Error>);
    fwd_run!(mut restore_state(dst_slot: u32, src_slot: u32, snap: u32) -> Result<bool, Error>);
    fwd_run!(mut clear_state_snaps(slot: u32, keep: &[u32]) -> ());

    /// Runs these steps. Sums wait for every rank.
    fn submit(&mut self, steps: Range<usize>) -> Result<(), Error> {
        self.run_steps(steps, true)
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

    fn check_ready(&self) -> Result<(), Error> {
        self.runner.run().check_ready()
    }

    fn address(&self, slot: tessera_lower::Slot) -> Option<u64> {
        self.runner.run().address(slot)
    }

    fn copy_from(
        &mut self,
        dst: tessera_lower::Slot,
        dst_byte_off: usize,
        src_addr: u64,
        bytes: usize,
    ) -> Result<(), Error> {
        self.runner
            .run_mut()
            .copy_from(dst, dst_byte_off, src_addr, bytes)
    }

    fn tap_stage(&mut self, op: TapStageOp<'_>) -> Result<TapStageOut, Error> {
        match op {
            TapStageOp::Alloc { slot, bytes } => {
                let local = (|| {
                    let hit = self.runner.run_mut().tap_stage(TapStageOp::Probe {
                        slot,
                        min_bytes: bytes,
                    })?;
                    if hit != TapStageOut::Done
                        && let Some(grid) = &mut self.grid
                    {
                        grid.pause()?;
                    }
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
                if votes.iter().all(|v| v.first() == Some(&1)) {
                    self.ever_staged = true;
                    return local;
                }
                if tag == 1 {
                    if let Some(grid) = &mut self.grid {
                        let _ = grid.pause();
                    }
                    let _ = self.runner.run_mut().tap_stage(TapStageOp::Drop { slot });
                }
                if votes.iter().any(|v| v.first() == Some(&2)) {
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
                if let Some(grid) = &mut self.grid {
                    grid.pause()?;
                }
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

fn finish_sync<O>(
    queued: &mut bool,
    grid: Option<&mut (dyn crate::Sum + 'static)>,
    res: Result<Option<O>, Error>,
) -> Result<Option<O>, Error> {
    match res {
        Ok(Some(out)) => {
            if std::mem::take(queued)
                && let Some(g) = grid
            {
                g.check()?;
            }
            Ok(Some(out))
        }
        Ok(None) => Ok(None),
        Err(e) => {
            if std::mem::take(queued)
                && let Some(g) = grid
            {
                let _ = g.check();
            }
            Err(e)
        }
    }
}
