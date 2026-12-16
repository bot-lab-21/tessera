//! Side-stream context KV overlap for solo DFlash speculative decoding.

use crate::launch::{pack_gumbel_params, pack_tap_jobs_at};
use crate::speculate::{D2dCopy, Drafter, TapJob, VARY};
use tessera_engine_hooks::gumbel::GumbelKey;
use tessera_engine_hooks::{Error, TapsIn, context_bucket};
use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs};
use tessera_graph::Role;
use tessera_interp::Tensor;
use tessera_lower::{Slot, Wants};
use tessera_run::Error as RunError;
use tessera_run::slice::{OVERLAP_EV_DONE, OVERLAP_EV_TAPS, OVERLAP_LANE};
use tessera_speculate_core::dfly::fill_d2d;

/// Prepared Entry-2 (`ctx_pre`) launch awaiting target's tap-ready event.
#[derive(Clone, Copy)]
pub(crate) struct OverlapPrep {
    tap_slot: Slot,
    n_steps: usize,
    n_rows: usize,
}

/// Async side-lane state for one `Drafter`.
#[derive(Default)]
pub(crate) struct OverlapState {
    pub(crate) dedicated_sum: bool,
    prep: Option<OverlapPrep>,
    launched: bool,
    pending_done: bool,
}

impl Drafter {
    /// Marks whether this drafter owns its own sum grid.
    pub fn set_dedicated_sum(&mut self, dedicated: bool) {
        self.overlap.dedicated_sum = dedicated;
    }

    /// Whether this drafter graph includes the Entry-2 `ctx_pre` pass.
    pub fn has_ctx_pre(&self) -> bool {
        self.core.graph.entries.len() >= 3
    }

    /// Whether this drafter can overlap `ctx_pre` on a side lane.
    pub fn supports_overlap(&self) -> bool {
        self.has_ctx_pre()
            && self.core.runner.supports_overlap()
            && (self.comm.is_none() || self.overlap.dedicated_sum)
            && !self.ttt.active()
            && !self.beam.enabled()
    }

    /// Waits on lane 0 for any in-flight overlapped `ctx_pre` work.
    pub fn drain_overlap(&mut self) -> Result<(), Error> {
        self.overlap.prep = None;
        self.overlap.launched = false;
        if self.overlap.pending_done {
            self.overlap.pending_done = false;
            self.core.runner.wait_lane(0, OVERLAP_EV_DONE)?;
        }
        Ok(())
    }

    /// Returns whether the last armed overlap launched.
    pub fn take_overlap_launched(&mut self) -> bool {
        self.overlap.prep = None;
        std::mem::take(&mut self.overlap.launched)
    }

    pub(crate) fn ctx_pre_sizes(&self, end: usize) -> Vec<(tessera_graph::DimName, u64)> {
        self.ctx_pre_sizes_rows(self.block, end)
    }

    pub(crate) fn ctx_pre_sizes_rows(
        &self,
        rows: usize,
        end: usize,
    ) -> Vec<(tessera_graph::DimName, u64)> {
        let c = &self.core;
        let mut s = vec![
            (Seqs, c.slots as u64),
            (Rows, rows as u64),
            (Context, context_bucket(end, c.context)),
            (Segments, 1),
        ];
        if c.graph.dims.iter().any(|d| d.name == Picks) {
            s.push((Picks, 1));
        }
        s
    }

    /// Warms Entry-2 (`ctx_pre`) plans across intermediate prefill row buckets.
    pub(crate) fn warm_ctx_pre_buckets(&mut self, buckets: &[usize]) -> Result<(), Error> {
        if !self.has_ctx_pre() || self.ttt.active() {
            return Ok(());
        }
        for &filled in buckets {
            let sizes = self.ctx_pre_sizes_rows(filled, filled.saturating_add(self.block));
            let c = &mut self.core;
            let (p2, _) = c
                .plans
                .wanting(&c.graph, 2, Wants::NONE, &sizes, &VARY, &c.device)?;
            c.runner.replan(p2)?;
        }
        Ok(())
    }

    /// Ingests intermediate prefill taps via Entry-2 when available.
    pub fn ingest_prefill_taps(
        &mut self,
        slot: u32,
        anchor: u32,
        start: usize,
        ctx_pos: usize,
        taps: TapsIn<'_>,
    ) -> Result<(), Error> {
        if !self.has_ctx_pre() || self.ttt.active() {
            let wants = self.draft_wants();
            self.run_taps(slot, anchor, start, ctx_pos, taps, wants)?;
            return Ok(());
        }
        self.drain_overlap()?;
        let n_new = start.checked_sub(ctx_pos).ok_or(Error::RowPlace)?;
        if n_new == 0 {
            return Err(Error::Rows);
        }
        if slot as usize >= self.core.slots || start + self.block > self.core.context {
            return Err(Error::RowPlace);
        }
        let max_rows = self.core.context.max(self.core.slots * self.block);
        if n_new > max_rows {
            return Err(Error::RowPlace);
        }
        let filled = Self::tap_bucket(self.block, n_new, max_rows);
        let job = TapJob {
            slot,
            anchor,
            start,
            ctx_pos,
            taps,
            gumbel: None,
        };
        let (tap_tensor, d2d) = pack_tap_jobs_at(&[job], filled, self.tap_width(), 0)?;
        let mut kv_pos: Vec<u32> = (ctx_pos..start).map(|p| p as u32).collect();
        kv_pos.resize(filled, (start - 1) as u32);
        let kv_slots = vec![slot; filled];
        let feeds = [
            tap_tensor,
            Some(Tensor::u32(vec![filled], kv_pos)),
            Some(Tensor::u32(vec![filled], kv_slots)),
        ];
        let sizes = self.ctx_pre_sizes_rows(filled, start + self.block);
        self.core
            .exec_entry(2, &feeds, &d2d, &sizes, Wants::NONE, true)?;
        self.last_entry = 2;
        self.last_wants = Wants::NONE;
        self.tap_rows += n_new as u64;
        self.max_tap_end = self.max_tap_end.max(start);
        Ok(())
    }

    /// Warms Entry 1 and Entry 2 plans for overlap.
    pub(crate) fn warm_overlap(&mut self) -> Result<(), Error> {
        if !self.supports_overlap() {
            return Ok(());
        }
        let end = self.block.saturating_mul(2).min(self.core.context);
        let pre_sizes = self.ctx_pre_sizes(end);
        let c = &mut self.core;
        let (p2, _) = c
            .plans
            .wanting(&c.graph, 2, Wants::NONE, &pre_sizes, &VARY, &c.device)?;
        c.runner.replan(p2)?;
        let wants = self.draft_wants();
        let q_sizes = [
            (Seqs, self.core.slots as u64),
            (Context, context_bucket(end, self.core.context)),
            (Segments, 1),
            (Picks, 1),
        ];
        let c = &mut self.core;
        let (p1, _) = c
            .plans
            .wanting(&c.graph, 1, wants, &q_sizes, &VARY, &c.device)?;
        Ok(c.runner.replan(p1)?)
    }

    /// Prepares Entry-2 (`ctx_pre`) inputs before target verify launches.
    pub fn prepare_ctx_pre(
        &mut self,
        slot: u32,
        d_start: usize,
        n_rows: usize,
    ) -> Result<bool, Error> {
        if !self.supports_overlap()
            || n_rows == 0
            || n_rows > self.block
            || slot as usize >= self.core.slots
            || d_start + self.block > self.core.context
        {
            return Ok(false);
        }
        self.drain_overlap()?;
        let end = d_start + self.block;
        self.core.ensure_solo_pool(end)?;
        let sizes = self.ctx_pre_sizes(end);
        let (plan, bound) = self.core.plans.wanting(
            &self.core.graph,
            2,
            Wants::NONE,
            &sizes,
            &VARY,
            &self.core.device,
        )?;
        let (inputs, n_steps, table) = (plan.inputs.clone(), plan.steps.len(), plan.table);
        match self.core.runner.replan(plan) {
            Ok(()) => {}
            Err(RunError::OverBudget { .. }) => return Ok(false),
            Err(e) => return Err(e.into()),
        }
        if let (Some(table), Some(lanes)) = (table, self.core.lanes.as_mut()) {
            for (offset, bytes) in lanes.take_dirty() {
                self.core
                    .runner
                    .held_mut()
                    .upload_at(table, offset, &bytes)?;
            }
        }
        self.core.runner.bind_all(&bound);
        if inputs.len() != 3 {
            return Err(RunError::InputCount.into());
        }
        let mut kv_pos = Vec::with_capacity(self.block);
        kv_pos.extend((d_start..d_start + n_rows).map(|p| p as u32));
        kv_pos.resize(self.block, (d_start + n_rows - 1) as u32);
        let kv_slots = vec![slot; self.block];
        self.core
            .runner
            .write(inputs[1], Tensor::u32(vec![self.block], kv_pos).view())?;
        self.core
            .runner
            .write(inputs[2], Tensor::u32(vec![self.block], kv_slots).view())?;
        self.overlap.prep = Some(OverlapPrep {
            tap_slot: inputs[0],
            n_steps,
            n_rows,
        });
        Ok(true)
    }

    /// Queues the prepared `ctx_pre` pass on `OVERLAP_LANE`.
    pub fn queue_ctx_pre(&mut self, tap_addr: u64) -> Result<(), Error> {
        let Some(prep) = self.overlap.prep.take() else {
            return Ok(());
        };
        let plain4 = prep.tap_slot.form.block() == 1 && prep.tap_slot.form.bytes(1) == 4;
        if !plain4 || self.block * self.tap_width() > prep.tap_slot.len {
            return Err(RunError::InputShape(0).into());
        }
        let copy = D2dCopy {
            input: 0,
            src: tap_addr,
            dst_row: 0,
            rows: prep.n_rows,
            pad_to: self.block,
            width: self.tap_width(),
        };
        self.core.runner.set_lane(OVERLAP_LANE);
        let res = (|| -> Result<(), Error> {
            self.core.runner.wait_lane(OVERLAP_LANE, OVERLAP_EV_TAPS)?;
            fill_d2d(&mut *self.core.runner, prep.tap_slot, copy)?;
            self.core.runner.queue(0..prep.n_steps)?;
            self.core
                .runner
                .record_lane(OVERLAP_LANE, OVERLAP_EV_DONE)?;
            Ok(())
        })();
        self.core.runner.set_lane(0);
        res?;
        self.overlap.launched = true;
        self.overlap.pending_done = true;
        Ok(())
    }

    /// Runs Entry 1 after context KV is cached.
    pub fn run_cached_query(
        &mut self,
        slot: u32,
        anchor: u32,
        d_start: usize,
        wants: Wants,
    ) -> Result<Vec<Slot>, Error> {
        self.run_cached_query_coupled(slot, anchor, d_start, None, wants)
    }

    /// Runs Entry 1 with cached KV and optional device Gumbel.
    pub fn run_cached_query_coupled(
        &mut self,
        slot: u32,
        anchor: u32,
        d_start: usize,
        gumbel: Option<GumbelKey>,
        wants: Wants,
    ) -> Result<Vec<Slot>, Error> {
        if slot as usize >= self.core.slots || d_start + self.block > self.core.context {
            return Err(Error::RowPlace);
        }
        self.drain_overlap()?;
        let mut block_tokens = Vec::with_capacity(self.block);
        block_tokens.push(anchor);
        block_tokens.extend(std::iter::repeat_n(self.mask_token, self.block - 1));
        let end_p = (d_start + self.block - 1) as u32;
        let block_pos: Vec<u32> = (d_start..d_start + self.block).map(|p| p as u32).collect();
        let block_slots = vec![slot; self.block];
        let attend_pos: Vec<u32> = if self.causal {
            block_pos.clone()
        } else {
            vec![end_p; self.block]
        };
        let ple = self
            .ple
            .fill(self.comm.as_mut(), &block_tokens, self.block)?;
        let anchors = self.d2t.anchors(std::iter::once(anchor))?;
        let mut feeds = Vec::with_capacity(9);
        feeds.extend([
            Some(Tensor::u32(vec![self.block], block_tokens)),
            Some(Tensor::u32(vec![self.block], block_pos.clone())),
            Some(Tensor::u32(vec![self.block], block_slots.clone())),
            Some(Tensor::u32(vec![self.block], attend_pos)),
            Some(Tensor::u32(vec![self.block], block_pos)),
            Some(Tensor::u32(vec![self.block], block_slots)),
        ]);
        if let Some(p) = ple {
            feeds.push(Some(p));
        }
        if let Some(a) = anchors {
            feeds.push(Some(a));
        }
        if self.gumbel_port {
            let keys = [gumbel];
            let use_device =
                !self.entry_wants_role(1, wants, Role::Logits) && self.device_gumbel_ok(&keys);
            feeds.push(Some(pack_gumbel_params(&keys, use_device)));
        }
        let sizes = [
            (Seqs, self.core.slots as u64),
            (
                Context,
                context_bucket(d_start + self.block, self.core.context),
            ),
            (Segments, 1),
            (Picks, 1),
        ];
        let slots = self.core.exec_entry(1, &feeds, &[], &sizes, wants, true)?;
        self.last_entry = 1;
        self.last_wants = wants;
        Ok(slots)
    }
}
