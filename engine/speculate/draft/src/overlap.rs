//! Side-stream context KV overlap for solo DFlash speculative decoding.

use crate::launch::pack_tap_jobs_at;
use crate::speculate::{D2dCopy, Drafter, TapJob, VARY};
use tessera_engine_hooks::{Error, TapsIn, context_bucket};
use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs};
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
    filled: usize,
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

    #[cfg(test)]
    pub(crate) fn ctx_pre_sizes(&self, end: usize) -> Vec<(tessera_graph::DimName, u64)> {
        self.ctx_pre_sizes_rows(self.block, end)
    }

    #[cfg(test)]
    pub(crate) fn arm_tap_slot(&mut self, tap_slot: Slot, n_rows: usize, filled: usize) {
        self.overlap.prep = Some(OverlapPrep {
            tap_slot,
            n_steps: 1,
            n_rows,
            filled,
        });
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
        let slots = self.core.slots;
        let max_rows = self.core.context.max(slots * self.block);
        let end = self.block.saturating_mul(2).min(self.core.context);
        let pre_cap = Self::tap_bucket(self.block, slots * self.block, max_rows);
        let mut r = self.block;
        loop {
            let pre_sizes = self.ctx_pre_sizes_rows(r, end);
            let c = &mut self.core;
            let (p2, _) =
                c.plans
                    .wanting(&c.graph, 2, Wants::NONE, &pre_sizes, &VARY, &c.device)?;
            c.runner.replan(p2)?;
            if r >= pre_cap {
                break;
            }
            r = (r * 2).min(pre_cap);
        }
        let wants = self.draft_wants();
        for picks in 1..=slots {
            let q_sizes = [
                (Seqs, slots as u64),
                (Context, context_bucket(end, self.core.context)),
                (Segments, picks as u64),
                (Picks, picks as u64),
            ];
            let c = &mut self.core;
            let (p1, _) = c
                .plans
                .wanting(&c.graph, 1, wants, &q_sizes, &VARY, &c.device)?;
            c.runner.replan(p1)?;
        }
        Ok(())
    }

    /// Prepares Entry-2 (`ctx_pre`) inputs for batched slots before verify.
    pub fn prepare_ctx_pre_batch(&mut self, spans: &[(u32, usize, usize)]) -> Result<bool, Error> {
        if !self.supports_overlap() || spans.is_empty() || spans.len() > self.core.slots {
            return Ok(false);
        }
        let (mut total_rows, mut max_end) = (0usize, 0usize);
        for &(slot, d_start, n_rows) in spans {
            if n_rows == 0
                || slot as usize >= self.core.slots
                || d_start + n_rows > self.core.context
                || d_start + self.block > self.core.context
            {
                return Ok(false);
            }
            total_rows += n_rows;
            max_end = max_end.max((d_start + n_rows.max(self.block)).min(self.core.context));
        }
        let max_rows = self.core.context.max(self.core.slots * self.block);
        if total_rows == 0 || total_rows > max_rows {
            return Ok(false);
        }
        let filled = Self::tap_bucket(self.block, total_rows, max_rows);
        self.drain_overlap()?;
        self.core.ensure_solo_pool(max_end)?;
        let sizes = self.ctx_pre_sizes_rows(filled, max_end);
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
        let (mut kv_pos, mut kv_slots) = (Vec::with_capacity(filled), Vec::with_capacity(filled));
        for &(slot, d_start, n_rows) in spans {
            kv_pos.extend((d_start..d_start + n_rows).map(|p| p as u32));
            kv_slots.extend(std::iter::repeat_n(slot, n_rows));
        }
        let &(last_slot, last_start, last_n) = spans.last().expect("non-empty spans");
        kv_pos.resize(filled, (last_start + last_n - 1) as u32);
        kv_slots.resize(filled, last_slot);
        self.core
            .runner
            .write(inputs[1], Tensor::u32(vec![filled], kv_pos).view())?;
        self.core
            .runner
            .write(inputs[2], Tensor::u32(vec![filled], kv_slots).view())?;
        self.overlap.prep = Some(OverlapPrep {
            tap_slot: inputs[0],
            n_steps,
            n_rows: total_rows,
            filled,
        });
        Ok(true)
    }

    /// Prepares Entry-2 (`ctx_pre`) inputs before target verify launches.
    pub fn prepare_ctx_pre(
        &mut self,
        slot: u32,
        d_start: usize,
        n_rows: usize,
    ) -> Result<bool, Error> {
        if n_rows > self.block {
            return Ok(false);
        }
        self.prepare_ctx_pre_batch(&[(slot, d_start, n_rows)])
    }

    /// Queues the prepared `ctx_pre` pass on `OVERLAP_LANE`.
    pub fn queue_ctx_pre(&mut self, tap_addr: u64, elem_bytes: usize) -> Result<(), Error> {
        let Some(prep) = self.overlap.prep.take() else {
            return Ok(());
        };
        let plain =
            prep.tap_slot.form.block() == 1 && matches!(prep.tap_slot.form.name(), "f32" | "bf16");
        if !plain || prep.tap_slot.form.bytes(1) != elem_bytes {
            return Ok(());
        }
        if prep.filled * self.tap_width() > prep.tap_slot.len {
            return Err(RunError::InputShape(0).into());
        }
        let copy = D2dCopy {
            input: 0,
            src: tap_addr,
            dst_row: 0,
            rows: prep.n_rows,
            pad_to: prep.filled,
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

    /// Runs Entry 1 for batched slots with cached context KV.
    pub fn run_cached_query_batch(
        &mut self,
        jobs: &[(u32, u32, usize)],
        wants: Wants,
    ) -> Result<Vec<Slot>, Error> {
        if jobs.is_empty() || jobs.len() > self.core.slots {
            return Err(Error::Rows);
        }
        let mut max_end = 0usize;
        for &(slot, _, d_start) in jobs {
            if slot as usize >= self.core.slots || d_start + self.block > self.core.context {
                return Err(Error::RowPlace);
            }
            max_end = max_end.max(d_start + self.block);
        }
        self.drain_overlap()?;
        let total_blk = jobs.len() * self.block;
        let (mut block_tokens, mut block_pos) =
            (Vec::with_capacity(total_blk), Vec::with_capacity(total_blk));
        let (mut block_slots, mut attend_pos) =
            (Vec::with_capacity(total_blk), Vec::with_capacity(total_blk));
        for &(slot, anchor, d_start) in jobs {
            block_tokens.push(anchor);
            block_tokens.extend(std::iter::repeat_n(self.mask_token, self.block - 1));
            let end_p = (d_start + self.block - 1) as u32;
            for p in d_start..d_start + self.block {
                let pu = p as u32;
                block_pos.push(pu);
                block_slots.push(slot);
                attend_pos.push(if self.causal { pu } else { end_p });
            }
        }
        let ple = self
            .ple
            .fill(self.comm.as_mut(), &block_tokens, total_blk)?;
        let anchors = self
            .d2t
            .anchors(jobs.iter().map(|&(_, anchor, _)| anchor))?;
        let mut feeds = Vec::with_capacity(8);
        feeds.extend([
            Some(Tensor::u32(vec![total_blk], block_tokens)),
            Some(Tensor::u32(vec![total_blk], block_pos.clone())),
            Some(Tensor::u32(vec![total_blk], block_slots.clone())),
            Some(Tensor::u32(vec![total_blk], attend_pos)),
            Some(Tensor::u32(vec![total_blk], block_pos)),
            Some(Tensor::u32(vec![total_blk], block_slots)),
        ]);
        if let Some(p) = ple {
            feeds.push(Some(p));
        }
        if let Some(a) = anchors {
            feeds.push(Some(a));
        }
        let picks = jobs.len() as u64;
        let sizes = [
            (Seqs, self.core.slots as u64),
            (Context, context_bucket(max_end, self.core.context)),
            (Segments, picks),
            (Picks, picks),
        ];
        let slots = self.core.exec_entry(1, &feeds, &[], &sizes, wants, true)?;
        self.last_entry = 1;
        self.last_wants = wants;
        Ok(slots)
    }

    /// Runs Entry 1 after context KV is cached.
    pub fn run_cached_query(
        &mut self,
        slot: u32,
        anchor: u32,
        d_start: usize,
        wants: Wants,
    ) -> Result<Vec<Slot>, Error> {
        self.run_cached_query_batch(&[(slot, anchor, d_start)], wants)
    }
}
