//! Side-stream context KV overlap for solo DFlash speculative decoding.

use crate::launch::{
    PackedTap, agree_optional_prep, agree_runner_prep, pack_tap_jobs_at, sync_prep_with,
};
use crate::speculate::{D2dCopy, DraftCore, Drafter, TapJob, VARY};
use tessera_engine_hooks::gumbel::GumbelKey;
use tessera_engine_hooks::{Error, Hooks, TapsIn, context_bucket};
use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs};
use tessera_interp::Tensor;
use tessera_lower::{Slot, Wants};
use tessera_run::Error as RunError;
use tessera_run::slice::{OVERLAP_EV_DONE, OVERLAP_EV_TAPS, OVERLAP_LANE};
use tessera_speculate_core::dfly::fill_d2d;

/// Launches between unified-memory pressure checks.
pub(crate) const PRESSURE_CHECK_STEPS: u32 = 64;

impl DraftCore {
    /// Trims cached lowered plans under partial unified-memory pressure.
    fn trim_partial_plans(&mut self) {
        let (max_p, max_s) = tessera_run::lowered_trim_caps(false);
        if self.plans.trim_to(max_p, max_s) > 0 {
            tessera_run::trim_heap();
        }
    }

    /// Trims or wipes cached lowered plans under full unified-memory pressure.
    fn trim_full_plans(&mut self) {
        let (max_p, max_s) = tessera_run::lowered_trim_caps(true);
        if max_p == 0 {
            self.plans.clear();
        } else {
            self.plans.trim_to(max_p, max_s);
        }
        tessera_run::trim_heap();
    }

    /// Checks unified host memory periodically and evicts caches across ranks.
    pub(crate) fn maybe_trim_pressure(&mut self) -> Result<(), Error> {
        self.pressure_steps = self.pressure_steps.wrapping_add(1);
        if !self.pressure_steps.is_multiple_of(PRESSURE_CHECK_STEPS) {
            return Ok(());
        }
        match self
            .runner
            .check_memory_pressure(self.plans.len(), self.plans.total_steps())?
        {
            tessera_run::CacheTrim::None => {}
            tessera_run::CacheTrim::Partial => self.trim_partial_plans(),
            tessera_run::CacheTrim::Full => self.trim_full_plans(),
        }
        Ok(())
    }
}

/// Overlap channel isolation mode for side-lane `ctx_pre`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverlapChannel {
    /// Side-lane overlap is unavailable for this drafter.
    Disabled,
    /// Single-rank side-lane overlap.
    SingleRank,
    /// Multi-rank overlap over an isolated comm channel.
    Isolated,
    /// Multi-rank overlap sharing a capturable grid with target.
    SharedSafe,
}

/// Prepared Entry-2 (`ctx_pre`) launch awaiting target's tap-ready event.
#[derive(Clone, Copy)]
pub(crate) struct OverlapPrep {
    tap_slot: Slot,
    n_steps: usize,
    n_rows: usize,
    filled: usize,
    crosses: bool,
}

/// Async side-lane state for one `Drafter`.
#[derive(Default)]
pub(crate) struct OverlapState {
    prep: Option<OverlapPrep>,
    launched: bool,
    pending_done: bool,
}

/// Owned inputs for one prefill tap ingestion step.
pub(crate) enum PackedIngest {
    Entry0(PackedTap),
    CtxPre {
        feeds: [Option<Tensor>; 3],
        d2d: Vec<D2dCopy>,
        sizes: Vec<(tessera_graph::DimName, u64)>,
        n_new: usize,
        start: usize,
    },
}

impl Drafter {
    /// Whether this drafter graph includes the Entry-2 `ctx_pre` pass.
    pub fn has_ctx_pre(&self) -> bool {
        self.core.graph.entries.len() >= 3
    }

    /// Whether this drafter owns an isolated ranked comm channel.
    pub fn has_isolated_comm(&self) -> bool {
        self.core.runner.has_isolated_comm()
    }

    /// Active side-lane overlap channel mode for `ctx_pre`.
    pub fn overlap_channel(&self) -> OverlapChannel {
        if !self.has_ctx_pre()
            || !self.core.runner.supports_overlap()
            || self.ttt.active()
            || self.beam.enabled()
        {
            return OverlapChannel::Disabled;
        }
        if self.core.runner.plan().ranks <= 1 {
            OverlapChannel::SingleRank
        } else if self.core.runner.has_isolated_comm() {
            OverlapChannel::Isolated
        } else {
            OverlapChannel::SharedSafe
        }
    }

    /// Whether this drafter can overlap `ctx_pre` on a side lane.
    pub fn supports_overlap(&self) -> bool {
        self.overlap_channel() != OverlapChannel::Disabled
    }

    /// Waits on lane 0 for any in-flight overlapped `ctx_pre` work.
    pub fn drain_overlap(&mut self) -> Result<(), Error> {
        if self.overlap.pending_done {
            self.core.runner.wait_lane(0, OVERLAP_EV_DONE)?;
            self.overlap.pending_done = false;
        }
        self.overlap.prep = None;
        self.overlap.launched = false;
        Ok(())
    }

    /// Returns whether the last armed overlap launched.
    pub fn take_overlap_launched(&mut self) -> bool {
        self.overlap.prep = None;
        std::mem::take(&mut self.overlap.launched)
    }

    /// Maximum verify rows accepted by overlapped Entry-2 `ctx_pre`.
    pub fn overlap_rows(&self) -> usize {
        self.max_block()
            .max(self.wide_k.unwrap_or(self.draft_k) + 1)
    }

    #[cfg(test)]
    pub(crate) fn arm_tap_slot(&mut self, tap_slot: Slot, n_rows: usize, filled: usize) {
        self.overlap.prep = Some(OverlapPrep {
            tap_slot,
            n_steps: 1,
            n_rows,
            filled,
            crosses: false,
        });
    }

    /// Whether the prepared `ctx_pre` plan contains crossing collectives.
    pub fn prep_crosses(&self) -> bool {
        self.overlap.prep.is_some_and(|p| p.crosses)
    }

    #[cfg(test)]
    pub(crate) fn ctx_pre_sizes(&self, end: usize) -> Vec<(tessera_graph::DimName, u64)> {
        self.ctx_pre_sizes_rows(self.overlap_rows(), end)
    }

    pub(crate) fn ctx_pre_sizes_at(
        &self,
        rows: usize,
        ctx_bucket: u64,
    ) -> Vec<(tessera_graph::DimName, u64)> {
        let c = &self.core;
        let mut s = vec![
            (Seqs, c.slots as u64),
            (Rows, rows as u64),
            (Context, ctx_bucket),
            (Segments, 1),
        ];
        if c.graph.dims.iter().any(|d| d.name == Picks) {
            s.push((Picks, 1));
        }
        s
    }

    pub(crate) fn ctx_pre_sizes_rows(
        &self,
        rows: usize,
        end: usize,
    ) -> Vec<(tessera_graph::DimName, u64)> {
        self.ctx_pre_sizes_at(rows, context_bucket(end, self.core.context))
    }

    /// Collects Entry-2 (`ctx_pre`) warm items across prefill & deep-context buckets.
    pub(crate) fn push_ctx_pre_items(
        &self,
        buckets: &[usize],
        items: &mut Vec<crate::warm::WarmItem>,
    ) {
        if !self.has_ctx_pre() || self.ttt.active() {
            return;
        }
        let top = buckets.first().copied().unwrap_or(self.block);
        for &filled in buckets {
            let deep = filled == self.block || (filled == top && filled >= 1024);
            for c in crate::warm::warm_contexts(
                filled.saturating_add(self.block),
                self.core.context,
                deep,
            ) {
                items.push((2, Wants::NONE, self.ctx_pre_sizes_at(filled, c)));
            }
        }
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
        self.ingest_prefill_taps_with(None, slot, anchor, start, ctx_pos, taps)
    }

    /// Ingests intermediate prefill taps, voting on prep when ranked.
    pub fn ingest_prefill_taps_synced(
        &mut self,
        target: &mut dyn Hooks,
        slot: u32,
        anchor: u32,
        start: usize,
        ctx_pos: usize,
        taps: TapsIn<'_>,
    ) -> Result<(), Error> {
        self.ingest_prefill_taps_with(Some(target), slot, anchor, start, ctx_pos, taps)
    }

    /// Pre-ingests leading rows exceeding `sliding_solo_cap`.
    pub(crate) fn pre_ingest_solo<'a, 'b>(
        &mut self,
        job: &TapJob<'a>,
        blk: usize,
        mut target: Option<&mut (dyn Hooks + 'b)>,
    ) -> Result<Option<TapJob<'a>>, Error> {
        let max_rows = self.core.context.max(self.core.slots * self.max_block());
        let Some(cap) = self.sliding_solo_cap(max_rows) else {
            return Ok(None);
        };
        let Some(n_new) = job.start.checked_sub(job.ctx_pos) else {
            return Ok(None);
        };
        let width = self.tap_width();
        let has_rows = match job.taps {
            TapsIn::Host(h) => h.len() >= n_new.saturating_mul(width),
            TapsIn::Device { rows, .. } => rows >= n_new,
        };
        if n_new <= cap
            || !has_rows
            || job.slot as usize >= self.core.slots
            || job.start + blk > self.core.context
        {
            return Ok(None);
        }
        let mut pre_off = 0usize;
        while n_new - pre_off > cap {
            let sub = TapJob {
                slot: job.slot,
                anchor: job.anchor,
                start: job.ctx_pos + pre_off + cap,
                ctx_pos: job.ctx_pos + pre_off,
                taps: crate::slice_taps_in(job.taps, pre_off, cap, width),
                gumbel: None,
            };
            let packed = self.pack_ingest_taps(&sub);
            if let Some(t) = target.as_deref_mut().filter(|t| t.rank().is_some()) {
                let mut sync = |c| t.sync_min(c);
                self.exec_ingest_taps(packed, Some(&mut sync))?;
            } else {
                self.exec_ingest_taps(packed, None)?;
            }
            pre_off += cap;
        }
        let rem = n_new - pre_off;
        Ok(Some(TapJob {
            slot: job.slot,
            anchor: job.anchor,
            start: job.start,
            ctx_pos: job.ctx_pos + pre_off,
            taps: crate::slice_taps_in(job.taps, pre_off, rem, width),
            gumbel: job.gumbel,
        }))
    }

    fn ingest_prefill_taps_with(
        &mut self,
        mut target: Option<&mut dyn Hooks>,
        slot: u32,
        anchor: u32,
        start: usize,
        ctx_pos: usize,
        taps: TapsIn<'_>,
    ) -> Result<(), Error> {
        let mut job = TapJob {
            slot,
            anchor,
            start,
            ctx_pos,
            taps,
            gumbel: None,
        };
        if let Some(t) = self.pre_ingest_solo(&job, self.block, target.as_deref_mut())? {
            job = t;
        }
        let packed = self.pack_ingest_taps(&job);
        if let Some(t) = target.filter(|t| t.rank().is_some()) {
            let mut sync = |c| t.sync_min(c);
            self.exec_ingest_taps(packed, Some(&mut sync))
        } else {
            self.exec_ingest_taps(packed, None)
        }
    }

    pub(crate) fn pack_ingest_taps(&mut self, job: &TapJob<'_>) -> Result<PackedIngest, Error> {
        if !self.has_ctx_pre() || self.ttt.active() {
            let wants = self.draft_wants();
            return self
                .pack_taps_batch(std::slice::from_ref(job), wants)
                .map(PackedIngest::Entry0);
        }
        self.drain_overlap()?;
        let n_new = job.start.checked_sub(job.ctx_pos).ok_or(Error::RowPlace)?;
        if n_new == 0 {
            return Err(Error::Rows);
        }
        if job.slot as usize >= self.core.slots || job.start + self.block > self.core.context {
            return Err(Error::RowPlace);
        }
        let max_rows = self.core.context.max(self.core.slots * self.max_block());
        if n_new > max_rows {
            return Err(Error::RowPlace);
        }
        let filled = Self::tap_bucket(self.block, n_new, max_rows);
        let (tap_tensor, d2d) =
            pack_tap_jobs_at(std::slice::from_ref(job), filled, self.tap_width(), 0)?;
        let mut kv_pos: Vec<u32> = (job.ctx_pos..job.start).map(|p| p as u32).collect();
        kv_pos.resize(filled, (job.start - 1) as u32);
        let kv_slots = vec![job.slot; filled];
        let feeds = [
            tap_tensor,
            Some(Tensor::u32(vec![filled], kv_pos)),
            Some(Tensor::u32(vec![filled], kv_slots)),
        ];
        let sizes = self.ctx_pre_sizes_rows(filled, job.start + self.block);
        Ok(PackedIngest::CtxPre {
            feeds,
            d2d,
            sizes,
            n_new,
            start: job.start,
        })
    }

    pub(crate) fn exec_ingest_taps(
        &mut self,
        packed: Result<PackedIngest, Error>,
        mut sync: Option<&mut dyn FnMut(usize) -> Result<usize, Error>>,
    ) -> Result<(), Error> {
        let packed = match sync.as_deref_mut() {
            Some(f) => sync_prep_with(packed, Some(f))?,
            None => agree_runner_prep(&mut *self.core.runner, packed)?,
        };
        match packed {
            PackedIngest::Entry0(p) => {
                self.exec_taps_batch(p, sync)?;
            }
            PackedIngest::CtxPre {
                feeds,
                d2d,
                sizes,
                n_new,
                start,
            } => {
                self.core
                    .exec_entry_with(sync, 2, &feeds, &d2d, &sizes, Wants::NONE, true)?;
                self.last_entry = 2;
                self.last_wants = Wants::NONE;
                self.tap_rows += n_new as u64;
                self.max_tap_end = self.max_tap_end.max(start);
            }
        }
        Ok(())
    }

    /// Collects overlap warm items across deep contexts and wants.
    pub(crate) fn push_overlap_warm_items(
        &self,
        wants_list: &[Wants],
        items: &mut Vec<crate::warm::WarmItem>,
    ) {
        let cap = self.overlap_rows();
        if !self.supports_overlap() || cap > self.core.context {
            return;
        }
        let slots = self.core.slots;
        let max_rows = self.core.context.max(slots * self.max_block());
        let pre_cap = Self::tap_bucket(self.block, slots * cap, max_rows);
        let end = cap.saturating_add(self.max_block()).min(self.core.context);
        let contexts = crate::warm::warm_contexts(end, self.core.context, true);
        let wide_wants = self.wide_cached.then(|| self.warm_wants_entry(4, false));
        let slot_counts = crate::warm::warm_slot_counts(slots);
        let pre_rows = crate::warm::tap_buckets_desc(cap, pre_cap, max_rows);
        for &ctx in &contexts {
            for &r in pre_rows.iter().rev() {
                items.push((2, Wants::NONE, self.ctx_pre_sizes_at(r, ctx)));
            }
            for &picks in &slot_counts {
                for &wants in wants_list {
                    let q_sizes = vec![
                        (Seqs, slots as u64),
                        (Context, ctx),
                        (Segments, picks as u64),
                        (Picks, picks as u64),
                    ];
                    items.push((1, wants, q_sizes));
                }
                if let Some(ref wlist) = wide_wants {
                    for &wants in wlist {
                        let q_sizes = vec![
                            (Seqs, slots as u64),
                            (Context, ctx),
                            (Segments, picks as u64),
                            (Picks, picks as u64),
                        ];
                        items.push((4, wants, q_sizes));
                    }
                }
            }
        }
    }

    /// Prepares Entry-2 (`ctx_pre`) inputs for batched slots before verify.
    pub fn prepare_ctx_pre_batch(&mut self, spans: &[(u32, usize, usize)]) -> Result<bool, Error> {
        if !self.supports_overlap() {
            return Ok(false);
        }
        let eff_ctx = self.core.effective_ctx();
        let max_rows = self.core.context.max(self.core.slots * self.max_block());
        let (mut valid, mut total_rows, mut max_end) = (
            !spans.is_empty() && spans.len() <= self.core.slots,
            0usize,
            0usize,
        );
        if valid {
            for &(slot, d_start, n_rows) in spans {
                if n_rows == 0 || slot as usize >= self.core.slots || d_start + n_rows > eff_ctx {
                    valid = false;
                    break;
                }
                total_rows += n_rows;
                max_end = max_end.max(d_start + n_rows);
            }
            valid &= total_rows <= max_rows;
        }
        if self.core.runner.plan().ranks > 1 {
            if self.core.runner.agree_range(u64::from(valid))?.0 == 0 {
                return Ok(false);
            }
        } else if !valid {
            return Ok(false);
        }
        let filled = if spans.len() == 1 && total_rows <= self.overlap_rows() {
            self.overlap_rows()
        } else {
            Self::tap_bucket(self.block, total_rows, max_rows)
        };
        self.drain_overlap()?;
        let sizes = self.ctx_pre_sizes_rows(filled, max_end);
        match self.core.ensure_solo_pool_with(&mut None, &sizes) {
            Ok(()) => {}
            Err(Error::Run(r)) if r.is_oom() => return Ok(false),
            Err(e) => return Err(e),
        }
        let mut replanned = false;
        let prep = (|| -> Result<Option<OverlapPrep>, Error> {
            let (plan, bound) = self.core.plans.wanting_shared(
                &self.core.graph,
                2,
                Wants::NONE,
                &sizes,
                &VARY,
                &self.core.device,
            )?;
            let (inputs, n_steps, table) = (plan.inputs.clone(), plan.steps.len(), plan.table);
            let crosses = plan.steps.iter().any(|s| s.kernel.crosses());
            replanned = true;
            self.core.runner.replan_shared(plan)?;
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
            let (mut kv_pos, mut kv_slots) =
                (Vec::with_capacity(filled), Vec::with_capacity(filled));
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
            Ok(Some(OverlapPrep {
                tap_slot: inputs[0],
                n_steps,
                n_rows: total_rows,
                filled,
                crosses,
            }))
        })();
        if prep.is_err() && !replanned {
            let _ = self.core.runner.abort_replan();
        }
        self.overlap.prep = agree_optional_prep(&mut *self.core.runner, prep)?;
        Ok(self.overlap.prep.is_some())
    }

    /// Prepares Entry-2 (`ctx_pre`) inputs before target verify launches.
    pub fn prepare_ctx_pre(
        &mut self,
        slot: u32,
        d_start: usize,
        n_rows: usize,
    ) -> Result<bool, Error> {
        if !self.supports_overlap() {
            return Ok(false);
        }
        let cap = self.overlap_rows();
        let ok = n_rows <= cap && d_start + cap <= self.core.effective_ctx();
        if self.core.runner.plan().ranks > 1 {
            if self.core.runner.agree_range(u64::from(ok))?.0 == 0 {
                return Ok(false);
            }
        } else if !ok {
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
        let gumbels = vec![None; jobs.len()];
        self.run_cached_batch_coupled(jobs, &gumbels, wants)
    }

    /// Runs Entry 1 for batched slots with optional device Gumbel.
    pub fn run_cached_batch_coupled(
        &mut self,
        jobs: &[(u32, u32, usize)],
        gumbels: &[Option<GumbelKey>],
        wants: Wants,
    ) -> Result<Vec<Slot>, Error> {
        self.run_cached_batch_wide(jobs, gumbels, wants, false)
    }

    /// Runs cached KV batch on narrow or wide entry.
    pub fn run_cached_batch_wide(
        &mut self,
        jobs: &[(u32, u32, usize)],
        gumbels: &[Option<GumbelKey>],
        wants: Wants,
        wide: bool,
    ) -> Result<Vec<Slot>, Error> {
        let (entry, blk, dk) = match (wide, self.wide_cached, self.wide_block, self.wide_k) {
            (true, true, Some(wb), Some(wk)) => (4, wb, wk),
            _ => (1, self.block, self.draft_k),
        };
        let prep = (|| -> Result<_, Error> {
            if jobs.is_empty() || jobs.len() > self.core.slots {
                return Err(Error::Rows);
            }
            let mut max_end = 0usize;
            for &(slot, _, d_start) in jobs {
                if slot as usize >= self.core.slots || d_start + blk > self.core.context {
                    return Err(Error::RowPlace);
                }
                max_end = max_end.max(d_start + blk);
            }
            let total_blk = jobs.len() * blk;
            let (mut block_tokens, mut block_pos) =
                (Vec::with_capacity(total_blk), Vec::with_capacity(total_blk));
            let (mut block_slots, mut attend_pos) =
                (Vec::with_capacity(total_blk), Vec::with_capacity(total_blk));
            for &(slot, anchor, d_start) in jobs {
                block_tokens.push(anchor);
                block_tokens.extend(std::iter::repeat_n(self.mask_token, blk - 1));
                let end_p = (d_start + blk - 1) as u32;
                for p in d_start..d_start + blk {
                    let pu = p as u32;
                    block_pos.push(pu);
                    block_slots.push(slot);
                    attend_pos.push(if self.causal { pu } else { end_p });
                }
            }
            let feeds = self.build_block_feeds(
                (block_tokens, block_pos, block_slots, attend_pos),
                jobs.iter().map(|&(_, anchor, _)| anchor),
                None,
                (entry, wants),
                gumbels,
            )?;
            let picks = jobs.len() as u64;
            let sizes = [
                (Seqs, self.core.slots as u64),
                (Context, context_bucket(max_end, self.core.context)),
                (Segments, picks),
                (Picks, picks),
            ];
            Ok((feeds, sizes))
        })();
        let (feeds, sizes) = agree_runner_prep(&mut *self.core.runner, prep)?;
        let slots = self
            .core
            .exec_entry_with(None, entry, &feeds, &[], &sizes, wants, true)?;
        self.last_entry = entry;
        self.last_wants = wants;
        self.last_k = dk;
        if entry == 4 {
            self.wide_launches += 1;
        }
        Ok(slots)
    }

    pub(crate) fn pack_taps_batch_wide(
        &mut self,
        jobs: &[TapJob<'_>],
        wants: Wants,
        wide: bool,
    ) -> Result<PackedTap, Error> {
        let (entry, blk, dk) = match (wide, self.wide_block, self.wide_k) {
            (true, Some(wb), Some(wk)) => (3, wb, wk),
            _ => (0, self.block, self.draft_k),
        };
        if jobs.is_empty() || jobs.len() > self.core.slots {
            return Err(Error::Rows);
        }
        let (mut total_new, mut max_end, mut max_start) = (0usize, 0usize, 0usize);
        for job in jobs {
            let n_new = job.start.checked_sub(job.ctx_pos).ok_or(Error::RowPlace)?;
            if n_new == 0 {
                return Err(Error::Rows);
            }
            if job.slot as usize >= self.core.slots || job.start + blk > self.core.context {
                return Err(Error::RowPlace);
            }
            (total_new, max_start, max_end) = (
                total_new + n_new,
                max_start.max(job.start),
                max_end.max(job.start + blk),
            );
        }
        let max_rows = self.core.context.max(self.core.slots * self.max_block());
        if total_new > max_rows {
            return Err(Error::RowPlace);
        }
        let filled = Self::tap_bucket(blk, total_new, max_rows);
        let (total_blk, kv_len) = (jobs.len() * blk, filled + jobs.len() * blk);
        let (mut kv_pos, mut kv_slots) = (Vec::with_capacity(kv_len), Vec::with_capacity(kv_len));
        for job in jobs {
            kv_pos.extend((job.ctx_pos..job.start).map(|p| p as u32));
            kv_slots.extend(std::iter::repeat_n(job.slot, job.start - job.ctx_pos));
        }
        let last = jobs.last().expect("non-empty jobs");
        kv_pos.resize(filled, (last.start - 1) as u32);
        kv_slots.resize(filled, last.slot);
        let (mut block_tokens, mut block_pos) =
            (Vec::with_capacity(total_blk), Vec::with_capacity(total_blk));
        let (mut block_slots, mut attend_pos) =
            (Vec::with_capacity(total_blk), Vec::with_capacity(total_blk));
        for job in jobs {
            block_tokens.push(job.anchor);
            block_tokens.extend(std::iter::repeat_n(self.mask_token, blk - 1));
            let end_p = (job.start + blk - 1) as u32;
            for p in job.start..job.start + blk {
                let pu = p as u32;
                block_pos.push(pu);
                block_slots.push(job.slot);
                kv_pos.push(pu);
                kv_slots.push(job.slot);
                attend_pos.push(if self.causal { pu } else { end_p });
            }
        }
        let (tap_tensor, d2d) = crate::launch::pack_tap_jobs(jobs, filled, self.tap_width())?;
        let keys: Vec<Option<GumbelKey>> = jobs.iter().map(|j| j.gumbel).collect();
        let feeds = self.build_block_feeds(
            (block_tokens, block_pos, block_slots, attend_pos),
            jobs.iter().map(|j| j.anchor),
            Some((tap_tensor, kv_pos, kv_slots)),
            (entry, wants),
            &keys,
        )?;
        let sizes = [
            (Seqs, self.core.slots as u64),
            (Rows, filled as u64),
            (Context, context_bucket(max_end, self.core.context)),
            (Segments, jobs.len() as u64),
            (Picks, jobs.len() as u64),
        ];
        let pairs = jobs.iter().map(|j| (j.slot, j.anchor)).collect();
        Ok(PackedTap {
            entry,
            draft_k: dk,
            feeds,
            d2d,
            sizes,
            wants,
            pairs,
            total_new: total_new as u64,
            max_start,
        })
    }

    pub(crate) fn build_block_feeds(
        &mut self,
        blk: (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>),
        anchor_ids: impl ExactSizeIterator<Item = u32>,
        taps: Option<(Option<Tensor>, Vec<u32>, Vec<u32>)>,
        gumbel_ctx: (usize, Wants),
        keys: &[Option<GumbelKey>],
    ) -> Result<Vec<Option<Tensor>>, Error> {
        let (tokens, pos, slots, attend) = blk;
        let total = tokens.len();
        let ple = self.ple.fill(self.comm.as_mut(), &tokens, total)?;
        self.drain_overlap()?;
        let anchors = self.d2t.anchors(anchor_ids)?;
        let mut feeds = Vec::with_capacity(10);
        feeds.push(Some(Tensor::u32(vec![total], tokens)));
        match taps {
            Some((tap_tensor, kv_pos, kv_slots)) => {
                let kv_len = kv_pos.len();
                feeds.extend([
                    Some(Tensor::u32(vec![total], pos)),
                    Some(Tensor::u32(vec![total], slots)),
                    Some(self.attend_bound_tensor(attend)),
                    tap_tensor,
                    Some(Tensor::u32(vec![kv_len], kv_pos)),
                    Some(Tensor::u32(vec![kv_len], kv_slots)),
                ]);
            }
            None => {
                feeds.extend([
                    Some(Tensor::u32(vec![total], pos.clone())),
                    Some(Tensor::u32(vec![total], slots.clone())),
                    Some(self.attend_bound_tensor(attend)),
                    Some(Tensor::u32(vec![total], pos)),
                    Some(Tensor::u32(vec![total], slots)),
                ]);
            }
        }
        self.push_tail_feeds(&mut feeds, ple, anchors, gumbel_ctx, keys);
        Ok(feeds)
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

    pub fn run_taps(
        &mut self,
        slot: u32,
        anchor: u32,
        start: usize,
        ctx_pos: usize,
        taps: TapsIn<'_>,
        wants: Wants,
    ) -> Result<Vec<Slot>, Error> {
        let job = TapJob {
            slot,
            anchor,
            start,
            ctx_pos,
            taps,
            gumbel: None,
        };
        self.run_taps_batch(&[job], wants)
    }

    pub fn run_taps_batch(
        &mut self,
        jobs: &[TapJob<'_>],
        wants: Wants,
    ) -> Result<Vec<Slot>, Error> {
        self.run_taps_batch_wide(jobs, wants, false)
    }

    /// Runs batched tap jobs on narrow or wide entry.
    pub fn run_taps_batch_wide(
        &mut self,
        jobs: &[TapJob<'_>],
        wants: Wants,
        wide: bool,
    ) -> Result<Vec<Slot>, Error> {
        let blk = match (wide, self.wide_block, self.wide_k) {
            (true, Some(wb), Some(_)) => wb,
            _ => self.block,
        };
        let tail = match jobs {
            [job] => self.pre_ingest_solo(job, blk, None)?,
            _ => None,
        };
        let jobs = match &tail {
            Some(t) => std::slice::from_ref(t),
            None => jobs,
        };
        let packed = self.pack_taps_batch_wide(jobs, wants, wide);
        let packed = agree_runner_prep(&mut *self.core.runner, packed)?;
        self.exec_taps_batch(packed, None)
    }
}
