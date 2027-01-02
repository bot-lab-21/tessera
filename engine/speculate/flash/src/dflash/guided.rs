//! Guided prefill, fast-forwarding verify, and DFlash tap sync.

use super::{DFlash, DFlashJob, DFlashPre, DFlashRound, DFlashSeq};
use crate::guided_wire::{
    PrefillOut, run_guided_head, settle_guided_anchor, sync_head, sync_prefill,
};
use crate::spec_len::{BatchSkip, SkipEvent, SpecStats};
use std::time::Instant;
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{Allowed, Error, Hooks, TapsBuf, TapsIn, TokenLogprob};
use tessera_lower::Wants;
use tessera_speculate::round::{
    ActiveSeq, KeepRule, Prefill, Round, RoundEnd, fixed_batch_stats, long_queue_rows,
    observe_verified, settle_batch, sync_batch_plan,
};
use tessera_speculate_core::adaptive::predict_batch_drafts;
use tessera_speculate_core::adaptive::taps_slice;
use tessera_speculate_core::dflash_beam::chain_refill_seed;
use tessera_speculate_core::follow::{
    agree_slot_drafts, agree_sums_u32s, agree_taps, fnv_u32, span, sync_adopt,
};
use tessera_speculate_draft::{ChunkTaps, Drafter, TapJob};

pub(super) fn is_sampled_final(s: &Prefill<DFlashPre>) -> bool {
    (!s.request.fast_greedy() || s.d.guided.is_some()) && s.rem() == 1
}

/// Moves device-staged taps to the host. True when any moved.
pub(super) fn spill_stages(
    active: &mut [DFlashSeq],
    drafter: &mut Drafter,
    tap_w: usize,
) -> Result<bool, Error> {
    let mut spilled = false;
    for item in active {
        if item.d.skip.staged.is_device() {
            item.d.skip.staged.drain_host(drafter.runner_mut(), tap_w)?;
            drafter.note_stage(item.d.skip.take_stats());
            spilled = true;
        }
        item.d.skip.staged.drop_device(drafter.runner_mut())?;
    }
    Ok(spilled)
}

/// Taps of DFlash draft jobs: staged, host or raw rows.
pub(super) struct DFlashTaps<'r> {
    pub(super) active: &'r mut [DFlashSeq],
    pub(super) host: Option<Vec<f32>>,
    pub(super) raw: &'r TapsBuf,
    pub(super) tap_w: usize,
    pub(super) target: &'r mut dyn Hooks,
}

impl ChunkTaps<DFlashJob> for DFlashTaps<'_> {
    fn tap_job<'b>(&'b self, j: &DFlashJob) -> TapJob<'b> {
        let tap_w = self.tap_w;
        let taps = if j.use_pending {
            let staged = &self.active[j.active_idx].d.skip.staged;
            staged.as_in().expect("staged taps")
        } else if let Some(buf) = &self.host {
            let lo = j.tap_row_off * tap_w;
            TapsIn::Host(&buf[lo..lo + j.commit * tap_w])
        } else {
            taps_slice(self.raw, j.tap_row_off, j.commit, tap_w)
        };
        TapJob {
            slot: j.slot,
            anchor: j.anchor,
            start: j.d_new,
            ctx_pos: j.d_old,
            taps,
            gumbel: j.gumbel,
        }
    }

    fn retry(&mut self, drafter: &mut Drafter, rest: &[DFlashJob]) -> Result<bool, Error> {
        if !spill_stages(self.active, drafter, self.tap_w)? {
            return Ok(false);
        }
        if self.host.is_none() && rest.iter().any(|j| !j.use_pending) {
            self.host = BatchSkip::host_taps(true, self.raw, None, self.target.runner())?;
        }
        Ok(true)
    }

    fn sync_min(&mut self, code: usize) -> Result<usize, Error> {
        if self.target.rank().is_some() {
            self.target.sync_min(code)
        } else {
            Ok(code)
        }
    }

    fn sync<U>(&mut self, res: Result<U, Error>) -> Result<U, Error> {
        sync_adopt(self.target, res)
    }
}

/// Guided and chained DFlash steps on the shared round.
pub(crate) trait GuidedRound {
    fn fixed_slot_stats(
        &self,
        jobs: &[DFlashJob],
        finished: Option<&[bool]>,
    ) -> (usize, usize, f64);
    fn choose_wide(&self, jobs: &[DFlashJob], finished: Option<&[bool]>) -> bool;
    fn prefill_sampled_finals(&mut self) -> Result<usize, Error>;
    fn prefill_sampler(&self, seq: &mut Prefill<DFlashPre>) -> Sampler;
    fn settle_guided_prefill(
        &mut self,
        seq: Prefill<DFlashPre>,
        sampler: Sampler,
        anchor_lp: (u32, Option<TokenLogprob>),
    ) -> (ActiveSeq, usize, bool, PrefillOut);
    fn sync_d_base(&mut self, idx: usize, old_start: usize) -> (usize, bool);
    fn queue_draft_job(
        &mut self,
        idx: usize,
        at: (usize, usize, usize),
        spec: (usize, usize),
        raw_taps: &TapsBuf,
        cached_host: &mut Option<Vec<f32>>,
    ) -> Result<Option<DFlashJob>, Error>;
    fn stage_skipped_taps(
        &mut self,
        idx: usize,
        old_start: usize,
        raw_taps: &TapsBuf,
        cached_host: &mut Option<Vec<f32>>,
        rows: (usize, usize),
    ) -> Result<(), Error>;
    fn drain_long_queue(&mut self, q_cap: usize) -> Result<bool, Error>;
    fn chain_draft_blocks(
        &mut self,
        jobs: &[DFlashJob],
        raw: &mut [(Vec<u32>, Option<Vec<f32>>)],
        finished: Option<&[bool]>,
        live: usize,
    ) -> Result<usize, Error>;
    fn verify_and_draft_guided(&mut self) -> Result<(), Error>;
}

impl<'a> GuidedRound for Round<'a, DFlash<'a>> {
    fn fixed_slot_stats(
        &self,
        jobs: &[DFlashJob],
        finished: Option<&[bool]>,
    ) -> (usize, usize, f64) {
        let mut in_jobs = vec![false; self.active.len()];
        jobs.iter().for_each(|j| in_jobs[j.active_idx] = true);
        fixed_batch_stats(
            &self.cfg,
            &self.active,
            self.core.max_ctx,
            &in_jobs,
            finished,
        )
    }

    /// Picks wide vs narrow draft block for `jobs`.
    fn choose_wide(&self, jobs: &[DFlashJob], finished: Option<&[bool]>) -> bool {
        let drafter = &*self.draft.drafter;
        let (Some(wb), Some(wk)) = (drafter.wide_block(), drafter.wide_draft_k()) else {
            return false;
        };
        let narrow_k = drafter.draft_k();
        if self.draft.wide_conf >= 100
            || drafter.ttt_enabled()
            || drafter.beam_enabled()
            || self.cfg.spec_len.max_k() <= narrow_k
            || jobs.is_empty()
            || jobs.iter().any(|j| j.d_new + wb > self.draft.draft_ctx)
            || !jobs.iter().any(|j| j.avail > narrow_k)
        {
            return false;
        }
        if self.draft.wide_conf == 0 || !self.cfg.spec_len.is_adaptive() {
            return true;
        }
        let thresh = self.draft.wide_conf as f64 / 100.0;
        let fixed = self.fixed_slot_stats(jobs, finished);
        if jobs.len() == 1 && fixed.1 == 0 {
            let it = &self.active[jobs[0].active_idx];
            return it.spec.choose(None, jobs[0].avail.min(wk), wk) > narrow_k
                && it.spec.rate(narrow_k) >= thresh;
        }
        let items: Vec<_> = jobs
            .iter()
            .map(|j| {
                let it = &self.active[j.active_idx];
                (&it.rates, &it.spec, j.avail.min(wk), None)
            })
            .collect();
        predict_batch_drafts(&self.cfg.adaptive, fixed, &items)
            .into_iter()
            .zip(jobs)
            .any(|(k, j)| k > narrow_k && self.active[j.active_idx].spec.rate(narrow_k) >= thresh)
    }

    /// Finishes final-row prefills for sampled or guided requests.
    fn prefill_sampled_finals(&mut self) -> Result<usize, Error> {
        let (mut ready, rest): (Vec<_>, Vec<_>) =
            self.prefilling.drain(..).partition(is_sampled_final);
        self.prefilling = rest.into();
        ready.sort_by_key(|s| s.slot);
        let mut rows = Vec::with_capacity(ready.len());
        ready
            .iter()
            .for_each(|s| span(&mut rows, s.slot, s.pos, [s.request.tokens[s.pos]]));
        let picks: Vec<u32> = (0..rows.len() as u32).collect();
        if let Err(err) = self.ensure_pages(&rows) {
            let retryable = matches!(
                err,
                Error::Kept(tessera_kv::Error::NoRoom(_) | tessera_kv::Error::TierFull)
            );
            for s in ready.into_iter().rev() {
                if retryable {
                    self.prefilling.push_front(s);
                } else {
                    self.drop_prefill_slot(s.slot);
                }
            }
            return Err(err);
        }
        let any_guided = ready.iter().any(|s| s.d.guided.is_some());
        let (lead, ranked) = (
            crate::is_lead(&*self.core.target),
            self.core.target.rank().is_some(),
        );
        let head = if any_guided {
            let lead_head = if lead {
                let words = self.core.target.words();
                let rules: Vec<_> = ready
                    .iter()
                    .map(|s| {
                        s.d.guided
                            .as_ref()
                            .map_or_else(|| (Allowed::Any, Vec::new()), |g| g.greedy_next(words))
                    })
                    .collect();
                let dev_greedy = ready.iter().all(|s| s.request.fast_greedy())
                    && rules.iter().all(|r| self.core.target.on_device(r));
                dev_greedy
                    .then(|| self.core.target.head_of(&rules))
                    .transpose()
            } else {
                Ok(None)
            };
            let synced = sync_adopt(self.core.target, lead_head).and_then(|h| {
                if ranked {
                    sync_head(self.core.target, h)
                } else {
                    Ok(h)
                }
            });
            match synced {
                Ok(h) => h,
                Err(err) => {
                    for s in ready {
                        self.drop_prefill_slot(s.slot);
                    }
                    return Err(err);
                }
            }
        } else {
            None
        };
        let dev_greedy = head.is_some();
        let launched = if let Some(head) = head {
            self.core
                .target
                .launch_local(&rows, &picks, head, true, false)
                .map(|(ids, t)| (ids, Vec::new(), 0, t.expect("taps")))
        } else {
            self.core
                .target
                .logits_local(&rows, &picks, true, false)
                .map(|(l, v, t)| (Vec::new(), l, v, t.expect("taps")))
        };
        let (ids, mut logits, vocab, raw_taps) = match sync_adopt(self.core.target, launched)
            .and_then(|(ids, l, v, mut t)| {
                agree_taps(self.core.target, &mut t, self.cfg.tap_width).map(|()| (ids, l, v, t))
            }) {
            Ok(out) => out,
            Err(err) => {
                for s in ready {
                    self.drop_prefill_slot(s.slot);
                }
                return Err(err);
            }
        };
        let (mut jobs, mut cached_host) = (Vec::with_capacity(ready.len()), None);
        type ReadyAct = (ActiveSeq, usize, (usize, usize, usize), bool);
        let mut ready_acts: Vec<ReadyAct> = Vec::with_capacity(ready.len());
        if !lead && any_guided {
            let mut wire = match sync_prefill(self.core.target, &[]) {
                Ok(Some(w)) => w.into_iter(),
                res => {
                    for s in ready {
                        self.drop_prefill_slot(s.slot);
                    }
                    return Err(res.err().unwrap_or(Error::Wire));
                }
            };
            let mut iter = ready.into_iter().enumerate();
            while let Some((i, mut seq)) = iter.next() {
                let (pos0, tap_start) = (seq.pos, seq.pos.max(seq.d.d_base));
                let at = (tap_start, i, usize::from(tap_start == pos0));
                let mut sampler = self.prefill_sampler(&mut seq);
                if let Some(mut guided) = seq.d.guided.take() {
                    let Some(o) = wire.next() else {
                        self.drop_prefill_slot(seq.slot);
                        for (_, rem) in iter {
                            self.drop_prefill_slot(rem.slot);
                        }
                        for (act, ..) in ready_acts {
                            self.drop_prefill_slot(act.slot);
                        }
                        return Err(Error::Wire);
                    };
                    fnv_u32(&mut self.core.hash, o.anchor);
                    sampler.set_cursor(o.cursor);
                    sampler.saw(&[o.anchor]);
                    sampler.saw(&o.queue);
                    guided.set_remote(o.queue, o.can_spec);
                    let (n, d_base) = (seq.request.tokens.len(), seq.d.d_base);
                    let history = seq.request.tokens.clone();
                    let mut act = ActiveSeq::fresh(
                        seq.slot,
                        seq.request,
                        seq.sink,
                        history,
                        (n, o.anchor),
                        sampler,
                    );
                    (act.emitted, act.guided) = (o.emitted, Some(guided));
                    ready_acts.push((act, d_base, at, o.done));
                } else {
                    let anchor = if dev_greedy {
                        (ids[i], None)
                    } else {
                        sampler.draw_lp(
                            &mut logits[i * vocab..(i + 1) * vocab],
                            None,
                            &[],
                            seq.request.logprobs,
                        )
                    };
                    if let Some((act, pre)) = self.accept(seq, sampler, anchor) {
                        ready_acts.push((act, pre.d_base, at, false));
                    }
                }
            }
            if wire.next().is_some() {
                for (act, ..) in ready_acts {
                    self.drop_prefill_slot(act.slot);
                }
                return Err(Error::Wire);
            }
        } else {
            let mut wire = Vec::new();
            for (i, mut seq) in ready.into_iter().enumerate() {
                let (pos0, tap_start) = (seq.pos, seq.pos.max(seq.d.d_base));
                let at = (tap_start, i, usize::from(tap_start == pos0));
                let mut sampler = self.prefill_sampler(&mut seq);
                let anchor = if dev_greedy {
                    (ids[i], None)
                } else if let Some(g) = &seq.d.guided {
                    let next = g.next();
                    sampler.draw_lp_held(
                        &mut logits[i * vocab..(i + 1) * vocab],
                        Some(&next.0),
                        &next.1,
                        (&seq.request.stop, g.min_left()),
                        seq.request.logprobs,
                    )
                } else {
                    sampler.draw_lp(
                        &mut logits[i * vocab..(i + 1) * vocab],
                        None,
                        &[],
                        seq.request.logprobs,
                    )
                };
                if seq.d.guided.is_some() {
                    let (act, d_base, ended, out) =
                        self.settle_guided_prefill(seq, sampler, anchor);
                    if ranked {
                        wire.push(out);
                    }
                    ready_acts.push((act, d_base, at, ended));
                } else if let Some((act, pre)) = self.accept(seq, sampler, anchor) {
                    ready_acts.push((act, pre.d_base, at, false));
                }
            }
            if any_guided
                && ranked
                && let Err(err) = sync_prefill(self.core.target, &wire)
            {
                for (act, ..) in ready_acts {
                    self.drop_prefill_slot(act.slot);
                }
                return Err(err);
            }
        }
        if let Err(err) = agree_sums_u32s(self.core.target, &[self.core.hash]) {
            for (act, ..) in ready_acts {
                self.drop_prefill_slot(act.slot);
            }
            return Err(err);
        }
        let mut iter = ready_acts.into_iter();
        while let Some((act, d_base, at, ended)) = iter.next() {
            if ended {
                let len = act.history.len();
                self.free_slot(act.slot, act.history, len);
            } else {
                let slot = act.slot;
                let res = self.activate_prefill(act, d_base, at, &raw_taps, &mut cached_host);
                match sync_adopt(self.core.target, res) {
                    Ok(job) => jobs.extend(job),
                    Err(err) => {
                        if !self.active.iter().any(|a| a.seq.slot == slot) {
                            self.drop_prefill_slot(slot);
                        }
                        for (rem, ..) in iter {
                            self.drop_prefill_slot(rem.slot);
                        }
                        return Err(err);
                    }
                }
            }
        }
        self.run_draft_jobs(jobs, &raw_taps, cached_host, None)?;
        Ok(rows.len())
    }

    fn prefill_sampler(&self, seq: &mut Prefill<DFlashPre>) -> Sampler {
        seq.d.sampler.take().unwrap_or_else(|| {
            Sampler::of(&seq.request)
                .with_gumbel(self.core.gumbel_coupled)
                .with_draft_temp_cap(self.core.draft_temp_cap())
                .with_residual(self.core.residual_verify)
        })
    }

    fn settle_guided_prefill(
        &mut self,
        mut seq: Prefill<DFlashPre>,
        mut sampler: Sampler,
        anchor_lp: (u32, Option<TokenLogprob>),
    ) -> (ActiveSeq, usize, bool, PrefillOut) {
        let mut guided = seq.d.guided.take().expect("guided prefill");
        let (anchor, n) = (anchor_lp.0, seq.request.tokens.len());
        let (mut emitted, mut cancelled) = (seq.d.emitted, seq.d.cancelled);
        let done = settle_guided_anchor(
            &mut guided,
            &seq.request,
            (&mut seq.sink, &mut sampler),
            anchor_lp,
            (&mut emitted, &mut cancelled),
            (n, self.core.max_ctx, &mut self.core.hash),
        );
        let can_spec = guided.can_speculate(self.core.target, !seq.request.fast_greedy());
        let out = PrefillOut {
            anchor,
            emitted,
            done: done.is_some(),
            can_spec,
            queue: guided.queue().to_vec(),
            cursor: sampler.cursor(),
        };
        let ended = done.is_some() || (self.core.target.rank().is_none() && cancelled);
        let history = seq.request.tokens.clone();
        let mut act = ActiveSeq::fresh(
            seq.slot,
            seq.request,
            seq.sink,
            history,
            (n, anchor),
            sampler,
        );
        (act.emitted, act.cancelled, act.guided) = (emitted, cancelled, Some(guided));
        (act, seq.d.d_base, ended, out)
    }

    fn sync_d_base(&mut self, idx: usize, old_start: usize) -> (usize, bool) {
        let (block, draft_ctx) = (self.draft.block, self.draft.draft_ctx);
        let item = &mut self.active[idx];
        let synced = old_start >= item.d.d_base
            && item.d.skip.d_ctx_pos + item.d.skip.staged.rows(self.cfg.tap_width)
                == old_start - item.d.d_base;
        if !synced || item.seq.start - item.d.d_base + block > draft_ctx {
            item.d.d_base = old_start;
            item.d.skip.rebase(self.draft.drafter.runner_mut());
        }
        let d_new = item.seq.start - item.d.d_base;
        (d_new, d_new + block <= draft_ctx)
    }

    fn queue_draft_job(
        &mut self,
        idx: usize,
        (old_start, off, commit): (usize, usize, usize),
        (spec_n, spec_acc): (usize, usize),
        raw_taps: &TapsBuf,
        cached_host: &mut Option<Vec<f32>>,
    ) -> Result<Option<DFlashJob>, Error> {
        let bcap = self
            .core
            .target
            .bounded_chunk_cap(self.active[idx].seq.slot)
            .unwrap_or(usize::MAX);
        let avail = self.active[idx]
            .seq
            .room(self.core.max_ctx)
            .min(bcap.saturating_sub(1));
        if bcap <= 1 {
            self.stage_skipped_taps(idx, old_start, raw_taps, cached_host, (off, commit))?;
            return Ok(None);
        }
        let batch = self.active.len() > 1;
        let item = &mut self.active[idx];
        let verified = if batch {
            SkipEvent::VerifiedBatch(&item.spec, avail, spec_n, spec_acc)
        } else {
            SkipEvent::Verified(&item.spec, avail, spec_n, spec_acc)
        };
        item.d.skip.state.step(verified);
        let (d_new, fits) = self.sync_d_base(idx, old_start);
        let fits = fits && !self.core.draft_off;
        let slim = self
            .core
            .suffix_room(&self.active[idx].seq, self.active.len());
        let byp = self.try_bypass(idx, (slim, fits), raw_taps, cached_host, (off, commit));
        if sync_adopt(self.core.target, byp)? {
            return Ok(None);
        }
        let item = &mut self.active[idx];
        let staged = item.d.skip.stage_next_mode(
            &item.spec,
            avail,
            (old_start - item.d.d_base, fits, batch),
            raw_taps,
            cached_host,
            self.draft.drafter.runner_mut(),
            self.core.target.runner(),
            (off, commit, self.cfg.tap_width),
        );
        let staged = sync_adopt(self.core.target, staged)?;
        let item = &mut self.active[idx];
        self.draft.drafter.note_stage(item.d.skip.take_stats());
        let Some((d_old, use_pending)) = staged else {
            if fits && avail > 0 && crate::is_lead(&*self.core.target) {
                SpecStats::record_skip();
            }
            item.seq.drafts.clear();
            item.d.last_lp = None;
            item.d.pending_tree = None;
            return Ok(None);
        };
        Ok(Some(DFlashJob {
            active_idx: idx,
            slot: item.seq.slot,
            d_old,
            d_new,
            anchor: item.seq.anchor,
            tap_row_off: off,
            commit,
            avail,
            use_pending,
            gumbel: item.seq.sampler.gumbel_key(0),
        }))
    }

    fn stage_skipped_taps(
        &mut self,
        idx: usize,
        old_start: usize,
        raw_taps: &TapsBuf,
        cached_host: &mut Option<Vec<f32>>,
        (off, commit): (usize, usize),
    ) -> Result<(), Error> {
        let (_, fits) = self.sync_d_base(idx, old_start);
        let item = &mut self.active[idx];
        item.d.skip.state.step(SkipEvent::Hold);
        if !self.core.draft_off && fits && commit > 0 {
            let staged = item.d.skip.staged.push_slice(
                self.draft.drafter.runner_mut(),
                self.core.target.runner(),
                raw_taps,
                cached_host,
                (off, commit, self.cfg.tap_width),
            );
            sync_adopt(self.core.target, staged.map_err(Error::from))?;
            let item = &mut self.active[idx];
            self.draft.drafter.note_stage(item.d.skip.take_stats());
        } else {
            item.d.skip.staged.release(self.draft.drafter.runner_mut());
        }
        let item = &mut self.active[idx];
        item.seq.drafts.clear();
        item.d.last_lp = None;
        item.d.pending_tree = None;
        Ok(())
    }

    fn drain_long_queue(&mut self, q_cap: usize) -> Result<bool, Error> {
        let Some((i, rows, take_n)) = self.active.iter().enumerate().find_map(|(i, s)| {
            let cap = q_cap.min(
                self.core
                    .target
                    .bounded_chunk_cap(s.seq.slot)
                    .map_or(usize::MAX, |c| c.saturating_sub(1)),
            );
            long_queue_rows(&s.seq, cap).map(|(r, n)| (i, r, n))
        }) else {
            return Ok(false);
        };
        let s = &self.active[i].seq;
        let (slot, old_start, old_anchor) = (s.slot, s.start, s.anchor);
        self.ensure_pages(&rows)?;
        let taps = self.core.target.step_taps_only(&rows);
        let mut taps = sync_adopt(self.core.target, taps)?;
        agree_taps(self.core.target, &mut taps, self.cfg.tap_width)?;
        let item = &mut self.active[i];
        let chunk = item.seq.guided.as_mut().expect("queue").drain_front(take_n);
        (item.seq.start, item.seq.anchor) = (old_start + take_n, chunk[take_n - 1]);
        item.seq.history.push(old_anchor);
        item.seq.history.extend_from_slice(&chunk[..take_n - 1]);
        item.d.peak_rows = item.d.peak_rows.max(item.seq.start);
        item.rates.scan(self.cfg.adaptive.tokens(), &chunk);
        let (end, live) = (item.seq.start, item.seq.live.is_some());
        if live {
            let tap = Some((&taps, take_n - 1, self.cfg.tap_width));
            self.core.note_live_verify(slot, end, tap)?;
        } else {
            self.save_prefill_snap(slot, end, end)?;
        }
        self.draft.drafter.ttt.clear_cached([slot]);
        self.stage_skipped_taps(i, old_start, &taps, &mut None, (0, take_n))?;
        Ok(true)
    }

    /// Extends Pass-1 drafts via batched cached-KV chaining.
    fn chain_draft_blocks(
        &mut self,
        jobs: &[DFlashJob],
        raw: &mut [(Vec<u32>, Option<Vec<f32>>)],
        finished: Option<&[bool]>,
        live: usize,
    ) -> Result<usize, Error> {
        let [chain, conf_pct, refill_flag] = self.draft.chain_cfg;
        let max_batch = self.draft.chain_max_batch;
        if chain <= 1
            || (max_batch > 0 && live > max_batch)
            || !self.draft.drafter.has_cached()
            || self.draft.drafter.ttt_enabled()
            || jobs.is_empty()
        {
            return Ok(1);
        }
        let (block, draft_ctx) = (self.draft.block, self.draft.draft_ctx);
        let max_k = self
            .cfg
            .spec_len
            .max_k()
            .min(self.draft.drafter.draft_k() * chain);
        let thresh = (conf_pct as f32 / 100.0).clamp(0.0, 1.0);
        let refill = refill_flag != 0;
        let adaptive = self.cfg.spec_len.is_adaptive();
        let batch_ks = if adaptive {
            let fixed = self.fixed_slot_stats(jobs, finished);
            (jobs.len() > 1 || fixed.1 > 0).then(|| {
                let items: Vec<_> = jobs
                    .iter()
                    .zip(raw.iter())
                    .map(|(j, (_, lp))| {
                        let it = &self.active[j.active_idx];
                        (&it.rates, &it.spec, j.avail.min(max_k), lp.as_deref())
                    })
                    .collect();
                predict_batch_drafts(&self.cfg.adaptive, fixed, &items)
            })
        } else {
            None
        };
        let mut passes = 1usize;
        for _pass in 1..chain {
            let mut flags = vec![0u8; jobs.len()];
            for (idx, (job, (toks, lp))) in jobs.iter().zip(raw.iter()).enumerate() {
                let len = toks.len();
                let room = job.avail.min(max_k);
                let fits = len > 0
                    && len < room
                    && job.d_new + len + block <= draft_ctx
                    && batch_ks.as_ref().is_none_or(|ks| ks[idx] > len);
                if !fits {
                    continue;
                }
                let ok = if thresh <= 0.0 {
                    true
                } else if let Some(lps) = lp {
                    if adaptive {
                        let sp = &self.active[job.active_idx].spec;
                        sp.tail_survival(lps) >= f64::from(thresh)
                            && sp.should_chain(lps, block, passes)
                    } else {
                        let sum: f32 = lps.iter().copied().sum();
                        sum.is_finite() && sum.exp() >= thresh
                    }
                } else {
                    false
                };
                if ok {
                    flags[idx] = 1;
                }
            }
            let agreed = self.draft.drafter.agree_chain_flags(&flags)?;
            let picks: Vec<usize> = agreed
                .iter()
                .enumerate()
                .filter_map(|(i, &f)| (f != 0).then_some(i))
                .collect();
            if picks.is_empty() {
                break;
            }
            if self.core.target.has_ple() {
                let mut rows = Vec::new();
                for (job, (toks, _)) in jobs.iter().zip(raw.iter()) {
                    let s = &self.active[job.active_idx].seq;
                    let tail = toks.iter().take(s.room(self.core.max_ctx)).copied();
                    span(
                        &mut rows,
                        s.slot,
                        s.start,
                        [s.anchor].into_iter().chain(tail),
                    );
                }
                if !rows.is_empty() {
                    self.core.target.warm_ple(rows);
                }
            }
            let drafter = &mut *self.draft.drafter;
            let gumbels: Vec<_> = picks
                .iter()
                .map(|&i| jobs[i].gumbel.map(|g| g.advance(&raw[i].0)))
                .collect();
            let fused = (refill && gumbels.iter().all(Option::is_none))
                .then_some(drafter.refill_chain())
                .flatten()
                .filter(|&(_, r)| {
                    r == block
                        && picks.iter().all(|&i| {
                            raw[i].0.len() >= block && raw[i].0.len().is_multiple_of(block)
                        })
                });
            let ext = if let Some((entry, _)) = fused {
                let ref_bufs: Vec<Vec<u32>> = picks
                    .iter()
                    .map(|&i| {
                        let toks = &raw[i].0;
                        let len = toks.len();
                        if len == block {
                            let mut v = Vec::with_capacity(block);
                            v.push(jobs[i].anchor);
                            v.extend_from_slice(&toks[..block - 1]);
                            v
                        } else {
                            toks[len - block - 1..len - 1].to_vec()
                        }
                    })
                    .collect();
                let seeds: Vec<[u32; 1]> = picks
                    .iter()
                    .map(|&i| [*raw[i].0.last().expect("non-empty")])
                    .collect();
                let blocks: Vec<(u32, usize, &[u32], &[u32])> = picks
                    .iter()
                    .zip(&ref_bufs)
                    .zip(&seeds)
                    .map(|((&i, rbuf), seed)| {
                        let prev = jobs[i].d_new + raw[i].0.len() - block;
                        (jobs[i].slot, prev, rbuf.as_slice(), seed.as_slice())
                    })
                    .collect();
                let wants = drafter.draft_wants_for_entry(entry, false, true);
                passes += 1;
                drafter.run_refill_chain(&blocks, wants, &gumbels)?
            } else {
                if refill {
                    let ref_seeds: Vec<_> = picks
                        .iter()
                        .map(|&i| {
                            chain_refill_seed(jobs[i].anchor, jobs[i].d_new, &raw[i].0, block)
                        })
                        .collect();
                    let ref_blocks: Vec<_> = picks
                        .iter()
                        .zip(&ref_seeds)
                        .map(|(&i, (st, seed))| (jobs[i].slot, *st, seed.as_slice()))
                        .collect();
                    let _ = drafter.run_cached_blocks(&ref_blocks, Wants::NONE, &[])?;
                    passes += 1;
                }
                let seeds: Vec<[u32; 1]> = picks
                    .iter()
                    .map(|&i| [*raw[i].0.last().expect("non-empty")])
                    .collect();
                let blocks: Vec<_> = picks
                    .iter()
                    .zip(&seeds)
                    .map(|(&i, s)| (jobs[i].slot, jobs[i].d_new + raw[i].0.len(), s.as_slice()))
                    .collect();
                let wants = drafter.draft_wants_keys_at(1, &gumbels);
                passes += 1;
                drafter.run_cached_blocks(&blocks, wants, &gumbels)?
            };
            for (&i, (more_toks, more_lp)) in picks.iter().zip(ext) {
                let room = jobs[i].avail.min(max_k);
                let take = more_toks.len().min(room.saturating_sub(raw[i].0.len()));
                raw[i].0.extend_from_slice(&more_toks[..take]);
                if let (Some(dst), Some(src)) = (&mut raw[i].1, more_lp) {
                    dst.extend_from_slice(&src[..take.min(src.len())]);
                } else {
                    raw[i].1 = None;
                }
            }
        }
        Ok(passes)
    }

    /// Runs verify and draft for batches with guided slots.
    fn verify_and_draft_guided(&mut self) -> Result<(), Error> {
        agree_slot_drafts(
            self.core.target,
            self.active.iter().map(|s| s.seq.draft_spec()),
        )?;
        let max_ctx = self.core.max_ctx;
        let ring_cap = self
            .core
            .target
            .knob("kv", "ring_chunk")
            .unwrap_or(tessera_lower::RING_CHUNK);
        let cap = self.core.prefill_chunk.min(ring_cap).min(max_ctx);
        let q_cap = (cap / self.active.len().max(1)).saturating_sub(1).max(1);
        if self.drain_long_queue(q_cap)? || self.active.is_empty() {
            return Ok(());
        }
        for s in &mut self.active {
            if let Some(bcap) = self.core.target.bounded_chunk_cap(s.seq.slot) {
                s.seq.drafts.truncate(bcap.saturating_sub(1));
            }
        }
        let (batch, head) = sync_batch_plan(self.core.target, &self.active, max_ctx, |s| &s.seq)?;
        self.ensure_pages(&batch.rows)?;
        let (s_count, any_spec) = (
            self.active.len(),
            batch.plans.iter().any(|p| p.plan.has_spec()),
        );
        let bounded = self.core.target.bounded_c_max().is_some();
        let any_live = self.active.iter().any(|s| s.seq.live.is_some());
        let peek = self.exact_reuse()
            || ((self.core.target.stateful() || bounded) && (any_spec || any_live));
        let cold0 = self.core.target.runner().cold_events();
        let t0 = Instant::now();
        let mut run = run_guided_head(self.core.target, &batch, head, peek)?;
        agree_taps(self.core.target, &mut run.raw_taps, self.cfg.tap_width)?;
        let (ranked, rank) = (self.core.target.rank().is_some(), self.core.target.rank());
        let rule = KeepRule::block(ranked, self.exact_reuse());
        let settled = settle_batch(
            self.core.target,
            &batch,
            &mut run,
            &mut self.active,
            (max_ctx, true, &mut self.core.hash),
            rule,
            |s| &mut s.seq,
        )?;
        let (mut jobs, mut finished) = (Vec::with_capacity(s_count), vec![false; s_count]);
        let (mut keep, mut cached_host) = (vec![false; batch.rows.len()], None);
        for (i, (gv, (v, can_spec))) in batch.plans.iter().zip(settled).enumerate() {
            let item = &mut self.active[i];
            let (off, k, old_start, old_anchor) = (v.off, v.k, v.old_start, v.old_anchor);
            let (fin, commit, committed) = (v.fin, 1 + v.accepted, &v.committed);
            v.mark(&mut keep);
            let tally = (gv.plan.spec_count(), gv.plan.spec_accepted(v.accepted));
            let lp = item.d.last_lp.as_deref();
            let observe = lp.is_some() || item.spec.allow_zero();
            let trackers = (&mut item.seq, &mut item.rates, &mut item.spec);
            let (df_k, df_acc) = observe_verified(
                &mut self.cfg.adaptive,
                trackers,
                tally,
                (observe, lp),
                committed,
            );
            item.d.peak_rows = item.d.peak_rows.max(old_start + 1 + k);
            let (slot, live) = (item.seq.slot, item.seq.live.is_some());
            if live {
                let tap = (v.keep_n > 0).then_some((
                    &run.raw_taps,
                    off + v.keep_n - 1,
                    self.cfg.tap_width,
                ));
                self.core.note_live_verify(slot, old_start + 1 + k, tap)?;
            }
            agree_sums_u32s(self.core.target, &[self.core.hash, u32::from(fin)])?;
            if fin {
                finished[i] = true;
                continue;
            }
            if self.draft.drafter.ttt.active() {
                if df_k > 0 && !gv.plan.forced.iter().any(|&f| f) {
                    self.draft
                        .drafter
                        .ttt
                        .observe_batch(slot, old_anchor, committed, df_k, None, rank);
                } else {
                    self.draft.drafter.ttt.clear_cached([slot]);
                }
            }
            if !can_spec {
                self.stage_skipped_taps(
                    i,
                    old_start,
                    &run.raw_taps,
                    &mut cached_host,
                    (off, commit),
                )?;
            } else {
                jobs.extend(self.queue_draft_job(
                    i,
                    (old_start, off, commit),
                    (df_k, df_acc),
                    &run.raw_taps,
                    &mut cached_host,
                )?);
            }
        }
        if peek {
            self.core.target.commit_rows(&keep)?;
        }
        let verify_ms = t0.elapsed().as_secs_f64() * 1e3;
        let verify_cold = self.core.target.runner().cold_events() != cold0;
        if any_spec && crate::is_lead(&*self.core.target) {
            SpecStats::record_verify_ms(verify_ms);
        }
        self.end_round(RoundEnd {
            rows: batch.rows.len(),
            verify_ms,
            verify_cold,
            jobs,
            taps: &mut run.raw_taps,
            host: cached_host,
            finished: &finished,
        })
    }
}
