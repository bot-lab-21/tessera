//! Slot restore, retire and release for `BatchCore`.

use super::{ActiveSeq, BatchCore, Snap};
use crate::spec_loop::fnv_u32;
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{
    Error, Kept, KeptGrowSnapshot, Lanes, LanesSnapshot, Pick, Request, Row, Sink, TokenLogprob,
    VisualPrompt, match_key, release_snaps,
};

impl BatchCore<'_> {
    pub(super) fn restore_kept(
        &mut self,
        kept: Option<KeptGrowSnapshot>,
        target: Option<LanesSnapshot>,
    ) {
        if let (Some(s), Some(k)) = (kept, self.kept.as_mut()) {
            k.restore_grow(s);
        }
        if let (Some(s), Some(l)) = (target, self.target.lanes_mut()) {
            l.restore(s);
        }
    }

    /// Expands the target paged KV pool when `front_len` needs headroom.
    pub fn grow_target_kv(&mut self, front_len: usize) -> Result<(), Error> {
        let Some(soft) = self
            .kept
            .as_ref()
            .and_then(|k| k.grow_needed_for_admit(front_len))
        else {
            return Ok(());
        };
        let hard = self
            .kept
            .as_ref()
            .and_then(|k| k.admit_hard_grow(front_len))
            .unwrap_or(0);
        if soft > hard {
            crate::batch_dual::dual_grow_kv_pool(self, &mut (), soft, false)?;
        }
        if hard > self.kept.as_ref().map_or(0, Kept::pool_pages) {
            crate::batch_dual::dual_grow_kv_pool(self, &mut (), hard, false)?;
        }
        Ok(())
    }

    /// Restores extra prefix pages (and recurrent state) past `skip`.
    pub fn restore_store(
        &mut self,
        slot: u32,
        tokens: &[u32],
        skip: usize,
    ) -> Result<usize, Error> {
        if !self.target.has_kv_store() || !self.kept.as_ref().is_some_and(|k| k.can_store(slot)) {
            return Ok(skip);
        }
        if self.target.rank().is_none() {
            return self
                .target
                .restore_kv(self.kept.as_mut(), slot, tokens, skip, false);
        }
        let Some(page) = (tokens.len() > skip)
            .then(|| self.target.lanes().map(|l| l.page))
            .flatten()
        else {
            return Ok(skip);
        };
        let vram = skip / page;
        let local_hit = match self.target.kv_prefix_local(tokens, skip) {
            Some((tv, hit)) if tv == vram => hit,
            _ => 0,
        };
        let hit = self.target.sync_min(local_hit)?;
        if hit == 0 {
            return Ok(skip);
        }
        let need = (vram + hit) * page;
        let fit = usize::from(self.kept.as_ref().is_some_and(|k| k.can_grow(slot, need)));
        if self.target.sync_min(fit)? == 0 {
            return Ok(skip);
        }
        let grow_snapshot = self.kept.as_ref().map(Kept::grow_snapshot);
        let target_snapshot = self.target.lanes().map(Lanes::snapshot);
        let grow = {
            let kept = self.kept.as_mut().expect("kept");
            match kept.grow(slot, need) {
                Ok((_, copies)) => kept
                    .pages(slot)
                    .map(|p| (p.to_vec(), copies))
                    .ok_or(Error::RowPlace),
                Err(e) => Err(e),
            }
        };
        let vote = self.target.sync_min(usize::from(grow.is_ok()));
        if !vote.as_ref().is_ok_and(|&v| v > 0) {
            self.restore_kept(grow_snapshot, None);
            return Err(vote.err().or_else(|| grow.err()).unwrap_or(Error::RowPlace));
        }
        let (pages, copies) = grow.expect("grow ok");
        let copied = if copies.is_empty() {
            Ok(())
        } else {
            self.target.copy_kept_pages(page, &copies, None)
        };
        let copied_vote = self.target.sync_min(usize::from(copied.is_ok()));
        if !copied_vote.as_ref().is_ok_and(|&v| v > 0) {
            self.restore_kept(grow_snapshot, target_snapshot);
            return Err(copied_vote
                .err()
                .or_else(|| copied.err())
                .unwrap_or(Error::RowPlace));
        }
        let loaded = self.target.load_kv_pages(&pages, tokens, vram, hit);
        let vote = loaded.as_ref().map_or(0, |n| n + 1);
        let agreed = self.target.sync_min(vote)?;
        if agreed == 0 {
            return Err(loaded.err().unwrap_or(Error::RowPlace));
        }
        let loaded_pages = agreed.saturating_sub(1);
        if let Some(lanes) = self.target.lanes_mut() {
            lanes.set(slot, &pages);
        }
        if loaded_pages == 0 {
            return Ok(skip);
        }
        if self.target.stateful() {
            let ok = self
                .target
                .load_kv_state(slot, tokens, vram + loaded_pages)?;
            if self.target.sync_min(usize::from(ok))? == 0 {
                return Ok(skip);
            }
        }
        Ok((vram + loaded_pages) * page)
    }

    /// Retains visual keys when admission uses them.
    pub fn retire(
        &mut self,
        slot: u32,
        mut history: Vec<u32>,
        exact: Option<Snap>,
    ) -> Option<VisualPrompt> {
        let cut = self.target.slot_visual_cut(slot, history.len());
        if !self.visual_reuse {
            history.truncate(usize::from(exact.is_none() || cut >= history.len()) * cut);
        }
        let visual = self.target.take_slot_visual_local(slot);
        let spill = &history[..cut.min(history.len())];
        if self.target.stateful() {
            if let Some((snaps, _, _)) = &exact {
                self.target
                    .spill_stateful_kv(self.kept.as_ref(), slot, spill, snaps, false);
            }
        } else if exact.is_none() {
            self.target.spill_kv(self.kept.as_ref(), slot, spill, false);
        }
        let vis = visual.as_ref().filter(|_| self.visual_reuse);
        let key = || match_key(&history, vis).unwrap_or_default();
        match (&mut self.kept, exact) {
            (Some(k), Some((s, d, p))) => k.finish_exact_key(slot, key(), s, (d, p)),
            (Some(k), None) => k.finish_key(slot, key()),
            (None, _) if !self.target.rank().is_some_and(|r| r != 0) => self.free.push(slot),
            (None, _) => {}
        }
        release_snaps(self.target, self.kept.as_mut(), slot);
        visual
    }

    /// Releases a follower-replayed slot without touching `free`.
    pub fn drop_follower(&mut self, slot: u32) {
        let _ = self.target.take_slot_visual_local(slot);
        if let Some(k) = &mut self.kept {
            k.finish(slot, Vec::new());
        }
        release_snaps(self.target, self.kept.as_mut(), slot);
    }

    /// Releases a failed-admission slot for leader or follower.
    pub fn drop_admit(&mut self, slot: u32, follower: bool) {
        if follower {
            self.drop_follower(slot);
        } else {
            self.retire(slot, Vec::new(), None);
        }
    }

    /// Builds `ActiveSeq` after picking `anchor` for a finished prompt.
    pub fn accept_prefill(
        &mut self,
        slot: u32,
        request: Request,
        sink: Option<Sink>,
        sampler: Sampler,
        (anchor, anchor_lp): (u32, Option<TokenLogprob>),
    ) -> (ActiveSeq, bool) {
        let (n, history) = (request.tokens.len(), request.tokens.clone());
        fnv_u32(&mut self.hash, anchor);
        let mut act = ActiveSeq::fresh(slot, request, sink, history, (n, anchor), sampler);
        let (done, _) = act.commit_lps(&[anchor], &[anchor_lp], self.max_ctx);
        let ended = done.is_some() || (self.target.rank().is_none() && act.cancelled);
        (act, ended)
    }

    /// Max suffix draft tokens allowed for `seq` across `streams`.
    pub fn suffix_room(&self, seq: &ActiveSeq, streams: usize) -> usize {
        let per = (self.prefill_chunk.min(self.max_ctx) / streams.max(1)).saturating_sub(1);
        let tier_cap = self
            .target
            .lanes()
            .filter(|l| l.tiered())
            .map_or(usize::MAX, |l| {
                ((seq.start / l.page) + 1) * l.page - (seq.start + 1)
            });
        seq.room(self.max_ctx)
            .min(self.target.exact_tail_slack())
            .min(per)
            .min(tier_cap)
    }
}

/// Builds verify rows, spans, and how each row picks.
pub(crate) fn verify_rows<T>(
    active: &[T],
    max_ctx: usize,
    seq_of: impl Fn(&T) -> &ActiveSeq,
) -> (Vec<Row>, Vec<(usize, usize)>, Vec<Pick>) {
    let mut rows = Vec::new();
    let mut spans = Vec::with_capacity(active.len());
    let mut picks = Vec::new();
    for item in active {
        let seq = seq_of(item);
        let k = seq.drafts.len().min(seq.room(max_ctx));
        spans.push((rows.len(), k));
        let drafts = &seq.drafts[..k];
        picks.extend(Pick::of(&seq.request, &seq.sampler, drafts, rows.len()));
        seq.verify(&mut rows, k);
    }
    (rows, spans, picks)
}
