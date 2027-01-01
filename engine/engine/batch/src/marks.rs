//! Saved prompt prefixes that later prompts start from.

use super::{Batch, Host, visual_cut};
use std::borrow::Cow;
pub(super) use tessera_engine_hooks::Marks;
use tessera_engine_hooks::kept::Kept;
use tessera_engine_hooks::{Error, Request, Row};

impl<H: Host> Batch<'_, H> {
    /// Saves shared prompt prefixes in at most `budget` host bytes.
    pub fn mark_prefixes(&mut self, budget: usize) -> bool {
        if !self.exact_reuse() || !self.engine.marks_fit() {
            return false;
        }
        let grain = self.engine.marks_grain();
        let seen_cap = self.engine.slots() * self.engine.context().div_ceil(grain);
        let band = self.engine.bounded_plan().map_or(0, |p| p.config.fixed());
        self.marks = Some(Marks::new(grain, band, budget, seen_cap));
        if let Some(kept) = &mut self.kept {
            kept.hold_evicted();
        }
        for seq in self.active.iter_mut().chain(self.paused.iter_mut()) {
            seq.marks.clear();
        }
        true
    }

    /// Host bytes the saved prefixes hold.
    pub fn marks_held(&self) -> usize {
        self.marks.as_ref().map_or(0, Marks::held)
    }

    /// Loads the longest mark, then keeps the evicted tail.
    pub(super) fn load_mark(
        &mut self,
        slot: u32,
        tokens: &[u32],
        (skip, restored): (usize, Option<u32>),
    ) -> Result<(usize, Option<u32>), Error> {
        let evicted = self.kept.as_mut().and_then(Kept::take_evicted);
        let Some(marks) = &mut self.marks else {
            return Ok((skip, restored));
        };
        let ns = self
            .kept
            .as_ref()
            .and_then(|k| k.namespace(slot))
            .ok_or(Error::RowPlace)?;
        // Copy the tail out before a mark overwrites the slot.
        let mut tail = None;
        if let Some((from, held, prior)) = evicted
            && !held.is_empty()
            && !marks.holds(&held, prior)
            && let Some(size) = self.engine.mark_size(held.len())
            && marks.fits(held.len(), size)
        {
            let mut bytes = vec![0u8; size];
            if self
                .engine
                .copy_slot_mark(from, held.len(), &mut bytes, true)?
            {
                tail = Some((held, bytes, prior));
            }
        }
        let mut out = (skip, restored);
        if let Some(at) = marks.best(tokens, skip, ns) {
            let (n, bytes) = marks.entry_mut(at);
            if self.engine.copy_slot_mark(slot, n, bytes, false)? {
                marks.hit(at);
                out = (n, None);
            }
        }
        if let Some((held, bytes, prior)) = tail {
            marks.keep(held, bytes, true, prior);
        }
        Ok(out)
    }

    /// Boundaries, last first, an answer saves feeding `tokens` past `skip`.
    pub(super) fn plan_marks(
        &mut self,
        tokens: &[u32],
        skip: usize,
        request: &Request,
    ) -> Vec<usize> {
        let Some(marks) = self.marks.as_mut().filter(|_| request.reads.is_empty()) else {
            return Vec::new();
        };
        // State past an image depends on more than tokens.
        let text = &tokens[..visual_cut(request.visual.as_ref(), tokens.len())];
        let mut wanted = marks.wanted(text, skip, request.steering.namespace);
        // Charges grow with the boundary: keep those that fit.
        let fit = wanted.partition_point(|&b| {
            let size = self.engine.mark_size(b);
            size.is_some_and(|size| marks.fits(b, size))
        });
        wanted.truncate(fit);
        wanted.reverse();
        wanted
    }

    /// Cuts rows at snapshot points, marks, and bounded-KV boundaries.
    pub(super) fn trim_rows(&self, rows: &mut Vec<Row>) {
        self.split_exact_tail(rows);
        self.cut_marks(rows);
        self.cut_bounded(rows);
    }

    /// Caps each slot's rows to frame headroom and band cuts.
    fn cut_bounded(&self, rows: &mut Vec<Row>) {
        let Some(plan) = self.engine.bounded_plan() else {
            return;
        };
        let cap = |s| self.engine.bounded_chunk_cap(s).unwrap_or(usize::MAX);
        let mut caps: Vec<usize> = (0..self.engine.slots() as u32).map(cap).collect();
        let band = plan.config.fixed();
        // A checkpoint saves where the prompt crosses the band.
        let cross = |s: &&super::Seq| s.fed < band && band <= s.prompt_len;
        for s in self
            .active
            .iter()
            .filter(cross)
            .filter(|_| self.exact_reuse())
        {
            let c = &mut caps[s.slot as usize];
            *c = (*c).min(band - s.fed);
        }
        let mut seen = vec![0usize; caps.len()];
        rows.retain(|r| {
            let s = r.slot as usize;
            let keep = seen[s] < caps[s];
            seen[s] += usize::from(keep);
            keep
        });
    }

    /// `rows` at their bounded frame positions, for page growth.
    pub(super) fn frame_rows<'r>(&self, rows: &'r [Row]) -> Cow<'r, [Row]> {
        self.engine.bounded_frame_rows(rows)
    }

    /// Whether `rows` can skip trailing layers via `Wants::EARLY`.
    pub(super) fn can_yoco_early(&self, rows: &[Row], owners: &[(usize, bool)]) -> bool {
        let tail = self.engine.yoco_tail();
        if tail == 0 {
            return false;
        }
        let band = (tail > 1 && self.exact_reuse())
            .then(|| self.engine.bounded_plan().map(|p| p.config.fixed()))
            .flatten();
        owners.iter().all(|&(at, _)| {
            let seq = &self.active[at];
            let n = rows.iter().filter(|r| r.slot == seq.slot).count();
            let end = seq.fed + n;
            let hits = |bs: &[usize]| bs.iter().any(|&b| b >= end && b < end + tail);
            let stored = tessera_engine_hooks::store_cut(&*self.engine, seq.prompt_len);
            seq.pending().saturating_sub(n) >= tail
                && !band.is_some_and(|b| b >= end && b < end + tail)
                && (tail == 1 || !hits(&seq.marks))
                && (tail == 1 || !hits(stored.as_slice()))
                && (tail == 1 || !hits(&self.coalesce_cuts[seq.slot as usize]))
        })
    }

    /// Runs `Wants::EARLY` and raises each owner's clean-ring floor.
    pub(super) fn fill_yoco_early(
        &mut self,
        rows: &[Row],
        owners: &[(usize, bool)],
    ) -> Result<(), Error> {
        let tail = self.engine.yoco_tail();
        if tail > 1 {
            for &(at, _) in owners {
                let seq = &self.active[at];
                let n = rows.iter().filter(|r| r.slot == seq.slot).count();
                let f = &mut self.slot_floor[seq.slot as usize];
                *f = (*f).max(seq.fed + n + tail - 1);
            }
        }
        self.engine.fill_early(rows)
    }

    /// Saves the slot snapshot when `snap`, then any due mark.
    pub(super) fn save_points(&mut self, at: usize, snap: bool) -> Result<(), Error> {
        let seq = &self.active[at];
        if seq.fed < self.slot_floor[seq.slot as usize] {
            return Ok(());
        }
        if snap {
            self.save_seq_snap(at)?;
        }
        self.save_mark(at)
    }

    /// Drops each answer's rows past its next boundary.
    fn cut_marks(&self, rows: &mut Vec<Row>) {
        if self.marks.is_none() || self.active.iter().all(|s| s.marks.is_empty()) {
            return;
        }
        rows.retain(|r| {
            let seq = self.active.iter().find(|s| s.slot == r.slot);
            let next = seq.and_then(|s| s.marks.last().filter(|&&b| b > s.fed));
            next.is_none_or(|&b| (r.position as usize) < b)
        });
    }

    /// Saves the planned boundary answer `at` just reached.
    fn save_mark(&mut self, at: usize) -> Result<(), Error> {
        let (Some(marks), Some(seq)) = (&mut self.marks, self.active.get_mut(at)) else {
            return Ok(());
        };
        let Some(&b) = seq.marks.last() else {
            return Ok(());
        };
        if seq.fed < b {
            return Ok(());
        }
        seq.marks.pop();
        if seq.fed > b || marks.holds(&seq.history[..b], seq.request.steering.namespace) {
            return Ok(());
        }
        let Some(size) = self.engine.mark_size(b).filter(|&s| marks.fits(b, s)) else {
            return Ok(());
        };
        let mut bytes = vec![0u8; size];
        if self.engine.copy_slot_mark(seq.slot, b, &mut bytes, true)? {
            marks.keep(
                seq.history[..b].to_vec(),
                bytes,
                false,
                seq.request.steering.namespace,
            );
        }
        Ok(())
    }
}
