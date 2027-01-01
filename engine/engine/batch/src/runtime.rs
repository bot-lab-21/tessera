//! Row budgets, pool growth, slot release and the policies.

use super::{Batch, Host, Picked, Policy, Seq, capacity_err};
use tessera_engine_hooks::kept::{Kept, SnapTrack};
use tessera_engine_hooks::sample::{PromptLpPlan, Target as SampleTarget, prompt_lp_chunk};
use tessera_engine_hooks::{
    EXACT_SPLIT_MIN_PROMPT, Error, Event, Reason, Row, TokenLogprob, exact_tail_split, pad_cut,
    store_cut, store_yoco_tail, yoco_tail_split,
};

impl<H: Host> Batch<'_, H> {
    /// Uploads one weight into the underlying engine.
    pub fn load_weight(&mut self, at: u32, w: &tessera_lower::Weight) -> Result<(), Error> {
        self.engine.load_weight(at, w)
    }

    /// Waits for every rank to be ready before stepping.
    pub fn ready(&mut self) -> Result<(), Error> {
        self.engine.ready()
    }
}

/// Device snapshot id the sink band keeps.
const BAND_SNAP: u32 = 3;

/// Answers among `seqs` that feed one decode row next step.
fn decoding(seqs: &[Seq]) -> usize {
    let one = |s: &&Seq| !s.prefilling() && s.pending() > 0;
    seqs.iter().filter(one).count()
}

impl<H: Host> Batch<'_, H> {
    /// Retires queued, paused, reading or active answers whose caller disconnected.
    pub(super) fn drop_cancelled(&mut self) -> Result<(), Error> {
        self.waiting.retain(|(req, _)| !req.is_cancelled());
        self.paused.retain(|seq| !seq.request.is_cancelled());
        for i in (0..self.reading.len()).rev() {
            if self.reading[i].0.request.is_cancelled() {
                let (seq, _) = self.reading.remove(i).expect("a cancelled read");
                self.retire(seq)?;
            }
        }
        for i in (0..self.active.len()).rev() {
            if self.active[i].live.is_none() && self.active[i].request.is_cancelled() {
                self.finish(i)?;
            }
        }
        Ok(())
    }

    /// Ends each answer whose next row lies past the context.
    pub(super) fn fit(&mut self) -> Result<bool, Error> {
        let (context, before, mut i) = (self.engine.context(), self.active.len(), 0);
        while i < self.active.len() {
            if self.active[i].fed + self.active[i].pending() <= context {
                i += 1;
            } else {
                (self.active[i].sink)(Event::Done(Reason::Context));
                self.finish(i)?;
            }
        }
        Ok(self.active.len() < before)
    }

    /// Answers that feed one decode row next step.
    pub(super) fn decoding(&self) -> usize {
        decoding(&self.active)
    }

    /// The most rows one step feeds.
    pub fn budget(&mut self, rows: usize) {
        self.budget = Some(rows);
    }

    /// The row budget, and its `prefill_rows` cap for `Fair`.
    pub(super) fn rows(&self) -> (usize, usize) {
        let decoding = self.decoding();
        let rows = match self.budget {
            Some(rows) => rows,
            None => self.engine.chunk_at(None, decoding),
        };
        let cap = match decoding {
            0 => None,
            _ => self.engine.prefill_rows(decoding),
        };
        (rows, cap.map_or(rows, |cap| rows.min(decoding + cap)))
    }

    /// Ages every admitted answer by `rows` launched rows.
    pub(super) fn age(&mut self, rows: usize) {
        for s in self.active.iter_mut().chain(&mut self.paused) {
            s.waited = s.waited.saturating_add(rows as u64);
        }
    }

    /// Tells the policy which answers a launch of `rows` fed.
    pub(super) fn launched(&mut self, owners: &[(usize, bool)], rows: usize) {
        self.age(rows);
        let at: Vec<usize> = owners.iter().map(|&(at, _)| at).collect();
        self.policy.fed(&self.active, &at);
    }

    /// Host MiB cap for one prompt-logprobs chunk.
    pub(super) fn prompt_lp_mib(&self) -> usize {
        self.engine.prompt_lp_mib(self.decoding())
    }

    /// Advances dropped sampling picks when `spec:exact_sampled` is off.
    pub(super) fn tick_dropped(&mut self, owners: &[(usize, bool)]) {
        let mut exact = None;
        for &(at, keep) in owners {
            if !keep
                && !self.active[at].request.sampling.greedy()
                && !*exact.get_or_insert_with(|| self.engine.exact_sampled())
            {
                self.active[at].sampler.unit();
            }
        }
    }

    /// `pages` grown by `kv:grow_percent`, doubled by default.
    pub(super) fn grow_percent(&self) -> usize {
        self.engine.grow_percent(self.decoding())
    }

    pub(super) fn grow_kv_pool(&mut self, min_pages: usize) -> Result<bool, Error> {
        let (max, percent) = (self.engine.max_pool_pages(), self.grow_percent());
        let grow = |k: &Kept| k.grow_target(min_pages, max, percent);
        let Some((cur, target)) = self.kept.as_ref().and_then(grow) else {
            return Ok(false);
        };
        let got = self.engine.sync_kv_pool(target)?;
        if let Some(kept) = &mut self.kept {
            kept.expand(got);
        }
        Ok(got > cur)
    }

    pub(super) fn best_effort_grow(&mut self, min_pages: usize) -> Result<(), Error> {
        match self.grow_kv_pool(min_pages) {
            Ok(_) => Ok(()),
            Err(e) if capacity_err(&e) => Ok(()),
            Err(e) => Err(e),
        }
    }

    pub(super) fn best_effort_admit(&mut self, soft: usize, hard: usize) -> Result<(), Error> {
        if soft > hard {
            self.best_effort_grow(soft)?;
        }
        if hard > self.kept.as_ref().map_or(0, Kept::pool_pages) {
            self.best_effort_grow(hard)?;
        }
        Ok(())
    }

    pub(super) fn maybe_shrink_kv_pool(&mut self) -> Result<(), Error> {
        let (keep, min) = (self.engine.keep_percent(), self.engine.min_pool_pages());
        if self.busy() || !self.kept.as_ref().is_some_and(|k| k.oversized(min, keep)) {
            return Ok(());
        }
        match self.engine.sync_kv_pool(min) {
            Ok(got) if got == min => {
                if let Some(kept) = &mut self.kept {
                    kept.shrink(min);
                }
                Ok(())
            }
            Ok(_) => Ok(()),
            Err(e) if capacity_err(&e) => Ok(()),
            Err(e) => Err(e),
        }
    }

    /// Target position before prompt end for reuse or YOCO.
    fn exact_target(&self, seq: &Seq, fed: usize) -> Option<usize> {
        if seq.prompt_len < 2 {
            return None;
        }
        let bounded = self.engine.bounded_plan().is_some();
        let yoco = if self.decoding() == 0 {
            store_yoco_tail(&*self.engine, seq.prompt_len, self.engine.yoco_tail())
        } else {
            0
        };
        let exact = usize::from(!bounded && self.exact_reuse()) * exact_tail_split(&*self.engine);
        if exact == 0 && yoco == 0 {
            return None;
        }
        let mut chunk = self.rows().1.saturating_sub(self.decoding()).max(1);
        if let Some(plan) = self.engine.bounded_plan() {
            let bcap = if fed == seq.fed {
                self.engine
                    .bounded_chunk_cap(seq.slot)
                    .unwrap_or(plan.config.slack)
            } else {
                plan.config.slack
            };
            chunk = chunk.min(bcap).max(1);
        }
        let split = yoco_tail_split(seq.prompt_len, seq.start_pos, fed, (chunk, yoco, exact));
        if split == 0 {
            return None;
        }
        let off = if split > exact || seq.prompt_len >= EXACT_SPLIT_MIN_PROMPT {
            split
        } else {
            1
        };
        let target = seq.prompt_len.saturating_sub(off);
        let page_cut = store_cut(&*self.engine, seq.prompt_len).filter(|&c| !bounded && fed < c);
        match ((fed < target).then_some(target), page_cut) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// Rows `seq` feeds from `fed` until its next cut.
    pub(super) fn cut_limit_at(&self, seq: &Seq, fed: usize) -> usize {
        let mut end = seq.fed + seq.pending();
        if let Some(t) = self.exact_target(seq, fed) {
            end = end.min(t);
        }
        if (self.exact_reuse() || self.reuse_exact)
            && let Some(&b) = self.coalesce_cuts[seq.slot as usize]
                .iter()
                .filter(|&&b| b > fed)
                .min()
        {
            end = end.min(b);
        }
        let mark = seq.marks.iter().rev().find(|&&b| b > fed).copied();
        let limit = mark.map_or(end, |b| end.min(b)).saturating_sub(fed);
        if fed == seq.fed
            && let Some(cap) = self.engine.bounded_chunk_cap(seq.slot)
        {
            return limit.min(cap);
        }
        limit
    }

    /// Folded row count absorbing `need` past `budget`, when worthwhile.
    pub fn fold_take(&self, budget: usize, used: usize, need: usize) -> Option<usize> {
        self.fold_scored(budget, used, need, false)
    }

    /// As `fold_take`, sizing every row as picked when `scored`.
    pub(crate) fn fold_scored(
        &self,
        budget: usize,
        used: usize,
        need: usize,
        scored: bool,
    ) -> Option<usize> {
        let (next, max_rows) = (used.saturating_add(need), self.engine.fold_cap());
        let (tail_fold, tail_fold_pad) = self.engine.tail_fold(self.decoding());
        let cap = budget.saturating_add(budget.saturating_mul(tail_fold) / 100);
        let b = self.engine.row_buckets();
        let size = |n| if scored { b.rows(n) } else { b.prompt(n) };
        let bucket = (next > budget && next <= cap.min(max_rows)).then(|| size(next))?;
        let pad = bucket.saturating_sub(size(budget));
        let r = tail_fold_pad;
        let fits = r == 0 || (next - budget).saturating_mul(r) >= pad;
        (bucket <= max_rows && fits).then_some(next)
    }

    /// Raises a pure-prefill `budget` to absorb a tail chunk.
    pub(super) fn fold_budget(&self, budget: usize) -> usize {
        let mut count = self.active.iter().filter(|s| s.prefilling());
        let single = count.next().is_some() && count.next().is_none();
        let cut = single && self.engine.pad_cut(self.decoding());
        let (mut used, mut pre) = (0usize, self.active.iter().filter(|s| s.prefilling()));
        let mut last = None;
        while self.decoding() == 0
            && let Some(seq) = pre.next()
        {
            if used.saturating_add(seq.pending()) <= budget {
                used += seq.pending();
                last = Some(seq);
            } else if pre.next().is_none() {
                let rows = self
                    .fold_take(budget, used, self.cut_limit_at(seq, seq.fed))
                    .unwrap_or(budget);
                return if cut { pad_cut(rows) } else { rows };
            } else {
                break;
            }
        }
        if cut
            && self.decoding() == 0
            && used > 0
            && let Some(seq) = last
        {
            return pad_cut(used.min(self.cut_limit_at(seq, seq.fed)));
        }
        budget
    }

    /// Trims rows before exact-tail splits and coalesce cuts.
    pub(super) fn split_exact_tail(&self, rows: &mut Vec<Row>) {
        let exact = self.exact_reuse();
        let yoco = self.engine.yoco_tail() > 0 && self.decoding() == 0;
        if !exact && !self.reuse_exact && !yoco {
            return;
        }
        for seq in &self.active {
            let cut = self.exact_target(seq, seq.fed);
            let cuts = &self.coalesce_cuts[seq.slot as usize];
            tessera_engine_hooks::trim_slot_rows(rows, seq.slot, seq.fed, cut, cuts);
        }
    }

    /// Hints the next host-PLE chunk during single-sequence prefill.
    pub(super) fn hint_ple(&mut self, at: usize, fed_now: usize, budget: usize) {
        let seq = &self.active[at];
        let rem = self.cut_limit_at(seq, seq.fed + fed_now);
        if rem == 0 {
            return;
        }
        let take = self.fold_take(budget, 0, rem).unwrap_or(rem.min(budget));
        let next: Vec<Row> = (fed_now..fed_now + take)
            .filter_map(|i| seq.row(i))
            .collect();
        if !next.is_empty() {
            self.engine.hint_next_ple(next);
        }
    }

    /// Saves a recurrent checkpoint for `active[idx]` at its current `fed`.
    pub(super) fn save_seq_snap(&mut self, idx: usize) -> Result<(), Error> {
        if !self.exact_reuse() {
            return Ok(());
        }
        let s = &self.active[idx];
        let (slot, fed, prompt_len) = (s.slot, s.fed, s.prompt_len);
        let band = self.engine.bounded_plan().map(|p| p.config.fixed());
        // Compaction changes rows past the band.
        if fed == 0 || fed > prompt_len || band.is_some_and(|f| fed > f) {
            return Ok(());
        }
        let forced = tessera_engine_hooks::take_cut(&mut self.coalesce_cuts[slot as usize], fed)
            && !self.waiting.is_empty();
        let (split, snaps) = (exact_tail_split(&*self.engine), &mut self.active[idx].snaps);
        let id = match band {
            Some(f) if fed == f => BAND_SNAP,
            _ => snaps.pick_or_force_with(fed, prompt_len, split, forced),
        };
        let saved = if forced {
            self.engine.copy_state(slot, id, true).unwrap_or(false)
        } else {
            self.engine.copy_state(slot, id, true)?
        };
        if saved {
            self.active[idx].snaps.record(fed, id);
        }
        if saved && band == Some(fed) {
            // Pinned, later snapshots leave the band's id alone.
            let snaps = std::mem::take(&mut self.active[idx].snaps).into_snaps();
            self.active[idx].snaps = SnapTrack::adopted(snaps, Some(id));
        }
        Ok(())
    }

    /// Releases a slot and retains reusable rows.
    pub(super) fn release_slot(
        &mut self,
        slot: u32,
        mut history: Vec<u32>,
        mut snaps: Vec<(usize, u32)>,
        (written, visual): (usize, Option<&tessera_engine_hooks::VisualPrompt>),
    ) {
        self.coalesce_cuts[slot as usize].clear();
        let floor = std::mem::take(&mut self.slot_floor[slot as usize]);
        self.engine.set_slot_visual(slot, None);
        self.engine.reset_slot(slot);
        let exact = self.exact_reuse();
        let text_end = super::visual_cut(visual, history.len());
        let matched = visual.filter(|_| self.engine.rank().is_none());
        if matched.is_none() {
            history.truncate(text_end);
        }
        if (exact && history.len() < written) || (!exact && floor > 0) {
            history.clear();
            snaps.clear();
        }
        let mut stale = false;
        if let Some(fixed) = self.engine.bounded_plan().map(|p| p.config.fixed()) {
            if visual.is_some() {
                history.clear();
                snaps.clear();
            } else if self.engine.stateful() && written > fixed {
                snaps.retain(|&(p, _)| p <= fixed);
                stale = true;
            }
            history.truncate(fixed);
        }
        let spill_end = text_end.min(history.len());
        if self.engine.stateful() {
            self.engine.spill_stateful_kv(
                self.kept.as_ref(),
                slot,
                &history[..spill_end],
                &snaps,
                true,
            );
        } else {
            self.engine
                .spill_kv(self.kept.as_ref(), slot, &history[..spill_end], true);
        }
        if let Some(kept) = &mut self.kept {
            if !exact && self.engine.stateful() {
                history.clear();
            }
            let mut key = tessera_engine_hooks::match_key(&history, matched).unwrap_or_default();
            // State is past the band: only snapshots match.
            if stale && !key.is_empty() {
                key.push(u128::MAX);
            }
            if exact {
                kept.finish_exact_key(slot, key, snaps, (0, written));
                kept.set_exact_floor(slot, floor);
            } else {
                kept.finish_key(slot, key);
            }
        } else {
            self.free.push(slot);
        }
        let e = &mut *self.engine;
        match self.kept.as_mut() {
            Some(k) => k.release(e, slot, |e, n| e.host_snap_fits(n), H::clear_state_snaps),
            None => e.clear_state_snaps(slot, &[]),
        }
    }
}

/// Decodes first, then prompts contiguously within the budget.
pub struct Fair;

impl Policy for Fair {
    fn pick(&mut self, seqs: &[&Seq], budget: usize) -> Vec<Row> {
        let mut rows: Vec<Row> = seqs
            .iter()
            .filter(|s| !s.prefilling())
            .filter_map(|s| s.row(0))
            .collect();
        for s in seqs.iter().filter(|s| s.prefilling()) {
            let room = budget.saturating_sub(rows.len());
            if room == 0 {
                break;
            }
            for i in 0..room.min(s.pending()) {
                if let Some(row) = s.row(i) {
                    rows.push(row);
                }
            }
        }
        rows
    }
}

/// Feeds answers alone for `batch:decode_steps` steps after mixed ones.
pub struct Hold {
    inner: Box<dyn Policy>,
    /// Held steps by the count of decoding answers.
    steps: Box<dyn Fn(usize) -> usize>,
    /// Answer-only steps left.
    held: usize,
}

impl Hold {
    pub fn new(inner: Box<dyn Policy>, steps: Box<dyn Fn(usize) -> usize>) -> Self {
        Self {
            inner,
            steps,
            held: 0,
        }
    }

    /// Ends the hold unless an answer row can feed.
    pub fn release(&mut self, feeds: bool) {
        if !feeds {
            self.held = 0;
        }
    }

    /// Whether a step with these rows offers answers alone.
    pub fn holds(&self, bulk: bool, answers: bool) -> bool {
        self.held > 0 && bulk && answers
    }

    /// Counts a launch of `bulk` prompt and `answers` answer owners.
    pub fn launched(&mut self, bulk: usize, answers: usize, decoding: usize) {
        self.held = match (bulk, answers) {
            (_, 0) => 0,
            (0, _) => self.held.saturating_sub(1),
            _ => (self.steps)(decoding),
        };
    }
}

impl Policy for Hold {
    fn pick(&mut self, seqs: &[&Seq], budget: usize) -> Vec<Row> {
        let ready = |s: &&Seq| !s.bulk() && s.pending() > 0;
        if self.holds(seqs.iter().any(|s| s.bulk()), seqs.iter().any(ready)) {
            let offered: Vec<&Seq> = seqs.iter().copied().filter(ready).collect();
            let rows = self.inner.pick(&offered, budget);
            if !rows.is_empty() {
                return rows;
            }
        }
        self.inner.pick(seqs, budget)
    }

    fn victim(&mut self, seqs: &[Seq]) -> Option<usize> {
        self.inner.victim(seqs)
    }

    fn turn(&mut self, seqs: &[Seq], context: usize) {
        let feeds = |s: &Seq| !s.bulk() && s.pending() > 0 && s.fed + s.pending() <= context;
        self.release(seqs.iter().any(feeds));
        self.inner.turn(seqs, context);
    }

    fn fed(&mut self, seqs: &[Seq], owners: &[usize]) {
        let bulk = owners.iter().filter(|&&at| seqs[at].bulk()).count();
        self.launched(bulk, owners.len() - bulk, decoding(seqs));
        self.inner.fed(seqs, owners);
    }
}

/// Offers prompts by virtual finish: rows left minus rows waited.
pub struct Order {
    inner: Box<dyn Policy>,
    /// Whether to sort, by the count of decoding answers.
    on: Box<dyn Fn(usize) -> bool>,
    /// That choice for this step, made at its first pick.
    now: Option<bool>,
}

impl Order {
    pub fn new(inner: Box<dyn Policy>, on: Box<dyn Fn(usize) -> bool>) -> Self {
        Self {
            inner,
            on,
            now: None,
        }
    }
}

impl Policy for Order {
    fn pick(&mut self, seqs: &[&Seq], budget: usize) -> Vec<Row> {
        let decoding = || seqs.iter().filter(|s| !s.prefilling() && s.pending() > 0);
        // Even a held first pick fixes the step's choice.
        let on = *self
            .now
            .get_or_insert_with(|| (self.on)(decoding().count()));
        let two = seqs.iter().filter(|s| s.bulk()).nth(1).is_some();
        if !on || !two || decoding().count() >= budget {
            return self.inner.pick(seqs, budget);
        }
        // Prompts trade places by finish, others keep theirs.
        let mut bulk: Vec<&Seq> = seqs.iter().copied().filter(|s| s.bulk()).collect();
        let left = |s: &&Seq| s.refeed.saturating_sub(s.fed) as i128;
        bulk.sort_unstable_by_key(|s| (left(s) - i128::from(s.waited), s.slot));
        let mut next = bulk.into_iter();
        let mut offered = Vec::with_capacity(seqs.len());
        for &s in seqs {
            offered.push(match s.bulk() {
                true => next.next().expect("a prompt for each place"),
                false => s,
            });
        }
        self.inner.pick(&offered, budget)
    }

    fn victim(&mut self, seqs: &[Seq]) -> Option<usize> {
        self.inner.victim(seqs)
    }

    fn turn(&mut self, seqs: &[Seq], context: usize) {
        self.now = None;
        self.inner.turn(seqs, context);
    }

    fn fed(&mut self, seqs: &[Seq], owners: &[usize]) {
        self.inner.fed(seqs, owners);
    }
}

impl Seq {
    /// Whether several prompt or replayed history rows wait.
    fn bulk(&self) -> bool {
        self.refeed.saturating_sub(self.fed) > 1
    }
}

impl<H: Host> Batch<'_, H> {
    /// Feeds the oldest read a chunk. Sends scores when done.
    pub(super) fn read(&mut self) -> Result<bool, Error> {
        let Some((mut seq, mut scores)) = self.reading.pop_front() else {
            return Ok(false);
        };
        let (budget, _) = self.rows();
        let need = seq.pending();
        let scored = seq.request.reads.len() > scores.len();
        let n = self
            .fold_scored(budget, 0, need, scored)
            .unwrap_or(need.min(budget));
        let rows: Vec<Row> = (0..n).filter_map(|i| seq.row(i)).collect();
        let (mut picks, mut ids) = (Vec::new(), Vec::new());
        for r in &seq.request.reads[scores.len()..] {
            let at = r.row as usize - seq.fed;
            if at >= n {
                break;
            }
            picks.push(at as u32);
            ids.push(r.ids.clone());
        }
        let step = self.page(&rows).and_then(|()| match picks.is_empty() {
            true => self.engine.fill(&rows).map(|()| Vec::new()),
            false => self.engine.scores(&rows, &picks, &ids),
        });
        match step {
            Ok(got) => scores.extend(got),
            Err(e) => {
                if let Some(ev) = Event::over_budget(&e, true) {
                    (seq.sink)(ev);
                    self.retire_failed(seq)?;
                    return Ok(true);
                }
                return Err(e);
            }
        }
        seq.history.extend(seq.pending.drain(..n));
        seq.fed += n;
        self.age(n);
        if seq.pending() > 0 {
            self.reading.push_front((seq, scores));
            return Ok(true);
        }
        (seq.sink)(Event::Scores(scores));
        (seq.sink)(Event::Done(Reason::Stop));
        self.retire(seq)?;
        Ok(true)
    }

    /// Frees a read's slot and queues it to start again.
    pub(super) fn unread(&mut self, seq: Seq) {
        let written = seq.history.len();
        self.release_slot(
            seq.slot,
            seq.history,
            seq.snaps.into_snaps(),
            (written, seq.request.visual.as_ref()),
        );
        let since = std::time::Instant::now();
        self.waiting.push_front((seq.request, (seq.sink, since)));
    }

    /// Runs one bounded prompt-logprobs chunk for an active prompt.
    pub(super) fn score_prompt(&mut self) -> Result<bool, Error> {
        let Some(at) = self.active.iter().position(Seq::scoring_prompt) else {
            return Ok(false);
        };
        let (budget, _) = self.rows();
        let vocab = self.engine.vocab().ok_or(Error::Scores)?;
        let cap = prompt_lp_chunk(vocab, budget, self.prompt_lp_mib());
        let top_n = self.active[at].request.prompt_logprobs.unwrap_or(0);
        let seq = &self.active[at];
        let need = seq.prompt_len - seq.fed;
        let n = need.min(cap).min(seq.pending());
        let rows: Vec<Row> = (0..n).filter_map(|i| seq.row(i)).collect();
        match self.page(&rows) {
            Ok(()) => {}
            Err(Error::Kept(tessera_kv::Error::NoRoom(_)))
                if self.preempt() || !self.reading.is_empty() =>
            {
                return Ok(true);
            }
            Err(e) => return self.fail_over_budget(&rows, e),
        }
        let n = rows.len();
        let s = &self.active[at];
        let (fed0, sent0) = (s.fed, s.prompt_lp_sent);
        let mut plan = PromptLpPlan::of(fed0, n, s.prompt_len, s.request.max_tokens, sent0);
        // Targets stop at the last prompt token, before forced ones.
        let end = s.request.tokens.len().saturating_sub(fed0 + 1);
        plan.score_n = plan.score_n.min(end);
        if plan.pick_n == 0 || (plan.is_last && !plan.need_gen && plan.scored() == 0) {
            let mut seq = self.active.swap_remove(at);
            (seq.sink)(Event::Done(Reason::Length));
            self.retire(seq)?;
            return Ok(true);
        }
        let picks = plan.picks();
        if picks.is_empty() {
            if let Err(e) = self.engine.fill(&rows) {
                return self.fail_over_budget(&rows, e);
            }
            self.launched(&[(at, false)], n);
            self.active[at].advance(n, SampleTarget::Ids(&[]), None);
            self.save_points(at, true)?;
            return Ok(true);
        }
        let (mut logits, vocab) = match self.engine.logits_for(&rows, &picks) {
            Ok(out) => out,
            Err(e) => return self.fail_over_budget(&rows, e),
        };
        self.launched(&[(at, plan.is_last)], n);
        let mut emit_ok = true;
        let scored_n = plan.scored();
        if scored_n > 0 {
            let mut targets = Vec::with_capacity(scored_n);
            for i in plan.skip..plan.score_n {
                targets.push(self.active[at].pending[i + 1]);
            }
            let slice = &logits[..scored_n * vocab];
            let scored: Vec<TokenLogprob> = TokenLogprob::score_rows(&targets, slice, vocab, top_n)
                .into_iter()
                .flatten()
                .collect();
            emit_ok = (self.active[at].sink)(Event::PromptLogprobs(scored));
            self.active[at].prompt_lp_sent = sent0.max(fed0 + plan.score_n);
        }
        if !emit_ok || (plan.is_last && !plan.need_gen) {
            let mut seq = self.active.swap_remove(at);
            seq.history.extend(seq.pending.drain(..n));
            seq.fed += n;
            let reason = if emit_ok {
                Reason::Length
            } else {
                Reason::Stop
            };
            (seq.sink)(Event::Done(reason));
            self.retire(seq)?;
            return Ok(true);
        }
        if !plan.is_last {
            self.active[at].advance(n, SampleTarget::Ids(&[]), None);
            self.save_points(at, true)?;
            return Ok(true);
        }
        let allowed = self.allowed(&[(at, true)]);
        let seq = &mut self.active[at];
        let row = &mut logits[scored_n * vocab..(scored_n + 1) * vocab];
        let mask = allowed.as_ref().map(|a| &a[0]);
        let w = seq.sampler.weights(row, mask, &seq.edits);
        let u = seq.sampler.unit();
        let lp = seq
            .request
            .logprobs
            .map(|k| TokenLogprob::drawn(&w, u, row, k));
        let mut picked = Picked::Drawn(vec![w], vec![u], vec![lp]);
        let gen_lp = picked.take_lp(0);
        if let Some(reason) = seq.advance(n, picked.target(0), gen_lp) {
            (seq.sink)(Event::Done(reason));
            self.save_points(at, false)?;
            self.finish(at)?;
        } else {
            self.save_points(at, true)?;
        }
        Ok(true)
    }
}
