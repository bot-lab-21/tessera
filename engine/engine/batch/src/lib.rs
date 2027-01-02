//! Many answers in flight, one step feeding them all.

use std::collections::VecDeque;
use std::time::Instant;
use tessera_engine_hooks::guide::{Edit, settle};
use tessera_engine_hooks::kept::{ExactAdopt, Kept, SnapTrack, Totals};
use tessera_engine_hooks::lanes::Lanes;
use tessera_engine_hooks::sample::{Sampler, Target, Weights, accept, take};
use tessera_engine_hooks::{
    Allowed, CoalesceCfg, CoalesceCuts, CoalesceLeader, Error, Event, Live, LiveId, Reason,
    Request, Row, Sink, TokenLogprob, VisualPrompt, pick_waiting,
};

mod budget;
mod host;
mod live;
mod marks;
mod runtime;

pub use host::{Host, capacity_err, ends};
use runtime::Order;
pub use runtime::{Fair, Hold};

use tessera_engine_settings::metrics::{
    LoadGauge, MADE, PREEMPTIONS, PROMPT, PROMPT_CACHED, QUEUE_WAIT,
};

/// An answer in flight, in its slot.
pub struct Seq {
    pub slot: u32,
    request: Request,
    sink: Sink,
    /// Tokens fed: the prompt, then each answer token.
    fed: usize,
    /// Prompt tokens already cached when this sequence was admitted.
    start_pos: usize,
    /// Prompt length in tokens, plus tokens forced at admission.
    prompt_len: usize,
    /// End of the prompt or of history replayed after pauses.
    refeed: usize,
    waited: u64,
    /// Saved recurrent state checkpoints for this slot.
    snaps: SnapTrack,
    /// The tokens of the fed rows.
    history: Vec<u32>,
    /// Tokens to feed: the prompt, then picked and forced tokens.
    pending: VecDeque<u32>,
    made: usize,
    /// Choices for the next pick.
    next: Allowed,
    /// Changes to the next pick's logits.
    edits: Vec<Edit>,
    /// Per-sequence token sampler.
    sampler: Sampler,
    /// Prompt boundaries to save, last first.
    marks: Vec<usize>,
    /// Prompt logprob positions already emitted.
    prompt_lp_sent: usize,
    /// The live sequence this answer extends.
    live: Option<LiveId>,
}

impl Seq {
    /// An answer in `slot` with `skip` prompt tokens fed.
    fn new(slot: u32, request: Request, sink: Sink, skip: usize, snaps: SnapTrack) -> Self {
        let n = request.tokens.len();
        Seq {
            slot,
            pending: request.tokens[skip..].iter().copied().collect(),
            history: request.tokens[..skip].to_vec(),
            prompt_len: n,
            refeed: n,
            waited: 0,
            snaps,
            sampler: Sampler::of(&request),
            request,
            sink,
            fed: skip,
            start_pos: skip,
            made: 0,
            next: Allowed::Any,
            edits: Vec::new(),
            marks: Vec::new(),
            prompt_lp_sent: 0,
            live: None,
        }
    }

    /// The row feeding pending token `i`.
    pub fn row(&self, i: usize) -> Option<Row> {
        Some(Row {
            slot: self.slot,
            token: *self.pending.get(i)?,
            position: (self.fed + i) as u32,
        })
    }

    /// Tokens still to feed.
    pub fn pending(&self) -> usize {
        self.pending.len()
    }

    /// Whether more than one token waits, as with a prompt.
    pub fn prefilling(&self) -> bool {
        self.pending.len() > 1
    }

    /// Whether this sequence still needs prompt logprob scoring.
    pub(crate) fn scoring_prompt(&self) -> bool {
        let forced = self.prompt_len - self.request.tokens.len();
        self.request.prompt_logprobs.is_some() && self.fed < self.prompt_len && self.made == forced
    }

    /// Counts `n` tokens fed. `target` gives the token after them.
    fn advance(&mut self, n: usize, target: Target, lp: Option<TokenLogprob>) -> Option<Reason> {
        self.history.extend(self.pending.drain(..n));
        self.fed += n;
        if !self.pending.is_empty() {
            return None;
        }
        let (_, id) = accept(&[], target);
        if let Some(guide) = &mut self.request.guide
            && guide.accept(id).is_err()
        {
            return Some(Reason::Guide);
        }
        if let Some(reason) = self.take(id, lp) {
            return Some(reason);
        }
        self.pending.push_back(id);
        self.settle()
    }

    /// Takes an answer token and sends it.
    fn take(&mut self, id: u32, lp: Option<TokenLogprob>) -> Option<Reason> {
        let mut lp = lp;
        self.sampler.saw(&[id]);
        take(&self.request, &mut self.made, id, || {
            MADE.add(1);
            if let Some(entry) = lp.take()
                && !(self.sink)(Event::Logprob(entry))
            {
                return false;
            }
            (self.sink)(Event::Token(id))
        })
    }

    /// Adds forced and single-choice tokens, then reads the next set.
    fn settle(&mut self) -> Option<Reason> {
        let mut guide = self.request.guide.take()?;
        let logprobs = self.request.logprobs;
        let out = settle(&mut *guide, |id| {
            let lp = logprobs.map(|top_n| TokenLogprob::forced(id, top_n));
            let reason = self.take(id, lp);
            if reason.is_none() {
                self.pending.push_back(id);
            }
            reason
        });
        self.request.guide = Some(guide);
        match out {
            Ok((next, edits)) => {
                (self.next, self.edits) = (next, edits);
                None
            }
            Err(reason) => Some(reason),
        }
    }
}

/// Result of launching one batch step.
enum StepOut {
    Filled(bool),
    Picked(Picked),
}

/// One launch's result for each pick.
enum Picked {
    Ids(Vec<u32>),
    Drawn(Vec<Weights>, Vec<f32>, Vec<Option<TokenLogprob>>),
}

impl Picked {
    /// The target of pick `k`.
    fn target(&self, k: usize) -> Target<'_> {
        match self {
            Picked::Ids(ids) => Target::Ids(&ids[k..=k]),
            Picked::Drawn(rows, units, _) => Target::Drawn(&rows[k..=k], &units[k..=k]),
        }
    }

    /// Takes the logprob of pick `k`, if sampled with logprobs.
    fn take_lp(&mut self, k: usize) -> Option<TokenLogprob> {
        match self {
            Picked::Ids(_) => None,
            Picked::Drawn(_, _, lps) => lps.get_mut(k).and_then(Option::take),
        }
    }
}

/// Which rows the next step feeds, within a row budget.
pub trait Policy {
    fn pick(&mut self, seqs: &[&Seq], budget: usize) -> Vec<Row>;

    /// The answer to pause when the shared pool fills.
    fn victim(&mut self, seqs: &[Seq]) -> Option<usize> {
        seqs.len().checked_sub(1)
    }

    /// Starts a step, before waiting answers join.
    fn turn(&mut self, _seqs: &[Seq], _context: usize) {}

    /// After a launch fed rows of each `seqs[at]`.
    fn fed(&mut self, _seqs: &[Seq], _owners: &[usize]) {}
}

/// Prefix length before the first visual span.
pub fn visual_cut(visual: Option<&VisualPrompt>, len: usize) -> usize {
    match visual {
        None => len,
        Some(v) => v.first_span_pos().min(len),
    }
}

/// Answers a batch gave up when its engine closed.
pub struct Parked<H: Host> {
    waiting: VecDeque<(Request, (Sink, Instant))>,
    paused: VecDeque<Seq>,
    profile: Option<H::Profile>,
    load: LoadGauge,
}

impl<H: Host> Default for Parked<H> {
    fn default() -> Self {
        Self {
            waiting: VecDeque::new(),
            paused: VecDeque::new(),
            profile: None,
            load: LoadGauge::default(),
        }
    }
}

/// Many answers over one engine, a step at a time.
pub struct Batch<'a, H: Host> {
    engine: &'a mut H,
    policy: Box<dyn Policy>,
    waiting: VecDeque<(Request, (Sink, Instant))>,
    /// Active answers paused when the shared pool filled.
    paused: VecDeque<Seq>,
    active: Vec<Seq>,
    /// Admitted reads, oldest first, with their scores so far.
    reading: VecDeque<(Seq, Vec<Vec<f32>>)>,
    free: Vec<u32>,
    /// Set when finished answers keep their rows.
    kept: Option<Kept>,
    /// Set when `reuse()` explicitly enabled prefix caching.
    reuse_exact: bool,
    /// The most rows one step feeds, when asked.
    budget: Option<usize>,
    /// Waiting answers stay waiting.
    closed: bool,
    /// Saved prompt prefixes, when asked.
    marks: Option<marks::Marks>,
    /// Coalesced prefix cut targets per slot, ascending.
    coalesce_cuts: CoalesceCuts,
    /// Minimum clean row per slot after `Wants::EARLY`.
    slot_floor: Vec<usize>,
    /// Live sequences by slot.
    live: Vec<Option<Live>>,
    load: LoadGauge,
}

impl<'a, H: Host> Batch<'a, H> {
    pub fn new(engine: &'a mut H, policy: Box<dyn Policy>) -> Self {
        let slots = engine.slots();
        let free = (0..slots as u32).rev().collect();
        let shared = engine.lanes().is_some_and(Lanes::shared)
            || engine.min_pool_pages() < engine.max_pool_pages();
        if let Some(lanes) = engine.lanes_mut() {
            lanes.reset();
        }
        let cuts = CoalesceCuts::new(slots, |kernel, name| engine.knob(kernel, name));
        let policy = Box::new(Hold::new(
            Box::new(Order::new(policy, engine.order_by())),
            engine.decode_steps_by(),
        ));
        let mut batch = Self {
            engine,
            policy,
            waiting: VecDeque::new(),
            paused: VecDeque::new(),
            active: Vec::new(),
            reading: VecDeque::new(),
            free,
            kept: None,
            reuse_exact: false,
            budget: None,
            closed: false,
            marks: None,
            coalesce_cuts: cuts,
            slot_floor: vec![0; slots],
            live: (0..slots).map(|_| None).collect(),
            load: LoadGauge::default(),
        };
        if shared {
            batch.init_kept();
        }
        batch
    }

    /// As `new`, with the answers another batch parked.
    pub fn resumed(engine: &'a mut H, policy: Box<dyn Policy>, mut parked: Parked<H>) -> Self {
        if let Some(profile) = parked.profile.take() {
            engine.resume_profile(profile);
        }
        let mut batch = Self::new(engine, policy);
        batch.waiting = std::mem::take(&mut parked.waiting);
        batch.paused = std::mem::take(&mut parked.paused);
        batch.load = std::mem::take(&mut parked.load);
        batch
    }

    /// Pauses every answer. Gives them up with the queue.
    pub fn park(mut self) -> Result<Parked<H>, Error> {
        if self.live.iter().any(Option::is_some) {
            return Err(Error::Live("live sequences stay in their batch"));
        }
        let profile = self.engine.park_profile()?;
        while let Some(seq) = self.active.pop() {
            self.pause(seq);
        }
        while let Some((seq, _)) = self.reading.pop_back() {
            self.unread(seq);
        }
        self.load
            .set((0, self.waiting.len() + self.paused.len()), 0);
        Ok(Parked {
            waiting: self.waiting,
            paused: self.paused,
            profile,
            load: self.load,
        })
    }

    /// Whether waiting answers may start.
    pub fn admitting(&mut self, on: bool) {
        self.closed = !on;
    }

    /// Answers that hold a slot or lost one.
    pub fn running(&self) -> usize {
        self.active.len() + self.paused.len() + self.reading.len()
    }

    /// Device bytes the engine holds now.
    pub fn bytes(&self) -> u64 {
        self.engine.bytes()
    }

    fn init_kept(&mut self) {
        let (slots, context) = (self.engine.slots(), self.engine.context());
        let context = self
            .engine
            .bounded_c_max()
            .map_or(context, |c| c.min(context));
        let kept = match self.engine.lanes() {
            Some(lanes) => Kept::paged(slots, context, lanes.pages(), lanes.page),
            None => Kept::new(slots, context),
        };
        self.kept = Some(kept.with_slack(self.engine.exact_tail_slack()));
    }

    fn exact_reuse(&self) -> bool {
        self.reuse_exact && self.engine.exact_tail_reusable()
    }

    /// Finished answers keep rows. Set it before any step.
    pub fn reuse(&mut self) {
        self.reuse_exact = true;
        if self.kept.is_none() {
            self.init_kept();
        }
    }

    /// The kept rows' totals. None without `reuse`.
    pub fn totals(&self) -> Option<Totals> {
        self.kept.as_ref().map(Kept::totals)
    }

    /// Queues an answer. An unfit prompt ends at once.
    pub fn submit(&mut self, request: Request, mut sink: Sink) {
        if request.is_cancelled() {
            return;
        }
        let long = request.tokens.len() > self.engine.context();
        let rows = request.reads.iter().map(|r| r.row);
        let past = rows.clone().any(|r| r as usize >= request.tokens.len());
        let sorted = rows.clone().zip(rows.skip(1)).all(|(a, b)| a < b);
        if request.tokens.is_empty() || long || past || !sorted {
            sink(Event::Done(Reason::Context));
            return;
        }
        if request.max_tokens == 0 && request.reads.is_empty() && request.prompt_logprobs.is_none()
        {
            sink(Event::Done(Reason::Length));
            return;
        }
        self.waiting.push_back((request, (sink, Instant::now())));
        self.publish_load();
    }

    /// Whether any answer is queued or in flight.
    pub fn busy(&self) -> bool {
        !self.waiting.is_empty() || self.running() > 0
    }

    /// Picks the next waiting request, coalescing shared cold prefixes.
    fn place_coalesced(&mut self) -> Result<Option<(usize, ExactAdopt, usize)>, Error> {
        let (exact, st) = (self.exact_reuse(), self.engine.stateful());
        let on = !self.waiting.is_empty()
            && self.engine.rank().is_none_or(|r| r == 0)
            && self.engine.bounded_plan().is_none()
            && (exact || (!st && self.reuse_exact));
        for pregrow in [true, false] {
            let mut ls = Vec::new();
            for s in self.active.iter() {
                if on
                    && s.request.visual.is_none()
                    && !self.engine.has_slot_visual(s.slot)
                    && s.request.reads.is_empty()
                    && (st || s.fed >= self.slot_floor[s.slot as usize])
                {
                    let d = (s.prompt_len, s.fed, s.fed);
                    let l = CoalesceLeader::of(
                        s.slot,
                        &s.request.tokens,
                        d,
                        Some(&s.snaps),
                        s.request.steering.namespace,
                    );
                    ls.push(if s.pending() > 0 { l } else { l.fixed() });
                }
            }
            let cfg = CoalesceCfg::batch(on, exact, st)
                .with_pregrow(pregrow)
                .with_visual_reuse(self.engine.rank().is_none());
            let q = (self.kept.as_mut(), &mut self.free, &self.waiting, 0);
            let cuts = &mut self.coalesce_cuts;
            let (r, (soft, hard)) = pick_waiting(q, &ls, cuts, cfg, !st || exact, |_, _| true);
            if r.is_some() || soft == 0 || !pregrow {
                return Ok(r);
            }
            self.best_effort_admit(soft, hard)?;
        }
        Ok(None)
    }

    /// Restores adopted slot state and pages, then seeds PLE history.
    fn adopt(&mut self, ad: &ExactAdopt, tokens: &[u32], text_end: usize) -> Result<usize, Error> {
        let text = &tokens[..text_end];
        let res = (|| {
            self.engine.clear_state_snaps(ad.slot, &ad.keep());
            let (skip, restored) = self.load_mark(ad.slot, text, (ad.skip, ad.restored))?;
            if let Some(id) = restored
                && !self.engine.restore_state(ad.slot, ad.source_slot, id)?
            {
                return Err(Error::RowPlace);
            }
            let skip =
                self.engine
                    .restore_slot_kv(self.kept.as_mut(), ad.slot, text, skip, true)?;
            if skip > 0 {
                self.engine.seed_ple(ad.slot, &tokens[..skip]);
            }
            self.engine.rewind_bounded(ad.slot, skip);
            Ok(skip)
        })();
        if res.is_err() {
            self.release_slot(ad.slot, Vec::new(), Vec::new(), (0, None));
        }
        res
    }

    /// Resumes paused answers, then admits waiting ones.
    fn admit(&mut self) -> Result<(), Error> {
        while let Some(front) = self.paused.front() {
            if self.kept.is_none() && self.free.is_empty() {
                return Ok(());
            }
            let (len, has_vis, prompt_lp, ns) = (
                front.pending.len(),
                front.request.visual.is_some(),
                front.request.prompt_logprobs.is_some(),
                front.request.steering.namespace,
            );
            if let Some(soft) = self
                .kept
                .as_ref()
                .and_then(|k| k.grow_needed_for_admit(len))
            {
                let hard = self
                    .kept
                    .as_ref()
                    .and_then(|k| k.admit_hard_grow(len))
                    .unwrap_or(0);
                self.best_effort_admit(soft, hard)?;
            }
            let exact = self.exact_reuse();
            let limit = if (self.engine.stateful() && !exact) || has_vis || prompt_lp {
                0
            } else {
                len.saturating_sub(1)
            };
            let tokens = self.paused.front_mut().unwrap().pending.make_contiguous();
            let placed = match &mut self.kept {
                Some(kept) => kept.admit_scoped(tokens, limit, (exact, 0), ns),
                None => self.free.pop().map(|s| ExactAdopt::plain(s, 0)),
            };
            let Some(ad) = placed else {
                return Ok(());
            };
            let mut seq = self.paused.pop_front().expect("a paused answer");
            let skip = match self.adopt(&ad, &seq.pending.make_contiguous()[..limit], limit) {
                Ok(skip) => skip,
                Err(e) => {
                    self.paused.push_front(seq);
                    return Err(e);
                }
            };
            seq.marks = self.plan_marks(seq.pending.make_contiguous(), skip, &seq.request);
            (seq.slot, seq.fed, seq.start_pos) = (ad.slot, skip, skip);
            seq.snaps = SnapTrack::adopted(ad.snaps, ad.restored);
            seq.history = seq.pending.drain(..skip).collect();
            self.coalesce_cuts[ad.slot as usize].clear();
            self.slot_floor[ad.slot as usize] = 0;
            self.engine.steer_slot(ad.slot, seq.request.steering)?;
            self.engine
                .set_slot_visual(ad.slot, seq.request.visual.clone());
            self.active.push(seq);
        }
        if self.closed {
            return Ok(());
        }
        while let Some((idx, ad, limit)) = self.place_coalesced()? {
            self.coalesce_cuts[ad.slot as usize].clear();
            self.slot_floor[ad.slot as usize] = 0;
            let (request, (sink, enqueued)) = self.waiting.remove(idx).expect("a waiting answer");
            let text_end = visual_cut(request.visual.as_ref(), limit);
            let skip = self.adopt(&ad, &request.tokens[..limit], text_end)?;
            if let Some(msg) =
                self.check_admit_budget(request.tokens.len(), request.tokens.len() - skip)?
            {
                let mut sink = sink;
                sink(Event::Error {
                    message: msg,
                    retryable: !self.active.is_empty(),
                });
                let snaps = SnapTrack::adopted(ad.snaps, ad.restored).into_snaps();
                self.release_slot(
                    ad.slot,
                    request.tokens[..skip].to_vec(),
                    snaps,
                    (skip, request.visual.as_ref()),
                );
                self.maybe_shrink_kv_pool()?;
                continue;
            }
            let marks = self.plan_marks(&request.tokens, skip, &request);
            PROMPT.add(request.tokens.len() as u64);
            if skip > 0 {
                PROMPT_CACHED.add(skip as u64);
            }
            QUEUE_WAIT.observe(enqueued.elapsed().as_micros() as u64);
            let snaps = SnapTrack::adopted(ad.snaps, ad.restored);
            let mut seq = Seq::new(ad.slot, request, sink, skip, snaps);
            seq.marks = marks;
            self.engine.steer_slot(ad.slot, seq.request.steering)?;
            self.engine
                .set_slot_visual(ad.slot, seq.request.visual.clone());
            if skip > 0 {
                (seq.sink)(Event::Kept(skip));
            }
            if !seq.request.reads.is_empty() {
                self.reading.push_back((seq, Vec::new()));
                continue;
            }
            match seq.settle() {
                Some(reason) => {
                    (seq.sink)(Event::Done(reason));
                    self.retire(seq)?;
                }
                None => {
                    seq.prompt_len = seq.fed + seq.pending.len();
                    self.active.push(seq);
                }
            }
        }
        self.publish_load();
        Ok(())
    }

    /// Each pick's answer, and whether that answer keeps the pick.
    fn owners(&self, rows: &[Row], ends: &[u32]) -> Vec<(usize, bool)> {
        let mut out = Vec::with_capacity(ends.len());
        for &end in ends {
            let slot = rows[end as usize].slot;
            let at = self.active.iter().position(|s| s.slot == slot);
            let at = at.expect("an active slot");
            let mine = rows.iter().filter(|r| r.slot == slot).count();
            out.push((at, mine == self.active[at].pending.len()));
        }
        out
    }

    /// Each pick's allowed set, if any kept pick is limited.
    pub(crate) fn allowed(&self, owners: &[(usize, bool)]) -> Option<Vec<Allowed>> {
        let mut out = vec![Allowed::Any; owners.len()];
        let mut limited = false;
        let words = self.engine.words();
        for (k, &(at, keep)) in owners.iter().enumerate() {
            let seq = &self.active[at];
            let hold = seq.made < seq.request.min_tokens && !seq.request.stop.is_empty();
            let think = keep
                .then(|| seq.sampler.narrow(Some(&seq.next), words))
                .flatten();
            if keep && (hold || think.is_some() || seq.next != Allowed::Any) {
                let next = think.unwrap_or_else(|| seq.next.clone());
                out[k] = match hold {
                    true => next.ban(&seq.request.stop, words),
                    false => next,
                };
                limited = true;
            }
        }
        limited.then_some(out)
    }

    /// Gives each fed slot the pages its rows need.
    fn page(&mut self, rows: &[Row]) -> Result<(), Error> {
        if self.kept.is_none() || self.engine.lanes().is_none() {
            return Ok(());
        }
        let rows = self.frame_rows(rows);
        while let Some(kept) = &mut self.kept {
            match self.engine.grow_kept(kept, &rows) {
                Ok(()) => break,
                Err(Error::Kept(tessera_kv::Error::NoRoom(extra))) => {
                    let cur = kept.pool_pages();
                    let max = self.engine.max_pool_pages();
                    let target = (cur * self.grow_percent() / 100).max(cur + extra).min(max);
                    if cur >= max || !self.grow_kv_pool(target)? {
                        return Err(Error::Kept(tessera_kv::Error::NoRoom(extra)));
                    }
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    fn finish(&mut self, i: usize) -> Result<(), Error> {
        let seq = self.active.swap_remove(i);
        self.retire(seq)
    }

    /// Pauses the policy's victim to free shared pages.
    fn preempt(&mut self) -> bool {
        if self.active.len() <= 1 {
            return false;
        }
        let Some(at) = self.paused_victim() else {
            return false;
        };
        let seq = self.active.remove(at);
        self.pause(seq);
        PREEMPTIONS.add(1);
        true
    }

    /// Queues an answer to feed again from its first token.
    fn pause(&mut self, mut seq: Seq) {
        let (mut all, kept_on) = (
            std::mem::take(&mut seq.history),
            self.kept.is_some() || self.engine.has_kv_store(),
        );
        let (written, kept_tokens) = (all.len(), if kept_on { all.clone() } else { Vec::new() });
        all.extend(seq.pending.drain(..));
        let snaps = std::mem::take(&mut seq.snaps).into_snaps();
        self.release_slot(
            seq.slot,
            kept_tokens,
            snaps,
            (written, seq.request.visual.as_ref()),
        );
        seq.pending = all.into();
        (seq.fed, seq.refeed) = (0, seq.refeed.max(written));
        self.paused.push_front(seq);
    }

    /// Frees an answer's slot, or keeps its rows.
    fn retire(&mut self, seq: Seq) -> Result<(), Error> {
        if seq.live.is_some() {
            self.live_back(seq);
            return Ok(());
        }
        let written = seq.history.len();
        self.release_slot(
            seq.slot,
            seq.history,
            seq.snaps.into_snaps(),
            (written, seq.request.visual.as_ref()),
        );
        self.maybe_shrink_kv_pool()
    }

    /// Publishes current active and waiting request gauges.
    fn publish_load(&mut self) {
        let w = self.waiting.len() + self.paused.len();
        self.load
            .set((self.active.len() + self.reading.len(), w), 0);
    }

    /// Starts or flushes dynamic profiling on the engine.
    pub fn settle(&mut self) -> Result<(), Error> {
        self.engine.settle()
    }

    /// One step of the policy's rows. False when nothing ran.
    pub fn step(&mut self) -> Result<bool, Error> {
        self.engine.settle()?;
        let ran = self.turn();
        self.publish_load();
        if let Some(kept) = &self.kept {
            kept.publish();
        }
        self.engine.settle()?;
        ran
    }

    /// Runs the device launch for `rows` without mutating sequence positions.
    fn launch_rows(
        &mut self,
        rows: &[Row],
        ends: &[u32],
        owners: &[(usize, bool)],
        budget: usize,
    ) -> Result<StepOut, Error> {
        // Every pick is dropped, so skip the head.
        if owners.iter().all(|&(_, keep)| !keep) {
            if self.engine.has_ple() && owners.len() == 1 {
                self.hint_ple(owners[0].0, rows.len(), budget);
            }
            let early = self.can_yoco_early(rows, owners);
            match early {
                true => self.fill_yoco_early(rows, owners)?,
                false => self.engine.fill(rows)?,
            }
            self.tick_dropped(owners);
            return Ok(StepOut::Filled(early));
        }
        let is_s = |s: &Seq| !s.request.sampling.greedy();
        let kept = |p: &dyn Fn(&Seq) -> bool| owners.iter().any(|&(a, k)| k && p(&self.active[a]));
        let sampling = kept(&is_s);
        let edited = kept(&|s| !s.edits.is_empty());
        // Edits the device head cannot hold go to the host.
        let host_ed = edited && kept(&|s| !self.engine.edits_for_device(&s.edits));
        let need_lp = kept(&|s| s.request.logprobs.is_some());
        let any_s = self.active.iter().any(is_s);
        let need_logits = sampling || need_lp || host_ed || (any_s && self.engine.narrow_logits());
        let drop_s = owners.iter().any(|&(a, k)| !k && is_s(&self.active[a]));
        let exact = need_logits && drop_s && self.engine.exact_sampled();
        let picked = match (need_logits, edited, self.allowed(owners)) {
            (true, false, None) if !need_lp && self.engine.can_sample_rows() => {
                let mut params = Vec::with_capacity(owners.len());
                for &(at, keep) in owners {
                    let s = &mut self.active[at].sampler;
                    params.push(match keep || !exact {
                        true => s.device_row(),
                        false => s.ahead_row_temp(0, s.active_temp()),
                    });
                }
                Picked::Ids(self.engine.last_sampled(rows, &params)?)
            }
            (true, _, allowed) => {
                let (mut logits, vocab) = self.engine.last_logits(rows)?;
                let (mut weights, mut units, mut lps) = (Vec::new(), Vec::new(), Vec::new());
                for (k, &(at, keep)) in owners.iter().enumerate() {
                    let seq = &mut self.active[at];
                    let row = &mut logits[k * vocab..(k + 1) * vocab];
                    let (s, mask) = (&mut seq.sampler, allowed.as_ref().map(|a| &a[k]));
                    let w = s.weights(row, mask, if keep { &seq.edits } else { &[] });
                    let u = match keep || !exact {
                        true => s.unit(),
                        false => s.unit_at(0),
                    };
                    let lp = seq.request.logprobs.filter(|_| keep);
                    lps.push(lp.map(|n| TokenLogprob::drawn(&w, u, row, n)));
                    weights.push(w);
                    units.push(u);
                }
                Picked::Drawn(weights, units, lps)
            }
            (false, true, allowed) => {
                let allowed = allowed.unwrap_or_else(|| vec![Allowed::Any; ends.len()]);
                let ed = |&(a, k): &(usize, bool)| if k { &self.active[a].edits[..] } else { &[] };
                let edits: Vec<&[Edit]> = owners.iter().map(ed).collect();
                Picked::Ids(self.engine.last_edited(rows, &allowed, &edits)?)
            }
            (false, false, Some(allowed)) => {
                Picked::Ids(self.engine.guided(rows, &allowed, !any_s)?)
            }
            (false, false, None) => Picked::Ids(self.engine.last(rows)?),
        };
        if !need_logits {
            self.tick_dropped(owners);
        }
        Ok(StepOut::Picked(picked))
    }

    fn turn(&mut self) -> Result<bool, Error> {
        self.drop_cancelled()?;
        self.policy.turn(&self.active, self.engine.context());
        self.admit()?;
        while self.fit()? {
            self.admit()?;
        }
        let read = self.read()?;
        let scored = self.score_prompt()?;
        let (budget, mixed) = self.rows();
        let rows = loop {
            let seqs: Vec<&Seq> = self.active.iter().filter(|s| !s.scoring_prompt()).collect();
            let mut rows = self.policy.pick(&seqs, self.fold_budget(mixed));
            self.trim_rows(&mut rows);
            // Cores can divide the KV stores of sorted rows.
            rows.sort_by_key(|r| r.slot);
            if rows.is_empty() {
                return Ok(read || scored);
            }
            match self.page(&rows) {
                Ok(()) => break rows,
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if self.preempt() => continue,
                // Answers wait until the read frees its pages.
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if !self.reading.is_empty() => {
                    return Ok(true);
                }
                Err(e) => return self.fail_over_budget(&rows, e),
            }
        };
        let ends = ends(&rows);
        let owners = self.owners(&rows, &ends);
        let launched = match self.launch_rows(&rows, &ends, &owners, budget) {
            Ok(out) => out,
            Err(e) => return self.fail_over_budget(&rows, e),
        };
        let mut picked = match launched {
            StepOut::Filled(early) => {
                self.launched(&owners, rows.len());
                for &(at, _) in &owners {
                    let seq = &mut self.active[at];
                    let n = rows.iter().filter(|r| r.slot == seq.slot).count();
                    seq.advance(n, Target::Ids(&[]), None);
                }
                for &(at, _) in &owners {
                    self.save_points(at, !early)?;
                }
                return Ok(true);
            }
            StepOut::Picked(p) => p,
        };
        self.launched(&owners, rows.len());
        // Advance every slot before optional checkpoint saves.
        let (mut done, mut save, mut warm) = (Vec::new(), Vec::new(), Vec::new());
        let has_ple = self.engine.has_ple();
        for (i, seq) in self.active.iter_mut().enumerate() {
            let n = rows.iter().filter(|r| r.slot == seq.slot).count();
            let Some(k) = ends.iter().position(|e| rows[*e as usize].slot == seq.slot) else {
                continue;
            };
            let at_prefill = seq.fed + n <= seq.prompt_len;
            let lp = picked.take_lp(k);
            if let Some(reason) = seq.advance(n, picked.target(k), lp) {
                (seq.sink)(Event::Done(reason));
                done.push(i);
            } else {
                if has_ple && !seq.prefilling() {
                    warm.extend(seq.row(0));
                }
                save.push((i, at_prefill));
            }
        }
        if !warm.is_empty() {
            // Each rank warms its range of the sorted rows.
            warm.sort_by_key(|r| r.slot);
            self.engine.warm_ple(warm);
        }
        let mut err = None;
        for (i, at_prefill) in save {
            err = err.or_else(|| self.save_points(i, at_prefill).err());
        }
        for i in done.into_iter().rev() {
            err = err.or_else(|| self.save_points(i, false).err());
            if let Err(e) = self.finish(i) {
                err.get_or_insert(e);
            }
        }
        err.map_or(Ok(true), Err)
    }
}
