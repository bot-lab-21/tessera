//! Draft-length selection, cooldown, and tap buffering.

use super::timing::StepTiming;
use super::{DEFAULT_LEVELS, MAX_K, SpecLen, TapAccum};
use std::cell::Cell;
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::{Error, Hooks, TapsBuf, row_bucket};
use tessera_run::Run;

const POW2_LEVELS: [usize; 4] = [1, 3, 7, 15];
pub(super) const SKIP_MIN: usize = 4;
pub(super) const SKIP_MAX: usize = 16;
const TIMING_SYNC_TAG: u32 = 3;
pub(super) const ZERO_STREAK_SKIP: u8 = 5;

/// Chooses draft lengths. Ranks name a choice by its index.
pub(super) trait Length: Sync {
    /// The lengths the choice may give, up to `cap`.
    fn levels(&self, cap: usize) -> Vec<usize>;
    /// The length to verify and its tokens per ms.
    fn pick(
        &self,
        spec: &SpecLen,
        lp: Option<&[f32]>,
        limit: usize,
        drafted: usize,
    ) -> (usize, f64);
    /// Whether one more MTP draft past `n` pays.
    fn more(&self, spec: &SpecLen, lp: Option<&[f32]>, n: usize) -> bool;
    /// MTP drafts to chain from `avail`.
    fn chain(&self, spec: &SpecLen, avail: usize) -> usize;
}

/// Every choice, in wire order.
pub(super) static LENGTHS: [&dyn Length; 2] = [&Fixed, &Adaptive];
pub(super) const FIXED: usize = 0;
pub(super) const ADAPTIVE: usize = 1;

/// Always the longest length allowed.
struct Fixed;

impl Length for Fixed {
    fn levels(&self, cap: usize) -> Vec<usize> {
        vec![cap]
    }

    fn pick(
        &self,
        spec: &SpecLen,
        lp: Option<&[f32]>,
        limit: usize,
        drafted: usize,
    ) -> (usize, f64) {
        (limit, spec.ratio(limit, lp, drafted.max(limit)).1)
    }

    fn more(&self, spec: &SpecLen, _lp: Option<&[f32]>, n: usize) -> bool {
        n < spec.max_k
    }

    fn chain(&self, _spec: &SpecLen, avail: usize) -> usize {
        avail
    }
}

/// The level with the most expected tokens per ms.
struct Adaptive;

impl Length for Adaptive {
    fn levels(&self, cap: usize) -> Vec<usize> {
        let mut levels: Vec<usize> = DEFAULT_LEVELS
            .iter()
            .copied()
            .filter(|&k| k <= cap)
            .collect();
        if levels.last().copied() != Some(cap) {
            levels.push(cap);
        }
        levels
    }

    fn pick(
        &self,
        spec: &SpecLen,
        lp: Option<&[f32]>,
        limit: usize,
        drafted: usize,
    ) -> (usize, f64) {
        let mut best = (
            0usize,
            if spec.allow_zero {
                spec.zero_rate(drafted)
            } else {
                -1.0f64
            },
        );
        let tail = (limit > 0 && !spec.levels.contains(&limit)).then_some(limit);
        for k in spec
            .levels
            .iter()
            .copied()
            .take_while(|&k| k <= limit)
            .chain(tail)
        {
            let r = spec.ratio(k, lp, drafted).1;
            if r > best.1 * (1.0 + 1e-9) {
                best = (k, r);
            }
        }
        match best.0 {
            0 if !spec.allow_zero => (limit, spec.ratio(limit, lp, drafted).1),
            _ => best,
        }
    }

    fn more(&self, spec: &SpecLen, lp: Option<&[f32]>, n: usize) -> bool {
        let Some(&next) = spec.levels.iter().find(|&&k| k > n) else {
            return false;
        };
        let now = match spec.levels.iter().any(|&k| k <= n) {
            true => spec.best_rate(lp, n, n),
            false => 0.0,
        };
        let known = lp.map(|arr| &arr[..arr.len().min(n)]);
        spec.ratio(next, known, next).1 > now
    }

    fn chain(&self, spec: &SpecLen, avail: usize) -> usize {
        let mut n = 1;
        while n < avail && self.more(spec, None, n) {
            n += 1;
        }
        n
    }
}

/// Power-of-2 draft levels up to `cap`.
pub(super) fn pow2_levels(cap: usize) -> Vec<usize> {
    let cap = cap.clamp(1, MAX_K);
    if cap <= 2 {
        return (1..=cap).collect();
    }
    POW2_LEVELS.iter().copied().filter(|&k| k <= cap).collect()
}

/// Engine `row_bucket`-aligned draft levels up to `cap`.
pub(super) fn row_bucket_levels(cap: usize) -> Vec<usize> {
    let cap = cap.clamp(1, MAX_K);
    (1..=cap)
        .filter(|&k| k == cap || row_bucket(k + 1) == k + 1)
        .collect()
}

/// Rounds where ranked solo speculation syncs learned timing.
fn should_sync_timing(round: usize) -> bool {
    matches!(round, 4 | 12 | 28) || (round > 0 && round.is_multiple_of(64))
}

/// Pre-draft decision for one speculative step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DraftAction {
    /// Normal speculative draft step.
    #[default]
    Run,
    /// Skip launching the drafter and buffer target taps.
    Skip,
    /// Probe acceptance after cooldown with at least one draft.
    Probe,
}

/// Deterministic exponential-backoff cooldown controller for `k = 0` skipping.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SkipCooldown {
    cooldown: usize,
    remaining: usize,
    in_cooldown: bool,
    zero_streak: u8,
    probe_hits: u8,
    wake_grace: u8,
}

impl SkipCooldown {
    /// Resets cooldown state back to active drafting.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Clears consecutive local zero-draft streak without altering cooldown.
    pub fn clear_zero_streak(&mut self) {
        self.zero_streak = 0;
    }

    fn arm(&mut self, cd: usize, rem: usize, hits: u8) {
        (self.cooldown, self.remaining, self.in_cooldown) = (cd, rem, true);
        (self.zero_streak, self.probe_hits, self.wake_grace) = (0, hits, 0);
    }

    /// Chooses whether to run, skip, or probe before drafting.
    pub fn decide(&mut self, spec: &SpecLen, avail: usize) -> DraftAction {
        self.decide_mode(spec, avail, false)
    }

    fn decide_mode(&mut self, spec: &SpecLen, avail: usize, batch: bool) -> DraftAction {
        if !spec.is_adaptive() || !spec.allow_zero() || avail == 0 {
            self.reset();
            return DraftAction::Run;
        }
        if self.in_cooldown {
            if self.remaining > 0 {
                self.remaining -= 1;
                return DraftAction::Skip;
            }
            return DraftAction::Probe;
        }
        if self.wake_grace > 0 {
            self.wake_grace -= 1;
            return DraftAction::Run;
        }
        if !batch && spec.choose(None, avail, 0) == 0 {
            let smin = spec.skip.min;
            self.arm(smin, smin.saturating_sub(1), 0);
            return DraftAction::Skip;
        }
        DraftAction::Run
    }

    /// Updates cooldown backoff after observing a verify outcome.
    pub fn on_step_result(
        &mut self,
        spec: &SpecLen,
        avail: usize,
        action: DraftAction,
        verified_k: usize,
        accepted: usize,
    ) {
        self.on_step_mode(spec, avail, action, verified_k, accepted, false);
    }

    fn on_step_mode(
        &mut self,
        spec: &SpecLen,
        avail: usize,
        action: DraftAction,
        verified_k: usize,
        accepted: usize,
        batch: bool,
    ) {
        if !spec.is_adaptive() || !spec.allow_zero() || avail == 0 {
            self.reset();
            return;
        }
        let (smin, smax) = (spec.skip.min, spec.skip.max);
        if action == DraftAction::Run {
            self.probe_hits = 0;
            if verified_k == 0 {
                self.zero_streak = self.zero_streak.saturating_add(1);
                if self.zero_streak >= spec.skip.zero_streak {
                    self.arm(smin, smin, 0);
                }
            } else {
                self.zero_streak = 0;
            }
            return;
        }
        if action != DraftAction::Probe {
            return;
        }
        if verified_k == 0 {
            self.arm(self.cooldown, self.cooldown.max(smin), 0);
        } else if accepted > 0 && (batch || spec.choose(None, avail, 0) > 0) {
            self.reset();
            if batch {
                self.wake_grace = 2;
            }
        } else if accepted > 0 && spec.probe_beats_zero(verified_k, accepted) {
            self.reset();
            self.wake_grace = 2;
        } else if accepted > 0 {
            let hits = self.probe_hits.saturating_add(1);
            let (rem, next) = if hits >= 2 { (smin, 0) } else { (0, hits) };
            self.arm(smin, rem, next);
        } else {
            let cd = (self.cooldown.max(smin) * 2).min(smax);
            self.arm(cd, cd, 0);
        }
    }
}

/// Input to one `SkipState` step.
#[derive(Clone, Copy, Debug)]
pub enum SkipEvent<'a> {
    /// The drafter can run with `avail` drafts.
    Ready(&'a SpecLen, usize),
    /// Multi-slot batch drafter ready without solo auto-skip.
    ReadyBatch(&'a SpecLen, usize),
    /// The drafter skips this round.
    Hold,
    /// Verify result: spec, avail, verified drafts, accepted.
    Verified(&'a SpecLen, usize, usize, usize),
    /// Multi-slot verify result: spec, avail, verified drafts, accepted.
    VerifiedBatch(&'a SpecLen, usize, usize, usize),
    /// Batch allocation gave zero drafts when true.
    Throttle(bool),
    /// Ex-ante draft EV lost to zero drafts when true.
    NegEv(bool),
}

/// Skip cooldown, last action and batch throttle of one stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SkipState {
    cooldown: SkipCooldown,
    action: DraftAction,
    throttled: bool,
    neg_ev: bool,
}

impl SkipState {
    /// Applies `event` and returns the action of this round.
    pub fn step(&mut self, event: SkipEvent<'_>) -> DraftAction {
        match event {
            SkipEvent::Ready(spec, avail) => self.action = self.cooldown.decide(spec, avail),
            SkipEvent::ReadyBatch(spec, avail) => {
                self.action = self.cooldown.decide_mode(spec, avail, true);
            }
            SkipEvent::Hold => {
                (self.action, self.throttled, self.neg_ev) = (DraftAction::Skip, false, false);
            }
            SkipEvent::Throttle(zero) => self.throttled = zero,
            SkipEvent::NegEv(neg) => self.neg_ev = neg,
            SkipEvent::Verified(spec, avail, k, acc) => {
                self.on_verified(spec, avail, k, acc, false);
            }
            SkipEvent::VerifiedBatch(spec, avail, k, acc) => {
                self.on_verified(spec, avail, k, acc, true);
            }
        }
        self.action
    }

    fn on_verified(&mut self, spec: &SpecLen, avail: usize, k: usize, acc: usize, batch: bool) {
        let (thr, neg) = (
            std::mem::take(&mut self.throttled),
            std::mem::take(&mut self.neg_ev),
        );
        if thr && k == 0 && self.action == DraftAction::Run {
            self.cooldown.clear_zero_streak();
        } else {
            let eff_k = if self.action == DraftAction::Run && neg && acc == 0 {
                0
            } else {
                k
            };
            self.cooldown
                .on_step_mode(spec, avail, self.action, eff_k, acc, batch);
        }
    }

    /// The action of the last step.
    pub fn action(&self) -> DraftAction {
        self.action
    }
}

/// Request-scoped timing accumulator for single-stream DFlash.
pub struct DFlashTiming {
    ranked: bool,
    lead: bool,
    is_guided: bool,
    learned: Cell<StepTiming>,
}

impl DFlashTiming {
    /// Creates timing state seeded from `policy`.
    pub fn new(rank: Option<u32>, is_guided: bool, policy: &SpecLen) -> Self {
        Self {
            ranked: rank.is_some(),
            lead: rank.is_none_or(|r| r == 0),
            is_guided,
            learned: Cell::new(*policy.timing()),
        }
    }

    /// Records a drafter step duration on the active policy.
    pub fn observe_draft(&self, spec: &mut SpecLen, ms: f64) {
        if !spec.is_adaptive() {
            return;
        }
        if !self.ranked {
            spec.observe_draft(ms);
            self.learned.set(*spec.timing());
        } else if self.lead {
            let mut t = self.learned.get();
            t.observe_draft(ms);
            self.learned.set(t);
        }
    }

    /// Records a `steps`-token MTP drafter duration on the active policy.
    pub fn observe_draft_steps(&self, spec: &mut SpecLen, steps: usize, ms: f64) {
        if steps == 0 || !spec.is_adaptive() {
            return;
        }
        let norm = spec.norm_draft_ms(steps, ms);
        self.observe_draft(spec, norm);
    }

    /// Records a target verify duration on the active policy.
    pub fn observe_verify(&self, spec: &mut SpecLen, rows: usize, ms: f64) {
        if self.is_guided || !spec.is_adaptive() {
            return;
        }
        if !self.ranked {
            spec.observe_verify(rows, ms);
            self.learned.set(*spec.timing());
        } else if self.lead {
            let mut t = self.learned.get();
            t.observe_verify(rows, ms);
            self.learned.set(t);
        }
    }

    /// Broadcasts rank 0 timing to all ranks at checkpoints.
    pub fn sync_rank(
        &self,
        target: &mut dyn Hooks,
        spec: &mut SpecLen,
        round: usize,
    ) -> Result<(), Error> {
        if !self.ranked || !spec.is_adaptive() || !should_sync_timing(round) {
            return Ok(());
        }
        let payload = if self.lead {
            let mut w = Writer(Vec::new());
            w.u32(TIMING_SYNC_TAG);
            self.learned.get().encode(&mut w);
            let _ = target.told(&w.0)?;
            Some(w.0)
        } else {
            let mine = target.take_held().map_or_else(Vec::new, |p| p.to_bytes());
            target.told(&mine)?
        };
        if let Some(bytes) = payload {
            let mut r = Reader(&bytes);
            if r.u32() == Some(TIMING_SYNC_TAG)
                && let Some(synced) = StepTiming::decode(&mut r)
            {
                spec.sync_timing(&synced);
            }
        }
        Ok(())
    }

    /// Merges learned timing back into `policy` after the request.
    pub fn finish(&self, policy: &mut SpecLen) {
        if self.lead && policy.is_adaptive() {
            policy.absorb_timing(&self.learned.get());
        }
    }
}

/// Per-request DFlash skip-drafting and tap state.
pub struct DFlashState {
    pub taps: TapAccum,
    pub spec: SpecLen,
    pub last_lp: Option<Vec<f32>>,
    pub skip: SkipState,
    pub rounds: usize,
}

impl DFlashState {
    /// Starts state from final prefill chunk taps.
    pub fn new(
        ctx_pos: usize,
        skip: usize,
        taps: TapsBuf,
        spec: SpecLen,
        max_stage_rows: usize,
    ) -> Self {
        Self {
            taps: TapAccum::new(ctx_pos, skip, taps, max_stage_rows),
            spec,
            last_lp: None,
            skip: SkipState::default(),
            rounds: 0,
        }
    }

    /// Decides whether to skip or run drafting, returning `avail`.
    pub fn prepare_draft(
        &mut self,
        stage: &mut dyn Run,
        target: &dyn Run,
        width: usize,
        fits: bool,
        remaining: usize,
        avail: usize,
    ) -> Result<Option<usize>, Error> {
        if remaining == 1 || !fits || avail == 0 {
            self.last_lp = None;
            self.skip.step(SkipEvent::Hold);
            self.taps.clear(stage);
            return Ok(None);
        }
        if self.skip.step(SkipEvent::Ready(&self.spec, avail)) == DraftAction::Skip {
            self.taps.materialize(stage, target, width)?;
            self.last_lp = None;
            return Ok(None);
        }
        Ok(Some(avail))
    }

    /// Applies adaptive length selection to proposed drafts.
    pub fn pick_draft(
        &mut self,
        mut drafts: Vec<u32>,
        lp: Option<Vec<f32>>,
        avail: usize,
    ) -> Option<Vec<u32>> {
        let avail = drafts.len().min(avail);
        if avail == 0 {
            self.last_lp = None;
            return None;
        }
        let neg = self.spec.allow_zero() && self.spec.choose(lp.as_deref(), avail, 0) == 0;
        self.skip.step(SkipEvent::NegEv(neg));
        let k = self
            .spec
            .choose_for(self.skip.action(), lp.as_deref(), avail, drafts.len());
        self.last_lp = lp;
        drafts.truncate(k);
        Some(drafts)
    }

    /// Updates acceptance, timing, rank sync, cooldown, and buffered taps.
    #[allow(clippy::too_many_arguments)]
    pub fn advance(
        &mut self,
        target: &mut dyn Hooks,
        stage: &mut dyn Run,
        timing: &DFlashTiming,
        width: usize,
        (spec_n, spec_acc, verify_rows): (usize, usize, usize),
        commit: usize,
        verify_ms: f64,
        next_avail: usize,
        fits: bool,
        block_taps: Result<TapsBuf, usize>,
        stats: &mut super::SpecStats,
    ) -> Result<(), Error> {
        self.rounds += 1;
        if spec_n > 0 {
            self.spec.observe(spec_n, spec_acc, self.last_lp.as_deref());
            stats.dflash_steps += 1;
        }
        timing.observe_verify(&mut self.spec, verify_rows, verify_ms);
        timing.sync_rank(target, &mut self.spec, self.rounds)?;
        let verified = SkipEvent::Verified(&self.spec, next_avail, spec_n, spec_acc);
        self.skip.step(verified);
        let push = match (fits, block_taps) {
            (true, Ok(taps)) => self
                .taps
                .push_commit(stage, target.runner(), taps, commit, width),
            (true, Err(d_end)) => {
                self.taps.finish_flush(stage, d_end);
                Ok(())
            }
            (false, _) => {
                self.taps.clear(stage);
                Ok(())
            }
        };
        crate::follow::agree_target_prep(target, push)
    }
}
