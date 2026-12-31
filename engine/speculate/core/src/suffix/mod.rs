//! Adaptive suffix-match drafting for speculative decoding.

mod policy;
mod prog;
mod sam;
#[cfg(test)]
mod suffix_test;

use crate::adaptive::BatchAdaptive;
use crate::spec_len::{BatchSkip, SkipEvent, SpecLen};
pub use policy::{DEFAULT_WIDE_CONF, DFlashSuffix, MtpPolicy};
pub use prog::ProgVocab;
use sam::{SamMatch, SuffixSam, take_cont};
use std::sync::Arc;
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::{Error, TapsBuf};
use tessera_run::Run;

/// Initial cold-start suffix extension length.
const PROBE_K: usize = 3;

/// Tie-break window cap for default suffix mode (`max_k <= 15`).
const MAX_NEEDLE: usize = 16;

/// Match length unlocking high-M proposals above default cap.
const HIGH_M_NEEDLE: usize = 8;

/// Intermediate cap while warming up high-M suffix runs.
const WARM_HIGH_CAP: usize = 32;

/// Local edit-recovery window around the copy cursor.
const CURSOR_WINDOW: usize = 64;

/// Runtime suffix-matching thresholds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SuffixCfg {
    /// Minimum matching suffix length before proposing drafts.
    pub min_len: usize,
    /// Maximum suffix draft tokens per round, zero disables.
    pub max_k: usize,
    /// Minimum cold match length to bypass GPU drafter, zero disables.
    pub bypass_min: usize,
    /// Extra match tokens required on self-generated history.
    pub self_gap: usize,
    /// Enables zero-GPU delimited progression proposals when SAM misses.
    pub prog: bool,
}

impl SuffixCfg {
    /// Default minimum suffix match length.
    pub const DEFAULT_MIN: usize = 4;
    /// Default maximum suffix drafts per round.
    pub const DEFAULT_MAX: usize = 15;
    /// Default cold-start match length to bypass GPU drafting.
    pub const DEFAULT_BYPASS: usize = 6;
    /// Default extra match tokens for self-generated continuations.
    pub const DEFAULT_SELF_GAP: usize = 2;
    /// Default delimited progression proposer enable flag.
    pub const DEFAULT_PROG: bool = true;
    /// Disabled suffix configuration.
    pub const OFF: Self = Self {
        min_len: Self::DEFAULT_MIN,
        max_k: 0,
        bypass_min: 0,
        self_gap: Self::DEFAULT_SELF_GAP,
        prog: false,
    };

    /// Whether suffix drafting is active.
    pub fn on(self) -> bool {
        self.min_len > 0 && self.max_k > 0
    }

    /// Keeps `self` when `active`, else `OFF`.
    pub fn when(self, active: bool) -> Self {
        if active { self } else { Self::OFF }
    }

    /// Reads `spec:suffix_*` knobs.
    pub fn from_knob(knob: impl Fn(&str, &str) -> Option<usize>) -> Self {
        Self {
            min_len: knob("spec", "suffix_min").unwrap_or(Self::DEFAULT_MIN),
            max_k: knob("spec", "suffix_max").unwrap_or(Self::DEFAULT_MAX),
            bypass_min: knob("spec", "suffix_bypass").unwrap_or(Self::DEFAULT_BYPASS),
            self_gap: knob("spec", "suffix_self_gap")
                .unwrap_or(Self::DEFAULT_SELF_GAP)
                .min(8),
            prog: knob("spec", "suffix_prog").unwrap_or(usize::from(Self::DEFAULT_PROG)) != 0,
        }
    }

    fn default_bypass(max_k: usize) -> usize {
        if max_k == 0 { 0 } else { Self::DEFAULT_BYPASS }
    }

    fn default_prog(max_k: usize) -> bool {
        max_k > 0 && Self::DEFAULT_PROG
    }

    /// Encodes suffix thresholds for rank broadcast.
    pub fn encode(self, w: &mut Writer) {
        let ext = [
            self.min_len as u64,
            self.max_k as u64,
            self.bypass_min as u64,
            self.self_gap as u64,
            u64::from(self.prog),
        ];
        let len = if self.prog != Self::default_prog(self.max_k) {
            5
        } else if self.self_gap != Self::DEFAULT_SELF_GAP {
            4
        } else if self.bypass_min != Self::default_bypass(self.max_k) {
            3
        } else {
            2
        };
        w.u64s(&ext[..len]);
    }

    /// Encodes batch policy header, suffix thresholds, and runtime flags.
    pub fn encode_batch(
        self,
        w: &mut Writer,
        head: [usize; 6],
        verify_flags: usize,
        draft_temp_cap_milli: usize,
        draft_off: bool,
        prefill_rows: usize,
    ) {
        let [a, b, c, d, e, f] = head;
        let def = Self::default_bypass(self.max_k);
        let ext = [
            a,
            b,
            c,
            d,
            e,
            f,
            self.min_len,
            self.max_k,
            verify_flags,
            self.bypass_min,
            draft_temp_cap_milli,
            usize::from(draft_off),
            prefill_rows,
            self.self_gap,
            usize::from(self.prog),
        ]
        .map(|v| v as u64);
        let len = if self.prog != Self::default_prog(self.max_k) {
            15
        } else if self.self_gap != Self::DEFAULT_SELF_GAP {
            14
        } else if prefill_rows != 0 {
            13
        } else if draft_off {
            12
        } else if draft_temp_cap_milli != 0 {
            11
        } else if self.bypass_min != def {
            10
        } else if verify_flags != 0 {
            9
        } else {
            8
        };
        w.u64s(&ext[..len]);
    }

    /// Decodes batch policy header, suffix thresholds, and runtime flags.
    pub fn decode_batch(r: &mut Reader) -> Option<([usize; 6], Self, usize, usize, bool, usize)> {
        let raw = r.u64s()?;
        let [a, b, c, d, e, f, min_len, max_k] = <[u64; 8]>::try_from(raw.get(..8)?)
            .ok()?
            .map(|v| v as usize);
        if !(8..=15).contains(&raw.len()) {
            return None;
        }
        let get = |i: usize, def: usize| raw.get(i).map_or(def, |&v| v as usize);
        let verify_flags = get(8, 0);
        let bypass_min = get(9, Self::default_bypass(max_k));
        let draft_temp_cap_milli = get(10, 0);
        let draft_off = get(11, 0) != 0;
        let prefill_rows = get(12, 0);
        let self_gap = get(13, Self::DEFAULT_SELF_GAP);
        let prog_raw = get(14, usize::from(Self::default_prog(max_k)));
        if self_gap > 8 || prog_raw > 1 {
            return None;
        }
        Some((
            [a, b, c, d, e, f],
            Self {
                min_len,
                max_k,
                bypass_min,
                self_gap,
                prog: prog_raw != 0,
            },
            verify_flags,
            draft_temp_cap_milli,
            draft_off,
            prefill_rows,
        ))
    }

    /// Decodes suffix thresholds sent by rank 0.
    pub fn decode(r: &mut Reader) -> Option<Self> {
        let w = r.u64s()?;
        let (min_len, max_k, bypass_min, self_gap, prog_raw) = match *w.as_slice() {
            [a, b] => (
                a as usize,
                b as usize,
                Self::default_bypass(b as usize),
                Self::DEFAULT_SELF_GAP,
                usize::from(Self::default_prog(b as usize)),
            ),
            [a, b, c] => (
                a as usize,
                b as usize,
                c as usize,
                Self::DEFAULT_SELF_GAP,
                usize::from(Self::default_prog(b as usize)),
            ),
            [a, b, c, d] => (
                a as usize,
                b as usize,
                c as usize,
                d as usize,
                usize::from(Self::default_prog(b as usize)),
            ),
            [a, b, c, d, e] => (a as usize, b as usize, c as usize, d as usize, e as usize),
            _ => return None,
        };
        if self_gap > 8 || prog_raw > 1 {
            return None;
        }
        Some(Self {
            min_len,
            max_k,
            bypass_min,
            self_gap,
            prog: prog_raw != 0,
        })
    }
}

impl Default for SuffixCfg {
    fn default() -> Self {
        Self {
            min_len: Self::DEFAULT_MIN,
            max_k: Self::DEFAULT_MAX,
            bypass_min: Self::DEFAULT_BYPASS,
            self_gap: Self::DEFAULT_SELF_GAP,
            prog: Self::DEFAULT_PROG,
        }
    }
}

/// Per-sequence suffix automaton index and adaptive controller.
#[derive(Clone, Debug, Default)]
pub struct SuffixState {
    cfg: SuffixCfg,
    prompt_len: usize,
    sam: SuffixSam,
    indexed: usize,
    k_cap: usize,
    streak: u16,
    cooldown: u16,
    misses: u16,
    mtp_k: usize,
    suf_k: usize,
    acc_ema: f32,
    cursor_offset: Option<usize>,
    pending_offset: Option<usize>,
    prog_vocab: Option<Arc<ProgVocab>>,
}

impl SuffixState {
    /// Initializes suffix tracking for `history` under `cfg`.
    pub fn new(cfg: SuffixCfg, history: &[u32]) -> Self {
        let mut st = Self {
            cfg,
            prompt_len: history.len(),
            sam: SuffixSam::new(),
            k_cap: PROBE_K.min(cfg.max_k),
            acc_ema: 0.85,
            ..Self::default()
        };
        st.sync(history);
        st
    }

    /// Attaches a read-only digit vocabulary for progression bypass.
    pub fn with_prog_vocab(mut self, vocab: Option<Arc<ProgVocab>>) -> Self {
        self.prog_vocab = vocab;
        self
    }

    /// Replaces the read-only digit vocabulary for progression bypass.
    pub fn set_prog_vocab(&mut self, vocab: Option<Arc<ProgVocab>>) {
        self.prog_vocab = vocab;
    }

    /// Current number of automaton states stored.
    pub fn table_len(&self) -> usize {
        self.sam.len()
    }

    /// Whether the sequence is in a hot copy streak.
    pub fn is_hot(&self) -> bool {
        self.cfg.on() && self.streak >= 1 && self.cooldown == 0
    }

    /// Internal controller state `(k_cap, acc_ema, streak, cooldown)`.
    #[doc(hidden)]
    pub fn state_snapshot(&self) -> (usize, f32, u16, u16) {
        (self.k_cap, self.acc_ema, self.streak, self.cooldown)
    }

    /// Indexes newly appended tokens in `history` in O(1) amortized time.
    fn sync(&mut self, history: &[u32]) {
        if !self.cfg.on() {
            return;
        }
        if history.len() < self.indexed {
            self.sam.clear();
            self.indexed = 0;
            self.cursor_offset = None;
            self.pending_offset = None;
        }
        for (pos, &tok) in history.iter().enumerate().skip(self.indexed) {
            if let Ok(p) = u32::try_from(pos) {
                self.sam.extend(tok, p);
            }
        }
        self.indexed = history.len();
    }

    fn match_at(
        &self,
        history: &[u32],
        extra: &[u32],
        pos: usize,
        min_len: usize,
        max_needle: usize,
    ) -> usize {
        let nh = history.len();
        let nt = nh + extra.len();
        let need = if pos < self.prompt_len {
            min_len
        } else {
            min_len + self.cfg.self_gap
        };
        if pos >= nh || pos + 1 >= nt || pos + 1 < need {
            return 0;
        }
        let lim = max_needle.max(need).min(pos + 1).min(nt - 1);
        let mut matched = 0usize;
        while matched < lim {
            let idx = nt - 1 - matched;
            let tok = if idx < nh {
                history[idx]
            } else {
                extra[idx - nh]
            };
            if history[pos - matched] != tok {
                break;
            }
            matched += 1;
        }
        if matched >= need { matched } else { 0 }
    }

    /// Finds longest match and template agreement metadata.
    fn find_pos(&self, history: &[u32], extra: &[u32], min_len: usize) -> Option<SamMatch> {
        let nh = history.len();
        let nt = nh + extra.len();
        if nt <= min_len {
            return None;
        }
        let tie_cap = (self.cfg.max_k <= SuffixCfg::DEFAULT_MAX).then_some(MAX_NEEDLE.max(min_len));
        let cursor_cap = tie_cap.unwrap_or(nt - 1);
        let mut best: Option<SamMatch> = None;
        if let Some(off) = self.cursor_offset
            && let Some(exp) = (nt - 1).checked_sub(off)
        {
            let m = self.match_at(history, extra, exp, min_len, cursor_cap);
            if m > 0 {
                best = Some(SamMatch {
                    len: m,
                    pos: exp,
                    alt_pos: None,
                    occ: 1,
                    agree: 0,
                });
            } else if nh > 0 {
                let last = extra.last().copied().unwrap_or_else(|| history[nh - 1]);
                let lo = exp.saturating_sub(CURSOR_WINDOW);
                let hi = exp.saturating_add(CURSOR_WINDOW).min(nh - 1);
                for pos in lo..=hi {
                    if pos != exp && history[pos] == last {
                        let m = self.match_at(history, extra, pos, min_len, cursor_cap);
                        if m > best.map_or(0, |b| b.len) {
                            best = Some(SamMatch {
                                len: m,
                                pos,
                                alt_pos: None,
                                occ: 1,
                                agree: 0,
                            });
                        }
                    }
                }
            }
        }
        let cur_len = best.map_or(0, |b| b.len);
        if tie_cap.is_none_or(|cap| cur_len < cap)
            && let Some(hit) = self.sam.find_match(
                history,
                extra,
                self.prompt_len,
                (min_len, self.cfg.self_gap),
                tie_cap,
            )
            && hit.len > cur_len
        {
            best = Some(hit);
        }
        best.filter(|b| b.len >= min_len)
    }

    /// Guards repeating template variable slots and bounds deterministic spans.
    fn template_gate(&self, hit: SamMatch, cap: usize) -> Option<(usize, bool)> {
        let template =
            hit.alt_pos.is_some() && (hit.pos >= self.prompt_len || hit.len < MAX_NEEDLE);
        if template {
            if hit.agree == 0 {
                return None;
            }
            if self.streak < 2 && hit.agree < sam::AGREE_PROBE {
                return Some((cap.min(hit.agree), true));
            }
            return Some((cap, hit.agree >= 2));
        }
        Some((cap, false))
    }

    /// Confidence-gated proposal cap scaling safely into high-M runs.
    fn high_m_cap(
        &self,
        matched_len: usize,
        room: usize,
        cold_bypass: bool,
        seed_stitch: bool,
    ) -> usize {
        let seed = if seed_stitch && matched_len >= HIGH_M_NEEDLE {
            matched_len.min(SuffixCfg::DEFAULT_MAX)
        } else {
            0
        };
        let base = if cold_bypass {
            self.k_cap.max(self.cfg.bypass_min)
        } else {
            self.k_cap.max(seed)
        };
        if self.cfg.max_k <= SuffixCfg::DEFAULT_MAX {
            return base.min(self.cfg.max_k).min(room);
        }
        let gate = if !self.is_hot() {
            SuffixCfg::DEFAULT_MAX
        } else if matched_len < HIGH_M_NEEDLE && self.streak < 2 {
            WARM_HIGH_CAP
        } else {
            self.cfg.max_k
        };
        base.min(gate).min(self.cfg.max_k).min(room)
    }

    /// Optimal extra suffix drafts improving marginal tok/s.
    fn budget_extra(
        spec: &SpecLen,
        base_k: usize,
        (mut e, mut s, d_ms): (f64, f64, f64),
        cap: usize,
        p: f64,
    ) -> usize {
        let (mut best_k, mut best_r) = (0usize, e / (spec.verify_ms(1 + base_k) + d_ms).max(1e-6));
        for ext in 1..=cap {
            s *= p;
            e += s;
            let r = e / (spec.verify_ms(1 + base_k + ext) + d_ms).max(1e-6);
            if r > best_r * (1.0 + 1e-9) {
                (best_r, best_k) = (r, ext);
            }
        }
        best_k
    }

    /// Optimal tail-stitch count improving marginal tok/s over `base_k`.
    fn budget_stitch_corrob(
        &self,
        spec: &SpecLen,
        (base_k, matched_len): (usize, usize),
        lp: Option<&[f32]>,
        cap: usize,
        (p, p_hi): (f64, f64),
    ) -> usize {
        let corrob = matched_len.min(base_k);
        let c_floor = if matched_len >= HIGH_M_NEEDLE {
            0.94f64
        } else {
            0.86f64
        }
        .min(p_hi);
        let (mut e, mut s) = (1.0f64, 1.0f64);
        for j in 1..=base_k {
            let prev = (j >= 2)
                .then(|| lp.and_then(|a| a.get(j - 2).copied()))
                .flatten();
            let mut cj = spec.cond_at(j, lp.and_then(|a| a.get(j - 1).copied()), prev, None);
            if j > base_k - corrob {
                cj = cj.max(c_floor);
            }
            s *= cj;
            e += s;
        }
        Self::budget_extra(spec, base_k, (e, s, spec.draft_ms(base_k)), cap, p)
    }

    fn prog_p(&self, p_hi: f64) -> f64 {
        if self.is_hot() && self.misses == 0 {
            p_hi
        } else if self.misses == 0 {
            0.96
        } else {
            f64::from(self.acc_ema).clamp(0.55, 0.96)
        }
    }

    /// Mode A: proposes zero-GPU suffix drafts bypassing DFlash launch.
    pub fn peek_bypass(
        &mut self,
        history: &[u32],
        tail: &[u32],
        spec: &SpecLen,
        limit: usize,
    ) -> Option<Vec<u32>> {
        self.sync(history);
        if !self.cfg.on() || self.cooldown > 0 || limit == 0 {
            return None;
        }
        let p_hi = if self.cfg.max_k > SuffixCfg::DEFAULT_MAX {
            0.995
        } else {
            0.96
        };
        let sam_params = if self.is_hot() {
            Some((
                self.cfg.min_len.max(5),
                false,
                f64::from(self.acc_ema).clamp(0.55, p_hi),
            ))
        } else if self.cfg.bypass_min > 0 {
            let need = self
                .cfg
                .min_len
                .max(self.cfg.bypass_min)
                .saturating_add(usize::from(self.misses).saturating_mul(2));
            Some((need, true, f64::from(self.acc_ema).clamp(0.50, 0.85)))
        } else {
            None
        };
        if let Some((min_len, cold_bypass, base_p)) = sam_params
            && let Some(hit) = self.find_pos(history, tail, min_len)
            && let Some((cap, agreed)) =
                self.template_gate(hit, self.high_m_cap(hit.len, limit, cold_bypass, false))
        {
            let p = if agreed {
                base_p.max(0.95).min(p_hi)
            } else {
                base_p
            };
            let k = Self::budget_extra(spec, 0, (1.0, 1.0, 0.0), cap, p);
            if k > 0 {
                self.pending_offset = Some(history.len() + tail.len() - 1 - hit.pos);
                return Some(take_cont(history, tail, hit.pos, k));
            }
        }
        if self.cfg.prog
            && let Some(vocab) = self.prog_vocab.as_deref()
        {
            let cap = limit.min(self.cfg.max_k);
            let p = self.prog_p(p_hi);
            return prog::propose(history, tail, vocab, || {
                Self::budget_extra(spec, 0, (1.0, 1.0, 0.0), cap, p)
            });
        }
        None
    }

    /// Mode B: appends cost-gated suffix tail onto DFlash `drafts`.
    pub fn stitch(
        &mut self,
        (history, tail): (&[u32], &[u32]),
        drafts: &mut Vec<u32>,
        (spec, lp, limit): (&SpecLen, Option<&[f32]>, usize),
    ) -> bool {
        let base_k = drafts.len();
        self.stitch_with(
            (history, tail),
            drafts,
            limit,
            |st, matched_len, max_extra, p_pair| {
                (
                    st.budget_stitch_corrob(spec, (base_k, matched_len), lp, max_extra, p_pair),
                    0.0,
                )
            },
        )
        .is_some()
    }

    /// Mode B under shared batch EKF cost, returning `(ext_k, add_exp)`.
    pub fn stitch_batch(
        &mut self,
        (history, tail): (&[u32], &[u32]),
        drafts: &mut Vec<u32>,
        (spec, lp, limit): (&SpecLen, Option<&[f32]>, usize),
        (adaptive, batch_rows, batch_exp): (&BatchAdaptive, usize, f64),
    ) -> Option<(usize, f64)> {
        let surv = (1..=drafts.len()).fold(1.0f64, |s, j| {
            s * spec.cond(j, lp.and_then(|a| a.get(j - 1).copied()))
        });
        self.stitch_with((history, tail), drafts, limit, |_, _, max_extra, (p, _)| {
            adaptive.budget_stitch_ext(batch_rows, batch_exp, surv, p, max_extra)
        })
    }

    fn stitch_with(
        &mut self,
        (history, tail): (&[u32], &[u32]),
        drafts: &mut Vec<u32>,
        limit: usize,
        budget: impl Fn(&Self, usize, usize, (f64, f64)) -> (usize, f64),
    ) -> Option<(usize, f64)> {
        self.sync(history);
        self.mtp_k = drafts.len();
        self.suf_k = 0;
        if !self.cfg.on() || drafts.is_empty() {
            return None;
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return None;
        }
        let room = limit.saturating_sub(drafts.len());
        if self.k_cap == 0 || room == 0 {
            return None;
        }
        let p_hi = if self.cfg.max_k > SuffixCfg::DEFAULT_MAX {
            0.995
        } else {
            0.96
        };
        let base_p = if self.is_hot() {
            f64::from(self.acc_ema).clamp(0.60, p_hi)
        } else {
            f64::from(self.acc_ema).clamp(0.55, 0.85)
        };
        let min_len = self.cfg.min_len + usize::from(self.misses > 0);
        let mut needle = Vec::new();
        let extra: &[u32] = if tail.is_empty() {
            drafts
        } else {
            needle.reserve(tail.len() + drafts.len());
            needle.extend_from_slice(tail);
            needle.extend_from_slice(drafts);
            &needle
        };
        if let Some(hit) = self.find_pos(history, extra, min_len)
            && let Some((max_extra, agreed)) =
                self.template_gate(hit, self.high_m_cap(hit.len, room, false, true))
        {
            let p = if agreed {
                base_p.max(0.95).min(p_hi)
            } else if hit.len >= HIGH_M_NEEDLE {
                base_p.max(0.90).min(p_hi)
            } else {
                base_p
            };
            let (ext_k, add_exp) = budget(self, hit.len, max_extra, (p, p_hi));
            if ext_k > 0 {
                let ext = take_cont(history, extra, hit.pos, ext_k);
                self.pending_offset = Some(history.len() + extra.len() - 1 - hit.pos);
                self.suf_k = ext.len();
                drafts.extend_from_slice(&ext);
                return Some((self.suf_k, add_exp));
            }
        }
        if self.cfg.prog
            && let Some(vocab) = self.prog_vocab.as_deref()
        {
            let prog_p = self.prog_p(p_hi);
            let mut add_exp = 0.0;
            let ext = prog::propose(history, extra, vocab, || {
                let (k, exp) = budget(self, 0, room.min(self.cfg.max_k), (prog_p, p_hi));
                add_exp = exp;
                k
            });
            if let Some(ext) = ext
                && !ext.is_empty()
            {
                self.suf_k = ext.len();
                drafts.extend_from_slice(&ext);
                return Some((self.suf_k, add_exp));
            }
        }
        None
    }

    /// Mode A for `BatchDFlash`: bypasses GPU draft and stages taps.
    #[allow(clippy::too_many_arguments)]
    pub fn try_batch_bypass(
        &mut self,
        skip: &mut BatchSkip,
        spec: &SpecLen,
        (history, anchor, slim, fits): (&[u32], u32, usize, bool),
        raw_taps: &TapsBuf,
        cached_host: &mut Option<Vec<f32>>,
        stage: &mut dyn Run,
        target: &dyn Run,
        span: (usize, usize, usize),
    ) -> Result<Option<Vec<u32>>, Error> {
        let Some(drafts) = self.peek_bypass(history, &[anchor], spec, slim) else {
            return Ok(None);
        };
        if fits {
            skip.buffer_taps(stage, target, raw_taps, cached_host, span)?;
        } else {
            skip.staged.release(stage);
        }
        self.set_direct(drafts.len());
        skip.state.step(SkipEvent::Hold);
        Ok(Some(drafts))
    }

    /// Proposes direct suffix drafts without mutating round counters.
    pub fn peek_direct(&mut self, history: &[u32], limit: usize) -> Option<Vec<u32>> {
        self.sync(history);
        if !self.is_hot() || limit == 0 {
            return None;
        }
        let min_len = self.cfg.min_len.max(5);
        let hit = self.find_pos(history, &[], min_len)?;
        let (cap, _) = self.template_gate(hit, self.high_m_cap(hit.len, limit, false, false))?;
        if cap == 0 {
            return None;
        }
        self.pending_offset = Some(history.len() - 1 - hit.pos);
        Some(take_cont(history, &[], hit.pos, cap))
    }

    /// Records a committed direct suffix round of `len` drafts.
    pub fn set_direct(&mut self, len: usize) {
        self.mtp_k = 0;
        self.suf_k = len;
    }

    /// Extends MTP `drafts` with suffix tokens up to `limit`.
    pub fn extend(&mut self, history: &[u32], drafts: &mut Vec<u32>, limit: usize) -> bool {
        self.sync(history);
        self.mtp_k = drafts.len();
        self.suf_k = 0;
        if !self.cfg.on() {
            return false;
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return false;
        }
        let room = limit.saturating_sub(drafts.len());
        if self.k_cap == 0 || room == 0 {
            return false;
        }
        let min_len = self.cfg.min_len + usize::from(self.misses > 0);
        let Some(hit) = self.find_pos(history, drafts, min_len) else {
            return false;
        };
        let Some((cap, _)) = self.template_gate(hit, self.high_m_cap(hit.len, room, false, true))
        else {
            return false;
        };
        if cap == 0 {
            return false;
        }
        let ext = take_cont(history, drafts, hit.pos, cap);
        self.pending_offset = Some(history.len() + drafts.len() - 1 - hit.pos);
        self.suf_k = ext.len();
        drafts.extend_from_slice(&ext);
        true
    }

    /// Trims optional suffix drafts from `drafts` before preempting.
    pub fn trim(&mut self, drafts: &mut Vec<u32>) -> bool {
        if self.suf_k == 0 {
            return false;
        }
        drafts.truncate(self.mtp_k);
        self.suf_k = 0;
        self.streak = 0;
        self.pending_offset = None;
        true
    }

    /// Returns the non-suffix drafter token count within verified `k`.
    pub fn draft_k(&self, k: usize) -> usize {
        if self.suf_k > 0 { self.mtp_k.min(k) } else { k }
    }

    /// Returns `(model_k, suffix_k)` of the active draft list.
    pub fn draft_split(&self) -> (usize, usize) {
        (self.mtp_k, self.suf_k)
    }

    /// Splits verified counts into drafter and suffix parts.
    pub fn split_counts(&self, k: usize, accepted: usize) -> ((usize, usize), (usize, usize)) {
        let acc = accepted.min(k);
        if !self.cfg.on() || self.suf_k == 0 {
            return ((k, acc), (0, 0));
        }
        if self.mtp_k == 0 {
            return ((0, 0), (k, acc));
        }
        let dn = self.mtp_k.min(k);
        let da = acc.min(dn);
        ((dn, da), (k - dn, acc - da))
    }

    /// Clears pending round counters while keeping adaptation across pause.
    pub fn reset_round(&mut self) {
        self.mtp_k = 0;
        self.suf_k = 0;
        self.streak = 0;
        self.pending_offset = None;
    }

    fn update_ema(&mut self, accepted: usize, denom: usize) {
        if self.cfg.max_k > SuffixCfg::DEFAULT_MAX {
            let tested = denom.min(accepted + 1).max(1);
            let rate = accepted as f32 / tested as f32;
            let alpha = (1.0 - 0.92f32.powi(tested.min(64) as i32)).clamp(0.25, 0.95);
            self.acc_ema = ((1.0 - alpha) * self.acc_ema + alpha * rate).clamp(0.25, 0.995);
        } else {
            let rate = accepted as f32 / denom.max(1) as f32;
            self.acc_ema = (0.75 * self.acc_ema + 0.25 * rate).clamp(0.25, 0.98);
        }
    }

    fn grow_cap(&mut self, accepted: usize, sk: usize, probe: usize) {
        if self.cfg.max_k > SuffixCfg::DEFAULT_MAX {
            if accepted * 4 >= sk * 3 {
                self.k_cap = self
                    .k_cap
                    .max(accepted)
                    .saturating_mul(2)
                    .min(self.cfg.max_k);
            } else if accepted * 2 < sk {
                self.k_cap = (accepted + 4).max(probe).min(self.k_cap);
            } else {
                self.k_cap = (self.k_cap + 4).max(accepted + 4).min(self.cfg.max_k);
            }
        } else {
            self.k_cap = (self.k_cap + 4).max(accepted + 4).min(self.cfg.max_k);
        }
    }

    /// Updates suffix state and returns MTP `(k, accepted)`.
    pub fn observe(&mut self, k: usize, accepted: usize) -> (usize, usize) {
        let (mk, sk) = (self.mtp_k, self.suf_k);
        let pending = self.pending_offset.take();
        (self.mtp_k, self.suf_k) = (0, 0);
        if !self.cfg.on() || sk == 0 {
            return (k, accepted);
        }
        let probe = PROBE_K.min(self.cfg.max_k);
        if mk == 0 {
            self.update_ema(accepted, sk);
            if accepted >= 3 {
                (self.streak, self.misses) = (self.streak.saturating_add(1), 0);
                self.cursor_offset = pending.or(self.cursor_offset);
                self.grow_cap(accepted, sk, probe);
            } else if accepted >= 1 {
                (self.streak, self.misses) = (0, self.misses.saturating_sub(1));
                self.cursor_offset = pending.or(self.cursor_offset);
                self.k_cap = probe.max(accepted + 2).min(self.k_cap);
            } else {
                let prev_streak = self.streak;
                (self.streak, self.misses, self.k_cap) = (0, self.misses.saturating_add(1), probe);
                self.cooldown = if prev_streak >= 2 {
                    1
                } else {
                    1u16 << self.misses.saturating_sub(1).min(3)
                };
                if self.misses >= 4 {
                    self.cursor_offset = None;
                }
            }
            return (0, 0);
        }
        let suf_acc = accepted.saturating_sub(mk);
        if accepted >= mk {
            self.update_ema(suf_acc, sk);
        }
        if suf_acc >= 2 {
            (self.streak, self.misses) = (self.streak.saturating_add(1), 0);
            self.cursor_offset = pending.or(self.cursor_offset);
            self.grow_cap(suf_acc, sk, probe);
        } else if suf_acc == 1 {
            (self.streak, self.misses) = (0, self.misses.saturating_sub(1));
            self.k_cap = (self.k_cap / 2).max(probe).min(self.cfg.max_k);
            self.cursor_offset = pending.or(self.cursor_offset);
        } else if accepted >= mk {
            let prev_streak = self.streak;
            (self.streak, self.misses, self.k_cap) = (0, self.misses.saturating_add(1), probe);
            self.cooldown = if prev_streak >= 2 {
                1
            } else {
                1u16 << self.misses.min(4)
            };
            if self.misses >= 4 {
                self.cursor_offset = None;
            }
        } else {
            self.streak = 0;
        }
        let obs_k = mk.min(k);
        (obs_k, accepted.min(obs_k))
    }
}
