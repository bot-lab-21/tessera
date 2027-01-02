//! Adaptive suffix-match drafting for speculative decoding.

mod policy;
mod prog;
#[cfg(test)]
mod suffix_test;

use crate::adaptive::BatchAdaptive;
use crate::spec_len::{BatchSkip, SkipEvent, SpecLen};
pub use policy::{DEFAULT_WIDE_CONF, DFlashSuffix, MtpPolicy};
pub use prog::ProgVocab;
use std::sync::Arc;
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::{Error, TapsBuf};
use tessera_run::Run;
use tessera_speculate_tree::{AGREE_PROBE, SamMatch, SuffixIndex, propose_raw, take_cont};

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

    fn decode_fields(v: [usize; 5]) -> Option<Self> {
        let [min_len, max_k, bypass_min, self_gap, prog_raw] = v;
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

    /// Encodes suffix thresholds for rank broadcast.
    pub fn encode(self, w: &mut Writer) {
        let ext = [
            self.min_len,
            self.max_k,
            self.bypass_min,
            self.self_gap,
            usize::from(self.prog),
        ]
        .map(|v| v as u64);
        let trim = [
            self.prog != Self::default_prog(self.max_k),
            self.self_gap != Self::DEFAULT_SELF_GAP,
            self.bypass_min != Self::default_bypass(self.max_k),
        ];
        w.u64s(&ext[..trim.iter().position(|&x| x).map_or(2, |i| 5 - i)]);
    }

    /// Encodes batch policy header, suffix thresholds, and runtime flags.
    pub fn encode_batch(
        self,
        w: &mut Writer,
        [a, b, c, d, e, f]: [usize; 6],
        vflags: usize,
        temp_milli: usize,
        draft_off: bool,
        pf_rows: usize,
    ) {
        let ext = [
            a,
            b,
            c,
            d,
            e,
            f,
            self.min_len,
            self.max_k,
            vflags,
            self.bypass_min,
            temp_milli,
            usize::from(draft_off),
            pf_rows,
            self.self_gap,
            usize::from(self.prog),
        ]
        .map(|v| v as u64);
        let trim = [
            self.prog != Self::default_prog(self.max_k),
            self.self_gap != Self::DEFAULT_SELF_GAP,
            pf_rows != 0,
            draft_off,
            temp_milli != 0,
            self.bypass_min != Self::default_bypass(self.max_k),
            vflags != 0,
        ];
        w.u64s(&ext[..trim.iter().position(|&x| x).map_or(8, |i| 15 - i)]);
    }

    /// Decodes batch policy header, suffix thresholds, and runtime flags.
    pub fn decode_batch(r: &mut Reader) -> Option<([usize; 6], Self, usize, usize, bool, usize)> {
        let raw = r.u64s()?;
        if !(8..=15).contains(&raw.len()) {
            return None;
        }
        let [a, b, c, d, e, f, min_len, max_k] = <[u64; 8]>::try_from(raw.get(..8)?)
            .ok()?
            .map(|v| v as usize);
        let get = |i, def| raw.get(i).map_or(def, |&v| v as usize);
        let cfg = Self::decode_fields([
            min_len,
            max_k,
            get(9, Self::default_bypass(max_k)),
            get(13, Self::DEFAULT_SELF_GAP),
            get(14, usize::from(Self::default_prog(max_k))),
        ])?;
        Some((
            [a, b, c, d, e, f],
            cfg,
            get(8, 0),
            get(10, 0),
            get(11, 0) != 0,
            get(12, 0),
        ))
    }

    /// Decodes suffix thresholds sent by rank 0.
    pub fn decode(r: &mut Reader) -> Option<Self> {
        let w = r.u64s()?;
        if !(2..=5).contains(&w.len()) {
            return None;
        }
        let (min_len, max_k) = (w[0] as usize, w[1] as usize);
        let get = |i, def| w.get(i).map_or(def, |&v| v as usize);
        Self::decode_fields([
            min_len,
            max_k,
            get(2, Self::default_bypass(max_k)),
            get(3, Self::DEFAULT_SELF_GAP),
            get(4, usize::from(Self::default_prog(max_k))),
        ])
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
    sam: SuffixIndex,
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
    pending_pos: Option<usize>,
    pending_reanchored: bool,
    prog_vocab: Option<Arc<ProgVocab>>,
}

impl SuffixState {
    /// Initializes suffix tracking for `history` under `cfg`.
    pub fn new(cfg: SuffixCfg, history: &[u32]) -> Self {
        let mut st = Self {
            cfg,
            prompt_len: history.len(),
            sam: SuffixIndex::new(),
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

    /// Current number of automaton states stored.
    pub fn table_len(&self) -> usize {
        self.sam.table_len()
    }

    /// Estimated host RAM bytes held by the suffix index.
    pub fn memory_bytes(&self) -> usize {
        self.sam.memory_bytes()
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

    fn clear_pending(&mut self) {
        self.pending_offset = None;
        self.pending_pos = None;
        self.pending_reanchored = false;
    }

    fn record_pending(&mut self, nt: usize, pos: usize, reanchored: bool) {
        self.pending_offset = nt.checked_sub(pos + 1);
        self.pending_pos = Some(pos);
        self.pending_reanchored = reanchored;
        if reanchored && self.sam.has_anchor() {
            self.k_cap = self.k_cap.max(self.sam.anchor_k().min(self.cfg.max_k));
        }
    }

    /// Indexes newly appended tokens in `history` in O(1) amortized time.
    fn sync(&mut self, history: &[u32]) {
        if !self.cfg.on() {
            return;
        }
        if history.len() < self.indexed {
            self.sam.clear();
            (self.indexed, self.cursor_offset) = (0, None);
            self.clear_pending();
        }
        for (pos, &tok) in history.iter().enumerate().skip(self.indexed) {
            if let Ok(p) = u32::try_from(pos) {
                self.sam.extend(tok, p, self.prompt_len);
            }
        }
        self.indexed = history.len();
    }

    fn match_at(
        &self,
        (h, e): (&[u32], &[u32]),
        (pos, min_len, max_n): (usize, usize, usize),
    ) -> usize {
        let (nh, nt) = (h.len(), h.len() + e.len());
        let need = min_len + usize::from(pos >= self.prompt_len) * self.cfg.self_gap;
        if pos >= nh || pos + 1 >= nt || pos + 1 < need {
            return 0;
        }
        let lim = max_n.max(need).min(pos + 1).min(nt - 1);
        let mut matched = 0usize;
        while matched < lim {
            let idx = nt - 1 - matched;
            let tok = h.get(idx).copied().unwrap_or_else(|| e[idx - nh]);
            if h[pos - matched] != tok {
                break;
            }
            matched += 1;
        }
        if matched >= need { matched } else { 0 }
    }

    fn try_reanchor(&mut self, h: &[u32], e: &[u32], min_len: usize) -> Option<(usize, usize)> {
        if self.cooldown == 0 || !self.sam.has_anchor() || self.cfg.max_k <= SuffixCfg::DEFAULT_MAX
        {
            return None;
        }
        let pos = self.sam.find_anchor(h, e, self.prompt_len)?;
        let cap = (h.len() + e.len()).saturating_sub(1);
        let m = self.match_at((h, e), (pos, min_len, cap));
        (m >= min_len).then(|| {
            self.cooldown = 0;
            (m, pos)
        })
    }

    /// Finds longest match and template agreement metadata.
    fn find_pos(&self, history: &[u32], extra: &[u32], min_len: usize) -> Option<(SamMatch, bool)> {
        let (nh, nt) = (history.len(), history.len() + extra.len());
        if nt <= min_len {
            return None;
        }
        let tie_cap = (self.cfg.max_k <= SuffixCfg::DEFAULT_MAX).then_some(MAX_NEEDLE.max(min_len));
        let cursor_cap = tie_cap.unwrap_or(nt - 1);
        let (mut best, mut reanch): (Option<SamMatch>, bool) = (None, false);
        let mk = |len, pos| SamMatch {
            len,
            pos,
            alt_pos: None,
            occ: 1,
            agree: 0,
        };
        if let Some(off) = self.cursor_offset
            && let Some(exp) = (nt - 1).checked_sub(off)
        {
            let m = self.match_at((history, extra), (exp, min_len, cursor_cap));
            if m > 0 {
                best = Some(mk(m, exp));
            } else if nh > 0 {
                let last = extra.last().copied().unwrap_or_else(|| history[nh - 1]);
                let lo = exp.saturating_sub(CURSOR_WINDOW);
                let hi = exp.saturating_add(CURSOR_WINDOW).min(nh - 1);
                for pos in lo..=hi {
                    if pos != exp && history[pos] == last {
                        let m = self.match_at((history, extra), (pos, min_len, cursor_cap));
                        if m > best.map_or(0, |b| b.len) {
                            best = Some(mk(m, pos));
                        }
                    }
                }
            }
        }
        if best.is_none()
            && let Some(pos) = self.sam.find_anchor(history, extra, self.prompt_len)
        {
            let m = self.match_at((history, extra), (pos, min_len, cursor_cap));
            if m >= min_len {
                (best, reanch) = (Some(mk(m, pos)), true);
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
            (best, reanch) = (Some(hit), false);
        }
        best.filter(|b| b.len >= min_len).map(|b| (b, reanch))
    }

    /// Guards repeating template variable slots and bounds deterministic spans.
    fn template_gate(&self, hit: SamMatch, cap: usize) -> Option<(usize, bool)> {
        let template =
            hit.alt_pos.is_some() && (hit.pos >= self.prompt_len || hit.len < MAX_NEEDLE);
        if template {
            if hit.agree == 0 {
                return None;
            }
            if self.streak < 2 && hit.agree < AGREE_PROBE {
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
            0.86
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

    fn p_hi(&self) -> f64 {
        if self.cfg.max_k > SuffixCfg::DEFAULT_MAX {
            0.995
        } else {
            0.96
        }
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

    fn take_exact(
        &self,
        (h, e): (&[u32], &[u32]),
        hit: SamMatch,
        min_len: usize,
        k: usize,
    ) -> Vec<u32> {
        let cfg = (self.prompt_len, min_len, self.cfg.self_gap);
        if hit.alt_pos.is_none()
            && let Some(rp) = self.sam.exact_rename(h, e, hit.pos, cfg)
        {
            return self.sam.take_renamed(h, e, &rp, k);
        }
        take_cont(h, e, hit.pos, k)
    }

    fn run_prog(&self, h: &[u32], e: &[u32], budget: impl FnOnce() -> usize) -> Option<Vec<u32>> {
        if !self.cfg.prog {
            return None;
        }
        if let Some(vocab) = self.prog_vocab.as_deref() {
            prog::propose(h, e, vocab, budget)
        } else {
            propose_raw(h, e, self.cfg.min_len, budget)
        }
    }

    fn reanchor_cap(&self, limit: usize) -> usize {
        self.sam
            .anchor_k()
            .max(self.k_cap)
            .min(self.cfg.max_k)
            .min(limit)
    }

    fn push_stitch(
        &mut self,
        drafts: &mut Vec<u32>,
        ext: &[u32],
        add_exp: f64,
    ) -> Option<(usize, f64)> {
        if ext.is_empty() {
            return None;
        }
        self.suf_k = ext.len();
        drafts.extend_from_slice(ext);
        Some((self.suf_k, add_exp))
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
        if !self.cfg.on() || limit == 0 {
            return None;
        }
        let (p_hi, nt) = (self.p_hi(), history.len() + tail.len());
        let b0 = |cap, p| Self::budget_extra(spec, 0, (1.0, 1.0, 0.0), cap, p);
        if self.cooldown > 0 {
            let (_, pos) = self.try_reanchor(history, tail, self.cfg.min_len.max(5))?;
            let k = b0(
                self.reanchor_cap(limit),
                f64::from(self.acc_ema).clamp(0.60, p_hi),
            );
            if k > 0 {
                self.record_pending(nt, pos, true);
                return Some(take_cont(history, tail, pos, k));
            }
            return None;
        }
        let sam_params = if self.is_hot() {
            Some((
                self.cfg.min_len.max(5),
                false,
                f64::from(self.acc_ema).clamp(0.55, p_hi),
            ))
        } else if self.cfg.bypass_min > 0 {
            let need = self.cfg.min_len.max(self.cfg.bypass_min) + usize::from(self.misses) * 2;
            Some((need, true, f64::from(self.acc_ema).clamp(0.50, 0.85)))
        } else {
            None
        };
        if let Some((min_len, cold_bypass, base_p)) = sam_params {
            if let Some((hit, reanch)) = self.find_pos(history, tail, min_len) {
                if let Some((cap, agreed)) =
                    self.template_gate(hit, self.high_m_cap(hit.len, limit, cold_bypass, false))
                {
                    let p = if agreed {
                        base_p.max(0.95).min(p_hi)
                    } else {
                        base_p
                    };
                    let k = b0(cap, p);
                    if k > 0 {
                        self.record_pending(nt, hit.pos, reanch);
                        return Some(self.take_exact((history, tail), hit, min_len, k));
                    }
                }
            } else if let Some(rp) =
                self.sam
                    .find_renamed(history, tail, (self.prompt_len, min_len, self.cfg.self_gap))
            {
                let k = b0(
                    self.high_m_cap(rp.matched_len, limit, cold_bypass, false),
                    base_p,
                );
                let out = self.sam.take_renamed(history, tail, &rp, k);
                if !out.is_empty() {
                    self.record_pending(nt, rp.pos, false);
                    return Some(out);
                }
            }
        }
        let (cap, p) = (limit.min(self.cfg.max_k), self.prog_p(p_hi));
        self.run_prog(history, tail, || b0(cap, p))
    }

    /// Mode B: appends cost-gated suffix tail onto DFlash `drafts`.
    pub fn stitch(
        &mut self,
        (history, tail): (&[u32], &[u32]),
        drafts: &mut Vec<u32>,
        (spec, lp, limit): (&SpecLen, Option<&[f32]>, usize),
    ) -> bool {
        let base_k = drafts.len();
        self.stitch_with((history, tail), drafts, limit, |st, m, max_e, pp| {
            (
                st.budget_stitch_corrob(spec, (base_k, m), lp, max_e, pp),
                0.0,
            )
        })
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
        self.stitch_with((history, tail), drafts, limit, |_, _, max_e, (p, _)| {
            adaptive.budget_stitch_ext(batch_rows, batch_exp, surv, p, max_e)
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
        (self.mtp_k, self.suf_k) = (drafts.len(), 0);
        if !self.cfg.on() || drafts.is_empty() {
            return None;
        }
        let room = limit.saturating_sub(drafts.len());
        if self.k_cap == 0 || room == 0 {
            self.cooldown = self.cooldown.saturating_sub(1);
            return None;
        }
        let (p_hi, min_len) = (self.p_hi(), self.cfg.min_len + usize::from(self.misses > 0));
        let mut needle = Vec::new();
        let extra: &[u32] = if tail.is_empty() {
            drafts
        } else {
            needle.reserve(tail.len() + drafts.len());
            needle.extend_from_slice(tail);
            needle.extend_from_slice(drafts);
            &needle
        };
        let nt = history.len() + extra.len();
        if self.cooldown > 0 {
            let Some((len, pos)) = self.try_reanchor(history, extra, min_len) else {
                self.cooldown -= 1;
                return None;
            };
            let p = f64::from(self.acc_ema).clamp(0.60, p_hi);
            let (ext_k, add_exp) = budget(self, len, self.reanchor_cap(room), (p, p_hi));
            if ext_k == 0 {
                return None;
            }
            let ext = take_cont(history, extra, pos, ext_k);
            self.record_pending(nt, pos, true);
            return self.push_stitch(drafts, &ext, add_exp);
        }
        let base_p = if self.is_hot() {
            f64::from(self.acc_ema).clamp(0.60, p_hi)
        } else {
            f64::from(self.acc_ema).clamp(0.55, 0.85)
        };
        if let Some((hit, reanch)) = self.find_pos(history, extra, min_len) {
            if let Some((max_e, agreed)) =
                self.template_gate(hit, self.high_m_cap(hit.len, room, false, true))
            {
                let p = if agreed {
                    base_p.max(0.95).min(p_hi)
                } else if hit.len >= HIGH_M_NEEDLE {
                    base_p.max(0.90).min(p_hi)
                } else {
                    base_p
                };
                let (ext_k, add_exp) = budget(self, hit.len, max_e, (p, p_hi));
                if ext_k > 0 {
                    let ext = self.take_exact((history, extra), hit, min_len, ext_k);
                    self.record_pending(nt, hit.pos, reanch);
                    return self.push_stitch(drafts, &ext, add_exp);
                }
            }
        } else if let Some(rp) = self.sam.find_renamed(
            history,
            extra,
            (self.prompt_len, min_len, self.cfg.self_gap),
        ) {
            let max_e = self.high_m_cap(rp.matched_len, room, false, true);
            let (ext_k, add_exp) = budget(self, rp.matched_len, max_e, (base_p, p_hi));
            if ext_k > 0 {
                let ext = self.sam.take_renamed(history, extra, &rp, ext_k);
                if !ext.is_empty() {
                    self.record_pending(nt, rp.pos, false);
                    return self.push_stitch(drafts, &ext, add_exp);
                }
            }
        }
        let (prog_p, mut add_exp) = (self.prog_p(p_hi), 0.0);
        let ext = self.run_prog(history, extra, || {
            let (k, exp) = budget(self, 0, room.min(self.cfg.max_k), (prog_p, p_hi));
            add_exp = exp;
            k
        })?;
        self.push_stitch(drafts, &ext, add_exp)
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
        let (hit, reanch) = self.find_pos(history, &[], min_len)?;
        let (cap, _) = self.template_gate(hit, self.high_m_cap(hit.len, limit, false, false))?;
        if cap == 0 {
            return None;
        }
        self.record_pending(history.len(), hit.pos, reanch);
        Some(self.take_exact((history, &[]), hit, min_len, cap))
    }

    /// Records a committed direct suffix round of `len` drafts.
    pub fn set_direct(&mut self, len: usize) {
        (self.mtp_k, self.suf_k) = (0, len);
    }

    /// Extends MTP `drafts` with suffix tokens up to `limit`.
    pub fn extend(&mut self, history: &[u32], drafts: &mut Vec<u32>, limit: usize) -> bool {
        self.sync(history);
        (self.mtp_k, self.suf_k) = (drafts.len(), 0);
        if !self.cfg.on() {
            return false;
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return false;
        }
        let room = limit.saturating_sub(drafts.len());
        let min_len = self.cfg.min_len + usize::from(self.misses > 0);
        if self.k_cap == 0 || room == 0 {
            return false;
        }
        let Some((hit, reanch)) = self.find_pos(history, drafts, min_len) else {
            return false;
        };
        let Some((cap, _)) = self.template_gate(hit, self.high_m_cap(hit.len, room, false, true))
        else {
            return false;
        };
        if cap == 0 {
            return false;
        }
        let ext = self.take_exact((history, drafts), hit, min_len, cap);
        self.record_pending(history.len() + drafts.len(), hit.pos, reanch);
        self.push_stitch(drafts, &ext, 0.0).is_some()
    }

    /// Trims optional suffix drafts from `drafts` before preempting.
    pub fn trim(&mut self, drafts: &mut Vec<u32>) -> bool {
        if self.suf_k == 0 {
            return false;
        }
        drafts.truncate(self.mtp_k);
        (self.suf_k, self.streak) = (0, 0);
        self.clear_pending();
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
        (self.mtp_k, self.suf_k, self.streak) = (0, 0, 0);
        self.clear_pending();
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
        if self.cfg.max_k > SuffixCfg::DEFAULT_MAX && accepted * 2 < sk {
            self.k_cap = (accepted + 4).max(probe).min(self.k_cap);
            return;
        }
        let next = if self.cfg.max_k > SuffixCfg::DEFAULT_MAX && accepted * 4 >= sk * 3 {
            self.k_cap.max(accepted).saturating_mul(2)
        } else {
            (self.k_cap + 4).max(accepted + 4)
        };
        self.k_cap = next.min(self.cfg.max_k);
    }

    fn on_hit(
        &mut self,
        acc: usize,
        sk: usize,
        probe: usize,
        pend: (Option<usize>, Option<usize>),
    ) {
        (self.streak, self.misses) = (self.streak.saturating_add(1), 0);
        self.cursor_offset = pend.0.or(self.cursor_offset);
        if let Some(p) = pend.1 {
            self.sam.note_copy(p + acc, acc, self.prompt_len);
        }
        self.grow_cap(acc, sk, probe);
    }

    fn on_miss(&mut self, probe: usize, shift: u16, reanchored: bool) {
        let prev_streak = self.streak;
        (self.streak, self.misses, self.k_cap) = (0, self.misses.saturating_add(1), probe);
        self.cooldown = if prev_streak >= 2 { 1 } else { 1u16 << shift };
        if reanchored || self.misses >= 4 {
            self.sam.decay_anchor();
        }
        if self.misses >= 4 {
            self.cursor_offset = None;
        }
    }

    /// Updates suffix state and returns MTP `(k, accepted)`.
    pub fn observe(&mut self, k: usize, accepted: usize) -> (usize, usize) {
        let (mk, sk) = (self.mtp_k, self.suf_k);
        let (pending, pos, reanch) = (
            self.pending_offset.take(),
            self.pending_pos.take(),
            std::mem::take(&mut self.pending_reanchored),
        );
        (self.mtp_k, self.suf_k) = (0, 0);
        if !self.cfg.on() || sk == 0 {
            return (k, accepted);
        }
        let probe = PROBE_K.min(self.cfg.max_k);
        if mk == 0 {
            self.update_ema(accepted, sk);
            if accepted >= 3 {
                self.on_hit(accepted, sk, probe, (pending, pos));
            } else if accepted >= 1 {
                (self.streak, self.misses) = (0, self.misses.saturating_sub(1));
                self.cursor_offset = pending.or(self.cursor_offset);
                self.k_cap = probe.max(accepted + 2).min(self.k_cap);
            } else {
                self.on_miss(probe, self.misses.min(3), reanch);
            }
            return (0, 0);
        }
        let suf_acc = accepted.saturating_sub(mk);
        if accepted >= mk {
            self.update_ema(suf_acc, sk);
        }
        if suf_acc >= 2 {
            self.on_hit(suf_acc, sk, probe, (pending, pos));
        } else if suf_acc == 1 {
            (self.streak, self.misses) = (0, self.misses.saturating_sub(1));
            self.k_cap = (self.k_cap / 2).max(probe).min(self.cfg.max_k);
            self.cursor_offset = pending.or(self.cursor_offset);
        } else if accepted >= mk {
            self.on_miss(probe, self.misses.saturating_add(1).min(4), reanch);
        } else {
            self.streak = 0;
        }
        let obs_k = mk.min(k);
        (obs_k, accepted.min(obs_k))
    }
}
