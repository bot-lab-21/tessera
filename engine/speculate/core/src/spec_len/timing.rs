//! Runtime-measured split verify and draft step-latency EWMA tracking.

use super::depth::{DRAFT_TAG, SplitTag, VERIFY_TAG, split_tag};
use super::{CostModel, MAX_K};
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::row_bucket;

const EWMA_ALPHA: f64 = 0.15;
const MAX_VALID_MS: f64 = 10_000.0;
const OUTLIER_RESEED: u8 = 3;
const MAX_PACKED_DRAFT_US: u32 = (1 << 22) - 1;
const STALE_HALF_LIFE: f64 = 32.0;
const FRESH_WINDOW: u32 = 64;
const EXPIRE_TICKS: u32 = 512;
const DEFAULT_GAMMA: f64 = 0.75;
const GAMMAS: [f64; 7] = [0.45, 0.55, 0.65, 0.75, 0.85, 0.92, 1.0];
const HIGH_BUCKETS: [usize; 12] = [24, 32, 40, 48, 56, 64, 96, 128, 160, 192, 224, 256];
pub(super) const VERIFY_SLOTS: usize = MAX_K + 2 + HIGH_BUCKETS.len();

pub(super) fn verify_slot(bucket: usize) -> Option<usize> {
    if (1..=MAX_K + 1).contains(&bucket) {
        Some(bucket)
    } else {
        HIGH_BUCKETS
            .iter()
            .position(|&b| b == bucket)
            .map(|i| MAX_K + 2 + i)
    }
}

fn slot_rows(idx: usize) -> usize {
    if idx <= MAX_K + 1 {
        idx
    } else {
        HIGH_BUCKETS[idx - (MAX_K + 2)]
    }
}

/// Per-bucket EWMA latency tracker with warmup and outlier filter.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct TimedSample {
    ewma: f64,
    prev_ms: f64,
    count: u32,
    last_tick: u32,
    outliers: u8,
}

impl TimedSample {
    fn observe(&mut self, ms: f64, tick: u32) -> (bool, bool) {
        if !ms.is_finite() || ms <= 0.0 || ms > MAX_VALID_MS {
            return (false, false);
        }
        if self.count == 0 {
            (self.prev_ms, self.count, self.outliers) = (ms, 1, 0);
            return (false, false);
        }
        if self.count == 1 {
            if ms >= 0.5 * self.prev_ms && ms <= 2.0 * self.prev_ms {
                (self.ewma, self.prev_ms) = (self.prev_ms.min(ms), ms);
                (self.count, self.last_tick, self.outliers) = (2, tick, 0);
                return (true, false);
            }
            self.prev_ms = ms;
            return (false, false);
        }
        if ms > 1.5 * self.ewma + 5.0 || ms < 0.5 * self.ewma {
            let steady = self.outliers > 0 && ms >= 0.5 * self.prev_ms && ms <= 2.0 * self.prev_ms;
            self.outliers = if steady {
                self.outliers.saturating_add(1)
            } else {
                1
            };
            self.prev_ms = ms;
            if self.outliers < OUTLIER_RESEED {
                return (false, false);
            }
            let regime = ms >= 2.5 * self.ewma || ms <= 0.4 * self.ewma;
            (self.ewma, self.outliers, self.last_tick) = (ms, 0, tick);
            self.count = self.count.saturating_add(1);
            return (true, regime);
        }
        let cap = 0.25 * self.ewma;
        self.ewma += EWMA_ALPHA * (ms - self.ewma).clamp(-cap, cap);
        (self.prev_ms, self.outliers, self.last_tick) = (ms, 0, tick);
        self.count = self.count.saturating_add(1);
        (true, false)
    }

    fn value(&self) -> Option<f64> {
        (self.count >= 2 && self.ewma.is_finite() && self.ewma > 0.0).then_some(self.ewma)
    }

    fn from_wire(ms: f64, last_tick: u32) -> Self {
        if !ms.is_finite() || ms <= 0.0 {
            return Self::default();
        }
        Self {
            ewma: ms,
            prev_ms: ms,
            count: 2,
            last_tick,
            outliers: 0,
        }
    }

    fn absorb(&mut self, other: Self) {
        if other.count < 2 {
            if self.count == 0 && other.count == 1 {
                *self = other;
            }
            return;
        }
        if self.count < 2 || other.count > self.count {
            *self = other;
        } else if other.count == self.count && other.outliers > self.outliers {
            (self.outliers, self.prev_ms) = (other.outliers, other.prev_ms);
        } else {
            self.ewma += EWMA_ALPHA * (other.ewma - self.ewma);
        }
    }
}

/// Enforces non-decreasing order via weighted pool-adjacent-violators regression.
fn pava(vals: &mut [f64], wts: &[f64]) {
    let (mut blk, mut n) = ([(0usize, 0usize, 0.0f64, 0.0f64); VERIFY_SLOTS], 0usize);
    for i in 0..vals.len() {
        (blk[n], n) = ((i, i, vals[i], wts[i]), n + 1);
        while n >= 2 && blk[n - 2].2 > blk[n - 1].2 {
            let ((s1, _, v1, w1), (_, e2, v2, w2)) = (blk[n - 2], blk[n - 1]);
            let tw = w1 + w2;
            (blk[n - 2], n) = ((s1, e2, (v1 * w1 + v2 * w2) / tw, tw), n - 1);
        }
    }
    for &(s, e, val, _) in &blk[..n] {
        vals[s..=e].fill(val);
    }
}

/// Runtime-measured split verify and draft latency EWMA table.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StepTiming {
    verify: [TimedSample; VERIFY_SLOTS],
    draft: TimedSample,
    tick: u32,
}

impl StepTiming {
    fn age(&self, s: TimedSample) -> u32 {
        self.tick.saturating_sub(s.last_tick)
    }

    fn freshness(&self, s: TimedSample) -> f64 {
        0.5f64.powf(self.age(s) as f64 / STALE_HALF_LIFE)
    }

    fn is_fresh(&self, r: usize) -> bool {
        self.verify[r].value().is_some() && self.age(self.verify[r]) <= FRESH_WINDOW / 2
    }

    /// Drops stale buckets out of order with a fresh bucket.
    fn evict_regime(&mut self) {
        for r in 1..VERIFY_SLOTS {
            let Some(v) = self.verify[r].value() else {
                continue;
            };
            if self.is_fresh(r) {
                continue;
            }
            for b in 1..VERIFY_SLOTS {
                if !self.is_fresh(b) {
                    continue;
                }
                let f = self.verify[b].ewma;
                if (b > r && f < v) || (b < r && f > v) {
                    self.verify[r] = TimedSample::default();
                    break;
                }
            }
        }
    }

    fn evict_stale(&mut self) {
        self.evict_regime();
        let fresh = (1..VERIFY_SLOTS).filter(|&r| self.is_fresh(r)).count();
        let (lim, keep1) = if fresh >= 2 {
            (FRESH_WINDOW, false)
        } else {
            (EXPIRE_TICKS, true)
        };
        for r in 1..VERIFY_SLOTS {
            if self.verify[r].value().is_some()
                && (!keep1 || r > 1)
                && self.age(self.verify[r]) > lim
            {
                self.verify[r] = TimedSample::default();
            }
        }
    }

    fn anchors(&self) -> [Option<f64>; VERIFY_SLOTS] {
        let (mut rs, mut av, mut aw) = (
            [0usize; VERIFY_SLOTS - 1],
            [0.0; VERIFY_SLOTS - 1],
            [0.0; VERIFY_SLOTS - 1],
        );
        let mut na = 0usize;
        for r in 1..VERIFY_SLOTS {
            if let Some(v) = self.verify[r].value() {
                (rs[na], av[na], aw[na]) = (r, v, self.freshness(self.verify[r]).max(1e-4));
                na += 1;
            }
        }
        pava(&mut av[..na], &aw[..na]);
        let mut out = [None; VERIFY_SLOTS];
        (0..na).for_each(|i| out[rs[i]] = Some(av[i]));
        out
    }

    /// Records one measured target verify step for `rows`.
    pub fn observe_verify(&mut self, rows: usize, ms: f64) -> bool {
        let Some(idx) = (rows > 0).then(|| verify_slot(row_bucket(rows))).flatten() else {
            return false;
        };
        let (updated, reseeded) = self.verify[idx].observe(ms, self.tick.saturating_add(1));
        if !updated {
            return false;
        }
        self.tick = self.tick.saturating_add(1);
        if reseeded {
            for r in 1..VERIFY_SLOTS {
                if r != idx {
                    self.verify[r] = TimedSample::default();
                }
            }
        }
        self.evict_stale();
        true
    }

    /// Records one measured drafter launch duration in ms.
    pub fn observe_draft(&mut self, ms: f64) -> bool {
        self.draft.observe(ms, self.tick).0
    }

    /// Monotonic measured verify latency EWMA for `rows`, if warmed.
    pub fn verify_ms(&self, rows: usize) -> Option<f64> {
        let idx = (rows > 0)
            .then(|| verify_slot(row_bucket(rows)))
            .flatten()?;
        self.verify[idx].value()?;
        self.anchors()[idx]
    }

    /// Measured draft latency EWMA, if warmed.
    pub fn draft_ms(&self) -> Option<f64> {
        self.draft.value()
    }

    /// Whether at least one warmed bucket exists.
    pub fn has_measurements(&self) -> bool {
        self.draft.value().is_some() || (1..VERIFY_SLOTS).any(|r| self.verify[r].value().is_some())
    }

    /// Merges measurements from `other` into `self`.
    pub fn absorb(&mut self, other: &Self) {
        let newer = other.tick > self.tick;
        self.draft.absorb(other.draft);
        for r in 1..VERIFY_SLOTS {
            let o = other.verify[r];
            if newer && (o.count < 2 || o.last_tick > self.verify[r].last_tick) {
                self.verify[r] = o;
            } else {
                self.verify[r].absorb(o);
            }
        }
        self.tick = self.tick.max(other.tick);
        self.evict_stale();
    }

    /// Encodes warmed timing buckets for rank broadcast.
    pub(super) fn encode(&self, w: &mut Writer) {
        let has_high = (MAX_K + 2..VERIFY_SLOTS).any(|r| self.verify[r].value().is_some());
        let len = if has_high { VERIFY_SLOTS } else { MAX_K + 2 };
        let (mut vals, mut ages) = ([0.0f64; VERIFY_SLOTS], [0u32; VERIFY_SLOTS]);
        (vals[0], ages[0]) = (self.draft.value().unwrap_or(0.0), self.tick);
        for r in 1..len {
            (vals[r], ages[r]) = (
                self.verify[r].value().unwrap_or(0.0),
                self.age(self.verify[r]),
            );
        }
        w.f64s(&vals[..len]).u32s(&ages[..len]);
    }

    /// Decodes warmed timing buckets sent by rank 0.
    pub(super) fn decode(r: &mut Reader) -> Option<Self> {
        let (vals, ages) = (r.f64s()?, r.u32s()?);
        let n = vals.len();
        if ages.len() != n || (n != MAX_K + 2 && n != VERIFY_SLOTS) {
            return None;
        }
        let (tick, mut verify) = (ages[0], [TimedSample::default(); VERIFY_SLOTS]);
        (1..n).for_each(|i| {
            verify[i] = TimedSample::from_wire(vals[i], tick.saturating_sub(ages[i]))
        });
        Some(Self {
            verify,
            draft: TimedSample::from_wire(vals[0], tick),
            tick,
        })
    }

    /// Packs a single-slot split timing sample for rank broadcast.
    pub fn pack_single(
        any_draft: bool,
        rows: usize,
        flushed: usize,
        block: usize,
        verify_ms: f64,
        draft_ms: f64,
    ) -> (u32, f64) {
        if !any_draft || flushed > block || rows > 0xFF {
            return (VERIFY_TAG | rows as u32, verify_ms);
        }
        let us = (draft_ms * 1000.0).round();
        if (1.0..=MAX_PACKED_DRAFT_US as f64).contains(&us) {
            return (
                VERIFY_TAG | DRAFT_TAG | ((us as u32) << 8) | rows as u32,
                verify_ms,
            );
        }
        (rows as u32, verify_ms + draft_ms)
    }

    /// Packs a draft-only single-slot timing sample for rank broadcast.
    pub fn pack_draft(draft_ms: f64) -> Option<(u32, f64)> {
        (draft_ms.is_finite() && draft_ms > 0.0).then_some((DRAFT_TAG, draft_ms))
    }

    /// Whether `tag` is a draft-only single-slot timing sample.
    pub fn is_draft_tag(tag: u32) -> bool {
        tag == DRAFT_TAG
    }

    /// Returns `Some(rows)` when `tag` encodes a verify-only step.
    pub fn unpack_verify_only(tag: u32) -> Option<usize> {
        let SplitTag::Verify(rows) = split_tag(tag) else {
            return None;
        };
        Some(rows as usize)
    }

    /// Applies one broadcast timing sample, returning `(changed, batch_step)`.
    pub fn apply_tagged(&mut self, tag: u32, ms: f64) -> (bool, Option<(usize, f64)>) {
        match split_tag(tag) {
            SplitTag::Both(raw) => {
                let (rows, dm) = ((raw & 0xFF) as usize, ((raw >> 8) as f64) / 1000.0);
                let (cv, cd) = (self.observe_verify(rows, ms), self.observe_draft(dm));
                (cv || cd, Some((rows, ms + dm)))
            }
            SplitTag::Draft => (self.observe_draft(ms), None),
            SplitTag::Verify(rows) => (self.observe_verify(rows as usize, ms), None),
            SplitTag::Raw(rows) => (false, Some((rows as usize, ms))),
        }
    }

    /// Fits concave power-law `(base_ms, slope_ms, gamma)` across warmed buckets.
    pub(super) fn fit_curve(&self, seed: CostModel) -> (f64, f64, f64) {
        let (mut pts, mut n) = ([(0usize, 0.0, 0.0); VERIFY_SLOTS - 1], 0usize);
        for i in 1..VERIFY_SLOTS {
            if let Some(v) = self.verify[i].value() {
                (pts[n], n) = (
                    (slot_rows(i), v, self.freshness(self.verify[i]).max(1e-4)),
                    n + 1,
                );
            }
        }
        if n == 0 {
            return (seed.base_ms, seed.per_row_ms, 1.0);
        }
        if n == 1 {
            let (m0, v0, _) = pts[0];
            let s = (v0 / seed.verify_ms(m0).max(1e-6)).clamp(0.02, 50.0);
            return (
                (seed.base_ms * s).max(0.05),
                (seed.per_row_ms * s).max(0.0),
                1.0,
            );
        }
        let has_high = pts[n - 1].0 > MAX_K + 1;
        let wide_span = pts[n - 1].0 >= pts[0].0 + 4;
        let grid = if n == 2 {
            &GAMMAS[3..4]
        } else if pts[0].0 == 1 || has_high {
            &GAMMAS[..]
        } else if wide_span {
            &GAMMAS[2..]
        } else {
            &GAMMAS[3..]
        };
        let mut best = (f64::INFINITY, seed.base_ms, seed.per_row_ms, 1.0);
        for &g in grid {
            let (mut sw, mut sx, mut sy, mut min_v) = (0.0, 0.0, 0.0, f64::INFINITY);
            for &(r, v, w) in &pts[..n] {
                let x = ((r - 1) as f64).powf(g);
                (sw, sx, sy, min_v) = (sw + w, sx + w * x, sy + w * v, min_v.min(v));
            }
            let ((mx, my), mut sxx, mut sxy) = ((sx / sw, sy / sw), 0.0, 0.0);
            for &(r, v, w) in &pts[..n] {
                let dx = ((r - 1) as f64).powf(g) - mx;
                (sxx, sxy) = (sxx + w * dx * dx, sxy + w * dx * (v - my));
            }
            let mut slope = if sxx > 1e-12 {
                (sxy / sxx).max(0.0)
            } else {
                0.0
            };
            let (floor, mut base) = ((0.4 * min_v).max(1e-6), my - slope * mx);
            if base < floor {
                base = floor;
                let (mut num, mut den) = (0.0, 0.0);
                for &(r, v, w) in &pts[..n] {
                    let x = ((r - 1) as f64).powf(g);
                    (num, den) = (num + w * x * (v - base), den + w * x * x);
                }
                slope = if den > 1e-12 {
                    (num / den).max(0.0)
                } else {
                    0.0
                };
            }
            let err: f64 = pts[..n]
                .iter()
                .map(|&(r, v, w)| w * (v - (base + slope * ((r - 1) as f64).powf(g))).powi(2))
                .sum();
            let score = err * (1.0 + 1e-6 * (g - DEFAULT_GAMMA).abs());
            if score < best.0 {
                best = (score, base, slope, g);
            }
        }
        (best.1, best.2, best.3)
    }

    /// Builds monotonic, anchored verify latencies for buckets `1..=256`.
    pub(super) fn verify_table(&self, seed: CostModel) -> [f64; VERIFY_SLOTS] {
        let ((base, slope, gamma), anchor) = (self.fit_curve(seed), self.anchors());
        let mut vals = [0.0; VERIFY_SLOTS];
        for i in 1..VERIFY_SLOTS {
            if let Some(a) = anchor[i] {
                vals[i] = a;
                continue;
            }
            let xr = ((slot_rows(i) - 1) as f64).powf(gamma);
            let lo = (1..i)
                .rev()
                .find_map(|k| anchor[k].map(|v| (slot_rows(k), v)));
            let hi = ((i + 1)..VERIFY_SLOTS).find_map(|k| anchor[k].map(|v| (slot_rows(k), v)));
            vals[i] = match (lo, hi) {
                (Some((_, lv)), Some((_, hv))) => (base + slope * xr).clamp(lv, hv),
                (Some((lk, lv)), None) => lv + slope * (xr - ((lk - 1) as f64).powf(gamma)),
                (None, Some((hk, hv))) => {
                    let xh = ((hk - 1) as f64).powf(gamma);
                    (hv - slope * (xh - xr)).max(0.4 * hv).min(hv)
                }
                (None, None) => base + slope * xr,
            };
        }
        vals
    }

    /// Fits a calibrated `CostModel` from measured buckets and `seed`.
    pub fn fit_cost(&self, seed: CostModel, block_draft: bool) -> CostModel {
        let mut out = seed;
        if (1..VERIFY_SLOTS).any(|r| self.verify[r].value().is_some()) {
            let tbl = self.verify_table(seed);
            (out.base_ms, out.per_row_ms) = (tbl[1].max(0.05), ((tbl[8] - tbl[1]) / 7.0).max(0.0));
        }
        if let Some(d) = self.draft.value() {
            if block_draft {
                out.draft_round_ms = d.max(0.01);
            } else {
                let s = (d / seed.draft_round_ms.max(1e-6)).clamp(0.02, 50.0);
                out.draft_round_ms = (seed.draft_round_ms * s).max(0.01);
                out.draft_each_ms = (seed.draft_each_ms * s).max(0.0);
            }
        }
        out
    }
}
