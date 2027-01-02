//! Startup plan warming and parallel kernel prebuild for DFlash drafters.

use crate::mtp_headless::{mtp_buckets, mtp_row_bucket};
use crate::speculate::{Drafter, VARY};
use std::cmp::Reverse;
use std::sync::Arc;
use tessera_engine_hooks::{Error, context_bucket};
use tessera_graph::DimName::{self, Context, Picks, Rows, Segments, Seqs};
use tessera_lower::module::Target;
use tessera_lower::{Plan, Wants};
use tessera_run::PlanSpec;

/// Deep context checkpoints warmed alongside the shallow bucket.
const DEEP_CONTEXTS: [usize; 3] = [8192, 32768, 65536];

/// Raw warm plan descriptor `(entry, wants, sizes)` before binding `&Graph`.
pub(crate) type WarmItem = (usize, Wants, Vec<(DimName, u64)>);

/// Ordered `(wants, filled, picks, segs)` descriptors for MTP warmup.
pub(crate) fn mtp_warm_items(
    cap: usize,
    slots: usize,
    has_head: bool,
    want_list: &[Wants],
    only: &[usize],
) -> Vec<(Wants, usize, usize, usize)> {
    const HOT_MAX: usize = 16;
    let buckets = mtp_buckets(cap);
    let top = buckets.last().copied().unwrap_or(0);
    let mut items = Vec::new();
    for filled in buckets {
        if !only.is_empty() && !only.contains(&filled) {
            continue;
        }
        let max_s = slots.min(filled).next_power_of_two().min(slots);
        for &wants in want_list {
            let headed = has_head && wants != Wants::NONE;
            let cap_p = if headed {
                mtp_row_bucket(slots.min(filled)).min(filled)
            } else {
                1
            };
            for picks in mtp_buckets(cap_p) {
                let segs_list = if headed {
                    vec![picks.next_power_of_two().min(slots)]
                } else {
                    std::iter::successors(Some(1usize), |&s| {
                        (s < max_s).then(|| s.saturating_mul(2).min(max_s))
                    })
                    .collect()
                };
                for segs in segs_list {
                    items.push((wants, filled, picks, segs));
                }
            }
        }
    }
    items.sort_by_key(|&(wants, filled, picks, segs)| {
        let conc = picks.max(segs);
        let live = wants != Wants::NONE;
        if top > 4 && filled == top && conc == 1 {
            (3u8, Reverse(1), 0usize, live)
        } else if filled <= HOT_MAX && (top <= 4 || filled < top || conc > 1) {
            (2, Reverse(conc), usize::MAX - filled, live)
        } else if conc == 1 {
            (1, Reverse(1), filled, live)
        } else {
            (0, Reverse(conc), usize::MAX - filled, live)
        }
    });
    items
}

/// Allocates peak scratch once, then replans in MRU order.
pub(crate) fn replan_warm(
    runner: &mut dyn tessera_run::Run,
    plans: Vec<Arc<Plan>>,
) -> Result<(), Error> {
    if let Some((peak, _)) = plans.iter().enumerate().max_by_key(|(_, p)| p.scratch())
        && peak > 0
    {
        runner.replan_shared(Arc::clone(&plans[peak]))?;
    }
    for plan in plans {
        runner.replan_shared(plan)?;
    }
    Ok(())
}

/// LRU-to-MRU sort key for one drafter warm item.
fn warm_rank(
    (entry, _, sizes): &WarmItem,
    block: usize,
    wide_block: Option<usize>,
    hot_cap: usize,
    prefill_top: usize,
) -> (u8, Reverse<u64>, bool, u64, Reverse<u64>) {
    let dim = |want| sizes.iter().find(|&&(d, _)| d == want).map(|&(_, n)| n);
    let rows = dim(Rows).unwrap_or(0);
    let segs = dim(Segments).unwrap_or(1);
    let ctx = dim(Context).unwrap_or(0);
    let hot = if *entry == 3 {
        wide_block.unwrap_or(block).max(hot_cap)
    } else {
        hot_cap
    } as u64;
    if prefill_top > block
        && segs == 1
        && rows == prefill_top as u64
        && (*entry == 0 || *entry == 2)
    {
        return (3, Reverse(0), *entry == 0, 0, Reverse(ctx));
    }
    if rows <= hot {
        return (2, Reverse(segs), *entry == 0, u64::MAX - rows, Reverse(ctx));
    }
    if segs == 1 {
        (1, Reverse(1), *entry == 0, rows, Reverse(ctx))
    } else {
        (0, Reverse(segs), *entry == 0, u64::MAX - rows, Reverse(ctx))
    }
}

/// Compact slot counts warmed for multi-slot drafter plans.
pub(crate) fn warm_slot_counts(slots: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let direct = slots.min(8);
    out.extend(1..=direct);
    let mut step = 8usize;
    while step < slots {
        let mid = step.saturating_add(step >> 1);
        if mid < slots {
            out.push(mid);
        }
        step = step.saturating_mul(2);
        if step < slots {
            out.push(step);
        }
    }
    if slots > direct {
        out.push(slots);
    }
    out
}

/// Unique `Context` buckets covering `base_end` plus deep checkpoints.
pub(crate) fn warm_contexts(base_end: usize, max_ctx: usize, deep: bool) -> Vec<u64> {
    let mut out = vec![context_bucket(base_end, max_ctx)];
    if deep {
        for pos in DEEP_CONTEXTS {
            if pos <= max_ctx {
                let b = context_bucket(pos, max_ctx);
                if !out.contains(&b) {
                    out.push(b);
                }
            }
        }
    }
    out
}

/// Tap row buckets up to `hi` in descending order.
pub(crate) fn tap_buckets_desc(block: usize, hi: usize, max_rows: usize) -> Vec<usize> {
    let cap = Drafter::tap_bucket(block, hi, max_rows);
    let (mut rows, mut r) = (vec![block], block.saturating_add(1).next_power_of_two());
    while r < cap {
        rows.push(r);
        if r >= tessera_lower::FAST_MAX_ROWS {
            let mid = r.saturating_add(r >> 1);
            if mid < cap {
                rows.push(mid);
            }
        }
        r = r.saturating_mul(2);
    }
    if rows.last() != Some(&cap) {
        rows.push(cap);
    }
    rows.reverse();
    rows
}

impl Drafter {
    /// Max tap rows per launch for multi-slot batches.
    pub(crate) fn batch_row_cap(&self, max_rows: usize) -> usize {
        let per = self
            .warm_per_slot(max_rows)
            .max(self.max_block().saturating_add(1));
        Self::tap_bucket(self.block, self.core.slots.saturating_mul(per), max_rows)
    }

    /// Sliding-window solo launch cap, or `None` for full-attention drafters.
    pub(crate) fn sliding_solo_cap(&self, max_rows: usize) -> Option<usize> {
        self.sliding_window().map(|w| {
            w.max(self.warm_per_slot(max_rows))
                .max(256)
                .max(self.max_block())
                .min(max_rows)
        })
    }

    /// Solo prefill row cap, bounded by `sliding_window` when set.
    pub(crate) fn solo_prefill_cap(&self, max_prefill: usize, max_rows: usize) -> usize {
        let req = max_prefill.clamp(self.block, max_rows);
        match self.sliding_solo_cap(max_rows) {
            Some(cap) => req.min(cap),
            None => req,
        }
    }

    /// Max tap rows per slot warmed for concurrent suffix-bypass flushes.
    pub(crate) fn warm_per_slot(&self, max_rows: usize) -> usize {
        let target = Target {
            rows: 0,
            chip: self.core.device.platform.arch.as_str(),
        };
        let knob = |kernel, name| self.core.device.knobs.at(kernel, name, &target);
        let suf_max = if knob("spec", "suffix_min").unwrap_or(4) > 0 {
            knob("spec", "suffix_max").unwrap_or(15)
        } else {
            0
        };
        let raw = suf_max.max(15).saturating_add(1);
        let capped = match knob("warm", "per_slot_cap") {
            Some(cap) => raw.min(cap.max(1)),
            None => raw,
        };
        capped.max(self.block).min(max_rows)
    }

    /// Unique output-role masks needed for solo (`!multi`) or batched drafts.
    pub(crate) fn warm_wants(&self, multi: bool) -> Vec<Wants> {
        self.warm_wants_entry(0, multi)
    }

    pub(crate) fn warm_wants_entry(&self, entry: usize, multi: bool) -> Vec<Wants> {
        let mut out = Vec::with_capacity(4);
        let mut push = |w: Wants| {
            if !out.contains(&w) {
                out.push(w);
            }
        };
        push(self.draft_wants_for_entry(entry, false, false));
        push(self.draft_wants_for_entry(entry, true, false));
        if multi {
            push(self.draft_wants_for_entry(entry, true, true));
        } else if entry == 0 && self.beam_enabled() {
            push(self.draft_wants_beam(true));
            push(self.draft_wants_beam(false));
        }
        out
    }

    /// Warms drafter plans across solo, batched, sampled, and deep-context buckets.
    pub fn warm(&mut self, max_prefill: usize) -> Result<(), Error> {
        self.warm_buckets(max_prefill, &[])
    }

    /// Warms selected rows. Empty selects all buckets.
    pub fn warm_buckets(&mut self, max_prefill: usize, only: &[usize]) -> Result<(), Error> {
        if let Some(steps) = self.core.runner.sync_cache_budget()? {
            self.core.plans.set_max_steps(steps);
        }
        let _trim = tessera_run::TrimGuard;
        let (block, slots, max_ctx) = (self.block, self.core.slots, self.core.context);
        let max_rows = max_ctx.max(slots * self.max_block());
        let per_slot = self.warm_per_slot(max_rows);
        let req_prefill = max_prefill.clamp(block, max_rows);
        let prefill_cap = self.solo_prefill_cap(max_prefill, max_rows);
        let prefill_buckets = tap_buckets_desc(block, prefill_cap, max_rows);
        let prefill_top = prefill_buckets.first().copied().unwrap_or(block);
        let solo_wants = self.warm_wants(false);
        let multi_wants = self.warm_wants(true);
        let mut items: Vec<WarmItem> = Vec::new();
        let slot_counts = warm_slot_counts(slots);
        for &j in &slot_counts {
            let decode_hi = j
                .saturating_mul(per_slot)
                .min(req_prefill.max(j.saturating_mul(block)));
            let decode_cap = Self::tap_bucket(block, decode_hi, max_rows);
            let rows = if j == 1 {
                prefill_buckets.clone()
            } else {
                tap_buckets_desc(block, decode_hi, max_rows)
            };
            let wants_list = if j == 1 { &solo_wants } else { &multi_wants };
            for f in rows {
                let end = [block * 2, f.saturating_add(block)][usize::from(j == 1)];
                let deep = f <= decode_cap || (j == 1 && f == prefill_top && f >= 1024);
                let contexts = warm_contexts(end, max_ctx, deep);
                let (s, f_u, j_u) = (slots as u64, f as u64, j as u64);
                for &wants in wants_list {
                    for &c in &contexts {
                        let sz = vec![
                            (Seqs, s),
                            (Rows, f_u),
                            (Context, c),
                            (Segments, j_u),
                            (Picks, j_u),
                        ];
                        items.push((0, wants, sz));
                    }
                }
            }
        }
        if let Some(wb) = self.wide_block {
            let w_solo = self.warm_wants_entry(3, false);
            let w_multi = self.warm_wants_entry(3, true);
            for &j in &slot_counts {
                let decode_hi = j.saturating_mul(per_slot.max(wb + 1)).min(max_rows);
                let wants_list = if j == 1 { &w_solo } else { &w_multi };
                for f in tap_buckets_desc(wb, decode_hi, max_rows) {
                    let end = [wb * 2, f.saturating_add(wb)][usize::from(j == 1)];
                    let contexts = warm_contexts(end, max_ctx, true);
                    let (s, f_u, j_u) = (slots as u64, f as u64, j as u64);
                    for &wants in wants_list {
                        for &c in &contexts {
                            items.push((
                                3,
                                wants,
                                vec![
                                    (Seqs, s),
                                    (Rows, f_u),
                                    (Context, c),
                                    (Segments, j_u),
                                    (Picks, j_u),
                                ],
                            ));
                        }
                    }
                }
            }
        }
        self.push_ctx_pre_items(&prefill_buckets, &mut items);
        self.push_cached_warm_items(&mut items);
        self.push_overlap_warm_items(&solo_wants, &mut items);
        if !only.is_empty() {
            items.retain(|(_, _, sizes)| {
                sizes
                    .iter()
                    .any(|&(dim, n)| dim == Rows && only.contains(&(n as usize)))
            });
        }
        let hot_cap = Self::tap_bucket(block, per_slot.min(prefill_cap), max_rows);
        items.sort_by_key(|it| warm_rank(it, block, self.wide_block, hot_cap, prefill_top));

        let graph = &self.core.graph;
        let specs: Vec<PlanSpec<'_>> = items
            .into_iter()
            .map(|(entry, wants, sz)| PlanSpec::new(graph, entry, wants, sz, &VARY))
            .collect();
        let mut built: Vec<Arc<Plan>> = Vec::with_capacity(specs.len());
        let mut jobs = Vec::new();
        for chunk in specs.chunks(16) {
            for plan in tessera_run::wanting_batch(&mut self.core.plans, chunk, &self.core.device) {
                let plan = plan?;
                self.core.runner.gather(&plan, &mut jobs);
                built.push(plan);
            }
        }
        self.core.runner.build(jobs)?;
        replan_warm(&mut *self.core.runner, built)?;
        Ok(())
    }
}
