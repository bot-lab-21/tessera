//! Peak bytes a drafter needs, probed over row buckets.

use tessera_engine_hooks::row_bucket;
use tessera_run::Run;
use tessera_run::sizer::{kept_grow_overlap, plan_parts};

/// Runtime bucket and concurrency contract for peak probing.
#[derive(Clone, Copy)]
pub(crate) struct PeakSpec {
    pub(crate) slots: usize,
    pub(crate) context: usize,
    pub(crate) block: usize,
    pub(crate) max_prefill: Option<usize>,
    pub(crate) batch_per: usize,
    pub(crate) solo_cap: Option<usize>,
    pub(crate) multi_above_batch: bool,
    pub(crate) pow2_above_fast: bool,
}

pub(crate) fn probe_row_grid(combined: usize, row_cap: usize, pow2_above_fast: bool) -> Vec<usize> {
    let mut rows_list = Vec::new();
    let mut r = 1usize;
    while r <= combined {
        let step = if pow2_above_fast && r > tessera_lower::FAST_MAX_ROWS {
            r.next_power_of_two()
        } else {
            row_bucket(r)
        }
        .min(row_cap);
        rows_list.push(step);
        if step == row_cap {
            break;
        }
        r = step.saturating_add(1);
    }
    rows_list
}

/// Peak bytes a drafter needs across solo and batched launches.
pub(crate) fn probe_draft_peak(
    runner: &dyn Run,
    graph: &tessera_graph::Graph,
    wants: tessera_lower::Wants,
    device: &tessera_lower::Device,
    spec: PeakSpec,
) -> u64 {
    use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs};
    let (slots, context, block) = (spec.slots, spec.context, spec.block);
    let pending = runner.held().pending_var_bytes();
    let beside = runner.base().beside + runner.base().stage + runner.base().host_pool;
    let peak = runner.base().planned().saturating_add(pending).max(
        runner
            .held()
            .total()
            .saturating_add(pending)
            .saturating_add(beside),
    );
    let base = plan_parts(runner.plan());
    let mut max = base;
    let mut kept_ov = 0u64;
    max[0] = max[0].saturating_add(pending);
    let chip = &device.platform.arch;
    let knob_rows = (0..=slots)
        .map(|rows| {
            let target = tessera_lower::module::Target {
                rows: rows as u64,
                chip,
            };
            device
                .knobs
                .at("batch", "rows", &target)
                .unwrap_or(tessera_lower::FAST_MAX_ROWS)
        })
        .max()
        .unwrap_or(tessera_lower::FAST_MAX_ROWS);
    let raw_pre = spec
        .max_prefill
        .map_or(knob_rows, |floor| floor.max(knob_rows))
        .min(context)
        .max(1);
    let prefill = spec.solo_cap.map_or(raw_pre, |c| raw_pre.min(c.max(1)));
    let per = spec.batch_per.max(block.saturating_add(1));
    let max_rows = context.max(slots.saturating_mul(per));
    let dim_cap = |name, fallback: usize| {
        graph
            .dims
            .iter()
            .find(|d| d.name == name)
            .map_or(fallback, |d| {
                (d.size.max().min(fallback as u64) as usize).max(1)
            })
    };
    let row_cap = dim_cap(Rows, max_rows);
    let seg_cap = dim_cap(Segments, slots.max(1));
    let pick_cap = dim_cap(Picks, slots.max(1).next_power_of_two());
    let has_dim = |name| graph.dims.iter().any(|d| d.name == name);
    let bucket = |n: usize| {
        if n <= block {
            block
        } else if spec.pow2_above_fast {
            n.next_power_of_two()
        } else if spec.multi_above_batch {
            row_bucket(n)
        } else {
            crate::speculate::tap_row_bucket(n)
        }
        .min(row_cap)
        .max(1)
    };
    let solo = bucket(prefill.clamp(block.min(row_cap), row_cap));
    let batch = bucket(slots.saturating_mul(per).min(row_cap));
    let full_alloc = device.kept_alloc_rows.map(|_| usize::MAX / 2);
    let dev = device.clone().with_kept_alloc(full_alloc);
    let combined = solo.max(batch);
    let jobs = slots.max(1);
    let mut rows_list = vec![block.min(row_cap).max(1), solo, batch, combined];
    rows_list.extend(probe_row_grid(combined, row_cap, spec.pow2_above_fast));
    rows_list.sort_unstable();
    rows_list.dedup();
    let has_ctx_pre = graph.entries.len() >= 3;
    let has_wide = graph.entries.len() >= 4
        && graph.entries[3]
            .inputs
            .iter()
            .any(|p| p.role == tessera_graph::Role::Taps);
    let mut cache = tessera_lower::Cache::default();
    let mut probe = |entry: usize, rows: usize, j: usize, w: tessera_lower::Wants| {
        let picks = j.next_power_of_two().min(rows).min(pick_cap).max(1);
        let segs = j.min(rows).min(seg_cap).max(1);
        let mut sizes = vec![
            (Seqs, slots as u64),
            (Rows, rows as u64),
            (Context, context as u64),
            (Segments, segs as u64),
        ];
        if has_dim(Picks) {
            sizes.push((Picks, picks as u64));
        }
        if let Ok((plan, _)) = cache.wanting(graph, entry, w, &sizes, &[Context, Segments], &dev) {
            let p = plan_parts(plan);
            max = std::array::from_fn(|i| max[i].max(p[i]));
            kept_ov = kept_ov.max(kept_grow_overlap(runner.plan(), plan));
        }
    };
    for rows in rows_list {
        if spec.multi_above_batch || rows <= batch {
            probe(0, rows, jobs, wants);
            if has_wide {
                probe(3, rows, jobs, wants);
            }
        }
        if !spec.multi_above_batch {
            if rows <= solo {
                probe(0, rows, 1, wants);
                if has_wide {
                    probe(3, rows, 1, wants);
                }
            }
            if has_ctx_pre {
                probe(2, rows, 1, tessera_lower::Wants::NONE);
            }
        }
    }
    // Non-zoned UMA resizes KV disjoint from peak scratch.
    let zoned = runner.plan().zoned();
    let plat = runner.platform();
    let unified = plat.integrated || plat.backend == "host";
    let disjoint = unified && !zoned && !runner.plan().kept_pool_caps.is_empty();
    let high = draft_peak_total(base, max, kept_ov, beside, (zoned, disjoint));
    peak.max(high)
}

/// Peak drafter bytes across resize and runtime phases.
pub fn draft_peak_total(
    base: [u64; 6],
    max: [u64; 6],
    kept_ov: u64,
    beside: u64,
    (zoned, disjoint): (bool, bool),
) -> u64 {
    let peak_of = |i: usize, m: u64, b: u64| {
        if m > b && (zoned || i < 4) {
            m.saturating_mul(2)
        } else {
            m
        }
    };
    let scratch = peak_of(4, max[4], base[4]).saturating_add(peak_of(5, max[5], base[5]));
    let kv_scratch = if max[1] > base[1] {
        let ov = kept_ov.min(max[1]);
        if disjoint {
            let base_sc = base[4].saturating_add(base[5]);
            max[1].saturating_add(base_sc.saturating_add(ov).max(scratch))
        } else {
            max[1].saturating_add(ov).saturating_add(scratch)
        }
    } else {
        max[1].saturating_add(scratch)
    };
    max[0]
        .saturating_add(kv_scratch)
        .saturating_add(peak_of(2, max[2], base[2]))
        .saturating_add(peak_of(3, max[3], base[3]))
        .saturating_add(beside)
}
