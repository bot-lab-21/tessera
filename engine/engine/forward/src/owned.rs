//! Owned attention staging: probe shapes, admission and fallbacks.

use crate::probe::launch_of;
use crate::recipe::ring_chunk;
use crate::variants::{
    Buckets, Variant, bucket_ranks, build_owned, build_split, graph_row_cap, pick_graph,
    row_bucket_capped,
};
use tessera_engine_hooks::{Error, Row};
use tessera_engine_settings::FAST_MAX_ROWS;
use tessera_graph::DimName::{Context, Picks, Rows, Segments};
use tessera_graph::{Graph, Role};
use tessera_lower::module::Target;
use tessera_lower::{Cache, Device, Plan, Wants};
use tessera_run::{PlanSpec, Run, sizer, wanting_batch};

/// Maximum probe plans lowered at once.
const PROBE_BATCH: usize = 32;

/// Prefill/verify row bounds and reserve bytes for staging admission.
fn probe_shapes(
    g: &Graph,
    full: usize,
    (slots, context): (usize, usize),
    device: &Device,
) -> ((usize, usize), (u64, u64)) {
    let chip = &device.platform.arch;
    let at = |r, name| {
        device.knobs.at(
            "batch",
            name,
            &Target {
                rows: r as u64,
                chip,
            },
        )
    };
    let max_k = |name| (0..=slots).filter_map(|r| at(r, name)).max().unwrap_or(0);
    let batch = (0..=slots)
        .map(|r| {
            let rows = at(r, "rows").unwrap_or(FAST_MAX_ROWS);
            let fold = at(r, "tail_fold").unwrap_or(25);
            let hi = rows.saturating_add(rows.saturating_mul(fold) / 100);
            rows.max(hi.min(FAST_MAX_ROWS))
        })
        .max()
        .unwrap_or(FAST_MAX_ROWS);
    let tapped = g.entries[full].outputs.iter().any(|o| o.role == Role::Taps);
    let verify = match max_k("verify_rows") {
        0 if tapped => slots.saturating_mul(65),
        0 => slots,
        kv => kv,
    };
    let reserve = (max_k("reserve_mib") as u64).saturating_mul(1 << 20);
    let held_reserve = (max_k("held_mib") as u64).saturating_mul(1 << 20);
    let ranks = bucket_ranks(device);
    let cap = graph_row_cap(g, slots, context, ring_chunk(g, &device.knobs));
    let bucket_clamped = |raw: usize| {
        let clamped = raw.clamp(1, cap.max(1));
        let bucket = row_bucket_capped(clamped, ranks, cap);
        if bucket <= cap { bucket } else { clamped }
    };
    let prefill = bucket_clamped(batch.max(max_k("probe_rows")));
    ((prefill, bucket_clamped(verify)), (reserve, held_reserve))
}

/// Unsharding limits of owned graphs: element cap, pair switch.
fn whole_of(device: &Device) -> (usize, bool) {
    let knobs = &device.knobs;
    (
        tessera_engine_hooks::own_unshard_elems(knobs),
        tessera_engine_hooks::own_shared(knobs),
    )
}

/// Builds synthetic probe rows at the context tail.
fn probe_rows(slots: usize, context: usize, n: usize) -> Vec<Row> {
    let pos = context.saturating_sub(1) as u32;
    let m = slots.max(1);
    (0..n)
        .map(|i| Row {
            slot: (i % m) as u32,
            token: 0,
            position: pos,
        })
        .collect()
}

/// Probes full KV capacity while keeping dynamic dedicated buffers.
fn probe_device(device: &Device) -> Device {
    let full_alloc = device.kept_alloc_rows.map(|_| usize::MAX / 2);
    device.clone().with_kept_alloc(full_alloc)
}

/// Saved probe high-water state for raised row-threshold checks.
pub struct OwnedProbe {
    stats: (u64, u64),
    high: [u64; 5],
    kept_ov: u64,
    need: u64,
    reserve: (u64, u64),
    hi: usize,
    verify: usize,
    stateful: bool,
    bctx: Buckets,
}

impl OwnedProbe {
    fn admit(&mut self, runner: &dyn Run, p: &Plan) -> bool {
        let pp = sizer::plan_parts(p);
        self.high = std::array::from_fn(|i| self.high[i].max(pp[i + 1]));
        self.kept_ov = self.kept_ov.max(sizer::kept_grow_overlap(runner.plan(), p));
        match sizer::stage_fit_check(runner, self.stats, self.high, self.kept_ov, self.reserve) {
            Ok(n) => {
                self.need = self.need.max(n);
                true
            }
            Err(r) => {
                eprintln!(
                    "tessera: stage_owned skipped: projected={} cap={} delta={} largest={} high={:?} kept_ov={} total={} live_avail={:?}",
                    r.projected,
                    r.cap,
                    r.delta,
                    r.largest,
                    r.high,
                    r.kept_ov,
                    r.total,
                    r.live_avail
                );
                false
            }
        }
    }

    fn run_probes(
        &mut self,
        probes: &[PlanSpec<'_>],
        probe_dev: &Device,
        runner: &dyn Run,
    ) -> bool {
        for some in probes.chunks(PROBE_BATCH) {
            let plans = wanting_batch(&mut Cache::default(), some, probe_dev);
            if !plans
                .iter()
                .all(|p| p.as_ref().is_ok_and(|p| self.admit(runner, p)))
            {
                return false;
            }
        }
        true
    }

    /// Re-checks fallback graphs exposed when `agreed_min` rises.
    pub fn reprobe_agreed(
        &mut self,
        (runtime_base, owned, split, split_owned): (&Graph, &mut Variant, &Variant, &Variant),
        full: usize,
        (slots, context, agreed_min): (usize, usize, usize),
        device: &Device,
        runner: &dyn Run,
    ) -> Option<u64> {
        let old_min = owned.as_ref()?.min;
        if agreed_min <= old_min {
            return Some(self.need.saturating_sub(runner.held().total()));
        }
        let upto = &[Context, Segments];
        let bctx = self.bctx;
        let mut prev = Vec::new();
        let mut r = 1usize;
        while r <= self.hi {
            let filled = bctx.rows(r);
            r = filled.saturating_add(1);
            let peeks = self.stateful && filled <= bctx.rows(self.verify);
            for peek in [false, true].into_iter().filter(|&p| !p || peeks) {
                let mut dummy = Vec::new();
                let gr = pick_graph(
                    (runtime_base, owned, split, split_owned),
                    device,
                    !peek,
                    filled,
                    &mut dummy,
                );
                prev.push((filled, peek, gr as *const Graph));
            }
        }
        owned.as_mut().expect("owned").min = agreed_min;
        let ok = {
            let variants = (runtime_base, &*owned, split, split_owned);
            let mut probes = Vec::new();
            for &(filled, peek, old_ptr) in &prev {
                let mut dummy = Vec::new();
                let cand = pick_graph(variants, device, !peek, filled, &mut dummy);
                if std::ptr::eq(cand, old_ptr) {
                    continue;
                }
                let picks: Vec<u32> =
                    (0..filled.min(self.verify.max(slots).max(1)) as u32).collect();
                let rows = probe_rows(slots, context, filled);
                let (mut sizes, _) = launch_of(&rows, &picks, slots, context, bctx);
                crate::add_frame_dim(runtime_base, &mut sizes);
                sizes.extend(peek.then_some((tessera_lower::PEEK, 1)));
                let gr = pick_graph(variants, device, !peek, filled, &mut sizes);
                probes.push(PlanSpec::new(gr, full, Wants::ALL, sizes, upto));
            }
            self.run_probes(&probes, &probe_device(device), runner)
        };
        owned.as_mut().expect("owned").min = old_min;
        ok.then(|| self.need.saturating_sub(runner.held().total()))
    }
}

/// Deferred owned-attention staging state awaiting cross-rank agreement.
pub struct OwnedSync {
    pub owned_fb: Variant,
    pub split_fb: Variant,
    pub pending: Option<Plan>,
    pub host_need: u64,
    pub probe: Option<OwnedProbe>,
}

type StagedOwned = (Variant, bool, Option<Plan>, u64, Option<OwnedProbe>);

/// Builds owned graph and stages (or defers) whole attention weights.
fn stage_owned(
    (runtime_base, base, split): (&Graph, &Graph, &Variant),
    full: usize,
    (slots, context, min): (usize, usize, usize),
    device: &Device,
    runner: &mut dyn Run,
    defer: bool,
    buckets: fn(&Device, usize) -> Buckets,
) -> Result<StagedOwned, Error> {
    // Read once, before any owned graph.
    tessera_graph_passes::set_own_sketch(device.knobs.own_sketch(), device.knobs.own_sketch_bare());
    let max_unshard = whole_of(device);
    let fb = || {
        Ok((
            build_owned(base, min, false, (0, false)),
            false,
            None,
            0,
            None,
        ))
    };
    let p = device.division();
    let ranks = p.ranks();
    let is_even = |r: usize| {
        let e = if ranks > 1 { p.rows(r, 0).1 } else { 0 };
        e > 0 && (1..ranks).all(|k| p.rows(r, k).1 == e)
    };
    let r0 = min.max(ranks).next_multiple_of(ranks.max(1));
    if min == 0 || !is_even(r0) {
        return fb();
    }
    let Some(v) = build_owned(base, min, true, max_unshard) else {
        return fb();
    };
    if !v
        .graph
        .weights
        .iter()
        .zip(&base.weights)
        .any(|(w, b)| w.ty.placement != b.ty.placement)
    {
        return Ok((Some(v), false, None, 0, None));
    }
    let split_own = split
        .as_ref()
        .and_then(|sv| build_owned(&sv.graph, sv.min, true, max_unshard));
    let probe_dev = probe_device(device);
    let stateful =
        v.graph.nodes.iter().any(|n| n.op.recurrent()) || ring_chunk(&v.graph, &device.knobs) > 0;
    let ((prefill, verify), reserve) = probe_shapes(&v.graph, full, (slots, context), device);
    let hi = prefill.max(verify);
    if hi < r0 {
        return fb();
    }
    let upto = &[Context, Segments];
    let bctx = buckets(
        device,
        graph_row_cap(
            &v.graph,
            slots,
            context,
            ring_chunk(&v.graph, &device.knobs),
        ),
    );
    let sizes_for = |rows: &[Row], picks: &[u32]| {
        let (mut sizes, _) = launch_of(rows, picks, slots, context, bctx);
        crate::add_frame_dim(base, &mut sizes);
        sizes
    };
    let mut seed_sz = sizes_for(&probe_rows(slots, context, r0), &[0]);
    seed_sz.iter_mut().for_each(|(k, v)| match *k {
        Rows => *v = r0 as u64,
        Picks => *v = (*v).min(r0 as u64),
        _ => {}
    });
    let Ok(plan) = Cache::default()
        .wanting(&v.graph, full, Wants::ALL, &seed_sz, upto, &probe_dev)
        .map(|(p, _)| p.clone())
    else {
        return fb();
    };
    let delta = if runner.held().total() > 0 {
        runner.held().stage_delta(&plan)
    } else {
        sizer::stage_plan_delta(runner.plan(), &plan)
    };
    let stats = (
        delta,
        sizer::largest_full_weight(base, runner.plan(), &plan, ranks),
    );
    let mut probe = OwnedProbe {
        stats,
        high: [0u64; 5],
        kept_ov: 0,
        need: 0,
        reserve,
        hi,
        verify,
        stateful,
        bctx,
    };
    if !probe.admit(runner, &plan) {
        return fb();
    }
    let owned_var = Some(v);
    let variants = (runtime_base, &owned_var, split, &split_own);
    let mut probes = Vec::new();
    let mut r = 1usize;
    while r <= hi {
        let filled = bctx.rows(r);
        r = filled.saturating_add(1);
        let picks: Vec<u32> = (0..filled.min(verify.max(slots).max(1)) as u32).collect();
        let rows = probe_rows(slots, context, filled);
        let peeks = stateful && filled <= bctx.rows(verify);
        for peek in [false, true].into_iter().filter(|&p| !p || peeks) {
            let mut sizes = sizes_for(&rows, &picks);
            sizes.extend(peek.then_some((tessera_lower::PEEK, 1)));
            let gr = pick_graph(variants, device, !peek, filled, &mut sizes);
            probes.push(PlanSpec::new(gr, full, Wants::ALL, sizes, upto));
        }
    }
    if !probe.run_probes(&probes, &probe_dev, runner) {
        return fb();
    }
    let staged = match defer {
        true => runner.base().validate_stage(&plan),
        false => runner.stage_weights(&plan),
    };
    match staged {
        Ok(()) => {
            let host_need = probe.need.saturating_sub(runner.held().total());
            Ok((
                owned_var,
                true,
                defer.then_some(plan),
                host_need,
                Some(probe),
            ))
        }
        Err(tessera_run::Error::OverBudget { planned, budget }) => {
            eprintln!("tessera: stage_owned over_budget: planned={planned} budget={budget}");
            fb()
        }
        Err(tessera_run::Error::Gpu(_)) => fb(),
        Err(e) => Err(e.into()),
    }
}

/// Builds non-attention fallbacks when extra weights exist.
fn fallback_pair(
    own_src: &Graph,
    split: &Variant,
    (own_rows, max_unshard): (usize, (usize, bool)),
    used_attn: bool,
    pending: Option<Plan>,
    host_need: u64,
    probe: Option<OwnedProbe>,
) -> Option<OwnedSync> {
    let has_extra = build_owned(own_src, own_rows.max(1), true, max_unshard).is_some_and(|v| {
        v.graph
            .weights
            .iter()
            .zip(&own_src.weights)
            .any(|(w, b)| w.ty.placement != b.ty.placement)
    });
    if !has_extra {
        return None;
    }
    let owned_fb = used_attn
        .then(|| build_owned(own_src, own_rows, false, (0, false)))
        .flatten();
    let split_fb = split
        .as_ref()
        .zip(owned_fb.as_ref())
        .and_then(|(sv, _)| build_owned(&sv.graph, sv.min, false, (0, false)));
    Some(OwnedSync {
        owned_fb,
        split_fb,
        pending,
        host_need,
        probe,
    })
}

/// Split and owned variants with their staged fallback pair.
#[derive(Default)]
pub struct Ranked {
    pub split: Variant,
    pub owned: Variant,
    pub split_owned: Variant,
    pub owned_sync: Option<OwnedSync>,
    pub used_attn: bool,
}

/// Builds the split and owned variants and stages owned weights.
pub fn stage_ranked(
    (graph, own_src): (&Graph, &Graph),
    full: usize,
    (slots, context): (usize, usize),
    device: &Device,
    runner: &mut dyn Run,
    buckets: fn(&Device, usize) -> Buckets,
) -> Result<Ranked, Error> {
    let (own_rows, split_rows) = device.knobs.rank_thresholds();
    let split = build_split(own_src, full, split_rows);
    let defer = !runner.device().contains("sizing");
    let at = (slots, context, own_rows);
    let staged = stage_owned(
        (graph, own_src, &split),
        full,
        at,
        device,
        runner,
        defer,
        buckets,
    )?;
    let (owned, used_attn, pending, host_need, probe) = staged;
    let max_unshard = whole_of(device);
    let split_owned = split
        .as_ref()
        .zip(owned.as_ref())
        .and_then(|(sv, _)| build_owned(&sv.graph, sv.min, used_attn, max_unshard));
    let rows = (own_rows, max_unshard);
    let owned_sync = fallback_pair(own_src, &split, rows, used_attn, pending, host_need, probe);
    Ok(Ranked {
        split,
        owned,
        split_owned,
        owned_sync,
        used_attn,
    })
}
