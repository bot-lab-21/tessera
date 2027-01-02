//! AX8860P matmul lowering rule for BF16 and planar quantized weights.

use crate::cost::{CostCtx, PlanCfg, SIM_COST, SimCost};
use crate::{folds, tiles};
use tessera_ax8860_axk::{AxKernel, Axk, Const, LACKS, is_bf16};
use tessera_graph::{Op, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Draft, Kernel, T, Term, Tree, plan_target};
use tessera_sites::Matmul;

const SRC_BF16: &str = include_str!("matmul_bf16.axk");
const SRC_QUANT: &str = include_str!("matmul_quant.axk");
const SRC_W4A8: &str = include_str!("matmul_w4a8.axk");
/// Parts of the planar kernels.
pub(crate) const QUANT_PARTS: (&str, &str) = ("quant_parts.axk", include_str!("quant_parts.axk"));

static KERNEL_BF16: Axk = Axk::new(SRC_BF16);
static KERNEL_QUANT: Axk = Axk::including(SRC_QUANT, &[QUANT_PARTS]);
static KERNEL_W4A8: Axk = Axk::new(SRC_W4A8);

/// Output alignment in elements.
pub(crate) const STEP: usize = 16;
/// Outputs of one CONV product on a core.
pub(crate) const JOB_OUTPUTS: usize = 128;
/// Largest BF16 inputs per CONV pass.
const BF16_MAX_PASS: usize = 384;
/// Largest FP8 inputs per CONV pass.
const FP8_MAX_PASS: usize = 768;
/// Largest 4-bit inputs per CONV pass.
const FP4_MAX_PASS: usize = 1536;
/// Largest row count in the CONV batch field.
pub(crate) const MAX_ROWS: usize = 1 << 10;
/// Number of parallel CONV engines per core.
pub(crate) const CONV_UNITS: usize = 4;

tessera_lower::knob_table! {
    kernel "ax8860_matmul" as MatmulTune;
    // Maximum BF16 inputs per CONV pass (128, 256, or 384).
    most = 384, knob 128..=384;
    // Maximum contiguous passes merged into one weight load.
    joined = 8, knob 1..=1024;
    // Weight buffers in OCM for BF16 kernels.
    bf16_buffers = 6, knob 2..=1024;
    // Prefetch distance in weight steps for BF16 kernels.
    bf16_ahead = 4, knob 1..=1024;
    // Weight buffers in OCM for planar FP4/FP8 kernels.
    buffers = 10, knob 2..=1024;
    // Prefetch distance in weight steps for planar FP4/FP8 kernels.
    ahead = 8, knob 1..=1024;
    // Maximum input channels per CONV pass for FP4 kernels.
    fp4_pass_in = 1536, knob 256..=1536;
    // Maximum input channels per CONV pass for FP8 kernels.
    fp8_pass_in = 1536, knob 256..=1536;
    // Largest row tile per CONV segment.
    max_rows = 1024, knob 1..=1024;
    // Weight buffers in OCM for W4A8 kernels.
    w4a8_buffers = 8, knob 2..=1024;
    // Prefetch distance in weight steps for W4A8 kernels.
    w4a8_ahead = 6, knob 1..=1024;
    // Maximum input channels per CONV pass for W4A8 kernels.
    w4a8_pass_in = 1536, knob 128..=1536;
    // Extra cycles matching the cost of one segment launch.
    seg_cycles = 512, knob 0..=65536;
    // Extra cycles matching the overhead of one weight load.
    load_cycles = 192, knob 0..=65536;
    // Cycles per CONV pass microcode fetch.
    idma_pass_cycles = 15, knob 0..=1000;
    // Percent compute-to-weight-load ratio for DRAM channel pairing.
    pair_ratio_pct = 150, knob 0..=1000;
    // FP32 output-tile ring slots for nvfp4p tensor scaling.
    raw_ring = 6, knob 1..=1024;
    // Output and partial-sum ring slots per core.
    out_ring = 10, knob 1..=1024;
    // Core split: 0 auto, 1 outputs, 2 rows.
    split_rows = 0, knob 0..=2;
    // Percent score margin to simulate both split modes.
    split_sim_pct = 140, knob 100..=300;
    // Split activation loads across both SDMA engines.
    dual_x = 1, knob 0..=1;
    // Maximum parallel K-pass splits for quantized kernels.
    k_splits = 4, knob 1..=4;
    // Row tiles: 0 never, 1 if faster, 2 always.
    tiles = 1, knob 0..=2;
    // Percent of the tile time that other scores can have.
    tiles_sim_pct = 170, knob 100..=300;
    // Narrow products: 1 if they divide the outputs equally.
    narrow = 1, knob 0..=1;
    // Few-row kernels: 0 never, 1 if faster, 2 always.
    folds = 1, knob 0..=2;
    // Percent of the few-row time that other scores can have.
    folds_sim_pct = 125, knob 100..=300;
    // The same for unequal channels or more than `sure_rows`.
    unsure_sim_pct = 150, knob 100..=300;
    sure_rows = 16, knob 0..=1024;
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Bf16,
    Mxfp4p,
    Mxfp8p,
    Nvfp4p,
    W4a8p,
}

impl Kind {
    fn of(name: &str) -> Option<Self> {
        match name {
            "bf16" => Some(Self::Bf16),
            "mxfp4p" => Some(Self::Mxfp4p),
            "mxfp8p" => Some(Self::Mxfp8p),
            "nvfp4p" => Some(Self::Nvfp4p),
            "w4a8p" => Some(Self::W4a8p),
            _ => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn source(self) -> &'static str {
        match self {
            Self::Bf16 => SRC_BF16,
            Self::W4a8p => SRC_W4A8,
            Self::Mxfp4p | Self::Mxfp8p | Self::Nvfp4p => SRC_QUANT,
        }
    }

    pub(crate) fn pass_key(self) -> &'static str {
        if self == Self::Bf16 {
            "most"
        } else {
            "pass_in"
        }
    }

    pub(crate) fn quant_format(self) -> Option<usize> {
        match self {
            Self::Mxfp4p => Some(1),
            Self::Mxfp8p => Some(2),
            Self::Nvfp4p => Some(3),
            Self::Bf16 | Self::W4a8p => None,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "ax8860_matmul_bf16",
            Self::Mxfp4p => "ax8860_matmul_mxfp4p",
            Self::Mxfp8p => "ax8860_matmul_mxfp8p",
            Self::Nvfp4p => "ax8860_matmul_nvfp4p",
            Self::W4a8p => "ax8860_matmul_w4a8p",
        }
    }

    pub(crate) fn input_step(self) -> usize {
        match self {
            Self::Bf16 => STEP,
            Self::Mxfp8p => 32,
            Self::Mxfp4p | Self::Nvfp4p => 64,
            Self::W4a8p => 128,
        }
    }

    /// Bytes of the quantized codes of `inputs` weights.
    pub(crate) fn codes(self, inputs: usize) -> usize {
        if self == Self::Mxfp8p {
            inputs
        } else {
            inputs / 2
        }
    }

    /// Approximate microcode of a load, its scales, and a product.
    pub(crate) fn code_bytes(self) -> (usize, usize, usize) {
        match self {
            Self::Bf16 => (200, 0, 410),
            Self::Mxfp8p => (350, 870, 300),
            Self::Mxfp4p => (350, 730, 290),
            _ => (350, 320, 290),
        }
    }

    fn pass_inputs(self, tune: &MatmulTune) -> usize {
        match self {
            Self::Bf16 => (tune.most() / 128 * 128).clamp(128, BF16_MAX_PASS),
            Self::Mxfp8p => (tune.fp8_pass_in() / 32 * 32).clamp(256, FP8_MAX_PASS),
            Self::Mxfp4p | Self::Nvfp4p => (tune.fp4_pass_in() / 64 * 64).clamp(256, FP4_MAX_PASS),
            Self::W4a8p => (tune.w4a8_pass_in() / 128 * 128).clamp(128, FP4_MAX_PASS),
        }
    }

    fn min_pass(self) -> usize {
        match self {
            Self::Bf16 | Self::W4a8p => 128,
            _ => 256,
        }
    }

    fn pass_step(self) -> usize {
        match self {
            Self::Bf16 => 128,
            _ => self.input_step(),
        }
    }

    fn pass_candidates(self, k: usize, limit: usize) -> Vec<usize> {
        let (step, min_p) = (self.pass_step(), self.min_pass());
        let mut raw = Vec::new();
        for p in [limit, 1536, 1024, 768, 512, 384, 256, 128] {
            let q = (p / step * step).clamp(min_p, limit);
            if q <= limit {
                raw.push(q);
            }
        }
        let max_d = (k / min_p).min(64);
        for d in 1..=max_d {
            if k.is_multiple_of(d) {
                let p = k / d;
                if p >= min_p && p <= limit && p.is_multiple_of(step) {
                    raw.push(p);
                }
            }
        }
        raw.sort_unstable();
        raw.dedup();
        // Keep the smallest pass_in for each distinct pass count.
        let mut out = Vec::new();
        let mut seen = Vec::new();
        for p in raw {
            let parts = k.div_ceil(p);
            if !seen.contains(&parts) {
                seen.push(parts);
                out.push(p);
            }
        }
        out.reverse();
        out
    }

    pub(crate) fn scale_table(self) -> Vec<i32> {
        match self {
            Self::Mxfp4p => (0..128i32).map(|k| (2 * k) | ((2 * k + 1) << 16)).collect(),
            Self::Mxfp8p => (0..128i32)
                .map(|k| ((2 * k) << 7) | (((2 * k + 1) << 7) << 16))
                .collect(),
            _ => vec![0; 8],
        }
    }
}

pub(crate) struct Site {
    x: T,
    w: T,
    pub batches: usize,
    pub m: usize,
    pub n: usize,
    pub stored_n: usize,
    pub k: usize,
    w_form: &'static dyn Stored,
}

fn batched_weight(tree: &Tree, w: T, [batches, n, k]: [usize; 3]) -> Option<T> {
    if tree.leaf(w) {
        return Some(w);
    }
    let wn = tree.node(w);
    if !matches!(wn.term, Term::Op(Op::View(View::Reshape(_)))) {
        return None;
    }
    let leaf = *wn.args.first()?;
    let ln = tree.node(leaf);
    if !tree.leaf(leaf) || ln.form.name() != wn.form.name() {
        return None;
    }
    let [leaf_n, leaf_k] = ln.shape[..] else {
        return None;
    };
    if leaf_k != k || batches.checked_mul(n) != Some(leaf_n) {
        return None;
    }
    let flat_ok = match ln.form.name() {
        "bf16" | "mxfp8p" | "nvfp4p" => true,
        "w4a8p" => batches == 1 || n.is_multiple_of(JOB_OUTPUTS),
        "mxfp4p" => batches == 1,
        _ => false,
    };
    flat_ok.then_some(leaf)
}

fn find_site(tree: &Tree, at: T) -> Option<Site> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    if let Some(site) = tree.site::<Matmul>(at)
        && site.picked.is_none()
        && tree.leaf(site.w)
    {
        let stored_n = *tree.node(site.w).shape.first()?;
        if tree.elements(site.x) != site.m * site.k {
            return None;
        }
        return Some(Site {
            x: site.x,
            w: site.w,
            batches: 1,
            m: site.m,
            n: site.n,
            stored_n,
            k: site.k,
            w_form: site.form,
        });
    }
    let (x, w) = (node.args[0], *node.args.get(1)?);
    let [batches, n, k] = tree.node(w).shape[..] else {
        return None;
    };
    let w = batched_weight(tree, w, [batches, n, k])?;
    let elements = tree.elements(x);
    let stride = batches.checked_mul(k)?;
    if stride == 0 || !elements.is_multiple_of(stride) {
        return None;
    }
    let m = elements / stride;
    if tree.elements(at) != batches.checked_mul(m)?.checked_mul(n)? {
        return None;
    }
    Some(Site {
        x,
        w,
        batches,
        m,
        n,
        stored_n: n,
        k,
        w_form: tree.node(w).form,
    })
}

struct FitCfg<'a> {
    kernel: &'a Axk,
    consts: &'a [(&'static str, Const)],
    pass_key: &'static str,
    passes: Vec<usize>,
    want_bufs: usize,
    want_ahead: usize,
    max_rows: usize,
    full_batch: usize,
    max_joined_knob: usize,
    max_k_splits: usize,
    want_out_ring: usize,
}

type Cand = (f64, PlanCfg);

struct Bound {
    mp: bool,
    pass_in: usize,
    load_in: usize,
    rows: usize,
    bufs: usize,
    k_splits: usize,
    out_ring: usize,
    limit: usize,
}

impl Bound {
    fn covers(&self, mp: bool, load_in: usize, c: PlanCfg) -> bool {
        self.mp == mp
            && self.k_splits == c.k_splits
            && c.pass_in >= self.pass_in
            && load_in >= self.load_in
            && c.rows >= self.rows
            && c.bufs >= self.bufs
            && c.out_ring >= self.out_ring
    }
}

/// Smallest `each` with the same turn count.
fn canon_each(products: usize, each: usize) -> usize {
    let min_e = products.div_ceil(products.div_ceil(each));
    min_e.max(each.min(4))
}

fn probe_base(
    base: &[(&'static str, usize)],
    cost: &CostCtx,
    max_prods: usize,
) -> Vec<(&'static str, usize)> {
    let cap = max_prods * cost.job_outputs;
    let keep_batches =
        cost.batches > 1 && cost.kind != Kind::W4a8p && max_prods > cost.out_products;
    let p_batches = if keep_batches {
        max_prods
            .div_ceil(cost.out_products.max(1))
            .min(cost.batches)
    } else {
        1
    };
    base.iter()
        .map(|&(k, v)| match k {
            "n_cores" => (k, 1),
            "batches" => (k, p_batches),
            "outputs" | "stored_outputs" if !keep_batches => (k, v.min(cap)),
            _ => (k, v),
        })
        .collect()
}

fn push_tail(
    params: &mut Vec<(&'static str, usize)>,
    cfg: &FitCfg<'_>,
    cost: &CostCtx,
    p: PlanCfg,
    batch: usize,
) {
    params.extend([
        (cfg.pass_key, p.pass_in),
        ("buffers", p.bufs),
        ("ahead", p.ahead),
        ("joined", p.joined),
        ("batch", batch),
        ("rows", p.rows),
        ("out_ring", p.out_ring),
    ]);
    if cost.kind.quant_format().is_some() {
        params.push(("k_splits", p.k_splits));
    }
}

fn fit_best(
    tree: &Tree,
    base: &[(&'static str, usize)],
    cfg: &FitCfg<'_>,
    cost: &CostCtx,
    limit_cost: f64,
) -> Option<(f64, &'static str, usize)> {
    let probe_cap = cost.products.min(64);
    let mut queue: Vec<Cand> = Vec::new();
    let rings: &[usize] = if cfg.want_out_ring > CONV_UNITS {
        &[cfg.want_out_ring, CONV_UNITS]
    } else {
        &[cfg.want_out_ring]
    };
    let mut push_cand = |p: PlanCfg| {
        let est = cost.est_max_each(p.pass_in, p.rows, p.joined, p.bufs, p.k_splits, p.out_ring);
        if est == 0 {
            return;
        }
        let each = canon_each(cost.products, est);
        let cand = PlanCfg {
            each,
            out_ring: p.out_ring.min(each).max(1),
            ..p
        };
        queue.push((cost.score(cand), cand));
    };
    for &pass_in in &cfg.passes {
        let parts = cost.k.div_ceil(pass_in);
        let max_joined = parts.min(cfg.max_joined_knob);
        let mut prev_loads = 0;
        let mut joined = max_joined;
        while joined > 0 {
            let loads = parts.div_ceil(joined);
            if loads != prev_loads {
                prev_loads = loads;
                let steps = (cost.products * loads).max(1);
                let mut cur_bufs = cfg.want_bufs.min(steps + 1).max(2);
                let splits: &[usize] =
                    if cost.kind.quant_format().is_some() && loads == 1 && cfg.max_k_splits > 1 {
                        &[1, 2, 4]
                    } else {
                        &[1]
                    };
                loop {
                    let ahead = cfg.want_ahead.min(cur_bufs - 1).min(steps).max(1);
                    for &k_splits in splits {
                        if k_splits > cfg.max_k_splits || (k_splits > 1 && parts < k_splits) {
                            continue;
                        }
                        let mut rows = cfg.max_rows;
                        while rows > 0 && cost.least_score(rows) < limit_cost {
                            for &out_ring in rings {
                                push_cand(PlanCfg {
                                    pass_in,
                                    rows,
                                    joined,
                                    each: 1,
                                    bufs: cur_bufs,
                                    ahead,
                                    k_splits,
                                    out_ring,
                                });
                            }
                            rows /= 2;
                        }
                    }
                    if cur_bufs <= 2 {
                        break;
                    }
                    cur_bufs = match cur_bufs {
                        b if b > 8 => 8,
                        b if b > 6 => 6,
                        b if b > 4 => 4,
                        _ => 2,
                    };
                }
            }
            joined /= 2;
        }
    }
    queue.sort_by(|a, b| a.0.total_cmp(&b.0));
    queue.dedup_by(|a, b| a.1 == b.1);

    // Probe in score order with monotonic OCM pruning.
    let mut bounds: Vec<Bound> = Vec::new();
    let mut cands: Vec<Cand> = Vec::new();
    let mut best_cost = limit_cost;
    for (opt_score, cand) in queue {
        if opt_score >= best_cost {
            break;
        }
        let mp = cost.k.div_ceil(cand.pass_in) > 1;
        let load_in = (cand.pass_in * cand.joined).min(cost.k);
        let mut hi = cand.each.min(probe_cap);
        for b in &bounds {
            if b.covers(mp, load_in, cand) {
                hi = hi.min(b.limit);
            }
        }
        let hi_cand = PlanCfg { each: hi, ..cand };
        if hi == 0 || cost.score(hi_cand) >= best_cost {
            continue;
        }
        // Skip the probe when OCM and microcode fit with margin.
        if hi == cand.each && cost.ocm_safe(cand) {
            let mut full = base.to_vec();
            push_tail(&mut full, cfg, cost, cand, cfg.full_batch);
            if let Some((text, got)) = cfg
                .kernel
                .largest_with(tree, &full, cfg.consts, "each", cand.each)
                && got == cand.each
            {
                return Some((opt_score, text, cand.rows));
            }
        }
        let mut params = probe_base(base, cost, hi);
        push_tail(&mut params, cfg, cost, cand, cand.rows);
        let mut found = cfg
            .kernel
            .largest_with(tree, &params, cfg.consts, "each", hi)
            .map(|(_, e)| e);
        if found == Some(probe_cap) && cand.each > probe_cap {
            let mut full_p = probe_base(base, cost, cand.each);
            push_tail(&mut full_p, cfg, cost, cand, cand.rows);
            found = cfg
                .kernel
                .largest_with(tree, &full_p, cfg.consts, "each", cand.each)
                .map(|(_, e)| e);
        }
        let Some(each) = found else {
            bounds.push(Bound {
                mp,
                pass_in: cand.pass_in,
                load_in,
                rows: cand.rows,
                bufs: cand.bufs,
                k_splits: cand.k_splits,
                out_ring: cand.out_ring,
                limit: 0,
            });
            continue;
        };
        if each < hi {
            bounds.push(Bound {
                mp,
                pass_in: cand.pass_in,
                load_in,
                rows: cand.rows,
                bufs: cand.bufs,
                k_splits: cand.k_splits,
                out_ring: cand.out_ring,
                limit: each,
            });
        }
        let fit = PlanCfg { each, ..cand };
        let c = cost.score(fit);
        if c < best_cost {
            best_cost = c;
        }
        cands.push((c, fit));
    }

    cands.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (sc, fit) in cands {
        let mut params = base.to_vec();
        push_tail(&mut params, cfg, cost, fit, cfg.full_batch);
        if let Some((text, got)) = cfg
            .kernel
            .largest_with(tree, &params, cfg.consts, "each", fit.each)
            && got == fit.each
        {
            return Some((sc, text, fit.rows));
        }
    }
    None
}

/// Outputs of a product that divides `n` between 4 cores.
fn narrow_outputs(batches: usize, n: usize) -> Option<usize> {
    let jobs = n.div_ceil(4 * JOB_OUTPUTS) * 4;
    let outputs = n.div_ceil(jobs).next_multiple_of(STEP);
    let uneven = batches == 1 && !n.is_multiple_of(4 * JOB_OUTPUTS);
    (uneven && outputs < JOB_OUTPUTS && n.div_ceil(outputs) >= 4).then_some(outputs)
}

fn build_kernels(
    tree: &Tree,
    kind: Kind,
    site: &Site,
    (fp32_inputs, fp32_results): (bool, bool),
    tune: &MatmulTune,
    limit: f64,
) -> Vec<(&'static str, usize)> {
    let (kernel, want_bufs, want_ahead) = match kind {
        Kind::Bf16 => (
            &KERNEL_BF16,
            tune.bf16_buffers().max(2),
            tune.bf16_ahead().max(1),
        ),
        Kind::W4a8p => (
            &KERNEL_W4A8,
            tune.w4a8_buffers().max(2),
            tune.w4a8_ahead().max(1),
        ),
        _ => (&KERNEL_QUANT, tune.buffers().max(2), tune.ahead().max(1)),
    };
    let consts = match kind {
        Kind::Bf16 | Kind::W4a8p => Vec::new(),
        _ => vec![("scale_table", Const::Words(kind.scale_table()))],
    };
    let raw_ring = tune.raw_ring().max(1);
    let out_ring = tune.out_ring().max(1);
    let dual_x = tune.dual_x() != 0;
    let margin = tune.split_sim_pct() as f64 / 100.0;
    let passes = kind.pass_candidates(site.k, kind.pass_inputs(tune));
    let sim = SimCost {
        idma_pass_cycles: tune.idma_pass_cycles() as f64,
        pair_ratio: tune.pair_ratio_pct() as f64 / 100.0,
        ..SIM_COST
    };
    let modes: &[bool] = match tune.split_rows() {
        1 => &[false],
        2 if site.m >= 4 => &[true],
        0 if site.m >= 4 => &[false, true],
        _ => &[false],
    };
    let mut ways: Vec<(bool, usize)> = modes.iter().map(|&rows| (rows, JOB_OUTPUTS)).collect();
    if tune.narrow() != 0 && kind != Kind::W4a8p && !modes[0] {
        ways.extend(narrow_outputs(site.batches, site.n).map(|outputs| (false, outputs)));
    }
    let mut scored: Vec<(f64, &'static str, usize)> = Vec::with_capacity(ways.len());
    for (split_rows, job_outputs) in ways {
        let out_prods = site.n.div_ceil(job_outputs);
        let total_jobs = if kind == Kind::W4a8p {
            out_prods
        } else {
            site.batches * out_prods
        };
        let cores = if split_rows || total_jobs >= 4 { 4 } else { 1 };
        let core_m = if split_rows {
            site.m.div_ceil(cores)
        } else {
            site.m
        };
        let products = if split_rows {
            total_jobs
        } else {
            total_jobs.div_ceil(cores)
        };
        let mut base = vec![
            ("n_cores", cores),
            ("batches", site.batches),
            ("inputs", site.k),
            ("outputs", site.n),
            ("stored_outputs", site.stored_n),
            ("fp32_inputs", usize::from(fp32_inputs)),
            ("fp32_results", usize::from(fp32_results)),
            ("split_rows", usize::from(split_rows)),
        ];
        if kind != Kind::W4a8p {
            base.push(("dual_x", usize::from(dual_x)));
            base.push(("job_outputs", job_outputs));
        }
        if let Some(fmt) = kind.quant_format() {
            base.push(("format", fmt));
            base.push(("raw_ring", raw_ring));
        }
        let cfg = FitCfg {
            kernel,
            consts: &consts,
            pass_key: kind.pass_key(),
            passes: passes.clone(),
            want_bufs,
            want_ahead,
            max_rows: core_m.min(tune.max_rows()).min(MAX_ROWS),
            full_batch: site.m,
            max_joined_knob: tune.joined().max(1),
            max_k_splits: tune.k_splits().clamp(1, 4),
            want_out_ring: out_ring,
        };
        let cost = CostCtx {
            sim,
            kind,
            fp32_inputs,
            fp32_results,
            dual_x,
            cores,
            batches: site.batches,
            out_products: out_prods,
            job_outputs,
            m: core_m,
            k: site.k,
            products,
            raw_ring,
            seg_cycles: tune.seg_cycles() as f64,
            load_cycles: tune.load_cycles() as f64,
        };
        // A score counts all outputs of the last product.
        let limit = limit * (out_prods * job_outputs) as f64 / site.n as f64;
        let limit = scored
            .first()
            .map_or(limit, |&(s, _, _)| limit.min(s * margin));
        if let Some(cand) = fit_best(tree, &base, &cfg, &cost, limit) {
            scored.push(cand);
        }
    }
    let best = scored
        .iter()
        .map(|&(s, _, _)| s)
        .fold(f64::INFINITY, f64::min);
    scored
        .into_iter()
        .filter(|&(s, _, _)| s <= best * margin)
        .map(|(_, text, rows)| (text, rows))
        .collect()
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.lanes != 16 {
        return None;
    }
    let site = find_site(tree, at)?;
    let kind = Kind::of(site.w_form.name())?;
    let (x_form, out_form) = (tree.node(site.x).form, tree.node(at).form);
    if site.m == 0 || site.n == 0 || site.k == 0 || !site.k.is_multiple_of(kind.input_step()) {
        return None;
    }
    let fp32_inputs = !is_bf16(x_form)?;
    let fp32_results = !is_bf16(out_form)?;
    let tune = MatmulTune::at(&tree.knobs, plan_target(tree, site.batches * site.m));
    let fp32 = (fp32_inputs, fp32_results);
    let total_m = site.batches * site.m;
    let work = total_m * site.n;
    let forms = ([x_form, site.w_form], out_form);
    let tiled = if tune.tiles() == 0 {
        None
    } else {
        tiles::best(tree, kind, &site, fp32, kind.pass_inputs(&tune), forms)
    };
    let kernel = |text, rows| AxKernel {
        name: kind.name(),
        text,
        sizes: vec![site.batches, site.m, site.n, site.k, rows],
        work: work * site.k,
        reads: vec![x_form, site.w_form],
        writes: vec![out_form],
    };
    let time = |text, rows| {
        let load = kernel(text, rows).load(total_m);
        load.map_or(f64::INFINITY, |l| l.trip.float)
    };
    let fastest = tiled.as_ref().map_or(f64::INFINITY, |t| t.0);
    let mut built = Vec::new();
    if tiled.is_none() || tune.tiles() != 2 {
        let limits = folds::Limits {
            pass_in: kind.pass_inputs(&tune),
            rows: tune.max_rows(),
            cycles: fastest,
        };
        let few = if tune.folds() > 0 {
            folds::best(tree, kind, &site, fp32, &limits, &time)
        } else {
            None
        };
        // The fastest kernels bound the score of the others.
        let mut limit = fastest * tune.tiles_sim_pct() as f64 / 100.0;
        if let Some((cycles, text, rows)) = few {
            let unsure = site.m > tune.sure_rows() || folds::uneven_channels(kind, site.k);
            let percent = if unsure {
                tune.unsure_sim_pct()
            } else {
                tune.folds_sim_pct()
            };
            limit = limit.min(cycles * percent as f64 / 100.0);
            built.push((text, rows));
        }
        if built.is_empty() || tune.folds() != 2 {
            built.extend(build_kernels(tree, kind, &site, fp32, &tune, limit));
        }
    }
    let compare = built.len() > 1 || tiled.is_some();
    let make = |(text, rows)| {
        let cycles = if compare { time(text, rows) } else { 0.0 };
        let draft = Draft::new(kernel(text, rows), [site.x, site.w], work);
        (cycles, draft)
    };
    let mut drafts: Vec<(f64, Draft)> = built.into_iter().map(make).collect();
    if let Some((cycles, kernel)) = tiled {
        drafts.push((cycles, Draft::new(kernel, [site.x, site.w], work)));
    }
    let best = drafts.into_iter().min_by(|a, b| a.0.total_cmp(&b.0))?;
    Some(vec![best.1])
}

tessera_lower::rule!("ax8860_matmul", propose, lacks = LACKS);
