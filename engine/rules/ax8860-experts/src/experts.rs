//! Picked products of bf16 or planar quantized experts.

use crate::site::{Experts, Set};
use tessera_ax8860_axk::{
    AxKernel, Axk, Const, IDS_AXK, INT_MATH_AXK, KeptKernel, KeptOut, LACKS, Passes, is_bf16,
};
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::{
    Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Share, Source, Step, T, Tree,
    plan_target,
};

const SIZES: (&str, &str) = ("sizes.axk", include_str!("sizes.axk"));
const PRODUCT: (&str, &str) = ("product.axk", include_str!("product.axk"));
const IDS: (&str, &str) = ("ids.axk", IDS_AXK);
const INT_MATH: (&str, &str) = ("int_math.axk", INT_MATH_AXK);
/// Loads an expert for each pick.
static PICKS: Axk = Axk::including(include_str!("experts.axk"), &[SIZES, PRODUCT]);
/// Calculates each expert for all rows on all cores.
static SHARED: Axk = Axk::including(include_str!("shared.axk"), &[SIZES, PRODUCT, IDS, INT_MATH]);
/// Loads each expert for its picks on one core.
static VISITS: Axk = Axk::including(include_str!("visits.axk"), &[SIZES, PRODUCT, IDS, INT_MATH]);
/// Inputs and outputs are multiples of this.
const STEP: usize = 16;
/// Inputs whose scales fill whole beats.
const SCALED_STEP: usize = 64;
/// The scales of this many inputs are transposed together.
const LEAST_SCALED: usize = 512;
/// Inputs with one scale for MXFP4/MXFP8.
const SCALE_INPUTS: usize = 32;
/// Inputs with one scale for NVFP4.
const NVFP4_SCALE_INPUTS: usize = 16;
/// Bytes before the codes of a planar set.
const PLANAR_HEADER: usize = 128;
/// A list of rows has a multiple of this.
const LIST_STEP: usize = 8;
/// Bytes of one line of a plan.
const PLAN_BYTES: usize = 32;

/// Buffers that keep both SDMA units busy.
const LEAST_BUFFERS: usize = 4;

/// Default OCM bytes of the compiler for a program.
const PROGRAM_BYTES: usize = 360 * 1024;
/// Usable OCM bytes per core for buffers and program.
const CORE_OCM_BYTES: usize = 7_259_136;

tessera_lower::knob_table! {
    kernel "ax8860_experts" as ExpertsTune;
    // Weight tensors in OCM, if it has space.
    buffers = 10, knob 1..=1024;
    // Products with one load, if OCM has space.
    joined = 10, knob 1..=1024;
    // The same for kernels with one core per expert.
    visit_joined = 8, knob 1..=1024;
    // Most bytes of one load with more than one product.
    load_bytes = 786_432, knob 1..=7_259_136;
    // The same for kernels with one core per expert.
    visit_load_bytes = 393_216, knob 1..=7_259_136;
    // The same for MXFP4.
    mxfp4_bytes = 524_288, knob 1..=7_259_136;
    // The same for bf16.
    plain_bytes = 262_144, knob 1..=7_259_136;
    // Products that can wait for their weights.
    ahead = 8, knob 1..=1024;
    // Loads that start one segment before their products.
    early = 2, knob 0..=1024;
    // The same for kernels with one core per expert.
    visit_early = 2, knob 0..=1024;
    // Most experts of one segment.
    group = 8, knob 1..=1024;
    // Shared tail segment: 0 off, 1 on, 2 both.
    shared_tail = 2, knob 0..=2;
    // Percent of later rows with independent routing.
    new_picks = 100, knob 0..=100;
    // Picks of one visit, in mean picks of an expert.
    share = 2, knob 1..=1024;
    // Rows that share their experts, if OCM has space.
    rows = 4096, knob 1..=65536;
    // OCM for a program that needs more than the default.
    program = 1_048_576, knob 1..=7_259_136;
    // Free OCM for the loop of a joined kernel.
    spare = 65_536, knob 0..=7_259_136;
}

/// The kernel's number for the weight form of all sets.
fn format(tree: &Tree, sets: &[(Set, usize, usize)]) -> Option<usize> {
    let name = tree.node(sets.first()?.0.w).form.name();
    let format = ["bf16", "mxfp4p", "mxfp8p", "nvfp4p"]
        .iter()
        .position(|&n| n == name)?;
    for &(set, inputs, outputs) in sets {
        let fits = match format {
            0 => inputs.is_multiple_of(STEP),
            _ => inputs >= LEAST_SCALED && inputs.is_multiple_of(SCALED_STEP),
        };
        let same = tree.node(set.w).form.name() == name;
        if !fits || !same || !outputs.is_multiple_of(STEP) {
            return None;
        }
    }
    Some(format)
}

/// Sizes of one part of `visits.axk`.
struct Visits {
    /// Picks in full lists.
    slots: usize,
    /// Lines in the plan of one core.
    lines: usize,
}

impl Visits {
    fn new(site: &Experts, rows: usize, share: usize, cores: usize) -> Self {
        let slots = (rows * site.picks).next_multiple_of(LIST_STEP);
        let different = slots.min(site.count);
        // Visits of all cores.
        let most = different + (slots - different) / share;
        let lines = (most.div_ceil(cores) + 1).next_multiple_of(LIST_STEP);
        Self { slots, lines }
    }

    /// FP32 elements of temporary memory.
    fn scratch(&self, site: &Experts, share: usize, cores: usize, picked_bf16: usize) -> usize {
        let sorted = (self.slots + share) * 8;
        let picked = site.gates.map_or(0, |_| {
            let elems = self.slots * site.outputs;
            if picked_bf16 == 1 {
                elems.div_ceil(2)
            } else {
                elems
            }
        });
        sorted + cores * 18 * self.lines + picked
    }

    /// The tables of the kernel.
    fn tables(&self) -> Option<Vec<(&'static str, Const)>> {
        let mut steps = Vec::with_capacity(self.lines * 8);
        for line in 1..=self.lines {
            let next = i32::try_from(line * PLAN_BYTES).ok()?;
            steps.extend([next, next / 8, next, next, 0, 0, 0, 0]);
        }
        Some(vec![
            ("steps", Const::Words(steps)),
            ("line", numbers(self.slots.max(self.lines))),
        ])
    }
}

/// The numbers from 0 in fp32.
fn numbers(count: usize) -> Const {
    let mut numbers = Vec::with_capacity(count);
    for n in 0..count {
        numbers.push((n as f32).to_bits().cast_signed());
    }
    Const::Words(numbers)
}

/// The first bytes of each expert as unsigned 32-bit words.
fn first_bytes(site: &Experts, format: usize) -> Option<Vec<i32>> {
    let sets = [
        Some((site.first, site.inputs)),
        site.up.map(|set| (set, site.inputs)),
        site.down.map(|set| (set, site.middle)),
    ];
    let mut facts = vec![0; site.count * 8];
    for (e, line) in facts.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        for (i, set) in sets.into_iter().enumerate() {
            let Some((set, width)) = set else { continue };
            let weights = set.stride * width;
            let scale_inputs = if format == 3 {
                NVFP4_SCALE_INPUTS
            } else {
                SCALE_INPUTS
            };
            let scales = weights / scale_inputs;
            let (codes_at, scales_at) = match format {
                0 => (e * weights * 2, 0),
                1 => {
                    let at = e * (weights / 2 + scales);
                    (at, at + weights / 2)
                }
                2 => {
                    let codes = PLANAR_HEADER + e * weights;
                    (codes, PLANAR_HEADER + site.count * weights + e * scales)
                }
                _ => {
                    let half = weights / 2;
                    let codes = PLANAR_HEADER + e * half;
                    (codes, PLANAR_HEADER + site.count * half + e * scales)
                }
            };
            line[2 * i] = u32::try_from(codes_at).ok()?.cast_signed();
            line[2 * i + 1] = u32::try_from(scales_at).ok()?.cast_signed();
        }
    }
    Some(facts)
}

/// Experts of all ranks.
fn all_experts(tree: &Tree, site: &Experts) -> usize {
    let whole = |share: Share| match (share.axis, share.outer_axis) {
        (0, _) => share.whole,
        (_, Some([_, _, whole])) => whole,
        _ => site.count,
    };
    tree.share(site.first.w).map_or(site.count, whole)
}

/// Distribution of max experts hit across ranks.
pub(crate) fn max_rank_dist(all: usize, count: usize, total: usize) -> Vec<(usize, f64)> {
    let total = total.min(all);
    let ranks = all.checked_div(count).unwrap_or(1);
    if ranks <= 1 || count * ranks != all {
        return vec![(total.min(count), 1.0)];
    }
    let m_max = total.min(count);
    let mut dp = vec![vec![0.0f64; m_max + 1]; total + 1];
    dp[0][0] = 1.0;
    let mut w = Vec::with_capacity(m_max + 1);
    for b in 0..ranks {
        let mut next = vec![vec![0.0f64; m_max + 1]; total + 1];
        let n_left = (ranks - b) * count;
        let rem_cap = (ranks - 1 - b) * count;
        for (used, row) in dp.iter().enumerate() {
            if !row.iter().any(|&p| p > 1e-15) {
                continue;
            }
            let rem = total - used;
            let k_lo = rem.saturating_sub(rem_cap);
            let k_hi = rem.min(count);
            let len = k_hi - k_lo + 1;
            w.clear();
            w.resize(len, 0.0);
            let k_mid = (rem * count / n_left).clamp(k_lo, k_hi);
            w[k_mid - k_lo] = 1.0;
            let mut cur = 1.0f64;
            for k in k_mid..k_hi {
                let num = ((count - k) * (rem - k)) as f64;
                let den = ((k + 1) * (n_left + k + 1 - count - rem)) as f64;
                cur *= num / den;
                if cur < 1e-16 {
                    break;
                }
                w[k + 1 - k_lo] = cur;
            }
            cur = 1.0;
            for k in (k_lo..k_mid).rev() {
                let num = ((k + 1) * (n_left + k + 1 - count - rem)) as f64;
                let den = ((count - k) * (rem - k)) as f64;
                cur *= num / den;
                if cur < 1e-16 {
                    break;
                }
                w[k - k_lo] = cur;
            }
            let sum: f64 = w.iter().sum();
            for (mx, &base_p) in row.iter().enumerate() {
                if base_p <= 1e-15 {
                    continue;
                }
                for (idx, &wk) in w.iter().enumerate() {
                    if wk > 0.0 {
                        let k = k_lo + idx;
                        next[used + k][mx.max(k)] += base_p * (wk / sum);
                    }
                }
            }
        }
        dp = next;
    }
    dp[total]
        .iter()
        .enumerate()
        .filter(|(_, p)| **p > 1e-12)
        .map(|(m, &p)| (m, p))
        .collect()
}

/// Expected cycles of `shared.axk` from simulated pass times.
#[derive(Clone)]
struct SharedCost {
    group: usize,
    tail: usize,
    /// `(distinct_experts, probability)` for the slowest rank.
    dist: Vec<(usize, f64)>,
}

impl SharedCost {
    fn sim(base: &AxKernel, passes: usize) -> Option<f64> {
        let k = KeptKernel {
            base: base.clone(),
            kept_out: KeptOut::None,
            skip_tail: 0,
            passes: passes.into(),
            commit_text: None,
        };
        Some(k.load(0)?.trip.float)
    }

    fn cycles(&self, base: &AxKernel) -> Option<f64> {
        let max_d = self.dist.iter().map(|&(d, _)| d).max().unwrap_or(1);
        if self.tail == 0 && max_d <= self.group {
            return Self::sim(base, 1);
        }
        let c1 = Self::sim(base, 1)?;
        let c2 = Self::sim(base, 2)?;
        let bulk = (c2 - c1).max(0.0);
        let tail_c = if self.tail > 0 {
            bulk * (self.tail as f64 / self.group as f64)
        } else {
            0.0
        };
        let setup = (c1 - bulk - tail_c).max(0.0);
        let at = |d: usize| -> f64 {
            if d == 0 {
                return setup;
            }
            if self.tail > 0 {
                let b = d.saturating_sub(self.tail).div_ceil(self.group);
                let has_tail = d > b * self.group;
                setup + b as f64 * bulk + usize::from(has_tail) as f64 * tail_c
            } else {
                setup + d.div_ceil(self.group) as f64 * bulk
            }
        };
        let mut total = 0.0;
        for &(d, p) in &self.dist {
            total += p * at(d);
        }
        Some(total)
    }
}

/// [`KeptKernel`] with optional branch-expected cycle load for draft selection.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.inner.base.name,
    sizes = self.inner.base.sizes.clone(),
    work = self.inner.base.work,
    guess = GUESS * 0.2,
    shape = Shape::grid((1, 1), 1),
    needs = expert_needs(&self.inner),
    accepts = expert_accepts(&self.inner, input, form),
    emits = expert_emits(&self.inner, form),
    emits_at = expert_emits_at(&self.inner, output, form),
    source = expert_source(&self.inner),
    launches = expert_launches(&self.inner, step),
    load = expert_load,
)]
struct ExpertKernel {
    inner: KeptKernel,
    expected: Option<f64>,
}

fn expert_needs(k: &KeptKernel) -> Needs {
    k.needs()
}

fn expert_accepts(k: &KeptKernel, input: usize, form: &dyn Stored) -> bool {
    k.accepts(input, form)
}

fn expert_emits(k: &KeptKernel, form: &dyn Stored) -> bool {
    k.emits(form)
}

fn expert_emits_at(k: &KeptKernel, output: usize, form: &dyn Stored) -> bool {
    k.emits_at(output, form)
}

fn expert_source(k: &KeptKernel) -> Source {
    k.source()
}

fn expert_launches(k: &KeptKernel, step: &Step) -> Vec<Launch> {
    k.launches(step)
}

fn expert_load(k: &ExpertKernel, _: usize) -> Option<Load> {
    let Some(cycles) = k.expected else {
        return k.inner.load(0);
    };
    Some(Load {
        threads: 1,
        group: 1,
        trips: 1.0,
        trip: Ops {
            float: cycles,
            ..Ops::default()
        },
        ..Load::default()
    })
}

/// A kernel for the site.
struct Built {
    text: &'static str,
    /// Rows of one part.
    rows: usize,
    /// Repeats of a segment.
    passes: Passes,
    /// FP32 elements of temporary memory.
    scratch: usize,
    /// Optional branch-expected cost model for `shared.axk`.
    shared_cost: Option<SharedCost>,
}

/// A site and the parameters of all its kernels.
struct Plan<'a> {
    tree: &'a Tree<'a>,
    site: &'a Experts,
    tune: ExpertsTune<'a>,
    params: Vec<(&'static str, usize)>,
    limits: Vec<(&'static str, Const)>,
    facts: Vec<i32>,
    cores: usize,
}

impl Plan<'_> {
    /// Expected distinct experts across all ranks.
    fn total_different(&self, rows: usize) -> usize {
        let (site, all) = (self.site, all_experts(self.tree, self.site));
        let eff = 1.0 + (rows - 1) as f64 * (self.tune.new_picks() as f64 / 100.0);
        let miss = (1.0 - site.picks.min(all) as f64 / all as f64).powf(eff);
        ((all as f64 * (1.0 - miss)).round() as usize).clamp(site.picks.min(all), all)
    }

    /// Expected distinct experts on this rank.
    fn different(&self, rows: usize) -> usize {
        let all = all_experts(self.tree, self.site);
        (self.total_different(rows) * self.site.count).div_ceil(all)
    }

    /// The kernel with the most buffers that fit.
    fn fit(
        &self,
        kernel: &Axk,
        own: &[(&'static str, usize)],
        tables: &[(&'static str, Const)],
        mut joined: usize,
        early: usize,
        load_bytes: usize,
    ) -> Option<&'static str> {
        let tune = &self.tune;
        let undivided = std::ptr::eq(kernel, &VISITS);
        let first_w = if undivided {
            self.site.middle
        } else {
            self.site.middle.div_ceil(STEP).div_ceil(self.cores) * STEP
        };
        let last_w = if self.site.down.is_some() {
            if undivided {
                self.site.outputs
            } else {
                self.site.outputs.div_ceil(STEP).div_ceil(self.cores) * STEP
            }
        } else {
            0
        };
        let max_blocks = first_w.div_ceil(128).max(last_w.div_ceil(128)).max(1);
        joined = joined.min(max_blocks);
        let build = |joined: usize, buffers: usize, program: usize| {
            let mut params = self.params.clone();
            params.extend_from_slice(own);
            params.extend([
                ("load_bytes", load_bytes),
                ("buffers", buffers),
                ("joined", joined),
                ("ahead", tune.ahead()),
                ("early", early.min(buffers.saturating_sub(LEAST_BUFFERS))),
                ("program", program),
            ]);
            kernel.exact_with(self.tree, &params, tables)
        };
        // A gate and its product need their own weights.
        let least = 1 + usize::from(self.site.up.is_some());
        let most = tune.buffers().max(least);
        let fits_with = |joined: usize, buffers: usize, program: usize| -> bool {
            let wide = program.max(PROGRAM_BYTES) + tune.spare();
            build(joined, buffers, wide).is_some()
        };
        let fits = |joined: usize, buffers: usize| -> Option<usize> {
            [0, tune.program()]
                .into_iter()
                .find(|&program| fits_with(joined, buffers, program))
        };
        let finish = |joined: usize, buffers: usize, program: usize| {
            build(joined, buffers, program).or_else(|| {
                fits_with(joined, buffers, tune.program())
                    .then(|| build(joined, buffers, tune.program()))
                    .flatten()
            })
        };
        while joined > 0 {
            let low_min = if joined > 1 { LEAST_BUFFERS } else { least };
            if low_min <= most {
                if fits_with(joined, most, 0)
                    && let Some(text) = finish(joined, most, 0)
                {
                    return Some(text);
                }
                if let Some(best_prog) = fits(joined, low_min) {
                    if best_prog > 0
                        && fits_with(joined, most, best_prog)
                        && let Some(text) = finish(joined, most, best_prog)
                    {
                        return Some(text);
                    }
                    let (mut lo, mut hi) = (low_min, most);
                    while lo + 1 < hi {
                        let mid = (lo + hi) / 2;
                        if fits_with(joined, mid, best_prog) {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    if let Some(text) = finish(joined, lo, best_prog) {
                        return Some(text);
                    }
                }
            }
            joined /= 2;
        }
        build(1, least, tune.program())
    }

    fn tables(&self, own: Vec<(&'static str, Const)>) -> Vec<(&'static str, Const)> {
        let mut tables = vec![("expert_facts", Const::Words(self.facts.clone()))];
        tables.extend(own);
        tables.extend_from_slice(&self.limits);
        tables
    }

    /// Each pick loads its expert.
    fn each_pick(&self, load_bytes: usize) -> Option<Built> {
        let site = self.site;
        let text = self.fit(
            &PICKS,
            &[("rows", 1)],
            &self.tables(Vec::new()),
            self.tune.joined(),
            self.tune.early(),
            load_bytes,
        )?;
        let between = site
            .down
            .map_or(0, |_| site.rows * site.picks * site.middle);
        Some(Built {
            text,
            rows: 1,
            passes: 1.into(),
            scratch: between.div_ceil(2),
            shared_cost: None,
        })
    }

    /// Builds one shared variant with or without tail.
    fn shared_one(
        &self,
        load_bytes: usize,
        group: usize,
        tail: usize,
        dist: &[(usize, f64)],
    ) -> Option<Built> {
        let site = self.site;
        let slots = (site.rows * site.picks).next_multiple_of(LIST_STEP);
        let different = self.different(site.rows);
        let visits = (site.rows * site.picks).min(site.count);
        let lines = ((visits.div_ceil(group) + 1) * group).next_multiple_of(LIST_STEP);
        let inner = site.down.map_or(0, |_| site.middle);
        let mut steps = Vec::new();
        for line in 0..=lines {
            let next = [
                (line + group).min(lines) * PLAN_BYTES,
                (line + 2).min(lines) * PLAN_BYTES,
                line * site.rows * inner * 2,
                (line + 1).min(lines) * PLAN_BYTES,
            ];
            for bytes in next {
                steps.push(i32::try_from(bytes).ok()?);
            }
            steps.extend([0; 4]);
        }
        let mut own = vec![
            ("steps", Const::Words(steps)),
            ("line", numbers(slots.max(lines))),
        ];
        if tail == 1 {
            own.push(("group_size", Const::Value(group as f32)));
        }
        let ranged = usize::from(site.first.from.is_some());
        let sizes = [
            ("rows", site.rows),
            ("group", group),
            ("tail", tail),
            ("ranged", ranged),
        ];
        let tail_n = if tail == 1 {
            if group >= 4 {
                2
            } else {
                usize::from(group == 2)
            }
        } else {
            0
        };
        let (passes, early) = if tail == 1 {
            (
                different.saturating_sub(tail_n).div_ceil(group).max(1),
                self.tune.early() * usize::from(visits > 1),
            )
        } else {
            let p = different.div_ceil(group);
            (p, self.tune.early() * usize::from(p > 1))
        };
        let text = self.fit(
            &SHARED,
            &sizes,
            &self.tables(own),
            self.tune.joined(),
            early,
            load_bytes,
        )?;
        let shared_cost = (tail == 1 || ranged == 1).then(|| SharedCost {
            group,
            tail: tail_n,
            dist: dist.to_vec(),
        });
        Some(Built {
            text,
            rows: site.rows,
            passes: passes.into(),
            scratch: 16 * self.cores * lines + lines * site.rows * inner / 2,
            shared_cost,
        })
    }

    /// All cores calculate each expert for all rows.
    fn shared(&self, load_bytes: usize) -> Vec<Built> {
        let site = self.site;
        if site.gates.is_none() || site.own_inputs {
            return Vec::new();
        }
        let slots = (site.rows * site.picks).next_multiple_of(LIST_STEP);
        let band = 32usize.min(slots.div_ceil(32) * 8);
        // Pairwise comparison buffers and input rows must fit in OCM.
        if 32 * band * slots + 2 * site.rows * site.inputs > CORE_OCM_BYTES {
            return Vec::new();
        }
        let all = all_experts(self.tree, site);
        let total = self.total_different(site.rows);
        let dist = max_rank_dist(all, site.count, total);
        let exp_m = dist.iter().map(|&(m, p)| m as f64 * p).sum::<f64>().ceil() as usize;
        let target_d = self.different(site.rows).max(exp_m).min(site.count);
        let root = target_d.isqrt();
        let wanted = self
            .tune
            .group()
            .min(root + usize::from(root * root < target_d))
            .max(1);
        let mut out = Vec::new();
        let mode = self.tune.shared_tail();
        let ranged = site.first.from.is_some();
        if mode != 1 {
            out.extend(self.shared_one(load_bytes, wanted, 0, &dist));
            let smaller = if wanted >= 6 {
                Some(wanted - 2)
            } else if wanted >= 3 {
                Some(wanted - 1)
            } else {
                None
            };
            if let Some(g) = smaller {
                out.extend(self.shared_one(load_bytes, g, 0, &dist));
            }
        }
        if mode != 0 && wanted >= 2 {
            let bulk = if wanted >= 4 { 4 } else { 2 };
            if ranged || !target_d.is_multiple_of(bulk) {
                out.extend(self.shared_one(load_bytes, bulk, 1, &dist));
            }
        }
        out
    }

    /// Builds one `visits.axk` variant.
    fn visits_one(
        &self,
        picked_bf16: usize,
        joined: usize,
        early_on: bool,
        pack: usize,
        load_bytes: usize,
    ) -> Option<Built> {
        let (site, cores) = (self.site, self.cores);
        let all = all_experts(self.tree, site);
        let ranged = usize::from(site.first.from.is_some());
        let mut rows = self.tune.rows().min(site.rows);
        while rows > 0 {
            let wanted = self.tune.share() * (rows * site.picks).div_ceil(all);
            let mut share = wanted.next_multiple_of(LIST_STEP);
            while share >= LIST_STEP {
                let part = Visits::new(site, rows, share, cores);
                if let Some(own) = part.tables() {
                    let tables = self.tables(own);
                    let sizes = [
                        ("rows", rows),
                        ("share", share),
                        ("ranged", ranged),
                        ("picked_bf16", picked_bf16),
                        ("pack", pack),
                    ];
                    let passes = self.different(rows).div_ceil(cores);
                    let early = if early_on {
                        self.tune.visit_early() * usize::from(passes > 1 || site.down.is_some())
                    } else {
                        0
                    };
                    if let Some(text) =
                        self.fit(&VISITS, &sizes, &tables, joined, early, load_bytes)
                    {
                        let passes = if ranged == 1 {
                            let dist = max_rank_dist(all, site.count, self.total_different(rows));
                            let mean: f64 = dist
                                .iter()
                                .map(|&(d, p)| p * d.div_ceil(cores) as f64)
                                .sum();
                            Passes(vec![vec![mean]])
                        } else {
                            passes.into()
                        };
                        return Some(Built {
                            text,
                            rows,
                            passes,
                            scratch: part.scratch(site, share, cores, picked_bf16),
                            shared_cost: None,
                        });
                    }
                }
                if share == LIST_STEP {
                    break;
                }
                share = (share / 2).next_multiple_of(LIST_STEP);
            }
            rows /= 2;
        }
        None
    }

    /// One core calculates each expert for its picks.
    fn visits(&self, picked_bf16: usize, load_bytes: usize) -> Vec<Built> {
        let visit_bytes = load_bytes.min(self.tune.visit_load_bytes());
        let mut out = Vec::new();
        out.extend(self.visits_one(picked_bf16, self.tune.visit_joined(), true, 1, visit_bytes));
        let rem = self.site.middle % 128;
        let has_pack = self.site.up.is_some() && rem > 0 && rem <= 64;
        if (self.tune.buffers() >= LEAST_BUFFERS || has_pack)
            && (self.tune.visit_joined() > 1 || self.tune.visit_early() > 0 || has_pack)
        {
            out.extend(self.visits_one(picked_bf16, 1, false, 0, load_bytes));
        }
        out
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.lanes != 16 {
        return None;
    }
    let site = Experts::find(tree, at)?;
    let node = tree.node(at);
    let sets = site.sets();
    let format = format(tree, &sets)?;
    let picked = site.rows * site.picks;
    if picked == 0 || tree.node(site.ids).form.name() != "u32" {
        return None;
    }
    // Kernels use 1 or 4 cores. Each needs a product.
    let cores = if site.middle.min(site.outputs) < 4 * STEP {
        1
    } else {
        4
    };
    let fp32 = |t: T| is_bf16(tree.node(t).form).map(|narrow| usize::from(!narrow));
    let fp32_results = fp32(at)?;
    let last = if site.gates.is_some() {
        node.args[0]
    } else {
        at
    };
    let picked_bf16 = usize::from(site.gates.is_some() && is_bf16(tree.node(last).form)?);
    let mut params = vec![
        ("n_cores", cores),
        ("batch", site.rows),
        ("picks", site.picks),
        ("experts", site.count),
        ("inputs", site.inputs),
        ("outputs", site.outputs),
        ("format", format),
        ("own_inputs", usize::from(site.own_inputs)),
        ("fp32_inputs", fp32(site.x)?),
        ("fp32_results", fp32_results),
        ("first_rows", site.first.stride),
        ("first_at", site.first.offset),
    ];
    let mut reads = vec![site.x, site.ids];
    reads.extend(sets.iter().map(|(set, ..)| set.w));
    if let Some(up) = site.up {
        params.extend([("gated", 1), ("up_rows", up.stride), ("up_at", up.offset)]);
    }
    let mut limits = Vec::new();
    if let Some(clamp) = site.clamp {
        params.push(("clamped", 1));
        limits.extend([
            ("gate_top", Const::Value(clamp.gate_top)),
            ("up_low", Const::Value(clamp.up[0])),
            ("up_high", Const::Value(clamp.up[1])),
        ]);
    }
    if let Some(from) = site.first.from {
        limits.extend([
            ("first_id", Const::Value(from as f32)),
            ("expert_count", Const::Value(site.count as f32)),
            ("last_expert", Const::Value((site.count - 1) as f32)),
        ]);
    }
    if let Some(down) = site.down {
        params.extend([("inner", site.middle), ("down_rows", down.stride)]);
        params.push(("down_at", down.offset));
    }
    if let Some(gates) = site.gates {
        params.extend([("mixed", 1), ("fp32_gates", fp32(gates)?)]);
        reads.push(gates);
    }
    let tune = ExpertsTune::at(&tree.knobs, plan_target(tree, site.rows));
    let load_bytes = match format {
        0 => tune.plain_bytes(),
        1 => tune.mxfp4_bytes(),
        _ => tune.load_bytes(),
    };
    let weights: usize = sets.iter().map(|(_, k, n)| k * n).sum();
    let plan = Plan {
        tree,
        site: &site,
        tune,
        params,
        limits,
        facts: first_bytes(&site, format)?,
        cores,
    };
    // The other kernels can skip the matrices of other ranks.
    let alone = site.rows == 1 && site.first.from.is_none();
    let mut built = Vec::new();
    if alone {
        built.extend(plan.each_pick(load_bytes));
    }
    if built.is_empty() {
        built.extend(plan.shared(load_bytes));
        built.extend(plan.visits(picked_bf16, load_bytes));
    }
    let mut drafts = Vec::new();
    for (choice, built) in built.into_iter().enumerate() {
        let Built {
            text,
            rows,
            passes,
            scratch,
            shared_cost,
        } = built;
        let mut writes = vec![node.form];
        if scratch > 0 {
            writes.push(F32_FORM);
        }
        let base = AxKernel {
            name: "ax8860_experts",
            text,
            sizes: vec![
                site.rows,
                site.picks,
                site.inputs,
                site.middle,
                site.outputs,
                rows,
            ],
            work: picked * weights,
            reads: reads.iter().map(|&t| tree.node(t).form).collect(),
            writes,
        };
        let expected = shared_cost.and_then(|c| c.cycles(&base));
        let inner = KeptKernel {
            base,
            kept_out: KeptOut::None,
            skip_tail: 0,
            passes,
            commit_text: None,
        };
        let draft = Draft::new(
            ExpertKernel { inner, expected },
            reads.clone(),
            tree.elements(at),
        );
        drafts.push(draft.scratch(scratch).choice(choice));
    }
    (!drafts.is_empty()).then_some(drafts)
}

tessera_lower::rule!("ax8860_experts", propose, lacks = LACKS);
