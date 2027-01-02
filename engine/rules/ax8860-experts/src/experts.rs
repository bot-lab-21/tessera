//! Picked products of bf16 or planar quantized experts.

use crate::site::{Experts, Set};
use tessera_ax8860_axk::{
    AxKernel, Axk, Const, IDS_AXK, INT_MATH_AXK, KeptKernel, KeptOut, LACKS, is_bf16,
};
use tessera_lower::form::F32_FORM;
use tessera_lower::{Draft, Share, T, Tree, plan_target};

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

tessera_lower::knob_table! {
    kernel "ax8860_experts" as ExpertsTune;
    // Weight tensors in OCM, if it has space.
    buffers = 8, knob 1..=1024;
    // Products with one load, if OCM has space.
    joined = 4, knob 1..=1024;
    // The same for kernels with one core per expert.
    visit_joined = 1, knob 1..=1024;
    // Most bytes of one load with more than one product.
    load_bytes = 786_432, knob 1..=7_259_136;
    // The same for MXFP4.
    mxfp4_bytes = 524_288, knob 1..=7_259_136;
    // The same for bf16.
    plain_bytes = 262_144, knob 1..=7_259_136;
    // Products that can wait for their weights.
    ahead = 8, knob 1..=1024;
    // Loads that start one segment before their products.
    early = 2, knob 0..=1024;
    // Most experts of one segment.
    group = 8, knob 1..=1024;
    // Percent of later picks with a new expert.
    new_picks = 40, knob 0..=100;
    // Picks of one visit, in mean picks of an expert.
    share = 2, knob 1..=1024;
    // Rows that share their experts, if OCM has space.
    rows = 256, knob 1..=65536;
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
    fn scratch(&self, site: &Experts, share: usize, cores: usize) -> usize {
        let sorted = (self.slots + share) * 8;
        let picked = site.gates.map_or(0, |_| self.slots * site.outputs);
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

/// A kernel for the site.
struct Built {
    text: &'static str,
    /// Rows of one part.
    rows: usize,
    /// Repeats of a segment.
    passes: usize,
    /// FP32 elements of temporary memory.
    scratch: usize,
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
    /// The expected number of different experts on this rank.
    fn different(&self, rows: usize) -> usize {
        let (site, all) = (self.site, all_experts(self.tree, self.site));
        let others = (rows - 1) * site.picks * self.tune.new_picks();
        let most = (site.picks + others.div_ceil(100)).min(all);
        (most * site.count).div_ceil(all)
    }

    /// The kernel with the most buffers that fit.
    fn fit(
        &self,
        kernel: &Axk,
        own: &[(&'static str, usize)],
        tables: &[(&'static str, Const)],
        mut joined: usize,
        early: usize,
    ) -> Option<&'static str> {
        let tune = &self.tune;
        let build = |joined: usize, buffers: usize, program: usize| {
            let mut params = self.params.clone();
            params.extend_from_slice(own);
            params.extend([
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
        let small = build(1, least, tune.program())?;
        let most = tune.buffers().max(least);
        while joined > 0 {
            let least = if joined > 1 { LEAST_BUFFERS } else { least };
            for buffers in (least..=most).rev() {
                for program in [0, tune.program()] {
                    let text = build(joined, buffers, program);
                    let wide = program.max(PROGRAM_BYTES) + tune.spare();
                    if text.is_some() && build(joined, buffers, wide).is_some() {
                        return text;
                    }
                }
            }
            joined /= 2;
        }
        Some(small)
    }

    fn tables(&self, own: Vec<(&'static str, Const)>) -> Vec<(&'static str, Const)> {
        let mut tables = vec![("expert_facts", Const::Words(self.facts.clone()))];
        tables.extend(own);
        tables.extend_from_slice(&self.limits);
        tables
    }

    /// Each pick loads its expert.
    fn each_pick(&self) -> Option<Built> {
        let site = self.site;
        let text = self.fit(
            &PICKS,
            &[("rows", 1)],
            &self.tables(Vec::new()),
            self.tune.joined(),
            self.tune.early(),
        )?;
        let between = site
            .down
            .map_or(0, |_| site.rows * site.picks * site.middle);
        Some(Built {
            text,
            rows: 1,
            passes: 1,
            scratch: between.div_ceil(2),
        })
    }

    /// All cores calculate each expert for all rows.
    fn shared(&self) -> Option<Built> {
        let site = self.site;
        if site.gates.is_none() || site.own_inputs {
            return None;
        }
        let different = self.different(site.rows);
        // The last group can have visits without picks.
        let root = different.isqrt();
        let group = self
            .tune
            .group()
            .min(root + usize::from(root * root < different));
        let visits = (site.rows * site.picks).min(site.count);
        let lines = ((visits.div_ceil(group) + 1) * group).next_multiple_of(LIST_STEP);
        let slots = (site.rows * site.picks).next_multiple_of(LIST_STEP);
        let inner = site.down.map_or(0, |_| site.middle);
        let mut steps = Vec::new();
        for step in 0..=lines / group {
            let line = step * group;
            let next = [
                (line + group) * PLAN_BYTES,
                (step + 1) * PLAN_BYTES,
                line * site.rows * inner * 2,
            ];
            for bytes in next {
                steps.push(i32::try_from(bytes).ok()?);
            }
            steps.extend([0; 5]);
        }
        let own = vec![
            ("steps", Const::Words(steps)),
            ("line", numbers(slots.max(lines))),
        ];
        let ranged = usize::from(site.first.from.is_some());
        let sizes = [("rows", site.rows), ("group", group), ("ranged", ranged)];
        let passes = different.div_ceil(group);
        // The last pass has no next loads.
        let early = self.tune.early() * usize::from(passes > 1);
        let text = self.fit(
            &SHARED,
            &sizes,
            &self.tables(own),
            self.tune.joined(),
            early,
        )?;
        Some(Built {
            text,
            rows: site.rows,
            passes,
            scratch: 16 * self.cores * lines + lines * site.rows * inner / 2,
        })
    }

    /// One core calculates each expert for its picks.
    fn visits(&self) -> Option<Built> {
        let (site, cores) = (self.site, self.cores);
        let all = all_experts(self.tree, site);
        let ranged = usize::from(site.first.from.is_some());
        let mut rows = self.tune.rows().min(site.rows);
        while rows > 0 {
            let wanted = self.tune.share() * (rows * site.picks).div_ceil(all);
            let share = wanted.next_multiple_of(LIST_STEP);
            let part = Visits::new(site, rows, share, cores);
            let tables = self.tables(part.tables()?);
            let sizes = [("rows", rows), ("share", share), ("ranged", ranged)];
            if let Some(text) = self.fit(&VISITS, &sizes, &tables, self.tune.visit_joined(), 0) {
                return Some(Built {
                    text,
                    rows,
                    passes: self.different(rows).div_ceil(cores),
                    scratch: part.scratch(site, share, cores),
                });
            }
            rows /= 2;
        }
        None
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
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
        ("fp32_results", fp32(at)?),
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
    params.push(("load_bytes", load_bytes));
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
        built.extend(plan.each_pick());
    }
    if built.is_empty() {
        built.extend(plan.shared());
        built.extend(plan.visits());
    }
    let mut drafts = Vec::new();
    for (choice, built) in built.into_iter().enumerate() {
        let Built {
            text,
            rows,
            passes,
            scratch,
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
        let kernel = KeptKernel {
            base,
            kept_out: KeptOut::None,
            skip_tail: 0,
            passes: passes.into(),
            commit_text: None,
        };
        let draft = Draft::new(kernel, reads.clone(), tree.elements(at));
        drafts.push(draft.scratch(scratch).choice(choice));
    }
    (!drafts.is_empty()).then_some(drafts)
}

tessera_lower::rule!("ax8860_experts", propose, lacks = LACKS);
