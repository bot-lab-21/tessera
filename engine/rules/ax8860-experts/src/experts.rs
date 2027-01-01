//! Picked products of bf16 or planar quantized experts.

use crate::site::{Experts, Set};
use tessera_ax8860_axk::{AxKernel, Axk, Const, IDS_AXK, INT_MATH_AXK, LACKS, is_bf16};
use tessera_lower::form::F32_FORM;
use tessera_lower::{Draft, Load, Ops, T, Tree, plan_target};

const PRODUCT: (&str, &str) = ("product.axk", include_str!("product.axk"));
/// Loads an expert for each pick.
static PICKS: Axk = Axk::including(include_str!("experts.axk"), &[PRODUCT]);
/// Loads each expert one time for all its picks.
static VISITS: Axk = Axk::including(
    include_str!("visits.axk"),
    &[
        PRODUCT,
        ("ids.axk", IDS_AXK),
        ("int_math.axk", INT_MATH_AXK),
    ],
);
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
/// Outputs of one product: 16 for each of 8 picks.
const JOB_OUTPUTS: usize = 128;
/// Bytes of one OCM line.
const LINE_BYTES: usize = 128;
/// A list of rows has a multiple of this.
const LIST_STEP: usize = 8;
/// Bytes of one line of a plan.
const PLAN_BYTES: usize = 32;

tessera_lower::knob_table! {
    kernel "ax8860_experts" as ExpertsTune;
    // Weight tensors in OCM, if it has space.
    buffers = 8, knob 1..=1024;
    // Picks of one visit, in mean picks of an expert.
    share = 2, knob 1..=1024;
    // Rows that share their experts, if OCM has space.
    rows = 256, knob 1..=65536;
    // Groups of 8 picks with own buffers.
    turns = 1, knob 1..=1024;
    // OCM for a program that needs more than the default.
    program = 1_048_576, knob 1..=7_259_136;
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
    /// Visits of all cores.
    most: usize,
    /// Lines in the plan of one core.
    lines: usize,
}

impl Visits {
    fn new(site: &Experts, rows: usize, share: usize, cores: usize) -> Self {
        let slots = (rows * site.picks).next_multiple_of(LIST_STEP);
        let different = slots.min(site.count);
        let most = different + (slots - different) / share;
        let lines = (most.div_ceil(cores) + 1).next_multiple_of(LIST_STEP);
        Self { slots, most, lines }
    }

    /// FP32 elements of temporary memory.
    fn scratch(&self, site: &Experts, share: usize, cores: usize) -> usize {
        let sorted = (self.slots + share) * 8;
        let picked = site.gates.map_or(0, |_| self.slots * site.outputs);
        cores * (sorted + 17 * self.lines) + picked
    }

    /// The tables of the kernel.
    fn tables(&self, facts: Vec<i32>) -> Option<Vec<(&'static str, Const)>> {
        let mut steps = Vec::with_capacity(self.lines * 8);
        for line in 1..=self.lines {
            let next = i32::try_from(line * PLAN_BYTES).ok()?;
            steps.extend([next, next / 8, next, next, 0, 0, 0, 0]);
        }
        let mut numbers = Vec::new();
        for n in 0..self.slots.max(self.lines) {
            numbers.push((n as f32).to_bits().cast_signed());
        }
        Some(vec![
            ("expert_facts", Const::Words(facts)),
            ("steps", Const::Words(steps)),
            ("line", Const::Words(numbers)),
        ])
    }
}

/// The first bytes of each expert as s32.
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
            line[2 * i] = i32::try_from(codes_at).ok()?;
            line[2 * i + 1] = i32::try_from(scales_at).ok()?;
        }
    }
    Some(facts)
}

/// The kernel, its rows, its visits and its temporary elements.
fn visit(
    tree: &Tree,
    site: &Experts,
    params: &[(&'static str, usize)],
    (format, cores): (usize, usize),
) -> Option<(&'static str, usize, usize, usize)> {
    // One row of bf16 is faster without the sort.
    if format == 0 && site.rows == 1 {
        return None;
    }
    let facts = first_bytes(site, format)?;
    let tune = ExpertsTune::at(&tree.knobs, plan_target(tree, site.rows));
    let mut rows = tune.rows().min(site.rows);
    while rows > 0 {
        let wanted = tune.share() * (rows * site.picks).div_ceil(site.count);
        let share = wanted.next_multiple_of(LIST_STEP);
        let part = Visits::new(site, rows, share, cores);
        let tables = part.tables(facts.clone())?;
        for buffers in (1..=tune.buffers()).rev() {
            for program in [0, tune.program()] {
                let mut params = params.to_vec();
                params.extend([
                    ("rows", rows),
                    ("share", share),
                    ("buffers", buffers),
                    ("program", program),
                ]);
                if let Some(text) = VISITS.exact_with(tree, &params, &tables) {
                    let visits = part.most * site.rows.div_ceil(rows);
                    return Some((text, rows, visits, part.scratch(site, share, cores)));
                }
            }
        }
        rows /= 2;
    }
    None
}

/// The kernel without shared experts, and its rows.
fn each_pick(
    tree: &Tree,
    site: &Experts,
    params: &[(&'static str, usize)],
) -> Option<(&'static str, usize)> {
    let tune = ExpertsTune::at(&tree.knobs, plan_target(tree, site.rows));
    let halves = std::iter::successors(Some(tune.buffers()), |n| (*n > 1).then_some(n / 2));
    halves.into_iter().find_map(|buffers| {
        let mut params = params.to_vec();
        params.extend([("turns", tune.turns()), ("buffers", buffers)]);
        // One row has the same segments, but compiles faster.
        let mut one = params.clone();
        one.retain(|(name, _)| *name != "batch");
        one.push(("batch", 1));
        let small = PICKS.largest(tree, &one, "rows", 1);
        let built = small.and_then(|_| PICKS.largest(tree, &params, "rows", site.rows));
        built.or_else(|| {
            params.push(("program", tune.program()));
            PICKS.largest(tree, &params, "rows", 1)
        })
    })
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
    if let Some(down) = site.down {
        params.extend([("inner", site.middle), ("down_rows", down.stride)]);
        params.push(("down_at", down.offset));
    }
    if let Some(gates) = site.gates {
        params.extend([("mixed", 1), ("fp32_gates", fp32(gates)?)]);
        reads.push(gates);
    }
    let weights: usize = sets.iter().map(|(_, k, n)| k * n).sum();
    let between = site.down.map_or(0, |_| (picked * site.middle).div_ceil(2));
    let (text, rows, loaded, scratch) = match visit(tree, &site, &params, (format, cores)) {
        Some(built) => built,
        None => {
            let (text, rows) = each_pick(tree, &site, &params)?;
            (text, rows, picked, between)
        }
    };

    let mut bytes = Vec::with_capacity(reads.len());
    for &t in &reads {
        let node = tree.node(t);
        let used = sets.iter().find(|(set, ..)| set.w == t);
        let elements = used.map_or(tree.elements(t), |(_, k, n)| loaded * k * n);
        bytes.push(node.form.bytes(elements) as f64);
    }
    // 16 results of each of 8 picks are used.
    let products = (picked * weights).div_ceil(JOB_OUTPUTS);
    let load = Load {
        group_bytes: 0.0,
        flight: (2 * LINE_BYTES) as f64,
        reads: bytes,
        trip: Ops {
            bf16_flops: (2 * JOB_OUTPUTS) as f64,
            loads: (2 * JOB_OUTPUTS) as f64 / LINE_BYTES as f64,
            width: LINE_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: products.div_ceil(cores) as f64,
        group: 1,
        threads: cores,
        written: node.form.bytes(tree.elements(at)) as f64,
    };
    let mut writes = vec![node.form];
    if scratch > 0 {
        writes.push(F32_FORM);
    }
    let kernel = AxKernel {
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
        load,
    };
    let draft = Draft::new(kernel, reads, tree.elements(at)).scratch(scratch);
    Some(vec![draft])
}

tessera_lower::rule!("ax8860_experts", propose, lacks = LACKS);
