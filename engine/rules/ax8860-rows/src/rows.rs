//! Elementwise maps and RMS norms, with one general row kernel.

use crate::program::{Program, SUM};
use tessera_ax8860_axk::{AxKernel, Axk, LACKS, is_bf16};
use tessera_graph::Stage as Row;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::{Chain, Stage};
use tessera_lower::{Draft, T, Tree, plan_target};

static KERNEL: Axk = Axk::new(include_str!("rows.axk"));
/// Bytes that a unit reads in one cycle.
const BEAT_BYTES: usize = 32;
/// TENG units of a core.
const UNITS: usize = 4;
/// Elements of a row that a sum can read.
const NORM_STEP: usize = 16;

/// -2^126. Its exponential is 0 next to a logit.
const LOWEST: f32 = -8.507_059e37;

tessera_lower::knob_table! {
    kernel "ax8860_rows" as RowsTune;
    // Rows of one job. A sum takes 8 or fewer.
    group = 8, knob 1..=8;
    // Groups with inputs in OCM.
    ahead = 8, knob 4..=1024;
    // Groups between a job and the store of its rows.
    lag = 12, knob 0..=1024;
    // Few or wide rows are split if possible.
    split_min = 1024, knob 16..=1_048_576;
    split_max = 8192, knob 16..=1_048_576;
    // Cycles that pay for the launch of 4 cores.
    core_cycles = 16_000, knob 0..=u32::MAX as u64;
}

/// How an operand repeats. The kernel uses these numbers.
#[derive(Clone, Copy)]
enum Span {
    Whole,
    Row,
    One,
}

/// Divides each row by a value of that row.
#[derive(Clone, Copy)]
enum Norm {
    /// The last input can have gains.
    Rms {
        eps: f32,
        weighted: bool,
    },
    Softmax,
    L2Clip {
        threshold: f32,
        eps: f32,
    },
}

impl Norm {
    fn name(self) -> &'static str {
        match self {
            Self::Rms { .. } => "ax8860_rms_norm",
            Self::Softmax => "ax8860_softmax",
            Self::L2Clip { .. } => "ax8860_l2_clip",
        }
    }

    /// Jobs for each group.
    fn jobs(self) -> usize {
        match self {
            Self::Rms { .. } | Self::L2Clip { .. } => 3,
            Self::Softmax => 5,
        }
    }

    /// The kernel's code, and its two constants.
    fn params(self, width: usize) -> (usize, [f32; 2]) {
        match self {
            Self::Rms { eps, weighted } => (1 + usize::from(weighted), [1.0 / width as f32, eps]),
            Self::Softmax => (3, [std::f32::consts::LOG2_E, LOWEST]),
            Self::L2Clip { threshold, eps } => (4, [threshold, eps]),
        }
    }
}

/// A row kernel at one site.
struct Site<'a, 'g> {
    tree: &'a Tree<'g>,
    rows: usize,
    width: usize,
    inputs: Vec<(T, Span)>,
    out: &'static dyn Stored,
    sum: Option<&'static dyn Stored>,
    norm: Option<Norm>,
}

impl Site<'_, '_> {
    fn draft(self, program: &Program) -> Option<Draft> {
        let tune = RowsTune::at(&self.tree.knobs, plan_target(self.tree, self.rows));
        let (rows, width) = (self.rows, self.width);
        let mut shapes = 0;
        let (mut reads, mut forms, mut read_bytes) = (Vec::new(), Vec::new(), Vec::new());
        for (i, &(t, span)) in self.inputs.iter().enumerate() {
            let form = self.tree.node(t).form;
            shapes |= (usize::from(is_bf16(form)?) + 2 * span as usize) << (3 * i);
            reads.push(t);
            forms.push(form);
            read_bytes.push(form.bytes(self.tree.elements(t)) as f64);
        }
        let jobs = program.len() + self.norm.map_or(0, Norm::jobs);
        let is_wide = |form| is_bf16(form).map(|narrow| usize::from(!narrow));
        let has_constants = self.norm.is_some() || program.has_constants();
        let mut params = program.params()?;
        params.extend([
            ("constants", usize::from(has_constants)),
            ("rows", rows),
            ("width", width),
            ("shapes", shapes),
            ("fp32_results", is_wide(self.out)?),
            ("lag", tune.lag()),
        ]);
        let mut writes = vec![self.out];
        let len = rows * width;
        let mut written = self.out.bytes(len);
        if let Some(form) = self.sum {
            params.push(("saves", 1 + is_wide(form)?));
            writes.push(form);
            written += form.bytes(len);
        }
        if let Some(norm) = self.norm {
            let (code, constants) = norm.params(width);
            let [k14, k15] = constants.map(|k| k.to_bits() as usize);
            params.extend([
                ("norm", code),
                ("summed", program.value),
                ("k14", k14),
                ("k15", k15),
            ]);
        }
        // A core also has 2 units for transfers.
        let beats = (len * size_of::<f32>()).div_ceil(BEAT_BYTES) * jobs;
        let moved = read_bytes.iter().sum::<f64>() as usize + written;
        let cycles = (beats / UNITS).max(moved / (2 * BEAT_BYTES));
        let cores = match rows >= 4 && cycles >= tune.core_cycles() {
            true => 4,
            false => 1,
        };
        params.push(("n_cores", cores));
        // Smaller jobs, then fewer of them, need less OCM.
        let most = rows.div_ceil(cores);
        let mut group = most.div_ceil(UNITS).min(tune.group());
        let (mut ahead, mut units) = (tune.ahead(), UNITS);
        let fixed = params.len();
        let text = loop {
            params.extend([("group", group), ("ahead", ahead), ("units", units)]);
            if let Some((text, _)) = KERNEL.largest(self.tree, &params, "tile", most) {
                break text;
            }
            params.truncate(fixed);
            if group > 1 {
                group /= 2;
            } else if ahead > 1 {
                ahead /= 2;
                units = units.min(ahead);
            } else {
                return None;
            }
        };
        let kernel = AxKernel {
            name: self.norm.map_or("ax8860_map", Norm::name),
            text,
            sizes: vec![rows, width, jobs, shapes, written],
            work: len * jobs,
            reads: forms,
            writes,
        };
        Some(Draft::new(kernel, reads, len))
    }
}

/// The inputs of a chain, and how each one repeats.
fn chain_inputs(chain: &Chain, width: usize) -> Option<Vec<(T, Span)>> {
    let mut inputs = vec![(chain.reads[0], Span::Whole)];
    for (&t, span) in chain.reads[1..].iter().zip(&chain.spans) {
        let span = match *span {
            None => Span::Whole,
            Some(1) => Span::One,
            Some(n) if n == width => Span::Row,
            Some(_) => return None,
        };
        inputs.push((t, span));
    }
    Some(inputs)
}

fn propose_map(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let chain: Chain = tree.site(at)?;
    let tune = RowsTune::at(&tree.knobs, plan_target(tree, 1));
    let repeated = chain.spans.iter().flatten().find(|&&n| n > 1);
    let mut width = match repeated {
        Some(&n) => n,
        None => *tree.node(at).shape.last()?,
    };
    let mut rows = chain.len.checked_div(width)?;
    // Without a repeated row, the split into rows is free.
    if repeated.is_none() {
        let few = UNITS * tune.group();
        let is_long =
            |rows, width| (rows < few && width > tune.split_min()) || width > tune.split_max();
        while width.is_multiple_of(2 * NORM_STEP) && is_long(rows, width) {
            (rows, width) = (2 * rows, width / 2);
        }
    }
    let inputs = chain_inputs(&chain, width)?;
    let mut program = Program::new(inputs.len());
    program.stages(&chain.stages, is_bf16(tree.node(chain.reads[0]).form)?)?;
    let out = tree.node(at).form;
    program.finish(is_bf16(out)?);
    let site = Site {
        tree,
        rows,
        width,
        inputs,
        out,
        sum: None,
        norm: None,
    };
    Some(vec![site.draft(&program)?])
}

fn propose_rms(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: Stage = tree.site(at)?;
    let (eps, weighted) = site.rms()?;
    let width = site.width;
    if width == 0 || !width.is_multiple_of(NORM_STEP) {
        return None;
    }
    let gains = match site.operand {
        Some((t, n)) if n == width => Some((t, Span::Row)),
        Some(_) => return None,
        None => None,
    };
    norm_drafts(tree, at, &site, Norm::Rms { eps, weighted }, gains)
}

fn propose_softmax(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: Stage = tree.site(at)?;
    if site.stage != Row::Softmax || site.width == 0 {
        return None;
    }
    norm_drafts(tree, at, &site, Norm::Softmax, None)
}

fn propose_l2_clip(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: Stage = tree.site(at)?;
    let Row::L2Clip { threshold, eps } = site.stage else {
        return None;
    };
    if site.width == 0 || !threshold.is_finite() || !eps.is_finite() || eps < 0.0 {
        return None;
    }
    norm_drafts(tree, at, &site, Norm::L2Clip { threshold, eps }, None)
}

/// The norm alone, then with the stages before it.
fn norm_drafts(
    tree: &Tree,
    at: T,
    site: &Stage,
    norm: Norm,
    gains: Option<(T, Span)>,
) -> Option<Vec<Draft>> {
    let (width, len) = (site.width, site.len);
    let new_program = |inputs| {
        let mut program = Program::new(inputs + usize::from(gains.is_some()));
        if matches!(norm, Norm::Softmax) {
            program.use_exp2();
        } else if matches!(norm, Norm::L2Clip { .. }) && !width.is_multiple_of(NORM_STEP) {
            program.reserve_temp();
        }
        program
    };
    let make = |inputs: Vec<(T, Span)>, program: &Program, sum| {
        Site {
            tree,
            rows: len / width,
            width,
            inputs: inputs.into_iter().chain(gains).collect(),
            out: tree.node(at).form,
            sum,
            norm: Some(norm),
        }
        .draft(program)
    };
    let mut drafts = Vec::new();
    let mut plain = new_program(1);
    if is_bf16(tree.node(site.x).form)? {
        plain.widen();
    }
    drafts.extend(make(vec![(site.x, Span::Whole)], &plain, None));
    // One launch can also run the stages before.
    let fused = || {
        let chain: Chain = tree.site(site.x)?;
        let inputs = chain_inputs(&chain, width)?;
        let mut program = new_program(inputs.len());
        program.stages(&chain.stages, is_bf16(tree.node(chain.reads[0]).form)?)?;
        if program.is_narrow() {
            program.widen();
        }
        let saved = tree.root(site.x);
        if saved {
            program.copy(SUM);
        }
        let sum = saved.then(|| tree.node(site.x).form);
        let draft = make(inputs, &program, sum)?.choice(1);
        Some(match saved {
            true => draft.also(site.x, len),
            false => draft,
        })
    };
    drafts.extend(fused());
    Some(drafts)
}

tessera_lower::rule!("ax8860_map", propose_map, lacks = LACKS);
tessera_lower::rule!("ax8860_rms_norm", propose_rms, lacks = LACKS);
tessera_lower::rule!("ax8860_softmax", propose_softmax, lacks = LACKS);
tessera_lower::rule!("ax8860_l2_clip", propose_l2_clip, lacks = LACKS);
