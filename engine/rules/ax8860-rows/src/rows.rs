//! Elementwise maps and RMS norms, with one general row kernel.

use crate::program::{Branch, Program, SUM};
use tessera_ax8860_axk::{AxKernel, Axk, LACKS, is_bf16};
use tessera_graph::{Op, Stage as Row, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::kernels::MapStage;
use tessera_lower::sites::{Chain, Stage};
use tessera_lower::{Draft, T, Term, Tree, plan_target};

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
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
    // Enables post-norm stage fusion.
    fuse_post = 1, knob 0..=1;
    // Enables expand broadcast absorption.
    fuse_expand = 1, knob 0..=1;
    // Enables secondary unary branch fusion.
    fuse_branch = 1, knob 0..=1;
    // Splits idle vector units across rows or columns.
    split_units = 1, knob 0..=1;
    // Minimum width to split a single row across vector units.
    split_w_min = 3072, knob 64..=1_048_576;
    // Minimum group elements to split across vector units.
    split_group_min = 3072, knob 64..=1_048_576;
}

/// How an operand repeats. The kernel uses these numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Span {
    Whole,
    Row,
    One,
    Period,
    Col,
    Repeat,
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

/// Stages fused directly after a norm.
enum Post {
    None,
    PlusOne {
        gain: T,
    },
    Chain {
        stages: Vec<MapStage>,
        extra: Vec<T>,
    },
    Gate {
        gate: T,
        stages: Vec<MapStage>,
    },
}

/// A row kernel at one site.
struct Site<'a, 'g> {
    tree: &'a Tree<'g>,
    rows: usize,
    width: usize,
    period: usize,
    norm_group: usize,
    inputs: Vec<(T, Span)>,
    out: &'static dyn Stored,
    sum: Option<&'static dyn Stored>,
    norm: Option<Norm>,
}

impl Site<'_, '_> {
    fn draft(self, program: &Program) -> Option<Draft> {
        let tune = RowsTune::at(&self.tree.knobs, plan_target(self.tree, self.rows));
        let (rows, width, period, norm_group) =
            (self.rows, self.width, self.period, self.norm_group);
        if period == 0 || !rows.is_multiple_of(period) {
            return None;
        }
        if norm_group > 1 && (period != norm_group || norm_group > 8) {
            return None;
        }
        let mut shapes = 0;
        let (mut reads, mut forms, mut read_bytes) = (Vec::new(), Vec::new(), Vec::new());
        for (i, &(t, span)) in self.inputs.iter().enumerate() {
            let form = self.tree.node(t).form;
            shapes |= (usize::from(is_bf16(form)?) + 2 * span as usize) << (4 * i);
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
            ("period", period),
            ("norm_group", norm_group),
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
            let (code, constants) = norm.params(width * norm_group);
            let [k14, k15] = constants.map(|k| k.to_bits() as usize);
            params.extend([
                ("norm", code),
                ("summed", program.summed()),
                ("k14", k14),
                ("k15", k15),
            ]);
        }
        // A core also has 2 units for transfers.
        let beats = (len * size_of::<f32>()).div_ceil(BEAT_BYTES) * jobs;
        let moved = read_bytes.iter().sum::<f64>() as usize + written;
        let cycles = (beats / UNITS).max(moved / (2 * BEAT_BYTES));
        let periods = rows / period;
        let cores = match tune.max_cores() {
            1 => 1,
            4 if periods >= 4 && cycles >= tune.core_cycles() => 4,
            4 => 1,
            _ => return None,
        };
        params.push(("n_cores", cores));
        // Smaller jobs, then fewer of them, need less OCM.
        let most = periods.div_ceil(cores);
        let own = most * period;
        let mut group = if norm_group > 1 {
            norm_group
        } else {
            let g = own.div_ceil(UNITS).min(tune.group());
            if period > 1 {
                (1..=g.min(period))
                    .rev()
                    .find(|&d| period.is_multiple_of(d))?
            } else {
                g
            }
        };
        let (mut ahead, mut units) = (tune.ahead(), UNITS);
        let fixed = params.len();
        let text = loop {
            let groups = own.div_ceil(group);
            let (use_units, split_u, split_w) = if tune.split_units() > 0 && groups < units {
                let free = 1usize << (units / groups).ilog2();
                if norm_group > 1
                    && norm_group.is_multiple_of(free)
                    && norm_group * width >= tune.split_group_min()
                {
                    (groups, free, 1)
                } else if norm_group == 1
                    && group == 1
                    && matches!(self.norm, None | Some(Norm::Rms { .. }))
                    && width.is_multiple_of(free * NORM_STEP)
                    && width >= tune.split_w_min()
                {
                    (groups, 1, free)
                } else {
                    (units, 1, 1)
                }
            } else {
                (units, 1, 1)
            };
            params.extend([
                ("group", group),
                ("ahead", ahead),
                ("units", use_units),
                ("split_u", split_u),
                ("split_w", split_w),
            ]);
            if let Some((text, _)) = KERNEL.largest(self.tree, &params, "tile", most) {
                break text;
            }
            params.truncate(fixed);
            if norm_group == 1 && group > 1 {
                group = if period > 1 {
                    (1..group).rev().find(|&g| period.is_multiple_of(g))?
                } else {
                    group / 2
                };
            } else if ahead > 1 {
                ahead /= 2;
                units = units.min(ahead);
            } else {
                return None;
            }
        };
        let mut sizes = vec![rows, width, jobs, shapes, written];
        if period > 1 || norm_group > 1 {
            sizes.push(period);
            sizes.push(norm_group);
        }
        let kernel = AxKernel {
            name: self.norm.map_or("ax8860_map", Norm::name),
            text,
            sizes,
            work: len * jobs,
            reads: forms,
            writes,
        };
        Some(Draft::new(kernel, reads, len))
    }
}

/// Peels an unshared `Expand` into source and row span.
fn unwrap_expand(
    tree: &Tree,
    t: T,
    rows: usize,
    width: usize,
    period: &mut usize,
) -> Option<(T, Span)> {
    let peel_view = |mut cur: T| {
        while !tree.output(cur) && !tree.end(cur) {
            let node = tree.node(cur);
            let Term::Op(Op::View(View::Reshape(_))) = node.term else {
                break;
            };
            let next = node.args[0];
            if is_bf16(tree.node(next).form).is_none() {
                break;
            }
            cur = next;
        }
        cur
    };
    let exp = peel_view(t);
    if tree.output(exp) || tree.end(exp) {
        return None;
    }
    let node = tree.node(exp);
    let Term::Op(Op::View(View::Expand { axis, .. })) = node.term else {
        return None;
    };
    let src = node.args[0];
    let ax = axis as usize;
    let shape = &node.shape;
    if ax >= shape.len() || tree.node(src).shape.get(ax) != Some(&1) {
        return None;
    }
    let outer: usize = shape[..ax].iter().product();
    let mult = shape[ax];
    let inner: usize = shape[ax + 1..].iter().product();
    let base = peel_view(src);
    is_bf16(tree.node(base).form)?;
    if tree.elements(base) == 1 {
        return Some((base, Span::One));
    }
    if outer == rows && inner == 1 && mult == width {
        return Some((base, Span::Col));
    }
    if inner == width && outer == 1 && mult == rows {
        return Some((base, Span::Row));
    }
    if inner == width && mult > 1 && rows == outer * mult && (*period == 1 || *period == mult) {
        *period = mult;
        return Some((base, Span::Repeat));
    }
    None
}

/// Maps an operand length to its repeat span and period.
fn span_of(elem_len: usize, len: usize, width: usize, period: &mut usize) -> Option<Span> {
    if elem_len == len {
        return Some(Span::Whole);
    }
    if elem_len == 1 {
        return Some(Span::One);
    }
    if elem_len == width {
        return Some(Span::Row);
    }
    if elem_len > width && elem_len.is_multiple_of(width) && len.is_multiple_of(elem_len) {
        let p = elem_len / width;
        if *period == 1 || *period == p {
            *period = p;
            return Some(Span::Period);
        }
    }
    None
}

/// Resolves one whole-length operand, absorbing an unshared `Expand` when allowed.
fn resolve_whole(
    tree: &Tree,
    t: T,
    rows: usize,
    width: usize,
    period: &mut usize,
    absorb: bool,
) -> (T, Span) {
    if absorb && let Some(found) = unwrap_expand(tree, t, rows, width, period) {
        return found;
    }
    (t, Span::Whole)
}

/// The inputs of a chain, and how each one repeats.
fn chain_inputs(
    tree: &Tree,
    chain: &Chain,
    rows: usize,
    width: usize,
    period: &mut usize,
    absorb: bool,
) -> Option<Vec<(T, Span)>> {
    let mut inputs = vec![resolve_whole(
        tree,
        chain.reads[0],
        rows,
        width,
        period,
        absorb,
    )];
    for (&t, span) in chain.reads[1..].iter().zip(&chain.spans) {
        let pair = match *span {
            None => resolve_whole(tree, t, rows, width, period, absorb),
            Some(n) => (t, span_of(n, chain.len, width, period)?),
        };
        inputs.push(pair);
    }
    Some(inputs)
}

/// Peels unshared reshape views that keep the same float form.
fn peel_reshape(tree: &Tree, mut t: T) -> T {
    let form = tree.node(t).form.name();
    while !tree.root(t) {
        let node = tree.node(t);
        let Term::Op(Op::View(View::Reshape(_))) = node.term else {
            break;
        };
        let next = node.args[0];
        if tree.node(next).form.name() != form {
            break;
        }
        t = next;
    }
    t
}

/// Extracts an unshared unary stage chain feeding `t`.
fn unary_branch(tree: &Tree, t: T) -> Option<(T, Vec<MapStage>)> {
    let mut cur = t;
    let mut stages = Vec::new();
    let elems = tree.elements(t);
    while !tree.root(cur) {
        let node = tree.node(cur);
        match &node.term {
            Term::Op(Op::View(View::Reshape(_))) => {
                let next = node.args[0];
                if tree.elements(next) != elems || is_bf16(tree.node(next).form).is_none() {
                    break;
                }
                cur = next;
            }
            Term::Stage(row) => {
                let stage = match *row {
                    Row::Shift(by) => MapStage::Shift(by),
                    Row::Scale(by) => MapStage::Scale(by),
                    Row::Min(hi) => MapStage::Min(hi),
                    Row::Max(lo) => MapStage::Max(lo),
                    Row::Act(act) => MapStage::Act(act),
                    _ => break,
                };
                let next = node.args[0];
                if tree.elements(next) != elems || is_bf16(tree.node(next).form).is_none() {
                    break;
                }
                stages.push(stage);
                cur = next;
            }
            _ => break,
        }
    }
    if stages.is_empty() {
        return None;
    }
    stages.reverse();
    Some((cur, stages))
}

/// Extracts optional unary branches on secondary `inputs[1..]`.
fn extract_branches(tree: &Tree, inputs: &mut [(T, Span)]) -> Vec<Option<Branch>> {
    let mut out = Vec::with_capacity(inputs.len().saturating_sub(1));
    for (t, span) in inputs.iter_mut().skip(1) {
        let found = unary_branch(tree, *t).and_then(|(src, stages)| {
            let narrow = is_bf16(tree.node(src).form)?;
            let needs_widen = !matches!(*span, Span::Whole | Span::Period)
                && matches!(stages[0], MapStage::Act(_));
            *t = src;
            Some(Branch {
                stages,
                narrow,
                needs_widen,
            })
        });
        out.push(found);
    }
    out
}

/// Peels reshape views regardless of sharing.
fn peel_reshape_any(tree: &Tree, mut t: T) -> T {
    while let Term::Op(Op::View(View::Reshape(_))) = tree.node(t).term {
        t = tree.node(t).args[0];
    }
    t
}

/// Parsed norm site with optional gain operand.
struct NormSite {
    site: Stage,
    norm: Norm,
    gains: Option<(T, Span)>,
}

/// Parses any row norm supported by `rows.axk`.
fn norm_of(tree: &Tree, at: T) -> Option<NormSite> {
    let site: Stage = tree.site(at)?;
    if let Some((eps, weighted)) = site.rms() {
        let width = site.width;
        if width == 0 || !width.is_multiple_of(NORM_STEP) {
            return None;
        }
        let gains = match site.operand {
            Some((t, n)) if n == width => Some((t, Span::Row)),
            Some(_) => return None,
            None => None,
        };
        return Some(NormSite {
            site,
            norm: Norm::Rms { eps, weighted },
            gains,
        });
    }
    if site.stage == Row::Softmax && site.width > 0 {
        return Some(NormSite {
            site,
            norm: Norm::Softmax,
            gains: None,
        });
    }
    if let Row::L2Clip { threshold, eps } = site.stage
        && site.width > 0
        && threshold.is_finite()
        && eps.is_finite()
        && eps >= 0.0
    {
        return Some(NormSite {
            site,
            norm: Norm::L2Clip { threshold, eps },
            gains: None,
        });
    }
    None
}

fn propose_map(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let chain: Chain = tree.site(at)?;
    let tune = RowsTune::at(&tree.knobs, plan_target(tree, 1));
    let repeated = chain.spans.iter().flatten().filter(|&&n| n > 1).min();
    let nat_w = match repeated {
        Some(&n) => n,
        None => *tree.node(at).shape.last()?,
    };
    let nat_r = chain.len.checked_div(nat_w)?;
    let out = tree.node(at).form;
    let make = |rows, width, absorb, fuse_br| {
        let mut period = 1;
        let mut inputs = chain_inputs(tree, &chain, rows, width, &mut period, absorb)?;
        let branches = if fuse_br {
            let br = extract_branches(tree, &mut inputs);
            if !br.iter().any(Option::is_some) {
                return None;
            }
            br
        } else {
            Vec::new()
        };
        let mut program = Program::new(inputs.len());
        program.stages_with(
            &chain.stages,
            is_bf16(tree.node(inputs[0].0).form)?,
            1,
            &branches,
        )?;
        program.finish(is_bf16(out)?);
        Site {
            tree,
            rows,
            width,
            period,
            norm_group: 1,
            inputs,
            out,
            sum: None,
            norm: None,
        }
        .draft(&program)
    };
    let (mut rows, mut width, mut less_merged) = (nat_r, nat_w, None);
    // Without a repeated row, reshaping rows and width is free.
    if repeated.is_none() {
        let few = UNITS * tune.group();
        let is_long =
            |rows, width| (rows < few && width > tune.split_min()) || width > tune.split_max();
        while width.is_multiple_of(2 * NORM_STEP) && is_long(rows, width) {
            (rows, width) = (2 * rows, width / 2);
        }
        let is_narrow = |rows, width| {
            width * 2 <= tune.split_max()
                && ((rows >= 2 * few && width < tune.split_min()) || width < NORM_STEP)
        };
        while is_narrow(rows, width) {
            let most = rows.min(tune.split_max() / width);
            let Some(merge) = (2..=most).find(|&n| rows.is_multiple_of(n)) else {
                break;
            };
            less_merged = Some((rows, width));
            (rows, width) = (rows / merge, width * merge);
        }
    }
    let mut drafts: Vec<Draft> = Vec::new();
    // Long programs can be faster with more groups of rows.
    for (rows, width) in [Some((rows, width)), less_merged].into_iter().flatten() {
        if let Some(d) = make(rows, width, false, false) {
            drafts.push(d.choice(drafts.len()));
        }
        if tune.fuse_branch() != 0
            && let Some(d) = make(rows, width, false, true)
        {
            drafts.push(d.choice(drafts.len()));
        }
    }
    if tune.fuse_expand() != 0 {
        let mut p = 1;
        let exp = chain_inputs(tree, &chain, nat_r, nat_w, &mut p, true);
        let absorbed = exp.is_some_and(|ins| ins.iter().any(|&(t, _)| !chain.reads.contains(&t)));
        if absorbed {
            if let Some(d) = make(nat_r, nat_w, true, false) {
                drafts.push(d.choice(drafts.len()));
            }
            if tune.fuse_branch() != 0
                && let Some(d) = make(nat_r, nat_w, true, true)
            {
                drafts.push(d.choice(drafts.len()));
            }
        }
    }
    (!drafts.is_empty()).then_some(drafts)
}

fn propose_rms(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let ns = norm_of(tree, at)?;
    matches!(ns.norm, Norm::Rms { .. })
        .then(|| norm_drafts(tree, at, &ns, &Post::None))
        .flatten()
}

fn propose_softmax(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let ns = norm_of(tree, at)?;
    matches!(ns.norm, Norm::Softmax)
        .then(|| norm_drafts(tree, at, &ns, &Post::None))
        .flatten()
}

fn propose_l2_clip(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let ns = norm_of(tree, at)?;
    matches!(ns.norm, Norm::L2Clip { .. })
        .then(|| norm_drafts(tree, at, &ns, &Post::None))
        .flatten()
}

/// Appends post-norm stages to `program`, reading operands from `first`.
fn apply_post(
    tree: &Tree,
    program: &mut Program,
    post: &Post,
    first: usize,
    out: &'static dyn Stored,
) -> Option<()> {
    match post {
        Post::None => return Some(()),
        Post::PlusOne { .. } => {
            program.begin_post();
            program.plus_one(first);
        }
        Post::Chain { stages, .. } => {
            program.begin_post();
            program.stages_from(stages, false, first)?;
            program.finish(is_bf16(out)?);
        }
        Post::Gate { gate, stages } => {
            program.begin_post();
            let narrow = is_bf16(tree.node(*gate).form)?;
            program.mul_gate(first, stages, narrow)?;
        }
    }
    Some(())
}

/// Extra post-norm inputs and their repeat spans.
fn post_inputs(
    tree: &Tree,
    post: &Post,
    rows: usize,
    width: usize,
    period: &mut usize,
    absorb: bool,
) -> Option<Vec<(T, Span)>> {
    let len = rows * width;
    let ids: &[T] = match post {
        Post::None => &[],
        Post::PlusOne { gain } => std::slice::from_ref(gain),
        Post::Chain { extra, .. } => extra,
        Post::Gate { gate, .. } => std::slice::from_ref(gate),
    };
    let mut out = Vec::with_capacity(ids.len());
    for &t in ids {
        let elem = tree.elements(t);
        let pair = if elem == len {
            resolve_whole(tree, t, rows, width, period, absorb)
        } else {
            (t, span_of(elem, len, width, period)?)
        };
        out.push(pair);
    }
    Some(out)
}

/// The norm alone, then with the stages before it.
fn norm_drafts(tree: &Tree, at: T, ns: &NormSite, post: &Post) -> Option<Vec<Draft>> {
    let (&NormSite { norm, gains, .. }, site) = (ns, &ns.site);
    let (width, len) = (site.width, site.len);
    let rows = len / width;
    let out = tree.node(at).form;
    let tune = RowsTune::at(&tree.knobs, plan_target(tree, rows));
    let absorb = tune.fuse_expand() != 0;
    let fuse_br = tune.fuse_branch() != 0;
    let new_program = |total, w: usize| {
        let mut program = Program::new(total);
        if matches!(norm, Norm::Softmax) {
            program.use_exp2();
        } else if matches!(norm, Norm::L2Clip { .. }) && !w.is_multiple_of(NORM_STEP) {
            program.reserve_temp();
        }
        program
    };
    let build = |pre: Vec<(T, Span)>,
                 (r, w, mut period, norm_group): (usize, usize, usize, usize),
                 mut program: Program,
                 sum,
                 use_expand: bool| {
        let pre_count = pre.len();
        let extra = post_inputs(tree, post, r, w, &mut period, use_expand)?;
        apply_post(tree, &mut program, post, pre_count, out)?;
        let inputs = pre.into_iter().chain(extra).chain(gains).collect();
        Site {
            tree,
            rows: r,
            width: w,
            period,
            norm_group,
            inputs,
            out,
            sum,
            norm: Some(norm),
        }
        .draft(&program)
    };
    let post_count = match post {
        Post::None => 0,
        Post::PlusOne { .. } | Post::Gate { .. } => 1,
        Post::Chain { extra, .. } => extra.len(),
    };
    let mut drafts = Vec::new();
    let mut plain = new_program(1 + post_count + usize::from(gains.is_some()), width);
    if is_bf16(tree.node(site.x).form)? {
        plain.widen();
    }
    drafts.extend(build(
        vec![(site.x, Span::Whole)],
        (rows, width, 1, 1),
        plain,
        None,
        false,
    ));
    // One launch can also run stages before the norm.
    let fused_at = |r: usize, w: usize, ng: usize, use_expand: bool, use_br: bool| {
        let inner = peel_reshape(tree, site.x);
        let chain: Chain = tree.site(inner)?;
        if chain.len != len {
            return None;
        }
        let mut period = ng;
        let mut inputs = chain_inputs(tree, &chain, r, w, &mut period, use_expand)?;
        let branches = if use_br {
            let br = extract_branches(tree, &mut inputs);
            if !br.iter().any(Option::is_some) {
                return None;
            }
            br
        } else {
            Vec::new()
        };
        let total = inputs.len() + post_count + usize::from(gains.is_some());
        let mut program = new_program(total, w);
        program.stages_with(
            &chain.stages,
            is_bf16(tree.node(inputs[0].0).form)?,
            1,
            &branches,
        )?;
        if program.is_narrow() {
            program.widen();
        }
        let saved = tree.root(inner);
        if saved {
            program.copy(SUM);
        }
        let sum = saved.then(|| tree.node(inner).form);
        let draft = build(inputs, (r, w, period, ng), program, sum, use_expand)?;
        Some(match saved {
            true => draft.also(inner, len),
            false => draft,
        })
    };
    drafts.extend(fused_at(rows, width, 1, false, false));
    if fuse_br {
        drafts.extend(fused_at(rows, width, 1, false, true));
    }
    if absorb {
        drafts.extend(fused_at(rows, width, 1, true, false));
        if fuse_br {
            drafts.extend(fused_at(rows, width, 1, true, true));
        }
        // Grouped RMS norm over reshaped inner rows absorbs stream expands.
        let inner = peel_reshape(tree, site.x);
        if matches!(
            norm,
            Norm::Rms {
                weighted: false,
                ..
            }
        ) && matches!(post, Post::None)
            && let Some(&sub_w) = tree.node(inner).shape.last()
            && sub_w < width
            && sub_w >= NORM_STEP
            && sub_w.is_multiple_of(NORM_STEP)
            && width.is_multiple_of(sub_w)
        {
            let ng = width / sub_w;
            if (2..=8).contains(&ng) {
                drafts.extend(fused_at(rows * ng, sub_w, ng, true, false));
                if fuse_br {
                    drafts.extend(fused_at(rows * ng, sub_w, ng, true, true));
                }
            }
        }
    }
    for (i, d) in drafts.iter_mut().enumerate() {
        d.choice = i;
    }
    (!drafts.is_empty()).then_some(drafts)
}

/// Matches `r + r * gain` where `r` is unweighted `rms(x)`.
fn match_plus_one(tree: &Tree, at: T, len: usize) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Stage(Row::Add) {
        return None;
    }
    let [a, b] = node.args[..] else {
        return None;
    };
    for (r, m) in [(a, b), (b, a)] {
        if tree.root(m) {
            continue;
        }
        let mn = tree.node(m);
        if mn.term != Term::Stage(Row::Mul) {
            continue;
        }
        let [u, v] = mn.args[..] else {
            continue;
        };
        let gain = if u == r {
            v
        } else if v == r {
            u
        } else {
            continue;
        };
        let norm_at = peel_reshape_any(tree, r);
        let Some(ns) = norm_of(tree, norm_at) else {
            continue;
        };
        if !matches!(
            ns.norm,
            Norm::Rms {
                weighted: false,
                ..
            }
        ) || ns.site.len != len
        {
            continue;
        }
        if let Some(found) = norm_drafts(tree, at, &ns, &Post::PlusOne { gain }) {
            return Some(found);
        }
    }
    None
}

/// Matches `norm(x) * unary_chain(gate)` in either operand order.
fn match_gate(tree: &Tree, at: T, len: usize) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Stage(Row::Mul) {
        return None;
    }
    let [a, b] = node.args[..] else {
        return None;
    };
    if a == b {
        return None;
    }
    for (n_raw, g_raw) in [(a, b), (b, a)] {
        if tree.root(g_raw) {
            continue;
        }
        let g_node = peel_reshape(tree, g_raw);
        if tree.root(g_node) {
            continue;
        }
        let Some(gate_chain) = tree.site::<Chain>(g_node) else {
            continue;
        };
        if gate_chain.reads.len() != 1 || gate_chain.len != len {
            continue;
        }
        let norm_at = peel_reshape_any(tree, n_raw);
        let Some(ns) = norm_of(tree, norm_at) else {
            continue;
        };
        if ns.site.len != len {
            continue;
        }
        let post = Post::Gate {
            gate: gate_chain.reads[0],
            stages: gate_chain.stages,
        };
        if let Some(found) = norm_drafts(tree, at, &ns, &post) {
            return Some(found);
        }
    }
    None
}

/// Matches `norm(x) -> reshape* -> chain`.
fn match_post_chain(tree: &Tree, at: T, len: usize) -> Option<Vec<Draft>> {
    let chain: Chain = tree.site(at)?;
    if chain.len != len {
        return None;
    }
    let mut cands = Vec::new();
    if !chain.reads[1..].contains(&chain.reads[0]) {
        cands.push((chain.reads[0], chain.reads[1..].to_vec()));
    }
    let commutes = chain.stages.len() == 1
        && matches!(chain.stages[0], MapStage::Add | MapStage::Mul)
        && chain.reads.len() == 2
        && chain.reads[0] != chain.reads[1];
    if commutes {
        cands.push((chain.reads[1], vec![chain.reads[0]]));
    }
    let mut drafts = Vec::new();
    for (norm_read, extra) in cands {
        let norm_at = peel_reshape_any(tree, norm_read);
        let Some(ns) = norm_of(tree, norm_at) else {
            continue;
        };
        if ns.site.len != len {
            continue;
        }
        let post = Post::Chain {
            stages: chain.stages.clone(),
            extra,
        };
        if let Some(found) = norm_drafts(tree, at, &ns, &post) {
            drafts.extend(found);
        }
    }
    (!drafts.is_empty()).then_some(drafts)
}

fn propose_norm_post(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let tune = RowsTune::at(&tree.knobs, plan_target(tree, 1));
    if tune.fuse_post() == 0 {
        return None;
    }
    let len = tree.elements(at);
    let mut drafts = Vec::new();
    if let Some(found) = match_plus_one(tree, at, len) {
        drafts.extend(found);
    }
    if let Some(found) = match_gate(tree, at, len) {
        drafts.extend(found);
    }
    if let Some(found) = match_post_chain(tree, at, len) {
        drafts.extend(found);
    }
    for (i, d) in drafts.iter_mut().enumerate() {
        d.choice = i;
    }
    (!drafts.is_empty()).then_some(drafts)
}

tessera_lower::rule!("ax8860_map", propose_map, lacks = LACKS);
tessera_lower::rule!("ax8860_rms_norm", propose_rms, lacks = LACKS);
tessera_lower::rule!("ax8860_softmax", propose_softmax, lacks = LACKS);
tessera_lower::rule!("ax8860_l2_clip", propose_l2_clip, lacks = LACKS);
tessera_lower::rule!("ax8860_norm_post", propose_norm_post, lacks = LACKS);
