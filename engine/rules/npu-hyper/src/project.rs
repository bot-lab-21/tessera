//! Products with an optional norm, scale and bias.

use crate::FILES;
use crate::layout::{STEP, largest, looped};
use tessera_ax8860_axk::{AxKernel, Axk, Const, LACKS, fp32_flag, pick_cores};
use tessera_composites::hyper::{ScaleBias, scale_bias};
use tessera_graph::{Op, Stage};
use tessera_lower::{Draft, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::including(include_str!("project.axk"), FILES);

tessera_lower::knob_table! {
    kernel "npu_hc_project" as ProjectTune;
    // Most columns. The program grows with the columns.
    max_k = 32_768, knob 1..=1_048_576;
    // Most rows and columns with bf16 weights.
    bf16_m = 12, knob 0..=65_536;
    bf16_k = 256, knob 0..=1_048_576;
    // Elements of one product.
    tile_n = 1024, knob 16..=65_536;
    // Rows of one segment.
    tile_m = 8, knob 1..=1024;
    // Loaded tiles in OCM.
    ahead = 4, knob 1..=64;
    // Widest row that a sum job reads.
    sum_n = 128, knob 16..=65_536;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let scaled = scale_bias(tree, at);
    let product = scaled.map_or(at, |m| tree.strip_reshapes(m.mixes));
    let &[x, w] = &tree.node(product).args[..] else {
        return None;
    };
    if tree.node(product).term != Term::Op(Op::Matmul) {
        return None;
    }
    if product != at && tree.root(product) {
        return None;
    }
    let [k, n] = tree.node(w).shape[..] else {
        return None;
    };
    let out_len = tree.elements(at);
    if k == 0 || n == 0 || out_len == 0 || tree.node(at).shape.last() != Some(&k) {
        return None;
    }
    let rows = out_len / k;
    let tune = ProjectTune::at(&tree.knobs, plan_target(tree, rows));
    let inner = tree.strip_reshapes(x);
    let (x, rms) = match tree.node(inner).term {
        Term::Stage(Stage::Rms { eps })
            if !tree.root(inner) && tree.node(inner).shape.last() == Some(&n) =>
        {
            (tree.strip_reshapes(tree.node(inner).args[0]), Some(eps))
        }
        _ => (inner, None),
    };
    if tree.elements(x) != rows * n {
        return None;
    }
    let flag = |t: T| fp32_flag(tree.node(t).form);
    let short = flag(w)? == 0;
    if k > tune.max_k() || (short && (rows > tune.bf16_m() || k > tune.bf16_k())) {
        return None;
    }
    let mut params = vec![
        ("n_cores", pick_cores(k, 1, tune.max_cores())),
        ("rows", rows),
        ("k", k),
        ("n", n),
        ("rms", usize::from(rms.is_some())),
        ("fp32_x", flag(x)?),
        ("fp32_w", flag(w)?),
        ("fp32_out", flag(at)?),
        ("sum_n", tune.sum_n()),
    ];
    let mut reads = vec![x, w];
    if let Some(ScaleBias {
        scale, base, span, ..
    }) = scaled
    {
        reads.extend([scale, base]);
        params.extend([
            ("span", span),
            ("scales", tree.elements(scale)),
            ("fp32_s", flag(scale)?),
            ("fp32_b", flag(base)?),
        ]);
    }
    let consts = match rms {
        Some(eps) => vec![
            ("inv_width", Const::Value(1.0 / n as f32)),
            ("eps", Const::Value(eps)),
        ],
        None => Vec::new(),
    };
    let mut tile = tune.tile_n().min(n).next_multiple_of(STEP);
    let strides = [tree.node(x).form.bytes(n), tree.node(at).form.bytes(k)];
    let (text, passes) = loop {
        let ahead = tune.ahead().min(n.div_ceil(tile));
        let all = [&params[..], &[("tile_n", tile), ("ahead", ahead)]].concat();
        let most = tune.tile_m();
        if let Some(built) = largest(&KERNEL, tree, (&all, &consts), [rows, 1], most, &strides) {
            break built;
        }
        if tile == STEP {
            return None;
        }
        tile = (tile / 2).next_multiple_of(STEP);
    };
    let kernel = AxKernel {
        name: "npu_hc_project",
        text,
        sizes: vec![rows, k, n, reads.len(), usize::from(rms.is_some())],
        work: rows * k * n,
        reads: reads.iter().map(|&t| tree.node(t).form).collect(),
        writes: vec![tree.node(at).form],
    };
    Some(vec![Draft::new(looped(kernel, passes), reads, out_len)])
}

tessera_lower::rule!("npu_hc_project", propose, lacks = LACKS);
