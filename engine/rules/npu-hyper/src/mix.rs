//! The mix of the streams before a block.

use crate::FILES;
use crate::layout::{Consts, Limits, Params, STEP, fit, gate_params, push_choice, squash_consts};
use tessera_ax8860_axk::{Axk, Const, LACKS, fp32_flag};
use tessera_composites::hyper::{Squash, gates, squashed, strip_broadcast_views};
use tessera_graph::{Op, Stage};
use tessera_lower::{Draft, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::including(include_str!("mix.axk"), FILES);

tessera_lower::knob_table! {
    kernel "npu_hc_mix" as MixTune;
    // Columns of one segment.
    tile_n = 65_536, knob 16..=65_536;
    // Rows of one segment.
    tile_m = 128, knob 1..=1024;
    // Rows per pipelined sub-block within a segment.
    sub_m = 32, knob 1..=1024;
    // Minimum sub-block rows before folding sum-of-squares.
    sq_fold_m = 8, knob 1..=1024;
    // Fold width for sum-of-squares accumulation.
    sq_w = 320, knob 16..=65_536;
    // Fewer rows than this share the columns between cores.
    column_rows = 8, knob 1..=1024;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
    // TENG units that share the columns of a mix.
    parts = 4, knob 1..=4;
    // TENG units that share the streams in a gated mean.
    wide_parts = 4, knob 1..=4;
    // Widest row that a sum job reads.
    sum_n = 80, knob 16..=65_536;
}

/// A sum of `[rows, count, n]` over the streams.
struct Streams {
    sizes: [usize; 3],
    hyper: T,
    gates: T,
    /// Elements between the gates of two rows.
    stride: usize,
    params: Params,
    consts: Consts,
}

/// The weighted sum `Mix`.
fn mixed(tree: &Tree, at: T) -> Option<Streams> {
    let node = tree.node(at);
    let Term::Op(Op::Mix(axis)) = node.term else {
        return None;
    };
    let &[hyper, w] = &node.args[..] else {
        return None;
    };
    let sizes = stream_sizes(tree, hyper, axis as usize);
    let gates = gates(tree, w, sizes[0], sizes[1]);
    let (params, consts) = gate_params(&gates);
    Some(Streams {
        sizes,
        hyper,
        gates: gates.src,
        stride: gates.stride,
        params,
        consts,
    })
}

/// The mean of `streams * sigmoid(gates)`.
fn gated_mean(tree: &Tree, at: T) -> Option<Streams> {
    let node = tree.node(at);
    let Term::Op(Op::Mean(axis)) = node.term else {
        return None;
    };
    let sizes = stream_sizes(tree, node.args[0], axis as usize);
    let product = tree.strip_reshapes(node.args[0]);
    let &[a, b] = tree.inner(product, &Term::Stage(Stage::Mul))? else {
        return None;
    };
    let all = sizes.iter().product::<usize>();
    let ((gates, squash), hyper) = [(a, b), (b, a)]
        .into_iter()
        .find_map(|(gate, hyper)| Some((squashed(tree, gate)?, hyper)))?;
    let plain = Squash {
        rate: squash.rate,
        mag: 1.0,
        shift: 0.0,
    };
    if squash != plain || [gates, hyper].iter().any(|&t| tree.elements(t) != all) {
        return None;
    }
    let mut consts = squash_consts(squash);
    consts.push(("inv_count", Const::Value(1.0 / sizes[1] as f32)));
    Some(Streams {
        sizes,
        hyper: tree.strip_reshapes(hyper),
        gates,
        stride: sizes[1] * sizes[2],
        params: vec![("wide", 1), ("sigmoid", 1)],
        consts,
    })
}

/// The sizes before, of and after `axis`.
fn stream_sizes(tree: &Tree, t: T, axis: usize) -> [usize; 3] {
    let shape = &tree.node(t).shape;
    let size = |part: &[usize]| part.iter().product();
    [size(&shape[..axis]), shape[axis], size(&shape[axis + 1..])]
}

/// The streams below an RMS norm, gains and epsilon.
fn normed(tree: &Tree, at: T) -> Option<(Streams, T, f32)> {
    let node = tree.node(at);
    let (Term::Stage(Stage::RmsNorm { eps }), &[x, gain]) = (&node.term, &node.args[..]) else {
        return None;
    };
    let gain = strip_broadcast_views(tree, gain);
    let streams = mixed(tree, x).filter(|_| !tree.root(x))?;
    let n = streams.sizes[2];
    let fits = tree.elements(gain) == n && node.shape.last() == Some(&n) && n.is_multiple_of(STEP);
    fits.then_some((streams, gain, *eps))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.lanes != 16 {
        return None;
    }
    let norm = normed(tree, at);
    let (mut m, norm) = match norm {
        Some((streams, gain, eps)) => (streams, Some((gain, eps))),
        None => (mixed(tree, at).or_else(|| gated_mean(tree, at))?, None),
    };
    let [rows, count, n] = m.sizes;
    if rows * count * n == 0 {
        return None;
    }
    let flag = |t: T| fp32_flag(tree.node(t).form);
    let tune = MixTune::at(&tree.knobs, plan_target(tree, rows));
    let wide = m.params.contains(&("wide", 1));
    let base_parts = if wide {
        tune.wide_parts()
    } else {
        tune.parts().min((n / STEP).max(1))
    };
    let mut part_choices = vec![base_parts];
    if !wide && norm.is_some() && count == 1 {
        for cap in [2usize, 1] {
            let p = base_parts.min(cap);
            if !part_choices.contains(&p) {
                part_choices.push(p);
            }
        }
    }
    m.params.extend([
        ("count", count),
        ("sub_m", tune.sub_m()),
        ("sq_fold_m", tune.sq_fold_m()),
        ("sq_w", tune.sq_w().next_multiple_of(STEP)),
        ("sum_n", tune.sum_n()),
        ("fp32_h", flag(m.hyper)?),
        ("fp32_g", flag(m.gates)?),
        ("fp32_out", flag(at)?),
    ]);
    let mut reads = vec![m.hyper, m.gates];
    if let Some((gain, eps)) = norm {
        reads.push(gain);
        m.params.extend([("norm", 1), ("fp32_k", flag(gain)?)]);
        m.consts.extend([
            ("inv_width", Const::Value(1.0 / n as f32)),
            ("eps", Const::Value(eps)),
        ]);
    }
    let limits = Limits {
        tile_n: tune.tile_n(),
        tile_m: tune.tile_m(),
        column_rows: tune.column_rows(),
        max_cores: tune.max_cores(),
    };
    let bytes = |t: T, width: usize| tree.node(t).form.bytes(width);
    let strides = [
        bytes(m.hyper, count * n),
        bytes(m.gates, m.stride),
        bytes(at, n),
    ];
    let full_rows = norm.is_some();
    let mut drafts = Vec::new();
    for parts in part_choices {
        let mut params = m.params.clone();
        params.push(("parts", parts));
        let Some((text, passes)) = fit(
            &KERNEL,
            tree,
            [rows, n],
            (params, m.consts.clone()),
            &limits,
            full_rows,
            &strides,
        ) else {
            continue;
        };
        let sizes = vec![rows, count, n, usize::from(wide), reads.len()];
        push_choice(
            &mut drafts,
            tree,
            at,
            &reads,
            ("npu_hc_mix", text, passes),
            (sizes, rows * count * n, rows * n),
        );
    }
    (!drafts.is_empty()).then_some(drafts)
}

tessera_lower::rule!("npu_hc_mix", propose, lacks = LACKS);
