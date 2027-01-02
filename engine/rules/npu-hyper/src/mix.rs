//! The mix of the streams before a block.

use crate::FILES;
use crate::layout::{Consts, Limits, Params, STEP, fit, gate_params, looped, squash_consts};
use tessera_ax8860_axk::{AxKernel, Axk, Const, LACKS, fp32_flag};
use tessera_composites::hyper::{Squash, gates, squashed, strip_broadcast_views};
use tessera_graph::{Op, Stage};
use tessera_lower::{Draft, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::including(include_str!("mix.axk"), FILES);

tessera_lower::knob_table! {
    kernel "npu_hc_mix" as MixTune;
    // Columns of one segment.
    tile_n = 65_536, knob 16..=65_536;
    // Rows of one segment.
    tile_m = 32, knob 1..=1024;
    // Fewer rows than this share the columns between cores.
    column_rows = 8, knob 1..=1024;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
    // TENG units that share the columns of a mix.
    parts = 2, knob 1..=4;
    // TENG units that share the streams in a gated mean.
    wide_parts = 4, knob 1..=4;
    // Widest row that a sum job reads.
    sum_n = 128, knob 16..=65_536;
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
    let parts = if wide {
        tune.wide_parts()
    } else {
        tune.parts()
    };
    m.params.extend([
        ("count", count),
        ("parts", parts),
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
    let built = (m.params, m.consts);
    let bytes = |t: T, width: usize| tree.node(t).form.bytes(width);
    let strides = [
        bytes(m.hyper, count * n),
        bytes(m.gates, m.stride),
        bytes(at, n),
    ];
    let full_rows = norm.is_some();
    let (text, passes) = fit(
        &KERNEL,
        tree,
        [rows, n],
        built,
        &limits,
        full_rows,
        &strides,
    )?;
    let kernel = AxKernel {
        name: "npu_hc_mix",
        text,
        sizes: vec![rows, count, n, usize::from(wide), reads.len()],
        work: rows * count * n,
        reads: reads.iter().map(|&t| tree.node(t).form).collect(),
        writes: vec![tree.node(at).form],
    };
    Some(vec![Draft::new(looped(kernel, passes), reads, rows * n)])
}

tessera_lower::rule!("npu_hc_mix", propose, lacks = LACKS);
