//! Products with the rows of a permuted tensor.

use tessera_ax8860_axk::{AxKernel, Axk, LACKS, is_bf16};
use tessera_graph::{Op, View};
use tessera_lower::{Draft, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::new(include_str!("mix_rows.axk"));
/// Alignment of a column tile in elements.
const N_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_mix_rows" as MixRowsTune;
    // Most rows of the source that one output row adds.
    max_k = 32, knob 1..=1024;
    // Most output rows of one batch.
    max_m = 64, knob 1..=1024;
    // Columns of one segment.
    tile_n = 2048, knob 16..=65536;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
}

/// The tensor before a permute of its last two axes.
fn unswapped(tree: &Tree, at: T) -> Option<T> {
    let node = tree.node(at);
    let Term::Op(Op::View(View::Permute(order))) = &node.term else {
        return None;
    };
    let lead = order.len().checked_sub(2)? as u32;
    let swapped = (0..lead).chain([lead + 1, lead]);
    order.iter().copied().eq(swapped).then_some(node.args[0])
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (a, r) = (node.args[0], unswapped(tree, *node.args.get(1)?)?);
    let (an, rn) = (tree.node(a), tree.node(r));
    let [lead @ .., k, n] = &rn.shape[..] else {
        return None;
    };
    let (batches, k, n) = (lead.iter().product::<usize>(), *k, *n);
    let tune = MixRowsTune::at(&tree.knobs, plan_target(tree, batches));
    let (a_len, out_len) = (tree.elements(a), tree.elements(at));
    if a_len == 0 || out_len == 0 || k > tune.max_k() || !a_len.is_multiple_of(batches * k) {
        return None;
    }
    let m = a_len / (batches * k);
    if m > tune.max_m() || out_len != batches * m * n {
        return None;
    }
    let fp32 = |form| is_bf16(form).map(|short| usize::from(!short));
    let forms = [fp32(an.form)?, fp32(rn.form)?, fp32(node.form)?];
    let by_columns = batches < tune.max_cores();
    let shared = if by_columns { n / N_STEP } else { batches };
    let cores = if tune.max_cores() == 4 && shared >= 4 {
        4
    } else {
        1
    };
    let columns = if by_columns { n.div_ceil(cores) } else { n };
    let params = [
        ("n_cores", cores),
        ("batches", batches),
        ("m", m),
        ("k", k),
        ("n", n),
        ("fp32_a", forms[0]),
        ("fp32_r", forms[1]),
        ("fp32_out", forms[2]),
        ("by_columns", usize::from(by_columns)),
    ];
    let mut tile = tune.tile_n().min(columns).next_multiple_of(N_STEP);
    let text = loop {
        let params = [&params[..], &[("tile_n", tile)]].concat();
        if let Some(text) = KERNEL.exact_with(tree, &params, &[]) {
            break text;
        }
        if tile == N_STEP {
            return None;
        }
        tile = (tile / 2).next_multiple_of(N_STEP);
    };
    let kernel = AxKernel {
        name: "ax8860_mix_rows",
        text,
        sizes: vec![batches, m, k, n, tile],
        work: out_len * k,
        reads: vec![an.form, rn.form],
        writes: vec![node.form],
    };
    Some(vec![Draft::new(kernel, [a, r], out_len)])
}

tessera_lower::rule!("ax8860_mix_rows", propose, lacks = LACKS);
