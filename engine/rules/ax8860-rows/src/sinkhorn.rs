//! Sinkhorn normalization of 4x4 matrices in one kernel.

use tessera_ax8860_axk::{AxKernel, Axk, Const, LACKS, fp32_flag};
use tessera_composites::sinkhorn::sinkhorn_chain;
use tessera_graph::{Op, View};
use tessera_lower::{Draft, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::new(include_str!("sinkhorn.axk"));
static LINES: Axk = Axk::new(include_str!("sinkhorn_lines.axk"));
const CELLS: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_sinkhorn" as SinkhornTune;
    tile = 512, knob 1..=u32::MAX as u64;
    core_rows = 64, knob 1..=u32::MAX as u64;
    max_cores = 4, knob 1..=4;
    // Most matrices with a line for each matrix row.
    lines = 8, knob 0..=u32::MAX as u64;
}

/// The input and start of a last-axis slice.
fn last_slice(tree: &Tree, t: T) -> Option<(T, usize)> {
    let n = tree.node(t);
    let Term::Op(Op::View(View::Slice { axis, start, .. })) = &n.term else {
        return None;
    };
    (*axis as usize + 1 == n.shape.len()).then_some((n.args[0], tree.eval(start)? as usize))
}

/// Whether the sums include eps. `None` if mixed.
fn padded(tree: &Tree, at: T, steps: usize) -> Option<bool> {
    let (mut cur, mut pads) = (at, 0);
    for _ in 0..steps {
        let mut sum = cur;
        if let Some((whole, _)) = last_slice(tree, cur) {
            sum = tree.node(whole).args[0];
            pads += 1;
        }
        let swapped = tree.node(sum).args[0];
        cur = tree.node(swapped).args[0];
    }
    (pads == 0 || pads == steps).then_some(pads > 0)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (input, iters, eps) = sinkhorn_chain(tree, at)?;
    let steps = 2 * iters - 1;
    let padded = padded(tree, at, steps)?;
    let len = tree.elements(at);
    let rows = len / CELLS;
    if rows == 0 {
        return None;
    }
    let flat = tree.strip_reshapes(input);
    let wide = (!tree.root(flat)).then(|| last_slice(tree, flat)).flatten();
    let (x, offset) = match wide {
        Some((x, start)) if tree.node(flat).shape.last() == Some(&CELLS) => (x, start),
        _ => (flat, 0),
    };
    let stride = tree.elements(x) / rows;
    let (x_form, out_form) = (tree.node(x).form, tree.node(at).form);
    let tune = SinkhornTune::at(&tree.knobs, plan_target(tree, rows));
    let cores = crate::pick_cores(rows, tune.core_rows(), tune.max_cores());
    let params = [
        ("rows", rows),
        ("stride", stride),
        ("offset", offset),
        ("steps", steps),
        ("padded", usize::from(padded)),
        ("fp32_x", fp32_flag(x_form)?),
        ("fp32_out", fp32_flag(out_form)?),
    ];
    let consts = [("eps", Const::Value(eps))];
    let most = tune.tile().min(rows.div_ceil(cores));
    let split = [&params[..], &[("n_cores", cores)]].concat();
    let mut texts = vec![KERNEL.largest_with(tree, &split, &consts, "tile", most)?.0];
    if rows <= tune.lines() && offset.is_multiple_of(4) && stride.is_multiple_of(4) {
        texts.extend(LINES.exact_with(tree, &params, &consts));
    }
    let drafts = texts.into_iter().enumerate().map(|(way, text)| {
        let kernel = AxKernel {
            name: "ax8860_sinkhorn",
            text,
            sizes: vec![rows, steps],
            work: len * steps,
            reads: vec![x_form],
            writes: vec![out_form],
        };
        Draft::new(kernel, [x], len).choice(way)
    });
    Some(drafts.collect())
}

tessera_lower::rule!("ax8860_sinkhorn", propose, lacks = LACKS);
