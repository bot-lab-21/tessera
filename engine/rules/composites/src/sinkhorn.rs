//! Shared Sinkhorn-Knopp chain matcher for mHC rules.

use tessera_graph::{Op, Stage, View};
use tessera_lower::{T, Term, Tree};

/// Peels one bare or padded Sinkhorn row step.
fn peel_sinkhorn_step(tree: &Tree, cur: T, rank: usize, c: usize) -> Option<(T, Option<f32>)> {
    let n = tree.node(cur);
    if n.shape.len() != rank {
        return None;
    }
    if n.term == Term::Stage(Stage::UnitSum) {
        return Some((n.args[0], None));
    }
    let Term::Op(Op::View(View::Slice {
        axis, ref start, ..
    })) = n.term
    else {
        return None;
    };
    if axis as usize != rank - 1 || tree.eval(start) != Some(0) || n.shape[rank - 1] != c {
        return None;
    }
    let us = n.args[0];
    if tree.root(us) || tree.node(us).term != Term::Stage(Stage::UnitSum) {
        return None;
    }
    let cat = tree.node(us).args[0];
    if tree.root(cat) || tree.node(cat).term != Term::Op(Op::View(View::Concat)) {
        return None;
    }
    let [x, pad] = tree.node(cat).args[..] else {
        return None;
    };
    let (xn, pn) = (tree.node(x), tree.node(pad));
    if tree.root(pad)
        || xn.shape.len() != rank
        || pn.shape.len() != rank
        || xn.shape[rank - 1] != c
        || pn.shape[rank - 1] != 1
    {
        return None;
    }
    let Term::Stage(Stage::Shift(pad_eps)) = pn.term else {
        return None;
    };
    let sc = pn.args[0];
    if tree.root(sc) || !matches!(tree.node(sc).term, Term::Stage(Stage::Scale(v)) if v == 0.0) {
        return None;
    }
    let sl0 = tree.node(sc).args[0];
    if tree.root(sl0) {
        return None;
    }
    let Term::Op(Op::View(View::Slice {
        axis: a0,
        start: ref s0,
        ..
    })) = tree.node(sl0).term
    else {
        return None;
    };
    (a0 as usize == rank - 1
        && tree.eval(s0) == Some(0)
        && tree.node(sl0).shape.len() == rank
        && tree.node(sl0).shape[rank - 1] == 1
        && tree.node(sl0).args[0] == x)
        .then_some((x, Some(pad_eps)))
}

fn is_output(tree: &Tree, id: T) -> bool {
    tree.outputs.iter().any(|&(out, _)| out == id)
}

/// Whether `order` swaps the last two axes alone.
pub fn swaps_tail(order: &[u32], rank: usize) -> bool {
    order.len() == rank
        && rank >= 2
        && order[rank - 2] as usize == rank - 1
        && order[rank - 1] as usize == rank - 2
        && order[..rank - 2]
            .iter()
            .enumerate()
            .all(|(i, &ax)| ax as usize == i)
}

/// Matches any square `c >= 2` Sinkhorn chain.
pub fn sinkhorn_square(tree: &Tree, at: T) -> Option<(T, usize, usize, f32, bool)> {
    let end = tree.node(at);
    let rank = end.shape.len();
    if rank < 2 {
        return None;
    }
    let c = end.shape[rank - 1];
    if c < 2 || end.shape[rank - 2] != c {
        return None;
    }
    let (mut cur, mut steps, mut pads, mut pad_eps) = (at, 0usize, 0usize, None::<f32>);
    while let Some((perm_id, pe)) = peel_sinkhorn_step(tree, cur, rank, c) {
        if cur != at && tree.root(cur) {
            return None;
        }
        if let Some(v) = pe {
            if !v.is_finite() || pad_eps.is_some_and(|p| (p - v).abs() > 1e-12) {
                return None;
            }
            pad_eps = Some(v);
            pads += 1;
        }
        let perm = tree.node(perm_id);
        let Term::Op(Op::View(View::Permute(ref order))) = perm.term else {
            return None;
        };
        if (pe.is_none() && tree.root(perm_id))
            || is_output(tree, perm_id)
            || !swaps_tail(order, rank)
        {
            return None;
        }
        cur = perm.args[0];
        steps += 1;
    }
    if steps == 0 || steps.is_multiple_of(2) || (pads != 0 && pads != steps) || tree.root(cur) {
        return None;
    }
    let Term::Stage(Stage::Shift(eps)) = tree.node(cur).term else {
        return None;
    };
    if !eps.is_finite() || pad_eps.is_some_and(|p| (p - eps).abs() > 1e-12) {
        return None;
    }
    let sm = tree.node(cur).args[0];
    if tree.root(sm) || tree.node(sm).term != Term::Stage(Stage::Softmax) {
        return None;
    }
    Some((tree.node(sm).args[0], c, steps.div_ceil(2), eps, pads > 0))
}

/// Matches a 4x4 Sinkhorn chain, returning input, iterations and eps.
pub fn sinkhorn_chain(tree: &Tree, at: T) -> Option<(T, usize, f32)> {
    let (input, c, iters, eps, _) = sinkhorn_square(tree, at)?;
    (c == 4).then_some((input, iters, eps))
}
