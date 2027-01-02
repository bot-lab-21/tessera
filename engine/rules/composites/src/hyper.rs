//! Matchers for hyper-connections with any number of streams.

use crate::sinkhorn::swaps_tail;
use tessera_graph::{Act, Op, Stage, View};
use tessera_lower::{T, Term, Tree};

/// Strips unshared reshapes and expands above `t`.
pub fn strip_broadcast_views(tree: &Tree, mut t: T) -> T {
    while !tree.root(t)
        && matches!(
            tree.node(t).term,
            Term::Op(Op::View(View::Reshape(_) | View::Expand { .. }))
        )
    {
        t = tree.node(t).args[0];
    }
    t
}

/// Both orders of the two arguments of a node.
fn orders(args: &[T]) -> Option<[(T, T); 2]> {
    let &[a, b] = args else {
        return None;
    };
    Some([(a, b), (b, a)])
}

/// The input of an unshared swap of two last axes.
fn unswapped(tree: &Tree, t: T) -> Option<T> {
    let node = tree.node(t);
    let Term::Op(Op::View(View::Permute(order))) = &node.term else {
        return None;
    };
    (!tree.root(t) && swaps_tail(order, node.shape.len())).then(|| node.args[0])
}

/// `base + y * w`, with one `y` for all streams.
#[derive(Clone, Copy, Debug)]
pub struct Residual {
    pub base: T,
    pub y: T,
    pub w: T,
}

/// Matches the residual injection into `[.., count, inner]` at `at`.
pub fn residual(tree: &Tree, at: T) -> Option<Residual> {
    let node = tree.node(at);
    let axis = node.shape.len().checked_sub(2)?;
    if node.term != Term::Stage(Stage::Add) {
        return None;
    }
    let (count, inner) = (node.shape[axis], node.shape[axis + 1]);
    let outer: usize = node.shape[..axis].iter().product();
    // The source of an unshared expand of `along`.
    let source = |t: T, along: usize| {
        let n = tree.node(t);
        let Term::Op(Op::View(View::Expand { axis, .. })) = n.term else {
            return None;
        };
        let from = n.args[0];
        let one = tree.node(from).shape.get(along) == Some(&1);
        let same = !tree.root(t) && n.shape == node.shape && axis as usize == along;
        (same && one).then(|| tree.strip_reshapes(from))
    };
    for (base, product) in orders(&node.args)? {
        let Some(factors) = tree.inner(product, &Term::Stage(Stage::Mul)) else {
            continue;
        };
        if tree.node(base).shape != node.shape || tree.node(product).shape != node.shape {
            continue;
        }
        for (y, w) in orders(factors)? {
            let (Some(y), Some(w)) = (source(y, axis), source(w, axis + 1)) else {
                continue;
            };
            if tree.elements(y) == outer * inner && tree.elements(w) == outer * count {
                return Some(Residual { base, y, w });
            }
        }
    }
    None
}

/// Matches `comb @ streams` at `at`. Returns `comb` and the streams.
pub fn mixed_streams(tree: &Tree, at: T) -> Option<(T, T)> {
    let &[comb, swapped] = tree.inner(at, &Term::Op(Op::Matmul))? else {
        return None;
    };
    let streams = unswapped(tree, swapped)?;
    let shape = &tree.node(streams).shape;
    let axis = shape.len().checked_sub(2)?;
    let square = [&shape[..=axis], &shape[axis..=axis]].concat();
    (tree.node(comb).shape[..] == square[..] && tree.node(at).shape == *shape)
        .then_some((comb, streams))
}

/// `mag * sigmoid(rate * x) + shift`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Squash {
    pub rate: f32,
    pub mag: f32,
    pub shift: f32,
}

/// Stream weights: `count` columns of `src` from `start`.
#[derive(Clone, Copy, Debug)]
pub struct Gates {
    pub src: T,
    /// Columns of `src`.
    pub stride: usize,
    pub start: usize,
    /// The function of the columns, if any.
    pub squash: Option<Squash>,
}

/// The input and function of an unshared sigmoid chain.
pub fn squashed(tree: &Tree, t: T) -> Option<(T, Squash)> {
    let mut at = tree.strip_reshapes(t);
    let mut scalar = |want: fn(&Stage) -> Option<f32>, none: f32| {
        let node = tree.node(at);
        let Term::Stage(stage) = &node.term else {
            return none;
        };
        match want(stage).filter(|_| !tree.root(at)) {
            Some(value) => {
                at = tree.strip_reshapes(node.args[0]);
                value
            }
            None => none,
        }
    };
    let scale = |s: &Stage| match s {
        Stage::Scale(v) => Some(*v),
        _ => None,
    };
    let shifted = |s: &Stage| match s {
        Stage::Shift(v) => Some(*v),
        _ => None,
    };
    let shift = scalar(shifted, 0.0);
    let mag = scalar(scale, 1.0);
    at = tree.strip_reshapes(tree.inner(at, &Term::Stage(Stage::Act(Act::Sigmoid)))?[0]);
    let (from, rate) = match tree.node(at).term {
        Term::Stage(Stage::Scale(rate)) if !tree.root(at) => {
            (tree.strip_reshapes(tree.node(at).args[0]), rate)
        }
        _ => (at, 1.0),
    };
    Some((from, Squash { rate, mag, shift }))
}

/// Reads the `[rows, count]` weights at `w` from their source.
pub fn gates(tree: &Tree, w: T, rows: usize, count: usize) -> Gates {
    let (from, squash) = match squashed(tree, w) {
        Some((from, squash)) => (from, Some(squash)),
        None => (w, None),
    };
    let whole = Gates {
        src: from,
        stride: count,
        start: 0,
        squash,
    };
    match sliced(tree, from, rows) {
        Some((src, stride, start)) if !tree.root(from) => Gates {
            src,
            stride,
            start,
            ..whole
        },
        _ => whole,
    }
}

/// The source, columns and start of a row slice.
fn sliced(tree: &Tree, t: T, rows: usize) -> Option<(T, usize, usize)> {
    let node = tree.node(t);
    let Term::Op(Op::View(View::Slice { axis, start, .. })) = &node.term else {
        return None;
    };
    let (src, last) = (node.args[0], node.shape.len() - 1);
    let stride = tree.node(src).shape[last];
    let start = usize::try_from(tree.eval(start)?).ok()?;
    let fits = *axis as usize == last && tree.elements(src) == rows * stride;
    fits.then_some((src, stride, start))
}

/// `mixes * scale + base`, where `span` columns share one scale.
#[derive(Clone, Copy, Debug)]
pub struct ScaleBias {
    pub mixes: T,
    pub scale: T,
    pub base: T,
    /// Columns of each scale. The last scale has the rest.
    pub span: usize,
}

/// Splits a binary stage into `(main, vector)` by vector length.
pub fn split_vec(tree: &Tree, args: &[T], len: usize) -> Option<(T, T)> {
    orders(args)?
        .into_iter()
        .find(|&(_, vector)| tree.node(vector).shape[..] == [len])
}

/// `mixes` and `scale` of columns with `scales` equal spans.
pub fn scaled_spans(tree: &Tree, at: T, scales: usize) -> Option<(T, T)> {
    let reshaped = |t: T| {
        let node = tree.node(t);
        let is = matches!(node.term, Term::Op(Op::View(View::Reshape(_))));
        (is && !tree.root(t)).then(|| node.args[0])
    };
    let inside = reshaped(at)?;
    let swapped = unswapped(tree, inside);
    let args = tree.inner(swapped.unwrap_or(inside), &Term::Stage(Stage::Mul))?;
    let (main, scale) = split_vec(tree, args, scales)?;
    let main = match swapped {
        Some(_) => unswapped(tree, main)?,
        None => main,
    };
    let mixes = reshaped(main)?;
    (tree.elements(mixes) == tree.elements(at)).then_some((mixes, scale))
}

/// The scales and span of a concat of expanded elements.
fn expanded_scales(tree: &Tree, t: T) -> Option<(T, usize)> {
    let mut rest = strip_broadcast_views(tree, t);
    let mut parts = Vec::new();
    while tree.node(rest).term == Term::Op(Op::View(View::Concat)) {
        let &[left, right] = &tree.node(rest).args[..] else {
            return None;
        };
        parts.push(right);
        rest = left;
    }
    parts.push(rest);
    parts.reverse();
    let (mut from, span) = (None, *tree.node(rest).shape.first()?);
    for (i, &part) in parts.iter().enumerate() {
        let node = tree.node(part);
        let Term::Op(Op::View(View::Expand { axis: 0, .. })) = node.term else {
            return None;
        };
        let (src, _, start) = sliced(tree, node.args[0], 1)?;
        let whole = node.shape[..] == [span] || (i + 1 == parts.len() && node.shape.len() == 1);
        let one = tree.elements(node.args[0]) == 1;
        if !whole || !one || start != i || *from.get_or_insert(src) != src {
            return None;
        }
    }
    let src = from?;
    if tree.node(src).shape[..] != [parts.len()] {
        return None;
    }
    let plain = match tree.node(src).term {
        Term::Stage(Stage::Scale(v)) if (v - 1.0).abs() < 1e-6 => tree.node(src).args[0],
        _ => src,
    };
    Some((plain, span))
}

/// Matches `mixes * scale + base` on the last axis at `at`.
pub fn scale_bias(tree: &Tree, at: T) -> Option<ScaleBias> {
    let node = tree.node(at);
    let columns = *node.shape.last()?;
    if node.term != Term::Stage(Stage::Add) {
        return None;
    }
    for (scaled, base) in orders(&node.args)? {
        let base = strip_broadcast_views(tree, base);
        if tree.node(base).shape[..] != [columns] {
            continue;
        }
        if let Some(factors) = tree.inner(scaled, &Term::Stage(Stage::Mul)) {
            for (mixes, scale) in orders(factors)? {
                if tree.elements(mixes) == tree.elements(at)
                    && let Some((scale, span)) = expanded_scales(tree, scale)
                {
                    return Some(ScaleBias {
                        mixes,
                        scale,
                        base,
                        span,
                    });
                }
            }
        }
    }
    None
}
