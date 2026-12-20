//! Whole up/down matmul pairs on owned rows.

use super::{compact, weight_of};
use tessera_graph::{Composite, Graph, Op, Placement, Region, Row, Stage, View};

/// Region nodes reading owned rows: `cone` and whole ups.
pub(super) fn own_readers(
    g: &Graph,
    r: &Region,
    ups: &[bool],
    cone: Option<&[bool]>,
) -> Option<Vec<bool>> {
    let (start, end) = (r.start.0 as usize, r.end.0 as usize);
    let up = |i: usize| {
        let n = &g.nodes[i];
        r.kind == Composite::Moe
            && n.op == Op::Matmul
            && (n.args[0].0 as usize) < start
            && weight_of(g, n.args[1]).is_some_and(|w| ups[w as usize])
    };
    let keep: Vec<bool> = (start..end)
        .map(|i| cone.is_some_and(|c| c[i - start]) || up(i))
        .collect();
    (cone.is_some() || keep.contains(&true)).then_some(keep)
}

/// Replicates split up/down pairs in MoE regions, returning up weights.
pub(super) fn unshard_pairs(g: &mut Graph, owned_attn: &mut Vec<bool>, on: bool) -> Vec<bool> {
    let mut ups = vec![false; g.weights.len()];
    if !on {
        return ups;
    }
    let mut readers = vec![Vec::new(); g.nodes.len()];
    let mut uses = vec![0usize; g.weights.len()];
    for (i, n) in g.nodes.iter().enumerate() {
        let through = matches!(n.op, Op::View(_)) && !matches!(n.op, Op::View(View::Concat));
        for &a in &n.args {
            readers[a.0 as usize].push(i);
            if !through && let Some(w) = weight_of(g, a) {
                uses[w as usize] += 1;
            }
        }
    }
    let mut is_out = vec![false; g.nodes.len()];
    for o in g.entries.iter().flat_map(|e| &e.outputs) {
        is_out[o.node.0 as usize] = true;
    }
    let sum = Op::Row(Row(vec![Stage::AllReduce]));
    let split_2d = |mm: usize, split: Placement| {
        let n = &g.nodes[mm];
        let w = (n.op == Op::Matmul)
            .then(|| weight_of(g, n.args[1]))
            .flatten()?;
        let ty = &g.weights[w as usize].ty;
        (ty.rank() == 2 && ty.placement == split).then_some(w)
    };
    // (sum, up weight, down weight)
    let mut pairs = Vec::new();
    for r in g.regions.iter().filter(|r| r.kind == Composite::Moe) {
        let (start, end) = (r.start.0 as usize, r.end.0 as usize);
        for s in (start..end).filter(|&s| g.nodes[s].op == sum) {
            let named =
                |q: &Region| q.named.is_some() && q.start.0 as usize <= s && s < q.end.0 as usize;
            let d = g.nodes[s].args[0].0 as usize;
            if d < start || is_out[d] || readers[d] != [s] || g.regions.iter().any(named) {
                continue;
            }
            let Some(wd) = split_2d(d, Placement::split(1)) else {
                continue;
            };
            let (mut x, mut next) = (g.nodes[d].args[0].0 as usize, d);
            let up = loop {
                let n = &g.nodes[x];
                if x < start || is_out[x] || readers[x].iter().any(|&u| u != next) {
                    break None;
                }
                if n.op == Op::Matmul {
                    break Some(x);
                }
                let unary = matches!(n.op, Op::Row(_))
                    && !n.args.is_empty()
                    && n.args.iter().all(|a| *a == n.args[0]);
                if !unary {
                    break None;
                }
                (next, x) = (x, n.args[0].0 as usize);
            };
            let Some(wu) = up
                .filter(|&u| (g.nodes[u].args[0].0 as usize) < start)
                .and_then(|u| split_2d(u, Placement::split(0)))
            else {
                continue;
            };
            pairs.push((s, wu, wd));
        }
    }
    // A weight replicates only if pairs cover every use.
    loop {
        let mut paired = vec![0usize; g.weights.len()];
        for &(_, wu, wd) in &pairs {
            paired[wu as usize] += 1;
            paired[wd as usize] += 1;
        }
        let before = pairs.len();
        pairs.retain(|&(_, wu, wd)| {
            [wu, wd]
                .iter()
                .all(|&w| paired[w as usize] == uses[w as usize])
        });
        if pairs.len() == before {
            break;
        }
    }
    if pairs.is_empty() {
        return ups;
    }
    let mut whole = vec![false; g.weights.len()];
    let mut drop = vec![false; g.nodes.len()];
    for &(s, wu, wd) in &pairs {
        (ups[wu as usize], drop[s]) = (true, true);
        (whole[wu as usize], whole[wd as usize]) = (true, true);
    }
    for (weight, _) in g.weights.iter_mut().zip(&whole).filter(|(_, w)| **w) {
        weight.ty.placement = Placement::Replicated;
    }
    for n in &mut g.nodes {
        if let Op::Weight(w) = n.op
            && whole[w as usize]
        {
            n.ty.placement = Placement::Replicated;
        }
    }
    compact(g, &drop, owned_attn);
    ups
}
