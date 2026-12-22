//! Pick norms from block means on owned rows.

use super::weight_of;
use crate::shard::{open, retype_node};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use tessera_graph::{
    Act, DimExpr, Graph, Node, NodeId, Numerics, Op, PathSeg, Placement, Row, Shape, Stage,
    TypeError, View,
};

/// Columns per block mean, from `ranks:own_sketch`. Zero is off.
static OWN_SKETCH: AtomicU32 = AtomicU32::new(0);

/// Whether unsigned partials sketch too, from `ranks:own_sketch_bare`.
static OWN_SKETCH_BARE: AtomicBool = AtomicBool::new(false);

/// Sets the block width. `bare` adds unsigned partials.
pub fn set_own_sketch(block: u32, bare: bool) {
    assert!(
        block == 0 || block.is_power_of_two(),
        "ranks:own_sketch={block} needs a power of two"
    );
    OWN_SKETCH.store(block, Ordering::Relaxed);
    OWN_SKETCH_BARE.store(bare, Ordering::Relaxed);
}

/// Whether `ranks:own_sketch` is on.
pub(super) fn on() -> bool {
    OWN_SKETCH.load(Ordering::Relaxed) != 0
}

/// A wide sum with one pick mix as reader.
struct Site {
    part: usize,
    /// The sign weight that turned `part`, if one did.
    signs: Option<NodeId>,
    sum: usize,
    rms: usize,
    mul: usize,
    mix: usize,
    eps: f32,
    width: u64,
}

fn row(stage: Stage) -> Op {
    Op::Row(Row(vec![stage]))
}

/// Wide partial sums with one pick mix as reader.
fn sites(g: &Graph, block: u64, bare: bool) -> Vec<Site> {
    let mut readers = vec![Vec::new(); g.nodes.len()];
    for (i, n) in g.nodes.iter().enumerate() {
        for &a in &n.args {
            readers[a.0 as usize].push(i);
        }
    }
    let mut is_out = vec![false; g.nodes.len()];
    for o in g.entries.iter().flat_map(|e| &e.outputs) {
        is_out[o.node.0 as usize] = true;
    }
    let sole = |i: usize| (!is_out[i] && readers[i].len() == 1).then(|| readers[i][0]);
    let signs = |id: NodeId| {
        weight_of(g, id).is_some_and(|w| {
            let w = &g.weights[w as usize];
            w.ty.rank() == 1 && matches!(w.path.last(), Some(PathSeg::Field(f)) if f == "signs_out")
        })
    };
    let mut found = Vec::new();
    for (sum, n) in g.nodes.iter().enumerate() {
        if n.op != row(Stage::AllReduce) || n.ty.rank() != 3 {
            continue;
        }
        let part = n.args[0].0 as usize;
        let p = &g.nodes[part];
        let signed = p.op == row(Stage::Mul) && p.args.len() == 2 && signs(p.args[1]);
        if p.ty.placement != Placement::Partial || sole(part) != Some(sum) || !(signed || bare) {
            continue;
        }
        let Some(rms) = sole(sum) else {
            continue;
        };
        let Op::Row(Row(stages)) = &g.nodes[rms].op else {
            continue;
        };
        let [Stage::Rms { eps }] = &stages[..] else {
            continue;
        };
        let Some(mul) = sole(rms) else {
            continue;
        };
        let m = &g.nodes[mul];
        if m.op != row(Stage::Mul) || m.args.len() != 2 || m.args[0].0 as usize != rms {
            continue;
        }
        let Some(mix) = sole(mul) else {
            continue;
        };
        let x = &g.nodes[mix];
        let mixes = x.op == Op::Mix(1) && x.args[0].0 as usize == mul && !is_out[mix];
        if !mixes || x.args[1].0 as usize >= sum {
            continue;
        }
        let width = n.ty.shape.0[2].value(&g.dims, &|_| None);
        let Some(width) = width.filter(|w| w.is_multiple_of(block)) else {
            continue;
        };
        // A region holds the whole site or nothing.
        let whole = g.regions.iter().all(|r| {
            let (a, b) = (r.start.0 as usize, r.end.0 as usize);
            (a <= part && mix < b)
                || b <= part
                || mix < a
                || (r.named.is_some() && a == rms && b == mix + 1)
        });
        if whole {
            found.push(Site {
                part,
                signs: signed.then(|| p.args[1]),
                sum,
                rms,
                mul,
                mix,
                eps: *eps,
                width,
            });
        }
    }
    found
}

/// Rewrites one site. Nodes from the sum on move up.
fn rewrite(g: &mut Graph, s: &Site, block: u64) -> Result<(), TypeError> {
    let id = |i: usize| NodeId(i as u32);
    g.regions
        .retain(|r| !(r.named.is_some() && r.start == id(s.rms) && r.end == id(s.mix + 1)));
    let like = g.nodes[s.part].ty.clone();
    let num = g.nodes[s.sum].numerics;
    let put =
        |g: &mut Graph, at: &mut usize, op: Op, args: Vec<NodeId>, numerics: Option<Numerics>| {
            let node = Node {
                op,
                args,
                ty: like.clone(),
                numerics,
            };
            open(g, id(*at), node);
            *at += 1;
            id(*at - 1)
        };
    // Signed runs are read before their turn.
    let plain = s
        .signs
        .filter(|_| block > 1)
        .map(|_| g.nodes[s.part].args[0]);
    // The mix of partials sums across ranks.
    let mut at = s.mix + 1;
    let mut narrow = put(g, &mut at, row(Stage::AllReduce), vec![id(s.mix)], num);
    // The sign turn moves past the narrow sum.
    if let (Some(_), Some(signs)) = (plain, s.signs) {
        narrow = put(g, &mut at, row(Stage::Mul), vec![narrow, signs], None);
    }
    for n in &mut g.nodes[at..] {
        n.args
            .iter_mut()
            .filter(|a| **a == id(s.mix))
            .for_each(|a| *a = narrow);
    }
    for o in g.regions.iter_mut().flat_map(|r| &mut r.outputs) {
        if *o == id(s.mix) {
            *o = narrow;
        }
    }
    // Per-pick scales from the summed sketch.
    let gates = g.nodes[s.mix].args[1];
    g.nodes[s.mul].args[0] = plain.unwrap_or(id(s.part));
    g.nodes[s.rms] = Node {
        op: row(Stage::Mul),
        args: vec![id(s.sum), id(s.sum)],
        ty: like.clone(),
        numerics: None,
    };
    let mut at = s.rms + 1;
    let whole = Numerics {
        wire: None,
        ..num.unwrap_or_default()
    };
    let mut scale = put(g, &mut at, Op::Mean(2), vec![id(s.rms)], Some(whole));
    // Block means square to one block-th of the mean square.
    let mut maps = vec![Stage::Shift(s.eps), Stage::Act(Act::Rsqrt)];
    if block > 1 {
        maps.insert(0, Stage::Scale(block as f32));
    }
    for stage in maps {
        scale = put(g, &mut at, row(stage), vec![scale], None);
    }
    let scales = put(g, &mut at, row(Stage::Mul), vec![gates, scale], None);
    let moved = at - (s.rms + 1);
    g.nodes[s.mix + moved].args[1] = scales;
    // Block means of the partial before its sign turn.
    let mut at = s.sum;
    if block > 1 {
        let lead = like.shape.0[..2].iter().cloned();
        // Runs take neighbours, one value a block.
        let tail = [s.width / block, block].map(DimExpr::Const);
        let shaped = Op::View(View::Reshape(Shape(lead.chain(tail).collect())));
        let split = match plain {
            // The turned partial has no reader left.
            Some(before) => {
                g.nodes[s.part] = Node {
                    op: shaped,
                    args: vec![before],
                    ty: like.clone(),
                    numerics: None,
                };
                id(s.part)
            }
            None => put(g, &mut at, shaped, vec![id(s.part)], None),
        };
        let means = put(g, &mut at, Op::Mean(3), vec![split], Some(whole));
        g.nodes[at].args[0] = means;
    }
    let last = narrow.0 as usize + moved + (at - s.sum);
    for i in s.part..=last {
        retype_node(g, i)?;
    }
    Ok(())
}

/// Swaps wide pick-norm sums for signed block means.
pub(super) fn sketch_norms(g: &mut Graph) -> Result<(), TypeError> {
    let block = u64::from(OWN_SKETCH.load(Ordering::Relaxed));
    if block == 0 {
        return Ok(());
    }
    let found = sites(g, block, OWN_SKETCH_BARE.load(Ordering::Relaxed));
    for s in found.iter().rev() {
        rewrite(g, s, block)?;
    }
    for i in 0..g.regions.len() {
        let (start, end) = (g.regions[i].start, g.regions[i].end);
        g.regions[i].inputs = g.reads(start, end);
    }
    Ok(())
}
