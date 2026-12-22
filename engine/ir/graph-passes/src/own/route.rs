//! MoE router cone on owned rows.

use super::owned;
use tessera_graph::{Composite, Graph, Op, Placement, Region, Select};

/// Router cone feeding `Select::TopK` when all router matmuls are replicated.
pub(super) fn moe_router_cone(g: &Graph, r: &Region) -> Option<Vec<bool>> {
    // The sketch routes on gathered rows.
    if r.kind != Composite::Moe || super::sketch::on() {
        return None;
    }
    let (start, end) = (r.start.0 as usize, r.end.0 as usize);
    let mut cone = vec![false; end - start];
    for i in (start..end).rev() {
        let is_top = matches!(g.nodes[i].op, Op::Select(Select::TopK { .. }));
        if !is_top && !cone[i - start] {
            continue;
        }
        cone[i - start] = true;
        for &a in &g.nodes[i].args {
            let ai = a.0 as usize;
            if ai >= start && ai < end {
                cone[ai - start] = true;
            }
        }
    }
    let mut has_own_mm = false;
    for i in start..end {
        if !cone[i - start] || g.nodes[i].op != Op::Matmul {
            continue;
        }
        if g.node(g.nodes[i].args[1]).ty.placement != Placement::Replicated {
            return None;
        }
        has_own_mm |= owned(g, g.nodes[i].args[0]);
    }
    has_own_mm.then_some(cone)
}
