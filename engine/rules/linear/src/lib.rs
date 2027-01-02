//! Generated matmul kernels, registered as lowering rules.

mod balance;
mod dwconv;
mod group;
mod lanes;
mod picked;
mod product;
#[cfg(test)]
mod product_test;
mod site;
mod stacked;
mod thin;
mod tiled;
mod turned;

pub use balance::split_row_extents;
pub use dwconv::{DwSpec, dwconv_spec, find_dwconv};
pub use group::Projections;
pub use product::{Product, Variant};
pub use site::{
    BatchedSite, Epi, MatmulBase, MixSite, MmDims, check_mm_base, check_mm_base_f16,
    check_mm_base_with, epi_mid_bf16, gemv_epilogue, is_io, match_batched, match_cuda_site,
    match_epi_site, match_f16_site, match_mix, match_mm_site, match_trellis_site,
    peel_row_prefix_weight,
};
pub use stacked::blocks;
pub use tessera_device::{Dense, io, launch_args, trellis_form};
pub use tiled::{BF16, PARTS, SCHEDULES, Schedule, Tiled};
pub use turned::Turned;

use tessera_device::form_bf16;
use tessera_graph::{DimName, Op, Select, Stage};
use tessera_lower::module::Target;
use tessera_lower::{Compute, T, Term, Tree};

/// Emits only f32 values.
pub fn f32_only<K>(_: &K, form: &dyn tessera_lower::form::Load) -> bool {
    form.name() == "f32"
}

/// Knob target resolved against plan `Rows`, falling back to `fallback`.
pub fn plan_target<'a>(tree: &'a Tree<'_>, fallback: usize) -> Target<'a> {
    Target {
        rows: tree.size(DimName::Rows).unwrap_or(fallback as u64),
        chip: &tree.chip,
    }
}

/// True when `t` feeds a single fusible elementwise consumer.
fn has_fused_reader(tree: &tessera_lower::Tree, t: tessera_lower::T) -> bool {
    if tree.root(t) {
        return false;
    }
    let users = tree.users(t);
    let Some(&u) = users.first() else {
        return false;
    };
    if users.iter().any(|&v| v != u) {
        return false;
    }
    matches!(
        tree.node(u).term,
        tessera_lower::Term::Stage(
            tessera_graph::Stage::Add | tessera_graph::Stage::Mul | tessera_graph::Stage::Act(_)
        )
    )
}

/// Sibling MXFP8 matmuls sharing one input.
pub type SiblingGroup = (
    MatmulBase,
    Vec<(tessera_lower::T, tessera_lower::T, usize)>,
    bool,
);

/// Collects up to `cap` fused-reader MXFP8 sibling matmuls.
pub fn mxfp8_siblings_fused(
    tree: &tessera_lower::Tree,
    at: tessera_lower::T,
    min_n: usize,
    k_align: usize,
    cap: usize,
) -> Option<SiblingGroup> {
    mxfp8_siblings_with(tree, at, min_n, k_align, cap, true)
}
/// Collects up to `cap` (`0` unbounded) sibling MXFP8 matmuls.
pub fn mxfp8_siblings(
    tree: &tessera_lower::Tree,
    at: tessera_lower::T,
    min_n: usize,
    k_align: usize,
    cap: usize,
) -> Option<SiblingGroup> {
    mxfp8_siblings_with(tree, at, min_n, k_align, cap, false)
}

fn mxfp8_siblings_with(
    tree: &tessera_lower::Tree,
    at: tessera_lower::T,
    min_n: usize,
    k_align: usize,
    cap: usize,
    allow_fused: bool,
) -> Option<SiblingGroup> {
    let first = check_mm_base_with(tree, at, true, false)?.ok()?;
    let planar = first.form.name() == "mxfp8p";
    if (!planar && !io::mx8_weight(first.form))
        || (planar && !first.k.is_multiple_of(256))
        || first.x_mx8
        || first.n < min_n
        || !first.n.is_multiple_of(16)
        || !first.k.is_multiple_of(k_align)
        || (!allow_fused && has_fused_reader(tree, at))
    {
        return None;
    }
    let y_form = tree.node(at).form.name();
    let y_bf16 = matches!(y_form, "bf16");
    if !y_bf16 && y_form != "f32" {
        return None;
    }
    let want_c = tree.compute_at(at);
    let mut group = Vec::with_capacity(if cap == 0 { 4 } else { cap });
    group.push((at, first.w, first.n));
    let mut prev = None;
    for &t in tree.users(first.x).iter().rev() {
        if t.0 >= at.0 || Some(t) == prev {
            continue;
        }
        prev = Some(t);
        let Some(Ok(s)) = check_mm_base_with(tree, t, true, false) else {
            continue;
        };
        if s.x == first.x
            && s.m == first.m
            && s.k == first.k
            && s.x_bf16 == first.x_bf16
            && s.form.name() == first.form.name()
            && !s.x_mx8
            && s.n >= min_n
            && s.n.is_multiple_of(16)
            && tree.node(t).form.name() == y_form
            && tree.compute_at(t) == want_c
            && !tree.outputs.iter().any(|(o, _)| *o == t)
            && !tree.users(t).iter().any(|&u| u.0 > t.0 && u.0 < at.0)
            && (allow_fused || !has_fused_reader(tree, t))
        {
            group.push((t, s.w, s.n));
            if cap > 0 && group.len() == cap {
                break;
            }
        }
    }
    (group.len() >= 2).then_some((first, group, y_bf16))
}

/// Matched pre-gather row-interleaved MXFP8 activation metadata.
#[derive(Clone, Copy)]
pub struct FlatGatherMatch {
    pub x_own: T,
    pub local_m: usize,
    pub start_words: usize,
    pub total_words: usize,
    pub last_mx8: Option<T>,
    pub mx8_cnt: usize,
}

/// Matches a rank-gathered activation whose readers all consume flat MXFP8.
pub fn flat_gather_match(
    tree: &Tree,
    x_all: T,
    m: usize,
    k: usize,
    x_bf16: bool,
    min_rows: usize,
) -> Option<FlatGatherMatch> {
    let (ranks, rank, _) = tree.overlap_info(1024, 1, 1)?;
    if !k.is_multiple_of(512) || !m.is_multiple_of(ranks) || m < min_rows {
        return None;
    }
    if tree.outputs.iter().any(|&(o, _)| o == x_all) {
        return None;
    }
    let xnode = tree.node(x_all);
    if xnode.term != Term::Stage(Stage::GatherRows) || xnode.args.len() != 1 {
        return None;
    }
    let x_own = xnode.args[0];
    if tree.node(x_own).form.name() != xnode.form.name()
        || form_bf16(tree.node(x_own).form) != Some(x_bf16)
    {
        return None;
    }
    let local_m = m / ranks;
    if local_m == 0
        || tree.node(x_own).shape.first() != Some(&local_m)
        || tree.elements(x_own) != local_m.checked_mul(k)?
    {
        return None;
    }
    let row_words = k / 4 + k / 128;
    let local_words = local_m.checked_mul(row_words)?;
    let total_words = m.checked_mul(row_words)?;
    u32::try_from(local_words).ok()?;
    let start_words = rank.checked_mul(local_words)?;
    let readers = tree.readers_of(x_all);
    if readers.is_empty() {
        return None;
    }
    let (mut mx8_cnt, mut mx8_forms): (usize, Option<(&str, &str)>) = (0, None);
    let mut last_mx8: Option<T> = None;
    for u in readers {
        let n = tree.node(u);
        if n.term != Term::Op(Op::Matmul)
            || n.args.first() != Some(&x_all)
            || tree.compute_at(u) != Compute::Bf16
        {
            return None;
        }
        let &rhs = n.args.get(1)?;
        let rnode = tree.node(rhs);
        let is_mx8 = matches!(rnode.form.name(), "mxfp8" | "mxfp8p")
            && rnode
                .shape
                .first()
                .is_some_and(|&rn| rn >= 16 && rn.is_multiple_of(16));
        let is_mx4 = rnode.term == Term::Op(Op::Select(Select::Gather))
            && rnode.args.len() == 2
            && !tree
                .readers_of(u)
                .into_iter()
                .any(|v| matches!(tree.node(v).term, Term::Op(Op::Mix(_))))
            && rnode.args.first().is_some_and(|&w| {
                let wn = tree.node(w);
                matches!(wn.form.name(), "mxfp4" | "mxfp4p")
                    && wn.shape.len() == 3
                    && wn.shape[1].is_multiple_of(64)
                    && tree.elements(rnode.args[1]) >= wn.shape[0].saturating_mul(6)
            });
        if is_mx8 {
            let pair = (rnode.form.name(), n.form.name());
            if mx8_forms.is_some_and(|p| p != pair)
                || !matches!(pair.1, "bf16" | "f32")
                || tree.outputs.iter().any(|&(o, _)| o == u)
            {
                return None;
            }
            mx8_forms = Some(pair);
            mx8_cnt += 1;
            last_mx8 = Some(last_mx8.map_or(u, |p| if u.0 > p.0 { u } else { p }));
        } else if !is_mx4 {
            return None;
        }
    }
    if mx8_cnt != 0 && !(2..=4).contains(&mx8_cnt) {
        return None;
    }
    Some(FlatGatherMatch {
        x_own,
        local_m,
        start_words,
        total_words,
        last_mx8,
        mx8_cnt,
    })
}

/// True when `mat` belongs to a `flat_prep=2` multi-output sibling group.
pub fn flat_gather_multi_sibling(tree: &Tree, mat: T, min_rows: usize) -> bool {
    if tree.compute_at(mat) != Compute::Bf16 {
        return false;
    }
    let Some(Ok(b)) = check_mm_base_with(tree, mat, true, false) else {
        return false;
    };
    if b.x_mx8 || !matches!(b.form.name(), "mxfp8" | "mxfp8p") {
        return false;
    }
    let Some(fg) = flat_gather_match(tree, b.x, b.m, b.k, b.x_bf16, min_rows) else {
        return false;
    };
    if fg.mx8_cnt < 2
        || u16::try_from(b.m.div_ceil(128).saturating_mul(4)).is_err()
        || b.m
            .checked_mul(b.k)
            .and_then(|v| v.checked_mul(4))
            .is_none()
    {
        return false;
    }
    let Some(last) = fg.last_mx8 else {
        return false;
    };
    let Some((_, group, _)) = mxfp8_siblings_fused(tree, last, 16, 32, 4) else {
        return false;
    };
    let total_n: Option<usize> = group
        .iter()
        .try_fold(0usize, |a, &(_, _, n)| a.checked_add(n));
    let fits = total_n
        .and_then(|tn| b.m.checked_mul(tn)?.checked_mul(4))
        .is_some();
    fits && group.len() == fg.mx8_cnt && group.iter().any(|&(t, _, _)| t == mat)
}
