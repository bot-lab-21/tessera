//! Fused TMA-swizzled MXFP8 prefill prep: SwiGLU and prep chains.

use super::{
    CudaMxfp8Prep, PrefillSite, epi_supported, pick_site, pre_len, split_red_draft, ws128,
};
use tessera_device::form_bf16;
use tessera_graph::{Act, Stage};
use tessera_linear::io::{PrepSpec, mx8_weight};
use tessera_linear::{SiblingGroup, check_mm_base_with, match_mm_site, mxfp8_siblings};
use tessera_lower::{Draft, Read, T, Term, Tree};

fn match_clamp(tree: &Tree, t: T, lim: f32) -> Option<T> {
    let inner = (!tree.root(t)).then(|| tree.node(t).args[0])?;
    let ok = !tree.root(inner)
        && matches!(
            (&tree.node(t).term, &tree.node(inner).term),
            (Term::Stage(Stage::Max(lo)), Term::Stage(Stage::Min(hi)))
                | (Term::Stage(Stage::Min(hi)), Term::Stage(Stage::Max(lo)))
                if *lo == -lim && *hi == lim
        );
    ok.then_some(tree.node(inner).args[0])
}

fn match_swiglu(tree: &Tree, x: T, m: usize, k: usize) -> Option<(T, T, bool, f32)> {
    let &[a, b] = tree.inner(x, &Term::Stage(Stage::Mul))? else {
        return None;
    };
    let elems = m.checked_mul(k)?;
    for (g_silu, u_val) in [(a, b), (b, a)] {
        let Some(&[g_in]) = tree.inner(g_silu, &Term::Stage(Stage::Act(Act::Silu))) else {
            continue;
        };
        let (gate, up, lim) = match tree.node(g_in).term {
            Term::Stage(Stage::Min(lim)) if !tree.root(g_in) && lim.is_finite() && lim > 0.0 => {
                let Some(up) = match_clamp(tree, u_val, lim) else {
                    continue;
                };
                (tree.node(g_in).args[0], up, lim)
            }
            _ => (g_in, u_val, 0.0f32),
        };
        let same_sz = tree.elements(gate) == elems
            && tree.elements(up) == elems
            && tree.node(gate).shape == tree.node(up).shape;
        if let (true, Some(g_bf), Some(u_bf)) = (
            same_sz,
            form_bf16(tree.node(gate).form),
            form_bf16(tree.node(up).form),
        ) && g_bf == u_bf
        {
            return Some((gate, up, g_bf, lim));
        }
    }
    None
}

/// Reports whether `x` matches a fusible SwiGLU producer.
pub(super) fn has_swiglu(tree: &Tree, x: T, m: usize, k: usize) -> bool {
    match_swiglu(tree, x, m, k).is_some()
}

/// Fuses upstream SwiGLU into the TMA-swizzled MXFP8 prep launch.
pub(super) fn swiglu_draft(tree: &Tree, s: &PrefillSite) -> Option<Draft> {
    let (gate, up, x_bf16, limit) = match_swiglu(tree, s.b.x, s.b.m, s.b.k)?;
    let (m, k, evict) = (s.b.m, s.b.k, s.evict);
    let spec = PrepSpec {
        m,
        k,
        x_bf16,
        evict,
        min_blocks: s.prep_blk.min_blocks,
    };
    let kernel = CudaMxfp8Prep {
        spec,
        quads: s.prep_blk.quads,
        flat: 3,
        limit: limit.to_bits(),
    };
    Some(Draft::new(
        kernel,
        [Read::Node(gate), Read::Node(up)],
        pre_len(m, k),
    ))
}

/// Folds wide-residual RMSNorm into TMA-swizzled MXFP8 prep.
pub(super) fn wide_fold(
    tree: &Tree,
    x: T,
    outer_at: T,
    m: usize,
    k: usize,
    covered: &[T],
) -> Option<Draft> {
    let live = tree.outputs.iter().any(|(o, _)| *o == x) || tree.appends(x);
    let skip = !live && tree.readers_of(x).iter().all(|u| covered.contains(u));
    tessera_cuda_kernels::wide_norm_fold(tree, x, outer_at, (m, k, pre_len(m, k)), skip)
}

/// True when `t` feeds an epilogue `mxfp8_prefill` can fuse.
fn has_prefill_fused_reader(tree: &Tree, t: T) -> bool {
    if tree.root(t) || tree.node(t).form.name() != "f32" {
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
        Term::Stage(Stage::Add | Stage::Mul | Stage::Act(_))
    )
}

/// Collects sibling MXFP8 matmuls, allowing unfused BF16 sigmoid readers.
pub(super) fn prefill_siblings(tree: &Tree, at: T) -> Option<SiblingGroup> {
    if let Some(hit) = mxfp8_siblings(tree, at, 16, 32, 0) {
        return Some(hit);
    }
    let first = check_mm_base_with(tree, at, true, false)?.ok()?;
    let planar = first.form.name() == "mxfp8p";
    if (!planar && !mx8_weight(first.form))
        || (planar && !first.k.is_multiple_of(256))
        || first.x_mx8
        || first.n < 16
        || !first.n.is_multiple_of(16)
        || !first.k.is_multiple_of(32)
        || has_prefill_fused_reader(tree, at)
    {
        return None;
    }
    let y_form = tree.node(at).form.name();
    let y_bf16 = y_form == "bf16";
    if !y_bf16 && y_form != "f32" {
        return None;
    }
    let want_c = tree.compute_at(at);
    let key = (first.x, first.m, first.k, first.x_bf16, first.form.name());
    let mut seen = Vec::new();
    let mut group = vec![(at, first.w, first.n)];
    let sibs = tree.users(first.x).iter().rev().copied().filter_map(|t| {
        if t.0 >= at.0 || seen.contains(&t) {
            return None;
        }
        seen.push(t);
        let s = check_mm_base_with(tree, t, true, false)?.ok()?;
        let same = (s.x, s.m, s.k, s.x_bf16, s.form.name()) == key && !s.x_mx8;
        let shape_ok = s.n >= 16 && s.n.is_multiple_of(16);
        let form_ok = tree.node(t).form.name() == y_form && tree.compute_at(t) == want_c;
        let live_ok = !tree.outputs.iter().any(|(o, _)| *o == t)
            && !tree.users(t).iter().any(|&u| u.0 > t.0 && u.0 < at.0)
            && !has_prefill_fused_reader(tree, t);
        (same && shape_ok && form_ok && live_ok).then_some((t, s.w, s.n))
    });
    group.extend(sibs);
    (group.len() >= 2).then_some((first, group, y_bf16))
}

/// Fused TMA-swizzled prep chain paired with MXFP8 prefill matmul.
pub fn fused_prep_mm(
    tree: &Tree,
    at: T,
    make_prep: impl Fn(T, usize, usize) -> Option<Vec<Draft>>,
) -> Option<Vec<Draft>> {
    let mut out = Vec::new();
    let mut choices = 0usize;
    let mut add = |big: bool, pick: fn(&Tree, T) -> Option<PrefillSite>| -> Option<()> {
        let Some((mut s, epi)) = match_mm_site(tree, at, pick) else {
            return Some(());
        };
        if !epi_supported(tree, at, s.mat, &epi) {
            return Some(());
        }
        let preps = make_prep(s.b.x, s.b.m, s.b.k)?;
        let p = preps.len().checked_sub(1)?;
        s.inline_x = false;
        let mut emit = |ks: usize, preps: Vec<Draft>| {
            let c = choices;
            choices += 1;
            let eo = (ks == 1).then_some(&epi);
            let mut rd = vec![Read::Draft(p), Read::Node(s.b.w)];
            if ks == 1 {
                rd.extend(epi.other.into_iter().chain(epi.bias2).map(Read::Node));
            }
            let mm = ws128::mm_draft(&s, big, ks, eo, rd);
            out.extend(preps.into_iter().chain([mm]).map(|d| d.choice(c)));
            if ks > 1 {
                let st = [ks, s.strip[1]];
                let r = split_red_draft(true, s.b.m, s.b.n, st, &epi, p + 1, s.red_blk);
                out.push(r.choice(c));
            }
        };
        if s.ks > 1 {
            emit(1, preps.clone());
        }
        emit(s.ks, preps);
        Some(())
    };
    add(false, |tr, m| pick_site(tr, m, false))?;
    add(true, |tr, m| pick_site(tr, m, true))?;
    (!out.is_empty()).then_some(out)
}
