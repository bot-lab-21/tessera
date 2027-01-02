//! Shared IR matchers for Metal 4-stream mHC rules.

use tessera_composites::hyper::scale_bias;
use tessera_composites::sinkhorn::sinkhorn_chain;
use tessera_graph::{Act, Op, Stage, View};
use tessera_lower::form::{Load as Stored, bf16_flag, writable};
use tessera_lower::{T, Term, Tree};

pub(super) fn is_form(bf16: bool, f: &dyn Stored) -> bool {
    bf16_flag(f) == Some(bf16)
}

pub(super) fn bit_form(mask: u32, bit: u32, f: &dyn Stored) -> bool {
    is_form(((mask >> bit) & 1) != 0, f)
}

fn swaps_tail(order: &[u32], rank: usize) -> bool {
    rank >= 2
        && order.len() == rank
        && order[rank - 2] as usize == rank - 1
        && order[rank - 1] as usize == rank - 2
        && order[..rank - 2]
            .iter()
            .enumerate()
            .all(|(i, &ax)| ax as usize == i)
}

pub(super) fn peel_views(tree: &Tree, mut id: T, allow_expand: bool) -> T {
    while !tree.root(id) {
        match tree.node(id).term {
            Term::Op(Op::View(View::Reshape(_))) => id = tree.node(id).args[0],
            Term::Op(Op::View(View::Expand { .. })) if allow_expand => id = tree.node(id).args[0],
            _ => break,
        }
    }
    id
}

fn peel_last_slice(tree: &Tree, id: T, rows: usize, width: usize) -> (T, usize, usize) {
    if tree.root(id) {
        return (id, width, 0);
    }
    let n = tree.node(id);
    let Term::Op(Op::View(View::Slice {
        axis, ref start, ..
    })) = n.term
    else {
        return (id, width, 0);
    };
    let Some(off) = tree.eval(start).and_then(|v| usize::try_from(v).ok()) else {
        return (id, width, 0);
    };
    let parent = n.args[0];
    let ps = &tree.node(parent).shape;
    if n.shape.len() == ps.len()
        && axis as usize + 1 == ps.len()
        && n.shape[axis as usize] == width
        && let Some(&stride) = ps.last()
        && off.checked_add(width).is_some_and(|e| e <= stride)
        && tree.elements(parent) == rows * stride
        && u32::try_from(stride).is_ok()
        && u32::try_from(off).is_ok()
    {
        return (parent, stride, off);
    }
    (id, width, 0)
}

pub(super) fn pack_bf16(tree: &Tree, inputs: &[T], outputs: &[T]) -> Option<u32> {
    inputs
        .iter()
        .map(|&t| tree.node(t).form)
        .chain(outputs.iter().map(|&t| writable(tree.node(t).form)))
        .enumerate()
        .try_fold(0u32, |mask, (idx, form)| {
            Some(mask | (u32::from(bf16_flag(form)?) << idx))
        })
}

pub(super) struct PreNormSite {
    pub(super) pre: PreMixSite,
    pub(super) norm_w: T,
    pub(super) norm_eps: f32,
}

pub(super) fn match_pre_norm(tree: &Tree, at: T) -> Option<PreNormSite> {
    let end = tree.node(at);
    let Term::Stage(Stage::RmsNorm { eps: norm_eps }) = end.term else {
        return None;
    };
    let [mix_id, w_id] = end.args[..] else {
        return None;
    };
    if tree.root(mix_id) || tree.readers_of(mix_id).len() != 1 {
        return None;
    }
    let pre = match_pre_mix(tree, mix_id)?;
    let gain = peel_views(tree, w_id, true);
    if tree.node(gain).shape != [pre.dim] {
        return None;
    }
    Some(PreNormSite {
        pre,
        norm_w: gain,
        norm_eps,
    })
}

pub(super) struct PreMixSite {
    pub(super) hyper: T,
    pub(super) src: T,
    pub(super) dim: usize,
    pub(super) rows: usize,
    pub(super) stride: usize,
    pub(super) off: usize,
    pub(super) eps: f32,
}

pub(super) fn match_pre_mix(tree: &Tree, at: T) -> Option<PreMixSite> {
    let end = tree.node(at);
    let Term::Op(Op::Mix(axis)) = end.term else {
        return None;
    };
    let [hyper_id, w_id] = end.args[..] else {
        return None;
    };
    let hs = &tree.node(hyper_id).shape;
    let rank = hs.len();
    if rank < 2 || axis as usize != rank - 2 || hs[rank - 2] != 4 {
        return None;
    }
    let dim = hs[rank - 1];
    if dim == 0 || !dim.is_multiple_of(4) {
        return None;
    }
    let rows: usize = hs[..rank - 2].iter().product();
    if rows == 0
        || tree.elements(hyper_id) != rows * 4 * dim
        || tree.elements(at) != rows * dim
        || tree.elements(w_id) != rows * 4
    {
        return None;
    }
    let (sig_id, eps) = if !tree.root(w_id)
        && let Term::Stage(Stage::Shift(e)) = tree.node(w_id).term
    {
        (tree.node(w_id).args[0], e)
    } else {
        (w_id, 0.0)
    };
    if tree.root(sig_id) || tree.node(sig_id).term != Term::Stage(Stage::Act(Act::Sigmoid)) {
        return None;
    }
    let (src, stride, off) = peel_last_slice(tree, tree.node(sig_id).args[0], rows, 4);
    Some(PreMixSite {
        hyper: hyper_id,
        src,
        dim,
        rows,
        stride,
        off,
        eps,
    })
}

pub(super) struct SinkhornSite {
    pub(super) src: T,
    pub(super) rows: usize,
    pub(super) iters: usize,
    pub(super) span: (usize, usize),
    pub(super) eps: f32,
}

pub(super) fn match_sinkhorn(tree: &Tree, at: T) -> Option<SinkhornSite> {
    let (sm_in, iters, eps) = sinkhorn_chain(tree, at)?;
    let end = tree.node(at);
    let rows: usize = end.shape[..end.shape.len() - 2].iter().product();
    let raw = peel_views(tree, sm_in, false);
    let (src, stride, off) = peel_last_slice(tree, raw, rows, 16);
    Some(SinkhornSite {
        src,
        rows,
        iters,
        span: (stride, off),
        eps,
    })
}

fn expand_along(tree: &Tree, id: T, axis_want: usize) -> Option<T> {
    let n = (!tree.root(id)).then(|| tree.node(id))?;
    match n.term {
        Term::Op(Op::View(View::Expand { axis, .. })) if axis as usize == axis_want => {
            Some(peel_views(tree, n.args[0], false))
        }
        _ => None,
    }
}

fn peel_post_gate(tree: &Tree, post: T, rows: usize) -> (T, usize, usize, f32, bool) {
    let (sig_id, sc) = if !tree.root(post)
        && let Term::Stage(Stage::Scale(s)) = tree.node(post).term
    {
        (tree.node(post).args[0], s)
    } else {
        (post, 1.0)
    };
    if !tree.root(sig_id) && tree.node(sig_id).term == Term::Stage(Stage::Act(Act::Sigmoid)) {
        let (src, stride, off) = peel_last_slice(tree, tree.node(sig_id).args[0], rows, 4);
        return (src, stride, off, sc, true);
    }
    let (src, stride, off) = peel_last_slice(tree, post, rows, 4);
    (src, stride, off, 1.0, false)
}

pub(super) struct PostMixSite {
    pub(super) hyper: T,
    pub(super) y: T,
    pub(super) post_src: T,
    pub(super) post_span: (usize, usize),
    pub(super) post_scale: f32,
    pub(super) post_sig: bool,
    pub(super) comb_src: T,
    pub(super) sh: Option<(usize, (usize, usize), f32)>,
    pub(super) dim: usize,
    pub(super) rows: usize,
}

pub(super) fn match_post_mix(tree: &Tree, at: T) -> Option<PostMixSite> {
    let end = tree.node(at);
    let rank = end.shape.len();
    if end.term != Term::Stage(Stage::Add) || rank < 2 || end.shape[rank - 2] != 4 {
        return None;
    }
    let dim = end.shape[rank - 1];
    if dim == 0 || !dim.is_multiple_of(4) {
        return None;
    }
    let rows: usize = end.shape[..rank - 2].iter().product();
    let [a, b] = end.args[..] else { return None };
    let (hyper, comb_t, y, post) = [(a, b), (b, a)].into_iter().find_map(|(m_id, s_id)| {
        let mn = (!tree.root(m_id)).then(|| tree.node(m_id))?;
        let sn = (!tree.root(s_id)).then(|| tree.node(s_id))?;
        if mn.term != Term::Op(Op::Matmul) || sn.term != Term::Stage(Stage::Mul) {
            return None;
        }
        let [comb_t, h_id] = mn.args[..] else {
            return None;
        };
        let cs = &tree.node(comb_t).shape;
        if cs.len() != rank || cs[rank - 2..] != [4, 4] || tree.elements(comb_t) != rows * 16 {
            return None;
        }
        let hn = (!tree.root(h_id)).then(|| tree.node(h_id))?;
        let Term::Op(Op::View(View::Permute(ref order))) = hn.term else {
            return None;
        };
        if !swaps_tail(order, rank) {
            return None;
        }
        let hyper = hn.args[0];
        let hs = &tree.node(hyper).shape;
        if hs.len() != rank || hs[rank - 2..] != [4, dim] || tree.elements(hyper) != rows * 4 * dim
        {
            return None;
        }
        let [sa, sb] = sn.args[..] else { return None };
        let (y, post) = [(sa, sb), (sb, sa)].into_iter().find_map(|(yc, pc)| {
            let y = expand_along(tree, yc, rank - 2)?;
            let p = expand_along(tree, pc, rank - 1)?;
            (tree.elements(y) == rows * dim && tree.elements(p) == rows * 4).then_some((y, p))
        })?;
        Some((hyper, comb_t, y, post))
    })?;
    let (post_src, stride, off, post_scale, post_sig) = peel_post_gate(tree, post, rows);
    let (comb_src, sh) = if !tree.root(comb_t)
        && let Some(sh) = match_sinkhorn(tree, comb_t)
        && sh.rows == rows
    {
        (sh.src, Some((sh.iters, sh.span, sh.eps)))
    } else {
        (comb_t, None)
    };
    Some(PostMixSite {
        hyper,
        y,
        post_src,
        post_span: (stride, off),
        post_scale,
        post_sig,
        comb_src,
        sh,
        dim,
        rows,
    })
}

pub(super) fn match_scale_bias(tree: &Tree, at: T) -> Option<(T, T, T, usize)> {
    let m = scale_bias(tree, at)?;
    let fits = m.span == 4 && tree.node(m.base).shape == [24] && tree.node(m.scale).shape == [3];
    fits.then(|| (m.mixes, m.scale, m.base, tree.elements(at) / 24))
}

pub(super) struct RmsProjSite {
    pub(super) x_id: T,
    pub(super) w_id: T,
    pub(super) scale: T,
    pub(super) base: T,
    pub(super) rows: usize,
    pub(super) depth: usize,
    pub(super) eps: f32,
    pub(super) w_bf16: bool,
}

pub(super) fn match_rms_proj(tree: &Tree, at: T) -> Option<RmsProjSite> {
    let (proj, scale, base, rows) = match_scale_bias(tree, at)?;
    if rows == 0 || u32::try_from(rows).is_err() || tree.root(proj) {
        return None;
    }
    let mm = tree.node(proj);
    if mm.term != Term::Op(Op::Matmul) {
        return None;
    }
    let [rms_id, w_id] = mm.args[..] else {
        return None;
    };
    if !tree.leaf(w_id) {
        return None;
    }
    let w_bf16 = bf16_flag(tree.node(w_id).form)?;
    let [24, depth] = tree.node(w_id).shape[..] else {
        return None;
    };
    if depth == 0 || !depth.is_multiple_of(8) || u32::try_from(depth).is_err() || tree.root(rms_id)
    {
        return None;
    }
    let Term::Stage(Stage::Rms { eps }) = tree.node(rms_id).term else {
        return None;
    };
    let x_id = peel_views(tree, tree.node(rms_id).args[0], false);
    if tree.elements(x_id) != rows * depth {
        return None;
    }
    Some(RmsProjSite {
        x_id,
        w_id,
        scale,
        base,
        rows,
        depth,
        eps,
        w_bf16,
    })
}
