//! Graph matchers for fused hyper-connection pre-block sites.

use tessera_composites::hyper::{
    Gates, ScaleBias, Squash, gates, mixed_streams, residual, scale_bias, strip_broadcast_views,
};
use tessera_composites::sinkhorn::sinkhorn_square;
use tessera_graph::{Act, Op, Stage, View};
use tessera_lower::{T, Term, Tree};

use crate::layout::STEP;

/// Matched generic square Sinkhorn chain.
pub(crate) struct SinkMatch {
    pub(crate) out: T,
    pub(crate) proj: T,
    pub(crate) comb_user: T,
    pub(crate) comb_off: usize,
    pub(crate) c: usize,
    pub(crate) steps: usize,
    pub(crate) eps: f32,
    pub(crate) padded: bool,
}

/// Matched stream projection with optional RMS and scale-bias.
pub(crate) struct ProjMatch {
    pub(crate) out: T,
    pub(crate) hyper: T,
    pub(crate) hyper_child: T,
    pub(crate) w: T,
    pub(crate) rows: usize,
    pub(crate) k: usize,
    pub(crate) n: usize,
    pub(crate) rms: Option<f32>,
    pub(crate) scaled: Option<ScaleBias>,
}

/// Matched stream mix with optional RMS norm.
pub(crate) struct MixMatch {
    pub(crate) out: T,
    pub(crate) mix_op: T,
    pub(crate) hyper: T,
    pub(crate) c: usize,
    pub(crate) d: usize,
    pub(crate) rows: usize,
    pub(crate) gates: Gates,
    pub(crate) gate_arg: T,
    pub(crate) norm: Option<(T, f32)>,
}

/// Matched leading stream residual update producing `proj.hyper`.
pub(crate) struct UpdateMatch {
    pub(crate) out: T,
    pub(crate) hyper_prev: T,
    pub(crate) y: T,
    pub(crate) gates: Gates,
    pub(crate) comb: Option<T>,
    pub(crate) emit_h: bool,
}

/// Intermediate gate tail between projection and trigger node.
pub(crate) struct ExtraGate {
    pub(crate) out: T,
    pub(crate) start: usize,
    pub(crate) len: usize,
    pub(crate) squash: Option<Squash>,
}

/// Complete fused site ready for lowering.
pub(crate) struct PreSite {
    pub(crate) primary_mix: bool,
    pub(crate) sink: SinkMatch,
    pub(crate) proj: ProjMatch,
    pub(crate) mix: Option<MixMatch>,
    pub(crate) update: Option<UpdateMatch>,
    pub(crate) emit_proj: bool,
    pub(crate) extras: Vec<ExtraGate>,
}

fn is_output(tree: &Tree, id: T) -> bool {
    tree.outputs.iter().any(|&(out, _)| out == id)
}

/// Strips unshared reshapes, returning `(source, direct_child)`.
fn strip_reshapes_child(tree: &Tree, mut cur: T, mut parent: T) -> (T, T) {
    while !tree.root(cur) && matches!(tree.node(cur).term, Term::Op(Op::View(View::Reshape(_)))) {
        parent = cur;
        cur = tree.node(cur).args[0];
    }
    (cur, parent)
}

/// Matches a Sinkhorn chain of any square size `c >= 2`.
fn match_sinkhorn(tree: &Tree, at: T) -> Option<SinkMatch> {
    let (mut flat, c, iters, eps, padded) = sinkhorn_square(tree, at)?;
    let steps = 2 * iters - 1;
    let mut comb_user = at;
    while !tree.root(flat) && matches!(tree.node(flat).term, Term::Op(Op::View(View::Reshape(_)))) {
        comb_user = flat;
        flat = tree.node(flat).args[0];
    }
    let n = tree.node(flat);
    let (proj, comb_off) = match &n.term {
        Term::Op(Op::View(View::Slice { axis, start, .. }))
            if !tree.root(flat)
                && *axis as usize + 1 == n.shape.len()
                && n.shape.last() == Some(&(c * c)) =>
        {
            comb_user = flat;
            (n.args[0], usize::try_from(tree.eval(start)?).ok()?)
        }
        _ => (flat, 0),
    };
    if comb_user == at {
        let mut sm = tree.node(at).args[0];
        while tree.node(sm).term != Term::Stage(Stage::Softmax) {
            sm = tree.node(sm).args[0];
        }
        comb_user = sm;
    }
    Some(SinkMatch {
        out: at,
        proj,
        comb_user,
        comb_off,
        c,
        steps,
        eps,
        padded,
    })
}

/// Matches a hyper-connection projection at `at`.
fn match_proj(tree: &Tree, at: T) -> Option<ProjMatch> {
    let scaled = scale_bias(tree, at);
    let product = scaled.map_or(at, |m| tree.strip_reshapes(m.mixes));
    let &[x, w] = &tree.node(product).args[..] else {
        return None;
    };
    if tree.node(product).term != Term::Op(Op::Matmul) {
        return None;
    }
    if product != at && tree.root(product) {
        return None;
    }
    let [k, n] = tree.node(w).shape[..] else {
        return None;
    };
    let out_len = tree.elements(at);
    if k == 0 || n == 0 || out_len == 0 || tree.node(at).shape.last() != Some(&k) {
        return None;
    }
    let rows = out_len / k;
    let (inner, inner_child) = strip_reshapes_child(tree, x, product);
    let (x_src, hyper_child, rms) = match tree.node(inner).term {
        Term::Stage(Stage::Rms { eps })
            if !tree.root(inner) && tree.node(inner).shape.last() == Some(&n) =>
        {
            let (src, ch) = strip_reshapes_child(tree, tree.node(inner).args[0], inner);
            (src, ch, Some(eps))
        }
        _ => (inner, inner_child, None),
    };
    if tree.elements(x_src) != rows * n {
        return None;
    }
    Some(ProjMatch {
        out: at,
        hyper: x_src,
        hyper_child,
        w,
        rows,
        k,
        n,
        rms,
        scaled,
    })
}

/// Matches `Mix` with an optional trailing `RmsNorm`.
fn match_mix(tree: &Tree, at: T) -> Option<MixMatch> {
    let node = tree.node(at);
    let (mix_t, norm) = match (&node.term, &node.args[..]) {
        (Term::Stage(Stage::RmsNorm { eps }), &[x, gain]) if !tree.root(x) => {
            (x, Some((strip_broadcast_views(tree, gain), *eps)))
        }
        _ => (at, None),
    };
    let mn = tree.node(mix_t);
    let Term::Op(Op::Mix(axis)) = mn.term else {
        return None;
    };
    let &[hyper, gate_arg] = &mn.args[..] else {
        return None;
    };
    let shape = &tree.node(hyper).shape;
    let ax = axis as usize;
    let rows: usize = shape[..ax].iter().product();
    let c = *shape.get(ax)?;
    let d: usize = shape[ax + 1..].iter().product();
    if rows * c * d == 0 {
        return None;
    }
    if let Some((gain, _)) = norm {
        let ok =
            tree.elements(gain) == d && node.shape.last() == Some(&d) && d.is_multiple_of(STEP);
        if !ok {
            return None;
        }
    }
    let g = gates(tree, gate_arg, rows, c);
    Some(MixMatch {
        out: at,
        mix_op: mix_t,
        hyper,
        c,
        d,
        rows,
        gates: g,
        gate_arg,
        norm,
    })
}

/// Matches a leading residual stream update producing `proj.hyper`.
fn match_update(
    tree: &Tree,
    proj: &ProjMatch,
    mix: Option<&MixMatch>,
    c: usize,
    at: T,
) -> Option<UpdateMatch> {
    let h = proj.hyper;
    if h.0 >= at.0 || tree.leaf(h) {
        return None;
    }
    let res = residual(tree, h)?;
    let [lead @ .., count, d_len] = &tree.node(h).shape[..] else {
        return None;
    };
    let d = proj.n / c;
    if lead.iter().product::<usize>() != proj.rows || *count != c || *d_len != d {
        return None;
    }
    let mix_op = mix.map(|m| m.mix_op);
    let mut emit_h = is_output(tree, h);
    for &u in tree.users(h) {
        if u == proj.hyper_child || Some(u) == mix_op {
            continue;
        }
        if u.0 > at.0 {
            emit_h = true;
            continue;
        }
        return None;
    }
    let mixed = mixed_streams(tree, res.base);
    let hyper_prev = mixed.map_or(res.base, |(_, streams)| streams);
    let comb = mixed.map(|(cb, _)| cb);
    let u_gates = gates(tree, res.w, proj.rows, c);
    Some(UpdateMatch {
        out: h,
        hyper_prev,
        y: res.y,
        gates: u_gates,
        comb,
        emit_h,
    })
}

/// Finds a sibling `Mix` on `hyper` strictly before `at`.
fn find_mix(tree: &Tree, proj: &ProjMatch, c: usize, at: T) -> Option<MixMatch> {
    let d = proj.n / c;
    for &u in tree.users(proj.hyper) {
        if u.0 >= at.0 || !matches!(tree.node(u).term, Term::Op(Op::Mix(_))) {
            continue;
        }
        let cand = match tree.users(u) {
            [rn] if rn.0 < at.0
                && !tree.root(u)
                && matches!(tree.node(*rn).term, Term::Stage(Stage::RmsNorm { .. })) =>
            {
                *rn
            }
            _ => u,
        };
        if tree.users(cand).iter().any(|&v| v.0 <= at.0) {
            continue;
        }
        let Some(m) = match_mix(tree, cand) else {
            continue;
        };
        let ok = m.hyper == proj.hyper
            && m.c == c
            && m.d == d
            && m.rows == proj.rows
            && m.gates.src.0 < at.0
            && (m.gates.src != proj.out || m.gate_arg.0 < at.0);
        if ok {
            return Some(m);
        }
    }
    None
}

/// Finds a projection of `hyper` before `at`.
fn find_proj(tree: &Tree, mix: &MixMatch, at: T) -> Option<ProjMatch> {
    if mix.gates.src.0 < at.0
        && let Some(p) = match_proj(tree, mix.gates.src)
        && p.hyper == mix.hyper
        && p.rows == mix.rows
        && p.n == mix.c * mix.d
    {
        return Some(p);
    }
    let mut stack = vec![mix.hyper];
    let mut seen = Vec::new();
    while let Some(cur) = stack.pop() {
        if seen.contains(&cur) {
            continue;
        }
        seen.push(cur);
        for &u in tree.users(cur) {
            if u.0 >= at.0 {
                continue;
            }
            match tree.node(u).term {
                Term::Op(Op::View(View::Reshape(_))) | Term::Stage(Stage::Rms { .. }) => {
                    stack.push(u);
                }
                Term::Op(Op::Matmul) => {
                    let cand = walk_scale_bias(tree, u, at);
                    if let Some(p) = match_proj(tree, cand)
                        && p.hyper == mix.hyper
                        && p.rows == mix.rows
                        && p.n == mix.c * mix.d
                    {
                        return Some(p);
                    }
                }
                _ => {}
            }
        }
    }
    None
}

/// Follows an optional `mul -> add` scale-bias above a matmul.
fn walk_scale_bias(tree: &Tree, mm: T, at: T) -> T {
    if tree.root(mm) {
        return mm;
    }
    let mut cur = mm;
    for _ in 0..4 {
        let [u] = tree.users(cur) else {
            break;
        };
        if u.0 >= at.0 {
            break;
        }
        match tree.node(*u).term {
            Term::Op(Op::View(View::Reshape(_))) | Term::Stage(Stage::Mul | Stage::Add) => cur = *u,
            _ => break,
        }
        if tree.node(cur).term == Term::Stage(Stage::Add) {
            return cur;
        }
    }
    mm
}

/// Finds a Sinkhorn root below `at` from `proj`.
fn find_sinkhorn(tree: &Tree, proj: T, c: usize, at: T) -> Option<SinkMatch> {
    let mut stack = Vec::new();
    for &u in tree.users(proj) {
        if u.0 < at.0 {
            stack.push(u);
        }
    }
    let mut seen = Vec::new();
    while let Some(cur) = stack.pop() {
        if seen.contains(&cur) {
            continue;
        }
        seen.push(cur);
        if let Some(s) = match_sinkhorn(tree, cur)
            && s.proj == proj
            && s.c == c
            && tree.users(cur).iter().all(|&v| v.0 > at.0)
        {
            return Some(s);
        }
        for &u in tree.users(cur) {
            if u.0 < at.0 {
                let step = matches!(
                    tree.node(u).term,
                    Term::Op(Op::View(
                        View::Slice { .. } | View::Reshape(_) | View::Permute(_) | View::Concat
                    )) | Term::Stage(
                        Stage::Softmax | Stage::Shift(_) | Stage::UnitSum | Stage::Scale(_)
                    )
                );
                if step {
                    stack.push(u);
                }
            }
        }
    }
    None
}

/// Direct child of `proj` along the chain to `target`.
fn direct_child(tree: &Tree, proj: T, target: T) -> Option<T> {
    let mut cur = target;
    for _ in 0..8 {
        if cur == proj {
            return None;
        }
        let args = &tree.node(cur).args;
        if args.len() != 1 {
            return None;
        }
        if args[0] == proj {
            return Some(cur);
        }
        cur = args[0];
    }
    None
}

/// Peels an optional sigmoid chain and slice to `proj`.
fn peel_gate(tree: &Tree, tail: T, proj: T, rows: usize) -> Option<(usize, Option<Squash>)> {
    let mut cur = tail;
    let mut shift = 0.0f32;
    let mut mag = 1.0f32;
    let allow = |t: T| t == tail || !tree.root(t);
    if allow(cur)
        && let Term::Stage(Stage::Shift(v)) = tree.node(cur).term
    {
        shift = v;
        cur = tree.node(cur).args[0];
    }
    if allow(cur)
        && let Term::Stage(Stage::Scale(v)) = tree.node(cur).term
    {
        mag = v;
        cur = tree.node(cur).args[0];
    }
    let squash = if allow(cur) && tree.node(cur).term == Term::Stage(Stage::Act(Act::Sigmoid)) {
        cur = tree.node(cur).args[0];
        let rate = if allow(cur)
            && let Term::Stage(Stage::Scale(r)) = tree.node(cur).term
        {
            cur = tree.node(cur).args[0];
            r
        } else {
            1.0
        };
        Some(Squash { rate, mag, shift })
    } else if shift != 0.0 || mag != 1.0 {
        return None;
    } else {
        None
    };
    while allow(cur) && matches!(tree.node(cur).term, Term::Op(Op::View(View::Reshape(_)))) {
        cur = tree.node(cur).args[0];
    }
    let n = tree.node(cur);
    let Term::Op(Op::View(View::Slice { axis, start, .. })) = &n.term else {
        return None;
    };
    let last = n.shape.len().checked_sub(1)?;
    let off = usize::try_from(tree.eval(start)?).ok()?;
    let ok = allow(cur)
        && *axis as usize == last
        && n.args[0] == proj
        && tree.elements(proj).is_multiple_of(rows);
    ok.then_some((off, squash))
}

/// Collects intermediate gate tails between `proj` and `at`.
fn collect_extras(
    tree: &Tree,
    proj: &ProjMatch,
    comb_user: T,
    mix_user: Option<T>,
    at: T,
) -> Option<(bool, Vec<ExtraGate>)> {
    let mut emit_proj = is_output(tree, proj.out);
    let mut extras = Vec::new();
    for &u in tree.users(proj.out) {
        if u == comb_user || Some(u) == mix_user {
            continue;
        }
        if u.0 > at.0 {
            emit_proj = true;
            continue;
        }
        let mut tail = u;
        loop {
            if is_output(tree, tail) {
                break;
            }
            let [next] = tree.users(tail) else {
                break;
            };
            if next.0 >= at.0 {
                break;
            }
            let unary = matches!(
                tree.node(*next).term,
                Term::Stage(Stage::Act(Act::Sigmoid) | Stage::Scale(_) | Stage::Shift(_))
                    | Term::Op(Op::View(View::Reshape(_)))
            );
            if !unary {
                break;
            }
            tail = *next;
        }
        if tail.0 >= at.0 || tree.users(tail).iter().any(|&v| v.0 <= at.0) {
            return None;
        }
        // Defer to the downstream Mix on the same hyper tensor.
        let feeds_same_mix = tree.users(tail).iter().any(|&v| {
            matches!(tree.node(v).term, Term::Op(Op::Mix(_)))
                && tree.node(v).args.first() == Some(&proj.hyper)
        });
        if feeds_same_mix {
            return None;
        }
        let total = tree.elements(tail);
        if total == 0 || !total.is_multiple_of(proj.rows) {
            return None;
        }
        let len = total / proj.rows;
        let (start, squash) = peel_gate(tree, tail, proj.out, proj.rows)?;
        if start + len > proj.k {
            return None;
        }
        extras.push(ExtraGate {
            out: tail,
            start,
            len,
            squash,
        });
        emit_proj = true;
    }
    (extras.len() <= 2).then_some((emit_proj, extras))
}

/// Discovers a complete fused site anchored at `at`.
pub(crate) fn match_site(tree: &Tree, at: T) -> Option<PreSite> {
    if let Some(sink) = match_sinkhorn(tree, at) {
        let proj = match_proj(tree, sink.proj)?;
        if !proj.n.is_multiple_of(sink.c) || sink.comb_off + sink.c * sink.c > proj.k {
            return None;
        }
        let mix = find_mix(tree, &proj, sink.c, at);
        let mix_user = mix.as_ref().and_then(|m| {
            (m.gates.src == proj.out)
                .then(|| direct_child(tree, proj.out, m.gate_arg))
                .flatten()
        });
        let (emit_proj, extras) = collect_extras(tree, &proj, sink.comb_user, mix_user, at)?;
        let update = match_update(tree, &proj, mix.as_ref(), sink.c, at);
        return Some(PreSite {
            primary_mix: false,
            sink,
            proj,
            mix,
            update,
            emit_proj,
            extras,
        });
    }
    let mix = match_mix(tree, at)?;
    let proj = find_proj(tree, &mix, at)?;
    let sink = find_sinkhorn(tree, proj.out, mix.c, at)?;
    if sink.comb_off + mix.c * mix.c > proj.k {
        return None;
    }
    if mix.gates.src != proj.out && mix.gates.src.0 >= at.0 {
        return None;
    }
    let mix_user = (mix.gates.src == proj.out)
        .then(|| direct_child(tree, proj.out, mix.gate_arg))
        .flatten();
    let (emit_proj, extras) = collect_extras(tree, &proj, sink.comb_user, mix_user, at)?;
    let update = match_update(tree, &proj, Some(&mix), mix.c, at);
    Some(PreSite {
        primary_mix: true,
        sink,
        proj,
        mix: Some(mix),
        update,
        emit_proj,
        extras,
    })
}
