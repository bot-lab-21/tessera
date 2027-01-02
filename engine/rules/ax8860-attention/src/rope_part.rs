//! Fused leading partial RoPE with slice, norm, and append.

use crate::BEAT_BYTES;
use crate::rope_util::{
    ROPE_COMMON_AXK, byte_bf16_words, exact_offset, rope_step_table, turn_words,
};
use tessera_ax8860_axk::{
    AxKernel, Axk, Const, INT_MATH_AXK, KeptKernel, KeptOut, LACKS, fp32_flag, pick_cores,
};
use tessera_graph::{Op, Pairs, Stage, View};
use tessera_lower::form::{Load as Stored, plain};
use tessera_lower::{Draft, T, Term, Tree, plan_target};

const STEP: usize = 16;
const MAX_KEPT_ROWS: usize = 1 << 23;

tessera_lower::knob_table! {
    kernel "ax8860_rope_part" as RopePartTune;
    // Partial-RoPE rows processed per tile on each core.
    row_tile = 32, knob 1..=1024;
    // Batch rows required before splitting across cores.
    core_rows = 4, knob 1..=1024;
    // Upper bound on active cores for partial RoPE.
    max_cores = 4, knob 1..=4;
    // Pass count threshold to emit a segment loop.
    loop_blocks = 2, knob 2..=64;
}

static KERNEL: Axk = Axk::including(
    include_str!("rope_part.axk"),
    &[
        ("int_math.axk", INT_MATH_AXK),
        ("byte_ids.axk", include_str!("byte_ids.axk")),
        ("rope_common.axk", ROPE_COMMON_AXK),
    ],
);

#[derive(Clone, Copy)]
struct PartMatch {
    base: T,
    positions: T,
    batch: usize,
    heads: usize,
    dim: usize,
    rotary: usize,
    turned: usize,
    theta: f32,
}

#[derive(Clone, Copy)]
struct NormSpec {
    src: T,
    weight: Option<T>,
    eps: f32,
    plus_one: bool,
}

#[derive(Clone, Copy)]
struct SliceSpec {
    src: T,
    mode: usize,
    stride: usize,
    offset: usize,
}

#[derive(Clone, Copy)]
struct AppendSpec {
    slots: T,
    slots_n: usize,
    context: usize,
    ring: bool,
}

fn half_turns(rotary: usize, turned: usize, theta: f32) -> Vec<i32> {
    let full = turn_words(rotary, rotary, turned, theta, true);
    let half = rotary / 2;
    let mut out = Vec::with_capacity(6 * half);
    for d in 0..6 {
        out.extend_from_slice(&full[d * rotary..d * rotary + half]);
    }
    out
}

fn unshared_last_slice(tree: &Tree, t: T, want_start: usize) -> Option<(T, usize)> {
    if tree.leaf(t) || tree.output(t) || tree.readers_of(t).len() != 1 {
        return None;
    }
    let node = tree.node(t);
    let last = node.shape.len().checked_sub(1)?;
    let Term::Op(Op::View(View::Slice {
        axis, ref start, ..
    })) = node.term
    else {
        return None;
    };
    if axis as usize != last || tree.eval(start) != Some(want_start as u64) {
        return None;
    }
    Some((node.args[0], node.shape[last]))
}

fn match_part_rope(tree: &Tree, at: T) -> Option<PartMatch> {
    let node = tree.node(at);
    let Term::Op(Op::View(View::Concat)) = node.term else {
        return None;
    };
    if node.args.len() != 2 {
        return None;
    }
    let [rot_t, back_t] = [node.args[0], node.args[1]];
    if tree.leaf(rot_t) || tree.output(rot_t) || tree.readers_of(rot_t).len() != 1 {
        return None;
    }
    let rot_node = tree.node(rot_t);
    let Term::Stage(Stage::Rope {
        theta,
        pairs: Pairs::Halves,
        turned,
    }) = rot_node.term
    else {
        return None;
    };
    if !theta.is_finite() || theta <= 0.0 || rot_node.args.len() != 2 {
        return None;
    }
    let [front_t, positions] = [rot_node.args[0], rot_node.args[1]];
    if tree.node(positions).form.name() != "u32" {
        return None;
    }
    let (base_f, rotary) = unshared_last_slice(tree, front_t, 0)?;
    let (base_b, nope) = unshared_last_slice(tree, back_t, rotary)?;
    if base_f != base_b || tree.node(base_f).shape != node.shape {
        return None;
    }
    let dim = rotary + nope;
    if rotary < STEP || !rotary.is_multiple_of(STEP) || nope < STEP || !nope.is_multiple_of(STEP) {
        return None;
    }
    let batch = tree.elements(positions);
    let total = tree.elements(base_f);
    let heads = total.checked_div(batch.checked_mul(dim)?)?;
    if batch == 0 || heads == 0 || batch * heads * dim != total {
        return None;
    }
    let turned = turned.map_or(rotary / 2, |v| v as usize);
    Some(PartMatch {
        base: base_f,
        positions,
        batch,
        heads,
        dim,
        rotary,
        turned,
        theta,
    })
}

fn peel_weight_1d(tree: &Tree, mut t: T, dim: usize) -> Option<T> {
    while !tree.leaf(t) {
        match tree.node(t).term {
            Term::Op(Op::View(View::Reshape(_) | View::Expand { .. })) => {
                t = tree.node(t).args[0];
            }
            _ => break,
        }
    }
    let shape = &tree.node(t).shape;
    if tree.elements(t) == dim && shape.last() == Some(&dim) {
        Some(t)
    } else {
        None
    }
}

fn match_part_norm(tree: &Tree, base: T, dim: usize) -> Option<NormSpec> {
    if tree.leaf(base) || tree.output(base) || tree.readers_of(base).len() != 2 {
        return None;
    }
    let node = tree.node(base);
    if node.shape.last() != Some(&dim) {
        return None;
    }
    let spec = match node.term {
        Term::Stage(Stage::RmsNorm { eps }) => NormSpec {
            src: node.args[0],
            weight: node.args.get(1).copied(),
            eps,
            plus_one: false,
        },
        Term::Stage(Stage::Rms { eps }) => NormSpec {
            src: node.args[0],
            weight: None,
            eps,
            plus_one: false,
        },
        Term::Stage(Stage::Add) if node.args.len() == 2 => {
            let [a, b] = [node.args[0], node.args[1]];
            let try_pair = |r: T, mul: T| -> Option<NormSpec> {
                if tree.leaf(mul) || tree.output(mul) || tree.readers_of(mul).len() != 1 {
                    return None;
                }
                if tree.leaf(r) || tree.output(r) || tree.readers_of(r).len() != 2 {
                    return None;
                }
                let Term::Stage(Stage::Rms { eps }) = tree.node(r).term else {
                    return None;
                };
                let mul_n = tree.node(mul);
                if mul_n.term != Term::Stage(Stage::Mul) || mul_n.args.len() != 2 {
                    return None;
                }
                let w_view = if mul_n.args[0] == r {
                    mul_n.args[1]
                } else if mul_n.args[1] == r {
                    mul_n.args[0]
                } else {
                    return None;
                };
                let weight = peel_weight_1d(tree, w_view, dim)?;
                Some(NormSpec {
                    src: tree.node(r).args[0],
                    weight: Some(weight),
                    eps,
                    plus_one: true,
                })
            };
            try_pair(a, b).or_else(|| try_pair(b, a))?
        }
        _ => return None,
    };
    if !spec.eps.is_finite() || spec.eps <= 0.0 || tree.elements(spec.src) != tree.elements(base) {
        return None;
    }
    if let Some(w) = spec.weight
        && tree.elements(w) != dim
    {
        return None;
    }
    Some(spec)
}

fn match_part_slice(
    tree: &Tree,
    src: T,
    batch: usize,
    heads: usize,
    dim: usize,
    want_readers: usize,
) -> Option<SliceSpec> {
    if tree.leaf(src) || tree.output(src) || tree.readers_of(src).len() != want_readers {
        return None;
    }
    let check = |sl: T, want_len: usize, mode: usize, expected_rows: usize| -> Option<SliceSpec> {
        let node = tree.node(sl);
        let last = node.shape.len().checked_sub(1)?;
        let Term::Op(Op::View(View::Slice {
            axis, ref start, ..
        })) = node.term
        else {
            return None;
        };
        if axis as usize != last || node.shape[last] != want_len {
            return None;
        }
        let offset = usize::try_from(tree.eval(start)?).ok()?;
        let raw = node.args[0];
        fp32_flag(plain(tree.node(raw).form))?;
        let stride = *tree.node(raw).shape.last()?;
        if stride < offset.checked_add(want_len)?
            || !offset.is_multiple_of(STEP)
            || !stride.is_multiple_of(STEP)
            || tree.elements(raw) != expected_rows.checked_mul(stride)?
        {
            return None;
        }
        Some(SliceSpec {
            src: raw,
            mode,
            stride,
            offset,
        })
    };
    if let Some(hit) = check(src, dim, 1, batch.checked_mul(heads)?) {
        return Some(hit);
    }
    if matches!(tree.node(src).term, Term::Op(Op::View(View::Reshape(_)))) {
        let inner = tree.node(src).args[0];
        if !tree.leaf(inner) && !tree.output(inner) && tree.readers_of(inner).len() == 1 {
            return check(inner, heads.checked_mul(dim)?, 2, batch);
        }
    }
    None
}

fn kernel_name(norm: bool, sliced: bool, append: bool) -> &'static str {
    match (norm, sliced, append) {
        (false, false, false) => "ax8860_rope_part",
        (true, false, false) => "ax8860_norm_rope_part",
        (false, true, false) => "ax8860_slice_rope_part",
        (true, true, false) => "ax8860_slice_norm_rope_part",
        (false, false, true) => "ax8860_rope_part_append",
        (true, false, true) => "ax8860_norm_rope_part_append",
        (false, true, true) => "ax8860_slice_rope_part_append",
        (true, true, true) => "ax8860_slice_norm_rope_part_append",
    }
}

fn build_draft(
    tree: &Tree,
    at: T,
    m: PartMatch,
    norm: Option<NormSpec>,
    slice: Option<SliceSpec>,
    app: Option<AppendSpec>,
) -> Option<Draft> {
    let x_raw = slice.map_or_else(|| norm.map_or(m.base, |n| n.src), |s| s.src);
    let (x_form, out_form) = (plain(tree.node(x_raw).form), plain(tree.node(at).form));
    let (fx, fo) = (fp32_flag(x_form)?, fp32_flag(out_form)?);
    let pos_form = tree.node(m.positions).form;
    let mut from = vec![x_raw, m.positions];
    let mut reads: Vec<&'static dyn Stored> = vec![x_form, pos_form];
    let (slots_n, context, ring, use_at) = if let Some(a) = app {
        from.push(a.slots);
        reads.push(tree.node(a.slots).form);
        let row_bytes = m.heads * m.dim * (2 + 2 * fo);
        let at_ok = exact_offset(a.slots_n * a.context, row_bytes);
        (
            a.slots_n,
            a.context,
            usize::from(a.ring),
            usize::from(at_ok),
        )
    } else {
        (1, 1, 0, 0)
    };
    let mut consts = vec![
        (
            "turn_words",
            Const::Words(half_turns(m.rotary, m.turned, m.theta)),
        ),
        ("byte_bf16", Const::Words(byte_bf16_words())),
    ];
    let (weighted, plus_one, fp32_w) = if let Some(n) = norm {
        consts.push(("inv_dim", Const::Value(1.0 / m.dim as f32)));
        consts.push(("eps_val", Const::Value(n.eps)));
        if let Some(w) = n.weight {
            let wf = plain(tree.node(w).form);
            let fw = fp32_flag(wf)?;
            from.push(w);
            reads.push(wf);
            (1, usize::from(n.plus_one), fw)
        } else {
            (0, 0, 0)
        }
    } else {
        (0, 0, 0)
    };
    let (slice_mode, src_stride, src_off) = match slice {
        Some(s) => (s.mode, s.stride, s.offset),
        None => (0, m.dim, 0),
    };
    let tune = RopePartTune::at(&tree.knobs, plan_target(tree, m.batch));
    let cores = if app.is_some() {
        1
    } else {
        pick_cores(m.batch, tune.core_rows(), tune.max_cores())
    };
    let base_params = [
        ("n_cores", cores),
        ("batch", m.batch),
        ("heads", m.heads),
        ("dim", m.dim),
        ("rotary", m.rotary),
        ("slice_mode", slice_mode),
        ("src_stride", src_stride),
        ("src_off", src_off),
        ("fp32_x", fx),
        ("fp32_out", fo),
        ("norm", usize::from(norm.is_some())),
        ("weighted", weighted),
        ("plus_one", plus_one),
        ("fp32_w", fp32_w),
        ("append", usize::from(app.is_some())),
        ("slots", slots_n),
        ("context", context),
        ("ring", ring),
        ("use_at", use_at),
    ];
    let own = m.batch.div_ceil(cores);
    let max_tile = if app.is_some() { 256 } else { usize::MAX };
    let mut tile = own.min(tune.row_tile()).min(max_tile).max(1);
    let x_row_bytes = if slice_mode == 2 {
        src_stride * (2 + 2 * fx)
    } else {
        m.heads * src_stride * (2 + 2 * fx)
    };
    let out_row_bytes = m.heads * m.dim * (2 + 2 * fo);
    let end_ok = [x_row_bytes, 4, out_row_bytes].iter().all(|&st| {
        m.batch
            .checked_mul(st)
            .is_some_and(|b| b <= i32::MAX as usize)
    });
    let (text, passes) = loop {
        let can_loop = end_ok && app.is_none() && (own / tile) >= tune.loop_blocks();
        if can_loop
            && let Some((steps, max_passes)) =
                rope_step_table(cores, m.batch, tile, [x_row_bytes, 4, out_row_bytes])
        {
            let mut p = base_params.to_vec();
            p.extend([("use_loop", 1), ("max_passes", max_passes), ("rows", tile)]);
            let mut c = consts.clone();
            c.push(("step_words", Const::Words(steps)));
            if let Some(t) = KERNEL.exact_with(tree, &p, &c) {
                break (t, max_passes.max(1));
            }
        } else {
            let mut p = base_params.to_vec();
            p.extend([("use_loop", 0), ("max_passes", 1), ("rows", tile)]);
            if let Some(t) = KERNEL.exact_with(tree, &p, &consts) {
                break (t, 1);
            }
        }
        if tile == 1 {
            return None;
        }
        tile /= 2;
    };
    let out_len = m.batch * m.heads * m.dim;
    let base = AxKernel {
        name: kernel_name(norm.is_some(), slice.is_some(), app.is_some()),
        text,
        sizes: vec![m.batch, m.heads, m.dim, m.rotary],
        work: out_len,
        reads,
        writes: vec![out_form],
    };
    let kept = KeptKernel {
        base,
        kept_out: KeptOut::None,
        skip_tail: 0,
        passes: passes.into(),
        commit_text: None,
    };
    Some(Draft::new(kept, from, out_len))
}

fn propose_part(tree: &Tree, at: T, m: PartMatch, app: Option<AppendSpec>) -> Option<Vec<Draft>> {
    let mut drafts = vec![build_draft(tree, at, m, None, None, app)?];
    if let Some(sl) = match_part_slice(tree, m.base, m.batch, m.heads, m.dim, 2)
        && let Some(d) = build_draft(tree, at, m, None, Some(sl), app)
    {
        drafts.push(d.choice(1));
    }
    if let Some(norm) = match_part_norm(tree, m.base, m.dim) {
        if let Some(d) = build_draft(tree, at, m, Some(norm), None, app) {
            drafts.push(d.choice(2));
        }
        if let Some(sl) = match_part_slice(tree, norm.src, m.batch, m.heads, m.dim, 1)
            && let Some(d) = build_draft(tree, at, m, Some(norm), Some(sl), app)
        {
            drafts.push(d.choice(3));
        }
    }
    Some(drafts)
}

fn propose_append(tree: &Tree, at: T, index: u32) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let &[x, slots, positions] = &node.args[..] else {
        return None;
    };
    let inner = tree.strip_reshapes(x);
    if tree.root(inner) {
        return None;
    }
    let m = match_part_rope(tree, inner)?;
    let (_, layout, context) = tree.kept_layout(index)?;
    let ring = match layout.name() {
        "ring" => true,
        "dense" => false,
        _ => return None,
    };
    let slots_n = *node.shape.first()?;
    let width = m.heads.checked_mul(m.dim)?;
    let valid = node.shape.len() >= 2
        && slots_n > 0
        && context > 0
        && slots_n.checked_mul(context)? <= MAX_KEPT_ROWS
        && m.positions == positions
        && m.batch == 1
        && node.shape[2..].iter().product::<usize>() == width
        && tree.elements(x) == m.batch.checked_mul(width)?
        && node.form.bytes(width).is_multiple_of(BEAT_BYTES)
        && tree.node(slots).form.name() == "u32"
        && tree.node(positions).form.name() == "u32";
    if !valid {
        return None;
    }
    let app = AppendSpec {
        slots,
        slots_n,
        context,
        ring,
    };
    propose_part(tree, at, m, Some(app))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.lanes != STEP {
        return None;
    }
    let node = tree.node(at);
    if let Term::Op(Op::Append(index)) = node.term {
        return propose_append(tree, at, index);
    }
    let m = match_part_rope(tree, at)?;
    propose_part(tree, at, m, None)
}

tessera_lower::rule!("ax8860_rope_part", propose, lacks = LACKS);
