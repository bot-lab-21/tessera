//! Fused partial-RoPE tail with optional norm, permute, and append.

use crate::BEAT_BYTES;
use crate::rope_util::{ROPE_COMMON_AXK, core_split, dup_words, exact_offset, swap_words};
use tessera_ax8860_axk::{AxKernel, Axk, Const, IDS_AXK, INT_MATH_AXK, LACKS, fp32_flag};
use tessera_composites::rope_tail::{RopeTailMatch, match_rope_tail};
use tessera_graph::{Op, Stage, View};
use tessera_lower::form::{Load as Stored, plain};
use tessera_lower::{Draft, T, Term, Tree, plan_target};

const STEP: usize = 16;
const MAX_KEPT_ROWS: usize = 1 << 23;

tessera_lower::knob_table! {
    kernel "ax8860_rope_tail" as RopeTailTune;
    core_work = 4, knob 1..=1024;
    append_core_rows = 16, knob 1..=1024;
    core_elems = 1, knob 1..=1_048_576;
    max_cores = 4, knob 1..=4;
    row_tile = 64, knob 1..=256;
    head_tile = 16, knob 1..=64;
}

#[derive(Clone, Copy)]
struct NormSpec {
    src: T,
    weight: Option<T>,
    eps: f32,
}

#[derive(Clone, Copy)]
struct AppendSpec {
    slots: T,
    positions: T,
    slots_n: usize,
    context: usize,
    ring: bool,
}

/// Unshared RMS norm feeding a partial-RoPE tail input.
fn match_tail_norm(tree: &Tree, m: &RopeTailMatch, dim: usize) -> Option<NormSpec> {
    if !m.base_unshared || dim == 0 {
        return None;
    }
    let mut cur = m.x_t;
    if matches!(tree.node(cur).term, Term::Op(Op::View(View::Reshape(_)))) {
        let next = tree.node(cur).args[0];
        if tree.output(next) || tree.readers_of(next).len() != 1 {
            return None;
        }
        cur = next;
    }
    if tree.leaf(cur) || tree.output(cur) {
        return None;
    }
    let node = tree.node(cur);
    if node.shape.last() != Some(&dim) {
        return None;
    }
    let (src, weight, eps) = match node.term {
        Term::Stage(Stage::RmsNorm { eps }) => (node.args[0], node.args.get(1).copied(), eps),
        Term::Stage(Stage::Rms { eps }) => (node.args[0], None, eps),
        _ => return None,
    };
    if !eps.is_finite() || tree.elements(src) != tree.elements(m.x_t) {
        return None;
    }
    if let Some(w) = weight
        && tree.elements(w) != dim
    {
        return None;
    }
    Some(NormSpec { src, weight, eps })
}

static KERNEL: Axk = Axk::including(
    include_str!("rope_tail.axk"),
    &[
        ("ids.axk", IDS_AXK),
        ("int_math.axk", INT_MATH_AXK),
        ("rope_common.axk", ROPE_COMMON_AXK),
    ],
);

fn kernel_name(norm: bool, permute: bool, append: bool) -> &'static str {
    match (norm, permute, append) {
        (false, false, false) => "ax8860_rope_tail",
        (true, false, false) => "ax8860_norm_rope_tail",
        (false, true, false) => "ax8860_rope_tail_permute",
        (true, true, false) => "ax8860_norm_rope_tail_permute",
        (false, false, true) => "ax8860_rope_tail_append",
        (true, false, true) => "ax8860_norm_rope_tail_append",
        (_, true, true) => unreachable!(),
    }
}

fn build_draft(
    tree: &Tree,
    at: T,
    m: &RopeTailMatch,
    norm: Option<NormSpec>,
    app: Option<AppendSpec>,
    out_groups: usize,
) -> Option<Draft> {
    let (batch, heads, nope, half) = (m.rows.most(), m.heads, m.nope, m.half);
    let rope = 2 * half;
    let dim = nope + rope;
    if batch == 0
        || heads == 0
        || nope == 0
        || half == 0
        || out_groups == 0
        || !heads.is_multiple_of(out_groups)
        || !nope.is_multiple_of(STEP)
        || !half.is_multiple_of(STEP)
        || rope > 128
    {
        return None;
    }
    let cos_rows = tree.elements(m.cos).checked_div(half)?;
    let sin_rows = tree.elements(m.sin).checked_div(half)?;
    if cos_rows < m.cos_off.checked_add(batch)? || sin_rows < m.cos_off.checked_add(batch)? {
        return None;
    }
    let x_src = norm.map_or(m.x_t, |n| n.src);
    let (xf, cf, sf, of) = (
        tree.node(x_src).form,
        tree.node(m.cos).form,
        tree.node(m.sin).form,
        tree.node(at).form,
    );
    let (fx, fc, fs, fo) = (
        fp32_flag(xf)?,
        fp32_flag(cf)?,
        fp32_flag(sf)?,
        fp32_flag(of)?,
    );

    let mut from = vec![x_src, m.cos, m.sin];
    let mut reads: Vec<&'static dyn Stored> = vec![xf, cf, sf];
    let mut consts = vec![
        ("dup_words", Const::Words(dup_words(half))),
        ("swap_words", Const::Words(swap_words(rope, rope, false))),
    ];
    let (slots_n, context, ring, use_at) = if let Some(a) = app {
        from.push(a.slots);
        from.push(a.positions);
        reads.push(tree.node(a.slots).form);
        reads.push(tree.node(a.positions).form);
        let row_bytes = heads.checked_mul(dim)?.checked_mul(2 + 2 * fo)?;
        let ok_at = exact_offset(a.slots_n.checked_mul(a.context)?, row_bytes);
        (a.slots_n, a.context, a.ring, ok_at)
    } else {
        (1, 1, false, false)
    };
    let (has_norm, weighted, fp32_w) = if let Some(n) = norm {
        consts.push(("mean", Const::Value(1.0 / dim as f32)));
        consts.push(("epsilon", Const::Value(n.eps)));
        if let Some(w) = n.weight {
            let wf = plain(tree.node(w).form);
            let fw = fp32_flag(wf)?;
            from.push(w);
            reads.push(wf);
            (1, 1, fw)
        } else {
            (1, 0, 0)
        }
    } else {
        (0, 0, 0)
    };

    let out_len = batch.checked_mul(heads)?.checked_mul(dim)?;
    let tune = RopeTailTune::at(&tree.knobs, plan_target(tree, batch));
    let max_cores = tune.max_cores();
    let (split_heads, active_cores, n_cores, r_own, h_own) = if app.is_some() {
        let (ac, nc) = if out_len < tune.core_elems() {
            (1, 1)
        } else {
            core_split(batch, tune.append_core_rows(), max_cores)
        };
        (false, ac, nc, batch.div_ceil(ac), heads)
    } else {
        let sh = heads > 1
            && (batch < max_cores
                || (!batch.is_multiple_of(max_cores) && heads.is_multiple_of(max_cores)));
        let work = if sh { heads } else { batch };
        let (ac, nc) = if out_len < tune.core_elems() {
            (1, 1)
        } else {
            core_split(work, tune.core_work(), max_cores)
        };
        let (ro, ho) = if sh {
            (batch, heads.div_ceil(ac))
        } else {
            (batch.div_ceil(ac), heads)
        };
        (sh, ac, nc, ro, ho)
    };

    let base = [
        ("n_cores", n_cores),
        ("active_cores", active_cores),
        ("batch", batch),
        ("heads", heads),
        ("nope", nope),
        ("half", half),
        ("cos_rows", cos_rows),
        ("sin_rows", sin_rows),
        ("cos_off", m.cos_off),
        ("inv", usize::from(m.inv)),
        ("fp32_x", fx),
        ("fp32_c", fc),
        ("fp32_s", fs),
        ("fp32_out", fo),
        ("norm", has_norm),
        ("weighted", weighted),
        ("fp32_w", fp32_w),
        ("out_groups", out_groups),
        ("append", usize::from(app.is_some())),
        ("slots", slots_n),
        ("context", context),
        ("ring", usize::from(ring)),
        ("use_at", usize::from(use_at)),
        ("split_heads", usize::from(split_heads)),
    ];

    let max_rt = r_own.min(tune.row_tile()).max(1);
    let mut ht = if app.is_some() {
        1
    } else {
        h_own.min(heads / out_groups).min(tune.head_tile()).max(1)
    };
    let text = loop {
        let mut params = base.to_vec();
        params.push(("head_tile", ht));
        if let Some((text, _)) = KERNEL.largest_with(tree, &params, &consts, "row_tile", max_rt) {
            break text;
        }
        if ht == 1 {
            return None;
        }
        ht /= 2;
    };

    let mut sizes = vec![batch, heads, nope, half];
    if out_groups > 1 {
        sizes.push(out_groups);
    }
    if app.is_some() {
        sizes.push(usize::from(ring));
    }
    let kernel = AxKernel {
        name: kernel_name(norm.is_some(), out_groups > 1, app.is_some()),
        text,
        sizes,
        work: out_len,
        reads,
        writes: vec![of],
    };
    Some(Draft::new(kernel, from, out_len))
}

fn propose_tail(
    tree: &Tree,
    at: T,
    m: RopeTailMatch,
    app: Option<AppendSpec>,
    out_groups: usize,
) -> Option<Vec<Draft>> {
    let dim = m.nope + 2 * m.half;
    let mut drafts = vec![build_draft(tree, at, &m, None, app, out_groups)?];
    if let Some(norm) = match_tail_norm(tree, &m, dim)
        && let Some(d) = build_draft(tree, at, &m, Some(norm), app, out_groups)
    {
        drafts.push(d.choice(1));
    }
    Some(drafts)
}

fn propose_append(tree: &Tree, at: T, index: u32) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let (_, layout, context) = tree.kept_layout(index)?;
    let ring = layout.name() == "ring";
    if (!ring && layout.name() != "dense") || context == 0 {
        return None;
    }
    let &[x, slots, positions] = &node.args[..] else {
        return None;
    };
    if node.shape.len() < 2 || node.shape[0] == 0 {
        return None;
    }
    let slots_n = node.shape[0];
    if slots_n.checked_mul(context)? > MAX_KEPT_ROWS {
        return None;
    }
    let width: usize = node.shape[2..].iter().product();
    if width == 0 || !node.form.bytes(width).is_multiple_of(BEAT_BYTES) {
        return None;
    }
    if tree.node(slots).form.name() != "u32" || tree.node(positions).form.name() != "u32" {
        return None;
    }
    let inner = tree.strip_reshapes(x);
    if tree.root(inner) {
        return None;
    }
    let m = match_rope_tail(tree, inner)?;
    if m.rows.runtime() {
        return None;
    }
    let len = tree.elements(x);
    let dim = m.nope + 2 * m.half;
    if len == 0
        || !len.is_multiple_of(width)
        || len / width != m.rows.most()
        || m.heads.checked_mul(dim)? != width
    {
        return None;
    }
    let app = AppendSpec {
        slots,
        positions,
        slots_n,
        context,
        ring,
    };
    propose_tail(tree, at, m, Some(app), 1)
}

fn is_group_permute(order: &[u32]) -> bool {
    let rank = order.len();
    rank >= 3
        && order[0] as usize == rank - 2
        && (0..rank - 2).all(|i| order[i + 1] as usize == i)
        && order[rank - 1] as usize == rank - 1
}

fn propose_permute(tree: &Tree, at: T, order: &[u32]) -> Option<Vec<Draft>> {
    if !is_group_permute(order) {
        return None;
    }
    let node = tree.node(at);
    let src = node.args[0];
    if tree.root(src) {
        return None;
    }
    let inner = tree.strip_reshapes(src);
    if tree.root(inner) {
        return None;
    }
    let m = match_rope_tail(tree, inner)?;
    let batch = m.rows.most();
    let out_groups = node.shape[0];
    let dim = m.nope + 2 * m.half;
    if m.rows.runtime() || batch <= 1 || out_groups <= 1 || !m.heads.is_multiple_of(out_groups) {
        return None;
    }
    let rank = node.shape.len();
    let mid: usize = node.shape[1..rank - 1].iter().product();
    if mid != batch
        || node.shape[rank - 1] != (m.heads / out_groups) * dim
        || tree.elements(at) != batch.checked_mul(m.heads)?.checked_mul(dim)?
    {
        return None;
    }
    propose_tail(tree, at, m, None, out_groups)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if let Term::Op(Op::Append(index)) = node.term {
        return propose_append(tree, at, index);
    }
    if let Some(m) = match_rope_tail(tree, at) {
        return propose_tail(tree, at, m, None, 1);
    }
    if let Term::Op(Op::View(View::Permute(order))) = &node.term {
        return propose_permute(tree, at, order);
    }
    None
}

tessera_lower::rule!("ax8860_rope_tail", propose, lacks = LACKS);
