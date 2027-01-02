//! Fused partial-RoPE tail with optional norm, permute, and append.

use crate::BEAT_BYTES;
use crate::rope_util::{core_split, dup16_words, exact_offset, swap16_words};
use tessera_ax8860_axk::{
    AxKernel, Axk, Const, INT_MATH_AXK, KeptKernel, KeptOut, LACKS, fp32_flag,
};
use tessera_composites::rope_tail::{RopeTailMatch, match_rope_tail};
use tessera_graph::{Op, Stage, View};
use tessera_lower::form::{Load as Stored, plain};
use tessera_lower::{Draft, T, Term, Tree, plan_target};

const STEP: usize = 16;
const MAX_KEPT_ROWS: usize = 1 << 23;
const STEP_WORDS: usize = 8;

tessera_lower::knob_table! {
    kernel "ax8860_rope_tail" as RopeTailTune;
    core_work = 4, knob 1..=1024;
    append_core_rows = 2, knob 1..=1024;
    core_elems = 1, knob 1..=1_048_576;
    max_cores = 4, knob 1..=4;
    row_tile = 128, knob 1..=1024;
    sub_rows = 64, knob 1..=256;
    append_row_tile = 1024, knob 1..=4096;
    head_tile = 64, knob 1..=128;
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

#[derive(Clone, Copy)]
struct DraftMode {
    split_heads: Option<bool>,
    single_core: bool,
    fast_pipe: bool,
    head_cap: Option<usize>,
    row_cap: Option<usize>,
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

static KERNEL: Axk = Axk::including(include_str!("rope_tail.axk"), &[("int_math.axk", "")]);

static APPEND_KERNEL: Axk = Axk::including(
    include_str!("rope_tail.axk"),
    &[("int_math.axk", INT_MATH_AXK)],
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

/// Step table for looped row blocks: offsets, next, end flags.
fn loop_steps(rows: usize, cores: usize, row_tile: usize, strides: [usize; 4]) -> Option<Vec<i32>> {
    let least = rows / cores / row_tile;
    let most = rows.div_ceil(cores) / row_tile;
    let mut words = Vec::with_capacity((most + 1) * STEP_WORDS);
    for pass in 0..=most {
        let mut line = [0usize; STEP_WORDS];
        for (word, stride) in line.iter_mut().zip(strides) {
            *word = pass.checked_mul(row_tile)?.checked_mul(stride)?;
        }
        line[5] = (pass + 1) * size_of::<[i32; STEP_WORDS]>();
        line[6] = usize::from(pass >= least);
        line[7] = usize::from(pass > least);
        for word in line {
            words.push(u32::try_from(word).ok()? as i32);
        }
    }
    Some(words)
}

fn build_draft(
    tree: &Tree,
    at: T,
    m: &RopeTailMatch,
    norm: Option<NormSpec>,
    app: Option<AppendSpec>,
    out_groups: usize,
    mode: DraftMode,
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
        ("dup16", Const::Words(dup16_words())),
        ("swap16", Const::Words(swap16_words())),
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
    let max_cores = if mode.single_core {
        1
    } else {
        tune.max_cores()
    };
    let (split_heads, active_cores, n_cores, r_own, h_own) = if app.is_some() {
        let (ac, nc) = if out_len < tune.core_elems() {
            (1, 1)
        } else {
            core_split(batch, tune.append_core_rows(), max_cores)
        };
        (false, ac, nc, batch.div_ceil(ac), heads)
    } else {
        let default_sh = heads > 1
            && (batch < max_cores
                || (!batch.is_multiple_of(max_cores) && heads.is_multiple_of(max_cores)));
        let sh = mode.split_heads.unwrap_or(default_sh);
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
        ("fast_pipe", usize::from(mode.fast_pipe)),
        ("sub_r", tune.sub_rows()),
    ];

    let max_rt = if app.is_some() {
        r_own.min(tune.append_row_tile()).max(1)
    } else {
        r_own
            .min(tune.row_tile())
            .min(mode.row_cap.unwrap_or(usize::MAX))
            .max(1)
    };
    let h_per_g = heads / out_groups;
    let mut ht = if app.is_some() {
        1
    } else {
        h_own
            .min(h_per_g)
            .min(tune.head_tile())
            .min(mode.head_cap.unwrap_or(usize::MAX))
            .max(1)
    };
    let g_cnt = if split_heads { 1 } else { out_groups };
    let pipe_align = if g_cnt == 1 { 8 } else { 4 };
    let row_cores = if split_heads { 1 } else { active_cores };
    let least_rows = if split_heads {
        batch
    } else {
        batch / active_cores
    };
    let fits_u32 = xf.bytes(out_len) <= u32::MAX as usize
        && of.bytes(out_len) <= u32::MAX as usize
        && cf.bytes((m.cos_off + batch) * half) <= u32::MAX as usize
        && sf.bytes((m.cos_off + batch) * half) <= u32::MAX as usize;
    let x_row_b = xf.bytes(heads * dim);
    let out_row_b = of.bytes(h_per_g * dim);
    let loop_strides = [
        x_row_b,
        if out_groups == 1 {
            of.bytes(heads * dim)
        } else {
            out_row_b
        },
        cf.bytes(half),
        sf.bytes(half),
    ];
    let kernel_src = if app.is_some() {
        &APPEND_KERNEL
    } else {
        &KERNEL
    };
    let (text, passes) = loop {
        let mut rt = max_rt;
        let found = loop {
            let least_full = least_rows / rt;
            let most_full = r_own / rt;
            let use_loop = app.is_none() && fits_u32 && least_full >= 2;
            let mut c = consts.clone();
            let mut looped_ok = false;
            if use_loop && let Some(words) = loop_steps(batch, row_cores, rt, loop_strides) {
                c.push(("step_words", Const::Words(words)));
                looped_ok = true;
            }
            let mut params = base.to_vec();
            params.extend([
                ("head_tile", ht),
                ("row_tile", rt),
                ("use_loop", usize::from(looped_ok)),
            ]);
            if let Some(text) = kernel_src.exact_with(tree, &params, &c) {
                break Some((text, if looped_ok { most_full } else { 1 }));
            }
            if rt == 1 {
                break None;
            }
            let mut next_rt = rt / 2;
            if mode.fast_pipe && next_rt >= pipe_align {
                next_rt = (next_rt / pipe_align) * pipe_align;
            }
            rt = next_rt.max(1);
        };
        if let Some(built) = found {
            break built;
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
    let kept = KeptKernel {
        base: kernel,
        kept_out: KeptOut::None,
        skip_tail: 0,
        passes: passes.into(),
        commit_text: None,
    };
    Some(Draft::new(kept, from, out_len))
}

fn propose_tail(
    tree: &Tree,
    at: T,
    m: RopeTailMatch,
    app: Option<AppendSpec>,
    out_groups: usize,
) -> Option<Vec<Draft>> {
    let dim = m.nope + 2 * m.half;
    let batch = m.rows.most();
    let tune = RopeTailTune::at(&tree.knobs, plan_target(tree, batch));
    let max_cores = tune.max_cores();
    let try_both_sh = app.is_none()
        && m.heads > 1
        && batch >= max_cores
        && !batch.is_multiple_of(max_cores)
        && m.heads.is_multiple_of(max_cores);
    let try_single_app = app.is_some() && max_cores > 1 && (2..=16).contains(&batch);
    let can_pipe =
        app.is_none() && m.heads > 1 && tree.node(m.x_t).form == tree.node(at).form && batch >= 4;
    let mut drafts = Vec::new();
    let mut push = |norm: Option<NormSpec>, mode: DraftMode| {
        if let Some(d) = build_draft(tree, at, &m, norm, app, out_groups, mode) {
            let idx = drafts.len();
            drafts.push(d.choice(idx));
        }
    };
    let try_ht16 = app.is_none() && m.heads > 16 && (m.heads / out_groups) > 16;
    let r_est = batch.div_ceil(max_cores);
    let try_pipe_rt = app.is_none() && m.heads > 16 && r_est > 16;
    let norms: [Option<NormSpec>; 2] = [None, match_tail_norm(tree, &m, dim)];
    for (ni, norm) in norms.into_iter().enumerate() {
        if ni == 1 && norm.is_none() {
            continue;
        }
        let pipes: &[bool] = if can_pipe && norm.is_none() {
            &[false, true]
        } else {
            &[false]
        };
        for &fast_pipe in pipes {
            let sh_list: &[Option<bool>] = if try_both_sh {
                &[Some(false), Some(true)]
            } else {
                &[None]
            };
            for &split_heads in sh_list {
                push(
                    norm,
                    DraftMode {
                        split_heads,
                        single_core: false,
                        fast_pipe,
                        head_cap: None,
                        row_cap: None,
                    },
                );
                if !fast_pipe && try_ht16 {
                    push(
                        norm,
                        DraftMode {
                            split_heads,
                            single_core: false,
                            fast_pipe: false,
                            head_cap: Some(16),
                            row_cap: None,
                        },
                    );
                }
                if fast_pipe && try_pipe_rt {
                    for cap in [32, 64] {
                        if r_est > cap {
                            push(
                                norm,
                                DraftMode {
                                    split_heads,
                                    single_core: false,
                                    fast_pipe: true,
                                    head_cap: None,
                                    row_cap: Some(cap),
                                },
                            );
                        }
                    }
                }
                if !try_both_sh && try_single_app {
                    push(
                        norm,
                        DraftMode {
                            split_heads: None,
                            single_core: true,
                            fast_pipe,
                            head_cap: None,
                            row_cap: None,
                        },
                    );
                }
            }
        }
    }
    (!drafts.is_empty()).then_some(drafts)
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
    if tree.lanes != 16 {
        return None;
    }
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
