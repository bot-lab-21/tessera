//! Extra NPU row, select, and cast lowering rules.

use tessera_ax8860_axk::{
    AxKernel, Axk, Const, IDS_AXK, INT_MATH_AXK, KeptKernel, KeptOut, LACKS, core_part, fp32_flag,
    is_bf16, pick_cores,
};
use tessera_graph::{Op, Select, Stage};
use tessera_lower::{Draft, T, Term, Tree, plan_target, sites};

static KERNEL: Axk = Axk::including(
    include_str!("extra_row.axk"),
    &[("ids.axk", IDS_AXK), ("int_math.axk", INT_MATH_AXK)],
);
const BEAT_BYTES: usize = 32;
const W_STEP: usize = 16;
const LANES: usize = 16;
const EXACT_F32: usize = 1 << 24;

tessera_lower::knob_table! {
    kernel "ax8860_extra_row" as ExtraRowTune;
    // Columns per segment when width tiles.
    tile_w = 512, knob 16..=4096;
    // Rows batched per segment on one core.
    row_tile = 256, knob 1..=1024;
    // Rows per core above which take loops.
    take_loop_rows = 16, knob 1..=1024;
    // Rows per core above which gather loops.
    gather_loop_rows = 16, knob 1..=1024;
    // Lines batched per cast segment.
    cast_max_lines = 256, knob 1..=1024;
    // Minimum looped tile for causal mask.
    causal_min_tile = 128, knob 1..=1024;
    // Rows needed to split across 4 cores.
    core_rows = 4, knob 1..=1024;
    // Most cores for one launch.
    max_cores = 4, knob 1..=4;
}

fn bits(v: f32) -> i32 {
    v.to_bits().cast_signed()
}

fn seq_words(n: usize, start: usize) -> Vec<i32> {
    (0..n).map(|i| bits((start + i) as f32)).collect()
}

const GATHER_GROUP: usize = 8;

/// Builds a shared `row_steps` table for `segment until pass[4 + core]`.
fn row_step_words(
    own_passes: &[usize],
    strides: [usize; 3],
    id_div: usize,
) -> Option<(Vec<i32>, usize)> {
    let max_passes = own_passes.iter().copied().max().unwrap_or(0);
    if max_passes <= 2 {
        return None;
    }
    let mut words = Vec::with_capacity((max_passes + 1) * 8);
    for pass in 0..=max_passes {
        let mut line = [0i32; 8];
        line[0] = i32::try_from(pass.checked_mul(strides[0])?).ok()?;
        line[1] = i32::try_from(pass.checked_mul(strides[1])?).ok()?;
        let id_off = if id_div > 1 {
            (pass.checked_mul(strides[2])? / id_div).checked_mul(4)?
        } else {
            pass.checked_mul(strides[2])?
        };
        line[2] = i32::try_from(id_off).ok()?;
        line[3] = i32::try_from((pass + 1).checked_mul(32)?).ok()?;
        for c in 0..4 {
            let own = own_passes.get(c).copied().unwrap_or(0);
            line[4 + c] = i32::from(pass >= own);
        }
        words.extend_from_slice(&line);
    }
    Some((words, max_passes))
}

fn cast_core_owns(total: usize, cores: usize) -> Vec<usize> {
    let units = total / W_STEP;
    (0..cores)
        .map(|c| {
            let s = (c * units / cores) * W_STEP;
            let e = if c + 1 == cores {
                total
            } else {
                ((c + 1) * units / cores) * W_STEP
            };
            e - s
        })
        .collect()
}

fn take_step_words(
    rows: usize,
    cores: usize,
    chunk: usize,
    picks: usize,
    out_bytes: usize,
) -> Option<Vec<i32>> {
    let lo_own = rows / cores;
    let hi_own = rows.div_ceil(cores);
    let full_c = hi_own.min(chunk);
    let tail = |own: usize| own - (own.div_ceil(chunk) - 1) * chunk;
    let (lo_tail, hi_tail) = (tail(lo_own), tail(hi_own));
    let mut words = Vec::with_capacity((full_c + 1) * 8);
    let id_stride = picks.checked_mul(4)?;
    let out_stride = picks.checked_mul(out_bytes)?;
    for step in 0..=full_c {
        let mut line = [0i32; 8];
        line[0] = i32::try_from(step.checked_mul(id_stride)?).ok()?;
        line[1] = i32::try_from(step.checked_mul(out_stride)?).ok()?;
        line[2] = i32::try_from((step + 1).checked_mul(32)?).ok()?;
        line[4] = i32::from(step >= full_c);
        line[5] = i32::from(step >= lo_tail);
        line[6] = i32::from(step >= hi_tail);
        words.extend_from_slice(&line);
    }
    Some(words)
}

fn take_info_words(first: usize, width: usize, elem_bytes: usize) -> Vec<i32> {
    vec![
        bits(first as f32),
        bits(width as f32),
        bits(elem_bytes as f32),
        0,
        0,
        0,
        0,
        0,
    ]
}

struct Spec {
    mode: usize,
    name: &'static str,
    rows: usize,
    width: usize,
    picks: usize,
    table_rows: usize,
    weighted: usize,
    fx: usize,
    fw: usize,
    fo: usize,
    sub_op: usize,
    reads: Vec<T>,
    out_len: usize,
    param: f32,
    first: usize,
}

fn match_spec(tree: &Tree, at: T) -> Option<Spec> {
    let node = tree.node(at);
    match &node.term {
        Term::Stage(Stage::UnitSum | Stage::Center) => {
            let x = node.args[0];
            let width = *node.shape.last()?;
            let len = tree.elements(at);
            if width == 0 || !len.is_multiple_of(width) {
                return None;
            }
            let center = node.term == Term::Stage(Stage::Center);
            Some(Spec {
                mode: if center { 2 } else { 0 },
                name: if center {
                    "ax8860_center"
                } else {
                    "ax8860_unit_sum"
                },
                rows: len / width,
                width,
                picks: 1,
                table_rows: 1,
                weighted: 0,
                fx: fp32_flag(tree.node(x).form)?,
                fw: 1,
                fo: fp32_flag(node.form)?,
                sub_op: 0,
                reads: vec![x],
                out_len: len,
                param: 0.0,
                first: 0,
            })
        }
        Term::Stage(Stage::Rms { .. } | Stage::RmsNorm { .. }) => {
            let site: sites::Stage = tree.site(at)?;
            let (eps, weighted) = site.rms()?;
            if site.width == 0
                || site.width.is_multiple_of(W_STEP)
                || !site.len.is_multiple_of(site.width)
            {
                return None;
            }
            let mut reads = vec![site.x];
            let fw = match site.operand {
                Some((w, n)) if n == site.width => {
                    reads.push(w);
                    fp32_flag(tree.node(w).form)?
                }
                Some(_) => return None,
                None => 1,
            };
            Some(Spec {
                mode: 1,
                name: "ax8860_rms_small",
                rows: site.len / site.width,
                width: site.width,
                picks: 1,
                table_rows: 1,
                weighted: usize::from(weighted),
                fx: fp32_flag(tree.node(site.x).form)?,
                fw,
                fo: fp32_flag(node.form)?,
                sub_op: 0,
                reads,
                out_len: site.len,
                param: eps,
                first: 0,
            })
        }
        Term::Stage(Stage::Causal) => {
            let (x, ids) = (node.args[0], node.args[1]);
            if tree.node(ids).form.name() != "u32" {
                return None;
            }
            let width = *node.shape.last()?;
            let len = tree.elements(at);
            if width == 0 || !len.is_multiple_of(width) {
                return None;
            }
            let rows = len / width;
            let ids_len = tree.elements(ids);
            if ids_len == 0 || !rows.is_multiple_of(ids_len) {
                return None;
            }
            Some(Spec {
                mode: 3,
                name: "ax8860_causal",
                rows,
                width,
                picks: 1,
                table_rows: ids_len,
                weighted: 0,
                fx: fp32_flag(tree.node(x).form)?,
                fw: 1,
                fo: fp32_flag(node.form)?,
                sub_op: 0,
                reads: vec![x, ids],
                out_len: len,
                param: 0.0,
                first: 0,
            })
        }
        Term::Op(Op::Select(Select::Take)) => {
            let (x, ids) = (node.args[0], node.args[1]);
            if tree.node(ids).form.name() != "u32" {
                return None;
            }
            let width = *tree.node(x).shape.last()?;
            let x_len = tree.elements(x);
            if width == 0 || !x_len.is_multiple_of(width) {
                return None;
            }
            let rows = x_len / width;
            let out_len = tree.elements(ids);
            if rows == 0 || !out_len.is_multiple_of(rows) {
                return None;
            }
            let picks = out_len / rows;
            if picks == 0 {
                return None;
            }
            let (first, _) = tree.row_share(x);
            let fx = fp32_flag(tree.node(x).form)?;
            let fo = fp32_flag(node.form)?;
            if first + width >= EXACT_F32 {
                return None;
            }
            Some(Spec {
                mode: 4,
                name: "ax8860_take",
                rows,
                width,
                picks,
                table_rows: 1,
                weighted: 0,
                fx,
                fw: 1,
                fo,
                sub_op: 0,
                reads: vec![x, ids],
                out_len,
                param: 0.0,
                first,
            })
        }
        Term::Op(Op::Select(Select::Gather)) => {
            let (table, ids) = (node.args[0], node.args[1]);
            if matches!(tree.node(table).term, Term::Op(Op::Append(_)))
                || tree.share(table).is_some()
                || tree.node(ids).form.name() != "u32"
            {
                return None;
            }
            let table_rows = *tree.node(table).shape.first()?;
            let rows = tree.elements(ids);
            let t_len = tree.elements(table);
            if table_rows == 0 || !t_len.is_multiple_of(table_rows) {
                return None;
            }
            let width = t_len / table_rows;
            let (tf, of) = (tree.node(table).form, node.form);
            let (sub_op, fx, fo) = if tf.name() == "u32" && of.name() == "u32" {
                (1, 1, 1)
            } else {
                if tf.bytes(width).is_multiple_of(BEAT_BYTES) {
                    return None;
                }
                (0, fp32_flag(tf)?, fp32_flag(of)?)
            };
            // Exact fp32 significand holds element offsets up to 2^24.
            if t_len >= (1usize << 24) {
                return None;
            }
            Some(Spec {
                mode: 5,
                name: "ax8860_gather_small",
                rows,
                width,
                picks: 1,
                table_rows,
                weighted: 0,
                fx,
                fw: 1,
                fo,
                sub_op,
                reads: vec![table, ids],
                out_len: rows * width,
                param: 0.0,
                first: 0,
            })
        }
        Term::Op(Op::Cast(_)) => {
            let x = node.args[0];
            let (xf, of) = (tree.node(x).form, node.form);
            let (sub_op, fx, fo) = match (xf.name() == "u32", of.name() == "u32") {
                (true, false) => (0, 1, usize::from(!is_bf16(of)?)),
                (false, true) => (1, usize::from(!is_bf16(xf)?), 1),
                (false, false) => (2, usize::from(!is_bf16(xf)?), usize::from(!is_bf16(of)?)),
                (true, true) => return None,
            };
            let len = tree.elements(at);
            let width = *node.shape.last()?;
            if width == 0 || !len.is_multiple_of(width) {
                return None;
            }
            Some(Spec {
                mode: 6,
                name: "ax8860_cast",
                rows: len / width,
                width,
                picks: 1,
                table_rows: 1,
                weighted: 0,
                fx,
                fw: 1,
                fo,
                sub_op,
                reads: vec![x],
                out_len: len,
                param: 0.0,
                first: 0,
            })
        }
        _ => None,
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.lanes != LANES {
        return None;
    }
    let sp = match_spec(tree, at)?;
    if sp.rows == 0 || sp.width == 0 || sp.out_len == 0 || !sp.param.is_finite() {
        return None;
    }
    let tune = ExtraRowTune::at(&tree.knobs, plan_target(tree, sp.rows));
    let total = sp.rows.checked_mul(sp.width)?;
    let elem_bytes = if (sp.mode == 5 && sp.sub_op == 1) || sp.fx == 1 {
        4
    } else {
        2
    };
    let out_bytes = if (matches!(sp.mode, 5 | 6) && sp.sub_op == 1) || sp.fo == 1 {
        4
    } else {
        2
    };
    let full_row = matches!(sp.mode, 0..=2);
    let mut tile_w = if sp.mode == 4 {
        W_STEP
    } else if full_row {
        sp.width.next_multiple_of(W_STEP)
    } else if sp.mode == 6 {
        tune.tile_w()
            .min(total.next_multiple_of(W_STEP))
            .next_multiple_of(W_STEP)
    } else {
        tune.tile_w()
            .min(sp.width.next_multiple_of(W_STEP))
            .next_multiple_of(W_STEP)
    };
    let cores = if sp.mode == 6 {
        let units = total / W_STEP;
        let work_units = sp.rows.max(total.div_ceil(tile_w));
        let want = pick_cores(work_units, tune.core_rows(), tune.max_cores());
        if units >= want { want } else { 1 }
    } else {
        pick_cores(sp.rows, tune.core_rows(), tune.max_cores())
    };
    let r_own = sp.rows.div_ceil(cores);
    let take_chunk = if sp.mode == 4 {
        (EXACT_F32 / sp.width).max(1)
    } else {
        1
    };
    let take_loop = sp.mode == 4 && r_own > tune.take_loop_rows();
    let take_steps = if take_loop {
        take_step_words(sp.rows, cores, take_chunk, sp.picks, out_bytes)?
    } else {
        vec![0; 8]
    };
    let take_info = if sp.mode == 4 {
        take_info_words(sp.first, sp.width, elem_bytes)
    } else {
        vec![0; 8]
    };
    let gather_loop = sp.mode == 5 && r_own > tune.gather_loop_rows() && r_own / GATHER_GROUP > 2;
    let per_id = if sp.mode == 3 {
        sp.rows / sp.table_rows
    } else {
        1
    };
    let causal_cores_aligned =
        sp.mode == 3 && (0..cores).all(|c| (c * sp.rows / cores).is_multiple_of(per_id));
    let most_rows = if take_loop || gather_loop {
        1
    } else if sp.mode == 6 {
        let max_own = cast_core_owns(total, cores).into_iter().max().unwrap_or(1);
        tune.row_tile()
            .min(tune.cast_max_lines())
            .min(max_own.div_ceil(tile_w))
            .max(1)
    } else if sp.mode == 3 && causal_cores_aligned && r_own > 2 * tune.row_tile() {
        tune.row_tile()
            .min(r_own)
            .min(tune.causal_min_tile().max(per_id))
    } else {
        tune.row_tile().min(r_own)
    };
    let (text, loop_passes) = loop {
        let col_len = if sp.mode == 3 { tile_w } else { W_STEP };
        let tr_idx = vec![
            bits(sp.table_rows as f32),
            bits((sp.width * elem_bytes) as f32),
            bits((tile_w * elem_bytes) as f32),
            0,
            0,
            0,
            0,
            0,
        ];
        let mut rt = most_rows;
        let found = loop {
            let cast_chunk = if sp.mode == 6 { rt * tile_w } else { 1 };
            let (row_loop, row_steps, passes) = if matches!(sp.mode, 0..=2) {
                let owns: Vec<_> = (0..cores)
                    .map(|c| core_part(sp.rows, cores, c) / rt)
                    .collect();
                match row_step_words(
                    &owns,
                    [rt * sp.width * elem_bytes, rt * sp.width * out_bytes, 0],
                    1,
                ) {
                    Some((w, p)) => (true, w, p),
                    None => (false, vec![0; 8], 1),
                }
            } else if sp.mode == 3
                && causal_cores_aligned
                && (per_id == 1 || rt.is_multiple_of(per_id) || per_id.is_multiple_of(rt))
            {
                let owns: Vec<_> = (0..cores)
                    .map(|c| core_part(sp.rows, cores, c) / rt)
                    .collect();
                let (id_stride, id_div) = if per_id == 1 {
                    (rt * 4, 1)
                } else if rt.is_multiple_of(per_id) {
                    ((rt / per_id) * 4, 1)
                } else {
                    (rt, per_id)
                };
                match row_step_words(
                    &owns,
                    [
                        rt * sp.width * elem_bytes,
                        rt * sp.width * out_bytes,
                        id_stride,
                    ],
                    id_div,
                ) {
                    Some((w, p)) => (true, w, p),
                    None => (false, vec![0; 8], 1),
                }
            } else if gather_loop {
                let owns: Vec<_> = (0..cores)
                    .map(|c| core_part(sp.rows, cores, c) / GATHER_GROUP)
                    .collect();
                match row_step_words(
                    &owns,
                    [GATHER_GROUP * 4, GATHER_GROUP * sp.width * out_bytes, 0],
                    1,
                ) {
                    Some((w, p)) => (true, w, p),
                    None => (false, vec![0; 8], 1),
                }
            } else if sp.mode == 6 {
                let owns: Vec<_> = cast_core_owns(total, cores)
                    .into_iter()
                    .map(|n| n / cast_chunk)
                    .collect();
                match row_step_words(
                    &owns,
                    [cast_chunk * elem_bytes, cast_chunk * out_bytes, 0],
                    1,
                ) {
                    Some((w, p)) => (true, w, p),
                    None => (false, vec![0; 8], 1),
                }
            } else {
                (false, vec![0; 8], 1)
            };
            let params = [
                ("n_cores", cores),
                ("mode", sp.mode),
                ("rows", sp.rows),
                ("width", sp.width),
                ("picks", sp.picks),
                ("table_rows", sp.table_rows),
                ("weighted", sp.weighted),
                ("fp32_x", sp.fx),
                ("fp32_w", sp.fw),
                ("fp32_out", sp.fo),
                ("sub_op", sp.sub_op),
                ("tile_w", tile_w),
                ("row_tile", rt),
                ("take_loop", usize::from(take_loop)),
                ("take_chunk", take_chunk),
                ("row_loop", usize::from(row_loop)),
                ("cast_chunk", cast_chunk),
            ];
            let consts = [
                ("inv_width", Const::Value(1.0 / sp.width as f32)),
                ("param_word", Const::Words(vec![bits(sp.param)])),
                ("tiny_word", Const::Words(vec![bits(f32::MIN_POSITIVE)])),
                ("tile_step", Const::Value(tile_w as f32)),
                ("col_idx", Const::Words(seq_words(col_len, sp.first))),
                ("tr_idx", Const::Words(tr_idx.clone())),
                ("take_info", Const::Words(take_info.clone())),
                ("take_steps", Const::Words(take_steps.clone())),
                ("row_steps", Const::Words(row_steps)),
            ];
            if let Some(t) = KERNEL.exact_with(tree, &params, &consts) {
                break Some((t, passes));
            }
            if rt <= 1 {
                break None;
            }
            rt /= 2;
        };
        if let Some(hit) = found {
            break hit;
        }
        if sp.mode == 4 || full_row || tile_w <= W_STEP {
            return None;
        }
        tile_w = (tile_w / 2).next_multiple_of(W_STEP);
    };

    let read_forms: Vec<_> = sp.reads.iter().map(|&t| tree.node(t).form).collect();
    let work = match sp.mode {
        4 => sp.out_len,
        _ => sp.out_len.max(sp.rows * sp.width),
    };
    let out_form = tree.node(at).form;
    let kernel = AxKernel {
        name: sp.name,
        text,
        sizes: vec![sp.mode, sp.rows, sp.width, sp.picks],
        work,
        reads: read_forms,
        writes: vec![out_form],
    };
    let draft = if take_loop {
        let chunks = r_own.div_ceil(take_chunk);
        let looped = KeptKernel {
            base: kernel,
            kept_out: KeptOut::None,
            skip_tail: 0,
            passes: (r_own / chunks).max(1).into(),
            commit_text: None,
        };
        Draft::new(looped, sp.reads, sp.out_len)
    } else if loop_passes > 1 {
        Draft::new(kernel.repeats(loop_passes.into()), sp.reads, sp.out_len)
    } else {
        Draft::new(kernel, sp.reads, sp.out_len)
    };
    Some(vec![draft])
}

tessera_lower::rule!("ax8860_extra_row", propose, lacks = LACKS);
