//! Extra NPU row, select, and cast lowering rules.

use tessera_ax8860_axk::{
    AxKernel, Axk, Const, IDS_AXK, INT_MATH_AXK, LACKS, fp32_flag, is_bf16, pick_cores,
};
use tessera_graph::{Op, Select, Stage};
use tessera_lower::{Draft, T, Term, Tree, plan_target, sites};

static KERNEL: Axk = Axk::including(
    include_str!("extra_row.axk"),
    &[("ids.axk", IDS_AXK), ("int_math.axk", INT_MATH_AXK)],
);
const BEAT_BYTES: usize = 32;
const W_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_extra_row" as ExtraRowTune;
    // Columns per segment when width tiles.
    tile_w = 512, knob 16..=4096;
    // Rows batched per segment on one core.
    row_tile = 256, knob 1..=1024;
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
            Some(Spec {
                mode: 4,
                name: "ax8860_take",
                rows,
                width,
                picks,
                table_rows: 1,
                weighted: 0,
                fx: fp32_flag(tree.node(x).form)?,
                fw: 1,
                fo: fp32_flag(node.form)?,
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
    let sp = match_spec(tree, at)?;
    if sp.rows == 0 || sp.width == 0 || sp.out_len == 0 || !sp.param.is_finite() {
        return None;
    }
    let tune = ExtraRowTune::at(&tree.knobs, plan_target(tree, sp.rows));
    let cores = pick_cores(sp.rows, tune.core_rows(), tune.max_cores());
    let full_row = matches!(sp.mode, 0..=2);
    let mut tile_w = if full_row {
        sp.width.next_multiple_of(W_STEP)
    } else {
        tune.tile_w()
            .min(sp.width.next_multiple_of(W_STEP))
            .next_multiple_of(W_STEP)
    };
    let most_rows = tune.row_tile().min(sp.rows.div_ceil(cores));
    let text = loop {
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
        ];
        let col_len = if matches!(sp.mode, 3 | 4) {
            tile_w
        } else {
            W_STEP
        };
        let elem_bytes = if sp.sub_op == 1 || sp.fx == 1 { 4 } else { 2 };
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
        let consts = [
            ("inv_width", Const::Value(1.0 / sp.width as f32)),
            ("param_word", Const::Words(vec![bits(sp.param)])),
            ("tiny_word", Const::Words(vec![bits(f32::MIN_POSITIVE)])),
            ("tile_step", Const::Value(tile_w as f32)),
            ("col_idx", Const::Words(seq_words(col_len, sp.first))),
            ("tr_idx", Const::Words(tr_idx)),
        ];
        if let Some((t, _)) = KERNEL.largest_with(tree, &params, &consts, "row_tile", most_rows) {
            break t;
        }
        if full_row || tile_w <= W_STEP {
            return None;
        }
        tile_w = (tile_w / 2).next_multiple_of(W_STEP);
    };

    let read_forms: Vec<_> = sp.reads.iter().map(|&t| tree.node(t).form).collect();
    let mult = match sp.mode {
        4 => sp.picks,
        _ => 1,
    };
    let out_form = tree.node(at).form;
    let kernel = AxKernel {
        name: sp.name,
        text,
        sizes: vec![sp.mode, sp.rows, sp.width, sp.picks],
        work: sp.out_len.max(sp.rows * sp.width * mult),
        reads: read_forms,
        writes: vec![out_form],
    };
    Some(vec![Draft::new(kernel, sp.reads, sp.out_len)])
}

tessera_lower::rule!("ax8860_extra_row", propose, lacks = LACKS);
