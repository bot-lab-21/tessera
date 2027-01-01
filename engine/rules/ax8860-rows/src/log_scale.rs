//! Position-dependent log scaling (`Stage::LogScale`) rule for the NPU.

use tessera_ax8860_axk::{AxKernel, Axk, Const, IDS_AXK, INT_MATH_AXK, LACKS, fp32_flag};
use tessera_graph::Stage;
use tessera_lower::{Draft, Load, Ops, T, Tree, plan_target, sites};

static KERNEL: Axk = Axk::including(
    include_str!("log_scale.axk"),
    &[("ids.axk", IDS_AXK), ("int_math.axk", INT_MATH_AXK)],
);
const BEAT_BYTES: usize = 32;
const W_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_log_scale" as LogScaleTune;
    tile_w = 4096, knob 16..=u32::MAX as u64;
    row_tile = 64, knob 1..=u32::MAX as u64;
    core_rows = 4, knob 1..=u32::MAX as u64;
    max_cores = 4, knob 1..=4;
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Stage = tree.site(at)?;
    let (Stage::LogScale { floor, alpha }, Some((ids, positions))) = (&site.stage, site.operand)
    else {
        return None;
    };
    if tree.node(ids).form.name() != "u32"
        || positions == 0
        || site.len == 0
        || !site.len.is_multiple_of(positions)
        || !floor.is_finite()
        || *floor <= 0.0
        || !alpha.is_finite()
    {
        return None;
    }
    let inv_floor = 1.0 / *floor;
    let alpha_ln2 = *alpha * std::f32::consts::LN_2;
    if !inv_floor.is_finite() || inv_floor <= 0.0 || !alpha_ln2.is_finite() {
        return None;
    }
    let span = site.len / positions;
    let x_form = tree.node(site.x).form;
    let ids_form = tree.node(ids).form;
    let out_form = tree.node(at).form;
    let (fx, fo) = (fp32_flag(x_form)?, fp32_flag(out_form)?);

    let tune = LogScaleTune::at(&tree.knobs, plan_target(tree, positions));
    let active = if positions >= tune.core_rows() {
        positions.min(tune.max_cores()).clamp(1, 4)
    } else {
        1
    };
    let n_cores = if active > 1 { 4 } else { 1 };
    let max_rows = tune.row_tile().min(positions.div_ceil(active)).max(1);
    let consts = [
        ("inv_floor", Const::Value(inv_floor)),
        ("alpha_ln2", Const::Value(alpha_ln2)),
    ];
    let mut tile_w = tune
        .tile_w()
        .min(span.next_multiple_of(W_STEP))
        .next_multiple_of(W_STEP)
        .max(W_STEP);
    let text = loop {
        let params = [
            ("n_cores", n_cores),
            ("active_cores", active),
            ("rows", positions),
            ("span", span),
            ("fp32_x", fx),
            ("fp32_out", fo),
            ("tile_w", tile_w),
        ];
        if let Some((text, _)) = KERNEL.largest_with(tree, &params, &consts, "row_tile", max_rows) {
            break text;
        }
        if tile_w <= W_STEP {
            return None;
        }
        tile_w = (tile_w / 2).next_multiple_of(W_STEP);
    };

    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: vec![
            x_form.bytes(site.len) as f64,
            ids_form.bytes(positions) as f64,
        ],
        trip: Ops {
            float: 8.0,
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: site.len.div_ceil(8 * active) as f64,
        group: 1,
        threads: active,
        written: out_form.bytes(site.len) as f64,
        ..Load::default()
    };
    let kernel = AxKernel {
        name: "ax8860_log_scale",
        text,
        sizes: vec![positions, span, active],
        work: site.len,
        reads: vec![x_form, ids_form],
        writes: vec![out_form],
        load,
    };
    Some(vec![Draft::new(kernel, [site.x, ids], site.len)])
}

tessera_lower::rule!("ax8860_log_scale", propose, lacks = LACKS);
