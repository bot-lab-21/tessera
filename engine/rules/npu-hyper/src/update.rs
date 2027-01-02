//! The update of the streams after a block.

use crate::FILES;
use crate::layout::{Limits, fit_mode, gate_params, push_choice};
use tessera_ax8860_axk::{Axk, LACKS, fp32_flag};
use tessera_composites::hyper::{gates, mixed_streams, residual};
use tessera_lower::{Draft, T, Tree, plan_target};

static KERNEL: Axk = Axk::including(include_str!("update.axk"), FILES);

tessera_lower::knob_table! {
    kernel "npu_hc_update" as UpdateTune;
    // Columns of one segment.
    tile_n = 65_536, knob 16..=65_536;
    // Rows of one segment.
    tile_m = 128, knob 1..=1024;
    // Rows per pipelined sub-block within a segment.
    sub_m = 16, knob 1..=1024;
    // Fewer rows than this share the columns between cores.
    column_rows = 4, knob 1..=1024;
    // Maximum rows where column split competes with row split.
    col_choice_m = 16, knob 0..=1024;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.lanes != 16 {
        return None;
    }
    let m = residual(tree, at)?;
    let node = tree.node(at);
    let [lead @ .., count, n] = &node.shape[..] else {
        return None;
    };
    let (rows, count, n) = (lead.iter().product::<usize>(), *count, *n);
    if rows * count * n == 0 {
        return None;
    }
    let mixed = mixed_streams(tree, m.base);
    let hyper = mixed.map_or(m.base, |(_, streams)| streams);
    let gates = gates(tree, m.w, rows, count);
    let mut reads = vec![hyper, m.y, gates.src];
    reads.extend(mixed.map(|(comb, _)| comb));
    let flag = |t: T| fp32_flag(tree.node(t).form);
    let tune = UpdateTune::at(&tree.knobs, plan_target(tree, rows));
    let (mut params, consts) = gate_params(&gates);
    params.extend([
        ("count", count),
        ("mixed", usize::from(mixed.is_some())),
        ("sub_m", tune.sub_m()),
        ("fp32_h", flag(hyper)?),
        ("fp32_y", flag(m.y)?),
        ("fp32_g", flag(gates.src)?),
        ("fp32_out", flag(at)?),
    ]);
    if let Some((comb, _)) = mixed {
        params.push(("fp32_c", flag(comb)?));
    }
    let limits = Limits {
        tile_n: tune.tile_n(),
        tile_m: tune.tile_m(),
        column_rows: tune.column_rows(),
        max_cores: tune.max_cores(),
    };
    let bytes = |t: T, width: usize| tree.node(t).form.bytes(width);
    let strides = [
        bytes(hyper, count * n),
        bytes(m.y, n),
        bytes(gates.src, gates.stride),
        mixed.map_or(0, |(comb, _)| bytes(comb, count * count)),
        bytes(at, count * n),
    ];
    let can_col = limits.max_cores >= 4 && n >= 4 * crate::layout::STEP;
    let primary = can_col && rows < limits.column_rows;
    let try_alt = can_col && !primary && rows <= tune.col_choice_m();
    let mut drafts = Vec::new();
    for by_columns in [primary, true] {
        if by_columns && primary && !drafts.is_empty() {
            continue;
        }
        if by_columns != primary && !try_alt {
            continue;
        }
        let built = (params.clone(), consts.clone());
        let Some((text, passes)) = fit_mode(
            &KERNEL,
            tree,
            [rows, n],
            built,
            &limits,
            [false, by_columns],
            &strides,
        ) else {
            continue;
        };
        let sizes = vec![rows, count, n, usize::from(mixed.is_some())];
        push_choice(
            &mut drafts,
            tree,
            at,
            &reads,
            ("npu_hc_update", text, passes),
            (sizes, rows * count * n, rows * count * n),
        );
    }
    (!drafts.is_empty()).then_some(drafts)
}

tessera_lower::rule!("npu_hc_update", propose, lacks = LACKS);
