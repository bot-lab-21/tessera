//! The update of the streams after a block.

use crate::FILES;
use crate::layout::{Limits, fit, gate_params, looped};
use tessera_ax8860_axk::{AxKernel, Axk, LACKS, fp32_flag};
use tessera_composites::hyper::{gates, mixed_streams, residual};
use tessera_lower::{Draft, T, Tree, plan_target};

static KERNEL: Axk = Axk::including(include_str!("update.axk"), FILES);

tessera_lower::knob_table! {
    kernel "npu_hc_update" as UpdateTune;
    // Columns of one segment.
    tile_n = 65_536, knob 16..=65_536;
    // Rows of one segment.
    tile_m = 32, knob 1..=1024;
    // Fewer rows than this share the columns between cores.
    column_rows = 8, knob 1..=1024;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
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
    let (mut params, consts) = gate_params(&gates);
    params.extend([
        ("count", count),
        ("mixed", usize::from(mixed.is_some())),
        ("fp32_h", flag(hyper)?),
        ("fp32_y", flag(m.y)?),
        ("fp32_g", flag(gates.src)?),
        ("fp32_out", flag(at)?),
    ]);
    if let Some((comb, _)) = mixed {
        params.push(("fp32_c", flag(comb)?));
    }
    let tune = UpdateTune::at(&tree.knobs, plan_target(tree, rows));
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
    let built = (params, consts);
    let (text, passes) = fit(&KERNEL, tree, [rows, n], built, &limits, false, &strides)?;
    let kernel = AxKernel {
        name: "npu_hc_update",
        text,
        sizes: vec![rows, count, n, usize::from(mixed.is_some())],
        work: rows * count * n,
        reads: reads.iter().map(|&t| tree.node(t).form).collect(),
        writes: vec![node.form],
    };
    let kernel = looped(kernel, passes);
    Some(vec![Draft::new(kernel, reads, rows * count * n)])
}

tessera_lower::rule!("npu_hc_update", propose, lacks = LACKS);
