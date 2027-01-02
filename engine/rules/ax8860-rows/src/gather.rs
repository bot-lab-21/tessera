//! Rows of a table that a list of ids selects.

use tessera_ax8860_axk::{AxKernel, Axk, LACKS, is_bf16};
use tessera_graph::{Op, Select};
use tessera_lower::{Draft, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::new(include_str!("gather.axk"));
/// Ids in a full beat.
const LIST_STEP: usize = 8;
/// Bytes that an SDMA unit moves in one cycle.
const BEAT_BYTES: usize = 32;
const SDMA_UNITS: usize = 2;

tessera_lower::knob_table! {
    kernel "ax8860_gather" as GatherTune;
    // Lists of 8 ids in one job.
    lists = 1, knob 1..=128;
    // Batched ring buffers in OCM for dual-SDMA load and store.
    bufs = 128, knob 1..=256;
    // Cycles to select one row, with its address.
    row_cycles = 290, knob 1..=65_536;
    // Cycles that pay for the launch of 4 cores.
    core_cycles = 4_000, knob 0..=u32::MAX as u64;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.lanes != 16 {
        return None;
    }
    let node = tree.node(at);
    if node.term != Term::Op(Op::Select(Select::Gather)) {
        return None;
    }
    let (table, ids) = (node.args[0], node.args[1]);
    // Kept rows and parts of a table need other addresses.
    let is_kept = matches!(tree.node(table).term, Term::Op(Op::Append(_)));
    if is_kept || tree.share(table).is_some() {
        return None;
    }
    let table_rows = *tree.node(table).shape.first()?;
    let rows = tree.elements(ids);
    let width = tree.elements(table).checked_div(table_rows)?;
    let (form, out) = (tree.node(table).form, node.form);
    let (from_bf16, to_bf16) = (is_bf16(form)?, is_bf16(out)?);
    let tune = GatherTune::at(&tree.knobs, plan_target(tree, rows));

    let row_beats = form.bytes(width).max(out.bytes(width)).div_ceil(BEAT_BYTES);
    let cycles = rows * row_beats.max(tune.row_cycles()) / SDMA_UNITS;
    let group = LIST_STEP * tune.lists();
    let jobs = rows.div_ceil(group);
    let max_c = tune.max_cores().clamp(1, 4);
    let active = if max_c > 1 && jobs >= max_c && cycles >= tune.core_cycles() {
        max_c
    } else {
        1
    };
    let cores = if active > 1 { 4 } else { 1 };
    let own = jobs.div_ceil(active);
    let base = [
        ("n_cores", cores),
        ("active_cores", active),
        ("rows", rows),
        ("table_rows", table_rows),
        ("width", width),
        ("fp32_table", usize::from(!from_bf16)),
        ("fp32_results", usize::from(!to_bf16)),
        ("group", group),
    ];
    let mut bufs = tune.bufs().min(own).max(1);
    let text = loop {
        let params = [&base[..], &[("bufs", bufs)]].concat();
        if let Some((text, _)) = KERNEL.largest(tree, &params, "tile", own) {
            break text;
        }
        if bufs > 1 {
            bufs /= 2;
        } else {
            return None;
        }
    };
    let len = rows * width;
    let kernel = AxKernel {
        name: "ax8860_gather",
        text,
        sizes: vec![rows, width, form.bytes(width), out.bytes(width)],
        work: len,
        reads: vec![form, tree.node(ids).form],
        writes: vec![out],
    };
    Some(vec![Draft::new(kernel, [table, ids], len)])
}

tessera_lower::rule!("ax8860_gather", propose, lacks = LACKS);
