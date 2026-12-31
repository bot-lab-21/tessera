//! Rows of a table that a list of ids selects.

use tessera_ax8860_axk::{AxKernel, Axk, LACKS, is_bf16};
use tessera_graph::{Op, Select};
use tessera_lower::{Draft, Load, Ops, T, Term, Tree, plan_target};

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
    // Cycles to select one row, with its address.
    row_cycles = 290, knob 1..=65_536;
    // Cycles that pay for the launch of 4 cores.
    core_cycles = 16_000, knob 0..=u32::MAX as u64;
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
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
    let cores = match jobs >= 4 && cycles >= tune.core_cycles() {
        true => 4,
        false => 1,
    };
    let params = [
        ("n_cores", cores),
        ("rows", rows),
        ("table_rows", table_rows),
        ("width", width),
        ("fp32_table", usize::from(!from_bf16)),
        ("fp32_results", usize::from(!to_bf16)),
        ("group", group),
    ];
    let (text, _) = KERNEL.largest(tree, &params, "tile", jobs.div_ceil(cores))?;
    let len = rows * width;
    let threads = cores * SDMA_UNITS;
    let kernel = AxKernel {
        name: "ax8860_gather",
        text,
        sizes: vec![rows, width, form.bytes(width), out.bytes(width)],
        work: len,
        reads: vec![form, tree.node(ids).form],
        writes: vec![out],
        load: Load {
            reads: vec![form.bytes(len) as f64, (rows * size_of::<u32>()) as f64],
            trip: Ops {
                loads: 1.0,
                width: BEAT_BYTES as f64,
                fresh: 1.0,
                ..Ops::default()
            },
            trips: (rows * row_beats).div_ceil(threads) as f64,
            group: 1,
            threads,
            written: out.bytes(len) as f64,
            flight: BEAT_BYTES as f64,
            ..Load::default()
        },
    };
    Some(vec![Draft::new(kernel, [table, ids], len)])
}

tessera_lower::rule!("ax8860_gather", propose, lacks = LACKS);
