//! Writes rows into kept rows by slot and position.

use crate::BEAT_BYTES;
use tessera_ax8860_axk::{AxKernel, Axk, LACKS, fp32_flag, pick_cores};
use tessera_graph::Op;
use tessera_lower::{Draft, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::including(
    include_str!("append.axk"),
    &[("ids.axk", tessera_ax8860_axk::IDS_AXK)],
);

tessera_lower::knob_table! {
    kernel "ax8860_append" as AppendTune;
    // Most rows of one segment.
    rows = u32::MAX as usize, knob 1..=u32::MAX as u64;
    // Pairs per chunk for order check.
    check_rows = 256, knob 8..=1024;
    // Minimum rows to split across 4 cores.
    core_rows = 8, knob 1..=u32::MAX as u64;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::Append(index)) = node.term else {
        return None;
    };
    let (_, layout, context) = tree.kept_layout(index)?;
    let ring = layout.name() == "ring";
    // The kernel calculates the row from the slot and position.
    if (!ring && layout.name() != "dense") || context == 0 {
        return None;
    }
    let &[x, slots, positions] = &node.args[..] else {
        return None;
    };
    if node.shape.len() < 2 || node.shape[0] == 0 {
        return None;
    }
    let (x_form, form) = (tree.node(x).form, node.form);
    let width: usize = node.shape[2..].iter().product();
    if width == 0 || !form.bytes(width).is_multiple_of(BEAT_BYTES) {
        return None;
    }
    let ids = [slots, positions].map(|t| tree.node(t).form);
    if ids.iter().any(|f| f.name() != "u32") {
        return None;
    }
    let len = tree.elements(x);
    if len == 0 || !len.is_multiple_of(width) {
        return None;
    }
    let batch = len / width;
    let tune = AppendTune::at(&tree.knobs, plan_target(tree, batch));
    let cores = pick_cores(batch, tune.core_rows(), tune.max_cores());
    let wave = if ring { context.min(batch) } else { batch };
    let params = [
        ("n_cores", cores),
        ("batch", batch),
        ("width", width),
        ("slots", node.shape[0]),
        ("context", context),
        ("ring", usize::from(ring)),
        ("fp32_rows", fp32_flag(x_form)?),
        ("fp32_kept", fp32_flag(form)?),
        ("check_rows", tune.check_rows()),
    ];
    let max_rows = wave.div_ceil(cores).min(tune.rows()).max(1);
    let (text, _) = KERNEL.largest(tree, &params, "rows", max_rows)?;
    let kernel = AxKernel {
        name: "ax8860_append",
        text,
        sizes: vec![batch, width, usize::from(ring)],
        work: len,
        reads: vec![x_form, ids[0], ids[1]],
        writes: vec![form],
    };
    Some(vec![Draft::new(kernel, [x, slots, positions], len)])
}

tessera_lower::rule!("ax8860_append", propose, lacks = LACKS);
