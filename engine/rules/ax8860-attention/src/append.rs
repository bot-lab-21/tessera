//! Writes rows into kept rows by slot and position.

use crate::BEAT_BYTES;
use tessera_ax8860_axk::{AxKernel, Axk, LACKS, fp32_flag};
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
    let params = [
        ("batch", batch),
        ("width", width),
        ("slots", node.shape[0]),
        ("context", context),
        ("ring", usize::from(ring)),
        ("fp32_rows", fp32_flag(x_form)?),
        ("fp32_kept", fp32_flag(form)?),
    ];
    let (text, _) = KERNEL.largest(tree, &params, "rows", batch.min(tune.rows()))?;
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
