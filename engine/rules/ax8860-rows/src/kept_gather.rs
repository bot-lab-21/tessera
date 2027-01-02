//! Kept-table gather lowering rule for the NPU.

use tessera_ax8860_axk::{AxKernel, Axk, Const, INT_MATH_AXK, LACKS, fp32_flag};
use tessera_graph::{Op, Select};
use tessera_lower::{Draft, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::including(
    include_str!("kept_gather.axk"),
    &[("int_math.axk", INT_MATH_AXK)],
);

/// Feature tile alignment for vector operations.
const FEAT_STEP: usize = 16;
/// Exact fp32 integer limit for slot index conversion.
const MAX_SLOTS: usize = 1 << 23;

tessera_lower::knob_table! {
    kernel "ax8860_kept_gather" as KeptGatherTune;
    // Key rows per pipelined transfer tile.
    tile_k = 64, knob 1..=4096;
    // Feature columns per tile.
    tile_f = 1024, knob 16..=16_384;
    // Pipeline ring buffers in OCM.
    bufs = 8, knob 1..=16;
    // Minimum transferred bytes to launch 4 cores.
    core_bytes = 655_360, knob 0..=u32::MAX as u64;
    // Maximum cores to use.
    max_cores = 4, knob 1..=4;
}

fn slot_offsets(slots: usize, slot_bytes: usize) -> Vec<i32> {
    let mut words = Vec::with_capacity(slots * 8);
    for s in 0..slots {
        let off = ((s * slot_bytes) as u32).cast_signed();
        words.extend([off, 0, 0, 0, 0, 0, 0, 0]);
    }
    words
}

fn byte_bf16_words() -> Vec<i32> {
    let mut words = Vec::with_capacity(128);
    for i in 0..128usize {
        let lo = (((2 * i) as f32).to_bits() >> 16) as u16;
        let hi = (((2 * i + 1) as f32).to_bits() >> 16) as u16;
        words.push((u32::from(lo) | (u32::from(hi) << 16)) as i32);
    }
    words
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
    let Term::Op(Op::Append(index)) = tree.node(table).term else {
        return None;
    };
    if tree.node(ids).form.name() != "u32" {
        return None;
    }
    let (_, layout, context) = tree.kept_layout(index)?;
    let t_shape = &tree.node(table).shape;
    if t_shape.len() < 2 {
        return None;
    }
    let (slots, keys) = (t_shape[0], t_shape[1]);
    let ok_layout = layout.name() == "dense" || (layout.name() == "ring" && keys <= context);
    if !ok_layout || context == 0 || keys == 0 || keys > context || slots == 0 || slots >= MAX_SLOTS
    {
        return None;
    }
    let t_len = tree.elements(table);
    let rows = tree.elements(ids);
    let sk = slots.checked_mul(keys)?;
    if rows == 0 || !t_len.is_multiple_of(sk) {
        return None;
    }
    let feat = t_len / sk;
    if feat == 0 {
        return None;
    }
    let (t_form, out_form) = (tree.node(table).form, node.form);
    let (fp32_table, fp32_out) = (fp32_flag(t_form)?, fp32_flag(out_form)?);
    let slot_bytes = context.checked_mul(t_form.bytes(feat))?;
    let table_bytes = slots.checked_mul(slot_bytes)?;
    // Hardware SDMA offset register is 32 bits wide.
    if u32::try_from(table_bytes).is_err() {
        return None;
    }

    let out_len = rows.checked_mul(keys)?.checked_mul(feat)?;
    let read_bytes = t_form.bytes(out_len);
    let written_bytes = out_form.bytes(out_len);
    let tune = KeptGatherTune::at(&tree.knobs, plan_target(tree, rows));
    let (cores, split_k) =
        if tune.max_cores() >= 4 && read_bytes + written_bytes >= tune.core_bytes() {
            if rows >= 4 {
                (4, 0)
            } else if keys >= 4 {
                (4, 1)
            } else {
                (1, 0)
            }
        } else {
            (1, 0)
        };
    let k_own_max = if split_k == 1 {
        keys.div_ceil(cores)
    } else {
        keys
    };
    let consts = [
        ("slots_f", Const::Value(slots as f32)),
        ("slot_offs", Const::Words(slot_offsets(slots, slot_bytes))),
        ("byte_bf16", Const::Words(byte_bf16_words())),
    ];
    let mut tile_f = tune
        .tile_f()
        .min(feat.next_multiple_of(FEAT_STEP))
        .next_multiple_of(FEAT_STEP);
    let text = loop {
        let tk_max = tune.tile_k().min(k_own_max).max(1);
        let k_blks_min = k_own_max.div_ceil(tk_max);
        let bufs = tune.bufs().min(k_blks_min.max(1)).max(1);
        let params = [
            ("n_cores", cores),
            ("split_k", split_k),
            ("rows", rows),
            ("slots", slots),
            ("context", context),
            ("keys", keys),
            ("feat", feat),
            ("tile_f", tile_f),
            ("bufs", bufs),
            ("fp32_table", fp32_table),
            ("fp32_out", fp32_out),
        ];
        if let Some((t, _)) = KERNEL.largest_with(tree, &params, &consts, "tile_k", tk_max) {
            break t;
        }
        if tile_f <= FEAT_STEP {
            return None;
        }
        tile_f = (tile_f / 2).next_multiple_of(FEAT_STEP);
    };

    let kernel = AxKernel {
        name: "ax8860_kept_gather",
        text,
        sizes: vec![rows, slots, keys, feat, fp32_table, fp32_out],
        work: out_len,
        reads: vec![t_form, tree.node(ids).form],
        writes: vec![out_form],
    };
    Some(vec![Draft::new(kernel, [table, ids], out_len)])
}

tessera_lower::rule!("ax8860_kept_gather", propose, lacks = LACKS);
