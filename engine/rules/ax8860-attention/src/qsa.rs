//! Compressed block sparse attention (`Op::Qsa`) indexer rule for the NPU.

use crate::rope_util::{ROPE_COMMON_AXK, core_split, exact_offset, swap_words, turn_words};
use tessera_ax8860_axk::{
    AxKernel, Axk, Const, IDS_AXK, INT_MATH_AXK, KeptKernel, KeptOut, LACKS, fp32_flag,
};
use tessera_graph::Op;
use tessera_lower::form::{F32_FORM, U32_FORM, kv_read, plain};
use tessera_lower::{Draft, Keeping, Read, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::including(
    include_str!("qsa.axk"),
    &[
        ("ids.axk", IDS_AXK),
        ("int_math.axk", INT_MATH_AXK),
        ("attend_common.axk", include_str!("attend_common.axk")),
        ("rope_common.axk", ROPE_COMMON_AXK),
    ],
);
const STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_qsa" as QsaTune;
    bk_tile = 16, knob 1..=1024;
    copy_tile = 64, knob 1..=1024;
    score_tile = 128, knob 16..=1024;
    seg_rows = 16, knob 1..=1024;
    // Rows sorted in one pass.
    row_batch = 8, knob 1..=8;
    // Vector units that share a sort.
    sort_units = 4, knob 1..=4;
    // Instruction buffer size in kilobytes.
    prog_kb = 1536, knob 256..=4096;
    // Kilobytes for a program to try first.
    least_kb = 360, knob 256..=4096;
    core_rows = 4, knob 1..=1024;
    max_cores = 4, knob 1..=4;
}

fn fbits(v: f32) -> i32 {
    v.to_bits().cast_signed()
}

/// The slot and position of each row of whole slots.
fn whole_rows(rows: usize, queries: usize) -> Option<[Vec<i32>; 2]> {
    let (mut slots, mut positions) = (Vec::new(), Vec::new());
    for row in 0..rows.next_multiple_of(STEP) {
        let row = row.min(rows - 1);
        slots.push(i32::try_from(row / queries).ok()?);
        positions.push(i32::try_from(row % queries).ok()?);
    }
    Some([slots, positions])
}

/// Byte offsets of the first row of each pass.
fn pass_words(
    [cores, active]: [usize; 2],
    [rows, each, most]: [usize; 3],
    [q_row, out_row]: [usize; 2],
) -> Option<Vec<i32>> {
    let mut words = vec![0i32; cores * (most + 1) * 8];
    for (at, line) in words.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let (core, pass) = (at / (most + 1), at % (most + 1));
        let first = core * (rows / active) + core.min(rows % active);
        let own = rows / active + usize::from(core < rows % active);
        if core >= active || pass >= own.div_ceil(each) {
            line[7] = 1;
            continue;
        }
        let row = first + (pass * each).min(own - each);
        let offsets = [
            row * q_row,
            0,
            row * 4,
            row * 4,
            row * out_row,
            0,
            (at + 1) * 32,
        ];
        for (word, offset) in line.iter_mut().zip(offsets) {
            *word = i32::try_from(offset).ok()?;
        }
    }
    Some(words)
}

/// Byte offsets of the slots, one in each line.
fn slot_offsets(slots: usize, slot_bytes: usize) -> Option<Vec<i32>> {
    let mut words = vec![0i32; slots * 8];
    for slot in 0..slots {
        words[slot * 8] = i32::try_from(slot.checked_mul(slot_bytes)?).ok()?;
    }
    Some(words)
}

fn mask_words(n: usize, pad: usize) -> Vec<i32> {
    (0..pad)
        .map(|i| fbits(if i < n { 1.0 } else { 0.0 }))
        .collect()
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.lanes != STEP {
        return None;
    }
    let node = tree.node(at);
    let Term::Op(Op::Qsa(op)) = node.term else {
        return None;
    };
    if op.mrope.is_some() {
        return None;
    }
    let [q, k, kn] = [node.args[0], node.args[1], node.args[2]];
    let &[slots, keys, dim] = &tree.node(k).shape[..] else {
        return None;
    };
    let compress = op.compress as usize;
    let picks = op.picks() as usize;
    let rotary = op.rotary as usize;
    if compress == 0
        || picks == 0
        || slots == 0
        || keys < compress
        || dim == 0
        || rotary > dim
        || rotary > 128
        || !rotary.is_multiple_of(2)
        || !op.eps.is_finite()
        || (rotary > 0 && (!op.theta.is_finite() || op.theta <= 0.0))
    {
        return None;
    }
    let block_topk = (op.budget / op.compress) as usize;
    let (rows, queries, heads, context, k_form) = if op.ragged {
        let &[rows, heads, qd] = &tree.node(q).shape[..] else {
            return None;
        };
        if qd != dim {
            return None;
        }
        let (ctx, kf) = if let Term::Op(Op::Append(ki)) = tree.node(k).term {
            let (_, layout, ctx) = tree.kept_layout(ki)?;
            if layout.name() != "dense" || ctx == 0 {
                return None;
            }
            (ctx, kv_read(tree.node(k).form))
        } else {
            (keys, plain(tree.node(k).form))
        };
        (rows, 1usize, heads, ctx, kf)
    } else {
        let &[qs, queries, heads, qd] = &tree.node(q).shape[..] else {
            return None;
        };
        if qs != slots || qd != dim {
            return None;
        }
        (
            slots * queries,
            queries,
            heads,
            keys,
            plain(tree.node(k).form),
        )
    };
    if rows == 0 || heads == 0 || !context.is_multiple_of(compress) || tree.node(kn).shape != [dim]
    {
        return None;
    }

    let (qf, knf) = (plain(tree.node(q).form), plain(tree.node(kn).form));
    let (fq, fk, fkn) = (fp32_flag(qf)?, fp32_flag(k_form)?, fp32_flag(knf)?);
    let cached_bk = if let Some(bk) = op.block_cache {
        if !op.ragged || !dim.is_multiple_of(compress) {
            return None;
        }
        let (_, layout, c) = tree.kept_layout(bk)?;
        if layout.name() != "dense" || c != context {
            return None;
        }
        Some(bk)
    } else {
        None
    };
    let (has_cache, bk_form, fbk) = match cached_bk {
        Some(bk) => {
            let f = kv_read(tree.kept_row_form(bk));
            (1usize, Some(f), fp32_flag(f)?)
        }
        None => (0usize, None, 1usize),
    };
    let blocks = keys / compress;
    let blocks_ctx = context / compress;
    let (k_eb, bk_eb) = (2 + 2 * fk, 2 + 2 * fbk);
    if has_cache == 1 {
        let total = slots.checked_mul(blocks_ctx)?;
        if !exact_offset(total, compress.checked_mul(dim)?.checked_mul(k_eb)?)
            || !exact_offset(total, dim.checked_mul(bk_eb)?)
        {
            return None;
        }
    }

    let tune = QsaTune::at(&tree.knobs, plan_target(tree, rows));
    let (active_cores, n_cores) = core_split(rows, tune.core_rows(), tune.max_cores());
    let d_pad = dim.next_multiple_of(STEP);
    let r_pad = rotary.next_multiple_of(STEP).max(STEP);
    let b_pad = blocks.next_multiple_of(STEP).max(STEP);
    let use_conv = has_cache == 1 && fq == 0 && fbk == 0;
    let copy_tile = tune
        .copy_tile()
        .min(blocks.max(1))
        .min((65_536 / (d_pad * bk_eb)).max(1));
    let row_batch = tune.row_batch().min(rows / active_cores);
    let max_passes = rows.div_ceil(active_cores).div_ceil(row_batch);
    let row_bytes = [
        heads.checked_mul(dim)?.checked_mul(2 + 2 * fq)?,
        picks.checked_mul(4)?,
    ];
    let steps = pass_words(
        [n_cores, active_cores],
        [rows, row_batch, max_passes],
        row_bytes,
    )?;
    let base_params = [
        ("n_cores", n_cores),
        ("active_cores", active_cores),
        ("ragged", usize::from(op.ragged)),
        ("has_cache", has_cache),
        ("slots", slots),
        ("rows", rows),
        ("context", context),
        ("keys", keys),
        ("heads", heads),
        ("dim", dim),
        ("compress", compress),
        ("block_topk", block_topk),
        ("picks", picks),
        ("rotary", rotary),
        ("fp32_q", fq),
        ("fp32_k", fk),
        ("fp32_kn", fkn),
        ("fp32_bk", fbk),
        ("copy_tile", copy_tile),
        ("seg_rows", tune.seg_rows().min(rows)),
        ("row_batch", row_batch),
        ("max_passes", max_passes),
        ("phases", b_pad.next_power_of_two().ilog2() as usize),
        ("sort_units", 1 << tune.sort_units().ilog2()),
        ("prog_kb", tune.prog_kb()),
    ];
    let [sl, pos] = whole_rows(rows, queries)?;
    let consts = vec![
        ("inv_dim", Const::Value(1.0 / dim as f32)),
        ("eps_word", Const::Words(vec![fbits(op.eps)])),
        ("dim_mask", Const::Words(mask_words(dim, d_pad))),
        ("rot_mask", Const::Words(mask_words(rotary, r_pad))),
        (
            "turn_words",
            Const::Words(turn_words(rotary, r_pad, rotary / 2, op.theta, true)),
        ),
        ("hswap_words", Const::Words(swap_words(rotary, r_pad, true))),
        ("step_words", Const::Words(steps)),
        ("row_slots", Const::Words(sl)),
        ("row_positions", Const::Words(pos)),
    ];
    let keeping = cached_bk.map(|_| tree.keeping());
    let peeks = keeping == Some(Keeping::Peeks);
    let max_sg = (tune.score_tile().min(if use_conv { 128 } else { 1024 }) / STEP)
        .max(1)
        .min(b_pad / STEP);
    // A commit only updates the block keys.
    let build = |commits: bool| {
        let (copies, picking) = (peeks && !commits, usize::from(!commits));
        let kept = if has_cache == 1 && !copies {
            blocks_ctx
        } else {
            blocks
        };
        let begins = slot_offsets(slots, kept.checked_mul(dim)?.checked_mul(bk_eb)?)?;
        let mut all = consts.clone();
        all.push(("slot_offs", Const::Words(begins)));
        let mut params = base_params.to_vec();
        params.extend([("copy_cache", usize::from(copies)), ("picking", picking)]);
        let mut bk_tile = if has_cache == 1 {
            1
        } else {
            tune.bk_tile().min(blocks)
        };
        while bk_tile > 0 {
            let mut params = params.clone();
            params.push(("bk_tile", bk_tile));
            if let Some((text, groups)) =
                KERNEL.largest_with(tree, &params, &all, "score_groups", max_sg)
            {
                params.push(("score_groups", groups));
                let least = ("prog_kb", tune.least_kb());
                let small = KERNEL.least_with(tree, &params, &all, least);
                return Some(small.unwrap_or(text));
            }
            bk_tile /= 2;
        }
        None
    };
    let text = build(false)?;
    let commit_text = if peeks { Some(build(true)?) } else { None };

    let mut reads = vec![Read::Node(q), Read::Node(k), Read::Node(kn)];
    let mut read_forms = vec![qf, k_form, knf];
    if op.ragged {
        let (sl, pos) = (*node.args.get(3)?, *node.args.get(4)?);
        if tree.node(sl).form.name() != "u32" || tree.node(pos).form.name() != "u32" {
            return None;
        }
        reads.extend([Read::Node(sl), Read::Node(pos)]);
        read_forms.extend([U32_FORM, U32_FORM]);
    }
    let mut writes = vec![U32_FORM];
    let kept_out = match cached_bk {
        Some(bk) => {
            reads.push(Read::Kept(bk));
            let bf = bk_form?;
            read_forms.push(bf);
            writes.push(bf);
            KeptOut::Single(keeping?)
        }
        None => KeptOut::None,
    };
    let out_len = rows * picks;
    let hit_blocks = rows.min(slots * blocks);
    let scored = blocks > block_topk;
    let k_read_blocks = if has_cache == 1 {
        hit_blocks
    } else if scored {
        slots * blocks
    } else {
        0
    };
    let work = (k_read_blocks * compress * dim
        + if scored {
            rows * blocks * heads * dim
        } else {
            0
        })
    .max(1);
    let scratch = if has_cache == 0 {
        slots * blocks * dim
    } else {
        0
    };
    if scratch > 0 {
        writes.push(F32_FORM);
    }
    let base = AxKernel {
        name: "ax8860_qsa",
        text,
        sizes: vec![rows, slots, blocks, heads, dim, picks],
        work,
        reads: read_forms,
        writes,
    };
    let kernel = KeptKernel {
        base,
        kept_out,
        skip_tail: 0,
        passes: max_passes.into(),
        commit_text,
    };
    Some(vec![Draft::new(kernel, reads, out_len).scratch(scratch)])
}

tessera_lower::rule!("ax8860_qsa", propose, lacks = LACKS);
