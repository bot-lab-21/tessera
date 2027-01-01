//! Compressed block sparse attention (`Op::Qsa`) indexer rule for the NPU.

use crate::rope_util::{
    ROPE_COMMON_AXK, compile_tiered, core_split, exact_offset, swap_words, turn_words,
};
use tessera_ax8860_axk::{
    AxKernel, Axk, Const, IDS_AXK, INT_MATH_AXK, KeptKernel, KeptOut, LACKS, fp32_flag,
};
use tessera_graph::Op;
use tessera_lower::form::{U32_FORM, kv_read, plain};
use tessera_lower::{Draft, Keeping, Load, Ops, Read, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::including(
    include_str!("qsa.axk"),
    &[
        ("ids.axk", IDS_AXK),
        ("int_math.axk", INT_MATH_AXK),
        ("attend_common.axk", include_str!("attend_common.axk")),
        ("rope_common.axk", ROPE_COMMON_AXK),
    ],
);
const BEAT_BYTES: usize = 32;
const STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_qsa" as QsaTune;
    bk_tile = 16, knob 1..=1024;
    copy_tile = 64, knob 1..=1024;
    score_tile = 128, knob 16..=1024;
    seg_picks = 32, knob 1..=1024;
    seg_rows = 16, knob 1..=1024;
    core_rows = 4, knob 1..=1024;
    max_cores = 4, knob 1..=4;
}

fn fbits(v: f32) -> i32 {
    v.to_bits().cast_signed()
}

fn seq_words(n: usize) -> Vec<i32> {
    (0..n.max(1)).map(|i| fbits(i as f32)).collect()
}

fn mask_words(n: usize, pad: usize) -> Vec<i32> {
    (0..pad)
        .map(|i| fbits(if i < n { 1.0 } else { 0.0 }))
        .collect()
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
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
    let p_pad = picks.next_multiple_of(STEP);
    let use_conv = has_cache == 1 && fq == 0 && fbk == 0;
    let copy_tile = tune
        .copy_tile()
        .min(blocks_ctx.max(1))
        .min((65_536 / (d_pad * bk_eb)).max(1));
    let base_params = [
        ("n_cores", n_cores),
        ("active_cores", active_cores),
        ("ragged", usize::from(op.ragged)),
        ("has_cache", has_cache),
        ("slots", slots),
        ("rows", rows),
        ("queries", queries),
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
    ];
    let consts = [
        ("inv_dim", Const::Value(1.0 / dim as f32)),
        ("eps_word", Const::Words(vec![fbits(op.eps)])),
        ("dim_mask", Const::Words(mask_words(dim, d_pad))),
        ("rot_mask", Const::Words(mask_words(rotary, r_pad))),
        (
            "turn_words",
            Const::Words(turn_words(rotary, r_pad, rotary / 2, op.theta, true)),
        ),
        ("hswap_words", Const::Words(swap_words(rotary, r_pad, true))),
        ("blk_idx_words", Const::Words(seq_words(b_pad))),
        ("pick_idx_words", Const::Words(seq_words(p_pad))),
    ];
    let keeping = cached_bk.map(|_| tree.keeping());
    let copy_cache = usize::from(keeping == Some(Keeping::Peeks));
    let mut p0 = base_params.to_vec();
    p0.push(("copy_cache", copy_cache));
    let max_bt = if has_cache == 0 {
        tune.bk_tile().min(blocks.max(1))
    } else {
        1
    };
    let max_sg = (tune.score_tile().min(if use_conv { 128 } else { 1024 }) / STEP)
        .max(1)
        .min(b_pad / STEP);
    let max_sp = tune.seg_picks().min(block_topk.max(1));
    let max_sr = if has_cache == 1 {
        tune.seg_rows().min(rows)
    } else {
        1
    };
    let (text, sg, [bt, sp, sr]) = compile_tiered(
        &KERNEL,
        tree,
        &p0,
        &consts,
        [
            ("bk_tile", max_bt),
            ("seg_picks", max_sp),
            ("seg_rows", max_sr),
        ],
        ("score_groups", max_sg),
    )?;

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
    let (kept_out, commit_text) = match cached_bk {
        Some(bk) => {
            let ct = if keeping == Some(Keeping::Peeks) {
                let mut pc = base_params.to_vec();
                pc.extend([
                    ("copy_cache", 0),
                    ("bk_tile", bt),
                    ("seg_picks", sp),
                    ("seg_rows", sr),
                ]);
                Some(
                    KERNEL
                        .largest_with(tree, &pc, &consts, "score_groups", sg)?
                        .0,
                )
            } else {
                None
            };
            reads.push(Read::Kept(bk));
            let bf = bk_form?;
            read_forms.push(bf);
            writes.push(bf);
            (KeptOut::Single(keeping?), ct)
        }
        None => (KeptOut::None, None),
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
    let mut read_bytes = vec![
        if scored {
            qf.bytes(rows * heads * dim) as f64
        } else {
            0.0
        },
        k_form.bytes(k_read_blocks * compress * dim) as f64,
        knf.bytes(dim) as f64,
    ];
    let mut written = U32_FORM.bytes(out_len) as f64;
    if let Some(bf) = bk_form {
        let bk_read_blocks = (if copy_cache == 1 {
            slots * blocks_ctx
        } else {
            0
        }) + if scored { rows * blocks } else { 0 };
        read_bytes.push(bf.bytes(bk_read_blocks * dim) as f64);
        let bk_write_blocks = if copy_cache == 1 {
            slots * blocks_ctx
        } else {
            hit_blocks
        };
        written += bf.bytes(bk_write_blocks * dim) as f64;
    }
    let work = (k_read_blocks * compress * dim
        + if scored {
            rows * blocks * heads * dim
        } else {
            0
        })
    .max(1);
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: read_bytes,
        trip: Ops {
            float: 16.0,
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: work.div_ceil(16 * active_cores) as f64,
        group: 1,
        threads: active_cores,
        written,
        ..Load::default()
    };
    let base = AxKernel {
        name: "ax8860_qsa",
        text,
        sizes: vec![rows, slots, blocks, heads, dim, picks],
        work,
        reads: read_forms,
        writes,
        load,
    };
    let kernel = KeptKernel {
        base,
        kept_out,
        skip_tail: 0,
        commit_text,
    };
    Some(vec![Draft::new(kernel, reads, out_len)])
}

tessera_lower::rule!("ax8860_qsa", propose, lacks = LACKS);
