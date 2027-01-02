//! Softmax-gated KV pooling lowering rule for the NPU.

use crate::ATTEND_INCLUDES;
use crate::cache_comp::ramp_words;
use tessera_ax8860_axk::{AxKernel, Axk, Const, KeptKernel, KeptOut, LACKS, fp32_flag};
use tessera_graph::Op;
use tessera_lower::form::F32_FORM;
use tessera_lower::{Draft, Keeping, Read, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::including(include_str!("pool_kv.axk"), ATTEND_INCLUDES);
/// Minimum vector width alignment in elements.
const DIM_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_pool_kv" as PoolTune;
    // Rows of one ragged pass.
    row_tile = 64, knob 1..=u32::MAX as u64;
    // Rows batched per pooled RMSNorm step.
    chunk_rows = 8, knob 1..=8;
    // Contiguous groups batched per segment.
    group_batch = 32, knob 1..=32;
    // Minimum rows for contiguous prefill fast path.
    fast_batch = 16, knob 2..=1024;
    // Minimum work units to split across cores.
    core_rows = 4, knob 1..=1024;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
}

fn slot_offset_words(slots: usize, ratio: usize, dim: usize) -> Option<Vec<i32>> {
    let stride = 2usize
        .checked_mul(ratio)?
        .checked_mul(dim)?
        .checked_mul(4)?;
    if slots.saturating_sub(1).checked_mul(stride)? > i32::MAX as usize {
        return None;
    }
    let mut words = vec![0i32; slots * 8];
    for s in 0..slots {
        words[s * 8] = (s * stride) as i32;
    }
    Some(words)
}

fn fast_step_words(
    fast_cores: usize,
    groups: usize,
    group_batch: usize,
    ratio: usize,
    dim: usize,
    (val_bytes, out_bytes): (usize, usize),
) -> Option<(usize, usize, Vec<i32>)> {
    let max_blks = groups.div_ceil(fast_cores) / group_batch;
    let stride = max_blks + 1;
    let total_rows = fast_cores.checked_mul(stride)?;
    if total_rows.checked_mul(64)? > i32::MAX as usize {
        return None;
    }
    let row_in = ratio.checked_mul(dim)?.checked_mul(val_bytes)?;
    let row_out = ratio.checked_mul(dim)?.checked_mul(out_bytes)?;
    if groups.checked_mul(row_in.max(row_out))? > i32::MAX as usize {
        return None;
    }
    let mut words = vec![0i32; total_rows * 16];
    for c in 0..fast_cores {
        let g_start = c * groups / fast_cores;
        let g_end = (c + 1) * groups / fast_cores;
        let full_blks = (g_end - g_start) / group_batch;
        let base = c * stride;
        for i in 0..full_blks {
            let row = base + i;
            let g0 = g_start + i * group_batch;
            words[row * 16] = (g0 * row_in) as i32;
            words[row * 16 + 1] = (g0 * row_out) as i32;
            words[row * 16 + 7] = ((base + i + 1) * 64) as i32;
        }
        words[(base + full_blks) * 16 + 15] = 1;
    }
    Some((max_blks.max(1), stride, words))
}

fn compile_pool(
    tree: &Tree,
    base: &[(&'static str, usize)],
    (inv_dim, eps, min_ramp, max_tile): (f32, f32, usize, usize),
    (slot_offs, fast_steps): (&[i32], &[i32]),
) -> Option<(&'static str, usize)> {
    let mut tile = max_tile.max(1);
    while tile > 0 {
        let ramp_n = min_ramp.max(tile).max(8).div_ceil(8) * 8;
        let mut params = base.to_vec();
        params.push(("ramp_n", ramp_n));
        let consts = [
            ("inv_dim", Const::Value(inv_dim)),
            ("eps_val", Const::Value(eps)),
            ("ramp_words", Const::Words(ramp_words(ramp_n))),
            ("slot_offs", Const::Words(slot_offs.to_vec())),
            ("fast_steps", Const::Words(fast_steps.to_vec())),
        ];
        if let Some(hit) = KERNEL.largest_with(tree, &params, &consts, "row_tile", tile) {
            return Some(hit);
        }
        tile /= 2;
    }
    None
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::PoolKv(cfg)) = &node.term else {
        return None;
    };
    let ratio = cfg.ratio as usize;
    if ratio < 2 || !cfg.eps.is_finite() {
        return None;
    }
    let (&kv, &gate, &norm) = (node.args.first()?, node.args.get(1)?, node.args.get(2)?);
    let (kvn, gn, nn) = (tree.node(kv), tree.node(gate), tree.node(norm));
    if gn.shape != kvn.shape {
        return None;
    }
    let (fv, fnm, fo) = (
        fp32_flag(kvn.form)?,
        fp32_flag(nn.form)?,
        fp32_flag(node.form)?,
    );
    if fp32_flag(gn.form)? != fv {
        return None;
    }
    let (ragged, seqs, batch, dim, state_idx, extra) = match cfg.state {
        Some(idx) => {
            let &[rows, d] = &kvn.shape[..] else {
                return None;
            };
            let [sl, pos] = [*node.args.get(3)?, *node.args.get(4)?];
            if tree.node(sl).form.name() != "u32" || tree.node(pos).form.name() != "u32" {
                return None;
            }
            let seqs = *tree.fixed_kept(idx)?.first()?;
            (true, seqs, rows, d, Some(idx), Some([sl, pos]))
        }
        None => {
            let &[s, ctx, d] = &kvn.shape[..] else {
                return None;
            };
            (false, s, ctx, d, None, None)
        }
    };
    if seqs == 0 || batch == 0 || dim == 0 || !dim.is_multiple_of(DIM_STEP) || nn.shape != [dim] {
        return None;
    }
    let tune = PoolTune::at(&tree.knobs, plan_target(tree, batch));
    let keeping = state_idx.map(|_| tree.keeping());
    let copy_state = usize::from(keeping == Some(Keeping::Peeks));
    let val_b = if fv == 1 { 4 } else { 2 };
    let out_b = if fo == 1 { 4 } else { 2 };
    let slot_offs_opt = slot_offset_words(seqs, ratio, dim);
    let has_slot_offs = slot_offs_opt.is_some();
    let can_single = ragged && batch == 1 && copy_state == 0 && has_slot_offs;
    let groups = batch / ratio;
    let fast_cores_want = groups.min(tune.max_cores()).max(1);
    let use_fast = ragged
        && batch >= tune.fast_batch()
        && groups >= 1
        && has_slot_offs
        && fast_step_words(fast_cores_want, groups, 1, ratio, dim, (val_b, out_b)).is_some();
    let fast_cores = if use_fast { fast_cores_want } else { 1 };
    let slot_offs = slot_offs_opt.unwrap_or_else(|| vec![0i32; seqs * 8]);

    let work = if ragged { seqs } else { seqs * groups };
    let mut active = if can_single {
        1
    } else if work >= 2
        && tune.max_cores() >= 2
        && (if ragged { batch } else { work }) >= tune.core_rows()
    {
        work.min(tune.max_cores())
    } else {
        1
    };
    let inv_dim = 1.0 / dim as f32;
    let min_ramp = if ragged {
        seqs.max(ratio)
            .max(if use_fast { batch.min(256) } else { 8 })
    } else {
        8
    };
    let max_tile = tune.row_tile().min(batch).max(1);
    let sr = usize::from(can_single);
    let uf = usize::from(use_fast);
    let make_base =
        |ac: usize, fc: usize, cs: usize, srow: usize, gb: usize, mb: usize, st: usize| {
            let nc = if ac > 1 || (uf == 1 && fc > 1) { 4 } else { 1 };
            [
                ("n_cores", nc),
                ("active_cores", ac),
                ("fast_cores", fc),
                ("ragged", usize::from(ragged)),
                ("single_row", srow),
                ("use_fast", uf),
                ("slots", seqs),
                ("batch", batch),
                ("dim", dim),
                ("ratio", ratio),
                ("fp32_val", fv),
                ("fp32_norm", fnm),
                ("fp32_out", fo),
                ("copy_state", cs),
                ("chunk_rows", tune.chunk_rows()),
                ("group_batch", gb),
                ("max_blks", mb),
                ("step_stride", st),
            ]
        };

    let try_build = |ac: usize, cs: usize, srow: usize, tile_cap: usize| {
        let mut gb = if use_fast {
            tune.group_batch().min(groups.div_ceil(fast_cores)).max(1)
        } else {
            tune.group_batch()
        };
        while gb > 0 {
            let (mb, st, fs) = if use_fast {
                match fast_step_words(fast_cores, groups, gb, ratio, dim, (val_b, out_b)) {
                    Some(v) => v,
                    None => {
                        gb /= 2;
                        continue;
                    }
                }
            } else {
                (1, 1, vec![0i32; 16])
            };
            let base = make_base(ac, fast_cores, cs, srow, gb, mb, st);
            let tables = (&slot_offs[..], &fs[..]);
            if let Some((text, tile)) =
                compile_pool(tree, &base, (inv_dim, cfg.eps, min_ramp, tile_cap), tables)
            {
                return Some((text, tile, mb));
            }
            if !use_fast {
                break;
            }
            gb /= 2;
        }
        None
    };

    let (text, tile_used, max_blks) = if let Some(hit) = try_build(active, copy_state, sr, max_tile)
    {
        hit
    } else if active > 1 {
        active = 1;
        try_build(1, copy_state, sr, max_tile)?
    } else {
        return None;
    };
    let commit_sr = usize::from(ragged && batch == 1 && has_slot_offs);
    let commit_text = if keeping == Some(Keeping::Peeks) {
        Some(try_build(active, 0, commit_sr, tile_used)?.0)
    } else {
        None
    };

    let mut reads = vec![Read::Node(kv), Read::Node(gate), Read::Node(norm)];
    let mut read_forms = vec![kvn.form, gn.form, nn.form];
    if let (Some([sl, pos]), Some(idx)) = (extra, state_idx) {
        reads.extend([Read::Node(sl), Read::Node(pos), Read::Kept(idx)]);
        read_forms.extend([tree.node(sl).form, tree.node(pos).form, F32_FORM]);
    }
    let out_len = if ragged { batch } else { seqs * batch } * dim;
    let writes = if ragged {
        vec![node.form, F32_FORM]
    } else {
        vec![node.form]
    };
    let passes = if use_fast { max_blks } else { 1 };
    let kernel = KeptKernel {
        base: AxKernel {
            name: "ax8860_pool_kv",
            text,
            sizes: vec![seqs, batch, dim, ratio, active.max(fast_cores)],
            work: out_len * ratio * 6,
            reads: read_forms,
            writes,
        },
        kept_out: keeping.map_or(KeptOut::None, KeptOut::Single),
        skip_tail: 0,
        passes: passes.into(),
        commit_text,
    };
    Some(vec![Draft::new(kernel, reads, out_len)])
}

tessera_lower::rule!("ax8860_pool_kv", propose, lacks = LACKS);
