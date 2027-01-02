//! Softmax-gated KV pooling lowering rule for the NPU.

use crate::ATTEND_INCLUDES;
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
    group_batch = 64, knob 1..=128;
    // Minimum rows for contiguous prefill fast path.
    fast_batch = 16, knob 2..=1024;
    // Minimum work units to split across cores.
    core_rows = 4, knob 1..=1024;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn lcm(a: usize, b: usize) -> usize {
    a / gcd(a, b) * b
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

struct FastTables {
    max_blks: usize,
    step_rows: usize,
    steps: Vec<i32>,
    prefs: Vec<i32>,
}

fn fast_tables(
    fast_cores: usize,
    batch: usize,
    groups_use: usize,
    group_batch: usize,
    (ratio, dim, val_bytes, out_bytes): (usize, usize, usize, usize),
    n_prefs: usize,
) -> Option<FastTables> {
    let max_blks = groups_use.div_ceil(fast_cores) / group_batch;
    let stride = max_blks + 1;
    let step_rows = n_prefs.checked_mul(fast_cores)?.checked_mul(stride)?;
    if step_rows.checked_mul(64)? > i32::MAX as usize {
        return None;
    }
    let row_in = dim.checked_mul(val_bytes)?;
    let row_out = dim.checked_mul(out_bytes)?;
    if batch.checked_mul(row_in.max(row_out))? > i32::MAX as usize {
        return None;
    }
    let mut steps = vec![0i32; step_rows * 16];
    let mut prefs = vec![0i32; n_prefs * 16];
    let groups_full = batch / ratio;
    for pref in 0..n_prefs {
        for c in 0..fast_cores {
            let g_start = c * groups_use / fast_cores;
            let g_end = (c + 1) * groups_use / fast_cores;
            let full_blks = (g_end - g_start) / group_batch;
            // Core 0 also has the extra group of aligned rows.
            let extra = usize::from(pref == 0 && c > 0) * (groups_full - groups_use);
            let g_start = g_start + extra;
            let base = (pref * fast_cores + c) * stride;
            let first = pref + g_start * ratio;
            prefs[pref * 16 + c] = (base * 64) as i32;
            prefs[pref * 16 + 8 + c] = (first * row_in) as i32;
            prefs[pref * 16 + 12 + c] = (first * row_out) as i32;
            for i in 0..full_blks {
                let row = base + i;
                let r0 = pref + (g_start + i * group_batch) * ratio;
                steps[row * 16] = (r0 * row_in) as i32;
                steps[row * 16 + 1] = (r0 * row_out) as i32;
                steps[row * 16 + 7] = ((base + i + 1) * 64) as i32;
            }
            let rem_r0 = pref + (g_start + full_blks * group_batch) * ratio;
            let end_row = base + full_blks;
            steps[end_row * 16] = (rem_r0 * row_in) as i32;
            steps[end_row * 16 + 1] = (rem_r0 * row_out) as i32;
            steps[end_row * 16 + 15] = 1;
        }
        let last_g = pref + groups_use.saturating_sub(1) * ratio;
        let t_start = pref + groups_use * ratio;
        let rem_tail = batch.saturating_sub(t_start);
        prefs[pref * 16 + 4] = (last_g * row_in) as i32;
        prefs[pref * 16 + 5] = (pref as f32).to_bits().cast_signed();
        prefs[pref * 16 + 6] = (t_start as f32).to_bits().cast_signed();
        prefs[pref * 16 + 7] = (rem_tail as f32).to_bits().cast_signed();
    }
    Some(FastTables {
        max_blks: max_blks.max(1),
        step_rows,
        steps,
        prefs,
    })
}

fn slot_step_words(
    batch: usize,
    row_tile: usize,
    dim: usize,
    val_bytes: usize,
    out_bytes: usize,
) -> Option<(usize, Vec<i32>)> {
    let full_passes = batch / row_tile;
    if full_passes < 2 || !row_tile.is_multiple_of(8) {
        return None;
    }
    let rows = full_passes + 1;
    if rows.checked_mul(64)? > i32::MAX as usize {
        return None;
    }
    let row_in = dim.checked_mul(val_bytes)?;
    let row_out = dim.checked_mul(out_bytes)?;
    if batch.checked_mul(row_in.max(row_out).max(4))? > i32::MAX as usize {
        return None;
    }
    let mut words = vec![0i32; rows * 16];
    for p in 0..full_passes {
        let r0 = p * row_tile;
        words[p * 16] = (r0 * 4) as i32;
        words[p * 16 + 1] = (r0 * row_in) as i32;
        words[p * 16 + 2] = (r0 * row_out) as i32;
        words[p * 16 + 7] = ((p + 1) * 64) as i32;
    }
    words[full_passes * 16 + 15] = 1;
    Some((rows, words))
}

fn pool_ramp_words(n: usize, ratio: usize) -> Vec<i32> {
    let one = 1.0f32.to_bits().cast_signed();
    let mut words = vec![0i32; n * 8];
    for i in 0..n {
        words[i * 8] = (i as f32).to_bits().cast_signed();
        if i.is_multiple_of(ratio) {
            words[i * 8 + 1] = one;
        } else {
            words[i * 8 + 2] = one;
        }
    }
    words
}

struct CompileCfg {
    inv_dim: f32,
    eps: f32,
    ratio: usize,
    batch: usize,
    dim: usize,
    seqs: usize,
    ragged: bool,
    val_b: usize,
    out_b: usize,
    min_ramp: usize,
    max_tile: usize,
}

fn compile_pool(
    tree: &Tree,
    base: &[(&'static str, usize)],
    cfg: &CompileCfg,
    (slot_offs, fast_steps, pref_tbl): (&[i32], &[i32], &[i32]),
) -> Option<(&'static str, usize)> {
    let mut tile = cfg.max_tile.max(1);
    while tile > 0 {
        let ramp_n = cfg.min_ramp.max(tile).max(8).div_ceil(8) * 8;
        let (sl_loop, sl_rows, sl_words) = if cfg.ragged && cfg.seqs == 1 {
            match slot_step_words(cfg.batch, tile, cfg.dim, cfg.val_b, cfg.out_b) {
                Some((rows, words)) => (1, rows, words),
                None => (0, 1, vec![0i32; 16]),
            }
        } else {
            (0, 1, vec![0i32; 16])
        };
        let mut params = base.to_vec();
        params.push(("row_tile", tile));
        params.push(("ramp_n", ramp_n));
        params.push(("slot_loop", sl_loop));
        params.push(("slot_rows", sl_rows));
        let consts = [
            ("inv_dim", Const::Value(cfg.inv_dim)),
            ("eps_val", Const::Value(cfg.eps)),
            (
                "ramp_words",
                Const::Words(pool_ramp_words(ramp_n, cfg.ratio)),
            ),
            ("slot_offs", Const::Words(slot_offs.to_vec())),
            ("fast_steps", Const::Words(fast_steps.to_vec())),
            ("pref_words", Const::Words(pref_tbl.to_vec())),
            ("slot_steps", Const::Words(sl_words)),
        ];
        if let Some(text) = KERNEL.exact_with(tree, &params, &consts) {
            return Some((text, tile));
        }
        tile /= 2;
    }
    None
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.lanes != 16 {
        return None;
    }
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
    let groups_common = if batch >= 2 * ratio {
        (batch - (ratio - 1)) / ratio
    } else {
        groups
    };
    // For one group, the slow path is faster.
    let want_unaligned = ragged && groups_common >= 2;
    let groups_use = if want_unaligned {
        groups_common
    } else {
        groups
    };
    let n_prefs_want = if want_unaligned { ratio } else { 1 };
    let fast_cores_want = groups.min(tune.max_cores()).max(1);
    let use_fast = ragged
        && batch >= tune.fast_batch()
        && groups_use >= 1
        && has_slot_offs
        && fast_tables(
            fast_cores_want,
            batch,
            groups_use,
            1,
            (ratio, dim, val_b, out_b),
            n_prefs_want,
        )
        .is_some();
    let use_unaligned = use_fast && want_unaligned;
    let n_prefs = if use_unaligned { ratio } else { 1 };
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
    let chk_unit = lcm(ratio, 8);
    let chk_max = (512 / chk_unit).max(1) * chk_unit;
    let chk_len = if use_fast {
        batch.next_multiple_of(chk_unit).min(chk_max)
    } else {
        8
    };
    let min_ramp = if ragged {
        seqs.max(2 * ratio).max(if use_fast { chk_len } else { 8 })
    } else {
        8
    };
    let max_tile = tune.row_tile().min(batch).max(1);
    let sr = usize::from(can_single);
    let uf = usize::from(use_fast);
    let uu = usize::from(use_unaligned);
    let make_base =
        |ac: usize, fc: usize, cs: usize, srow: usize, gb: usize, mb: usize, srows: usize| {
            let nc = if ac > 1 || (uf == 1 && fc > 1) { 4 } else { 1 };
            [
                ("n_cores", nc),
                ("active_cores", ac),
                ("fast_cores", fc),
                ("ragged", usize::from(ragged)),
                ("single_row", srow),
                ("use_fast", uf),
                ("use_unaligned", uu),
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
                ("step_rows", srows),
                ("n_prefs", n_prefs),
                ("chk_len", chk_len),
            ]
        };

    let try_build = |ac: usize, cs: usize, srow: usize, tile_cap: usize| {
        let mut gb = if use_fast {
            tune.group_batch().min(groups.div_ceil(fast_cores)).max(1)
        } else {
            tune.group_batch()
        };
        let ccfg = CompileCfg {
            inv_dim,
            eps: cfg.eps,
            ratio,
            batch,
            dim,
            seqs,
            ragged,
            val_b,
            out_b,
            min_ramp,
            max_tile: tile_cap,
        };
        while gb > 0 {
            let ft = if use_fast {
                match fast_tables(
                    fast_cores,
                    batch,
                    groups_use,
                    gb,
                    (ratio, dim, val_b, out_b),
                    n_prefs,
                ) {
                    Some(v) => v,
                    None => {
                        gb /= 2;
                        continue;
                    }
                }
            } else {
                FastTables {
                    max_blks: 1,
                    step_rows: 1,
                    steps: vec![0i32; 16],
                    prefs: vec![0i32; n_prefs * 16],
                }
            };
            let base = make_base(ac, fast_cores, cs, srow, gb, ft.max_blks, ft.step_rows);
            let tables = (&slot_offs[..], &ft.steps[..], &ft.prefs[..]);
            if let Some((text, tile)) = compile_pool(tree, &base, &ccfg, tables) {
                return Some((text, tile, ft.max_blks));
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
