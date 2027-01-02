//! General TENG FP32 and BF16 matmul lowering rule.

use tessera_ax8860_axk::{AxKernel, Axk, Const, LACKS, is_bf16};
use tessera_graph::Op;
use tessera_lower::{Draft, T, Term, Tree, plan_target};
use tessera_sites::Matmul;

static KERNEL: Axk = Axk::new(include_str!("gemm.axk"));
/// Inner tile alignment in elements.
const K_STEP: usize = 16;
/// Alignment handled by `ax8860_matmul`.
const CONV_STEP: usize = 16;
/// Outputs of one `conv.bf16` block.
const CONV_N: usize = 128;
/// Maximum inputs of one `conv.bf16` job.
const CONV_K_MAX: usize = 384;
/// Output columns per TENG reduction group.
const N_STEP: usize = 8;
/// FP32 column alignment for 16-byte SDMA stores.
const FP32_COL_ALIGN: usize = 4;

tessera_lower::knob_table! {
    kernel "ax8860_gemm" as GemmTune;
    // Output rows sharing one weight tile per segment.
    tile_m = 64, knob 1..=1024;
    // Output columns accumulated per segment in conv or de-interleave mode.
    tile_n = 512, knob 8..=8192;
    // Output columns accumulated per segment in TENG mode.
    teng_tile_n = 64, knob 8..=2048;
    // Inner elements loaded per K pass.
    tile_k = 1024, knob 16..=65536;
    // Maximum inner elements loaded per K pass in conv mode.
    conv_tile_k = 256, knob 16..=384;
    // Batches grouped into one segment when batch-split.
    seg_batches = 8, knob 1..=1024;
    // Core split axis: 0 auto, 1 rows, 2 cols.
    split_cols = 0, knob 0..=2;
    // Use exact BF16-split de-interleave for small K.
    small_k_deint = 1, knob 0..=1;
    // BF16 split terms for FP32 small-K de-interleave.
    deint_terms = 3, knob 1..=3;
    // Use exact BF16-split conv.bf16 for aligned FP32/mixed matmuls.
    fp32_conv = 1, knob 0..=1;
    // Minimum rows per batch to enable FP32 split-conv mode.
    fp32_conv_min_m = 2, knob 1..=1024;
    // Minimum per-core rows * cols to enable FP32 split-conv mode.
    fp32_conv_min_mn = 384, knob 1..=16384;
    // Split precision level for FP32 split-conv mode.
    fp32_conv_terms = 2, knob 1..=3;
    // Rotate K-block start per core for DRAM channel balance.
    kb_rotate = 1, knob 0..=1;
    // Double-buffer weight loads across K blocks.
    double_buf = 1, knob 0..=1;
    // Output rows needed to split across cores in row mode.
    core_rows = 4, knob 1..=1024;
    // Maximum Neutron cores for one launch.
    max_cores = 4, knob 1..=4;
}

/// Finite clamp bounds for `0..rem`, zeros beyond.
fn tail_bounds(width: usize, tile: usize) -> (Vec<i32>, Vec<i32>) {
    let rem = width % tile;
    let len = if rem == 0 {
        K_STEP
    } else {
        rem.next_multiple_of(K_STEP)
    };
    let (mut hi, mut lo) = (vec![0i32; len], vec![0i32; len]);
    let hi_w = f32::MAX.to_bits().cast_signed();
    let lo_w = (-f32::MAX).to_bits().cast_signed();
    let keep = if rem == 0 { len } else { rem };
    hi[..keep].fill(hi_w);
    lo[..keep].fill(lo_w);
    (hi, lo)
}

/// De-interleave permutation (`bf16[128, 128]` packed) and row selector (`fp32[k, 16]`).
fn deint_consts(k: usize) -> (Vec<i32>, Vec<i32>) {
    let g_cols = CONV_N / k;
    let mut p_words = vec![0u32; CONV_N * CONV_N / 2];
    let bf16_one = 0x3f80u32;
    for kk in 0..k {
        for c in 0..g_cols {
            let idx = (kk * g_cols + c) * CONV_N + (c * k + kk);
            p_words[idx / 2] |= bf16_one << (16 * (idx % 2));
        }
    }
    let p_i32 = p_words.into_iter().map(u32::cast_signed).collect();
    let mut xm = vec![0i32; k * K_STEP];
    let one_bits = 1.0f32.to_bits().cast_signed();
    for kk in 0..k {
        xm[kk * K_STEP + kk] = one_bits;
    }
    (p_i32, xm)
}

fn choose_split(
    tune: &GemmTune,
    rows: usize,
    batches: usize,
    n: usize,
    col_step: usize,
) -> (usize, usize) {
    let max_c = tune.max_cores().clamp(1, 4);
    let col_blks = n.div_ceil(col_step);
    let can_cols = max_c > 1 && col_blks >= 2;
    let can_rows = max_c > 1 && rows >= tune.core_rows().max(2);
    let split_cols = match tune.split_cols() {
        1 => false,
        2 => can_cols,
        _ => can_cols && batches < max_c && (rows < n || !can_rows),
    };
    let active = if split_cols {
        max_c.min(col_blks)
    } else if can_rows {
        max_c.min(rows)
    } else {
        1
    };
    (usize::from(split_cols && active > 1), active)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    // Picked expert products use `ax8860_experts`, not general gemm.
    if tree.site::<Matmul>(at).and_then(|s| s.picked).is_some() {
        return None;
    }
    let (x, w) = (node.args[0], *node.args.get(1)?);
    let (xn, wn) = (tree.node(x), tree.node(w));
    if wn.shape.len() < 2 {
        return None;
    }
    let lead = wn.shape.len() - 2;
    let batches: usize = wn.shape[..lead].iter().product();
    let n = wn.shape[lead];
    let k = wn.shape[lead + 1];
    if n == 0 || k == 0 || batches == 0 {
        return None;
    }
    let x_elems = tree.elements(x);
    if !x_elems.is_multiple_of(k) {
        return None;
    }
    let m = x_elems / k;
    let rows = m.max(batches);
    let out_len = rows.checked_mul(n)?;
    if m == 0
        || !rows.is_multiple_of(m)
        || !rows.is_multiple_of(batches)
        || tree.elements(at) != out_len
    {
        return None;
    }
    let (x_div, w_div) = (rows / m, rows / batches);
    // Defer BF16 leaf weights covered by `ax8860_matmul`.
    if tree.leaf(w)
        && matches!(wn.shape.len(), 2 | 3)
        && x_div == 1
        && m.is_multiple_of(batches)
        && is_bf16(wn.form) == Some(true)
        && k.is_multiple_of(CONV_STEP)
    {
        return None;
    }
    let fp32 = |form| is_bf16(form).map(|short| usize::from(!short));
    let (fx, fw, fo) = (fp32(xn.form)?, fp32(wn.form)?, fp32(node.form)?);
    let tune = GemmTune::at(&tree.knobs, plan_target(tree, rows));
    let use_deint = !(fx == 0 && fw == 0 && k.is_multiple_of(CONV_STEP))
        && tune.small_k_deint() == 1
        && matches!(k, 2 | 4 | 8)
        && n.is_multiple_of(CONV_N / k);
    let want_conv = if fx == 0 && fw == 0 && k.is_multiple_of(CONV_STEP) {
        1
    } else if !use_deint
        && tune.fp32_conv() == 1
        && k.is_multiple_of(CONV_STEP)
        && w_div >= tune.fp32_conv_min_m()
    {
        let est_n = if n >= CONV_N * tune.max_cores() || w_div < n {
            n.div_ceil(tune.max_cores())
        } else {
            n
        };
        let est_m = if w_div >= n && batches < tune.max_cores() {
            w_div.div_ceil(tune.max_cores())
        } else {
            w_div
        };
        if est_m.saturating_mul(est_n) >= tune.fp32_conv_min_mn() {
            2
        } else {
            0
        }
    } else {
        0
    };
    let mut use_conv = want_conv;
    let (text, tile_m, tile_n, tile_k) = loop {
        let col_step = if use_conv == 1 {
            CONV_N
        } else if use_deint {
            CONV_N / k
        } else if use_conv == 2 {
            let max_c = tune.max_cores().max(1);
            if n >= CONV_N * max_c {
                CONV_N
            } else if fo == 1 && n >= FP32_COL_ALIGN * 2 {
                (n / max_c)
                    .max(FP32_COL_ALIGN)
                    .next_multiple_of(FP32_COL_ALIGN)
            } else {
                N_STEP
            }
        } else if fo == 1 && n < N_STEP * tune.max_cores() && n >= FP32_COL_ALIGN * 2 {
            FP32_COL_ALIGN
        } else {
            N_STEP
        };
        let (split_cols, active_cores) = choose_split(&tune, rows, batches, n, col_step);
        let n_cores = if active_cores > 1 { 4 } else { 1 };
        let n_own_max = if split_cols == 1 {
            let cb = n.div_ceil(col_step);
            cb.div_ceil(active_cores) * col_step
        } else {
            n
        };
        let r_own_max = if split_cols == 0 {
            rows.div_ceil(active_cores)
        } else {
            rows
        };
        let b_own_max = if split_cols == 0 {
            batches.div_ceil(active_cores)
        } else {
            batches
        };
        let n_step = if use_conv >= 1 {
            CONV_N
        } else if use_deint {
            CONV_N / k
        } else {
            N_STEP
        };
        let tn_cfg = if use_conv == 1 {
            tune.tile_n()
        } else if use_conv == 2 {
            CONV_N
        } else if use_deint {
            tune.tile_n().max(n_own_max.min(2560))
        } else {
            tune.teng_tile_n()
        };
        let tile_n_want = tn_cfg
            .min(n_own_max.next_multiple_of(n_step))
            .next_multiple_of(n_step);
        let max_m = tune.tile_m().min(w_div).min(r_own_max).max(1);
        let mut seg_b = if use_conv >= 1 || use_deint {
            tune.seg_batches().min(b_own_max).max(1)
        } else {
            1
        };
        let k_want = if use_conv >= 1 {
            tune.conv_tile_k().min(tune.tile_k()).min(CONV_K_MAX)
        } else if use_deint {
            K_STEP
        } else {
            tune.tile_k()
        };
        let mut tile_k = k_want
            .min(k.next_multiple_of(K_STEP))
            .next_multiple_of(K_STEP);
        let mut dbuf = tune.double_buf();
        let found = loop {
            let mut consts: Vec<(&str, Const)> = Vec::new();
            if use_deint {
                let (p_i32, xm) = deint_consts(k);
                let (hi, lo) = tail_bounds(k, K_STEP);
                consts.push(("deint_p", Const::Words(p_i32)));
                consts.push(("deint_xm", Const::Words(xm)));
                consts.push(("tail_hi", Const::Words(hi)));
                consts.push(("tail_lo", Const::Words(lo)));
            } else if use_conv == 0 {
                let (hi, lo) = tail_bounds(k, tile_k);
                consts.push(("tail_hi", Const::Words(hi)));
                consts.push(("tail_lo", Const::Words(lo)));
            }
            let full = [
                ("n_cores", n_cores),
                ("active_cores", active_cores),
                ("split_cols", split_cols),
                ("rows", rows),
                ("m", m),
                ("batches", batches),
                ("n", n),
                ("k", k),
                ("x_div", x_div),
                ("w_div", w_div),
                ("fp32_x", fx),
                ("fp32_w", fw),
                ("fp32_out", fo),
                ("use_conv", use_conv),
                ("use_deint", usize::from(use_deint)),
                ("deint_terms", tune.deint_terms()),
                ("fp32_conv_terms", tune.fp32_conv_terms()),
                ("kb_rotate", tune.kb_rotate()),
                ("double_buf", dbuf),
                ("seg_batches", seg_b),
                ("col_step", col_step),
                ("tile_k", tile_k),
            ];
            let mut tn = tile_n_want;
            let mut hit = None;
            while tn >= n_step {
                let probe = [
                    ("n_cores", 1),
                    ("active_cores", 1),
                    ("split_cols", 0),
                    ("rows", max_m),
                    ("m", max_m),
                    ("batches", 1),
                    ("n", tn.min(n_own_max)),
                    ("k", if use_deint { k } else { tile_k.min(k) }),
                    ("x_div", 1),
                    ("w_div", max_m),
                    ("fp32_x", fx),
                    ("fp32_w", fw),
                    ("fp32_out", fo),
                    ("use_conv", use_conv),
                    ("use_deint", usize::from(use_deint)),
                    ("deint_terms", tune.deint_terms()),
                    ("fp32_conv_terms", tune.fp32_conv_terms()),
                    ("kb_rotate", 0),
                    ("double_buf", dbuf),
                    ("seg_batches", 1),
                    ("col_step", col_step),
                    ("tile_k", tile_k),
                    ("tile_n", tn),
                ];
                if let Some((_, tm)) = KERNEL.largest_with(tree, &probe, &consts, "tile_m", max_m) {
                    let mut pm = full.to_vec();
                    pm.push(("tile_n", tn));
                    if let Some((text, tm)) = KERNEL.largest_with(tree, &pm, &consts, "tile_m", tm)
                    {
                        hit = Some((text, tm, tn, tile_k));
                        break;
                    }
                }
                if tn == n_step {
                    break;
                }
                tn = (tn / 2 / n_step).max(1) * n_step;
            }
            if hit.is_some() {
                break hit;
            }
            if seg_b > 1 {
                seg_b = (seg_b / 2).max(1);
                continue;
            }
            if dbuf == 1 {
                dbuf = 0;
                continue;
            }
            if tile_k <= K_STEP {
                break None;
            }
            tile_k = (tile_k / 2).next_multiple_of(K_STEP);
        };
        if let Some(hit) = found {
            break hit;
        }
        if use_conv == 2 {
            use_conv = 0;
            continue;
        }
        return None;
    };

    let kernel = AxKernel {
        name: "ax8860_gemm",
        text,
        sizes: vec![rows, batches, n, k, tile_m, tile_n, tile_k],
        work: rows * n * k,
        reads: vec![xn.form, wn.form],
        writes: vec![node.form],
    };
    Some(vec![Draft::new(kernel, [x, w], out_len)])
}

tessera_lower::rule!("ax8860_gemm", propose, lacks = LACKS);
