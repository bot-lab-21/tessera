//! General TENG FP32 matmul for AX8860P.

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

tessera_lower::knob_table! {
    kernel "ax8860_gemm" as GemmTune;
    // Output rows sharing one weight tile per segment.
    tile_m = 16, knob 1..=1024;
    // Output columns accumulated per segment.
    tile_n = 512, knob 8..=2048;
    // Inner elements loaded per K pass.
    tile_k = 384, knob 16..=65536;
    // Output rows needed to split across 4 cores.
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
    let cores = if tune.max_cores() >= 4 && rows >= tune.core_rows().max(4) {
        4
    } else {
        1
    };
    let use_conv = fx == 0 && fw == 0 && k.is_multiple_of(CONV_STEP);
    let n_step = if use_conv { CONV_N } else { N_STEP };
    let tile_n_want = tune
        .tile_n()
        .min(n.next_multiple_of(n_step))
        .next_multiple_of(n_step);
    let max_m = tune.tile_m().min(w_div).min(rows.div_ceil(cores)).max(1);
    let k_cap = if use_conv {
        CONV_K_MAX
    } else {
        k.next_multiple_of(K_STEP)
    };
    let mut tile_k = tune
        .tile_k()
        .min(k.next_multiple_of(K_STEP))
        .min(k_cap)
        .next_multiple_of(K_STEP);
    let (text, tile_m, tile_n) = loop {
        let (hi, lo) = tail_bounds(k, tile_k);
        let consts = [("tail_hi", Const::Words(hi)), ("tail_lo", Const::Words(lo))];
        let full = [
            ("n_cores", cores),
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
            ("use_conv", usize::from(use_conv)),
            ("tile_k", tile_k),
        ];
        // Size tiles on one batch before compiling all rows.
        let mut tn = tile_n_want;
        let mut hit = None;
        while tn >= n_step {
            let probe = [
                ("n_cores", 1),
                ("rows", max_m),
                ("m", max_m),
                ("batches", 1),
                ("n", tn.min(n)),
                ("k", tile_k.min(k)),
                ("x_div", 1),
                ("w_div", max_m),
                ("fp32_x", fx),
                ("fp32_w", fw),
                ("fp32_out", fo),
                ("use_conv", usize::from(use_conv)),
                ("tile_k", tile_k),
                ("tile_n", tn),
            ];
            if let Some((_, tm)) = KERNEL.largest_with(tree, &probe, &consts, "tile_m", max_m) {
                let mut pm = full.to_vec();
                pm.push(("tile_n", tn));
                if let Some((text, tm)) = KERNEL.largest_with(tree, &pm, &consts, "tile_m", tm) {
                    hit = Some((text, tm, tn));
                    break;
                }
            }
            if tn == n_step {
                break;
            }
            tn = (tn / 2 / n_step).max(1) * n_step;
        }
        if let Some(found) = hit {
            break found;
        }
        if tile_k <= K_STEP {
            return None;
        }
        tile_k = (tile_k / 2).next_multiple_of(K_STEP);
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
