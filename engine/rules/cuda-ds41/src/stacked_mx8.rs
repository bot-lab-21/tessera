//! CUDA stacked MXFP8 matmul with Blackwell Tensor-Core path.

use tessera_cuda_linear::mxfp8_prefill::{StackedWs, fused_prep_mm, pre_len, ws128_stacked_drafts};
use tessera_device::{Backend, cuda_rule, form_bf16, io_defs, needs};
use tessera_graph::{Op, Order, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Term,
    Tree, load_key, plan_target,
};

const KERNEL: &str = include_str!("stacked_mx8.cu");
const TC16_CUH: &str = include_str!("stacked_mx8_tc16.cuh");
const TC128_CUH: &str = include_str!("stacked_mx8_tc128.cuh");
const SMX8_LOCAL: &[(&str, &str)] = &[
    ("stacked_mx8_tc16.cuh", TC16_CUH),
    ("stacked_mx8_tc128.cuh", TC128_CUH),
];
const WARPS: usize = 8;
const THREADS: usize = 256;
const TC32_THREADS: usize = 128;
const TC16_SMEM: usize = 17_920;
const TC16_PLANAR_SMEM: usize = 17_408;
const SK16_PLANAR_SMEM: usize = 17_424;
const SK16_ONE_CHUNK_PLANAR_SMEM: usize = 8_720;
const TC32_SMEM: usize = 14_080;
const TC32_PLANAR_SMEM: usize = 12_672;
const TC32P_PREP_SMEM: usize = 34_816;
const PREP_SMALL_MAX_ROWS: usize = 48;
const TC_SMEM: usize = 20_992;
const TC_PLANAR_SMEM: usize = 17_408;
const TC128_SMEM: usize = 38_016;
const TC128_PLANAR_SMEM: usize = 38_016;
const TC256_PLANAR_SMEM: usize = 46_080;

tessera_device::device_module!(
    smx8_source,
    smx8_source_with = Cuda("ds41_stacked_mx8.cu", KERNEL, SMX8_LOCAL)
);

tessera_lower::knob_table! {
    kernel "cuda_stacked_mx8" as Smx8Tune;
    enabled = 1, knob 0..=1;
    tc = 1, knob 0..=1;
    tc_min_rows = 16, knob 1..=4096;
    tc_min_rows = 5, chip "sm_121";
    tc32_max_rows = 32, knob 0..=128;
    tc128_min_rows = 128, knob 16..=8192;
    tc16_splits, knob 1..=8, unset;
    tc16_min_k = 2048, knob 512..=65536;
    tc64k_max_blk = 64, knob 0..=4096;
    tc16_auto_splits = 4, knob 1..=8;
    min_blocks, knob 1..=16, unset;
    tc32_min_blocks, knob 1..=16, unset;
    tc_min_blocks, knob 1..=16, unset;
    tc128_min_blocks, knob 1..=16, unset;
    prep = 1, knob 0..=1;
    prep_min_rows = 128, knob 16..=8192;
    prep_min_rows = 32, chip "sm_120";
    x_mx8 = 1, knob 0..=1;
    tc16_x_mx8 = 0, knob 0..=1;
    tc16_x_mx8 = 1, chip "sm_120";
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.prep { "ds41_stacked_mx8_prep" } else { "ds41_stacked_mx8" },
    sizes = [self.batches, self.rows, self.n, self.k, self.x_stride[0], self.x_stride[1], self.o_stride[0], self.o_stride[1]],
    work = self.len * self.k,
    accepts = smx8_accepts,
    emits = if self.prep { form.name() == "f32" } else { form_bf16(form) == Some(self.y_bf16) },
    needs = smx8_needs(self),
    order = Order::PerConfig,
    source = smx8_source_for(self),
    launches = smx8_launches,
    load = smx8_load,
    load_key = load_key((
        (self.len, self.batches, self.rows, self.n, self.k, self.block, self.first, self.step),
        (self.x_stride, self.o_stride, self.tc_tile, self.ks, self.min_blocks, self.x_bf16, self.y_bf16, self.early, self.planar, self.prep, self.x_mx8),
    )),
    pdl,
    unproven,
)]
struct StackedMx8 {
    len: usize,
    batches: usize,
    rows: usize,
    n: usize,
    k: usize,
    block: usize,
    first: usize,
    step: usize,
    x_stride: [usize; 2],
    o_stride: [usize; 2],
    tc_tile: u16,
    ks: u8,
    min_blocks: Option<u32>,
    x_bf16: bool,
    y_bf16: bool,
    early: bool,
    planar: bool,
    prep: bool,
    x_mx8: bool,
}

fn smx8_accepts(k: &StackedMx8, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => {
            if k.x_mx8 {
                form.name() == "f32"
            } else {
                form_bf16(form) == Some(k.x_bf16)
            }
        }
        1 => form.name() == if k.planar { "mxfp8p" } else { "mxfp8" },
        _ => false,
    }
}

fn smx8_needs(k: &StackedMx8) -> Needs {
    let tc = |smem, thr| Needs {
        mxfp8_tile: true,
        ..needs(Backend::Cuda, smem, thr)
    };
    let pl = |a, b| if k.planar { a } else { b };
    match k.tc_tile {
        256 => tc(TC256_PLANAR_SMEM, THREADS),
        128 => tc(pl(TC128_PLANAR_SMEM, TC128_SMEM), THREADS),
        64 => tc(pl(TC_PLANAR_SMEM, TC_SMEM), THREADS),
        32 if k.prep => tc(TC32P_PREP_SMEM, THREADS),
        32 => tc(pl(TC32_PLANAR_SMEM, TC32_SMEM), TC32_THREADS),
        16 => {
            let ks = usize::from(k.ks);
            let smem = if ks > 1 {
                if ks == k.k / 512 && k.rows <= 32 {
                    pl(SK16_ONE_CHUNK_PLANAR_SMEM, 8_976)
                } else {
                    pl(SK16_PLANAR_SMEM, 17_936)
                }
            } else {
                pl(TC16_PLANAR_SMEM, TC16_SMEM)
            };
            tc(smem, TC32_THREADS)
        }
        _ => needs(Backend::Cuda, pl(0, WARPS * 544), THREADS),
    }
}

fn smx8_entry(
    tile: u16,
    ks: u8,
    rows: usize,
    planar: bool,
    prep: bool,
    x_mx8: bool,
) -> (&'static str, &'static str) {
    macro_rules! e {
        ($s:literal) => {
            if planar {
                concat!("ds41_stacked_mx8p_", $s)
            } else {
                concat!("ds41_stacked_mx8_", $s)
            }
        };
    }
    match tile {
        256 => (e!("tc256_xmx8_prep"), "DS41_SMX8_TC128_BLK"),
        128 => (
            match (x_mx8, prep) {
                (true, true) => e!("tc128_xmx8_prep"),
                (true, false) => e!("tc128_xmx8"),
                (false, true) => e!("tc128_prep"),
                (false, false) => e!("tc128"),
            },
            "DS41_SMX8_TC128_BLK",
        ),
        64 => (e!("tc64"), "DS41_SMX8_TC_BLK"),
        32 if prep => (
            match (x_mx8, rows <= 32) {
                (true, true) => e!("tc32p_xmx8_prep"),
                (true, false) => e!("tc64p_xmx8_prep"),
                (false, true) => e!("tc32p_prep"),
                (false, false) => e!("tc64p_prep"),
            },
            "DS41_SMX8_TC32P_BLK",
        ),
        32 => (e!("tc32"), "DS41_SMX8_TC32_BLK"),
        16 => (
            match (ks > 1, x_mx8, rows) {
                (false, false, ..=8) => e!("tc8"),
                (false, false, 9..=16) => e!("tc16"),
                (false, false, 17..=32) => e!("tc32k"),
                (false, false, _) => e!("tc64k"),
                (false, true, ..=8) => e!("tc8_xmx8"),
                (false, true, 9..=16) => e!("tc16_xmx8"),
                (false, true, 17..=32) => e!("tc32k_xmx8"),
                (false, true, _) => e!("tc64k_xmx8"),
                (true, false, ..=8) => e!("sk8"),
                (true, false, 9..=16) => e!("sk16"),
                (true, false, 17..=32) => e!("sk32"),
                (true, false, _) => e!("sk64"),
                (true, true, ..=8) => e!("sk8_xmx8"),
                (true, true, 9..=16) => e!("sk16_xmx8"),
                (true, true, 17..=32) => e!("sk32_xmx8"),
                (true, true, _) => e!("sk64_xmx8"),
            },
            if rows > 32 {
                "DS41_SMX8_TC64K_BLK"
            } else {
                "DS41_SMX8_TC16_BLK"
            },
        ),
        _ => (
            match rows {
                1 => e!("r1"),
                2 => e!("r2"),
                3..=4 => e!("r4"),
                _ => e!("r8"),
            },
            "DS41_SMX8_BLK",
        ),
    }
}

fn smx8_source_for(k: &StackedMx8) -> Source {
    let (entry, blk) = smx8_entry(k.tc_tile, k.ks, k.rows, k.planar, k.prep, k.x_mx8);
    let mut base: Vec<_> = k
        .min_blocks
        .map(|v| (blk, v as usize))
        .into_iter()
        .collect();
    let one_ch = k.ks > 1 && usize::from(k.ks) == k.k / 512;
    for (on, name) in [
        (k.planar, "DS41_SMX8_PLANAR"),
        (k.early, "DS41_SMX8_EARLY"),
        (k.prep, "DS41_SMX8_PREP"),
        (k.x_mx8, "DS41_SMX8_X_MX8"),
        (one_ch, "DS41_SMX8_ONE_CHUNK"),
    ] {
        if on {
            base.push((name, 1));
        }
    }
    smx8_source_with(entry, io_defs(base, k.x_bf16, k.y_bf16, false))
}

fn smx8_load(k: &StackedMx8, _: usize) -> Option<Load> {
    let elem = |bf16| if bf16 { 2 } else { 4 };
    // Paired 64-row CTAs share 256-row W through L2.
    let (rtiles, w_rtiles) = match k.tc_tile {
        256 => {
            let p = k.rows.div_ceil(128);
            (p * 2, p)
        }
        32 if k.prep => {
            let r = k.rows.div_ceil(64);
            (r, r)
        }
        16 => (1, 1),
        t => {
            let r = k.rows.div_ceil(if t == 0 { 8 } else { usize::from(t) });
            (r, r)
        }
    };
    let w_bytes = k.batches * w_rtiles * k.n * (k.k / 32) * 33;
    let x_bytes = if k.x_mx8 {
        k.batches * k.rows * (k.k / 32) * 33
    } else {
        elem(k.x_bf16) * k.batches * k.rows * k.k
    };
    let fresh = Ops {
        fresh: 1.0,
        ..Ops::default()
    };
    let (groups, group, trips, trip, flight) = if k.tc_tile == 32 && k.prep {
        (
            (k.n / 32) * k.batches * rtiles,
            THREADS,
            k.k as f64 / 512.0,
            fresh,
            1024.0,
        )
    } else if matches!(k.tc_tile, 16 | 32) {
        let (ks, step_k) = if k.tc_tile == 16 {
            (usize::from(k.ks), 512.0)
        } else {
            (1, 128.0)
        };
        (
            (k.n / 16) * k.batches * rtiles * ks,
            TC32_THREADS,
            (k.k as f64 / step_k) / ks as f64,
            fresh,
            1024.0,
        )
    } else if k.tc_tile > 0 {
        (
            (k.n / usize::from(k.tc_tile)) * k.batches * rtiles,
            THREADS,
            k.k as f64 / 64.0,
            fresh,
            1024.0,
        )
    } else {
        let r = k.rows.min(8);
        let (xl, xb) = if k.x_bf16 { (1, 16) } else { (2, 32) };
        let loads = (1 + xl * r) as f64;
        let ops = Ops {
            float: (8 * r) as f64,
            int: 4.0,
            loads,
            width: (8 + xb * r) as f64 / loads,
            fresh: 1.0,
            ..Ops::default()
        };
        (
            (k.batches * k.n).div_ceil(WARPS) * rtiles,
            THREADS,
            k.k as f64 / 256.0,
            ops,
            512.0,
        )
    };
    let out_bytes = if k.prep {
        4 * pre_len(k.rows, k.batches * k.n)
    } else {
        elem(k.y_bf16) * k.len
    };
    let (mut reads, mut written) = (vec![w_bytes as f64, x_bytes as f64], out_bytes as f64);
    if k.ks > 1 {
        let sk_bytes = (4 * usize::from(k.ks) * k.len) as f64;
        reads.push(sk_bytes);
        written += sk_bytes;
    }
    Some(Load {
        threads: groups * group,
        group,
        trips,
        trip,
        reads,
        written,
        flight,
        ..Load::default()
    })
}

fn smx8_launches(k: &StackedMx8, step: &Step) -> Vec<Launch> {
    let ([xb, xr], [ob, or]) = (k.x_stride, k.o_stride);
    let dims = [k.rows, k.n, k.k, k.block, k.first, k.step, xb, xr, ob, or];
    let bn = k.batches * k.n;
    let (across, down, thr) = if k.tc_tile == 16 {
        ((k.n / 16) * usize::from(k.ks), k.batches, TC32_THREADS)
    } else if k.tc_tile == 32 && k.prep {
        (k.n / 32, k.batches * k.rows.div_ceil(64), THREADS)
    } else if k.tc_tile == 32 {
        (k.n / 16, k.batches * k.rows.div_ceil(32), TC32_THREADS)
    } else if k.tc_tile == 256 {
        (k.n / 256, k.batches * (k.rows.div_ceil(128) * 2), THREADS)
    } else if k.tc_tile > 0 {
        let tile = k.tc_tile as usize;
        (k.n / tile, k.batches * k.rows.div_ceil(tile), THREADS)
    } else {
        (bn.div_ceil(WARPS), k.rows.div_ceil(8), THREADS)
    };
    let mut args = vec![step.read(0), step.read(1), step.out()];
    args.push(Arg::count(if k.tc_tile > 0 { k.batches } else { bn }));
    args.extend(dims.map(Arg::count));
    if k.ks > 1 {
        args.extend([
            Arg::count(usize::from(k.ks)),
            step.out_at(1),
            step.out_at(2),
        ]);
    }
    vec![Launch {
        args,
        shape: Shape::grid((across, down), thr),
    }]
}

fn is_swap_102(term: &Term) -> bool {
    if let Term::Op(Op::View(View::Permute(order))) = term {
        order.as_slice() == [1, 0, 2]
    } else {
        false
    }
}

fn is_unshared(tree: &Tree, t: T) -> bool {
    !tree.outputs.iter().any(|&(o, _)| o == t) && tree.readers_of(t).len() == 1
}

fn strip_unshared_reshapes(tree: &Tree, mut t: T) -> Option<T> {
    while let Term::Op(Op::View(View::Reshape(_))) = tree.node(t).term {
        if !is_unshared(tree, t) {
            return None;
        }
        t = tree.node(t).args[0];
    }
    Some(t)
}

fn peel_input(tree: &Tree, x: T, batches: usize, rows: usize, k: usize) -> (T, [usize; 2], bool) {
    let want = tree.node(x).form.name();
    if !is_swap_102(&tree.node(x).term)
        || tree.root(x)
        || tree.node(tree.node(x).args[0]).form.name() != want
    {
        return (x, [rows * k, k], false);
    }
    let inner = tree.node(x).args[0];
    (inner, [k, batches * k], is_unshared(tree, x))
}

struct Smx8Match {
    ws: StackedWs,
    step: usize,
    early: bool,
    planar: bool,
    use_tc: bool,
    x_peeled: bool,
}

fn match_smx8<'a>(tree: &'a Tree<'_>, at: T, need_swap: bool) -> Option<(Smx8Match, Smx8Tune<'a>)> {
    let outer = tree.node(at);
    let (mat_t, node, out_swap) = if is_swap_102(&outer.term) {
        let inner = outer.args[0];
        if tree.root(inner) || tree.node(inner).term != Term::Op(Op::Matmul) {
            return None;
        }
        (inner, tree.node(inner), true)
    } else if !need_swap && outer.term == Term::Op(Op::Matmul) {
        (at, outer, false)
    } else {
        return None;
    };
    let (x, mut w) = (node.args[0], node.args[1]);
    let (&[batches, n, k], &[xb, rows, xk]) =
        (tree.node(w).shape.as_slice(), tree.node(x).shape.as_slice())
    else {
        return None;
    };
    if xb != batches || xk != k || rows == 0 || n == 0 || k == 0 || !k.is_multiple_of(32) {
        return None;
    }
    let y_bf16 = form_bf16(outer.form)?;
    form_bf16(node.form)?;
    let x_bf16 = form_bf16(tree.node(x).form)?;
    let mut first_row = 0usize;
    if let Term::Op(Op::View(View::Slice { axis: 1, start, .. })) = &tree.node(w).term {
        first_row = start.value(&tree.g.dims, &|d| tree.size(d))? as usize;
        w = tree.node(w).args[0];
    }
    if !matches!(&tree.node(w).term, Term::Op(Op::View(View::Reshape(_)))) {
        return None;
    }
    let leaf = tree.node(w).args[0];
    let (&[_, block_rows, width], &[_, stored_w]) = (
        tree.node(w).shape.as_slice(),
        tree.node(leaf).shape.as_slice(),
    ) else {
        return None;
    };
    let leaf_form = tree.node(leaf).form.name();
    if !tree.leaf(leaf)
        || !matches!(leaf_form, "mxfp8" | "mxfp8p")
        || stored_w != width
        || !width.is_multiple_of(32)
    {
        return None;
    }
    let planar = leaf_form == "mxfp8p";
    if planar && (!k.is_multiple_of(256) || !width.is_multiple_of(256)) {
        return None;
    }
    let target = plan_target(tree, rows);
    let tune = Smx8Tune::at(&tree.knobs, target);
    if tune.enabled() == 0 {
        return None;
    }
    let (x, x_stride, x_peeled) = peel_input(tree, x, batches, rows, k);
    let o_stride = if out_swap {
        [n, batches * n]
    } else {
        [rows * n, n]
    };
    let use_tc = tune.tc() != 0
        && rows >= tune.tc_min_rows()
        && n.is_multiple_of(16)
        && k.is_multiple_of(64)
        && tree.compute_at(mat_t) == Compute::Bf16
        && tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 120);
    let (block, first, step) = if planar {
        (block_rows, first_row, width)
    } else {
        let rb = (width / 32) * 33;
        (block_rows * rb, first_row * rb, rb)
    };
    let m = Smx8Match {
        ws: StackedWs {
            x,
            leaf,
            batches,
            rows,
            n,
            k,
            width,
            block,
            first,
            x_stride,
            o_stride,
            x_bf16,
            y_bf16,
        },
        step,
        early: tree.weighed(leaf),
        planar,
        use_tc,
        x_peeled,
    };
    Some((m, tune))
}

fn build_kern(
    m: &Smx8Match,
    tc_tile: u16,
    ks: u8,
    min_blocks: Option<u32>,
    prep: bool,
    x_mx8: bool,
) -> StackedMx8 {
    let w = &m.ws;
    StackedMx8 {
        len: w.batches * w.rows * w.n,
        batches: w.batches,
        rows: w.rows,
        n: w.n,
        k: w.k,
        block: w.block,
        first: w.first,
        step: m.step,
        x_stride: w.x_stride,
        o_stride: w.o_stride,
        tc_tile,
        ks,
        min_blocks,
        x_bf16: !x_mx8 && w.x_bf16,
        y_bf16: !prep && w.y_bf16,
        early: m.early,
        planar: m.planar,
        prep,
        x_mx8,
    }
}

fn da_in_drafts(tree: &Tree, m: &Smx8Match, tune: &Smx8Tune) -> Option<Vec<Draft>> {
    let w = &m.ws;
    if tune.x_mx8() == 0 || !m.x_peeled || w.x_stride != [w.k, w.batches * w.k] {
        return None;
    }
    let src = strip_unshared_reshapes(tree, w.x)?;
    crate::attend::da_mx8_drafts(tree, src, w.rows, w.batches.checked_mul(w.k)?)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (m, tune) = match_smx8(tree, at, false)?;
    let w = &m.ws;
    let k16_ok = m.use_tc && w.k.is_multiple_of(512) && w.width.is_multiple_of(512);
    let tc_tile = if m.use_tc
        && w.rows >= tune.tc128_min_rows()
        && w.n.is_multiple_of(128)
        && w.k.is_multiple_of(256)
    {
        128
    } else if k16_ok
        && ((w.rows <= 16 && w.rows <= tune.tc32_max_rows())
            || (w.k >= tune.tc16_min_k()
                && ((w.rows <= tune.tc32_max_rows() && w.rows <= 32)
                    || ((33..=64).contains(&w.rows)
                        && (!m.planar || w.batches * (w.n / 64) <= tune.tc64k_max_blk())))))
    {
        16
    } else if m.use_tc && w.rows <= tune.tc32_max_rows() && w.k.is_multiple_of(128) {
        32
    } else if m.use_tc && w.n.is_multiple_of(64) {
        64
    } else {
        0
    };
    let min_blocks = match tc_tile {
        128 => tune.tc128_min_blocks(),
        64 => tune.tc_min_blocks().or_else(|| tune.min_blocks()),
        16 if w.rows > 32 => tune.tc_min_blocks().or_else(|| tune.min_blocks()),
        16 | 32 => tune.tc32_min_blocks().or_else(|| tune.tc_min_blocks()),
        _ => tune.min_blocks(),
    }
    .map(|v| v as u32);
    let len = w.batches * w.rows * w.n;
    if tc_tile == 128 {
        let mut da = da_in_drafts(tree, &m, &tune);
        if m.planar
            && let Some(ws) = ws128_stacked_drafts(tree, w, false, &mut da)
        {
            return Some(ws);
        }
        if let Some(mut drafts) = da {
            let src = drafts.len().checked_sub(1)?;
            let kern = build_kern(&m, 128, 1, min_blocks, false, true);
            drafts.push(Draft::new(
                kern,
                [Read::Draft(src), Read::Node(w.leaf)],
                len,
            ));
            return Some(drafts);
        }
    }
    let nchunks = w.k / 512;
    let ctas = w.batches * (w.n / 16);
    let want_ks = if tc_tile == 16 && nchunks > 1 {
        if let Some(v) = tune.tc16_splits() {
            v.clamp(1, nchunks.min(8))
        } else if w.rows > 16
            && tune.tc16_auto_splits() > 1
            && tree.units > 0
            && ctas < 2 * tree.units
        {
            (3 * tree.units)
                .div_ceil(ctas)
                .clamp(1, nchunks.min(tune.tc16_auto_splits()))
        } else {
            1
        }
    } else {
        1
    };
    let ks_ok = want_ks > 1
        && want_ks
            .checked_mul(len)
            .and_then(|v| v.checked_mul(4))
            .is_some()
        && u32::try_from((w.n / 16).saturating_mul(want_ks)).is_ok()
        && u32::try_from(ctas).is_ok();
    let ks = if ks_ok { want_ks as u8 } else { 1 };
    if tc_tile == 16
        && tune.tc16_x_mx8() != 0
        && let Some(mut drafts) = da_in_drafts(tree, &m, &tune)
    {
        let src = drafts.len().checked_sub(1)?;
        let kern = build_kern(&m, 16, ks, min_blocks, false, true);
        let mut draft = Draft::new(kern, [Read::Draft(src), Read::Node(w.leaf)], len);
        if ks > 1 {
            draft = draft.scratch(usize::from(ks) * len).counters(ctas);
        }
        drafts.push(draft);
        return Some(drafts);
    }
    let kern = build_kern(&m, tc_tile, ks, min_blocks, false, false);
    let mut draft = Draft::new(kern, [w.x, w.leaf], len);
    if ks > 1 {
        draft = draft.scratch(usize::from(ks) * len).counters(ctas);
    }
    Some(vec![draft])
}

fn prep_drafts(tree: &Tree, x: T, rows: usize, k_out: usize) -> Option<Vec<Draft>> {
    let p_out = strip_unshared_reshapes(tree, x)?;
    if tree.root(p_out) || !is_unshared(tree, p_out) {
        return None;
    }
    let (m, tune) = match_smx8(tree, p_out, true)?;
    let w = &m.ws;
    let small = w.rows <= PREP_SMALL_MAX_ROWS && w.rows < tune.tc128_min_rows();
    let min_r = if small {
        tune.prep_min_rows()
    } else {
        tune.tc128_min_rows()
    };
    if tune.prep() == 0
        || !m.use_tc
        || w.rows != rows
        || w.batches.checked_mul(w.n) != Some(k_out)
        || w.rows < min_r
        || !w.n.is_multiple_of(128)
        || !w.k.is_multiple_of(if small { 512 } else { 256 })
        || (small && (!m.planar || !w.width.is_multiple_of(512)))
    {
        return None;
    }
    let out_len = pre_len(rows, k_out);
    let mut da = da_in_drafts(tree, &m, &tune);
    if small {
        let min_blk = tune
            .tc_min_blocks()
            .or_else(|| tune.min_blocks())
            .map(|v| v as u32);
        if let Some(mut drafts) = da {
            let src = drafts.len().checked_sub(1)?;
            let kern = build_kern(&m, 32, 1, min_blk, true, true);
            drafts.push(Draft::new(
                kern,
                [Read::Draft(src), Read::Node(w.leaf)],
                out_len,
            ));
            return Some(drafts);
        }
        let kern = build_kern(&m, 32, 1, min_blk, true, false);
        return Some(vec![Draft::new(
            kern,
            [Read::Node(w.x), Read::Node(w.leaf)],
            out_len,
        )]);
    }
    let min_blk = tune.tc128_min_blocks().map(|v| v as u32);
    if m.planar
        && let Some(ws) = ws128_stacked_drafts(tree, w, true, &mut da)
    {
        return Some(ws);
    }
    if let Some(mut drafts) = da {
        let src = drafts.len().checked_sub(1)?;
        let tile = if m.planar && w.n.is_multiple_of(256) {
            256
        } else {
            128
        };
        let kern = build_kern(&m, tile, 1, min_blk, true, true);
        drafts.push(Draft::new(
            kern,
            [Read::Draft(src), Read::Node(w.leaf)],
            out_len,
        ));
        return Some(drafts);
    }
    let kern = build_kern(&m, 128, 1, min_blk, true, false);
    Some(vec![Draft::new(
        kern,
        [Read::Node(w.x), Read::Node(w.leaf)],
        out_len,
    )])
}

fn propose_prep(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    fused_prep_mm(tree, at, |x, rows, k_out| prep_drafts(tree, x, rows, k_out))
}

cuda_rule!("cuda_stacked_mx8", propose);
cuda_rule!("cuda_stacked_mx8_prep", propose_prep);
