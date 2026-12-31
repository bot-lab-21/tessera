//! Dense Metal trellis matmul rule and its helper kernels.

use crate::dense_aux::try_swiglu_sk;
pub(crate) use crate::dense_aux::{MetalReduce, MetalTurnIn};
use crate::fast_tx::{sc_bn, sc_pipe_entry, sc_threads, sg_bn, sg_mode, sg_mult};
use crate::site::{GatedAct, MetalSite, find_gated, find_site, io, turn_in_reads};
use crate::trellis_metal::{EPI_BIAS, EPI_GELU_TANH, EPI_MUL, GUESS, LACKS, fixed};
use crate::trellis_tensor::{
    TX_THREADS, dense_source, dense_tx_bm, dense_tx_threads, deq_draft, tx_in_bytes, tx_rows,
    tx_smem, use_tx_deq,
};
use tessera_graph::Order;
use tessera_linear::io::{BLOCK, THREADS};
use tessera_linear::trellis_form::elem;
use tessera_lower::form::Load as Stored;
use tessera_lower::names;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Tree};
use tessera_mem::trellis::MUL1_F16_BOOK;

tessera_lower::knob_table! {
    kernel "trellis_metal" as TrellisTune;
    splits, knob 1..=16, unset;
    split_max_rows = 8, knob 1..=8;
    split_goal, knob 1..=4096, dynamic;
    split_cap = 12, knob 1..=16;
    split_min_blocks = 3, knob 1..=16;
    inline_in = 1, knob 0..=1;
    mid_rows = 16, knob 8..=64;
    pf32_max_rows = 32, knob 16..=2048;
    pf_tile_goal = 32, knob 1..=512;
    pf_split_goal = 64, knob 1..=4096;
    pf_split_goal = 1536, chip "applegpu_g14s";
    pf_split_min_k = 512, knob 256..=8192;
    tx_min_rows = 9, knob 1..=65536;
    tx_min_rows = 4, chip "applegpu_g17d";
    tx_tile_goal = 64, knob 1..=512;
    tx_tile_goal = 32, chip "applegpu_g17d";
    tx_split_goal, knob 1..=4096, dynamic;
    tx_split_max_rows = 32, knob 1..=256;
    tx_split_max_rows = 64, chip "applegpu_g17d";
    tx_split_min_blocks = 2, knob 1..=16;
    tx_bm128 = 128, knob 0..=4096;
    tx_deq_min_rows = 0, knob 0..=65536;
    tx_deq_min_rows = 512, chip "applegpu_g17d";
    a8_scale = 0, knob 0..=1;
    a8_min_rows = 0, knob 0..=65536;
    tx_mode = 0, knob 0..=6;
    geglu = 1, knob 0..=1;
    geglu_chain_tgs = 1024, knob 1..=8192;
    swiglu_chain = 1, knob 0..=1;
    k3_sg = 0, knob 0..=1;
    k3_sg = 1, chip "applegpu_g17d";
    k4_sg = 0, knob 0..=6;
    k4_sg = 1, chip "applegpu_g17d";
    swiglu_gu_fuse = 0, knob 0..=1;
    swiglu_gu_fuse = 1, chip "applegpu_g17d";
    swiglu_sc_rows = 0, knob 0..=8;
    swiglu_sc_rows = 8, chip "applegpu_g17d";
    swiglu_sc_bn = 0, knob 0..=3;
}

fn trim_splits(ibs: usize, mut s: usize) -> usize {
    while s > 1 && ibs.div_ceil(s) == ibs.div_ceil(s - 1) {
        s -= 1;
    }
    s
}

fn dense_split_goal(tune: TrellisTune<'_>, tree: &Tree, mult: usize) -> usize {
    let base = if tree.chip == "applegpu_g14s" {
        936
    } else {
        320
    };
    tune.split_goal(|| crate::g17_goal(tree, mult, base))
}

pub(crate) fn dense_tx_split_goal(tune: TrellisTune<'_>, tree: &Tree) -> usize {
    tune.tx_split_goal(|| crate::g17_goal(tree, 4, 1))
}

pub(crate) fn split_k_goal(
    tune: TrellisTune<'_>,
    tree: &Tree,
    m: usize,
    n: usize,
    k: usize,
    grid_mult: usize,
    sg_goal: Option<usize>,
) -> usize {
    let ibs = k / BLOCK;
    if ibs <= 1 {
        return 1;
    }
    if m <= tune.split_max_rows() {
        if let Some(s) = tune.splits() {
            return s.min(ibs);
        }
        let mult = if grid_mult > 1 { 4 } else { 6 };
        let goal = sg_goal.map_or_else(
            || dense_split_goal(tune, tree, mult),
            |g| tune.split_goal(|| g),
        );
        let cap = tune.split_cap().min((ibs / tune.split_min_blocks()).max(1));
        let base = (n / BLOCK) * grid_mult.max(1);
        let s = goal.div_ceil(base.max(1)).clamp(1, cap).min(ibs);
        return trim_splits(ibs, s);
    }
    // Prefill split-K when the tile grid underfills GPU cores.
    if m > 8 && k >= tune.pf_split_min_k() {
        let bm = tile_rows(
            m,
            n,
            tune.mid_rows(),
            tune.pf32_max_rows(),
            tune.pf_tile_goal(),
        );
        let base = (n / BLOCK) * m.div_ceil(bm);
        let goal = tune.pf_split_goal();
        if base > 0 && base < goal {
            let s = (goal / base).clamp(1, tune.split_cap()).min(ibs);
            return trim_splits(ibs, s);
        }
    }
    1
}

pub(crate) fn split_k_scaled(
    tune: TrellisTune<'_>,
    tree: &Tree,
    m: usize,
    n: usize,
    k: usize,
    grid_mult: usize,
) -> usize {
    split_k_goal(tune, tree, m, n, k, grid_mult, None)
}

pub(crate) fn split_k(tune: TrellisTune<'_>, tree: &Tree, m: usize, n: usize, k: usize) -> usize {
    split_k_scaled(tune, tree, m, n, k, 1)
}

pub(crate) fn tx_split_k_scaled(
    tune: TrellisTune<'_>,
    goal: usize,
    m: usize,
    n: usize,
    k: usize,
    bm: usize,
    grid_mult: usize,
) -> usize {
    let ibs = k / BLOCK;
    if bm == 0 || ibs <= 1 || m > tune.tx_split_max_rows() || k < tune.pf_split_min_k() {
        return 1;
    }
    let base = (n / BLOCK) * m.div_ceil(bm) * grid_mult.max(1);
    if base == 0 || base >= goal {
        return 1;
    }
    let cap = tune
        .split_cap()
        .min((ibs / tune.tx_split_min_blocks()).max(1));
    let s = goal.div_ceil(base).clamp(1, cap).min(ibs);
    trim_splits(ibs, s)
}

fn tile_rows(m: usize, n: usize, mid_rows: usize, pf32_max_rows: usize, tile_goal: usize) -> usize {
    if m <= 8 {
        m
    } else if m <= mid_rows {
        16
    } else if m <= pf32_max_rows || (m > 64 && (n / BLOCK) * m.div_ceil(64) < tile_goal) {
        32
    } else {
        64
    }
}

macro_rules! dense_set {
    ($b:literal, $k:literal) => {
        names!(["tm_" $b "_" $k "_"] "d1" "d2" "d3" "d4" "d5" "d6" "d7" "d8" "pf16" "pf32" "pf64")
    };
}
macro_rules! dense_sets {
    ($(($book:literal, $b:literal: $($k2:literal $k:literal),+)),+ $(,)?) => {
        &[$($(($book, $k2, dense_set!($b, $k))),+),+]
    };
}
/// Compile-time entries as `(book, k2, [d1..d8, pf16, pf32, pf64])`.
const DENSE: &[(u32, u32, [&str; 11])] = dense_sets![
    (0, "mcg": 4 "k2", 6 "k3", 8 "k4"),
    (1, "mul1": 4 "k2", 6 "k3", 8 "k4"),
    (2, "pmcgx": 4 "k2", 6 "k3", 8 "k4"),
    (3, "pmul1xf16": 4 "k2", 5 "k2p5", 6 "k3", 8 "k4"),
    (5, "m1f": 12 "k6"),
];
const DENSE_GEN: [&str; 11] = dense_set!("gen", "any");
const DENSE_M1F: [&str; 11] = dense_set!("m1f", "any");
const PMUL_SK: &[(u32, [&[&str]; 2])] = &[
    (
        6,
        [
            &names!(["tm_pmul1xf16_k3_"] "d1_sk" "d2_sk" "d3_sk" "d4_sk"),
            &names!(["tm_pmul1xf16_k3_"] "d1_ni" "d2_ni" "d3_ni" "d4_ni"),
        ],
    ),
    (
        8,
        [
            &names!(["tm_pmul1xf16_k4_"] "d1_sk" "d2_sk" "d3_sk" "d4_sk" "d5_sk" "d6_sk" "d7_sk" "d8_sk"),
            &names!(["tm_pmul1xf16_k4_"] "d1_ni" "d2_ni" "d3_ni" "d4_ni" "d5_ni" "d6_ni" "d7_ni" "d8_ni"),
        ],
    ),
];

fn split_only_entry(t: &TrellisMetal) -> Option<&'static str> {
    let m = t.shape[0];
    if m == 0 || m > 8 || t.splits <= 1 || t.turned_out || t.epi != 0 || t.y_bf16 || t.book != 3 {
        return None;
    }
    let (_, pair) = PMUL_SK.iter().find(|&&(k2, _)| k2 == t.bits)?;
    pair[usize::from(!t.inline_in)].get(m - 1).copied()
}

pub(crate) fn uses_inline(t: &TrellisMetal) -> bool {
    t.shape[0] <= 8
        && t.inline_in
        && DENSE
            .iter()
            .any(|&(book, k2, _)| book == t.book && k2 == t.bits)
}

fn pmul_pf24(t: &TrellisMetal) -> Option<&'static str> {
    let m = t.shape[0];
    if t.book != 3
        || !matches!(t.bits, 6 | 8)
        || m <= t.mid_rows
        || m > 24
        || t.epi != 0
        || t.rot_out
    {
        return None;
    }
    Some(if t.bits == 8 {
        "tm_pmul1xf16_k4_pf24"
    } else {
        "tm_pmul1xf16_k3_pf24"
    })
}

fn entry(t: &TrellisMetal) -> &'static str {
    let [m, n, _] = t.shape;
    let any = if t.book == MUL1_F16_BOOK {
        DENSE_M1F
    } else {
        DENSE_GEN
    };
    if t.sc_bn != 0 && m > 0 && m <= 8 && t.book == 3 && t.bits == 8 {
        return sc_pipe_entry(t.sc_bn as usize, m, false);
    }
    if let Some(sk) = split_only_entry(t) {
        return sk;
    }
    if let Some(pf24) = pmul_pf24(t) {
        return pf24;
    }
    let tier = if m <= 8 {
        m - 1
    } else {
        match tile_rows(m, n, t.mid_rows, t.pf32_max_rows, t.pf_tile_goal) {
            16 => 8,
            32 => 9,
            _ => 10,
        }
    };
    if m <= 8 && !t.inline_in {
        return any[tier];
    }
    if tier == 10 && (t.epi != 0 || t.rot_out) {
        if t.book == 3
            && t.bits == 8
            && t.rot_out
            && t.splits == 1
            && t.epi == (EPI_GELU_TANH | EPI_MUL)
        {
            return "tm_pmul1xf16_k4_pf64_geglu";
        }
        return any[tier];
    }
    DENSE
        .iter()
        .find(|&&(book, k2, _)| book == t.book && k2 == t.bits)
        .map_or(any, |s| s.2)[tier]
}

fn smem_bytes(t: &TrellisMetal) -> usize {
    let [m, n, _] = t.shape;
    if t.sc_bn != 0 {
        return 0;
    }
    if m <= 8 {
        if split_only_entry(t).is_some() {
            return if !t.inline_in {
                0
            } else if m >= 5 {
                8 * 128 * 4
            } else {
                4 * 128 * 4
            };
        }
        let base = if uses_inline(t) { 4 } else { m.min(4) } * 128 * 4;
        base + usize::from(t.book == 1 && m == 8) * 2048
    } else if pmul_pf24(t).is_some() {
        (24 * 72 + 8 * 16 * 18) * 2
    } else {
        let bm = tile_rows(m, n, t.mid_rows, t.pf32_max_rows, t.pf_tile_goal);
        let xs_stride = if bm == 64 { 72 } else { 132 };
        (bm * xs_stride + 8 * 16 * 18) * 2
    }
}

fn metal_needs(t: &TrellisMetal) -> Needs {
    if t.tx > 0 {
        return Needs {
            tensor_ops: true,
            ..Needs::metal(
                if t.deq {
                    TX_THREADS
                } else {
                    dense_tx_threads(t.book, t.bits, t.a8, t.tx_mode, t.tx_sg)
                },
                tx_smem(t.book, t.bits, t.a8, t.tx, t.deq, t.tx_sg, t.tx_mode),
            )
        };
    }
    if t.sc_bn != 0 {
        return Needs::metal(sc_threads(t.sc_bn as usize), 0);
    }
    Needs {
        tile: t.shape[0] > 8,
        ..Needs::metal(THREADS, smem_bytes(t))
    }
}

fn dense_name(t: &TrellisMetal) -> &'static str {
    let base = match (t.tx > 0, t.turned_in || t.turned_out) {
        _ if t.tx > 0 && t.a8 != 0 => "trellis_turned_a8",
        (true, true) if t.deq => "trellis_turned_deq",
        (true, false) if t.deq => "trellis_metal_deq",
        (true, _) if t.tx_sg == 2 => "trellis_metal_tx64",
        (true, _) if t.tx_sg == 3 => "trellis_metal_tx32",
        (true, _) if t.tx_sg == 4 => "trellis_metal_tx16",
        (true, _) if t.tx_sg == 5 => "trellis_metal_tx32c",
        (true, _) if t.tx_sg == 6 => "trellis_metal_tx16c",
        (true, true) => "trellis_turned_tx",
        (true, false) => "trellis_metal_tx",
        (false, _) if t.sc_bn == 1 => "trellis_metal_p64",
        (false, _) if t.sc_bn == 2 => "trellis_metal_p32",
        (false, _) if t.sc_bn == 3 => "trellis_metal_p16",
        (false, true) => "trellis_turned",
        (false, false) => "trellis_metal",
    };
    t.form.suffixed(base)
}

/// Dense Metal trellis matmul for decode, MMA, and tensor-op prefill.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = dense_name(self),
    sizes = [self.shape[0], self.shape[1], self.shape[2]],
    work = self.shape[0] * self.shape[1] * self.shape[2],
    guess = GUESS,
    accepts = dense_accepts,
    emits = form.name() == io(self.y_bf16),
    needs = metal_needs(self),
    order = Order::PerConfig,
    source = if self.tx > 0 {
        dense_source(
            self.book,
            self.bits,
            self.tx,
            self.a8,
            self.deq,
            self.tx_sg,
            self.tx_mode,
        )
    } else {
        fixed(entry(self))
    },
    launches = launches,
    load = load,
    load_key = dense_load_key(self),
)]
pub(crate) struct TrellisMetal {
    pub(crate) shape: [usize; 3],
    pub(crate) splits: usize,
    pub(crate) mid_rows: usize,
    pub(crate) pf32_max_rows: usize,
    pub(crate) pf_tile_goal: usize,
    pub(crate) pf_split_goal: usize,
    pub(crate) bits: u32,
    pub(crate) book: u32,
    pub(crate) turned_in: bool,
    pub(crate) turned_out: bool,
    pub(crate) scale_out: bool,
    pub(crate) half_in: bool,
    pub(crate) inline_in: bool,
    pub(crate) rot_out: bool,
    pub(crate) x_bf16: bool,
    pub(crate) y_bf16: bool,
    pub(crate) bias_bf16: bool,
    pub(crate) tx: usize,
    pub(crate) tx_mode: usize,
    pub(crate) tx_split: bool,
    /// Int8 activation mode of the tensor-op way, 0 when off.
    pub(crate) a8: u32,
    pub(crate) deq: bool,
    pub(crate) tx_sg: u8,
    pub(crate) sc_bn: u8,
    pub(crate) partial_out: bool,
    pub(crate) epi: u32,
    pub(crate) form: &'static dyn Stored,
}

fn dense_accepts(t: &TrellisMetal, input: usize, form: &dyn Stored) -> bool {
    let one = t.splits == 1;
    let bias_at = 2 + usize::from(t.turned_in || t.rot_out) + usize::from(t.scale_out && one);
    let bias = one && (t.epi & (EPI_BIAS | EPI_MUL)) != 0 && input == bias_at;
    match input {
        1 if t.deq => form.name() == "f32",
        1 => form.name() == t.form.name(),
        _ => form.name() == io((input == 0 && t.x_bf16) || (bias && t.bias_bf16)),
    }
}

fn dense_load_key(t: &TrellisMetal) -> u64 {
    tessera_lower::load_key((
        t.shape,
        [
            t.splits,
            t.mid_rows,
            t.pf32_max_rows,
            t.pf_tile_goal,
            t.tx,
            t.tx_mode,
        ],
        [t.bits, t.book, t.epi, t.a8],
        [
            t.turned_in,
            t.turned_out,
            t.scale_out,
            t.half_in,
            t.inline_in,
            t.rot_out,
            t.tx_split,
            t.deq,
            t.partial_out,
        ],
        [t.tx_sg, t.sc_bn],
        [t.x_bf16, t.y_bf16, t.bias_bf16],
        t.form.name(),
    ))
}

fn dense_bm(t: &TrellisMetal) -> usize {
    if t.tx > 0 {
        t.tx
    } else if pmul_pf24(t).is_some() {
        24
    } else {
        tile_rows(
            t.shape[0],
            t.shape[1],
            t.mid_rows,
            t.pf32_max_rows,
            t.pf_tile_goal,
        )
    }
}

fn load(t: &TrellisMetal, _: usize) -> Option<Load> {
    let [m, n, k] = t.shape;
    let bm = dense_bm(t);
    let bn = if t.tx > 0 && t.tx_sg >= 2 {
        sg_bn(t.tx_sg)
    } else if t.sc_bn != 0 {
        sc_bn(t.sc_bn as usize)
    } else {
        BLOCK
    };
    let th = if t.tx > 0 {
        dense_tx_threads(t.book, t.bits, t.a8, t.tx_mode, t.tx_sg)
    } else if t.sc_bn != 0 {
        sc_threads(t.sc_bn as usize)
    } else {
        THREADS
    };
    let down = m.div_ceil(bm);
    let groups = (n / bn) * t.splits * down;
    let x_bytes = if t.tx > 0 {
        tx_in_bytes(m, k, t.tx, t.a8)
    } else if t.half_in || t.x_bf16 || (m <= 8 && !uses_inline(t)) {
        2 * m * k
    } else {
        4 * m * k
    };
    let w_bytes = if t.deq {
        2 * n * k
    } else {
        t.form.bytes(n * k)
    };
    let mut reads = vec![w_bytes as f64, x_bytes as f64];
    if t.turned_in {
        reads.push((4 * k) as f64);
    }
    if t.rot_out {
        reads.push((4 * n) as f64);
    }
    if t.scale_out && t.splits == 1 {
        reads.push((4 * n) as f64);
    }
    if t.splits == 1 && (t.epi & (EPI_BIAS | EPI_MUL)) != 0 {
        let count = if (t.epi & EPI_MUL) != 0 { m * n } else { n };
        reads.push((elem(t.bias_bf16) * count) as f64);
    }
    let out_elem = if t.rot_out || t.y_bf16 { 2 } else { 4 };
    let mut load = Load {
        threads: groups * th,
        group: th,
        trips: (k / BLOCK).div_ceil(t.splits) as f64,
        reads,
        written: (out_elem * t.splits * m * n) as f64,
        flight: 1024.0,
        ..Load::default()
    };
    let flops = 2.0 * (down * bm * n * k) as f64 / (load.threads as f64 * load.trips);
    if t.tx > 0 {
        load.trip.tensor_flops = flops;
        if t.tx_sg != 0 {
            load.flight = 2048.0;
        } else if m <= t.mid_rows && t.tx_split && !t.deq {
            // Legacy unpipelined tile writes and reads 128x128 weights.
            load.trip.shared = (2 * BLOCK * BLOCK / th) as f64;
        }
    } else if m > 8 {
        load.trip.bf16_flops = flops;
        if m <= t.mid_rows && t.tx_split {
            load.trip.shared = (((th / 32) * bm + BLOCK) * BLOCK / 2 / th) as f64;
        }
    } else {
        let scale = (t.bits as f64 / 4.0).max(1.5);
        load.trip.bf16_flops = flops * scale;
    }
    Some(load)
}

fn launches(t: &TrellisMetal, step: &Step) -> Vec<Launch> {
    let [m, n, k] = t.shape;
    let bn = if t.tx > 0 && t.tx_sg >= 2 {
        sg_bn(t.tx_sg)
    } else if t.sc_bn != 0 {
        sc_bn(t.sc_bn as usize)
    } else {
        BLOCK
    };
    let th = if t.tx > 0 {
        dense_tx_threads(t.book, t.bits, t.a8, t.tx_mode, t.tx_sg)
    } else if t.sc_bn != 0 {
        sc_threads(t.sc_bn as usize)
    } else {
        THREADS
    };
    let shape = if t.deq {
        Shape::grid((m.div_ceil(128) * (n / BLOCK), t.splits), TX_THREADS)
    } else {
        Shape::grid(((n / bn) * t.splits, m.div_ceil(dense_bm(t))), th)
    };
    let mut next = 2;
    let mut take = |on| {
        if on {
            let a = step.read(next);
            next += 1;
            a
        } else {
            step.read(0)
        }
    };
    let suh = take(t.turned_in || t.rot_out);
    let svh = take(t.scale_out && t.splits == 1);
    let bias = take(t.splits == 1 && (t.epi & (EPI_BIAS | EPI_MUL)) != 0);
    let turned_mask = usize::from(t.turned_in)
        | (usize::from(t.turned_out && t.splits == 1) << 1)
        | (usize::from(t.scale_out && t.splits == 1) << 2)
        | (usize::from(t.half_in) << 3)
        | ((usize::from(t.splits == 1) * ((t.epi & 7) as usize)) << 4)
        | (usize::from(t.rot_out) << 7)
        | (usize::from(t.x_bf16) << 8)
        | (usize::from(t.y_bf16 && t.splits == 1) << 9)
        | (usize::from(t.bias_bf16 && t.splits == 1) << 10)
        | (usize::from(t.splits == 1 && (t.epi & EPI_MUL) != 0) << 11)
        | (usize::from(t.partial_out) << 12);
    let mut args = vec![step.read(0), step.read(1), suh, svh, step.out()];
    args.extend([m, n, k, t.splits].map(Arg::count));
    args.extend([Arg::value(&t.bits), Arg::value(&t.book)]);
    args.extend([Arg::count(turned_mask), bias]);
    vec![Launch { args, shape }]
}

impl TrellisMetal {
    pub(crate) fn new(s: &MetalSite, tune: TrellisTune<'_>, splits: usize) -> Self {
        TrellisMetal {
            shape: s.shape,
            splits,
            mid_rows: tune.mid_rows(),
            pf32_max_rows: tune.pf32_max_rows(),
            pf_tile_goal: tune.pf_tile_goal(),
            pf_split_goal: tune.pf_split_goal(),
            bits: s.bits,
            book: s.book,
            turned_in: s.turn[0].is_some(),
            turned_out: s.turn[0].is_some(),
            scale_out: s.turn[1].is_some(),
            half_in: false,
            inline_in: tune.inline_in() != 0,
            rot_out: false,
            x_bf16: s.x_bf16,
            y_bf16: s.y_bf16,
            bias_bf16: s.bias_bf16,
            tx: 0,
            tx_mode: tune.tx_mode(),
            tx_split: false,
            a8: 0,
            deq: false,
            tx_sg: 0,
            sc_bn: 0,
            partial_out: false,
            epi: s.epi,
            form: s.form,
        }
    }

    /// The matmul that reads the output of `turn_in`.
    pub(crate) fn after_turn(self, half_in: bool) -> Self {
        TrellisMetal {
            turned_in: false,
            half_in,
            x_bf16: false,
            ..self
        }
    }

    /// The split-K partial product that `reduce` completes.
    pub(crate) fn partial(self, half_in: bool) -> Self {
        self.after_turn(half_in).partial_inline()
    }

    /// Split-K partial product keeping inline input transform.
    pub(crate) fn partial_inline(self) -> Self {
        TrellisMetal {
            turned_out: false,
            scale_out: false,
            y_bf16: false,
            bias_bf16: false,
            epi: 0,
            ..self
        }
    }

    pub(crate) fn turn_in(
        &self,
        swiz: bool,
        pad: usize,
        gated: Option<([bool; 2], GatedAct)>,
    ) -> MetalTurnIn {
        MetalTurnIn {
            shape: [self.shape[0], self.shape[2]],
            turned: self.turned_in,
            swiz,
            pad,
            x_bf16: gated.map_or(self.x_bf16, |(g, _)| g[0]),
            gated: gated.map(|(g, a)| (g[1], a)),
        }
    }

    pub(crate) fn reduce(&self) -> MetalReduce {
        MetalReduce {
            shape: [self.shape[0], self.shape[1]],
            splits: self.splits,
            goal: self.pf_split_goal,
            turned: self.turned_out,
            scaled: self.scale_out,
            epi: self.epi,
            y_bf16: self.y_bf16,
            bias_bf16: self.bias_bf16,
        }
    }
}

struct TxPlan {
    bm: usize,
    splits: usize,
    goal: usize,
    deq: bool,
    tx_sg: u8,
}

fn build_drafts(
    mut t: TrellisMetal,
    tx_plan: TxPlan,
    [x, w]: [T; 2],
    [suh, svh]: [Option<T>; 2],
    bias: Option<T>,
    gated: Option<([T; 2], [bool; 2], GatedAct)>,
) -> Vec<Draft> {
    let [m, n, k] = t.shape;
    t.tx_split = tx_plan.splits > 1;
    let splits = t.splits;
    let (plain_reads, in_reads, g_flags) = turn_in_reads(x, suh, gated.filter(|_| m > t.mid_rows));
    let (_, tx_gated_reads, tx_g_flags) = turn_in_reads(x, suh, gated);
    let tail: Vec<Read> = [svh, bias].into_iter().flatten().map(Read::Node).collect();
    let m_reads: Vec<Read> = [Read::Draft(0), Read::Node(w)]
        .into_iter()
        .chain(tail.iter().copied())
        .collect();
    let mut out = if (m <= 8 && !uses_inline(&t)) || m > t.mid_rows {
        let swiz = m <= 8;
        let d0 = Draft::new(t.turn_in(swiz, 0, g_flags), in_reads.clone(), (m * k) / 2);
        if splits > 1 {
            let r_reads = std::iter::once(Read::Draft(1)).chain(tail.iter().copied());
            vec![
                d0,
                Draft::new(
                    t.partial(!swiz),
                    [Read::Draft(0), Read::Node(w)],
                    splits * m * n,
                ),
                Draft::new(t.reduce(), r_reads, m * n),
            ]
        } else {
            vec![d0, Draft::new(t.after_turn(!swiz), m_reads.clone(), m * n)]
        }
    } else if splits > 1 {
        let p_reads = [Some(x), Some(w), suh]
            .into_iter()
            .flatten()
            .map(Read::Node);
        let r_reads = std::iter::once(Read::Draft(0)).chain(tail.iter().copied());
        vec![
            Draft::new(t.partial_inline(), p_reads, splits * m * n),
            Draft::new(t.reduce(), r_reads, m * n),
        ]
    } else {
        let reads = [Some(x), Some(w), suh, svh, bias]
            .into_iter()
            .flatten()
            .map(Read::Node);
        vec![Draft::new(t, reads, m * n)]
    };
    if t.epi == 0 && !t.y_bf16 && tx_plan.bm > 0 && i32::try_from(tx_plan.bm * k).is_ok() {
        let (tx_in, tx_fl) = if t.a8 != 0 {
            (plain_reads, None)
        } else {
            (tx_gated_reads, tx_g_flags)
        };
        out.push(tx_rows(t.turn_in(false, tx_plan.bm, tx_fl), tx_in, t.a8));
        let (w_read, mm_idx) = if tx_plan.deq {
            out.push(deq_draft(n, k, t.bits, t.form, w).choice(1));
            (Read::Draft(1), 2)
        } else {
            (Read::Node(w), 1)
        };
        let need_red = tx_plan.splits > 1 || (tx_plan.tx_sg >= 2 && (t.turned_out || t.scale_out));
        if need_red && t.a8 == 0 {
            let tx_mm = TrellisMetal {
                tx: tx_plan.bm,
                deq: tx_plan.deq,
                tx_sg: tx_plan.tx_sg,
                splits: tx_plan.splits,
                partial_out: true,
                ..t.partial(true)
            };
            let tx_red = TrellisMetal {
                splits: tx_plan.splits,
                pf_split_goal: tx_plan.goal,
                ..t
            }
            .reduce();
            let r_reads = std::iter::once(Read::Draft(mm_idx)).chain(tail);
            out.push(Draft::new(tx_mm, [Read::Draft(0), w_read], tx_plan.splits * m * n).choice(1));
            out.push(Draft::new(tx_red, r_reads, m * n).choice(1));
        } else {
            let tx_mm = TrellisMetal {
                tx: tx_plan.bm,
                deq: tx_plan.deq,
                tx_sg: tx_plan.tx_sg,
                splits: 1,
                ..t.after_turn(true)
            };
            let tx_reads: Vec<Read> = [Read::Draft(0), w_read].into_iter().chain(tail).collect();
            out.push(Draft::new(tx_mm, tx_reads, m * n).choice(1));
        }
    }
    out
}

fn dense_drafts(tree: &Tree, s: MetalSite) -> Vec<Draft> {
    if let Some(chained) = try_chain_metal(tree, s) {
        return chained;
    }
    if let Some(chained) = try_swiglu_sk(tree, s) {
        return chained;
    }
    let [m, n, k] = s.shape;
    let tune = TrellisTune::at(&tree.knobs, tessera_lower::plan_target(tree, m));
    // The int8 prep reads f32 rows.
    let turned = s.turn[0].is_some() && !s.x_bf16;
    let a8_on = tree.act_dtypes.dense == tessera_lower::form::ActDtype::Int8
        && (tune.a8_min_rows() == 0 || m >= tune.a8_min_rows());
    let on = [usize::from(a8_on), tune.a8_scale()];
    let a8 = tessera_metal_trellis_a8::mode(on, [s.bits, s.book], turned, k);
    let tx_deq = use_tx_deq(m, s.book, s.bits, tune, a8);
    let tx_sg = sg_mode(m, s.book, s.bits, tune, a8, tx_deq);
    let tx_bm = dense_tx_bm(m, n, s.book, s.bits, tune, a8);
    let tx_goal = dense_tx_split_goal(tune, tree);
    let tx_splits = if a8 == 0 {
        tx_split_k_scaled(tune, tx_goal, m, n, k, tx_bm, sg_mult(tx_sg))
    } else {
        1
    };
    let kernel = TrellisMetal {
        a8,
        ..TrellisMetal::new(&s, tune, split_k(tune, tree, m, n, k))
    };
    let gated = (tune.geglu() != 0)
        .then(|| find_gated(tree, s.xw[0]))
        .flatten();
    build_drafts(
        kernel,
        TxPlan {
            bm: tx_bm,
            splits: tx_splits,
            goal: tx_goal,
            deq: tx_deq,
            tx_sg,
        },
        s.xw,
        s.turn,
        s.bias,
        gated,
    )
}

/// Chains two prefill trellis matmuls via rotated half4 handoff.
fn try_chain_metal(tree: &Tree, d: MetalSite) -> Option<Vec<Draft>> {
    let ([m, n, k], d_suh) = (d.shape, d.turn[0]?);
    let [x, w] = d.xw;
    let tune = TrellisTune::at(&tree.knobs, tessera_lower::plan_target(tree, m));
    if m <= tune.mid_rows() || tree.root(x) {
        return None;
    }
    let (p_node, mul) = if tune.geglu() != 0
        && let Some(([gate, up], [_, up_bf16], GatedAct::GeluTanh)) = find_gated(tree, x)
    {
        (gate, Some((up, up_bf16)))
    } else {
        (x, None)
    };
    if tree.root(p_node) || tree.compute_at(p_node) != tree.compute_at(x) {
        return None;
    }
    let p = find_site(tree, p_node)?.ok()?;
    if p.shape[0] != m || p.shape[1] != k || p.shape[0] <= tune.mid_rows() {
        return None;
    }
    if let Some((up, _)) = mul {
        let p_tgs = (p.shape[1] / BLOCK) * p.shape[0].div_ceil(64);
        let sibling = find_site(tree, up)
            .and_then(Result::ok)
            .is_some_and(|u| u.xw[0] == p.xw[0]);
        if p.epi != 0
            || p.bias.is_some()
            || split_k(tune, tree, p.shape[0], p.shape[1], p.shape[2]) > 1
            || (sibling && p_tgs < tune.geglu_chain_tgs())
        {
            return None;
        }
    }
    let splits = split_k(tune, tree, m, n, k);
    let [p_suh, p_svh] = p.turn;
    let first = TrellisMetal::new(&p, tune, 1);
    let d0 = Draft::new(
        first.turn_in(false, 0, None),
        [Some(p.xw[0]), p_suh].into_iter().flatten().map(Read::Node),
        (p.shape[0] * p.shape[2]) / 2,
    );
    let (extra, extra_epi, extra_bf16) = match mul {
        Some((up, up_bf16)) => (Some(up), EPI_GELU_TANH | EPI_MUL, up_bf16),
        None => (p.bias, p.epi, p.bias_bf16),
    };
    let k1 = TrellisMetal {
        rot_out: true,
        y_bf16: false,
        epi: extra_epi,
        bias_bf16: extra_bf16,
        ..first.after_turn(true)
    };
    let r1: Vec<Read> = [Read::Draft(0), Read::Node(p.xw[1]), Read::Node(d_suh)]
        .into_iter()
        .chain([p_svh, extra].into_iter().flatten().map(Read::Node))
        .collect();
    let d1 = Draft::new(k1, r1, (m * k) / 2);
    let tail = [d.turn[1], d.bias].into_iter().flatten().map(Read::Node);
    let second = TrellisMetal::new(&d, tune, splits);
    if splits > 1 {
        let d2 = Draft::new(
            second.partial(true),
            [Read::Draft(1), Read::Node(w)],
            splits * m * n,
        );
        let r_reads: Vec<Read> = std::iter::once(Read::Draft(2)).chain(tail).collect();
        return Some(vec![
            d0,
            d1,
            d2,
            Draft::new(second.reduce(), r_reads, m * n),
        ]);
    }
    let r2: Vec<Read> = [Read::Draft(1), Read::Node(w)]
        .into_iter()
        .chain(tail)
        .collect();
    Some(vec![d0, d1, Draft::new(second.after_turn(true), r2, m * n)])
}

fn eval_metal(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    find_site(tree, at).map(|r| r.map(|s| dense_drafts(tree, s)))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    eval_metal(tree, at)?.ok()
}

fn why(tree: &Tree, at: T) -> Option<String> {
    eval_metal(tree, at)?.err()
}

tessera_lower::rule!("trellis_metal", propose, why = why, lacks = LACKS);
