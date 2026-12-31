//! Fast dense k3/k4 single-simdgroup and SwiGLU helpers.

use crate::dense::TrellisTune;
use crate::dense_aux::{turn_in_cost, turn_in_threads};
use crate::site::io;
use crate::trellis_metal::{GUESS, fixed};
use crate::trellis_tensor::{DB32_SMEM, TX_THREADS, source as tx_source};
use tessera_graph::Order;
use tessera_linear::io::{BLOCK, THREADS};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Kernel, Launch, Load, Needs, Shape, Step, names};

/// Active single-simdgroup dense k3/k4 mode (`0` off, `1..=6` on).
pub(crate) fn sg_mode(
    m: usize,
    book: u32,
    bits: u32,
    tune: TrellisTune<'_>,
    a8: u32,
    deq: bool,
) -> u8 {
    let raw = match bits {
        6 => tune.k3_sg(),
        8 => tune.k4_sg(),
        _ => 0,
    };
    if a8 != 0
        || deq
        || book != 3
        || raw == 0
        || m < tune.tx_min_rows()
        || (tune.tx_bm128() != 0 && m >= 1024)
    {
        return 0;
    }
    if bits == 8 && raw >= 2 && m <= tune.tx_split_max_rows() {
        raw as u8
    } else {
        1
    }
}

/// Output tile columns per threadgroup for `sg_mode`.
pub(crate) fn sg_bn(mode: u8) -> usize {
    match mode {
        2 => 64,
        3 | 5 => 32,
        4 | 6 => 16,
        _ => BLOCK,
    }
}

/// Threads per threadgroup for `sg_mode`.
pub(crate) fn sg_threads(mode: u8) -> usize {
    match mode {
        2 | 5 => 128,
        3 | 6 => 64,
        4 => 32,
        _ => TX_THREADS,
    }
}

/// Threadgroup memory bytes for `sg_mode`.
pub(crate) fn sg_smem(mode: u8, bm: usize) -> usize {
    match mode {
        2 => 10_240,
        3 => 5_120,
        4 => 2_560,
        5 => {
            if bm <= 8 {
                10_240
            } else {
                5_120
            }
        }
        6 => {
            if bm <= 8 {
                5_120
            } else {
                2_560
            }
        }
        _ => DB32_SMEM,
    }
}

/// Grid-X multiplier relative to `BLOCK` for `sg_mode`.
pub(crate) fn sg_mult(mode: u8) -> usize {
    BLOCK / sg_bn(mode)
}

/// Output tile columns per threadgroup for `swiglu_sc_bn` mode.
pub(crate) fn sc_bn(mode: usize) -> usize {
    match mode {
        1 => 64,
        2 => 32,
        3 => 16,
        _ => BLOCK,
    }
}

/// Threads per threadgroup for `swiglu_sc_bn` mode.
pub(crate) fn sc_threads(mode: usize) -> usize {
    match mode {
        1 => 128,
        2 => 64,
        3 => 32,
        _ => THREADS,
    }
}

/// Entry name for single-simdgroup dense k3/k4 (`k3_sg = 1`, `k4_sg = 1..=6`).
pub(crate) fn sg_entry(bits: u32, mode: u8, bm: usize, gu: bool) -> &'static str {
    if mode <= 1 {
        return match (bits, bm, gu) {
            (6, 8, false) => "tm_densetx8_sg_pmul1xf16_k3",
            (6, 16, false) => "tm_densetx16_sg_pmul1xf16_k3",
            (6, 32, false) => "tm_densetx32_sg_pmul1xf16_k3",
            (6, 48, false) => "tm_densetx48_sg_pmul1xf16_k3",
            (6, 64, false) => "tm_densetx64_sg_pmul1xf16_k3",
            (6, 8, true) => "tm_densetx8_gu_sg_pmul1xf16_k3",
            (6, 16, true) => "tm_densetx16_gu_sg_pmul1xf16_k3",
            (6, 32, true) => "tm_densetx32_gu_sg_pmul1xf16_k3",
            (6, 48, true) => "tm_densetx48_gu_sg_pmul1xf16_k3",
            (6, 64, true) => "tm_densetx64_gu_sg_pmul1xf16_k3",
            (8, 8, false) => "tm_densetx8_sg_pmul1xf16_k4",
            (8, 16, false) => "tm_densetx16_sg_pmul1xf16_k4",
            (8, 32, false) => "tm_densetx32_sg_pmul1xf16_k4",
            (8, 48, false) => "tm_densetx48_sg_pmul1xf16_k4",
            (8, 64, false) => "tm_densetx64_sg_pmul1xf16_k4",
            (8, 8, true) => "tm_densetx8_gu_sg_pmul1xf16_k4",
            (8, 16, true) => "tm_densetx16_gu_sg_pmul1xf16_k4",
            (8, 32, true) => "tm_densetx32_gu_sg_pmul1xf16_k4",
            (8, 48, true) => "tm_densetx48_gu_sg_pmul1xf16_k4",
            (8, 64, true) => "tm_densetx64_gu_sg_pmul1xf16_k4",
            _ => panic!("unsupported sg bits {bits} bm {bm}"),
        };
    }
    assert_eq!(bits, 8, "unsupported sub/coop sg bits {bits} mode {mode}");
    if mode >= 5 {
        macro_rules! coop_row {
            ($tag:literal) => {
                [
                    [
                        concat!("tm_densetx8_sg", $tag, "c_pmul1xf16_k4"),
                        concat!("tm_densetx16_sg", $tag, "c_pmul1xf16_k4"),
                        concat!("tm_densetx32_sg", $tag, "c_pmul1xf16_k4"),
                        concat!("tm_densetx48_sg", $tag, "c_pmul1xf16_k4"),
                        concat!("tm_densetx64_sg", $tag, "c_pmul1xf16_k4"),
                    ],
                    [
                        concat!("tm_densetx8_gu_sg", $tag, "c_pmul1xf16_k4"),
                        concat!("tm_densetx16_gu_sg", $tag, "c_pmul1xf16_k4"),
                        concat!("tm_densetx32_gu_sg", $tag, "c_pmul1xf16_k4"),
                        concat!("tm_densetx48_gu_sg", $tag, "c_pmul1xf16_k4"),
                        concat!("tm_densetx64_gu_sg", $tag, "c_pmul1xf16_k4"),
                    ],
                ]
            };
        }
        const COOP: [[[[&str; 5]; 2]; 1]; 2] = [[coop_row!("32")], [coop_row!("16")]];
        let bi = match bm {
            8 => 0,
            16 => 1,
            32 => 2,
            48 => 3,
            64 => 4,
            _ => panic!("unsupported k4_sg coop bm {bm}"),
        };
        return COOP[(mode - 5) as usize][0][usize::from(gu)][bi];
    }
    macro_rules! sg_row {
        ($tag:literal) => {
            [
                [
                    concat!("tm_densetx8_sg", $tag, "_pmul1xf16_k4"),
                    concat!("tm_densetx16_sg", $tag, "_pmul1xf16_k4"),
                    concat!("tm_densetx24_sg", $tag, "_pmul1xf16_k4"),
                    concat!("tm_densetx32_sg", $tag, "_pmul1xf16_k4"),
                    concat!("tm_densetx40_sg", $tag, "_pmul1xf16_k4"),
                    concat!("tm_densetx48_sg", $tag, "_pmul1xf16_k4"),
                    concat!("tm_densetx64_sg", $tag, "_pmul1xf16_k4"),
                ],
                [
                    concat!("tm_densetx8_gu_sg", $tag, "_pmul1xf16_k4"),
                    concat!("tm_densetx16_gu_sg", $tag, "_pmul1xf16_k4"),
                    concat!("tm_densetx24_gu_sg", $tag, "_pmul1xf16_k4"),
                    concat!("tm_densetx32_gu_sg", $tag, "_pmul1xf16_k4"),
                    concat!("tm_densetx40_gu_sg", $tag, "_pmul1xf16_k4"),
                    concat!("tm_densetx48_gu_sg", $tag, "_pmul1xf16_k4"),
                    concat!("tm_densetx64_gu_sg", $tag, "_pmul1xf16_k4"),
                ],
            ]
        };
    }
    const SUB: [[[[&str; 7]; 2]; 1]; 3] = [[sg_row!("64")], [sg_row!("32")], [sg_row!("16")]];
    let bi = match bm {
        8 => 0,
        16 => 1,
        24 => 2,
        32 => 3,
        40 => 4,
        48 => 5,
        64 => 6,
        _ => panic!("unsupported k4_sg sub bm {bm}"),
    };
    SUB[(mode - 2) as usize][0][usize::from(gu)][bi]
}

/// Entry name for pipelined zero-SMEM sub-128 BN scalar k4 decode.
pub(crate) fn sc_pipe_entry(mode: usize, m: usize, gu: bool) -> &'static str {
    const SET: [[[[&str; 8]; 2]; 1]; 3] = [
        [[
            names!(["tm_pmul1xf16_k4_p64_"] "d1" "d2" "d3" "d4" "d5" "d6" "d7" "d8"),
            names!(["tm_pmul1xf16_k4_gu_p64_"] "d1" "d2" "d3" "d4" "d5" "d6" "d7" "d8"),
        ]],
        [[
            names!(["tm_pmul1xf16_k4_p32_"] "d1" "d2" "d3" "d4" "d5" "d6" "d7" "d8"),
            names!(["tm_pmul1xf16_k4_gu_p32_"] "d1" "d2" "d3" "d4" "d5" "d6" "d7" "d8"),
        ]],
        [[
            names!(["tm_pmul1xf16_k4_p16_"] "d1" "d2" "d3" "d4" "d5" "d6" "d7" "d8"),
            names!(["tm_pmul1xf16_k4_gu_p16_"] "d1" "d2" "d3" "d4" "d5" "d6" "d7" "d8"),
        ]],
    ];
    SET[mode - 1][0][usize::from(gu)][m - 1]
}

/// Entry name for fused gate+up k4 split-K matmul.
pub(crate) fn gu_sc_entry(m: usize, inline_in: bool, bn_mode: u8) -> &'static str {
    if bn_mode != 0 {
        return sc_pipe_entry(bn_mode as usize, m, true);
    }
    const SET: [[&str; 8]; 2] = [
        names!(["tm_pmul1xf16_k4_gu_"] "d1_sk" "d2_sk" "d3_sk" "d4_sk" "d5_sk" "d6_sk" "d7_sk" "d8_sk"),
        names!(["tm_pmul1xf16_k4_gu_"] "d1_ni" "d2_ni" "d3_ni" "d4_ni" "d5_ni" "d6_ni" "d7_ni" "d8_ni"),
    ];
    SET[usize::from(!inline_in)][m - 1]
}

fn gu_sc_smem(m: usize, inline_in: bool, bn_mode: u8) -> usize {
    if bn_mode != 0 || !inline_in {
        0
    } else if m >= 3 {
        8 * 128 * 4
    } else {
        4 * 128 * 4
    }
}

fn gu_sc_name(inline_in: bool, bn_mode: u8) -> &'static str {
    match bn_mode {
        1 => "trellis_metal_gu_p64",
        2 => "trellis_metal_gu_p32",
        3 => "trellis_metal_gu_p16",
        _ if inline_in => "trellis_metal_gu_sk",
        _ => "trellis_metal_gu_ni",
    }
}

/// Fused dual gate+up scalar decode k4 split-K partial matmul.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed(gu_sc_name(self.inline_in, self.bn_mode)),
    sizes = [self.shape[0], self.shape[1], self.shape[2], self.splits],
    work = 2 * self.shape[0] * self.shape[1] * self.shape[2],
    guess = GUESS,
    accepts = gu_sc_accepts,
    emits = tessera_linear::f32_only,
    needs = Needs::metal(sc_threads(self.bn_mode as usize), gu_sc_smem(self.shape[0], self.inline_in, self.bn_mode)),
    order = Order::PerConfig,
    source = fixed(gu_sc_entry(self.shape[0], self.inline_in, self.bn_mode)),
    launches = gu_sc_launches,
    load = gu_sc_load,
    load_key = tessera_lower::load_key((
        self.shape,
        self.splits,
        self.turned,
        self.inline_in,
        self.x_bf16,
        self.u_xh_off,
        self.bn_mode,
        self.form.name(),
    )),
)]
pub(crate) struct TrellisMetalGuSc {
    pub(crate) shape: [usize; 3],
    pub(crate) splits: usize,
    pub(crate) turned: bool,
    pub(crate) inline_in: bool,
    pub(crate) x_bf16: bool,
    pub(crate) u_xh_off: usize,
    pub(crate) bn_mode: u8,
    pub(crate) form: &'static dyn Stored,
}

fn gu_sc_accepts(t: &TrellisMetalGuSc, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == io(t.inline_in && t.x_bf16),
        1 | 2 => form.name() == t.form.name(),
        _ => form.name() == "f32",
    }
}

fn gu_sc_load(t: &TrellisMetalGuSc, _: usize) -> Option<Load> {
    let [m, n, k] = t.shape;
    let bn = sc_bn(t.bn_mode as usize);
    let th = sc_threads(t.bn_mode as usize);
    let groups = 2 * (n / bn) * t.splits;
    let w_bytes = t.form.bytes(n * k) as f64;
    let x_bytes = if t.inline_in {
        (if t.x_bf16 { 2 } else { 4 } * m * k) as f64
    } else {
        (2 * (1 + usize::from(t.u_xh_off > 0)) * m * k) as f64
    };
    let mut reads = vec![x_bytes, w_bytes, w_bytes];
    if t.inline_in && t.turned {
        reads.push((4 * k) as f64);
        reads.push((4 * k) as f64);
    }
    let mut load = Load {
        threads: groups * th,
        group: th,
        trips: (k / BLOCK).div_ceil(t.splits) as f64,
        reads,
        written: (4 * 2 * t.splits * m * n) as f64,
        flight: 2048.0,
        ..Load::default()
    };
    let flops = 2.0 * (2 * m * n * k) as f64 / (load.threads as f64 * load.trips);
    load.trip.bf16_flops = flops * 2.0;
    Some(load)
}

fn gu_sc_launches(t: &TrellisMetalGuSc, step: &Step) -> Vec<Launch> {
    let [_, n, k] = t.shape;
    let bn = sc_bn(t.bn_mode as usize);
    let th = sc_threads(t.bn_mode as usize);
    let shape = Shape::grid((2 * (n / bn) * t.splits, 1), th);
    if t.inline_in && t.bn_mode == 0 {
        let (su0, su1) = if t.turned {
            (step.read(3), step.read(4))
        } else {
            (step.read(0), step.read(0))
        };
        let mask = usize::from(t.turned) | (usize::from(t.x_bf16) << 8);
        let mut args = vec![
            step.read(0),
            step.read(1),
            step.read(2),
            su0,
            su1,
            step.out(),
        ];
        args.extend([n, k, t.splits, mask].map(Arg::count));
        return vec![Launch { args, shape }];
    }
    let mut args = vec![step.read(0), step.read(1), step.read(2), step.out()];
    args.extend([n, k, t.splits, t.u_xh_off].map(Arg::count));
    vec![Launch { args, shape }]
}

fn gu_sg_name(sg_mode: u8) -> &'static str {
    match sg_mode {
        2 => "trellis_metal_gu_sg64",
        3 => "trellis_metal_gu_sg32",
        4 => "trellis_metal_gu_sg16",
        5 => "trellis_metal_gu_sg32c",
        6 => "trellis_metal_gu_sg16c",
        _ => "trellis_metal_gu_sg",
    }
}

/// Fused dual gate+up single-simdgroup dense k3/k4 partial matmul.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed(gu_sg_name(self.sg_mode)),
    sizes = [self.shape[0], self.shape[1], self.shape[2], self.splits],
    work = 2 * self.shape[0] * self.shape[1] * self.shape[2],
    guess = GUESS,
    accepts = if input == 0 { form.name() == "f32" } else { form.name() == self.form.name() },
    emits = tessera_linear::f32_only,
    needs = Needs {
        tensor_ops: true,
        ..Needs::metal(sg_threads(self.sg_mode), sg_smem(self.sg_mode, self.bm))
    },
    order = Order::PerConfig,
    source = tx_source(sg_entry(self.bits, self.sg_mode, self.bm, true)),
    launches = gu_sg_launches,
    load = gu_sg_load,
    load_key = tessera_lower::load_key((
        self.shape,
        self.splits,
        self.bm,
        self.u_xh_off,
        self.bits,
        self.sg_mode,
        self.form.name(),
    )),
)]
pub(crate) struct TrellisMetalGuSg {
    pub(crate) shape: [usize; 3],
    pub(crate) splits: usize,
    pub(crate) bm: usize,
    pub(crate) u_xh_off: usize,
    pub(crate) bits: u32,
    pub(crate) sg_mode: u8,
    pub(crate) form: &'static dyn Stored,
}

fn gu_sg_load(t: &TrellisMetalGuSg, _: usize) -> Option<Load> {
    let [m, n, k] = t.shape;
    let down = m.div_ceil(t.bm);
    let bn = sg_bn(t.sg_mode);
    let th = sg_threads(t.sg_mode);
    let groups = 2 * (n / bn) * t.splits * down;
    let w_bytes = t.form.bytes(n * k) as f64;
    let x_bytes = (2 * (1 + usize::from(t.u_xh_off > 0)) * down * t.bm * k) as f64;
    let mut load = Load {
        threads: groups * th,
        group: th,
        trips: (k / BLOCK).div_ceil(t.splits) as f64,
        reads: vec![x_bytes, w_bytes, w_bytes],
        written: (4 * 2 * t.splits * m * n) as f64,
        flight: 2048.0,
        ..Load::default()
    };
    load.trip.tensor_flops =
        2.0 * (2 * down * t.bm * n * k) as f64 / (load.threads as f64 * load.trips);
    Some(load)
}

fn gu_sg_launches(t: &TrellisMetalGuSg, step: &Step) -> Vec<Launch> {
    let [m, n, k] = t.shape;
    let bn = sg_bn(t.sg_mode);
    let th = sg_threads(t.sg_mode);
    let shape = Shape::grid((2 * (n / bn) * t.splits, m.div_ceil(t.bm)), th);
    let mut args = vec![step.read(0), step.read(1), step.read(2), step.out()];
    args.extend([m, n, k, t.splits, t.u_xh_off].map(Arg::count));
    vec![Launch { args, shape }]
}

/// Hoisted dual half4 input transform for gate and up.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.swiz { "trellis_turn_in_swiz2" } else { "trellis_turn_in_pf2" },
    sizes = [self.shape[0], self.shape[1]],
    work = 2 * self.shape[0] * self.shape[1],
    guess = GUESS,
    accepts = input == 0 && form.name() == io(self.x_bf16) || input > 0 && form.name() == "f32",
    emits = tessera_linear::f32_only,
    needs = Needs::metal(turn_in_threads(self.shape[0], self.swiz), 0),
    order = Order::PerConfig,
    source = fixed(if self.swiz { "tm_turn_in_swiz2" } else { "tm_turn_in_pf2" }),
    launches = turn_in2_launches,
    load = turn_in2_load,
    shared,
    load_key = tessera_lower::load_key((self.shape, self.turned, self.swiz, self.pad, self.x_bf16)),
)]
pub(crate) struct MetalTurnIn2 {
    pub(crate) shape: [usize; 2],
    pub(crate) turned: bool,
    pub(crate) swiz: bool,
    pub(crate) pad: usize,
    pub(crate) x_bf16: bool,
}

fn turn_in2_load(t: &MetalTurnIn2, _: usize) -> Option<Load> {
    Some(turn_in_cost(
        t.shape,
        [t.pad, 2 * usize::from(t.turned)],
        [t.swiz, t.x_bf16, true],
        None,
    ))
}

fn turn_in2_launches(t: &MetalTurnIn2, step: &Step) -> Vec<Launch> {
    let [m, k] = t.shape;
    let m_out = m.next_multiple_of(t.pad.max(1));
    let th = turn_in_threads(m, t.swiz);
    let (su0, su1) = if t.turned {
        (step.read(1), step.read(2))
    } else {
        (step.read(0), step.read(0))
    };
    let flags = usize::from(t.turned) | (usize::from(t.x_bf16) << 2);
    let mut args = vec![step.read(0), su0, su1, step.out()];
    if t.swiz {
        args.extend([m, k, flags].map(Arg::count));
    } else {
        args.extend([m, m_out, k, flags].map(Arg::count));
    }
    let shape = Shape::grid((k / BLOCK, m_out.div_ceil(8)), th);
    vec![Launch { args, shape }]
}
