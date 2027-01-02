//! CUDA int8/fp8 group and batched matmul, EP balance.

mod balance;
mod batched;
mod fp8_g128;

use tessera_cuda_kernels::hc_inject_i8g_fold;
use tessera_device::{Backend, cuda_rule, f32_only, needs};
use tessera_device::{form_bf16 as plain_bf16, match_matmul};
use tessera_graph::Order;
use tessera_lower::form::{ActDtype, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Tree,
};
use tessera_lower::{GUESS, load_key};

const SRC: &str = include_str!("int8_g.cu");

tessera_device::device_module!(
    cuda_text,
    cuda_source_with = Cuda(
        "int8_g.kernel",
        SRC,
        &[
            (
                "linear_util.cuh",
                include_str!("../../cuda-linear/src/linear_util.cuh")
            ),
            (
                "prefill_util.cuh",
                include_str!("../../cuda-linear/src/prefill_util.cuh")
            ),
            ("int8_g_a8.cuh", include_str!("int8_g_a8.cuh"))
        ]
    )
);

tessera_lower::knob_table! {
    kernel "cuda_int8_g" as Tune;
    prefetch = 0, knob 0..=8;
    prefetch = 1, rows 1..=384, chip "sm_121";
    warps = 4, knob 1..=8;
    warps = 8, rows 1..=1, chip "sm_121";
    rn = 4, knob 1..=8;
    mv_wave_ctas = 128, knob 0..=4096;
    mv_wave_ctas = 640, chip "sm_120";
    mv_splits = 0, knob 0..=16;
    mv_sk_wave_ctas = 0, knob 0..=4096;
    mv_sk_wave_ctas = 1536, rows 1..=1, chip "sm_120";
    mv_sk_wave_ctas = 1024, rows 2..=8, chip "sm_120";
    mv_max_splits = 8, knob 1..=16;
    mv_stream, knob 0..=1, unset;
    g128_rn, knob 1..=8, unset;
    g128_rn = 2, rows 7..=8, chip "sm_121";
    min_rows = 9, knob 2..=4096;
    min_rows = 2, chip "sm_120";
    min_rows = 5, chip "sm_121";
    small_max_rows = 64, knob 0..=4096;
    small_max_rows = 512, chip "sm_120";
    small_max_blocks = 8, knob 0..=64;
    tall_min_ctas = 0, knob 0..=4096;
    tall_min_ctas = 96, chip "sm_120";
    small_warps = 4, knob 1..=4;
    small_narrow_n, knob 0..=8192, unset;
    small_splits = 0, knob 0..=16;
    small_wave_ctas = 96, knob 0..=2048;
    small_wave_ctas = 48, rows 1..=64, chip "sm_121";
    small_wave_ctas = 160, chip "sm_120";
    small_wave_ctas = 256, rows 2..=32, chip "sm_120";
    whole_wave_ctas = 0, knob 0..=2048;
    whole_wave_ctas = 96, rows 49..=64, chip "sm_121";
    whole_wave_ctas = 256, rows 65..=512, chip "sm_120";
    small_max_splits = 4, knob 1..=16;
    small_max_splits = 16, chip "sm_120";
    small_max_splits = 16, chip "sm_121";
    small_blk = 1, knob 1..=8;
    small_blk = 3, chip "sm_121";
    small_stream = 0, knob 0..=2;
    small_stream = 2, chip "sm_120";
    small_stream = 2, chip "sm_121";
    small_mt48, knob 0..=1, unset;
    swizzle = 8, knob 1..=64;
    swizzle = 4, rows 65..=4096, chip "sm_121";
    swizzle = 16, chip "sm_120";
    fast_pipe = 1, knob 0..=1;
    mm_blk = 1, knob 1..=2;
    mm_blk = 2, chip "sm_121";
    pipe_min_rows, knob 1..=4096, unset;
    a8, knob 0..=1, unset;
    a8_min_rows = 17, knob 1..=4096;
    a8_min_n, knob 0..=8192, unset;
    a8_min_k = 257, knob 0..=8192;
    a8_max_aspect = 4, knob 0..=64;
    a8_ahead = 1, knob 0..=1;
    ahead_max_splits = 8, knob 1..=16;
    discard_max_splits = 0, knob 0..=16;
    discard_max_splits = 4, chip "sm_120";
    discard_max_splits = 16, chip "sm_121";
}

/// Each int8 group form and its group size.
const FORMS: [(&str, usize); 4] = [
    ("int8_g16", 16),
    ("q8_0", 32),
    ("int8_g64", 64),
    ("int8_g128", 128),
];

/// Rows one matmul tile covers, and the outputs.
const TILE: [usize; 2] = [128, 128];

/// Inputs one matmul stage reads.
const STAGE: usize = 128;

/// Two stages of operands plus one of raw weights.
const AHEAD_SHARED: usize = 2 * (2 * TILE[1] * STAGE + 3072) + TILE[1] * (STAGE + 16);

/// Kernel execution path for one matmul shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Mode {
    Mv,
    Small,
    Tall,
}

/// Row tile size for small-M Tensor-Core kernels.
fn small_mt(m: usize, mt48: bool, mt128: bool) -> usize {
    match (mt128, m) {
        (true, _) => 128,
        (_, ..=16) => 16,
        (_, ..=32) => 32,
        (_, ..=48) if mt48 => 48,
        _ => 64,
    }
}

/// The entry point for `m` rows, `mode`, and split-K count.
fn entry_for(m: usize, mode: Mode, ks: usize, mt48: bool, mt128: bool) -> &'static str {
    match mode {
        Mode::Tall => "tessera_i8g_mm",
        Mode::Small => match (small_mt(m, mt48, mt128), ks > 1) {
            (16, false) => "tessera_i8g_sm16",
            (16, true) => "tessera_i8g_sm16_sk",
            (32, false) => "tessera_i8g_sm32",
            (32, true) => "tessera_i8g_sm32_sk",
            (48, false) => "tessera_i8g_sm48",
            (48, true) => "tessera_i8g_sm48_sk",
            (128, false) => "tessera_i8g_sm128",
            (128, true) => "tessera_i8g_sm128_sk",
            (_, false) => "tessera_i8g_sm64",
            (_, true) => "tessera_i8g_sm64_sk",
        },
        Mode::Mv => match (m, ks > 1) {
            (1, false) => "tessera_i8g_mv_r1",
            (1, true) => "tessera_i8g_mv_r1_sk",
            (2, false) => "tessera_i8g_mv_r2",
            (2, true) => "tessera_i8g_mv_r2_sk",
            (3..=4, false) => "tessera_i8g_mv_r4",
            (3..=4, true) => "tessera_i8g_mv_r4_sk",
            (_, false) => "tessera_i8g_mv_r8",
            (_, true) => "tessera_i8g_mv_r8_sk",
        },
    }
}

/// An int8 group matmul: decode GEMV or tiled matmul.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_int8_g",
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    needs = kernel_needs(self),
    accepts = kernel_accepts,
    emits = kernel_emits,
    source = kernel_source(self),
    launches = kernel_launches,
    pdl,
    shape = kernel_shape(self),
    load = kernel_load,
    load_key = load_key((self.m, self.n, self.k, self.group, self.io, self.warps, self.rn, self.swizzle, self.mode, self.fast_pipe, self.ks, (self.small_blk, self.mm_blk, self.sm_cs, (self.sm_mt48, self.sm_mt128), self.prefetch, self.mv_stream, self.a8, self.ahead, self.early, self.discard, self.part_sk, self.max_part_ks))),
    row_plan = int8g_row_plan(self),
    slice_rows = int8g_slice_rows(self, rows),
)]
struct Int8G {
    m: usize,
    n: usize,
    k: usize,
    group: usize,
    /// Whether x and y are bf16.
    io: [bool; 2],
    warps: usize,
    rn: usize,
    /// Output tiles in one band the matmul walks down.
    swizzle: usize,
    mode: Mode,
    fast_pipe: bool,
    ks: usize,
    small_blk: usize,
    mm_blk: usize,
    sm_cs: usize,
    sm_mt48: bool,
    sm_mt128: bool,
    /// Uses two-launch zero-counter split-K for stripped slices.
    part_sk: bool,
    /// Reserved split-K scratch capacity for stripped slices.
    max_part_ks: usize,
    /// Stages from the running one to the prefetched one.
    prefetch: usize,
    mv_stream: bool,
    a8: bool,
    /// Whether the tall tile loads two slots ahead.
    ahead: bool,
    /// Whether weights load before the previous kernel ends.
    early: bool,
    /// Whether the last split drops the read parts from L2.
    discard: bool,
    units: usize,
    form: &'static dyn Stored,
}

impl Int8G {
    /// Bytes of one weight block: a scale and its codes.
    fn block(&self) -> usize {
        self.group + 2
    }

    /// Padded bytes of one weight row stage.
    fn stage_row(&self) -> usize {
        let cb = STAGE + 2 * STAGE / self.group;
        if cb.is_multiple_of(8) && self.k.is_multiple_of(STAGE) {
            cb
        } else {
            (cb + 11) / 8 * 8
        }
    }
}

fn kernel_needs(k: &Int8G) -> Needs {
    match k.mode {
        Mode::Tall if k.ahead => Needs {
            dynamic_shared: AHEAD_SHARED,
            ..needs(Backend::Cuda, 0, 256)
        },
        Mode::Tall => {
            let row = k.stage_row();
            let stages = if k.fast_pipe { 2 } else { 1 };
            let half_x = k.fast_pipe && !k.a8 && k.mm_blk >= 2;
            let x_bytes = if k.a8 {
                TILE[0] * STAGE + TILE[0] * 4
            } else {
                let sx_cols = match (k.fast_pipe, half_x) {
                    (true, true) => STAGE / 4,
                    (true, false) => STAGE / 2,
                    _ => STAGE,
                };
                TILE[0] * sx_cols * 2
            };
            let stage = stages * TILE[1] * row + x_bytes;
            Needs {
                dynamic_shared: stage.max(64 * 132 * 4),
                ..needs(Backend::Cuda, 0, 256)
            }
        }
        Mode::Small => {
            let mt = small_mt(k.m, k.sm_mt48, k.sm_mt128);
            let rk_w = if mt == 16 { 2 } else { 1 };
            let sm_n = k.warps * 16;
            // Weights of two stages, and x of one or two.
            let (ws, xs) = match (k.sm_cs, !k.a8 && mt > 16) {
                (1, _) => (1, 1),
                (2, false) => (2, 2),
                _ => (2, 1),
            };
            let x_row = if k.a8 { STAGE + 4 } else { 2 * STAGE };
            let stage = ws * sm_n * k.stage_row() + xs * mt * x_row;
            let out = rk_w * mt * (sm_n + 4) * 4;
            let smem = stage.max(out);
            let mut n = needs(
                Backend::Cuda,
                if mt == 128 { 0 } else { smem },
                k.warps * 64,
            );
            if mt == 128 {
                n.dynamic_shared = smem;
            }
            n
        }
        Mode::Mv => needs(Backend::Cuda, k.warps * k.rn * 8 * k.block(), k.warps * 32),
    }
}

fn kernel_accepts(k: &Int8G, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 if k.a8 => f32_only(k, form),
        0 => plain_bf16(form) == Some(k.io[0]),
        1 => form.name() == k.form.name(),
        _ => false,
    }
}

fn kernel_emits(k: &Int8G, form: &dyn Stored) -> bool {
    plain_bf16(form) == Some(k.io[1])
}

fn kernel_source(k: &Int8G) -> Source {
    let mut defs = vec![
        ("I8G_G", k.group),
        ("I8G_WARPS", k.warps),
        ("I8G_RN", k.rn),
        ("I8G_SW", k.swizzle),
        ("I8G_FAST_PIPE", usize::from(k.fast_pipe)),
    ];
    if k.mode == Mode::Tall && !k.ahead && !k.a8 && k.mm_blk > 1 {
        defs.push(("I8G_MM_BLK", k.mm_blk));
    } else if k.mode == Mode::Small {
        defs.push(("I8G_SM_WARPS", k.warps));
        defs.push(("I8G_SM_BLK", k.small_blk));
        if k.sm_cs > 0 {
            defs.push(("I8G_SM_CS", k.sm_cs));
        }
        if k.sm_mt128 {
            defs.push(("I8G_SM128", 1));
        }
    } else if k.mode == Mode::Mv && k.mv_stream {
        defs.push(("I8G_MV_STREAM", 1));
    }
    let tail_align = if k.mode == Mode::Mv {
        8 * k.group
    } else {
        STAGE
    };
    if k.a8 {
        defs.push(("I8G_A8", 1));
    }
    if k.ahead {
        defs.push(("I8G_AHEAD", 1));
    }
    if k.part_sk {
        defs.push(("I8G_AHEAD_PART", 1));
    }
    if k.early {
        defs.push(("I8G_EARLY", 1));
    }
    if k.discard {
        defs.push(("I8G_DISCARD", 1));
    }
    if k.prefetch > 0 && (k.ahead || k.sm_cs > 0) {
        defs.push(("I8G_PREFETCH", k.prefetch));
    }
    if !k.k.is_multiple_of(tail_align) {
        defs.push(("I8G_TAIL", 1));
    }
    if k.io[0] && !k.a8 {
        defs.push(("X_BF16", 1));
    }
    if k.io[1] {
        defs.push(("Y_BF16", 1));
    }
    let entry = match (k.ahead, k.ks > 1, k.part_sk) {
        (true, true, true) => "tessera_i8g_ahead_part",
        (true, true, false) => "tessera_i8g_ahead_sk",
        (true, false, _) => "tessera_i8g_ahead",
        (false, _, _) => entry_for(k.m, k.mode, k.ks, k.sm_mt48, k.sm_mt128),
    };
    cuda_source_with(entry, defs)
}

fn kernel_shape(k: &Int8G) -> Shape {
    match k.mode {
        Mode::Tall => Shape::Grid {
            across: k.n.div_ceil(TILE[1]) * k.ks,
            down: k.m.div_ceil(TILE[0]),
            threads: 256,
        },
        Mode::Small => Shape::Grid {
            across: k.n.div_ceil(k.warps * 16) * k.ks,
            down: k.m.div_ceil(small_mt(k.m, k.sm_mt48, k.sm_mt128)),
            threads: k.warps * 64,
        },
        Mode::Mv => Shape::Grid {
            across: k.n.div_ceil(k.warps * k.rn) * k.ks,
            down: 1,
            threads: k.warps * 32,
        },
    }
}

fn kernel_launches(k: &Int8G, step: &Step) -> Vec<Launch> {
    let counts = [k.m, k.n, k.k].map(Arg::count);
    if k.part_sk && k.ks > 1 {
        let mk = |mode| {
            [step.read(0), step.read(1), step.out(), step.out_at(1)]
                .into_iter()
                .chain([k.m, k.n, k.k, k.ks, mode].map(Arg::count))
                .collect()
        };
        let red = Shape::grid(
            (((k.m * k.n) >> 2).div_ceil(256).min(k.units * 4).max(1), 1),
            256,
        );
        return vec![
            Launch {
                args: mk(0),
                shape: kernel_shape(k),
            },
            Launch {
                args: mk(4 * prep_a8_len(k.m, k.k)),
                shape: red,
            },
        ];
    }
    let mut args: Vec<Arg> = [step.read(0), step.read(1), step.out()]
        .into_iter()
        .chain(counts)
        .collect();
    if k.ks > 1 {
        args.extend([Arg::count(k.ks), step.out_at(1), step.out_at(2)]);
    }
    vec![Launch {
        args,
        shape: kernel_shape(k),
    }]
}

fn kernel_load(k: &Int8G, _: usize) -> Option<Load> {
    let [x_w, y_w] = k.io.map(|b| if b { 2 } else { 4 });
    let x_w = if k.a8 { 1 } else { x_w };
    let w_bytes = k.form.bytes(k.n * k.k) as f64;
    let (x_bytes, y_bytes) = ((k.m * k.k * x_w) as f64, (k.m * k.n * y_w) as f64);
    let Shape::Grid {
        across,
        down,
        threads,
    } = kernel_shape(k)
    else {
        return None;
    };
    // Tiles re-read x per output tile, w per row tile.
    let (reads, trips, trip) = match k.mode {
        Mode::Tall | Mode::Small => {
            let (tm, tn) = match k.mode {
                Mode::Tall => (TILE[0], TILE[1]),
                Mode::Small => (small_mt(k.m, k.sm_mt48, k.sm_mt128), k.warps * 16),
                Mode::Mv => unreachable!(),
            };
            let (trips, trip) = if k.a8 {
                (
                    (k.k / 32) as f64 / k.ks as f64,
                    Ops {
                        fp8_flops: (2 * tm * tn * 32 / threads) as f64,
                        int: (tn * 16 / threads) as f64,
                        held: (tm * tn / threads) as f64,
                        loads: match k.mode {
                            Mode::Small => 2.0 / (STAGE / 32) as f64,
                            _ => 2.0,
                        },
                        ..Ops::default()
                    },
                )
            } else {
                (
                    (k.k / 16) as f64 / k.ks as f64,
                    Ops {
                        bf16_flops: (2 * tm * tn * 16 / threads) as f64,
                        int: (3 * tn * 16 / threads) as f64,
                        held: (tm * tn / threads) as f64,
                        loads: match k.mode {
                            Mode::Small => 2.0 / (STAGE / 16) as f64,
                            _ => 2.0,
                        },
                        ..Ops::default()
                    },
                )
            };
            (
                vec![
                    w_bytes * (down as f64).sqrt(),
                    x_bytes * ((across / k.ks) as f64).sqrt(),
                ],
                trips,
                trip,
            )
        }
        Mode::Mv => (
            vec![w_bytes, x_bytes],
            k.k.div_ceil(8 * k.group) as f64 / k.ks as f64,
            Ops {
                float: (k.m * k.rn * k.group / 4) as f64,
                int: (k.rn * k.group / 2) as f64,
                loads: (k.rn * k.block()).div_ceil(64) as f64,
                ..Ops::default()
            },
        ),
    };
    Some(Load {
        threads: across * down * threads,
        group: threads,
        trips,
        trip: Ops {
            width: 16.0,
            fresh: 1.0,
            ..trip
        },
        reads,
        written: y_bytes,
        flight: 512.0,
        ..Load::default()
    })
}

/// Whether each weight stage starts 4-byte aligned.
fn stage_aligned(group: usize) -> bool {
    (STAGE + 2 * STAGE / group).is_multiple_of(4)
}

/// Picks split-K count for small-M tiles to fill GPU waves.
fn pick_small_splits(
    [m, n, k]: [usize; 3],
    warps: usize,
    sm_cs: usize,
    mt: usize,
    small_blk: usize,
    units: usize,
    tune: Tune,
) -> usize {
    let chunks = k.div_ceil(if sm_cs == 2 { 2 * STAGE } else { STAGE });
    if chunks <= 1 {
        return 1;
    }
    let forced = tune.small_splits();
    if forced > 0 {
        return forced.min(chunks);
    }
    let mut wave = tune.small_wave_ctas();
    if wave == 0 {
        return 1;
    }
    if small_blk < tune.small_blk() {
        wave = wave.min(small_blk * units);
    }
    // Tall grids that load whole stages want other splits.
    if sm_cs == 0 && tune.whole_wave_ctas() > 0 {
        wave = tune.whole_wave_ctas();
    }
    let base = n.div_ceil(warps * 16) * m.div_ceil(mt);
    if wave == units && (sm_cs == 1 || (base > wave / 2 && base < units)) {
        wave = 2 * units;
    }
    let ks = (wave / base).clamp(1, tune.small_max_splits().min(chunks));
    // More splits must shorten the longest one.
    chunks.div_ceil(chunks.div_ceil(ks))
}

/// Splits K of the look-ahead tile while SMs would idle.
fn pick_ahead_splits([m, n, k]: [usize; 3], units: usize, tune: Tune) -> usize {
    let tiles = m.div_ceil(TILE[0]) * n.div_ceil(TILE[1]);
    let pairs = k / (2 * STAGE);
    // Measured, in tenths of a stage: longest split, then gather.
    let cost = |ks: usize| 20 * pairs.div_ceil(ks) + if ks > 1 { 23 + 8 * ks } else { 0 };
    let most = tune.ahead_max_splits().min(pairs).min(units / tiles);
    (1..=most).min_by_key(|&ks| cost(ks)).unwrap_or(1)
}

/// Picks how many 128-input halves a small-M stage streams.
fn pick_small_cs(k: usize, group: usize, mode: Mode, x_fits: bool, tune: Tune) -> usize {
    let want = tune.small_stream();
    if mode != Mode::Small || want == 0 || !k.is_multiple_of(STAGE) {
        return 0;
    }
    let cb = STAGE + 2 * STAGE / group;
    if !cb.is_multiple_of(8) {
        return 0;
    }
    if want >= 2 && x_fits && k.is_multiple_of(2 * STAGE) && (2 * cb).is_multiple_of(16) {
        2
    } else {
        1
    }
}

/// Picks split-K count for decode GEMV to fill GPU waves.
fn pick_mv_splits(n: usize, k: usize, group: usize, warps: usize, rn: usize, tune: Tune) -> usize {
    let chunks = k / (8 * group);
    if chunks <= 1 {
        return 1;
    }
    let forced = tune.mv_splits();
    if forced > 0 {
        return forced.min(chunks);
    }
    let wave = tune.mv_sk_wave_ctas();
    if wave == 0 {
        return 1;
    }
    let nblk = n.div_ceil(warps * rn);
    (wave / nblk).clamp(1, tune.mv_max_splits().min(chunks))
}

/// Row-stripping metadata for non-split-K tiled int8 group matmuls.
fn int8g_row_plan(k: &Int8G) -> Option<tessera_lower::RowPlan> {
    if k.ks != 1 || k.m == 0 {
        return None;
    }
    let part = k.ahead && k.max_part_ks > 1;
    let sm_n = k.warps * 16;
    let sm_mt = small_mt(k.m, k.sm_mt48, k.sm_mt128);
    let (bm, bn) = match k.mode {
        Mode::Tall => (TILE[0], TILE[1]),
        Mode::Small if matches!(sm_mt, 64 | 128) => (sm_mt, sm_n),
        Mode::Small | Mode::Mv => return None,
    };
    let min_rows = if part {
        512
    } else {
        k.units.div_ceil(k.n.div_ceil(bn).max(1)).max(1) * bm
    };
    Some(tessera_lower::RowPlan {
        rows: k.m,
        align: if k.m.is_multiple_of(bm) { bm } else { 1 },
        min_rows,
        row_reads: u16::from(!k.a8),
        packed_reads: u16::from(k.a8),
        packed_writes: 0,
        stream_reads: 0,
        stream_writes: if part { 2 } else { 0 },
    })
}

fn int8g_slice_rows(k: &Int8G, rows: usize) -> Option<(tessera_lower::KernelRef, Vec<usize>)> {
    let rp = int8g_row_plan(k)?;
    if rows < rp.min_rows {
        return None;
    }
    let sliced = if k.ahead && k.max_part_ks > 1 && rows < k.m {
        let tiles = rows.div_ceil(TILE[0]) * k.n.div_ceil(TILE[1]);
        let pairs = k.k / (2 * STAGE);
        let ks = (k.units / tiles).clamp(1, k.max_part_ks.min(pairs));
        Int8G {
            m: rows,
            ks,
            part_sk: ks > 1,
            discard: ks > 1,
            ..*k
        }
    } else {
        Int8G { m: rows, ..*k }
    };
    Some((tessera_lower::KernelRef::new(sliced), Vec::new()))
}

/// Output `f32` elements for `I8gA8Prep` (codes plus per-128-col scales).
fn prep_a8_len(m: usize, k: usize) -> usize {
    let k_pad = k.next_multiple_of(STAGE);
    m * (k_pad / 4) + m * (k_pad / STAGE)
}

fn prep_a8_row_plan(p: &I8gA8Prep) -> Option<tessera_lower::RowPlan> {
    (p.m > 0).then_some(tessera_lower::RowPlan {
        rows: p.m,
        align: 1,
        min_rows: 1,
        row_reads: 1,
        packed_reads: 0,
        packed_writes: 1,
        stream_reads: 0,
        stream_writes: 0,
    })
}

fn prep_a8_slice_rows(
    p: &I8gA8Prep,
    rows: usize,
) -> Option<(tessera_lower::KernelRef, Vec<usize>)> {
    (rows > 0).then(|| {
        (
            tessera_lower::KernelRef::new(I8gA8Prep { m: rows, ..*p }),
            vec![prep_a8_len(rows, p.k)],
        )
    })
}

/// Per-128-column dynamic int8 activation quantizer shared across sibling matmuls.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_int8_g_prep_a8",
    sizes = [self.m, self.k],
    work = self.m * self.k,
    guess = GUESS * 0.01,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, 0, 256),
    accepts = prep_a8_accepts,
    emits = f32_only,
    source = prep_a8_source(self),
    launches = prep_a8_launches,
    pdl,
    load = prep_a8_load,
    load_key = load_key((self.m, self.k, self.x_bf16)),
    shared,
    row_plan = prep_a8_row_plan(self),
    slice_rows = prep_a8_slice_rows(self, rows),
)]
struct I8gA8Prep {
    m: usize,
    k: usize,
    x_bf16: bool,
}

fn prep_a8_accepts(p: &I8gA8Prep, input: usize, form: &dyn Stored) -> bool {
    input == 0 && plain_bf16(form) == Some(p.x_bf16)
}

fn prep_a8_source(p: &I8gA8Prep) -> Source {
    let mut defs = Vec::new();
    if p.x_bf16 {
        defs.push(("X_BF16", 1));
    }
    cuda_source_with("tessera_i8g_a8_prep", defs)
}

fn prep_a8_launches(p: &I8gA8Prep, step: &Step) -> Vec<Launch> {
    let chunks = p.k.div_ceil(STAGE);
    vec![Launch {
        args: vec![step.read(0), step.out(), Arg::count(p.m), Arg::count(p.k)],
        shape: Shape::Grid {
            across: p.m.div_ceil(32),
            down: chunks,
            threads: 256,
        },
    }]
}

fn prep_a8_load(p: &I8gA8Prep, _: usize) -> Option<Load> {
    let x_w = if p.x_bf16 { 2 } else { 4 };
    let k_pad = p.k.next_multiple_of(STAGE);
    let chunks = k_pad / STAGE;
    Some(Load {
        threads: p.m.div_ceil(32) * chunks * 256,
        group: 256,
        trips: 1.0,
        trip: Ops {
            float: 64.0,
            loads: 2.0,
            fresh: 1.0,
            width: 16.0,
            ..Ops::default()
        },
        reads: vec![(p.m * p.k * x_w) as f64],
        written: (p.m * (k_pad + 4 * chunks)) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    for (name, group) in FORMS {
        let Some(site) = match_matmul(tree, at, name, group) else {
            continue;
        };
        let target = Target {
            rows: site.m as u64,
            chip: &tree.chip,
        };
        let tune = Tune::at(&tree.knobs, target);
        let mm_fits =
            site.k.is_multiple_of(group) && site.n.is_multiple_of(4) && stage_aligned(group);
        let [sm120, sm121] = ["sm_120", "sm_121"].map(|c| tree.chip.starts_with(c));
        let tiled = site.m >= tune.min_rows() && mm_fits;
        let a8_want = tune
            .a8()
            .unwrap_or(usize::from(tree.act_dtypes.dense == ActDtype::Int8));
        // Skip a8 on skinny-N (sm_121 default), shallow-K, bf16->f32 pin.
        let a8_min_n = tune.a8_min_n().unwrap_or(if sm121 { 257 } else { 0 });
        let skinny_n = tiled
            && site.n < a8_min_n
            && tune.a8_max_aspect() > 0
            && site.m >= tune.a8_max_aspect() * site.n;
        let shallow_k = site.k < tune.a8_min_k();
        let f32_out_pin = site.x_bf16 && !site.y_bf16;
        let a8_base = a8_want != 0
            && tiled
            && !shallow_k
            && !f32_out_pin
            && site.m >= tune.a8_min_rows()
            && matches!(group, 32 | 64);
        let prep_len = prep_a8_len(site.m, site.k);
        let fold_draft = if a8_base {
            hc_inject_i8g_fold(tree, site.x_t, at, (site.m, site.k, prep_len))
        } else {
            None
        };
        let a8 = a8_base && (!skinny_n || fold_draft.is_some());
        let ahead_fits = a8
            && group == 32
            && site.k.is_multiple_of(2 * STAGE)
            && (sm120 || sm121)
            && tune.a8_ahead() != 0;
        let tall_ctas = site.m.div_ceil(TILE[0]) * site.n.div_ceil(TILE[1]);
        let tall_enough = tune.tall_min_ctas() > 0 && tall_ctas >= tune.tall_min_ctas();
        let blocks = site.m.div_ceil(64) * site.n.div_ceil(64) * (site.k / (2 * STAGE));
        let sm128_ok =
            sm121 && !a8 && site.x_bf16 && group == 32 && site.k.is_multiple_of(2 * STAGE);
        let bf16_sm128 = sm128_ok
            && (65..=128).contains(&site.m)
            && tune.small_max_rows() >= 64
            && tune.small_stream() >= 2
            && site.n.div_ceil(tune.small_warps() * 16) >= tree.units;
        let small = match site.m {
            ..=64 => site.m <= tune.small_max_rows(),
            _ if bf16_sm128 => true,
            // Few blocks per SM finish sooner in small tiles.
            _ if ahead_fits => blocks <= tune.small_max_blocks() * tree.units,
            _ => site.m <= tune.small_max_rows() && !tall_enough,
        };
        // Exact compute takes Mv: the tiles round f32 x.
        let exact_x = !site.x_bf16 && !a8 && tree.compute_at(at) != Compute::Bf16;
        let mode = match tiled && !exact_x {
            true if small => Mode::Small,
            true => Mode::Tall,
            false => Mode::Mv,
        };
        let fits = match mode {
            Mode::Tall | Mode::Small => mm_fits,
            Mode::Mv => site.k.is_multiple_of(group) && (1..=8).contains(&site.m),
        };
        if !fits {
            return None;
        }
        let sm_mt128 = mode == Mode::Small && bf16_sm128;
        let sm_mt48 = mode == Mode::Small
            && (!a8 || (sm121 && site.n <= 512))
            && tune.small_mt48().unwrap_or(usize::from(sm120 || sm121)) != 0;
        let mt = small_mt(site.m, sm_mt48, sm_mt128);
        // Two halves of f16 x need registers and shared memory.
        let narrow_hi = sm121 && (65..=128).contains(&site.m) && site.n <= 512;
        let bf16_sm = !a8 && site.x_bf16 && sm121 && (mt <= 64 || sm_mt128);
        let x_fits =
            (a8 && !narrow_hi) || mt == 16 || bf16_sm || (mt < 64 && tune.small_blk() == 1);
        let sm_cs = pick_small_cs(site.k, group, mode, x_fits, tune);
        let narrow_n = tune.small_narrow_n().unwrap_or(match site.m {
            5..=8 if sm121 && sm_cs == 2 => 3072,
            ..=128 if sm121 => 512,
            ..=128 if sm120 => 640,
            _ => 0,
        });
        let warps = match mode {
            Mode::Small => {
                if narrow_n > 0 && site.n <= narrow_n {
                    2
                } else {
                    tune.small_warps()
                }
            }
            Mode::Tall | Mode::Mv => tune.warps(),
        };
        let base_rn = if group == 128 {
            tune.g128_rn().unwrap_or(tune.rn())
        } else {
            tune.rn()
        };
        let rn = if mode == Mode::Mv && tune.mv_wave_ctas() > 0 {
            (site.n / (warps * tune.mv_wave_ctas())).clamp(1, base_rn)
        } else {
            base_rn
        };
        let sm32_q8_tail = mt == 32 && group == 32 && !site.k.is_multiple_of(STAGE);
        let wide_a8 = a8 && mode == Mode::Small && (mt > 32 || sm32_q8_tail);
        // 64 rows of f32 x wait in registers.
        let wide_f32 = !a8 && !site.x_bf16 && mt == 64 && sm_cs == 1;
        let small_blk = if wide_a8 || wide_f32 || mt == 128 {
            tune.small_blk().min(2)
        } else {
            tune.small_blk()
        };
        let ahead = ahead_fits && mode == Mode::Tall;
        let ks = match mode {
            Mode::Small => pick_small_splits(
                [site.m, site.n, site.k],
                warps,
                sm_cs,
                mt,
                small_blk,
                tree.units,
                tune,
            ),
            Mode::Mv => pick_mv_splits(site.n, site.k, group, warps, rn, tune),
            Mode::Tall if ahead => pick_ahead_splits([site.m, site.n, site.k], tree.units, tune),
            Mode::Tall => 1,
        };
        let pipe_min = tune
            .pipe_min_rows()
            .unwrap_or(if sm120 || sm121 { 1 } else { 129 });
        let wide_pipe = mode != Mode::Tall || site.m >= pipe_min;
        let fast_pipe = ahead || (tune.fast_pipe() != 0 && wide_pipe);
        // The tiles load one or two stages ahead themselves.
        let prefetch = match tune.prefetch() {
            p if p > 0 && site.k > 2 * STAGE => p + 1 + usize::from(ahead),
            _ => 0,
        };
        let max_part_ks =
            if ahead && ks == 1 && fold_draft.is_some() && site.n <= 512 && site.m > 512 {
                let n_tiles = site.n.div_ceil(TILE[1]).max(1);
                let pairs = site.k / (2 * STAGE);
                (tree.units / (4 * n_tiles)).clamp(1, pairs.min(12))
            } else {
                0
            };
        let kernel = Int8G {
            m: site.m,
            n: site.n,
            k: site.k,
            group,
            io: [site.x_bf16, site.y_bf16],
            warps,
            rn,
            swizzle: tune.swizzle(),
            mode,
            fast_pipe,
            ks,
            small_blk,
            mm_blk: if mode == Mode::Tall
                && !ahead
                && !a8
                && fast_pipe
                && (tall_ctas > tree.units
                    || tree.knobs.at("cuda_int8_g", "mm_blk", &target).is_some())
            {
                tune.mm_blk()
            } else {
                1
            },
            sm_cs,
            sm_mt48,
            sm_mt128,
            part_sk: false,
            max_part_ks,
            prefetch,
            mv_stream: tune.mv_stream().unwrap_or(usize::from(sm121)) != 0,
            a8,
            ahead,
            early: tree.weighed(site.w_t),
            discard: mode != Mode::Mv && ks > 1 && ks <= tune.discard_max_splits(),
            units: tree.units,
            form: site.form,
        };
        let mut draft = if a8 {
            Draft::new(
                kernel,
                [Read::Draft(0), Read::Node(site.w_t)],
                site.m * site.n,
            )
        } else {
            Draft::new(kernel, [site.x_t, site.w_t], site.m * site.n)
        };
        if ks > 1 {
            let (tm, tn) = match mode {
                Mode::Small => (mt, warps * 16),
                Mode::Mv => (site.m, warps * rn),
                Mode::Tall => (TILE[0], TILE[1]),
            };
            let tiles = site.m.div_ceil(tm) * site.n.div_ceil(tn);
            // Matmul tiles keep their parts in whole tiles.
            let part = match mode {
                Mode::Small | Mode::Tall => tiles * tm * tn,
                Mode::Mv => site.m * site.n,
            };
            draft = draft.scratch(ks * part).counters(tiles);
        } else if max_part_ks > 1 {
            draft = draft.scratch(max_part_ks * site.m * site.n);
        }
        if a8 {
            let prep = I8gA8Prep {
                m: site.m,
                k: site.k,
                x_bf16: site.x_bf16,
            };
            let prep_draft = Draft::new(prep, [site.x_t], prep_len);
            if let Some(fold_draft) = fold_draft {
                if skinny_n {
                    return Some(vec![fold_draft, draft]);
                }
                return Some(vec![
                    prep_draft.choice(0),
                    draft.clone().choice(0),
                    fold_draft.choice(1),
                    draft.choice(1),
                ]);
            }
            return Some(vec![prep_draft, draft]);
        }
        return Some(vec![draft]);
    }
    None
}

cuda_rule!("cuda_int8_g", propose);
