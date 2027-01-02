//! Chunkwise WY prefill kernels and lowering rules for Householder delta.

use crate::delta_hh::site_load_key;
use tessera_cuda_delta::kit::{accepts_io, emits_io};
use tessera_device::{Backend, cuda_prefixed, flag_bf16, flag_bytes, form_bf16, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Compute, Draft, Extent, GUESS, Keeping, Kernel, Launch, Load, Needs, Ops, Platform, Read,
    Shape, Source, Step, T, Tree, load_key,
};

const WY_KERNEL: &str = include_str!("delta_hh_wy.cu");
const WY_LOCAL: &[(&str, &str)] = &[
    ("delta_hh_wy_sm70.cuh", include_str!("delta_hh_wy_sm70.cuh")),
    ("delta_hh_wy_prep.cuh", include_str!("delta_hh_wy_prep.cuh")),
    ("delta_hh_wy_fp32.cuh", include_str!("delta_hh_wy_fp32.cuh")),
    ("delta_hh_wy_v8.cuh", include_str!("delta_hh_wy_v8.cuh")),
    ("delta_hh_wy_v32.cuh", include_str!("delta_hh_wy_v32.cuh")),
    ("delta_hh_wy_blk.cuh", include_str!("delta_hh_wy_blk.cuh")),
    ("delta_hh_wy_bf16.cuh", include_str!("delta_hh_wy_bf16.cuh")),
    (
        "delta_hh_wy_bf16_v32.cuh",
        include_str!("delta_hh_wy_bf16_v32.cuh"),
    ),
];
const WY_BASE_THREADS: usize = 256;
const WY_SPLIT_THREADS: usize = 384;
const WY_FUSED_THREADS: usize = 512;
const WY_FUSED_TILE: usize = 32;
const WY_SCAN_SMEM: usize = 1_024;
const WY_PREP_SMEM: usize = 23_680;
const WY_REC_SMEM_V8: usize = 47_104;
const WY_REC_SMEM_V16: usize = 47_104;
const WY_FUSED_SMEM: usize = 68_736;
const WY_BF16_V32_SMEM: usize = 98_304;
const WY_BF16_TILE: usize = 16;
const WY_BF16_SMEM: usize = 47_104;
const WY_BF16_PREP_WORDS: usize = 4_256;
const WY_BF16_L2_INT_BYTES: usize = 15 * 1024 * 1024;
const WY_BF16_L2_DISC_BYTES: usize = 24 * 1024 * 1024;
const WY_FUSED_L2_BYTES: usize = 24 * 1024 * 1024;
const WY_DESC_WORDS: usize = 28;
const WY_PREP_WORDS: usize = 2_884;
const WY_MAX_TOKS: usize = 24;
// Guard u32 scan stride (+32) and 0xFFFFFFFF row sentinel.
const WY_MAX_ROWS: usize = (u32::MAX as usize) - 32;
// Guard u32 tile column arithmetic (v_base + 16).
const WY_MAX_WIDTH: usize = (u32::MAX as usize) - 16;
const WY_MAX_FUSED_WIDTH: usize = (u32::MAX as usize) - WY_FUSED_TILE;
pub(crate) const WY_MAX_GRID_X: usize = (1 << 31) - 1;
const WY_MAX_GRID_Y: usize = 65_535;

tessera_device::device_module!(wy_source = Cuda("delta_hh_wy.cu", WY_KERNEL, WY_LOCAL));

tessera_lower::knob_table! {
    kernel "cuda_delta_hh_wy" as WyTune;
    enabled = 1, knob 0..=1;
    min_rows = 256, knob 17..=65536;
    // Round to nearest schedule. Only v16 splits Q.
    wy_threads = WY_BASE_THREADS, knob 256..=384;
    groups = 2, knob 1..=4;
    // 0 = auto, 1 = 8-column tile, 2 = 16-column tile.
    rec_v_tile = 0, knob 0..=2;
    // 0=auto, 1=off, 2=FP32, 3=BF16 V16, 4=BF16 V32.
    fused = 0, knob 0..=4;
}

fn wy_src(
    groups: usize,
    threads: usize,
    state_fmt: u8,
    bf_all: bool,
    entry: &'static str,
) -> Source {
    let mut defs = vec![("CDH_WY_GROUPS", groups), ("WY_THREADS", threads)];
    if state_fmt != 0 {
        defs.push(("CDH_WY_STATE_FMT", usize::from(state_fmt)));
    }
    if bf_all {
        defs.push(("CDH_WY_BF_ALL", 1));
    }
    Source::cuda(cuda_prefixed(wy_source(), defs), entry)
}

fn wy_needs(smem: usize, threads: usize, sm70: bool) -> Needs {
    Needs {
        bf16_tile: !sm70,
        fp16_tile: sm70,
        ..needs(Backend::Cuda, smem, threads)
    }
}

fn wy_fused_needs(smem: usize) -> Needs {
    Needs {
        dynamic_shared: smem,
        bf16_tile: true,
        ..needs(Backend::Cuda, 0, WY_FUSED_THREADS)
    }
}

fn wy_store(site: &tessera_sites::Delta, io_flags: u8) -> usize {
    1usize | (usize::from(io_flags) << 1) | (site.householder << 8)
}

fn wy_scan_work(k: &CudaDeltaHhWyScan) -> f64 {
    (k.rows.most() as f64) * (k.seqs as f64)
}

fn wy_prep_work(k: &CudaDeltaHhWyPrep) -> f64 {
    (k.max_chunks as f64) * (k.site.heads as f64) * (k.site.key_width as f64) * 128.0
}

fn wy_rec_work(d: &tessera_sites::Delta) -> f64 {
    (d.rows.most() as f64)
        * (d.heads as f64)
        * (d.width as f64)
        * (d.key_width as f64)
        * (d.householder as f64)
        * 2.0
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_delta_hh_wy_scan",
    sizes = [self.seqs, self.rows.most()],
    work = wy_scan_work(self),
    guess = GUESS * 0.05,
    accepts = wy_scan_accepts,
    emits = wy_f32_emits,
    needs = wy_needs(WY_SCAN_SMEM, WY_BASE_THREADS, self.sm70),
    order = Order::PerConfig,
    source = wy_src(self.groups, WY_BASE_THREADS, 0, false, "cuda_delta_hh_wy_scan_v2"),
    launches = wy_scan_launches,
    load = wy_scan_load,
    load_key = load_key((self.seqs, self.rows, self.max_toks, self.max_chunks, self.groups)),
    pdl,
    shared,
)]
struct CudaDeltaHhWyScan {
    seqs: usize,
    rows: Extent,
    max_toks: usize,
    max_chunks: usize,
    groups: usize,
    sm70: bool,
}

fn wy_scan_accepts(_: &CudaDeltaHhWyScan, input: usize, form: &dyn Stored) -> bool {
    input <= 1 && form.name() == "u32"
}

fn wy_f32_emits<K>(_: &K, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn wy_scan_load(k: &CudaDeltaHhWyScan, _: usize) -> Option<Load> {
    let rows = k.rows.most().max(1);
    let chunks = rows.div_ceil(k.max_toks.max(1)).clamp(1, k.max_chunks);
    let seq_passes = k.seqs.div_ceil(8).max(1);
    let words = 4 + ((k.seqs + 3) & !3) + chunks * WY_DESC_WORDS;
    let idx_bytes = (rows * 4) as f64;
    Some(Load {
        threads: WY_BASE_THREADS,
        group: WY_BASE_THREADS,
        trips: (seq_passes * chunks) as f64,
        trip: Ops {
            int: 8.0,
            loads: 2.0,
            stores: 1.0,
            width: 4.0,
            held: 32.0,
            ..Ops::default()
        },
        reads: vec![idx_bytes, idx_bytes],
        written: (words * 4) as f64,
        flight: 16.0,
        group_bytes: WY_SCAN_SMEM as f64,
    })
}

fn wy_scan_launches(k: &CudaDeltaHhWyScan, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::count(k.seqs),
        Arg::size(Keeping::Stores.rows(k.rows)),
        Arg::count(k.max_toks),
        Arg::count(k.max_chunks),
    ];
    vec![Launch {
        args,
        shape: Shape::grid((1, 1), WY_BASE_THREADS),
    }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_delta_hh_wy_prep",
    sizes = [self.max_chunks, self.site.heads, self.site.householder],
    work = wy_prep_work(self),
    guess = GUESS * 0.1,
    accepts = wy_prep_accepts,
    emits = wy_f32_emits,
    needs = wy_needs(WY_PREP_SMEM, self.threads, self.sm70),
    order = Order::PerConfig,
    source = wy_src(self.groups, self.threads, 0, false, if self.threads == WY_SPLIT_THREADS { "cuda_delta_hh_wy_prep_t384" } else { "cuda_delta_hh_wy_prep" }),
    launches = wy_prep_launches,
    load = wy_prep_load,
    load_key = load_key((
        1u8,
        self.site.seqs,
        self.site.rows,
        self.site.heads,
        self.site.kv_heads,
        self.site.key_width,
        self.site.householder,
        self.io_flags,
        self.groups,
        self.threads,
        self.max_chunks,
    )),
    pdl,
)]
struct CudaDeltaHhWyPrep {
    site: tessera_sites::Delta,
    max_chunks: usize,
    groups: usize,
    threads: usize,
    io_flags: u8,
    sm70: bool,
}

fn wy_prep_accepts(k: &CudaDeltaHhWyPrep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=3 => {
            let bit = [0u8, 1, 3, 4][input];
            form_bf16(form) == Some(flag_bf16(k.io_flags, bit))
        }
        4 => form.name() == "f32",
        _ => false,
    }
}

fn wy_prep_load(k: &CudaDeltaHhWyPrep, _: usize) -> Option<Load> {
    let d = &k.site;
    let rows = d.rows.most().max(1);
    let max_toks = (64 / d.householder).clamp(1, WY_MAX_TOKS);
    let chunks = rows.div_ceil(max_toks).clamp(1, k.max_chunks);
    let steps = max_toks * d.householder;
    let q_blocks = max_toks.div_ceil(16);
    let k_blocks = steps.div_ceil(16);
    let mma_blocks = k_blocks * (k_blocks + 1) / 2 + q_blocks * k_blocks;
    let q_bytes = flag_bytes(k.io_flags, 0, rows * d.kv_heads * d.key_width);
    let k_bytes = flag_bytes(
        k.io_flags,
        1,
        rows * d.kv_heads * d.householder * d.key_width,
    );
    let g_bytes = flag_bytes(k.io_flags, 3, rows * d.heads);
    let b_bytes = flag_bytes(k.io_flags, 4, rows * d.heads * d.householder);
    let scan_bytes = ((4 + ((d.seqs + 3) & !3) + chunks * WY_DESC_WORDS) * 4) as f64;
    let prep_bytes = (chunks * d.heads * WY_PREP_WORDS * 4) as f64;
    let cta_load_bytes = flag_bytes(k.io_flags, 0, max_toks * d.key_width)
        + flag_bytes(k.io_flags, 1, steps * d.key_width)
        + flag_bytes(k.io_flags, 3, max_toks)
        + flag_bytes(k.io_flags, 4, steps)
        + (WY_DESC_WORDS * 4) as f64;
    Some(Load {
        threads: chunks * d.heads * k.threads,
        group: k.threads,
        trips: 1.0,
        trip: Ops {
            float: (steps * steps * 4) as f64 / k.threads as f64 + 32.0,
            int: 48.0,
            special: (max_toks * max_toks / 2) as f64 / k.threads as f64,
            loads: cta_load_bytes / (k.threads as f64 * 16.0),
            stores: (WY_PREP_WORDS * 4) as f64 / (k.threads as f64 * 16.0),
            width: 16.0,
            bf16_flops: (mma_blocks * 2 * d.key_width * WY_BASE_THREADS) as f64 / k.threads as f64,
            shared: (mma_blocks * 16 * WY_BASE_THREADS) as f64 / k.threads as f64,
            held: 64.0,
            ..Ops::default()
        },
        reads: vec![q_bytes, k_bytes, g_bytes, b_bytes, scan_bytes],
        written: prep_bytes,
        flight: 64.0,
        group_bytes: WY_PREP_SMEM as f64,
    })
}

fn wy_prep_launches(k: &CudaDeltaHhWyPrep, step: &Step) -> Vec<Launch> {
    let d = &k.site;
    let mut args: Vec<_> = (0..5).map(|i| step.read(i)).collect();
    args.extend([
        step.out(),
        Arg::value(&d.scale),
        Arg::count(d.seqs),
        Arg::count(d.heads),
        Arg::count(d.kv_heads),
        Arg::count(wy_store(d, k.io_flags)),
    ]);
    vec![Launch {
        args,
        shape: Shape::grid((k.max_chunks, d.heads), k.threads),
    }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_delta_hh_wy",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = wy_rec_work(&self.site),
    guess = GUESS * 0.1,
    accepts = wy_rec_accepts,
    emits = wy_rec_emits,
    needs = wy_needs(if self.v_tile == 8 { WY_REC_SMEM_V8 } else { WY_REC_SMEM_V16 }, self.threads, self.sm70),
    order = Order::PerConfig,
    source = wy_src(self.groups, self.threads, self.state_fmt, false, wy_rec_entry(self)),
    launches = wy_rec_launches,
    load = wy_rec_load,
    load_key = site_load_key(if self.v_tile == 8 { 2 } else { 3 }, &self.site, Keeping::Stores, self.io_flags, (self.groups, self.threads, self.state_fmt)),
    pdl,
)]
struct CudaDeltaHhWyRec {
    site: tessera_sites::Delta,
    v_tile: usize,
    groups: usize,
    threads: usize,
    io_flags: u8,
    state_fmt: u8,
    sm70: bool,
}

fn wy_rec_entry(k: &CudaDeltaHhWyRec) -> &'static str {
    match (k.v_tile, k.threads) {
        (8, _) => "cuda_delta_hh_wy_v8_v2",
        (_, WY_SPLIT_THREADS) => "cuda_delta_hh_wy_v16_t384_v2",
        _ => "cuda_delta_hh_wy_v16_v2",
    }
}

fn wy_rec_accepts(k: &CudaDeltaHhWyRec, input: usize, form: &dyn Stored) -> bool {
    match input {
        9 => crate::accepts_state(k.state_fmt, form),
        0..=8 => accepts_io(k.io_flags, input, form),
        _ => false,
    }
}

fn wy_rec_emits(k: &CudaDeltaHhWyRec, form: &dyn Stored) -> bool {
    emits_io(k.io_flags, form)
}

fn wy_rec_load(k: &CudaDeltaHhWyRec, _: usize) -> Option<Load> {
    let (smem, held) = match (k.v_tile, k.threads) {
        (8, _) => (WY_REC_SMEM_V8, 99.0),
        (_, WY_SPLIT_THREADS) => (WY_REC_SMEM_V16, 122.0),
        _ => (WY_REC_SMEM_V16, 104.0),
    };
    wy_stage_load(
        &k.site,
        k.io_flags,
        k.state_fmt,
        [k.v_tile, k.threads, smem],
        held,
        false,
    )
}

fn wy_stage_load(
    d: &tessera_sites::Delta,
    io_flags: u8,
    state_fmt: u8,
    [v_tile, threads, smem]: [usize; 3],
    held: f64,
    fused: bool,
) -> Option<Load> {
    let rows = d.rows.most().max(1);
    let active = d.seqs.min(rows);
    let max_toks = (64 / d.householder).clamp(1, WY_MAX_TOKS);
    let chunks = rows.div_ceil(max_toks).max(1);
    let steps = max_toks * d.householder;
    let tiles = d.width.div_ceil(v_tile).max(1);
    let q_bytes = flag_bytes(io_flags, 0, rows * d.kv_heads * d.key_width);
    let k_bytes = flag_bytes(io_flags, 1, rows * d.kv_heads * d.householder * d.key_width);
    let v_bytes = flag_bytes(io_flags, 2, rows * d.heads * d.householder * d.width);
    let g_bytes = flag_bytes(io_flags, 3, rows * d.heads);
    let b_bytes = flag_bytes(io_flags, 4, rows * d.heads * d.householder);
    let state_bytes =
        (active * d.heads * d.key_width * d.width * if state_fmt == 0 { 4 } else { 2 }) as f64;
    let scan_bytes = ((4 + ((d.seqs + 3) & !3) + chunks * WY_DESC_WORDS) * 4) as f64;
    let o_bytes = flag_bytes(io_flags, 5, rows * d.heads * d.width);
    let mut tile_load_bytes = (WY_DESC_WORDS * 4) as f64
        + flag_bytes(io_flags, 0, max_toks * d.key_width)
        + flag_bytes(io_flags, 1, steps * d.key_width)
        + flag_bytes(io_flags, 2, steps * v_tile);
    let mut reads = vec![
        q_bytes,
        k_bytes,
        v_bytes,
        g_bytes,
        b_bytes,
        state_bytes,
        scan_bytes,
    ];
    let (v, dk, l, t) = (
        v_tile as f64,
        d.key_width as f64,
        steps as f64,
        max_toks as f64,
    );
    let mut bf16_cta = (12.0 * l * dk + 6.0 * t * dk) * v;
    let mut f32_cta = (2.0 * l * l + 2.0 * t * l) * v;
    let mut special = 0.0;
    if fused {
        tile_load_bytes += flag_bytes(io_flags, 3, max_toks) + flag_bytes(io_flags, 4, steps);
        let q_blocks = max_toks.div_ceil(16);
        let k_blocks = steps.div_ceil(16);
        bf16_cta += (k_blocks * (k_blocks + 1) / 2 + q_blocks * k_blocks) as f64 * 2.0 * dk * 256.0;
        f32_cta += (steps * steps * 4) as f64;
        special = (max_toks * max_toks / 2) as f64 / threads as f64;
    } else {
        tile_load_bytes += (WY_PREP_WORDS * 4) as f64;
        reads.push((chunks * d.heads * WY_PREP_WORDS * 4) as f64);
        f32_cta += ((d.key_width + 3 * steps + max_toks) * v_tile * 4) as f64;
    }
    Some(Load {
        threads: active * d.heads * tiles * threads,
        group: threads,
        trips: (chunks as f64 / active as f64).max(1.0),
        trip: Ops {
            float: f32_cta / threads as f64,
            int: if fused { 64.0 } else { 48.0 },
            special,
            loads: tile_load_bytes / (threads as f64 * 16.0),
            stores: flag_bytes(io_flags, 5, max_toks * v_tile) / (threads as f64 * 16.0),
            width: 16.0,
            bf16_flops: bf16_cta / threads as f64,
            shared: ((steps * d.key_width / 2 + steps * v_tile * 4 + d.key_width * v_tile * 2)
                as f64)
                / threads as f64,
            held,
            ..Ops::default()
        },
        reads,
        written: o_bytes + state_bytes,
        flight: 64.0,
        group_bytes: smem as f64,
    })
}

fn wy_stage_launches(
    d: &tessera_sites::Delta,
    step: &Step,
    io_flags: u8,
    v_tile: usize,
    threads: usize,
    has_preps: bool,
) -> Vec<Launch> {
    let mut args: Vec<_> = (0..7).map(|i| step.read(i)).collect();
    args.push(step.read(if has_preps { 9 } else { 8 }));
    args.push(step.read(7));
    if has_preps {
        args.push(step.read(8));
    }
    args.extend([
        step.out(),
        Keeping::Stores.keep(step),
        Arg::value(&d.scale),
        Arg::count(d.seqs),
        Arg::count(d.heads),
        Arg::count(d.kv_heads),
        Arg::count(d.width),
        Arg::size(Keeping::Stores.rows(d.rows)),
        Arg::count(wy_store(d, io_flags)),
    ]);
    vec![Launch {
        args,
        shape: Shape::grid((d.width.div_ceil(v_tile), d.seqs * d.heads), threads),
    }]
}

fn wy_rec_launches(k: &CudaDeltaHhWyRec, step: &Step) -> Vec<Launch> {
    wy_stage_launches(&k.site, step, k.io_flags, k.v_tile, k.threads, true)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_delta_hh_wy",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = wy_rec_work(&self.site),
    guess = GUESS * 0.1,
    accepts = wy_fused_accepts,
    emits = wy_fused_emits,
    needs = wy_fused_needs(if self.bf16_tc { WY_BF16_V32_SMEM } else { WY_FUSED_SMEM }),
    order = Order::PerConfig,
    source = wy_src(
        1,
        WY_BASE_THREADS,
        self.state_fmt,
        self.bf16_tc && self.io_flags == 63,
        if self.bf16_tc {
            "cuda_delta_hh_wy_bf16_v32"
        } else {
            "cuda_delta_hh_wy_fused_v32"
        },
    ),
    launches = wy_fused_launches,
    load = wy_fused_load,
    load_key = site_load_key(
        if self.bf16_tc { 6 } else { 4 },
        &self.site,
        Keeping::Stores,
        self.io_flags,
        (WY_FUSED_THREADS, self.state_fmt),
    ),
    pdl,
)]
struct CudaDeltaHhWyFused {
    site: tessera_sites::Delta,
    io_flags: u8,
    state_fmt: u8,
    bf16_tc: bool,
}

fn wy_fused_accepts(k: &CudaDeltaHhWyFused, input: usize, form: &dyn Stored) -> bool {
    match input {
        8 => crate::accepts_state(k.state_fmt, form),
        0..=7 => accepts_io(k.io_flags, input, form),
        _ => false,
    }
}

fn wy_fused_emits(k: &CudaDeltaHhWyFused, form: &dyn Stored) -> bool {
    emits_io(k.io_flags, form)
}

fn wy_fused_load(k: &CudaDeltaHhWyFused, _: usize) -> Option<Load> {
    let smem = if k.bf16_tc {
        WY_BF16_V32_SMEM
    } else {
        WY_FUSED_SMEM
    };
    wy_stage_load(
        &k.site,
        k.io_flags,
        k.state_fmt,
        [WY_FUSED_TILE, WY_FUSED_THREADS, smem],
        120.0,
        true,
    )
}

fn wy_fused_launches(k: &CudaDeltaHhWyFused, step: &Step) -> Vec<Launch> {
    wy_stage_launches(
        &k.site,
        step,
        k.io_flags,
        WY_FUSED_TILE,
        WY_FUSED_THREADS,
        false,
    )
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_delta_hh_wy",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = wy_rec_work(&self.site),
    guess = GUESS * 0.1,
    accepts = wy_bf16_accepts,
    emits = wy_bf16_emits,
    needs = wy_needs(WY_BF16_SMEM, WY_BASE_THREADS, false),
    order = Order::PerConfig,
    source = wy_src(self.groups, WY_BASE_THREADS, self.state_fmt, false, "cuda_delta_hh_wy_bf16_v16"),
    launches = wy_bf16_launches,
    load = wy_bf16_load,
    load_key = site_load_key(
        5,
        &self.site,
        Keeping::Stores,
        self.io_flags,
        (self.groups, self.win_chunks, self.max_chunks, self.state_fmt),
    ),
    pdl,
)]
struct CudaDeltaHhWyBf16 {
    site: tessera_sites::Delta,
    io_flags: u8,
    state_fmt: u8,
    groups: usize,
    win_chunks: usize,
    max_chunks: usize,
}

fn wy_bf16_accepts(k: &CudaDeltaHhWyBf16, input: usize, form: &dyn Stored) -> bool {
    match input {
        8 => crate::accepts_state(k.state_fmt, form),
        0..=7 => accepts_io(k.io_flags, input, form),
        _ => false,
    }
}

fn wy_bf16_emits(k: &CudaDeltaHhWyBf16, form: &dyn Stored) -> bool {
    emits_io(k.io_flags, form)
}

fn wy_bf16_load(k: &CudaDeltaHhWyBf16, _: usize) -> Option<Load> {
    wy_stage_load(
        &k.site,
        k.io_flags,
        k.state_fmt,
        [WY_BF16_TILE, WY_BASE_THREADS, WY_BF16_SMEM],
        116.0,
        true,
    )
}

fn wy_bf16_launches(k: &CudaDeltaHhWyBf16, step: &Step) -> Vec<Launch> {
    let d = &k.site;
    let mut base: Vec<_> = (0..7).map(|i| step.read(i)).collect();
    base.extend([
        step.read(8),
        step.read(7),
        step.out(),
        Keeping::Stores.keep(step),
        step.out_at(1),
        Arg::value(&d.scale),
        Arg::count(d.seqs),
        Arg::count(d.heads),
        Arg::count(d.kv_heads),
        Arg::count(d.width),
        Arg::size(Keeping::Stores.rows(d.rows)),
        Arg::count(wy_store(d, k.io_flags)),
    ]);
    let v_tiles = d.width.div_ceil(WY_BF16_TILE);
    let mut out = Vec::new();
    let mut c_begin = 0usize;
    while c_begin < k.max_chunks {
        let c_end = (c_begin + k.win_chunks).min(k.max_chunks);
        let flags = (k.win_chunks << 3)
            | (usize::from(c_begin == 0) << 1)
            | (usize::from(c_end == k.max_chunks) << 2);
        let mut p_args = base.clone();
        p_args.extend([Arg::count(c_begin), Arg::count(c_end), Arg::count(flags)]);
        out.push(Launch {
            args: p_args,
            shape: Shape::grid((c_end - c_begin, d.heads), WY_BASE_THREADS),
        });
        let mut r_args = base.clone();
        r_args.extend([
            Arg::count(c_begin),
            Arg::count(c_end),
            Arg::count(flags | 1),
        ]);
        out.push(Launch {
            args: r_args,
            shape: Shape::grid((v_tiles, d.seqs * d.heads), WY_BASE_THREADS),
        });
        c_begin = c_end;
    }
    out
}

fn wy_bf16_window(
    site: &tessera_sites::Delta,
    io_flags: u8,
    max_chunks: usize,
    chip: &str,
) -> usize {
    let max_toks = (64 / site.householder).clamp(1, WY_MAX_TOKS);
    let steps = max_toks * site.householder;
    let qk = flag_bytes(io_flags, 0, max_toks * site.kv_heads * site.key_width)
        + flag_bytes(io_flags, 1, steps * site.kv_heads * site.key_width);
    let prep = (site.heads * WY_BF16_PREP_WORDS * 4) as f64;
    let target = if Platform::preset("cuda", chip).is_some_and(|p| p.integrated) {
        WY_BF16_L2_INT_BYTES
    } else {
        WY_BF16_L2_DISC_BYTES
    } as f64;
    let raw = (target / (qk + prep).max(1.0)) as usize;
    let aligned = if raw >= 4 { raw & !3 } else { raw.max(1) };
    aligned.min(max_chunks).max(1)
}

fn wy_auto_v8(site: &tessera_sites::Delta, chip: &str) -> bool {
    if chip == "sm_70" {
        let tiles = site.width.div_ceil(16);
        return site.width.div_ceil(8) > tiles
            && Platform::preset("cuda", chip).is_some_and(|p| {
                site.seqs.saturating_mul(site.heads).saturating_mul(tiles) < p.units
            });
    }
    if chip != "sm_120" {
        return site.seqs == 1 && site.heads <= 16;
    }
    // Tree carries the chip name, not the live SM count.
    let tiles = site.width.div_ceil(16);
    site.width.div_ceil(8) > tiles
        && Platform::preset("cuda", chip)
            .is_some_and(|p| site.heads.saturating_mul(tiles) < p.units)
}

fn wy_auto_fused(site: &tessera_sites::Delta, io_flags: u8, chip: &str) -> bool {
    let Some(p) = Platform::preset("cuda", chip) else {
        return false;
    };
    if p.limits.dynamic_group_bytes < WY_FUSED_SMEM || (!p.integrated && p.bandwidth > 600e9) {
        return false;
    }
    let v_tiles = site.width.div_ceil(WY_FUSED_TILE);
    if v_tiles > 2 || site.seqs.saturating_mul(site.heads).saturating_mul(v_tiles) < p.units {
        return false;
    }
    let rows = site.rows.most();
    let max_toks = (64 / site.householder).clamp(1, WY_MAX_TOKS);
    let chunks = rows.div_ceil(max_toks);
    let q_bytes = flag_bytes(io_flags, 0, rows * site.kv_heads * site.key_width);
    let k_bytes = flag_bytes(
        io_flags,
        1,
        rows * site.kv_heads * site.householder * site.key_width,
    );
    let prep_bytes = (chunks * site.heads * WY_PREP_WORDS * 4) as f64;
    (q_bytes + k_bytes + prep_bytes) > WY_FUSED_L2_BYTES as f64
}

fn wy_use_fused(
    site: &tessera_sites::Delta,
    io_flags: u8,
    wy: WyTune,
    chip: &str,
    sm70: bool,
) -> Option<bool> {
    if sm70 || site.width > WY_MAX_FUSED_WIDTH {
        return None;
    }
    let (want, bf16_tc) = match wy.fused() {
        2 => (true, false),
        4 => (true, true),
        1 | 3 => (false, false),
        _ => (
            wy.rec_v_tile() == 0
                && wy.wy_threads() <= (WY_BASE_THREADS + WY_SPLIT_THREADS) / 2
                && wy_auto_fused(site, io_flags, chip),
            false,
        ),
    };
    let need_smem = if bf16_tc {
        WY_BF16_V32_SMEM
    } else {
        WY_FUSED_SMEM
    };
    (want
        && Platform::preset("cuda", chip).is_none_or(|p| p.limits.dynamic_group_bytes >= need_smem))
    .then_some(bf16_tc)
}

pub(crate) fn propose_wy(
    tree: &Tree,
    at: T,
    site: tessera_sites::Delta,
    io_flags: u8,
    reads: &[Read],
    plan: tessera_lower::module::Target<'_>,
) -> Option<Vec<Draft>> {
    let wy = WyTune::at(&tree.knobs, plan);
    let rows = site.rows.most();
    if rows < wy.min_rows()
        || wy.enabled() == 0
        || site.householder > 16
        || !site.heads.is_multiple_of(site.kv_heads)
        || tree.compute_at(at) != Compute::Bf16
        || !tessera_device::sm_arch(&tree.chip).is_some_and(|v| v == 70 || v >= 80)
    {
        return None;
    }
    wy_drafts(
        site,
        io_flags,
        crate::state_fmt(tree, site.state),
        reads.to_vec(),
        wy,
        &tree.chip,
    )
}

fn wy_drafts(
    site: tessera_sites::Delta,
    io_flags: u8,
    state_fmt: u8,
    reads: Vec<Read>,
    wy: WyTune,
    chip: &str,
) -> Option<Vec<Draft>> {
    let rows = site.rows.most();
    if rows == 0
        || rows > WY_MAX_ROWS
        || site.seqs == 0
        || site.heads == 0
        || site.heads > WY_MAX_GRID_Y
        || site.width == 0
        || site.width > WY_MAX_WIDTH
        || site.seqs.checked_mul(site.heads)? > WY_MAX_GRID_Y
    {
        return None;
    }
    let sm70 = tessera_device::sm_arch(chip) == Some(70);
    let max_toks = (64 / site.householder).min(WY_MAX_TOKS);
    let max_chunks = rows
        .div_ceil(max_toks)
        .saturating_add(site.seqs.saturating_mul(2))
        .saturating_add(16)
        .min(rows);
    if max_chunks > WY_MAX_GRID_X {
        return None;
    }
    let out_elems = rows.checked_mul(site.heads)?.checked_mul(site.width)?;
    let _ = out_elems.checked_mul(site.householder)?.checked_mul(4)?;
    let _ = rows
        .checked_mul(site.kv_heads)?
        .checked_mul(site.householder)?
        .checked_mul(site.key_width)?
        .checked_mul(4)?;
    let _ = site
        .seqs
        .checked_mul(site.heads)?
        .checked_mul(site.key_width)?
        .checked_mul(site.width)?
        .checked_mul(4)?;
    let head_pad = site.seqs.checked_add(3)? & !3;
    let scan_words = 4usize
        .checked_add(head_pad)?
        .checked_add(max_chunks.checked_mul(WY_DESC_WORDS)?)?;
    let _ = scan_words.checked_mul(4)?;

    if wy.fused() == 3 && !sm70 {
        let tiles = site.width.div_ceil(WY_BF16_TILE);
        let win_chunks = wy_bf16_window(&site, io_flags, max_chunks, chip);
        if tiles > WY_MAX_GRID_X || win_chunks > (u32::MAX >> 3) as usize {
            return None;
        }
        let groups = wy.groups().min(2);
        let _ = win_chunks
            .checked_mul(site.heads)?
            .checked_mul(WY_BASE_THREADS)?;
        let _ = site
            .seqs
            .checked_mul(site.heads)?
            .checked_mul(tiles)?
            .checked_mul(WY_BASE_THREADS)?;
        let prep_words = win_chunks
            .checked_mul(site.heads)?
            .checked_mul(WY_BF16_PREP_WORDS)?;
        let cur_words = site
            .seqs
            .checked_mul(site.heads)?
            .checked_mul(tiles)?
            .checked_mul(4)?;
        let scratch_words = prep_words.checked_add(cur_words)?;
        let _ = scratch_words.checked_mul(4)?;
        let scan = CudaDeltaHhWyScan {
            seqs: site.seqs,
            rows: site.rows,
            max_toks,
            max_chunks,
            groups,
            sm70,
        };
        let bf16 = CudaDeltaHhWyBf16 {
            site,
            io_flags,
            state_fmt,
            groups,
            win_chunks,
            max_chunks,
        };
        let d0 = Draft::new(scan, vec![reads[5], reads[6]], scan_words);
        let mut rec_reads = reads;
        let kept = rec_reads.pop()?;
        rec_reads.extend([Read::Draft(0), kept]);
        return Some(vec![
            d0,
            Draft::new(bf16, rec_reads, out_elems).scratch(scratch_words),
        ]);
    }

    if let Some(bf16_tc) = wy_use_fused(&site, io_flags, wy, chip, sm70) {
        let tiles = site.width.div_ceil(WY_FUSED_TILE);
        if tiles > WY_MAX_GRID_X {
            return None;
        }
        let _ = site
            .seqs
            .checked_mul(site.heads)?
            .checked_mul(tiles)?
            .checked_mul(WY_FUSED_THREADS)?;
        let scan = CudaDeltaHhWyScan {
            seqs: site.seqs,
            rows: site.rows,
            max_toks,
            max_chunks,
            groups: 1,
            sm70,
        };
        let fused = CudaDeltaHhWyFused {
            site,
            io_flags,
            state_fmt,
            bf16_tc,
        };
        let d0 = Draft::new(scan, vec![reads[5], reads[6]], scan_words);
        let mut rec_reads = reads;
        let kept = rec_reads.pop()?;
        rec_reads.extend([Read::Draft(0), kept]);
        return Some(vec![d0, Draft::new(fused, rec_reads, out_elems)]);
    }

    let v_tile = match wy.rec_v_tile() {
        0 if wy_auto_v8(&site, chip) => 8,
        1 => 8,
        _ => 16,
    };
    let split = v_tile == 16 && wy.wy_threads() > (WY_BASE_THREADS + WY_SPLIT_THREADS) / 2;
    let threads = if split {
        WY_SPLIT_THREADS
    } else {
        WY_BASE_THREADS
    };
    let groups = wy.groups().min(if split { 1 } else { 2 });
    let tiles = site.width.div_ceil(v_tile);
    if tiles > WY_MAX_GRID_X {
        return None;
    }
    let _ = max_chunks.checked_mul(site.heads)?.checked_mul(threads)?;
    let _ = site
        .seqs
        .checked_mul(site.heads)?
        .checked_mul(tiles)?
        .checked_mul(threads)?;
    let prep_words = max_chunks
        .checked_mul(site.heads)?
        .checked_mul(WY_PREP_WORDS)?;
    let _ = prep_words.checked_mul(4)?;
    let scan = CudaDeltaHhWyScan {
        seqs: site.seqs,
        rows: site.rows,
        max_toks,
        max_chunks,
        groups,
        sm70,
    };
    let prep = CudaDeltaHhWyPrep {
        site,
        max_chunks,
        groups,
        threads,
        io_flags,
        sm70,
    };
    let rec = CudaDeltaHhWyRec {
        site,
        v_tile,
        groups,
        threads,
        io_flags,
        state_fmt,
        sm70,
    };
    let d0 = Draft::new(scan, vec![reads[5], reads[6]], scan_words);
    let d1 = Draft::new(
        prep,
        vec![reads[0], reads[1], reads[3], reads[4], Read::Draft(0)],
        prep_words,
    );
    let mut rec_reads = reads;
    let kept = rec_reads.pop()?;
    rec_reads.extend([Read::Draft(0), Read::Draft(1), kept]);
    Some(vec![d0, d1, Draft::new(rec, rec_reads, out_elems)])
}
