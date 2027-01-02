//! Warp-specialized 2D TMA MXFP8 prefill kernel and helpers (128x128x128).

use super::{
    CudaMxfp8Mm, PrefillSite, check_bounds, flat_row_words, make_prep_draft, mm_prefill_launches,
    pre_len, prefill_base_load, prefill_knobs, y_bytes,
};
use tessera_device::epilogue::{self, has_other};
use tessera_device::{Backend, form_bf16, io_defs, needs};
use tessera_graph::Order;
use tessera_linear::Epi;
use tessera_linear::io::{epi_accepts, push_epi_reads, x_accepts};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, Kernel, KernelRef, Launch, Load, Needs, Read, RowPlan, Shape, Source, Step, T,
    Tree, load_key,
};

/// Dynamic shared memory bytes for `WsSmem` (2-stage BK=128 plus epilogue).
pub(crate) const SMEM_WS128: usize = 80_000;
/// Dynamic shared memory bytes for `WsSmem2D`.
pub(crate) const SMEM_WS128_X2D: usize = 83_584;
pub(crate) const THREADS_WS128: usize = 288;
pub(crate) const WS128_SRC: &str = include_str!("ws128.cu");

tessera_device::device_module!(
    pub(crate) mxfp8_ws128_source,
    pub(crate) mxfp8_ws128_source_with = Cuda(
        "mxfp8_ws128.kernel",
        WS128_SRC,
        crate::PREFILL_UTIL
    )
);

/// Whether a planar `mxfp8p` prefill matmul can use WS128 TMA.
pub(crate) fn can_ws128(
    planar: bool,
    k: usize,
    m: usize,
    inline_x: bool,
    flat: u8,
    min_rows: usize,
) -> bool {
    planar && !inline_x && flat <= 2 && k.is_multiple_of(512) && m >= min_rows
}

/// Persistent CTA grid covering `tiles` across `units` SMs.
pub(crate) fn ws128_grid(tiles: usize, units: usize) -> Shape {
    let ctas = if units > 64 && tiles > units {
        let waves = tiles.div_ceil(units);
        tiles.div_ceil(waves)
    } else if units > 0 {
        tiles.min(units)
    } else {
        tiles
    };
    Shape::grid((ctas.max(1), 1), THREADS_WS128)
}

pub(crate) fn mm_entry(k: &CudaMxfp8Mm) -> &'static str {
    let planar = k.form.name() == "mxfp8p";
    macro_rules! pick {
        ($s:literal) => {
            if planar {
                concat!("cuda_mxfp8p_", $s)
            } else {
                concat!("cuda_mxfp8_", $s)
            }
        };
    }
    match (k.big, k.inline_x, k.ks > 1, k.mode == 0) {
        (true, _, _, true) => pick!("256x128_plain"),
        (true, _, _, false) => pick!("256x128_epi"),
        (false, true, true, _) => pick!("128_in_sk"),
        (false, true, false, true) => pick!("128_in_plain"),
        (false, true, false, false) => pick!("128_in_epi"),
        (false, false, true, _) => pick!("128_sk"),
        (false, false, false, true) => pick!("128_plain"),
        (false, false, false, false) => pick!("128_epi"),
    }
}

pub(crate) fn single_entry(ks: usize, plain: bool) -> &'static str {
    match (ks > 1, plain) {
        (true, _) => "cuda_mxfp8p_ws128_sk",
        (false, true) => "cuda_mxfp8p_ws128_plain",
        (false, false) => "cuda_mxfp8p_ws128_epi",
    }
}

pub(crate) fn multi_entry(count: u8, ks: usize, flat: u8) -> &'static str {
    match (ks > 1, flat, count) {
        (true, _, 2) => "cuda_mxfp8p_ws128_m2_sk",
        (true, _, 3) => "cuda_mxfp8p_ws128_m3_sk",
        (true, _, 4) => "cuda_mxfp8p_ws128_m4_sk",
        (false, 1, 2) => "cuda_mxfp8p_ws128_m2_flat",
        (false, 1, 3) => "cuda_mxfp8p_ws128_m3_flat",
        (false, 1, 4) => "cuda_mxfp8p_ws128_m4_flat",
        (false, 2, 2) => "cuda_mxfp8p_ws128_m2_flatr",
        (false, 2, 3) => "cuda_mxfp8p_ws128_m3_flatr",
        (false, 2, 4) => "cuda_mxfp8p_ws128_m4_flatr",
        (false, _, 2) => "cuda_mxfp8p_ws128_m2",
        (false, _, 3) => "cuda_mxfp8p_ws128_m3",
        (false, _, 4) => "cuda_mxfp8p_ws128_m4",
        _ => unreachable!("multi ws128 supports 2 to 4 outputs"),
    }
}

pub(super) fn ws_smem(stages: usize, plain_bf16: bool) -> usize {
    let rings = match stages {
        3 => 89_216,
        4 => 90_240,
        _ => return SMEM_WS128,
    };
    rings + if plain_bf16 { 4096 } else { 9216 }
}

pub(super) fn group_width(swiz: usize) -> usize {
    if swiz == 0 { 1024 } else { swiz * 128 }
}

pub(super) fn ws128_source(
    entry: &'static str,
    y_bf16: bool,
    o_bf16: bool,
    stages: usize,
    swiz: usize,
    band: usize,
) -> Source {
    let defs = [
        (stages > 2).then_some(("WS128_W_STAGES", stages)),
        (swiz > 0).then_some(("WS128_SWIZ", swiz)),
        (band > 0).then_some(("WS128_BAND", band)),
    ];
    mxfp8_ws128_source_with(
        entry,
        io_defs(defs.into_iter().flatten(), false, y_bf16, o_bf16),
    )
}

/// Warp-specialized 2D TMA planar MXFP8 prefill matmul (`128x128x128`).
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.ks > 1 { "cuda_mm_mxfp8_128_sk" } else { "cuda_mm_mxfp8_128" },
    sizes = [self.m, self.n, self.k],
    work = (self.m as f64) * (self.n as f64) * (self.k as f64),
    accepts = match input {
        0 => form.name() == "f32",
        1 => form.name() == self.form.name(),
        _ => epi_accepts(self.mode, input, 2, self.o_bf16, form),
    },
    emits = x_accepts(self.y_bf16, form),
    needs = Needs {
        mxfp8_tile: true,
        dynamic_shared: self.smem(),
        ..needs(Backend::Cuda, 0, THREADS_WS128)
    },
    order = Order::PerConfig,
    source = ws128_source(single_entry(self.ks, self.mode == 0), self.y_bf16, self.o_bf16, self.ws_w_stages, self.ws_swiz, self.ws_band),
    launches = mm_prefill_launches(step, self.grid(), self.m, self.n, self.k, self.ks, self.mode),
    shape = self.grid(),
    load = ws_load,
    load_key = load_key((
        "ws128", self.units, self.m, self.n, self.k, self.ks, self.mode,
        [self.y_bf16, self.o_bf16], self.form.name(), self.ws_w_stages, self.ws_swiz, self.ws_band,
    )),
    row_plan = Some(RowPlan {
        rows: self.m,
        align: 128,
        min_rows: self.strip[0],
        row_reads: if self.ks == 1 && has_other(self.mode) && epilogue::per_out(self.mode) { 4 } else { 0 },
        packed_reads: 1,
        packed_writes: u16::from(self.ks > 1),
        stream_reads: 0,
        stream_writes: 0,
    }),
    slice_rows = self.slice(rows),
    pdl,
    unproven,
)]
pub(super) struct CudaMxfp8Ws128 {
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    strip: [usize; 2],
    mode: u32,
    y_bf16: bool,
    o_bf16: bool,
    form: &'static dyn Stored,
    units: usize,
    ws_min_rows: usize,
    ws_w_stages: usize,
    ws_swiz: usize,
    ws_band: usize,
    mm_blk: Option<u32>,
}

impl CudaMxfp8Ws128 {
    fn smem(self) -> usize {
        ws_smem(
            self.ws_w_stages,
            self.y_bf16 && self.ks == 1 && self.mode == 0,
        )
    }

    fn grid(self) -> Shape {
        ws128_grid(
            self.n.div_ceil(128) * self.m.div_ceil(128) * self.ks,
            self.units,
        )
    }

    fn slice(self, rows: usize) -> Option<(KernelRef, Vec<usize>)> {
        let ks = if self.ks > 1 {
            (self.ks * self.m.div_ceil(rows)).min(self.strip[1])
        } else {
            1
        };
        check_bounds(rows, self.n, self.k, ks)?;
        let kernel = if rows >= self.ws_min_rows {
            KernelRef::new(Self {
                m: rows,
                ks,
                ..self
            })
        } else {
            KernelRef::new(CudaMxfp8Mm {
                big: false,
                m: rows,
                n: self.n,
                k: self.k,
                ks,
                strip: self.strip,
                mode: self.mode,
                y_bf16: self.y_bf16,
                o_bf16: self.o_bf16,
                w_f32: false,
                inline_x: false,
                x_bf16: false,
                evict: None,
                form: self.form,
                min_blocks: self.mm_blk,
            })
        };
        Some((kernel, vec![ks * rows * self.n]))
    }
}

fn ws_load(k: &CudaMxfp8Ws128, _: usize) -> Option<Load> {
    let m_tiles = k.m.div_ceil(128);
    let groups = k.n.div_ceil(128) * k.ks * m_tiles;
    let y_elem = y_bytes(k.ks, k.y_bf16);
    let mut reads = vec![
        k.form.bytes(k.n * k.k) as f64,
        (4 * pre_len(k.m, k.k)) as f64,
    ];
    if k.ks == 1 && m_tiles > 1 {
        let width = group_width(k.ws_swiz);
        let w_grp = k.form.bytes(k.n.min(width) * k.k) as f64;
        reads.resize(reads.len() + k.n.div_ceil(width) * (m_tiles / 2), w_grp);
    }
    if k.ks == 1 {
        push_epi_reads(&mut reads, k.mode, k.o_bf16, k.m, k.n);
    }
    let stats = (
        (k.k / 128) as f64 / k.ks as f64,
        (y_elem * k.m * k.n) as f64,
        112.0,
        10_240.0 / (THREADS_WS128 as f64 * 16.0),
    );
    let mut load = prefill_base_load(groups, THREADS_WS128, reads, stats);
    load.group_bytes = k.smem() as f64;
    load.trip.fp8_flops = (2 * 128 * 128 * 128 / THREADS_WS128) as f64;
    Some(load)
}

/// Builds a WS128 TMA or fallback prefill matmul draft.
pub(super) fn mm_draft(
    s: &PrefillSite,
    big: bool,
    ks: usize,
    epi: Option<&Epi>,
    reads: impl IntoIterator<Item = Read>,
) -> Draft {
    let inline = !big && s.inline_x;
    let planar = s.b.form.name() == "mxfp8p";
    let use_ws = !big && s.tma_ws && can_ws128(planar, s.b.k, s.b.m, inline, 0, s.ws_min_rows);
    let len = ks * s.b.m * s.b.n;
    if use_ws {
        let k = CudaMxfp8Ws128 {
            m: s.b.m,
            n: s.b.n,
            k: s.b.k,
            ks,
            strip: s.strip,
            mode: epi.map_or(0, |e| e.mode),
            y_bf16: epi.is_some_and(|e| e.y_bf16),
            o_bf16: epi.is_some_and(|e| e.o_bf16),
            form: s.b.form,
            units: s.units,
            ws_min_rows: s.ws_min_rows,
            ws_w_stages: s.ws_w_stages,
            ws_swiz: s.ws_swiz,
            ws_band: s.ws_band,
            mm_blk: s.mm_blk,
        };
        return Draft::new(k, reads, len);
    }
    Draft::new(super::mm_kernel(s, big, ks, epi), reads, len)
}

/// Descriptor for a stacked planar MXFP8 WS128 launch.
#[derive(Clone, Copy)]
pub struct StackedWs {
    pub x: T,
    pub leaf: T,
    pub batches: usize,
    pub rows: usize,
    pub n: usize,
    pub k: usize,
    pub width: usize,
    pub block: usize,
    pub first: usize,
    pub x_stride: [usize; 2],
    pub o_stride: [usize; 2],
    pub x_bf16: bool,
    pub y_bf16: bool,
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.prep { "ds41_stacked_mx8_prep" } else { "ds41_stacked_mx8" },
    sizes = [
        self.batches, self.rows, self.n, self.k,
        self.x_stride[0], self.x_stride[1], self.o_stride[0], self.o_stride[1],
    ],
    work = self.batches * self.rows * self.n * self.k,
    accepts = match input {
        0 => form.name() == "f32",
        1 => form.name() == "mxfp8p",
        _ => false,
    },
    emits = if self.prep { form.name() == "f32" } else { form_bf16(form) == Some(self.y_bf16) },
    needs = Needs {
        mxfp8_tile: true,
        dynamic_shared: SMEM_WS128_X2D,
        ..needs(Backend::Cuda, 0, THREADS_WS128)
    },
    order = Order::PerConfig,
    source = self.ws_source(),
    launches = ws_stk_launches,
    shape = self.grid(),
    load = ws_stk_load,
    load_key = load_key((
        "ws128_stk",
        [self.units, self.batches, self.rows, self.n, self.k, self.block, self.first],
        [self.x_stride, self.o_stride],
        [self.x_peeled, self.y_bf16, self.prep],
        [self.ws_swiz, self.ws_band],
    )),
    pdl,
    unproven,
)]
struct CudaMxfp8Ws128Stacked {
    batches: usize,
    rows: usize,
    n: usize,
    k: usize,
    block: usize,
    first: usize,
    x_stride: [usize; 2],
    o_stride: [usize; 2],
    units: usize,
    ws_swiz: usize,
    ws_band: usize,
    x_peeled: bool,
    y_bf16: bool,
    prep: bool,
}

impl CudaMxfp8Ws128Stacked {
    fn grid(self) -> Shape {
        ws128_grid(
            self.batches * (self.n / 128) * self.rows.div_ceil(128),
            self.units,
        )
    }

    fn ws_source(self) -> Source {
        let entry = if self.prep {
            "cuda_mxfp8p_ws128_stk_prep"
        } else {
            "cuda_mxfp8p_ws128_stk"
        };
        ws128_source(
            entry,
            !self.prep && self.y_bf16,
            false,
            0,
            self.ws_swiz,
            self.ws_band,
        )
    }
}

fn ws_stk_launches(k: &CudaMxfp8Ws128Stacked, step: &Step) -> Vec<Launch> {
    let counts = [
        k.batches,
        k.rows,
        k.n,
        k.k,
        k.block,
        k.first,
        usize::from(k.x_peeled),
        k.o_stride[0],
        k.o_stride[1],
    ];
    let mut args = vec![step.read(0), step.read(1), step.out()];
    args.extend(counts.into_iter().map(Arg::count));
    vec![Launch {
        args,
        shape: k.grid(),
    }]
}

fn ws_stk_load(k: &CudaMxfp8Ws128Stacked, _: usize) -> Option<Load> {
    let m_tiles = k.rows.div_ceil(128);
    let groups = k.batches * (k.n / 128) * m_tiles;
    let elem = |bf| if bf { 2 } else { 4 };
    let w_bytes = (k.batches * k.n * (k.k / 32) * 33) as f64;
    let x_bytes = (4 * flat_row_words(k.rows, k.batches * k.k)) as f64;
    let out_bytes = if k.prep {
        (4 * pre_len(k.rows, k.batches * k.n)) as f64
    } else {
        (elem(k.y_bf16) * k.batches * k.rows * k.n) as f64
    };
    let mut reads = vec![w_bytes, x_bytes];
    if m_tiles > 1 {
        let width = group_width(k.ws_swiz);
        let w_grp = (k.batches * k.n.min(width) * (k.k / 32) * 33) as f64;
        reads.resize(reads.len() + k.n.div_ceil(width) * (m_tiles / 2), w_grp);
    }
    let stats = (
        (k.k / 128) as f64,
        out_bytes,
        112.0,
        10_240.0 / (THREADS_WS128 as f64 * 16.0),
    );
    let mut load = prefill_base_load(groups, THREADS_WS128, reads, stats);
    load.group_bytes = SMEM_WS128_X2D as f64;
    load.trip.fp8_flops = (2 * 128 * 128 * 128 / THREADS_WS128) as f64;
    Some(load)
}

fn check_stk_bounds(s: &StackedWs, prep: bool) -> Option<bool> {
    if s.batches == 0
        || s.rows == 0
        || s.block == 0
        || s.n < 128
        || !s.n.is_multiple_of(128)
        || !s.k.is_multiple_of(512)
        || s.k != s.width
        || s.first.checked_add(s.n)? > s.block
    {
        return None;
    }
    let peeled = s.x_stride == [s.k, s.batches.checked_mul(s.k)?];
    let unpeeled = s.x_stride == [s.rows.checked_mul(s.k)?, s.k];
    if !peeled && !unpeeled {
        return None;
    }
    if prep && s.o_stride != [s.n, s.batches.checked_mul(s.n)?] {
        return None;
    }
    for v in [
        s.batches,
        s.rows,
        s.n,
        s.k,
        s.block,
        s.first,
        s.x_stride[0],
        s.x_stride[1],
        s.o_stride[0],
        s.o_stride[1],
        s.batches.checked_mul(s.block)?,
        s.batches.checked_mul(s.k)?,
        s.batches.checked_mul(s.rows)?,
        s.batches.checked_mul(s.n)?,
        s.batches
            .checked_mul(s.n / 128)?
            .checked_mul(s.rows.div_ceil(128))?,
    ] {
        u32::try_from(v).ok()?;
    }
    Some(peeled)
}

/// Builds WS128 stacked MXFP8 drafts for planar prefill.
pub fn ws128_stacked_drafts(
    tree: &Tree,
    s: &StackedWs,
    prep: bool,
    da: &mut Option<Vec<Draft>>,
) -> Option<Vec<Draft>> {
    let kp = prefill_knobs(tree, s.rows);
    if !kp.tma_ws || s.rows < kp.ws_min_rows {
        return None;
    }
    let x_peeled = check_stk_bounds(s, prep)?;
    let out_len = if prep {
        pre_len(s.rows, s.batches.checked_mul(s.n)?)
    } else {
        s.batches.checked_mul(s.rows)?.checked_mul(s.n)?
    };
    let kern = CudaMxfp8Ws128Stacked {
        batches: s.batches,
        rows: s.rows,
        n: s.n,
        k: s.k,
        block: s.block,
        first: s.first,
        x_stride: s.x_stride,
        o_stride: s.o_stride,
        units: tree.units,
        ws_swiz: kp.ws_swiz,
        ws_band: kp.ws_band,
        x_peeled,
        y_bf16: !prep && s.y_bf16,
        prep,
    };
    if da.is_some() {
        if !x_peeled {
            return None;
        }
        let mut drafts = da.take()?;
        let src = drafts.len().checked_sub(1)?;
        drafts.push(Draft::new(
            kern,
            [Read::Draft(src), Read::Node(s.leaf)],
            out_len,
        ));
        return Some(drafts);
    }
    if kp.ws_stk_x == 0 {
        return None;
    }
    let (pm, pk) = if x_peeled {
        (s.rows, s.batches.checked_mul(s.k)?)
    } else {
        (s.batches.checked_mul(s.rows)?, s.k)
    };
    check_bounds(pm, 16, pk, 1)?;
    let prep = make_prep_draft(s.x, pm, pk, s.x_bf16, kp.evict, kp.prep_blk, 2);
    Some(vec![
        prep,
        Draft::new(kern, [Read::Draft(0), Read::Node(s.leaf)], out_len),
    ])
}
