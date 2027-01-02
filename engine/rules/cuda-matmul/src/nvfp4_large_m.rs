//! Persistent warp-specialized NVFP4 large-M prefill GEMM for Blackwell.

use crate::nvfp4::{PackMode, nv4_tune, pack_draft};
use crate::nvfp4_fuse::try_fused_pack;
use tessera_cuda_linear::check_grid;
use tessera_device::{Backend, cuda_rule, match_matmul, needs};
use tessera_graph::Order;
use tessera_linear::Projections;
use tessera_linear::io::{weight_x_accepts, x_accepts};
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T,
    Tree, knob_table, load_key, plan_target,
};
use tessera_sites::{ConvRaw, conv_halo_words, match_conv_raw};

pub(crate) const SRC: &str = include_str!("nvfp4_large_m.cu");
pub(crate) const GLU_SRC: &str = include_str!("nvfp4_large_m_glu.cuh");
pub(crate) const CONV_SRC: &str = include_str!("nvfp4_large_m_conv.cuh");

tessera_lower::kernel_header!("cuda-matmul", "nvfp4_large_m_glu.cuh");
tessera_lower::kernel_header!("cuda-matmul", "nvfp4_large_m_conv.cuh");
tessera_lower::kernel_header!("cuda-matmul", "nvfp4_large_m.cu");

/// Minimum token rows to engage large-M or small-tail kernels.
pub(crate) const MIN_ROWS: usize = 65;
/// Upper row bound for the 2-CTA/SM 128x64x128 small-tail specialization.
pub(crate) const TAIL_MAX_ROWS: usize = 256;
/// Minimum output columns to amortize persistent warp-specialization.
pub(crate) const MIN_N: usize = 512;
/// Minimum output tiles so persistent warp-specialization amortizes launch overhead.
pub(crate) const MIN_TILES: usize = 16;
pub(crate) const MIN_TAIL_TILES: usize = 32;
/// Dynamic SMEM sizes matching `static_assert(sizeof(...))` in `nvfp4_large_m.cu`.
pub(crate) const SMEM_STD: usize = 90_752;
pub(crate) const SMEM_STREAM: usize = 94_336;
pub(crate) const SMEM_CONV: usize = 92_800;
pub(crate) const SMEM_TAIL: usize = 47_232;
pub(crate) const SMEM_GLU_PACK: usize = 99_456;
pub(crate) const THREADS: usize = 384;
pub(crate) const TAIL_THREADS: usize = 256;
const LOCAL: &[(&str, &str)] = &[
    ("nvfp4_common.cuh", super::nvfp4::NVFP4_COMMON_CUH),
    ("nvfp4_large_m_glu.cuh", GLU_SRC),
    ("nvfp4_large_m_conv.cuh", CONV_SRC),
];

tessera_device::device_module!(
    nv4_lm_cuda,
    pub(crate) nv4_lm_source_with = Cuda("nvfp4_large_m.kernel", SRC, LOCAL)
);

pub(crate) fn is_blackwell(chip: &str) -> bool {
    matches!(chip, "sm_120" | "sm_120a" | "sm_121" | "sm_121a")
}

pub(crate) fn tile_count(m: usize, n: usize) -> usize {
    m.div_ceil(256).saturating_mul(n.div_ceil(128))
}

pub(crate) fn tail_tile_count(m: usize, n: usize) -> usize {
    m.div_ceil(128).saturating_mul(n.div_ceil(64))
}

pub(crate) fn use_tail_128x64(m: usize) -> bool {
    (MIN_ROWS..=TAIL_MAX_ROWS).contains(&m)
}

pub(crate) fn glu_pack_tile_count(m: usize, n: usize) -> usize {
    m.div_ceil(256).saturating_mul(n.div_ceil(64))
}

pub(crate) fn use_tiled_align(
    chip: &str,
    m: usize,
    k: usize,
    scale: Option<f32>,
    n: usize,
) -> bool {
    let (tiles, min_tiles) = if use_tail_128x64(m) {
        (tail_tile_count(m, n), MIN_TAIL_TILES)
    } else {
        (tile_count(m, n), MIN_TILES)
    };
    is_blackwell(chip)
        && scale.is_some()
        && m >= MIN_ROWS
        && n >= MIN_N
        && k.is_multiple_of(64)
        && tiles >= min_tiles
}

pub(crate) fn stream_weights(m: usize, k: usize, units: usize) -> bool {
    // Stream weights on small-L2 parts so activations stay L2-resident.
    k >= 12_288 && m <= 2048 && units <= 64
}

pub(crate) fn pack_dyn_smem(mode: PackMode, k: usize, bf: bool) -> usize {
    if mode != PackMode::DynTiled {
        return 0;
    }
    if bf {
        if (4097..=8192).contains(&k) {
            k.div_ceil(8) * 16
        } else {
            0
        }
    } else if (2049..=8192).contains(&k) {
        k.div_ceil(4) * 16
    } else {
        0
    }
}

/// Launch parameters for persistent NVFP4 large-M GEMM.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct LargeMCfg {
    pub stream_w: bool,
    pub tail: bool,
    pub ctas: usize,
}

impl LargeMCfg {
    /// Plans a persistent large-M or small-tail launch when eligible.
    pub fn plan(
        chip: &str,
        units: usize,
        m: usize,
        n: usize,
        k: usize,
        scale: Option<f32>,
    ) -> Option<Self> {
        if !use_tiled_align(chip, m, k, scale, n) {
            return None;
        }
        let tail = use_tail_128x64(m);
        let tiles = if tail {
            tail_tile_count(m, n)
        } else {
            tile_count(m, n)
        };
        u32::try_from(tiles).ok()?;
        let sms = units.max(1);
        let ctas = if tail {
            tiles.min(sms.saturating_mul(2))
        } else {
            tiles.min(sms)
        };
        let cfg = Self {
            stream_w: tail || stream_weights(m, k, sms),
            tail,
            ctas,
        };
        check_grid(cfg.grid())?;
        Some(cfg)
    }

    /// CUDA kernel entry symbol for this configuration.
    pub fn entry(self) -> &'static str {
        if self.tail {
            "tessera_nvfp4_tail_128x64"
        } else {
            "tessera_nvfp4_large_m"
        }
    }

    /// Threads per CTA for this configuration.
    pub fn threads(self) -> usize {
        if self.tail { TAIL_THREADS } else { THREADS }
    }

    /// Dynamic shared memory bytes for this configuration.
    pub fn dyn_smem(self) -> usize {
        if self.tail {
            SMEM_TAIL
        } else if self.stream_w {
            SMEM_STREAM
        } else {
            SMEM_STD
        }
    }

    /// Persistent 1D launch grid for this configuration.
    pub fn grid(self) -> Shape {
        Shape::grid((self.ctas, 1), self.threads())
    }

    /// Hardware capabilities and dynamic shared memory requirements.
    pub fn needs(self) -> Needs {
        Needs {
            bf16_tile: true,
            mxfp8_tile: true,
            dynamic_shared: self.dyn_smem(),
            ..needs(Backend::Cuda, 0, self.threads())
        }
    }

    /// Compiled CUDA source with `NV4LM_*` specialization defines.
    pub fn source(self, multi: bool) -> Source {
        let mut defs = vec![
            ("NV4LM_MULTI", usize::from(multi)),
            ("NV4LM_STREAM_W", usize::from(self.stream_w)),
        ];
        if self.tail {
            defs.push(("NV4LM_TAIL", 1));
        }
        nv4_lm_source_with(self.entry(), defs)
    }

    /// Estimated memory and compute traffic for one launch.
    pub fn traffic(self, m: usize, n: usize, k: usize, y_bf16: bool, weight_bytes: usize) -> Load {
        let y = if y_bf16 { 2 } else { 4 };
        let tiles = if self.tail {
            tail_tile_count(m, n)
        } else {
            tile_count(m, n)
        };
        let stages = k.div_ceil(128);
        let trip = Ops {
            int: if self.tail { 12.0 } else { 24.0 },
            loads: if self.tail { 8.0 } else { 14.0 },
            fresh: 1.0,
            width: 16.0,
            bf16_flops: if self.tail { 8_192.0 } else { 16_384.0 },
            ..Ops::default()
        };
        let bytes_x = m * k / 16 * 9;
        Load {
            group: self.threads(),
            threads: self.ctas * self.threads(),
            group_bytes: self.dyn_smem() as f64,
            trips: (tiles.div_ceil(self.ctas) * stages) as f64,
            trip,
            reads: vec![weight_bytes as f64, bytes_x as f64],
            written: (y * m * n) as f64,
            flight: if self.tail { 128.0 } else { 224.0 },
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_draft(
    chip: &str,
    units: usize,
    group: &Projections,
    x: Read,
    m: usize,
    n: usize,
    k: usize,
    flags: u32,
    multi: bool,
    scale: f32,
    form: &'static dyn Stored,
) -> Option<Draft> {
    let cfg = LargeMCfg::plan(chip, units, m, n, k, Some(scale))?;
    let kernel = Nv4LargeM {
        widths: group.widths(),
        weight_bytes: group.weight_bytes(form, k),
        m,
        n,
        k,
        flags,
        multi,
        cfg,
        scale,
        form,
    };
    Some(group.draft(kernel, x, m))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_nvfp4_large_m",
    sizes = [self.m, self.n, self.k],
    work = self.m as f64 * self.n as f64 * self.k as f64,
    guess = GUESS * 0.11,
    order = Order::PerConfig,
    needs = self.cfg.needs(),
    accepts = weight_x_accepts(input.min(1), false, self.form, form),
    emits = x_accepts(self.flags & 2 != 0, form),
    emits_at = x_accepts(self.flags & 2 != 0, form),
    source = self.cfg.source(self.multi),
    launches = self.make_launches(step),
    shape = self.cfg.grid(),
    load = Some(self.cfg.traffic(self.m, self.n, self.k, self.flags & 2 != 0, self.weight_bytes)),
    load_key = load_key((self.m, self.widths, self.k, self.flags, self.multi, self.cfg)),
)]
struct Nv4LargeM {
    widths: [usize; 4],
    weight_bytes: usize,
    m: usize,
    n: usize,
    k: usize,
    flags: u32,
    multi: bool,
    cfg: LargeMCfg,
    scale: f32,
    form: &'static dyn Stored,
}

impl Nv4LargeM {
    fn make_launches(&self, step: &tessera_lower::Step) -> Vec<Launch> {
        let mut launch = Projections::launch(
            step,
            [self.m, self.k],
            self.widths,
            self.flags,
            self.multi,
            self.cfg.grid(),
        );
        launch.args.push(Arg::value(&self.scale));
        vec![launch]
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_glu_pack_draft(
    chip: &str,
    units: usize,
    x: Read,
    w_gate: T,
    w_up: T,
    m: usize,
    n: usize,
    k: usize,
    out_words: usize,
    sigmoid: bool,
    in_scale: f32,
    out_scale: f32,
    form: &'static dyn Stored,
) -> Option<Draft> {
    if !is_blackwell(chip)
        || m < MIN_ROWS
        || n < MIN_N
        || !k.is_multiple_of(64)
        || !out_scale.is_finite()
        || out_scale <= 0.0
        || !in_scale.is_finite()
        || in_scale < 0.0
    {
        return None;
    }
    let tiles = glu_pack_tile_count(m, n);
    if tiles < MIN_TILES {
        return None;
    }
    let ctas = tiles.min(units.max(1));
    let kernel = Nv4LargeMGluPack {
        m,
        n,
        k,
        out_words,
        sigmoid,
        ctas,
        in_scale,
        out_scale,
        weight_bytes: form.bytes(n * k),
        form,
    };
    check_grid(kernel.grid())?;
    Some(Draft::new(
        kernel,
        [x, Read::Node(w_gate), Read::Node(w_up)],
        out_words,
    ))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_nvfp4_large_m_glu_pack",
    sizes = [self.m, self.n, self.k],
    work = 2.0 * self.m as f64 * self.n as f64 * self.k as f64,
    guess = GUESS * 0.10,
    order = Order::PerConfig,
    needs = Needs {
        bf16_tile: true,
        mxfp8_tile: true,
        dynamic_shared: SMEM_GLU_PACK,
        ..needs(Backend::Cuda, 0, THREADS)
    },
    accepts = weight_x_accepts(input.min(1), false, self.form, form),
    emits = x_accepts(false, form),
    source = nv4_lm_source_with("tessera_nvfp4_large_m_glu_pack", vec![("NV4LM_GLU_PACK", 1)]),
    launches = self.make_launches(step),
    shape = self.grid(),
    load = Some(self.traffic()),
    load_key = load_key((self.m, self.n, self.k, self.out_words, self.sigmoid, self.ctas)),
)]
struct Nv4LargeMGluPack {
    m: usize,
    n: usize,
    k: usize,
    out_words: usize,
    sigmoid: bool,
    ctas: usize,
    in_scale: f32,
    out_scale: f32,
    weight_bytes: usize,
    form: &'static dyn Stored,
}

impl Nv4LargeMGluPack {
    fn grid(&self) -> Shape {
        Shape::grid((self.ctas, 1), THREADS)
    }

    fn make_launches(&self, step: &tessera_lower::Step) -> Vec<Launch> {
        let flags = u32::from(self.sigmoid);
        let args = vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.out(),
            Arg::count(self.m),
            Arg::count(self.n),
            Arg::count(self.k),
            Arg::value(&flags),
            Arg::value(&self.in_scale),
            Arg::value(&self.out_scale),
        ];
        vec![Launch {
            args,
            shape: self.grid(),
        }]
    }

    fn traffic(&self) -> Load {
        let tiles = glu_pack_tile_count(self.m, self.n);
        let stages = self.k.div_ceil(128);
        let trip = Ops {
            int: 24.0,
            loads: 14.0,
            fresh: 1.0,
            width: 16.0,
            bf16_flops: 16_384.0,
            ..Ops::default()
        };
        let bytes_x = self.m * self.k / 16 * 9;
        Load {
            group: THREADS,
            threads: self.ctas * THREADS,
            group_bytes: SMEM_GLU_PACK as f64,
            trips: (tiles.div_ceil(self.ctas) * stages) as f64,
            trip,
            reads: vec![
                bytes_x as f64,
                self.weight_bytes as f64,
                self.weight_bytes as f64,
            ],
            written: (self.out_words * 4) as f64,
            flight: 224.0,
        }
    }
}

knob_table! {
    kernel "nvfp4_conv_fuse" as Nv4ConvFuseTune;
    enabled = 1, knob 0..=1;
    min_rows = 256, knob 65..=65536;
    fast_math = 1, knob 0..=1;
}

/// Returns `Some(fast_math)` when `nvfp4_conv_fuse` allows `m` rows.
pub(crate) fn conv_fuse_fast_math(tree: &Tree, m: usize) -> Option<bool> {
    let tune = Nv4ConvFuseTune::at(&tree.knobs, plan_target(tree, m));
    (tune.enabled() != 0 && m >= tune.min_rows()).then_some(tune.fast_math() != 0)
}

/// Plans `LargeMConvCfg` and halo scratch words for `raw`.
pub(crate) fn plan_conv_cfg(
    raw: &ConvRaw,
    tree: &Tree,
    m: usize,
    n: usize,
    k: usize,
    scale: f32,
    fast_math: bool,
) -> Option<(LargeMConvCfg, usize)> {
    if tree.node(raw.conv_w).shape != [n, 4] || m > u32::MAX as usize - 4 {
        return None;
    }
    for v in [m, n, k, raw.seqs] {
        u32::try_from(v).ok()?;
    }
    m.checked_mul(n)?;
    raw.seqs.checked_mul(3)?.checked_mul(n)?;
    let scratch = conv_halo_words(m, n, raw.seqs, 256)?;
    let cfg = LargeMConvCfg::plan(
        &tree.chip,
        tree.units,
        LargeMConvSpec {
            m,
            n,
            k,
            rms_dim: raw.rms_dim,
            w_bf16: raw.w_form.name() == "bf16",
            y_bf16: raw.y_bf16,
            fast_math,
        },
        Some(scale),
    )?;
    Some((cfg, scratch))
}

/// Input form check for NVFP4 conv kernels.
pub(crate) fn accepts_conv_input(
    input: usize,
    form: &dyn Stored,
    weight_form: &dyn Stored,
    w_form: &dyn Stored,
    turned: bool,
) -> bool {
    match input {
        0 | 5 => form.name() == F32_FORM.name(),
        1 => form.name() == weight_form.name(),
        2 => form.name() == w_form.name(),
        3 | 4 => !form.narrow(),
        6 | 7 if turned => matches!(form.name(), "f32" | "f16" | "b128_f16"),
        _ => false,
    }
}

/// Launch geometry and specialization for NVFP4 large-M conv fusion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct LargeMConvCfg {
    pub stream_w: bool,
    pub ctas: usize,
    pub rms_dim: usize,
    pub w_bf16: bool,
    pub y_bf16: bool,
    pub fast_math: bool,
}

/// Scalar arguments shared across Phase 0 and Phase 1 launches.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LargeMConvParams {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub seqs: usize,
    pub io_flags: u8,
    pub scale: f32,
    pub eps: f32,
    pub conv_scale: f32,
}

/// Planning inputs for `LargeMConvCfg::plan`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LargeMConvSpec {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub rms_dim: usize,
    pub w_bf16: bool,
    pub y_bf16: bool,
    pub fast_math: bool,
}

impl LargeMConvCfg {
    /// Plans a persistent 256x128 conv-fused launch on Blackwell.
    pub(crate) fn plan(
        chip: &str,
        units: usize,
        spec: LargeMConvSpec,
        scale: Option<f32>,
    ) -> Option<Self> {
        let rms_ok = spec.rms_dim == 0 || matches!(spec.rms_dim, 4 | 8 | 16 | 32 | 64 | 128);
        if !is_blackwell(chip)
            || scale.is_none()
            || !rms_ok
            || spec.m == 0
            || spec.n < 128
            || !spec.n.is_multiple_of(128)
            || !spec.k.is_multiple_of(64)
        {
            return None;
        }
        let tiles = tile_count(spec.m, spec.n);
        u32::try_from(tiles).ok()?;
        let sms = units.max(1);
        let ctas = tiles.min(sms);
        let cfg = Self {
            stream_w: stream_weights(spec.m, spec.k, sms),
            ctas,
            rms_dim: spec.rms_dim,
            w_bf16: spec.w_bf16,
            y_bf16: spec.y_bf16,
            fast_math: spec.fast_math,
        };
        check_grid(cfg.phase0_grid())?;
        check_grid(cfg.phase1_grid(spec.n))?;
        Some(cfg)
    }

    /// Dynamic shared memory bytes for Phase 0.
    pub(crate) fn dyn_smem(self) -> usize {
        SMEM_CONV
    }

    /// Persistent 1D grid for Phase 0 GEMM plus interior conv.
    pub(crate) fn phase0_grid(self) -> Shape {
        Shape::grid((self.ctas, 1), THREADS)
    }

    /// Grid for Phase 1 boundary fixup and state update.
    pub(crate) fn phase1_grid(self, n: usize) -> Shape {
        Shape::grid((n / 128, 1), TAIL_THREADS)
    }

    /// Hardware capabilities and dynamic shared memory requirements.
    pub(crate) fn needs(self) -> Needs {
        Needs {
            bf16_tile: true,
            mxfp8_tile: true,
            dynamic_shared: self.dyn_smem(),
            ..needs(Backend::Cuda, 0, THREADS)
        }
    }

    /// Compiled CUDA source for conv-fused NVFP4 large-M.
    pub(crate) fn source(self) -> Source {
        let defs = vec![
            ("NV4LM_MULTI", 0usize),
            ("NV4LM_STREAM_W", usize::from(self.stream_w)),
            ("NV4LM_CONV", 1usize),
            ("NV4C_W_BF16", usize::from(self.w_bf16)),
            ("NV4C_Y_BF16", usize::from(self.y_bf16)),
            ("NV4C_RMS_DIM", self.rms_dim),
            ("NV4C_FAST_MATH", usize::from(self.fast_math)),
        ];
        nv4_lm_source_with("tessera_nvfp4_large_m_conv", defs)
    }

    /// Builds Phase 0 and Phase 1 conv launches.
    pub(crate) fn launches(self, ptrs: [Arg; 8], p: LargeMConvParams) -> Vec<Launch> {
        let make = |phase: usize, shape: Shape| {
            let mut args = ptrs.to_vec();
            args.extend([
                Arg::count(p.m),
                Arg::count(p.n),
                Arg::count(p.k),
                Arg::count(p.seqs),
                Arg::count(usize::from(p.io_flags)),
                Arg::value(&p.scale),
                Arg::value(&p.eps),
                Arg::value(&p.conv_scale),
                Arg::count(phase),
            ]);
            Launch { args, shape }
        };
        vec![make(0, self.phase0_grid()), make(1, self.phase1_grid(p.n))]
    }

    /// Estimated memory and compute traffic for fused GEMM plus conv.
    pub(crate) fn traffic(
        self,
        m: usize,
        n: usize,
        k: usize,
        weight_bytes: usize,
        cw_bytes: usize,
    ) -> Load {
        let y_bpe = if self.y_bf16 { 2 } else { 4 };
        let mb = m.div_ceil(256);
        let halo_b = (mb * 4 * n * 2) as f64;
        let tiles = tile_count(m, n);
        let stages = k.div_ceil(128);
        let trip = Ops {
            int: 24.0,
            loads: 14.0,
            fresh: 1.0,
            width: 16.0,
            bf16_flops: 5_461.0,
            ..Ops::default()
        };
        let bytes_x = m * k / 16 * 9;
        Load {
            group: THREADS,
            threads: self.ctas * THREADS,
            group_bytes: self.dyn_smem() as f64,
            trips: (tiles.div_ceil(self.ctas) * stages) as f64,
            trip,
            reads: vec![weight_bytes as f64, bytes_x as f64, cw_bytes as f64, halo_b],
            written: (y_bpe * m * n) as f64 + halo_b,
            flight: 224.0,
        }
    }
}

impl LargeMConvParams {
    pub(crate) fn key(self, cfg: LargeMConvCfg, form: &str, w_form: &str, turned: bool) -> u64 {
        load_key((
            (self.m, self.n, self.k, self.seqs, self.io_flags, turned),
            (
                self.scale.to_bits(),
                self.eps.to_bits(),
                self.conv_scale.to_bits(),
                cfg,
            ),
            (form, w_form),
        ))
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.cfg.rms_dim > 0 { "cuda_nvfp4_large_m_conv_rms" } else { "cuda_nvfp4_large_m_conv_silu" },
    sizes = [self.params.m, self.params.n, self.params.k, self.params.seqs],
    work = self.params.m as f64 * self.params.n as f64 * self.params.k as f64,
    guess = GUESS * 0.10,
    order = Order::PerConfig,
    needs = self.cfg.needs(),
    accepts = accepts_conv_input(input, form, self.form, self.w_form, false),
    emits = x_accepts(self.cfg.y_bf16, form),
    emits_at = output != 0 || x_accepts(self.cfg.y_bf16, form),
    source = self.cfg.source(),
    launches = self.make_launches(step),
    load = Some(self.cfg.traffic(self.params.m, self.params.n, self.params.k, self.weight_bytes, self.cw_bytes)),
    load_key = self.params.key(self.cfg, self.form.name(), self.w_form.name(), false),
)]
struct Nv4LargeMConv {
    params: LargeMConvParams,
    weight_bytes: usize,
    cw_bytes: usize,
    cfg: LargeMConvCfg,
    form: &'static dyn Stored,
    w_form: &'static dyn Stored,
}

impl Nv4LargeMConv {
    fn make_launches(&self, step: &Step) -> Vec<Launch> {
        self.cfg.launches(
            [
                step.read(0),
                step.read(1),
                step.read(2),
                step.read(3),
                step.read(4),
                step.read(5),
                step.out(),
                step.out_at(1),
            ],
            self.params,
        )
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let raw = match_conv_raw(tree, at)?;
    let mm = match_matmul(tree, raw.raw_x, "nvfp4", 16)?;
    if !mm.y_bf16
        || tree.compute_at(raw.raw_x) != Compute::Bf16
        || !mm.n.is_multiple_of(128)
        || !mm.k.is_multiple_of(64)
    {
        return None;
    }
    let fast_math = conv_fuse_fast_math(tree, mm.m)?;
    let tune = nv4_tune(tree, mm.m);
    let a4 = tune.a4();
    let static_scale = (a4 != 0)
        .then(|| tree.input_scale(mm.w_t))
        .flatten()
        .filter(|v| v.is_finite() && *v > 0.0);
    let dyn_a4 = static_scale.is_none() && a4 == 2 && mm.m >= 65;
    let scale = if dyn_a4 { Some(0.0f32) } else { static_scale }?;
    let (cfg, scratch) = plan_conv_cfg(&raw, tree, mm.m, mm.n, mm.k, scale, fast_math)?;
    let layout = tiled_pack_layout(mm.m, mm.k, dyn_a4, Some(scale))?;
    let (pack_mode, words, pack_scale) = layout;
    let pack_d = pack_draft(mm.x_t, mm.x_bf16, (mm.m, mm.k), layout, tune)?;
    let conv_k = Nv4LargeMConv {
        params: LargeMConvParams {
            m: mm.m,
            n: mm.n,
            k: mm.k,
            seqs: raw.seqs,
            io_flags: raw.io_flags,
            scale,
            eps: raw.eps,
            conv_scale: raw.conv_scale,
        },
        weight_bytes: mm.form.bytes(mm.n * mm.k),
        cw_bytes: raw.w_form.bytes(mm.n * 4),
        cfg,
        form: mm.form,
        w_form: raw.w_form,
    };
    let reads = [
        Read::Draft(0),
        Read::Node(mm.w_t),
        Read::Node(raw.conv_w),
        Read::Node(raw.slots),
        Read::Node(raw.pos),
        Read::Kept(raw.st_idx),
    ];
    let conv_d = Draft::new(conv_k, reads, mm.m * mm.n).scratch(scratch);
    let mut drafts = vec![pack_d.choice(0), conv_d.choice(0)];
    if let Some(fused) = try_fused_pack(tree, at, mm.x_t, mm.m, mm.k, pack_mode, words, pack_scale)
    {
        let conv_d1 = Draft::new(conv_k, reads, mm.m * mm.n).scratch(scratch);
        drafts.push(fused.choice(1));
        drafts.push(conv_d1.choice(1));
    }
    Some(drafts)
}

cuda_rule!("cuda_nvfp4_conv_fuse", propose);

/// Computes tiled or dynamic-tiled NVFP4 pack layout.
pub(crate) fn tiled_pack_layout(
    m: usize,
    k: usize,
    dyn_a4: bool,
    scale: Option<f32>,
) -> Option<(PackMode, usize, Option<f32>)> {
    let ns = k.div_ceil(128);
    let m_blk = m.div_ceil(256).checked_mul(2)?;
    let base = m_blk.checked_mul(ns)?.checked_mul(2304)?;
    if dyn_a4 {
        let w = base.checked_add(m_blk.checked_mul(128)?)?;
        w.checked_mul(4)?;
        Some((PackMode::DynTiled, w, None))
    } else {
        base.checked_mul(4)?;
        Some((PackMode::Tiled, base, Some(scale?)))
    }
}
