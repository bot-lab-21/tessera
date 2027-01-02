//! Lazy-compiled fused P2P collective and 4-stream mHC epilogue launchers.

use crate::arx_mhc::{
    MHC_EPILOGUE, MhcDevArgs, mhc_dev_bytes, mhc_grid, mhc_scratch_bytes, ranges_disjoint,
};
use crate::ce::eligible as ce_eligible;
use std::collections::HashMap;
use tessera_device::{Backend, Options, flatten};
use tessera_gpukit::backend::Backend as Gpu;
use tessera_gpukit::device::{Device, DeviceBuffer, overlap};
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_mem::DType;
use tessera_resident::{Error, backend};
use tessera_run::MhcSum;
use tessera_run::fuse::{MHC_OP_ONE, MHC_OP_RS, MhcKind, mhc_bit};

/// Raw CUDA source for fused P2P+mHC epilogue kernels.
pub(crate) const P2P_MHC_SOURCE: &str = include_str!("p2p_mhc.cu");
/// Default max wire bytes for fused P2P all-reduce + mHC.
pub const DEFAULT_MHC_ONE_MAX: usize = 512 << 10;

const THREADS: u32 = 256;
const MAX_FLOATS: usize = 4 << 20;
const H16_MAX_FLOATS: usize = (8 << 20) - 16;
const FP8_MAX_FLOATS: usize = 14 << 20;
const COLLECT_BYTES: usize = 1 << 20;
const STAGED_SELF_BIT: u32 = 1 << 16;

fn wire_chunk(wire: DType) -> usize {
    match wire {
        DType::Fp8 => FP8_MAX_FLOATS,
        DType::Bf16 | DType::F16 => H16_MAX_FLOATS,
        _ => MAX_FLOATS,
    }
}

fn wire_bytes(elems: usize, wire: DType) -> usize {
    match wire {
        DType::Fp8 => elems + elems.div_ceil(16) * 2,
        DType::Bf16 | DType::F16 => elems * 2,
        _ => elems * 4,
    }
}

/// Decodes a fused P2P mHC bit into launch parts.
pub(crate) fn mhc_spec(bit: u32) -> Option<(String, String, bool)> {
    const KINDS: [&str; 5] = ["post", "rms", "rms_wf32", "pre", "pre_wf32"];
    const WIRES: [(&str, &str); 3] = [("bf16", "Bf16"), ("f32", "F32"), ("fp8", "Fp8")];
    let (op, rem) = ((bit / 15) as usize, (bit % 15) as usize);
    let (k, w) = (rem / 3, rem % 3);
    if !matches!(op, 0 | 2) || k >= 5 || w >= 3 {
        return None;
    }
    let op_s = if op == 0 { "one" } else { "rs" };
    let entry = format!("tessera_p2p_mhc_{op_s}_{}_{}", KINDS[k], WIRES[w].0);
    let (wt, pre, wf32) = (WIRES[w].1, k >= 3, matches!(k, 2 | 4));
    let call = match (op == 0, k == 0) {
        (true, true) => format!("p2p_mhc::post_body<p2p_mhc::Wire::{wt}, false>"),
        (false, true) => format!("p2p_mhc::post_body<p2p_mhc::Wire::{wt}, true>"),
        (true, false) => format!("p2p_mhc::rms_body<p2p_mhc::Wire::{wt}, false, {pre}, {wf32}>"),
        (false, false) => format!("p2p_mhc::rms_body<p2p_mhc::Wire::{wt}, true, {pre}, {wf32}>"),
    };
    Some((entry, call, k > 0))
}

/// Prepends single-entry macro definitions onto flattened `p2p_mhc.cu`.
pub(crate) fn format_unit(prefix: &str, flat: &str, entry: &str, call: &str) -> String {
    format!(
        "{prefix}#define P2P_MHC_SINGLE 1\n#define P2P_MHC_SINGLE_NAME {entry}\n\
         #define P2P_MHC_SINGLE_CALL {call}\n{flat}"
    )
}

/// Balanced row step per P2P chunk for `reduce_scatter_mhc`.
pub(crate) fn rs_step(rows: usize, dim: usize, wire: DType, align16: bool) -> Option<usize> {
    if rows == 0
        || dim == 0
        || !dim.is_multiple_of(16)
        || !matches!(wire, DType::F32 | DType::Bf16 | DType::Fp8)
    {
        return None;
    }
    let len = rows.checked_mul(dim)?;
    if u32::try_from(len).is_err() {
        return None;
    }
    let max_rows = wire_chunk(wire) / dim;
    if max_rows == 0 {
        return None;
    }
    if rows <= max_rows {
        return Some(rows);
    }
    let chunks = rows.div_ceil(max_rows);
    let step = rows.div_ceil(chunks);
    let aligned = if align16 && max_rows >= 16 {
        let cap = (max_rows / 16) * 16;
        step.next_multiple_of(16).min(cap)
    } else {
        step.min(max_rows)
    };
    (aligned > 0).then_some(aligned)
}

/// Selects send-phase CTA count `1..=grid` for P2P mHC collectives.
pub(crate) fn comm_grid(wbytes: usize, cross0: usize, large: u32, collect: u32, grid: u32) -> u32 {
    let want = if wbytes < cross0 {
        1
    } else if wbytes >= COLLECT_BYTES {
        collect
    } else {
        large
    };
    want.clamp(1, grid.max(1))
}

/// Configuration for fused P2P+mHC dispatch and protocol handoffs.
#[derive(Clone, Copy, Debug)]
pub struct P2pMhcCfg {
    pub enable: bool,
    pub rank: u32,
    pub ranks: u32,
    pub units: u32,
    pub large_grid: u32,
    pub collect_grid: u32,
    pub cross: [usize; 2],
    pub one_max_bytes: usize,
    pub max_bytes: usize,
    pub shm: bool,
    pub wire_fp4: u8,
    pub wire_i8: bool,
    pub ce: Option<(usize, bool)>,
}

impl P2pMhcCfg {
    fn ce_handles(&self, total: usize, wire: DType) -> bool {
        let Some((min_bytes, prefer_i8)) = self.ce else {
            return false;
        };
        ce_eligible(
            self.ranks,
            total,
            2,
            wire,
            (prefer_i8, self.wire_fp4),
            min_bytes,
        )
        .is_some()
    }

    /// True when single-shot `sum_mhc` handles `(rows, dim, wire, kind)`.
    pub(crate) fn one_ok(&self, rows: usize, dim: usize, wire: DType, kind: MhcKind) -> bool {
        let align = if kind == MhcKind::PostMix { 16 } else { 128 };
        if !self.enable
            || rows == 0
            || !dim.is_multiple_of(align)
            || !matches!(wire, DType::F32 | DType::Bf16 | DType::Fp8)
        {
            return false;
        }
        let Some(len) = rows.checked_mul(dim) else {
            return false;
        };
        if u32::try_from(len).is_err() || len > wire_chunk(wire) {
            return false;
        }
        let wbytes = wire_bytes(len, wire);
        if wbytes > self.one_max_bytes {
            return false;
        }
        if wire == DType::Fp8 && self.wire_fp4 > 0 && wbytes >= self.cross[1] {
            return false;
        }
        !self.ce_handles(len, wire)
    }

    /// True when `reduce_scatter_mhc` handles `(rows, dim, wire)`.
    pub(crate) fn rs_ok(&self, rows: usize, dim: usize, wire: DType) -> bool {
        if !self.enable || !matches!(wire, DType::F32 | DType::Bf16 | DType::Fp8) {
            return false;
        }
        if wire == DType::Fp8 && (self.wire_fp4 > 0 || self.wire_i8) {
            return false;
        }
        let Some(len) = rows.checked_mul(dim) else {
            return false;
        };
        let Some(total) = len.checked_mul(self.ranks as usize) else {
            return false;
        };
        if self.ce_handles(total, wire) {
            return false;
        }
        rs_step(rows, dim, wire, false).is_some()
    }
}

/// Device addresses and lane metadata for P2P mHC launches.
#[derive(Clone, Copy, Debug)]
pub struct P2pDev {
    pub areas: u64,
    pub counters: u64,
    pub fault: u64,
    pub seq: u64,
    pub timeout_ticks: u64,
    pub active_lane: u8,
}

/// Lazy-compiled fused P2P+mHC kernel cache and internal scratch buffers.
pub struct P2pMhc<D: Device> {
    cfg: P2pMhcCfg,
    flat: Option<String>,
    kernels: HashMap<u32, D::Kernel>,
    scratch: Option<DeviceBuffer<D>>,
    rs_buf: Option<(DeviceBuffer<D>, usize)>,
    rs_retired: Vec<DeviceBuffer<D>>,
    seen: u64,
}

impl<D: Device> P2pMhc<D> {
    /// Creates an empty lazy cache for P2P mHC epilogues.
    pub fn new(mut cfg: P2pMhcCfg) -> Self {
        cfg.enable = cfg.enable && D::BACKEND == Gpu::Cuda && cfg.ranks >= 2;
        cfg.units = cfg.units.max(1);
        Self {
            cfg,
            flat: None,
            kernels: HashMap::new(),
            scratch: None,
            rs_buf: None,
            rs_retired: Vec::new(),
            seen: 0,
        }
    }

    /// Whether fused `reduce_scatter_mhc` handles `(rows, dim, wire)`.
    pub fn supports_rs(&self, rows: usize, dim: usize, wire: DType, broken: bool) -> bool {
        !broken && self.cfg.rs_ok(rows, dim, wire)
    }

    /// Reserves device scratch for aliased `reduce_scatter_mhc` output redirect.
    pub fn prep_rs_scratch(&mut self, ctx: &D, bytes: usize, broken: bool) -> Result<(), Error> {
        if !self.cfg.enable || broken || bytes == 0 {
            return Ok(());
        }
        if self.rs_buf.as_ref().is_some_and(|(_, n)| *n >= bytes) {
            return Ok(());
        }
        let buf = DeviceBuffer::alloc(ctx, bytes)?;
        if let Some((old, _)) = self.rs_buf.replace((buf, bytes)) {
            self.rs_retired.push(old);
        }
        Ok(())
    }

    /// Returns reserved redirect scratch pointer if at least `bytes`.
    pub fn rs_scratch(&self, bytes: usize, broken: bool) -> Option<u64> {
        if !self.cfg.enable || broken || bytes == 0 {
            return None;
        }
        self.rs_buf
            .as_ref()
            .filter(|(_, n)| *n >= bytes)
            .map(|(b, _)| b.device_ptr())
    }

    /// Frees retired redirect scratch once graphs are cleared.
    pub fn reclaim_scratch(&mut self, ctx: &D) -> Result<(), Error> {
        if !self.rs_retired.is_empty() {
            ctx.finish()?;
            self.rs_retired.clear();
        }
        Ok(())
    }

    /// Flattens `p2p_mhc.cu` with `mhc_common` and shared epilogue.
    pub(crate) fn flatten_source(mhc_common: &str) -> Result<String, Error> {
        let opt = Options {
            backend: Backend::Cuda,
            remote_kv: false,
            marks: false,
        };
        let inc = |name: &str| match name {
            "mhc_common.cuh" => Some(mhc_common.to_string()),
            "arx_mhc_epilogue.cuh" => Some(MHC_EPILOGUE.to_string()),
            _ => None,
        };
        Ok(flatten("p2p_mhc.cu", P2P_MHC_SOURCE, &inc, &opt)?.text)
    }

    /// Lazy-compiles requested P2P mHC epilogue kernels in `mask`.
    pub fn prep(
        &mut self,
        ctx: &D,
        mut mask: u64,
        mhc_common: &str,
        broken: bool,
    ) -> Result<(), Error> {
        if !self.cfg.enable || broken || mask == 0 || backend::<D>()? != Backend::Cuda {
            return Ok(());
        }
        let (mut need_sc, mut todo) = (false, Vec::new());
        while mask != 0 {
            let bit = mask.trailing_zeros();
            mask &= mask - 1;
            let Some(spec) = mhc_spec(bit) else { continue };
            need_sc |= spec.2;
            if !self.kernels.contains_key(&bit) {
                todo.push((bit, spec));
            }
        }
        if need_sc && self.scratch.is_none() {
            let buf = DeviceBuffer::alloc(ctx, mhc_scratch_bytes(self.cfg.units))?;
            buf.zero()?;
            ctx.finish()?;
            self.scratch = Some(buf);
        }
        if todo.is_empty() {
            return Ok(());
        }
        let flat = match self.flat.as_deref() {
            Some(text) => text,
            None => self.flat.insert(Self::flatten_source(mhc_common)?).as_str(),
        };
        let max_bytes = if self.cfg.max_bytes == 0 {
            MAX_FLOATS * 4
        } else {
            self.cfg.max_bytes
        };
        let prefix = if self.cfg.shm {
            format!("#define P2P_SHM true\n#define P2P_MAX_BYTES {max_bytes}ull\n")
        } else {
            format!("#define P2P_MAX_BYTES {max_bytes}ull\n")
        };
        for (bit, (entry, call, _)) in todo {
            let src = format_unit(&prefix, flat, &entry, &call);
            let kernel = ctx.compile(&src, &entry)?;
            self.kernels.insert(bit, kernel);
        }
        Ok(())
    }

    fn cap_grid(&self, grid: u32, lane: u8) -> u32 {
        let cap = if lane != 0 {
            (self.cfg.units / 6).clamp(4, 16)
        } else {
            self.cfg.units
        };
        grid.clamp(1, cap)
    }

    fn report_once(&mut self, bit: u32, op: &str, a: &MhcSum, grid: u32, comm: u32) {
        let flag = 1u64 << bit;
        if self.seen & flag != 0 {
            return;
        }
        self.seen |= flag;
        let w = match a.wire {
            DType::Fp8 => "fp8",
            DType::Bf16 => "bf16",
            _ => "f32",
        };
        eprintln!(
            "rank {}: {op} p2p_mhc (wire {w}, grid {grid}, comm {comm}, rows {}, dim {})",
            self.cfg.rank, a.rows, a.dim
        );
    }

    fn fire(
        &mut self,
        ctx: &D,
        dev: P2pDev,
        op: u8,
        a: MhcSum,
        cfg: (u32, u32, u32),
        pdl: bool,
    ) -> Result<bool, Error>
    where
        D: Launch<Kernel = <D as Device>::Kernel>,
    {
        let (step_r, lanes, grid) = cfg;
        let bm = mhc_bit(op, a.kind, a.wire, !a.w_bf16);
        if bm == 0 || (a.kind != MhcKind::PostMix && self.scratch.is_none()) {
            return Ok(false);
        }
        let bit = bm.trailing_zeros();
        let Some(kernel) = self.kernels.get(&bit) else {
            return Ok(false);
        };
        let sc_p = self.scratch.as_ref().map_or(0, DeviceBuffer::device_ptr);
        let head = [dev.areas, dev.counters, dev.fault, dev.seq, 0, 0];
        let dev_args = MhcDevArgs::from_sum(
            head,
            &a,
            (sc_p, dev.timeout_ticks),
            (step_r, self.cfg.units),
            [self.cfg.rank, self.cfg.ranks, lanes],
        );
        let mut args = KernelArgs::new();
        args.bytes(mhc_dev_bytes(&dev_args));
        overlap(ctx, pdl);
        ctx.launch(kernel, (grid, 1, 1), (THREADS, 1, 1), 0, &mut args)?;
        let tag = if op == MHC_OP_ONE {
            "all_reduce"
        } else {
            "reduce_scatter"
        };
        self.report_once(bit, tag, &a, grid, lanes & 0xFFFF);
        Ok(true)
    }

    /// Launches fused single-shot P2P all-reduce + 4-stream mHC, or declines.
    pub fn launch_one(&mut self, ctx: &D, dev: P2pDev, a: MhcSum, pdl: bool) -> Result<bool, Error>
    where
        D: Launch<Kernel = <D as Device>::Kernel>,
    {
        if !self.cfg.one_ok(a.rows, a.dim, a.wire, a.kind) {
            return Ok(false);
        }
        let len = a.rows * a.dim;
        let lb = (len * 2) as u64;
        let safe = ranges_disjoint(a.out_hyper, lb * 4, a.from, lb)
            && (a.out_pre == 0 || ranges_disjoint(a.out_pre, lb, a.from, lb))
            && (a.out_proj == 0 || ranges_disjoint(a.out_proj, a.rows as u64 * 96, a.from, lb));
        let units = self.cfg.units;
        let raw_grid = mhc_grid(a.kind, a.rows, a.dim, units, units);
        let grid = self.cap_grid(raw_grid, dev.active_lane);
        let comm = comm_grid(
            wire_bytes(len, a.wire),
            self.cfg.cross[0],
            self.cfg.large_grid,
            self.cfg.collect_grid,
            grid,
        );
        let lanes = comm | if safe { 0 } else { STAGED_SELF_BIT };
        self.fire(ctx, dev, MHC_OP_ONE, a, (0, lanes, grid), pdl)
    }

    /// Launches fused P2P reduce-scatter + 4-stream mHC, or declines.
    pub fn launch_rs(&mut self, ctx: &D, dev: P2pDev, a: MhcSum, pdl: bool) -> Result<bool, Error>
    where
        D: Launch<Kernel = <D as Device>::Kernel>,
    {
        let align = if a.kind == MhcKind::PostMix { 16 } else { 128 };
        if (a.from & 15) != 0
            || !a.dim.is_multiple_of(align)
            || !self.cfg.rs_ok(a.rows, a.dim, a.wire)
        {
            return Ok(false);
        }
        let Some(step_r) = rs_step(a.rows, a.dim, a.wire, a.kind != MhcKind::PostMix) else {
            return Ok(false);
        };
        let units = self.cfg.units;
        let raw_grid = mhc_grid(a.kind, step_r, a.dim, units, units);
        let grid = self.cap_grid(raw_grid, dev.active_lane);
        let comm = comm_grid(
            wire_bytes(step_r * a.dim, a.wire),
            self.cfg.cross[0],
            self.cfg.large_grid,
            self.cfg.collect_grid,
            grid,
        );
        self.fire(ctx, dev, MHC_OP_RS, a, (step_r as u32, comm, grid), pdl)
    }
}
