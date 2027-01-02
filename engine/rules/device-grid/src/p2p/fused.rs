//! Intel fused all-reduce consumers and the residency they lean on.

use super::{
    AddNorm, COLLECT_GRID_BYTES, DType, Device, Error, HcPostSum, KernelArgs, Launch, P2p,
    Schedule, io_sched, pick, resolved_grids, wire_bytes,
};
use tessera_gpukit::backend::Backend as Gpu;
use tessera_lower::Knobs;
pub(crate) use tessera_p2p_ce::p2p_util::{
    FUSED_ADD_NORM, FUSED_HC_POST, Peers, ack_offset_for, area_bytes_for, fused_by_wire,
    hc_post_fusable, intel_sched, norm_flags, pick_gather_wire, report_path, resident_ranges_for,
    sched_kind, seen_once, wire_code,
};

const KERNEL: &str = include_str!("p2p.kernel");
const RFP4: &str = include_str!("rfp4.kernel");
const OPS: &str = include_str!("ops.kernel");
const OPS_U4: &str = include_str!("ops_u4.kernel");
const SCATTER: &str = include_str!("scatter.kernel");
const COLLECT: &str = include_str!("collect.kernel");
const GATHER: &str = include_str!("gather.kernel");
const INTEL: &str = include_str!("intel.kernel");
const ONESHOT: &str = include_str!("oneshot.kernel");
const NORM: &str = include_str!("norm.kernel");

/// Full P2P kernel source combining sum and collective kernels.
pub(crate) fn source() -> String {
    format!(
        "{KERNEL}\n{}\n{RFP4}\n{OPS}\n{SCATTER}\n{COLLECT}\n{GATHER}",
        tessera_p2p_ce::FP4_CODEC
    )
}

/// Prepends compile-time defines for P2P kernels.
pub(crate) fn format_source(
    threads: u32,
    min_blocks: Option<usize>,
    wire_fp4: u8,
    max_floats: usize,
    flat: &str,
) -> String {
    let mut out = format!("#define P2P_THREADS {threads}\n#define P2P_MAX_FLOATS {max_floats}u\n");
    if let Some(mb) = min_blocks {
        out.push_str(&format!("#define P2P_MIN_BLOCKS {mb}\n"));
    }
    if wire_fp4 > 0 {
        out.push_str(&format!("#define P2P_FP4_WIRE {wire_fp4}\n"));
    }
    out.push_str(flat);
    out
}

/// Full Intel OpenCL P2P kernel source.
pub(crate) fn intel_source() -> String {
    format!("{INTEL}\n{OPS_U4}\n{OPS}\n{ONESHOT}\n{SCATTER}\n{COLLECT}\n{GATHER}\n{NORM}")
}

pub(crate) const SUM_NORM_ENTRY: &str = "tessera_p2p_sum_norm";
pub(crate) const SUM_NORM_BF16_ENTRY: &str = "tessera_p2p_sum_norm_bf16";
pub(crate) const HC_POST_ENTRY: &str = "tessera_p2p_hc_post";
pub(crate) const HC_POST_BF16_ENTRY: &str = "tessera_p2p_hc_post_bf16";
pub(crate) const GATHER_BF16_ENTRY: &str = "tessera_p2p_gather_bf16";
pub(crate) const GATHER_FP8_ENTRY: &str = "tessera_p2p_gather_fp8";

/// Effective gather wire dtype after `p2p_ce` Fp8 downgrade.
pub(crate) const fn effective_gather_wire(wire: DType, bf16: bool, has_p2p_ce: bool) -> DType {
    match (wire, has_p2p_ce) {
        (DType::Fp8, true) if bf16 => DType::Bf16,
        (DType::Fp8, true) => DType::F32,
        _ => wire,
    }
}

/// Launches column-wise gather with the chosen wire dtype.
pub(crate) fn launch_gather<D>(
    p: &mut P2p<D>,
    from: u64,
    to: u64,
    shape: (u32, u32, u32, u32),
    wire: DType,
    (bf16, even): (bool, bool),
) -> Result<(), Error>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    let (part, total, rows, my_off) = shape;
    let pb = wire_bytes(part as usize, wire);
    let collect = wire_bytes(total as usize, wire) >= COLLECT_GRID_BYTES;
    let (sched, grid, mut args) = p.prepare((pb, pb), (from, to), collect, bf16)?;
    let sched = sched | if even { SCHED_EVEN_GATHER } else { 0 };
    args.u32(part).u32(total).u32(rows).u32(my_off);
    let kernel = match wire {
        DType::Fp8 => p.gather_fp8_kernel.as_ref().unwrap_or(&p.gather_kernel),
        DType::Bf16 if !bf16 => p.gather_bf16_kernel.as_ref().unwrap_or(&p.gather_kernel),
        _ => &p.gather_kernel,
    };
    p.finish_launch(kernel, sched, grid, args)
}

/// Rank-local launch knobs and group-wide schedule thresholds.
pub(crate) struct P2pKnobs {
    pub threads: u32,
    pub grid: Option<usize>,
    pub collect_grid: Option<usize>,
    pub min_blocks: Option<usize>,
    pub cross: [usize; 2],
    pub intel_spins: usize,
    pub one_shot_max: usize,
    pub resident: bool,
    pub sum_add_norm: bool,
    pub hc_post_sum: bool,
    pub fused_max_width: usize,
    pub lean_sum: bool,
    pub p2p_fast: bool,
    pub p2p_fast_sync: bool,
    pub ce: (bool, usize, bool, bool, Option<usize>),
    pub ce_ring_bytes: usize,
    pub gather_wire: u8,
    pub wire_fp4: u8,
    pub wire_i8: bool,
    pub fuse_mhc: bool,
    pub mhc_one_max: usize,
}

/// Chip-scoped knobs and one-shot cap. Protocols stay group-wide.
pub(crate) fn resolve_knobs(knobs: &Knobs, arch: &str) -> P2pKnobs {
    let scoped = crate::chip_knobs(knobs, arch);
    let local = super::Tune::of(&scoped);
    let group = super::Tune::of(knobs);
    P2pKnobs {
        threads: local.threads() as u32,
        grid: local.grid(),
        collect_grid: local.collect_grid(),
        min_blocks: local.min_blocks(),
        cross: [group.crossover(), group.scatter_crossover()],
        intel_spins: local.intel_spins(),
        one_shot_max: local.one_shot_max_bytes(),
        resident: local.resident() != 0,
        // Fusion changes the wire protocol, so it stays group-wide.
        sum_add_norm: group.sum_add_norm() != 0,
        hc_post_sum: group.hc_post_sum() != 0,
        fused_max_width: group.fused_max_width(),
        lean_sum: local.intel_lean_sum() != 0,
        p2p_fast: local.intel_p2p_fast() != 0,
        p2p_fast_sync: local.intel_p2p_fast_sync() != 0,
        ce: (
            group.p2p_ce() != 0,
            group.p2p_ce_bytes(),
            group.p2p_ce_i8() != 0,
            group.p2p_ce_ring() != 0,
            local.p2p_ce_grid(),
        ),
        ce_ring_bytes: group.p2p_ce_ring_bytes(),
        gather_wire: group.gather_wire() as u8,
        wire_fp4: group.wire_fp4() as u8,
        wire_i8: group.wire_i8() != 0,
        fuse_mhc: group.fuse_mhc() != 0,
        mhc_one_max: group.mhc_one_max_bytes(),
    }
}

/// Payload bytes where Intel Auto picks a one-shot push sum.
pub(crate) const ONE_SHOT_MAX: usize = 16 << 10;
/// 16 rows of 6144 f32 columns.
pub(crate) const VERIFY_ONE_SHOT_MAX: usize = 16 * 6144 * 4;

/// Bit flag in `sched` marking equal column widths across ranks.
pub(crate) const SCHED_EVEN_GATHER: u32 = 16;

/// Bit flag in `sched` selecting the lean one-shot diet.
pub(crate) const SCHED_LEAN_SUM: u32 = 32;

/// Bit flag in `sched` selecting the fast one-shot path.
pub(crate) const SCHED_FAST_OS: u32 = 64;

/// Bit flag in `sched` selecting fast one-shot sync.
pub(crate) const SCHED_FAST_SYNC: u32 = 128;

/// Adds the lean bit to a single-CTA one-shot `sched` word.
pub(crate) const fn lean_sched(sched: u32, grid: u32, on: bool) -> u32 {
    if on && grid == 1 && sched & 7 == 4 {
        sched | SCHED_LEAN_SUM
    } else {
        sched
    }
}

/// Adds the fast bit to a four-rank one-shot `sched`.
pub(crate) const fn fast_sched(sched: u32, grid: u32, ranks: u32, on: bool) -> u32 {
    if on && grid == 1 && ranks == 4 && sched & 7 == 4 {
        sched | SCHED_FAST_OS
    } else {
        sched
    }
}

/// Adds the fast-sync bit when fast and lean both hold.
pub(crate) const fn fast_sync_sched(sched: u32, grid: u32, ranks: u32, on: bool) -> u32 {
    let both = SCHED_FAST_OS | SCHED_LEAN_SUM;
    if on && grid == 1 && ranks == 4 && sched & both == both {
        sched | SCHED_FAST_SYNC
    } else {
        sched
    }
}

/// Widest row the fused-norm path serves.
pub(crate) const FUSED_MAX_WIDTH: usize = 3072;

/// Payload prefix made resident per peer slot at import.
pub(crate) const fn resident_payload(one_shot_max: usize) -> usize {
    2 * one_shot_max
}

/// Opens `P2pCe` when enabled by knobs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn open_ce<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    ctx: &D,
    resolved: &P2pKnobs,
    table: [u64; super::MAX_RANKS],
    (areas, p2p_seq): (u64, u64),
    (rank, ranks): (u32, u32),
    max_bytes: usize,
    shm: bool,
) -> Result<Option<tessera_p2p_ce::P2pCe<D>>, Error> {
    let (ce_on, min_bytes, prefer_i8, ring_mode, ce_grid) = resolved.ce;
    if !ce_on {
        return Ok(None);
    }
    let slot_bytes = max_bytes + 4096;
    tessera_p2p_ce::P2pCe::open(
        ctx,
        tessera_p2p_ce::CeConfig {
            table,
            areas,
            p2p_seq,
            base_seq: super::BASE,
            max_bytes,
            slot_bytes,
            ack_off: ack_offset_for(ranks, slot_bytes) as u64,
            rank,
            ranks,
            grid: ce_grid.map_or(ctx.platform().units as u32, |g| g as u32),
            min_bytes,
            prefer_i8,
            wire_fp4: resolved.wire_fp4,
            ring_mode,
            ring_min_bytes: resolved.ce_ring_bytes,
            shm,
        },
    )
}

/// Opens `P2pSmI8` when enabled by knobs.
pub(crate) fn open_sm_i8<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    ctx: &D,
    resolved: &P2pKnobs,
    rank: u32,
    ranks: u32,
    threads: u32,
    grid: u32,
    max_bytes: usize,
) -> Result<Option<tessera_p2p_ce::P2pSmI8<D>>, Error> {
    if !resolved.wire_i8 {
        return Ok(None);
    }
    tessera_p2p_ce::P2pSmI8::open(ctx, rank, ranks, threads, grid, max_bytes)
}

/// Builds the lazy P2P mHC epilogue cache from resolved knobs.
pub(crate) fn open_mhc<D: Device>(
    ctx: &D,
    resolved: &P2pKnobs,
    (rank, ranks): (u32, u32),
    (large_grid, collect_grid): (u32, u32),
    max_bytes: usize,
    (shm, has_ce): (bool, bool),
) -> tessera_p2p_ce::P2pMhc<D> {
    tessera_p2p_ce::P2pMhc::new(tessera_p2p_ce::P2pMhcCfg {
        enable: resolved.fuse_mhc,
        rank,
        ranks,
        units: ctx.platform().units as u32,
        large_grid,
        collect_grid,
        cross: resolved.cross,
        one_max_bytes: resolved.mhc_one_max,
        max_bytes,
        shm,
        wire_fp4: resolved.wire_fp4,
        wire_i8: resolved.wire_i8,
        ce: has_ce.then_some((resolved.ce.1, resolved.ce.2)),
    })
}

/// Capture the WAR drain with its producer.
pub(super) fn finish_ce(
    hit: bool,
    drain: impl FnOnce() -> Result<(), Error>,
) -> Result<bool, Error> {
    if hit {
        drain()?;
    }
    Ok(hit)
}

fn try_sm_i8<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    p2p: &P2p<D>,
    run: impl FnOnce(&tessera_p2p_ce::P2pSmI8<D>, &D, (u64, u64, u64, u64), u64) -> Result<bool, Error>,
) -> Result<bool, Error> {
    let (Some(sm), Schedule::Auto) = (&p2p.sm_i8, p2p.schedule) else {
        return Ok(false);
    };
    let ptrs = (
        p2p.areas.device_ptr(),
        p2p.counters.device_ptr(),
        p2p.fault.device_ptr(),
        p2p.seq.device_ptr(),
    );
    run(sm, &p2p.ctx, ptrs, p2p.timeout_ticks)
}

fn try_ce<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    p2p: &mut P2p<D>,
    (op, bit): (&str, u64),
    wire: DType,
    elems: usize,
    run: impl FnOnce(&tessera_p2p_ce::P2pCe<D>, &D, u64, u64) -> Result<bool, Error>,
) -> Result<bool, Error> {
    let (Some(ce), Schedule::Auto) = (&p2p.p2p_ce, p2p.schedule) else {
        return Ok(false);
    };
    let fault = p2p.fault.device_ptr();
    let hit = run(ce, &p2p.ctx, fault, p2p.timeout_ticks)?;
    if hit && seen_once(&mut p2p.seen_paths, bit) {
        eprintln!(
            "rank {}: {op} p2p_ce (wire {}, elems {elems})",
            p2p.rank,
            ce.wire_name(wire)
        );
    }
    finish_ce(hit, || ce.drain_war(&p2p.ctx, fault, p2p.timeout_ticks))
}

/// Dispatches `all_reduce` to `p2p_ce` when enabled.
pub(crate) fn ce_sum<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    p2p: &mut P2p<D>,
    (from, to): (u64, u64),
    elems: usize,
    wire: DType,
    bf16: bool,
) -> Result<bool, Error> {
    try_ce(p2p, ("all_reduce", 56), wire, elems, |ce, c, f, t| {
        ce.try_all_reduce(c, from, to, elems, wire, bf16, f, t)
    })
}

/// Dispatches `reduce_scatter` to `p2p_ce` or `P2pSmI8` when enabled.
pub(crate) fn ce_rs<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    p2p: &mut P2p<D>,
    (from, to): (u64, u64),
    (start, len, total): (u32, u32, u32),
    wire: DType,
    bf16: bool,
) -> Result<bool, Error> {
    let s = (start as usize, len as usize, total as usize);
    if try_ce(p2p, ("reduce_scatter", 57), wire, s.2, |ce, c, f, t| {
        ce.try_reduce_scatter(c, from, to, s, wire, bf16, f, t)
    })? {
        return Ok(true);
    }
    try_sm_i8(p2p, |sm, c, ptrs, t| {
        sm.try_reduce_scatter(c, ptrs, (from, to), s, wire, bf16, p2p.pdl, t)
    })
}

/// Dispatches `gather_rows` to `p2p_ce` or `P2pSmI8` when enabled.
pub(crate) fn ce_gr<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    p2p: &mut P2p<D>,
    (from, to): (u64, u64),
    (start, part, limit): (u32, u32, u32),
    wire: DType,
    bf16: bool,
) -> Result<bool, Error> {
    if limit != part {
        return Ok(false);
    }
    let s = (
        start as usize,
        part as usize,
        part as usize * p2p.ranks as usize,
    );
    if try_ce(p2p, ("gather_rows", 58), wire, s.2, |ce, c, f, t| {
        ce.try_gather_rows(c, from, to, s, wire, bf16, f, t)
    })? {
        return Ok(true);
    }
    try_sm_i8(p2p, |sm, c, ptrs, t| {
        sm.try_gather_rows(c, ptrs, (from, to), s, wire, bf16, p2p.pdl, t)
    })
}

/// Rank 0 Auto sum plan, for host checks.
pub fn sum_plan(
    knobs: &Knobs,
    arch: &str,
    backend: Gpu,
    ranks: u32,
    len: usize,
    wire: DType,
    bf16: bool,
) -> (u32, u32) {
    let resolved = resolve_knobs(knobs, arch);
    let (large_grid, collect_grid) = resolved_grids(&resolved, ranks);
    let bytes = len * if bf16 { 2 } else { 4 };
    let wbytes = wire_bytes(len, wire);
    let use_collect =
        ranks >= 3 && (ranks != 4 || backend != Gpu::Intel) && wbytes >= COLLECT_GRID_BYTES;
    let grid_hint = if use_collect {
        collect_grid
    } else {
        large_grid
    };
    let (mut sched, mut grid) = pick(bytes, wbytes, ranks, Schedule::Auto, resolved.cross);
    if backend == Gpu::Intel {
        (sched, grid) = intel_sched(true, sched, grid, ranks, bytes, resolved.one_shot_max);
    }
    if grid > 1 {
        grid = grid_hint;
    }
    (sched, grid)
}

/// Plans and launches a single-CTA fused all-reduce consumer.
#[allow(clippy::too_many_arguments)]
fn launch_fused_one<D>(
    p: &mut P2p<D>,
    kernel: Option<<D as Device>::Kernel>,
    fused_id: u64,
    len: usize,
    io_bf16: bool,
    wire: DType,
    push_args: impl FnOnce(&mut KernelArgs),
) -> Result<bool, Error>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    let wbytes = super::wire_bytes(len, wire);
    if wbytes > super::wire_chunk(wire) {
        return Ok(false);
    }
    let Some(kernel) = kernel else {
        return Ok(false);
    };
    let bytes = len * if io_bf16 { 2 } else { 4 };
    let (sched, grid) = p.plan_launch(bytes, wbytes, Some(1))?;
    // The fused consumer is one CTA, so one-shot qualifies.
    if sched & 7 != 4 || grid != 1 {
        return Ok(false);
    }
    let mut args = KernelArgs::new();
    args.device_ptr(p.areas.device_ptr())
        .device_ptr(p.counters.device_ptr())
        .device_ptr(p.fault.device_ptr())
        .device_ptr(p.seq.device_ptr());
    push_args(&mut args);
    report_path(
        &mut p.seen_paths,
        p.rank,
        fused_id,
        io_bf16,
        wire,
        1,
        len as u32,
    );
    p.finish_launch(&kernel, io_sched(sched, io_bf16), 1, args)?;
    Ok(true)
}

/// Queues fused all-reduce plus add and RMS norm, or declines.
pub(super) fn launch_sum_add_norm<D>(p: &mut P2p<D>, a: AddNorm) -> Result<bool, Error>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    if !p.fused_norm
        || p.broken
        || a.weight == 0
        || a.ar_round_bf16
        || a.resid_bf16 != a.io_bf16
        || a.out_bf16 != a.io_bf16
        || a.save_bf16 != a.io_bf16
    {
        return Ok(false);
    }
    let Some(len) = a.rows.checked_mul(a.width) else {
        return Ok(false);
    };
    if a.rows == 0
        || a.width == 0
        || !matches!(a.wire, DType::F32 | DType::Bf16)
        || !a.width.is_multiple_of(4)
        || a.width > p.fused_max_width
    {
        return Ok(false);
    }
    let bytes = len * if a.io_bf16 { 2 } else { 4 };
    let overlaps = |ptr: u64| ptr < a.from + bytes as u64 && a.from < ptr + bytes as u64;
    if overlaps(a.out) || a.save.is_some_and(overlaps) {
        return Ok(false);
    }
    let kernel = fused_by_wire(&p.sum_norm_kernel, &p.sum_norm_bf16_kernel, a.wire).cloned();
    launch_fused_one(p, kernel, FUSED_ADD_NORM, len, a.io_bf16, a.wire, |args| {
        args.u64(a.from)
            .u64(a.resid)
            .u64(a.weight)
            .u64(a.out)
            .u64(a.save.unwrap_or(0))
            .u32(a.rows as u32)
            .u32(a.width as u32)
            .u32(a.eps.to_bits())
            .u32(norm_flags(a.w_bf16, a.plus_one));
    })
}

/// Queues the fused all-reduce + hyper-connection post-mix, or declines.
pub(super) fn launch_hc_post<D>(p: &mut P2p<D>, a: HcPostSum) -> Result<bool, Error>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    if !p.fused_hc_post || p.broken || !hc_post_fusable(&a) {
        return Ok(false);
    }
    let Some(len) = a.rows.checked_mul(a.hidden) else {
        return Ok(false);
    };
    let kernel = fused_by_wire(&p.hc_post_kernel, &p.hc_post_bf16_kernel, a.wire).cloned();
    launch_fused_one(p, kernel, FUSED_HC_POST, len, a.io_bf16, a.wire, |args| {
        args.u64(a.from)
            .u64(a.hyper)
            .u64(a.inj)
            .u64(a.out)
            .u32(a.rows as u32)
            .u32(a.hc as u32)
            .u32(a.hidden as u32)
            .u32(u32::from(a.flags));
    })
}
