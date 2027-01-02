//! Intel fused all-reduce consumers and the residency they lean on.

use super::{
    AddNorm, COLLECT_GRID_BYTES, DType, Device, Error, HcPostSum, KernelArgs, Launch, MAX_BYTES,
    P2p, SLOT_BYTES, Schedule, io_sched, pick, resolved_grids, wire_bytes,
};
use tessera_gpukit::backend::Backend as Gpu;
use tessera_lower::Knobs;
pub(crate) use tessera_p2p_ce::p2p_util::{
    Peers, fused_by_wire, hc_post_fusable, intel_sched, norm_flags, wire_code,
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
    flat: &str,
) -> String {
    let mut out = format!("#define P2P_THREADS {threads}\n");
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

/// Selects effective wire dtype for uneven `gather_parts`.
pub(crate) fn pick_gather_wire(
    mode: u8,
    req: tessera_mem::DType,
    bf16: bool,
    widths: &[usize],
    has_bf16: bool,
    has_fp8: bool,
) -> tessera_mem::DType {
    use tessera_mem::DType;
    if mode >= 2 && req == DType::Fp8 && has_fp8 && widths.iter().all(|&w| w.is_multiple_of(16)) {
        DType::Fp8
    } else if bf16
        || (mode >= 1
            && matches!(req, DType::Bf16 | DType::Fp8)
            && has_bf16
            && widths.iter().all(|&w| w.is_multiple_of(4)))
    {
        DType::Bf16
    } else {
        DType::F32
    }
}

/// Launches column-wise gather with the chosen wire dtype.
pub(crate) fn launch_gather<D>(
    p: &mut P2p<D>,
    from: u64,
    to: u64,
    shape: (u32, u32, u32, u32),
    wire: DType,
    bf16: bool,
) -> Result<(), Error>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    let (part, total, rows, my_off) = shape;
    let part_bytes = wire_bytes(part as usize, wire);
    let collect = wire_bytes(total as usize, wire) >= COLLECT_GRID_BYTES;
    let (sched, grid, mut args) = p.prepare((part_bytes, part_bytes), (from, to), collect, bf16)?;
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

/// Bytes in one rank's IPC area.
pub(crate) const fn area_bytes(ranks: u32) -> usize {
    ack_offset(ranks) + 4096
}

/// Ack array offset in one rank's IPC area.
pub(crate) const fn ack_offset(ranks: u32) -> usize {
    2 * ranks as usize * SLOT_BYTES
}

/// Opens `P2pCe` when enabled by knobs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn open_ce<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    ctx: &D,
    resolved: &P2pKnobs,
    table: [u64; super::MAX_RANKS],
    (areas, p2p_seq): (u64, u64),
    (rank, ranks): (u32, u32),
    shm: bool,
) -> Result<Option<tessera_p2p_ce::P2pCe<D>>, Error> {
    let (ce_on, min_bytes, prefer_i8, ring_mode, ce_grid) = resolved.ce;
    if !ce_on {
        return Ok(None);
    }
    tessera_p2p_ce::P2pCe::open(
        ctx,
        tessera_p2p_ce::CeConfig {
            table,
            areas,
            p2p_seq,
            base_seq: super::BASE,
            max_bytes: MAX_BYTES,
            slot_bytes: SLOT_BYTES,
            ack_off: ack_offset(ranks) as u64,
            rank,
            ranks,
            grid: ce_grid.map_or(ctx.platform().units as u32, |g| g as u32),
            min_bytes,
            prefer_i8,
            wire_fp4: resolved.wire_fp4,
            ring_mode,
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
) -> Result<Option<tessera_p2p_ce::P2pSmI8<D>>, Error> {
    if !resolved.wire_i8 {
        return Ok(None);
    }
    tessera_p2p_ce::P2pSmI8::open(ctx, rank, ranks, threads, grid)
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
        sm.try_reduce_scatter(c, ptrs, (from, to), s, wire, bf16, t)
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
        sm.try_gather_rows(c, ptrs, (from, to), s, wire, bf16, t)
    })
}

/// Touched byte ranges in one peer area, with lengths.
pub(crate) fn touched_ranges(nr: u32, bytes: usize) -> Vec<(usize, usize)> {
    let payload = bytes.min(MAX_BYTES);
    // Each entry is an (offset, bytes) span.
    let mut out = Vec::with_capacity(2 * nr as usize * 2 + 1);
    for par in 0..2usize {
        for src in 0..nr as usize {
            let base = (par * nr as usize + src) * SLOT_BYTES;
            out.push((base, payload));
            // Tail flag, size/ag words and the <=3 float remainder.
            out.push((base + MAX_BYTES, 4096));
        }
    }
    out.push((ack_offset(nr), 4096));
    out
}

/// `touched_ranges` widened to `page` multiples, then coalesced.
pub(crate) fn resident_ranges(nr: u32, bytes: usize, page: usize) -> Vec<(usize, usize)> {
    let page = page.max(1);
    // Allocation pads the area to this page, bounding all ranges.
    let limit = area_bytes(nr).next_multiple_of(page);
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for (off, len) in touched_ranges(nr, bytes) {
        // A zero one-shot cap skips its payload prefix.
        if len == 0 {
            continue;
        }
        let start = off - off % page;
        let end = (off + len).next_multiple_of(page).min(limit);
        match spans.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => spans.push((start, end)),
        }
    }
    spans
        .into_iter()
        .map(|(start, end)| (start, end - start))
        .collect()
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

/// Fused consumer report kinds, after the five sum schedules.
pub(super) const FUSED_ADD_NORM: u64 = 5;
pub(super) const FUSED_HC_POST: u64 = 6;

/// Report kind names: sum schedules, then fused consumers.
const PATH_NAMES: [&str; 7] = [
    "fanout",
    "rounds",
    "butterfly",
    "scatter",
    "one_shot",
    "one_shot+sum_add_norm",
    "one_shot+hc_post",
];

const WIRE_NAMES: [&str; 4] = ["f32", "bf16", "f16", "fp8"];

/// Report kind of the sum schedule in `sched`.
pub(super) fn sched_kind(sched: u32) -> u64 {
    match sched & 7 {
        kind @ 1..=4 => u64::from(kind),
        _ => 0,
    }
}

/// Wire name for the log line.
fn wire_name(wire: DType) -> &'static str {
    WIRE_NAMES[wire_code(wire)]
}

/// Marks report code `code`, true when new to this rank.
fn seen_once(seen: &mut u64, code: u64) -> bool {
    debug_assert!(code < 64, "report code {code} overflows seen_paths");
    let bit = 1u64 << code;
    if *seen & bit != 0 {
        return false;
    }
    *seen |= bit;
    true
}

/// Reports each sum path of report `kind` once per rank.
pub(super) fn report_path(
    seen: &mut u64,
    rank: u32,
    kind: u64,
    io_bf16: bool,
    wire: DType,
    grid: u32,
    n: u32,
) -> bool {
    let code = (kind << 3) | (u64::from(io_bf16) << 2) | (wire_code(wire) as u64);
    if !seen_once(seen, code) {
        return false;
    }
    let io = if io_bf16 { "bf16" } else { "f32" };
    let (path, wire) = (PATH_NAMES[kind as usize], wire_name(wire));
    eprintln!("rank {rank}: all_reduce p2p_{io} {path} (wire {wire}, grid {grid}, elems {n})");
    true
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
