//! Direct GPU-to-GPU all-reduce over IPC and SM stores.

use std::time::{Duration, Instant};
use tessera_device::{Options, flatten};
use tessera_engine_comm::{Error as CommError, Transport};
use tessera_gpukit::backend::{Backend as Gpu, OnGpu, dispatch};
use tessera_gpukit::device::{Device, DeviceBuffer, cached_context, overlap};
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_lower::Knobs;
use tessera_mem::DType;
use tessera_p2p_ce::{
    DEFAULT_MHC_ONE_MAX, DEFAULT_MIN_BYTES as CE_MIN_BYTES,
    DEFAULT_RING_MIN_BYTES as CE_RING_MIN_BYTES, P2pCe, P2pDev, P2pMhc, P2pSmI8,
};
use tessera_resident::{Error, Status, backend};
use tessera_run::{AddNorm, HcPostSum, MhcSum, Sum};

mod area;
#[cfg(all(test, target_os = "linux"))]
mod area_test;
mod fused;
#[cfg(test)]
mod fused_test;
mod schedule;
#[cfg(target_os = "linux")]
mod shm;

use area::Area;
pub use fused::sum_plan;
use fused::{FUSED_MAX_WIDTH, P2pKnobs};
pub(crate) use fused::{
    HC_POST_BF16_ENTRY, HC_POST_ENTRY, ONE_SHOT_MAX, SUM_NORM_BF16_ENTRY, SUM_NORM_ENTRY,
    VERIFY_ONE_SHOT_MAX, ack_offset_for, area_bytes_for, fast_sched, fast_sync_sched, intel_sched,
    intel_source, lean_sched, resident_payload, resident_ranges_for, resolve_knobs, source,
    wire_code,
};
pub use schedule::Schedule;
pub(crate) use schedule::pick;

const ENTRY: &str = "tessera_p2p_sum";
const MOVE_ENTRY: &str = "tessera_p2p_move_fwd";
const GATHER_ENTRY: &str = "tessera_p2p_gather";
const GATHER_ROWS_ENTRY: &str = "tessera_p2p_gather_rows";
const RS_ENTRY: &str = "tessera_p2p_rs";

/// Maximum ranks in one P2P group.
const MAX_RANKS: usize = 8;
/// Floats per chunk. Larger sums loop over chunks.
const MAX_FLOATS: usize = 4 << 20;
/// Wide chunk float count on >= 48 GiB CUDA.
const WIDE_MAX_FLOATS: usize = 6 << 20;
/// Minimum GPU VRAM to enable 24 MiB P2P slots.
const WIDE_MIN_VRAM: u64 = 48 << 30;
pub(crate) const MAX_BYTES: usize = MAX_FLOATS * 4;

fn wire_chunk_for(max_floats: usize, wire: DType) -> usize {
    match wire {
        DType::Fp8 => (max_floats / 2) * 7,
        DType::Bf16 | DType::F16 => max_floats * 2 - 16,
        _ => max_floats,
    }
}

fn wire_chunk(wire: DType) -> usize {
    wire_chunk_for(MAX_FLOATS, wire)
}

pub(crate) const fn slot_bytes_for(max_floats: usize) -> usize {
    max_floats * 4 + 4096
}

/// Wire bytes sent per rank for `elems` in `wire`.
pub(crate) const fn wire_bytes(elems: usize, wire: DType) -> usize {
    match wire {
        DType::Fp8 => elems + elems.div_ceil(16) * 2,
        DType::Bf16 | DType::F16 => elems * 2,
        _ => elems * 4,
    }
}
/// Slot stride: max payload plus a fixed tail page.
#[cfg(all(test, target_os = "linux"))]
pub(crate) const SLOT_BYTES: usize = MAX_BYTES + 4096;
/// Byte threshold switching from fan-out to pairwise rounds.
pub(crate) const CROSSOVER: usize = 24 << 10;
/// Byte threshold switching multi-rank sums to reduce-scatter and all-gather.
const SCATTER_CROSSOVER: usize = 256 << 10;

const BASE: u64 = 3;
const RING: usize = 4;
const CNT_STRIDE: usize = MAX_RANKS + 2;
const MAX_THREADS: u32 = 256;
/// Bit flag in `sched` selecting BF16 input and output buffers.
const SCHED_IO_BF16: u32 = 8;

/// Sets the BF16 io bit in `sched` for BF16 buffers.
pub(crate) const fn io_sched(sched: u32, bf16: bool) -> u32 {
    if bf16 { sched | SCHED_IO_BF16 } else { sched }
}

/// Payload bytes where `Auto` leaves fan-out, then picks scatter.
pub(crate) const CROSS: [usize; 2] = [CROSSOVER, SCATTER_CROSSOVER];

tessera_lower::knob_table! {
    kernel "p2p_sum";
    threads = MAX_THREADS as usize, knob 32..=1024;
    grid, knob 1..=128, unset;
    collect_grid, knob 1..=128, unset;
    min_blocks, knob 1..=16, unset;
    crossover = CROSS[0], knob 0..=MAX_BYTES as u64;
    scatter_crossover = CROSS[1], knob 0..=MAX_BYTES as u64;
    intel_spins = INTEL_SPINS, knob 1..=usize::MAX as u64;
    one_shot_max_bytes = ONE_SHOT_MAX, knob 0..=MAX_BYTES as u64;
    one_shot_max_bytes = VERIFY_ONE_SHOT_MAX, chip "0xe223";
    resident = 1, knob 0..=1;
    sum_add_norm = 1, knob 0..=1;
    hc_post_sum = 1, knob 0..=1;
    fused_max_width = FUSED_MAX_WIDTH, knob 1..=MAX_BYTES as u64;
    intel_lean_sum = 0, knob 0..=1;
    intel_lean_sum = 1, chip "0xe223";
    intel_p2p_fast = 0, knob 0..=1;
    intel_p2p_fast = 1, chip "0xe223";
    intel_p2p_fast_sync = 0, knob 0..=1;
    intel_p2p_fast_sync = 1, chip "0xe223";
    p2p_ce = 0, knob 0..=1;
    p2p_ce_bytes = CE_MIN_BYTES, knob 0..=MAX_BYTES as u64;
    p2p_ce_i8 = 1, knob 0..=1;
    p2p_ce_ring = 1, knob 0..=1;
    p2p_ce_ring_bytes = CE_RING_MIN_BYTES, knob 0..=MAX_BYTES as u64;
    p2p_ce_grid, knob 1..=(u32::MAX / 256) as u64, unset;
    gather_wire = 2, knob 0..=2;
    wire_fp4 = 0, knob ["off", "e2m1", "rfp4", "lm4", "lm6"];
    wire_i8 = 0, knob 0..=1;
    fuse_mhc = 1, knob 0..=1;
    mhc_one_max_bytes = DEFAULT_MHC_ONE_MAX, knob 0..=MAX_BYTES as u64;
}
pub(crate) fn resolved_grids(resolved: &P2pKnobs, units: u32) -> (u32, u32) {
    let units = units.max(1);
    let large_grid = resolved.grid.map_or(LARGE_GRID, |g| g as u32).min(units);
    let collect_grid = resolved
        .collect_grid
        .or(resolved.grid)
        .map_or((units / 2).clamp(LARGE_GRID, COLLECT_GRID_MAX), |g| {
            g as u32
        })
        .min(units);
    (large_grid, collect_grid)
}

pub(crate) const LARGE_GRID: u32 = 16;
const COLLECT_GRID_MAX: u32 = 64;
const COLLECT_GRID_BYTES: usize = 1 << 20;
/// Ranks may still load when the first sum starts.
const TIMEOUT: Duration = Duration::from_secs(120);
/// Default Intel spin budget per wait.
pub(crate) const INTEL_SPINS: usize = 5_000_000;

/// Kernel timeout units: Intel counts spins, others count timer ticks.
pub(crate) fn spin_limit(intel: bool, ticks: f64, spins: u64) -> u64 {
    if intel {
        spins
    } else {
        (TIMEOUT.as_secs_f64() * ticks) as u64
    }
}

/// GPU all-reduce over IPC or mapped host memory.
pub struct P2p<D: Device> {
    ctx: D,
    /// Per-wire kernels, indexed by `wire_code`.
    sum_kernels: [D::Kernel; 4],
    move_fwd: D::Kernel,
    gather_kernel: D::Kernel,
    gather_bf16_kernel: Option<D::Kernel>,
    gather_fp8_kernel: Option<D::Kernel>,
    gather_rows_kernels: [D::Kernel; 4],
    fp4_sum_kernel: Option<D::Kernel>,
    rs_kernels: [D::Kernel; 4],
    /// Fused all-reduce consumers, absent when the backend lacks one.
    sum_norm_kernel: Option<D::Kernel>,
    sum_norm_bf16_kernel: Option<D::Kernel>,
    hc_post_kernel: Option<D::Kernel>,
    hc_post_bf16_kernel: Option<D::Kernel>,
    area: Area<D>,
    areas: DeviceBuffer<D>,
    counters: DeviceBuffer<D>,
    fault: DeviceBuffer<D>,
    seq: DeviceBuffer<D>,
    rank: u32,
    ranks: u32,
    threads: u32,
    large_grid: u32,
    collect_grid: u32,
    cross: [usize; 2],
    one_shot_max: usize,
    /// Whether the fused norm / hc-post consumers are enabled.
    fused_norm: bool,
    fused_hc_post: bool,
    /// Widest row the fused norm caches in registers.
    fused_max_width: usize,
    timeout_ticks: u64,
    schedule: Schedule,
    has_pdl: bool,
    pdl: bool,
    timed: bool,
    last: [u64; 2],
    /// Distinct sum paths already reported for this rank.
    seen_paths: u64,
    broken: bool,
    lean_sum: bool,
    p2p_fast: bool,
    p2p_fast_sync: bool,
    p2p_ce: Option<P2pCe<D>>,
    sm_i8: Option<P2pSmI8<D>>,
    mhc: P2pMhc<D>,
    gather_wire: u8,
    max_floats: usize,
}

/// How long drop waits for peers' final acks.
const DRAIN: Duration = Duration::from_secs(2);

impl<D: Device> Drop for P2p<D> {
    fn drop(&mut self) {
        let _ = self.ctx.finish();
        if self.broken {
            return;
        }
        let mut seq_raw = [0u8; 8];
        if self.seq.read_bytes(&mut seq_raw).is_err() {
            return;
        }
        let seq = u64::from_ne_bytes(seq_raw);
        if seq <= BASE {
            return;
        }
        let want = seq - 1;
        let stride = if D::BACKEND == Gpu::Intel { 8 } else { 1 };
        let offset = ack_offset_for(self.ranks, slot_bytes_for(self.max_floats));
        let mut raw = vec![0u8; self.ranks as usize * stride * 8];
        let start = Instant::now();
        while start.elapsed() < DRAIN {
            match &self.area {
                Area::Ipc { buffer, .. } => {
                    let ptr = buffer.device_ptr() + offset as u64;
                    if self.ctx.download(ptr, &mut raw).is_err() {
                        break;
                    }
                }
                #[cfg(target_os = "linux")]
                Area::Shm(area) => area.read_acks(&mut raw),
            }
            let (chunks, _) = raw.as_chunks::<8>();
            let done = (0..self.ranks as usize)
                .all(|p| p == self.rank as usize || u64::from_ne_bytes(chunks[p * stride]) >= want);
            if done {
                break;
            }
            std::thread::sleep(Duration::from_micros(100));
        }
    }
}

fn bytes_of<T: Copy>(values: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
}

impl<D> P2p<D>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    /// Opens direct P2P on `ctx`, exchanging IPC handles over `boot`.
    pub fn on(ctx: &D, boot: &mut dyn Transport, knobs: &Knobs) -> Result<Self, Error> {
        let (rank, ranks) = (boot.rank(), boot.ranks());
        if ranks < 2 || ranks as usize > MAX_RANKS || rank >= ranks {
            let what = format!("p2p rank {rank} of {ranks} (supports 2..={MAX_RANKS})");
            return Err(Error::Comm(CommError::Fit(what)));
        }
        let resolved = resolve_knobs(knobs, &ctx.platform().arch);
        let local_wide = D::BACKEND == Gpu::Cuda && ctx.platform().memory >= WIDE_MIN_VRAM;
        let votes = boot.exchange(&[u8::from(local_wide)])?;
        let wide = local_wide
            && votes.len() == ranks as usize
            && votes.iter().all(|v| v.as_slice() == [1]);
        let max_floats = if wide { WIDE_MAX_FLOATS } else { MAX_FLOATS };
        let mut table = [0u64; MAX_RANKS];
        let area = Area::open(ctx, boot, &resolved, max_floats, &mut table)?;
        // All ranks must choose the same transport.
        let local = Self::build(ctx, rank, ranks, resolved, max_floats, area, table);
        area::agree(boot, local, "peer p2p setup failed")
    }

    fn build(
        ctx: &D,
        rank: u32,
        ranks: u32,
        resolved: P2pKnobs,
        max_floats: usize,
        area: Area<D>,
        table: [u64; MAX_RANKS],
    ) -> Result<Self, Error> {
        let shm = !matches!(area, Area::Ipc { .. });
        let limit = ctx.platform().limits.group_threads as u32;
        let threads = (limit.min(resolved.threads) & !31).max(32);
        let (large_grid, collect_grid) = resolved_grids(&resolved, ctx.platform().units as u32);
        let cross = resolved.cross;
        let (text, fp4_text, flags): (String, Option<String>, &[&str]) = if D::BACKEND == Gpu::Intel
        {
            (intel_source(), None, &["-cl-std=CL2.0"])
        } else {
            let options = Options::plain(backend::<D>()?);
            let mut flat = flatten("p2p.kernel", &source(), &|_| None, &options)?.text;
            if shm {
                flat.insert_str(0, "#define P2P_SHM true\n");
            }
            let base = fused::format_source(threads, resolved.min_blocks, 0, max_floats, &flat);
            let fp4 = (resolved.wire_fp4 > 0).then(|| {
                fused::format_source(
                    threads,
                    resolved.min_blocks,
                    resolved.wire_fp4,
                    max_floats,
                    &flat,
                )
            });
            (base, fp4, &[])
        };
        let compile = |entry: &str| {
            if flags.is_empty() {
                ctx.compile(&text, entry)
            } else {
                ctx.compile_with(&text, entry, flags)
            }
        };
        let compile_wide = |entry: &str| match fp4_text.as_deref() {
            Some(src) => ctx.compile(src, entry),
            None => compile(entry),
        };
        // `wire_code` order. Wide quads take fp8 from the fp4 source.
        let quad = |base: &str, wide: bool| -> Result<[<D as Device>::Kernel; 4], Error> {
            let fp8 = format!("{base}_fp8");
            Ok([
                compile(base)?,
                compile(&format!("{base}_bf16"))?,
                compile(&format!("{base}_fp16"))?,
                if wide {
                    compile_wide(&fp8)?
                } else {
                    compile(&fp8)?
                },
            ])
        };
        let sum_kernels = quad(ENTRY, false)?;
        let move_fwd = compile(MOVE_ENTRY)?;
        let gather_kernel = compile(GATHER_ENTRY)?;
        let (gather_bf16_kernel, gather_fp8_kernel) = if D::BACKEND != Gpu::Intel {
            (
                Some(compile(fused::GATHER_BF16_ENTRY)?),
                Some(compile(fused::GATHER_FP8_ENTRY)?),
            )
        } else {
            (None, None)
        };
        let gather_rows_kernels = quad(GATHER_ROWS_ENTRY, true)?;
        let fp4_sum_kernel = fp4_text
            .as_deref()
            .map(|src| ctx.compile(src, &format!("{ENTRY}_fp8")))
            .transpose()?;
        let rs_kernels = quad(RS_ENTRY, true)?;
        // A compile failure leaves the unfused path in place.
        let (sum_norm_kernel, sum_norm_bf16_kernel, hc_post_kernel, hc_post_bf16_kernel) =
            if D::BACKEND == Gpu::Intel {
                let best = |entry: &'static str| match compile(entry) {
                    Ok(kernel) => Some(kernel),
                    Err(e) => {
                        eprintln!("rank {rank}: p2p fused kernel {entry} unavailable: {e}");
                        None
                    }
                };
                (
                    best(SUM_NORM_ENTRY),
                    best(SUM_NORM_BF16_ENTRY),
                    best(HC_POST_ENTRY),
                    best(HC_POST_BF16_ENTRY),
                )
            } else {
                (None, None, None, None)
            };

        let areas = DeviceBuffer::alloc(ctx, size_of_val(&table))?;
        areas.write_bytes(bytes_of(&table))?;
        let counters_bytes =
            RING * CNT_STRIDE * size_of::<u32>() + RING * 2 * MAX_RANKS * size_of::<u64>();
        let counters = DeviceBuffer::alloc(ctx, counters_bytes)?;
        counters.zero()?;
        let fault = DeviceBuffer::alloc(ctx, size_of::<u32>())?;
        fault.zero()?;
        let seq = DeviceBuffer::alloc(ctx, size_of::<u64>() + crate::TIMING_BYTES)?;
        seq.zero()?;
        ctx.upload(seq.device_ptr(), &BASE.to_ne_bytes())?;
        let timeout_ticks = spin_limit(
            D::BACKEND == Gpu::Intel,
            ctx.ticks(),
            resolved.intel_spins as u64,
        );

        let max_bytes = max_floats * 4;
        let ptrs = (areas.device_ptr(), seq.device_ptr());
        let p2p_ce = fused::open_ce(ctx, &resolved, table, ptrs, (rank, ranks), max_bytes, shm)?;
        let sm_i8 = fused::open_sm_i8(
            ctx,
            &resolved,
            rank,
            ranks,
            threads,
            collect_grid,
            max_bytes,
        )?;
        let mhc = fused::open_mhc(
            ctx,
            &resolved,
            (rank, ranks),
            (large_grid, collect_grid),
            max_bytes,
            (shm, p2p_ce.is_some()),
        );

        Ok(P2p {
            ctx: ctx.clone(),
            sum_kernels,
            move_fwd,
            gather_kernel,
            gather_bf16_kernel,
            gather_fp8_kernel,
            gather_rows_kernels,
            fp4_sum_kernel,
            rs_kernels,
            sum_norm_kernel,
            sum_norm_bf16_kernel,
            hc_post_kernel,
            hc_post_bf16_kernel,
            area,
            areas,
            counters,
            fault,
            seq,
            rank,
            ranks,
            threads,
            large_grid,
            collect_grid,
            cross,
            one_shot_max: resolved.one_shot_max,
            fused_norm: resolved.sum_add_norm,
            fused_hc_post: resolved.hc_post_sum,
            fused_max_width: resolved.fused_max_width,
            timeout_ticks,
            schedule: Schedule::Auto,
            has_pdl: ctx.platform().limits.pdl,
            pdl: false,
            timed: false,
            last: [0; 2],
            seen_paths: 0,
            broken: false,
            lean_sum: !shm && resolved.lean_sum,
            p2p_fast: !shm && resolved.p2p_fast,
            p2p_fast_sync: !shm && resolved.p2p_fast_sync,
            p2p_ce,
            sm_i8,
            mhc,
            gather_wire: resolved.gather_wire,
            max_floats,
        })
    }

    /// Overrides the schedule for tests and benchmarks.
    #[cfg(any(feature = "cuda", feature = "rocm", feature = "intel"))]
    pub fn with_schedule(mut self, schedule: Schedule) -> Self {
        self.schedule = schedule;
        self
    }

    fn read_seq(&self) -> Result<u64, Error> {
        let mut raw = [0u8; 8];
        self.ctx.download(self.seq.device_ptr(), &mut raw)?;
        Ok(u64::from_ne_bytes(raw))
    }

    /// Plans one launch. `collect` picks the collect grid.
    fn prepare(
        &mut self,
        (bytes, scatter_bytes): (usize, usize),
        (from, to): (u64, u64),
        collect: bool,
        bf16: bool,
    ) -> Result<(u32, u32, KernelArgs), Error> {
        let hint = if collect {
            self.collect_grid
        } else {
            self.large_grid
        };
        let (sched, grid) = self.plan_launch(bytes, scatter_bytes, Some(hint))?;
        let mut args = KernelArgs::new();
        args.device_ptr(self.areas.device_ptr())
            .device_ptr(self.counters.device_ptr())
            .device_ptr(self.fault.device_ptr())
            .device_ptr(self.seq.device_ptr())
            .u64(from)
            .u64(to);
        Ok((io_sched(sched, bf16), grid, args))
    }

    /// Picks `(sched, grid)` for one payload.
    fn plan_launch(
        &self,
        bytes: usize,
        scatter_bytes: usize,
        large_grid: Option<u32>,
    ) -> Result<(u32, u32), Error> {
        if self.broken {
            return Err(Error::Plan("an earlier p2p sum failed".into()));
        }
        let (mut sched, mut grid) =
            pick(bytes, scatter_bytes, self.ranks, self.schedule, self.cross);
        if D::BACKEND == Gpu::Intel {
            let auto = self.schedule == Schedule::Auto;
            (sched, grid) = intel_sched(auto, sched, grid, self.ranks, bytes, self.one_shot_max);
        }
        if grid > 1 {
            grid = large_grid.unwrap_or(grid);
            if self.ctx.active_lane() != 0 {
                let cap = if bytes <= (1 << 20) {
                    4
                } else if bytes <= (2 << 20) {
                    8
                } else {
                    (self.ctx.platform().units as u32 / 6).clamp(4, 16)
                };
                grid = grid.min(cap);
            }
        }
        sched = lean_sched(sched, grid, self.lean_sum);
        sched = fast_sched(sched, grid, self.ranks, self.p2p_fast);
        sched = fast_sync_sched(sched, grid, self.ranks, self.p2p_fast_sync);
        Ok((sched, grid))
    }

    fn finish_launch(
        &self,
        kernel: &<D as Device>::Kernel,
        sched: u32,
        grid: u32,
        mut args: KernelArgs,
    ) -> Result<(), Error> {
        args.u32(self.ranks)
            .u32(self.rank)
            .u32(sched)
            .u64(self.timeout_ticks);
        overlap(&self.ctx, self.pdl);
        Ok(self
            .ctx
            .launch(kernel, (grid, 1, 1), (self.threads, 1, 1), 0, &mut args)?)
    }

    fn launch_sum(
        &mut self,
        from: u64,
        to: u64,
        n: u32,
        wire: DType,
        bf16: bool,
    ) -> Result<(), Error> {
        let elems = n as usize;
        if fused::ce_sum(self, (from, to), elems, wire, bf16)? {
            return Ok(());
        }
        let elem_bytes = if bf16 { 2 } else { 4 };
        let wbytes = wire_bytes(elems, wire);
        let total_bytes = u64::from(n) * elem_bytes as u64;
        let collect = self.ranks >= 3
            && (self.ranks != 4 || D::BACKEND != Gpu::Intel)
            && wbytes >= COLLECT_GRID_BYTES;
        let src = crate::stage_forward_overlap(
            &self.ctx,
            &self.move_fwd,
            (
                self.threads,
                self.pdl,
                elems > wire_chunk_for(self.max_floats, wire),
            ),
            (from, to, total_bytes),
        )?;
        let (sched, grid, mut args) =
            self.prepare((elems * elem_bytes, wbytes), (src, to), collect, bf16)?;
        args.u32(n);
        let kind = fused::sched_kind(sched);
        fused::report_path(&mut self.seen_paths, self.rank, kind, bf16, wire, grid, n);
        let kernel = match &self.fp4_sum_kernel {
            Some(k) if wire == DType::Fp8 && (sched & 7) == 3 && elems.is_multiple_of(16) => k,
            _ => &self.sum_kernels[wire_code(wire)],
        };
        self.finish_launch(kernel, sched, grid, args)
    }

    fn launch_rs(
        &mut self,
        from: u64,
        to: u64,
        slice: (u32, u32, u32),
        wire: DType,
        bf16: bool,
    ) -> Result<(), Error> {
        if fused::ce_rs(self, (from, to), slice, wire, bf16)? {
            return Ok(());
        }
        let (start, len, total) = slice;
        let even = len > 0
            && u64::from(start) == u64::from(self.rank) * u64::from(len)
            && u64::from(len) * u64::from(self.ranks) == u64::from(total);
        let elem_bytes = if bf16 { 2 } else { 4 };
        let bytes = if even { len as usize } else { total as usize } * elem_bytes;
        let collect = bytes >= COLLECT_GRID_BYTES;
        let (sched, grid, mut args) = self.prepare((bytes, bytes), (from, to), collect, bf16)?;
        args.u32(start).u32(len).u32(total);
        self.finish_launch(&self.rs_kernels[wire_code(wire)], sched, grid, args)
    }

    fn launch_gather_rows(
        &mut self,
        from: u64,
        to: u64,
        slice: (u32, u32, u32),
        bytes: usize,
        wire: DType,
        bf16: bool,
    ) -> Result<(), Error> {
        if fused::ce_gr(self, (from, to), slice, wire, bf16)? {
            return Ok(());
        }
        let (start, part, limit) = slice;
        let collect = bytes >= COLLECT_GRID_BYTES;
        let (sched, grid, mut args) = self.prepare((bytes, bytes), (from, to), collect, bf16)?;
        args.u32(start).u32(part).u32(limit);
        let kernel = &self.gather_rows_kernels[wire_code(wire)];
        self.finish_launch(kernel, sched, grid, args)
    }

    fn gather_typed(
        &mut self,
        from: u64,
        to: u64,
        shape: (usize, usize, usize, usize),
        wire: DType,
        (bf16, even): (bool, bool),
    ) -> Result<bool, tessera_run::Error> {
        let (part, total, rows, my_off) = shape;
        self.check_alive()?;
        let wire = fused::effective_gather_wire(wire, bf16, self.p2p_ce.is_some());
        let max_cols = wire_chunk_for(self.max_floats, wire);
        let fits = rows > 0
            && part > 0
            && total > 0
            && part.is_multiple_of(rows)
            && total.is_multiple_of(rows)
            && total / rows <= max_cols
            && my_off <= total / rows - part / rows;
        if !fits {
            return Ok(false);
        }
        let (Ok(part), Ok(total), Ok(rows), Ok(my_off)) = (
            u32::try_from(part),
            u32::try_from(total),
            u32::try_from(rows),
            u32::try_from(my_off),
        ) else {
            return Ok(false);
        };
        fused::launch_gather(
            self,
            from,
            to,
            (part, total, rows, my_off),
            wire,
            (bf16, even),
        )
        .map_err(|e| tessera_run::Error::Sums(Box::new(e)))?;
        Ok(true)
    }

    /// Even-width gather: every rank sends `part` over `rows`.
    fn gather_even(
        &mut self,
        (from, to): (u64, u64),
        (part, total, rows): (usize, usize, usize),
        bf16: bool,
    ) -> Result<bool, tessera_run::Error> {
        if rows == 0 || !part.is_multiple_of(rows) || part * self.ranks as usize != total {
            return Ok(false);
        }
        let my_off = self.rank as usize * (part / rows);
        let wire = if bf16 { DType::Bf16 } else { DType::F32 };
        self.gather_typed(from, to, (part, total, rows, my_off), wire, (bf16, true))
    }

    fn check_alive(&self) -> Result<(), tessera_run::Error> {
        if self.broken {
            return Err(tessera_run::Error::Sums(Box::new(Error::Plan(
                "an earlier p2p sum failed".into(),
            ))));
        }
        Ok(())
    }

    fn check_wire(&self, wire: DType) -> Result<(), tessera_run::Error> {
        if !self.carries(wire) {
            return Err(tessera_run::Error::Wire(wire));
        }
        self.check_alive()
    }

    fn sum_typed(
        &mut self,
        from: u64,
        to: u64,
        len: usize,
        wire: DType,
        bf16: bool,
    ) -> Result<(), tessera_run::Error> {
        self.check_wire(wire)?;
        let n = u32::try_from(len).map_err(|_| tessera_run::Error::SumTooLong(len))?;
        if n == 0 {
            return Ok(());
        }
        self.launch_sum(from, to, n, wire, bf16)
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }

    fn run_mhc(&mut self, args: MhcSum, rs: bool) -> Result<bool, tessera_run::Error> {
        self.check_wire(args.wire)?;
        if self.schedule != Schedule::Auto {
            return Ok(false);
        }
        let dev = P2pDev {
            areas: self.areas.device_ptr(),
            counters: self.counters.device_ptr(),
            fault: self.fault.device_ptr(),
            seq: self.seq.device_ptr(),
            timeout_ticks: self.timeout_ticks,
            active_lane: self.ctx.active_lane(),
        };
        let out = if rs {
            self.mhc.launch_rs(&self.ctx, dev, args, self.pdl)
        } else {
            self.mhc.launch_one(&self.ctx, dev, args, self.pdl)
        };
        out.map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }

    fn status(&mut self) -> Result<(), Error> {
        self.ctx.finish()?;
        let mut raw = [0u8; 4];
        self.fault.read_bytes(&mut raw)?;
        let code = u32::from_ne_bytes(raw);
        if code != 0 {
            self.broken = true;
            return Err(Error::Fault {
                code: Status(code),
                pool: 0,
                ordinal: self.read_seq().unwrap_or(BASE),
            });
        }
        Ok(())
    }
}

impl<D> Sum for P2p<D>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    // Peer GPUs read each other over the host's PCIe.
    fn shares_bus(&self) -> bool {
        true
    }

    fn sum(
        &mut self,
        src: u64,
        dst: u64,
        elems: usize,
        wire: DType,
    ) -> Result<(), tessera_run::Error> {
        self.sum_typed(src, dst, elems, wire, false)
    }

    fn wire(&self) -> DType {
        DType::Bf16
    }

    fn sum_bf16(
        &mut self,
        from: u64,
        to: u64,
        len: usize,
        wire: DType,
    ) -> Result<bool, tessera_run::Error> {
        self.sum_typed(from, to, len, wire, true)?;
        Ok(true)
    }

    fn carries(&self, wire: DType) -> bool {
        matches!(wire, DType::F32 | DType::Bf16 | DType::F16 | DType::Fp8)
    }

    fn sum_add_norm(&mut self, args: AddNorm) -> Result<bool, tessera_run::Error> {
        if !self.carries(args.wire) {
            return Err(tessera_run::Error::Wire(args.wire));
        }
        fused::launch_sum_add_norm(self, args).map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }

    fn sum_hc_post(&mut self, args: HcPostSum) -> Result<bool, tessera_run::Error> {
        if !self.carries(args.wire) {
            return Err(tessera_run::Error::Wire(args.wire));
        }
        fused::launch_hc_post(self, args).map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }

    fn sum_mhc(&mut self, args: MhcSum) -> Result<bool, tessera_run::Error> {
        self.run_mhc(args, false)
    }
    fn reduce_scatter_mhc(&mut self, args: MhcSum) -> Result<bool, tessera_run::Error> {
        self.run_mhc(args, true)
    }
    fn supports_rs_mhc(&self, rows: usize, dim: usize, wire: DType) -> bool {
        self.schedule == Schedule::Auto && self.mhc.supports_rs(rows, dim, wire, self.broken)
    }
    fn prep_mhc(&mut self, mask: u64) -> Result<(), tessera_run::Error> {
        self.mhc
            .prep(&self.ctx, mask, tessera_cuda_mhc::MHC_COMMON, self.broken)
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }
    fn prep_rs_scratch(&mut self, bytes: usize) -> Result<(), tessera_run::Error> {
        self.mhc
            .prep_rs_scratch(&self.ctx, bytes, self.broken)
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }
    fn rs_scratch(&self, bytes: usize) -> Option<u64> {
        self.mhc.rs_scratch(bytes, self.broken)
    }
    fn reclaim_scratch(&mut self) -> Result<(), tessera_run::Error> {
        self.mhc
            .reclaim_scratch(&self.ctx)
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }

    fn gather(
        &mut self,
        from: u64,
        to: u64,
        part: usize,
        total: usize,
        rows: usize,
    ) -> Result<bool, tessera_run::Error> {
        self.gather_even((from, to), (part, total, rows), false)
    }

    fn gather_parts(&mut self, op: tessera_run::GatherOp<'_>) -> Result<bool, tessera_run::Error> {
        let rank = self.rank as usize;
        if op.widths.len() != self.ranks as usize || op.widths[rank] * op.rows != op.part {
            return Ok(false);
        }
        let wire = fused::pick_gather_wire(
            self.gather_wire,
            op.wire,
            op.bf16,
            op.widths,
            self.gather_bf16_kernel.is_some(),
            self.gather_fp8_kernel.is_some(),
        );
        let my_off: usize = op.widths[..rank].iter().sum();
        let even = op.widths.iter().all(|&w| w == op.widths[0]);
        let shape = (op.part, op.total, op.rows, my_off);
        self.gather_typed(op.from, op.to, shape, wire, (op.bf16, even))
    }

    fn gather_bf16(
        &mut self,
        from: u64,
        to: u64,
        part: usize,
        total: usize,
        rows: usize,
    ) -> Result<bool, tessera_run::Error> {
        self.gather_even((from, to), (part, total, rows), true)
    }

    fn reduce_scatter(&mut self, op: tessera_run::SliceOp) -> Result<bool, tessera_run::Error> {
        self.check_wire(op.wire)?;
        if op.total == 0 {
            return Ok(true);
        }
        if op.start > op.total || op.len > op.total - op.start {
            return Ok(false);
        }
        let (Ok(start), Ok(len), Ok(total)) = (
            u32::try_from(op.start),
            u32::try_from(op.len),
            u32::try_from(op.total),
        ) else {
            return Ok(false);
        };
        self.launch_rs(op.from, op.to, (start, len, total), op.wire, op.bf16)
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))?;
        Ok(true)
    }

    fn gather_rows(&mut self, op: tessera_run::SliceOp) -> Result<bool, tessera_run::Error> {
        self.check_wire(op.wire)?;
        let (from, to, start, part, total, wire) =
            (op.from, op.to, op.start, op.len, op.total, op.wire);
        if total == 0 {
            return Ok(false);
        }
        let ranks = self.ranks as usize;
        let even = part > 0 && start == self.rank as usize * part && part * ranks == total;
        if !even && (total > wire_chunk_for(self.max_floats, wire) || (part == 0 && start == 0)) {
            return Ok(false);
        }
        let limit = if even { part } else { 1 };
        let (Ok(start_u), Ok(part_u), Ok(limit_u)) = (
            u32::try_from(start),
            u32::try_from(part),
            u32::try_from(limit),
        ) else {
            return Ok(false);
        };
        let bytes = total * if op.bf16 { 2 } else { 4 };
        self.launch_gather_rows(from, to, (start_u, part_u, limit_u), bytes, wire, op.bf16)
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))?;
        Ok(true)
    }

    fn capturable(&self) -> bool {
        true
    }

    fn set_pdl(&mut self, on: bool) {
        self.pdl = on && self.has_pdl;
    }

    fn check(&mut self) -> Result<(), tessera_run::Error> {
        self.status()
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }

    fn timing(&mut self, on: bool) {
        if self.timed != on {
            self.timed = on;
            crate::write_timed(&self.ctx, self.seq.device_ptr() + 8, on);
        }
    }

    fn spent(&mut self) -> Result<Option<[f64; 2]>, tessera_run::Error> {
        if !self.timed || D::BACKEND == Gpu::Intel {
            return Ok(None);
        }
        crate::read_ticks(&self.ctx, self.seq.device_ptr() + 16, &mut self.last)
            .map(Some)
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }
}

struct Start<'a>(&'a mut dyn Transport, &'a Knobs);

impl OnGpu for Start<'_> {
    type Out = Result<Box<dyn Sum>, Error>;

    fn on<D: Device + Launch<Kernel = <D as Device>::Kernel>>(self) -> Self::Out {
        Ok(Box::new(P2p::on(cached_context::<D>()?, self.0, self.1)?))
    }
}

/// Direct P2P sums on the GPU `gpu` names.
pub fn open(
    gpu: Option<Gpu>,
    boot: &mut dyn Transport,
    knobs: &Knobs,
) -> Result<Box<dyn Sum>, Error> {
    #[cfg(feature = "ax8860")]
    if gpu == Some(Gpu::Ax8860) {
        return crate::axccl::open(boot);
    }
    let gpu = gpu.filter(|b| b.persistent() || *b == Gpu::Intel);
    dispatch(gpu, Start(boot, knobs)).unwrap_or_else(|_| {
        Err(Error::Plan(
            "p2p needs a CUDA, ROCm, Intel or NPU GPU".into(),
        ))
    })
}
