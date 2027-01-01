//! Dual-root RoCE all-reduce over pinned memory and a host proxy.

use std::time::Duration;
use tessera_device::{Options, flatten};
use tessera_engine_comm::{ArxLink, ArxMem};
use tessera_gpukit::backend::{Backend as Gpu, OnGpu};
use tessera_gpukit::device::{Device, DeviceBuffer, cached_context, overlap};
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_lower::Knobs;
use tessera_mem::DType;
use tessera_registry::progress::{Progress, Unit};
use tessera_resident::{Error, backend, persistent};
use tessera_run::{AddNorm, DirectStage, GatherOp, SliceOp, SplitSum, Sum};

mod chunk;
use chunk::{
    LANES_RING_BIT, LANES_SINGLE_BIT, MAX_RANKS, THREADS, fp4_bytes, fp4_elems, fp4_send_fit,
    one_shot_elems, pipe_align, pipe_step, send_fit, slot, sum_chunk_fit, use_single_cta,
    wire_bytes, wire_elems,
};
pub(crate) use chunk::{
    MULTI_LANE_BYTES, PIPE_GATHER_BYTES, SINGLE_CTA_BYTES, TWO_RANK_BYTES, default_single_lane,
    default_two_shot, prefers_two_shot, sum_chunk, use_pipe_gather, use_single_lane,
};
#[cfg(test)]
pub(crate) use chunk::{SINGLE_LANE_BYTES, TWO_SHOT_BYTES};
mod split;
use split::{
    AgShape, Fp4Kernels, NormKernels, SplitKernels, ag_shape, balanced_part, compile_pair,
    compile_tail, kernel_count,
};

const KERNEL: &str = include_str!("arx.cu");
const SPLIT_KERNEL: &str = include_str!("arx_split.cu");
const SELF_COPY: &str = include_str!("self_copy.cuh");
const WIRE: &str = include_str!("arx_wire.cuh");
const SPLIT: &str = include_str!("split.cuh");
const RS: &str = include_str!("rs.cuh");

/// Resolves an `#include` name for the ARX CUDA kernels.
pub fn include(name: &str) -> Option<String> {
    match name {
        "fp4_codec.kernel" => Some(format!(
            "#if defined(ARX_FP4_WIRE)\nusing namespace tessera;\n{}\n#endif",
            tessera_p2p_ce::FP4_CODEC
        )),
        "self_copy.cuh" => Some(SELF_COPY.to_string()),
        "arx_wire.cuh" => Some(WIRE.to_string()),
        "split.cuh" => Some(SPLIT.to_string()),
        "rs.cuh" => Some(RS.to_string()),
        _ => None,
    }
}

/// Returns the ARX kernel source and its included headers.
#[cfg(feature = "cuda")]
pub fn source() -> (&'static str, &'static str, &'static str, &'static str) {
    (KERNEL, SELF_COPY, WIRE, SPLIT)
}

/// Returns the split-phase ARX CUDA source.
#[cfg(feature = "cuda")]
pub fn split_source() -> &'static str {
    SPLIT_KERNEL
}

/// Ranks may still load when the first sum starts.
const TIMEOUT: Duration = Duration::from_secs(300);

tessera_lower::knob_table! {
    kernel "arx_sum";
    max_grid, knob 1..=256, dynamic;
    gather_max_grid, knob 1..=256, dynamic;
    two_shot_bytes, knob 0..=128 << 20, dynamic;
    single_lane_bytes, knob 0..=128 << 20, dynamic;
    multi_lane_bytes = MULTI_LANE_BYTES, knob 0..=128 << 20;
    two_rank_bytes = TWO_RANK_BYTES, knob 0..=128 << 20;
    single_cta_bytes = SINGLE_CTA_BYTES, knob 0..=128 << 20;
    pipe_gather_bytes = PIPE_GATHER_BYTES, knob 0..=128 << 20;
    direct_stage, knob 0..=1, dynamic;
    split_phase = 1, knob 0..=1;
    wire_fp4 = 0, knob ["off", "e2m1", "rfp4", "lm4", "lm6"];
    wire_fp4_ops = 0, knob 0..=2;
    min_blocks, knob 1..=16, unset;
}

/// Rank-local launch knobs and group-wide wire protocol thresholds.
pub(crate) struct ArxKnobs {
    pub min_blocks: Option<usize>,
    pub max_grid_cap: u32,
    pub gather_max_grid: u32,
    pub single_cta_bytes: usize,
    pub two_shot_bytes: usize,
    pub single_lane_bytes: usize,
    pub pipe_gather_bytes: usize,
    pub direct_stage: bool,
    pub split_phase: bool,
    pub wire_fp4: u8,
    pub wire_fp4_ops: u8,
}

/// Resolves local launch knobs by `chip`, protocol thresholds group-wide.
pub(crate) fn resolve_knobs(
    knobs: &Knobs,
    arch: &str,
    default_grid: u32,
    ranks: usize,
    lanes: usize,
) -> ArxKnobs {
    let scoped = crate::chip_knobs(knobs, arch);
    let local = Tune::of(&scoped);
    let group = Tune::of(knobs);
    let sl = (group.multi_lane_bytes(), group.two_rank_bytes());
    ArxKnobs {
        min_blocks: local.min_blocks(),
        max_grid_cap: local.max_grid(|| default_grid as usize) as u32,
        gather_max_grid: local.gather_max_grid(|| default_grid as usize) as u32,
        single_cta_bytes: local.single_cta_bytes(),
        two_shot_bytes: group.two_shot_bytes(|| default_two_shot(ranks)),
        single_lane_bytes: group.single_lane_bytes(|| default_single_lane(ranks, lanes, sl)),
        pipe_gather_bytes: group.pipe_gather_bytes(),
        direct_stage: group.direct_stage(|| 0) != 0,
        split_phase: group.split_phase() != 0,
        wire_fp4: group.wire_fp4() as u8,
        wire_fp4_ops: group.wire_fp4_ops() as u8,
    }
}

/// GPU-side arx kernels paired with a host RDMA proxy link.
pub struct Arx<D: Device> {
    ctx: D,
    link: ArxLink,
    mem: ArxMem,
    /// Kernels indexed `[bf16 io][slot(wire)]`, or `[bf16 io]`.
    one: [[D::Kernel; 3]; 2],
    norm: NormKernels<D>,
    two: [[D::Kernel; 3]; 2],
    rs: [[D::Kernel; 3]; 2],
    gr: [[D::Kernel; 3]; 2],
    gr1: [[D::Kernel; 3]; 2],
    allgather: [D::Kernel; 2],
    allgather_uneven: [D::Kernel; 2],
    move_fwd: D::Kernel,
    split: Option<SplitKernels<D>>,
    fp4: Option<Fp4Kernels<D>>,
    wire_fp4: u8,
    state: DeviceBuffer<D>,
    blocks: DeviceBuffer<D>,
    max_grid_cap: u32,
    gather_max_grid: u32,
    two_shot_bytes: usize,
    single_lane_bytes: usize,
    single_cta_bytes: usize,
    pipe_gather_bytes: usize,
    direct_stage: bool,
    split_phase: bool,
    timeout_ticks: u64,
    has_pdl: bool,
    pdl: bool,
    timed: bool,
    last: [u64; 2],
    broken: bool,
}

impl<D: Device> Drop for Arx<D> {
    fn drop(&mut self) {
        let _ = self.ctx.finish();
    }
}

impl<D> Arx<D>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    /// Compiles arx kernels on `ctx` over `link`.
    pub fn on(ctx: &D, link: ArxLink, knobs: &Knobs, progress: &Progress) -> Result<Self, Error> {
        let options = Options {
            backend: backend::<D>()?,
            remote_kv: false,
            marks: false,
        };
        let mut text = flatten("arx.cu", KERNEL, &include, &options)?.text;
        let mem = link.mem();
        let ring_rs = !mem.mesh && mem.ranks == 4;
        let default_grid = (ctx.platform().units as u32).clamp(16, 48);
        let resolved = resolve_knobs(
            knobs,
            &ctx.platform().arch,
            default_grid,
            mem.ranks as usize,
            mem.lanes as usize,
        );
        let mb_str = resolved.min_blocks.map(|v| v.to_string());
        let mut defs: Vec<(&str, &str)> = Vec::new();
        if let Some(v) = mb_str.as_deref() {
            defs.push(("ARX_MIN_BLOCKS", v));
        }
        if ring_rs {
            defs.push(("ARX_RING_RS", "1"));
        }
        let mut prefix = String::new();
        if !defs.is_empty() {
            prefix = tessera_lower::define_prefix(defs).expect("valid cuda define");
            text.insert_str(0, &prefix);
        }
        let direct_stage =
            resolved.direct_stage && (mem.ranks as usize).saturating_mul(mem.lanes as usize) <= 128;
        let fp4_ops = (resolved.wire_fp4 > 0).then_some(resolved.wire_fp4_ops);
        let step = progress.step(
            "compiling kernels",
            Unit::Items,
            Some(kernel_count(resolved.split_phase, fp4_ops)),
        );
        let pair = |b: &str| compile_pair(ctx, &text, b, &step);
        let one = pair("one")?;
        let norm = NormKernels::compile(ctx, &text, &step)?;
        let two = pair("two")?;
        let rs = pair("rs")?;
        let gr = pair("gr")?;
        let gr1 = pair("gr1")?;
        let [ag, ag_bf16, uneven, uneven_bf16, move_fwd] = compile_tail(ctx, &text, &step)?;
        let (split, split_text) = if resolved.split_phase {
            let mut split_text = flatten("arx_split.cu", SPLIT_KERNEL, &include, &options)?.text;
            if !prefix.is_empty() {
                split_text = format!("{prefix}{split_text}");
            }
            let compiled = SplitKernels::compile(ctx, &split_text, &step)?;
            (Some(compiled), Some(split_text))
        } else {
            (None, None)
        };
        let fp4 = if resolved.wire_fp4 > 0 {
            let fp4_text = format!("#define ARX_FP4_WIRE {}\n{text}", resolved.wire_fp4);
            let fp4_split = split_text
                .as_deref()
                .map(|s| format!("#define ARX_FP4_WIRE {}\n{s}", resolved.wire_fp4));
            Some(Fp4Kernels::compile(
                ctx,
                &fp4_text,
                fp4_split.as_deref(),
                resolved.wire_fp4_ops,
                &step,
            )?)
        } else {
            None
        };
        step.finish();
        let state = DeviceBuffer::alloc(ctx, 64 + crate::TIMING_BYTES)?;
        let blocks = DeviceBuffer::alloc(ctx, 256)?;
        state.zero()?;
        blocks.zero()?;
        ctx.finish()?;
        let timeout_ticks = (TIMEOUT.as_secs_f64() * ctx.ticks()) as u64;
        Ok(Self {
            ctx: ctx.clone(),
            link,
            mem,
            one,
            norm,
            two,
            rs,
            gr,
            gr1,
            allgather: [ag, ag_bf16],
            allgather_uneven: [uneven, uneven_bf16],
            move_fwd,
            split,
            fp4,
            wire_fp4: resolved.wire_fp4,
            state,
            blocks,
            max_grid_cap: resolved.max_grid_cap,
            gather_max_grid: resolved.gather_max_grid,
            two_shot_bytes: resolved.two_shot_bytes,
            single_lane_bytes: resolved.single_lane_bytes,
            single_cta_bytes: resolved.single_cta_bytes,
            pipe_gather_bytes: resolved.pipe_gather_bytes,
            direct_stage,
            split_phase: resolved.split_phase,
            timeout_ticks,
            has_pdl: ctx.platform().limits.pdl,
            pdl: false,
            timed: false,
            last: [0; 2],
            broken: false,
        })
    }

    fn base_args(&self) -> KernelArgs {
        let mut args = KernelArgs::new();
        args.u64(self.mem.send)
            .u64(self.mem.recv)
            .u64(self.mem.flag)
            .u64(self.mem.ctl)
            .device_ptr(self.state.device_ptr())
            .device_ptr(self.blocks.device_ptr());
        args
    }

    fn finish_args_with(&self, args: &mut KernelArgs, lanes: u32) {
        args.u32(self.mem.rank)
            .u32(self.mem.ranks)
            .u32(lanes)
            .u64(self.timeout_ticks);
    }

    fn grid(&self, blocks: u32, full: u32) -> u32 {
        let cap = if self.ctx.active_lane() != 0 {
            (self.ctx.platform().units as u32 / 6).clamp(4, 8)
        } else {
            full
        };
        blocks.clamp(1, cap)
    }

    /// Grid for a gather that moves `elems` vector-wide elements.
    fn gather_grid(&self, elems: usize, bf16: bool, cap: u32) -> u32 {
        let vec_w = if bf16 { 8 } else { 4 };
        self.grid(elems.div_ceil((THREADS * vec_w) as usize) as u32, cap)
    }

    /// The `lanes` argument, with the single-lane bit when `single`.
    fn lane_word(&self, single: bool) -> u32 {
        self.mem.lanes | if single { LANES_SINGLE_BIT } else { 0 }
    }

    fn launch_on(
        &self,
        kernel: &<D as Device>::Kernel,
        grid: u32,
        args: &mut KernelArgs,
    ) -> Result<(), Error> {
        overlap(&self.ctx, self.pdl);
        Ok(self
            .ctx
            .launch(kernel, (grid, 1, 1), (THREADS, 1, 1), 0, args)?)
    }

    pub(super) fn launch_sum_dispatch(
        &mut self,
        op: SplitSum,
        two: bool,
        wait_only: bool,
    ) -> Result<(), Error> {
        let n = u32::try_from(op.len).map_err(|_| Error::Plan("arx sum too long".into()))?;
        let mut args = self.base_args();
        args.u64(op.from).u64(op.to).u32(n);
        let wbytes = wire_bytes(op.wire, op.len);
        let single = !self.direct_stage && !two && use_single_lane(wbytes, self.single_lane_bytes);
        self.finish_args_with(&mut args, self.lane_word(single));
        let units = (self.ctx.platform().units as u32).max(1);
        let cap = if wait_only {
            self.max_grid_cap.min(units)
        } else {
            self.max_grid_cap
        };
        let grid = if !two && use_single_cta(wbytes, self.single_cta_bytes) {
            1
        } else {
            self.grid(n.div_ceil(pipe_step(op.wire)), cap)
        };
        let (io, w) = (usize::from(op.bf16), slot(op.wire));
        let kernel = match (wait_only, two) {
            (false, true)
                if op.wire == DType::Fp8 && self.fp4.as_ref().is_some_and(|k| k.two.is_some()) =>
            {
                &self.fp4.as_ref().expect("fp4").two.as_ref().expect("two")[io]
            }
            (false, true) => &self.two[io][w],
            (false, false) => &self.one[io][w],
            (true, false) => &self.split.as_ref().expect("split enabled").one_wait[io][w],
            (true, true) => return Err(Error::Plan("two-shot split wait unsupported".into())),
        };
        self.launch_on(kernel, grid, &mut args)
    }

    fn launch_sum(
        &mut self,
        from: u64,
        to: u64,
        len: usize,
        wire: DType,
        bf16: bool,
    ) -> Result<(), Error> {
        let ranks = self.mem.ranks as usize;
        let two_shot = self.mem.mesh || ranks == 4;
        let fp4_two = wire == DType::Fp8 && self.fp4.as_ref().is_some_and(|k| k.two.is_some());
        let fp4_mode = if fp4_two { self.wire_fp4 } else { 0 };
        let elem_bytes = if bf16 { 2 } else { 4 };
        let total_bytes = len
            .checked_mul(elem_bytes)
            .ok_or_else(|| Error::Plan("arx sum byte size overflow".into()))?;
        let first = sum_chunk_fit(len, wire, ranks, two_shot, self.two_shot_bytes, fp4_mode);
        let src_base = crate::stage_forward_overlap(
            &self.ctx,
            &self.move_fwd,
            (THREADS, self.pdl, first.0 < len),
            (from, to, total_bytes as u64),
        )?;
        let mut off = 0usize;
        while off < len {
            let (step, use_two) = if off == 0 {
                first
            } else {
                sum_chunk_fit(
                    len - off,
                    wire,
                    ranks,
                    two_shot,
                    self.two_shot_bytes,
                    fp4_mode,
                )
            };
            let off_b = (off * elem_bytes) as u64;
            let chunk = SplitSum {
                from: src_base + off_b,
                to: to + off_b,
                len: step,
                wire,
                bf16,
            };
            self.launch_sum_dispatch(chunk, use_two, false)?;
            off += step;
        }
        Ok(())
    }

    fn launch_gather(
        &mut self,
        from: u64,
        to: u64,
        part: usize,
        total: usize,
        rows: usize,
        bf16: bool,
    ) -> Result<bool, Error> {
        let ranks = self.mem.ranks as usize;
        if self.broken || rows == 0 || part == 0 || !part.is_multiple_of(rows) {
            return Ok(false);
        }
        if part * ranks != total {
            return Ok(false);
        }
        let width = part / rows;
        let cols = total / rows;
        let elem_bytes = if bf16 { 2 } else { 4 };
        if width * elem_bytes > ArxLink::SLOT_BYTES {
            return Ok(false);
        }
        let step_rows = (ArxLink::SLOT_BYTES / elem_bytes / width).max(1);
        let mut r0 = 0usize;
        while r0 < rows {
            let r_cnt = (rows - r0).min(step_rows);
            let f = from + (r0 * width * elem_bytes) as u64;
            let t = to + (r0 * cols * elem_bytes) as u64;
            let bytes = r_cnt * width * elem_bytes;
            let single = use_single_lane(bytes, self.single_lane_bytes);
            let mut args = self.base_args();
            args.u64(f).u64(t).u32(r_cnt as u32).u32(width as u32);
            self.finish_args_with(&mut args, self.lane_word(single));
            let grid = if use_single_cta(bytes, self.single_cta_bytes) {
                1
            } else {
                self.gather_grid(r_cnt * cols, bf16, self.gather_max_grid)
            };
            self.launch_on(&self.allgather[usize::from(bf16)], grid, &mut args)?;
            r0 += r_cnt;
        }
        Ok(true)
    }

    fn launch_gather_parts(&mut self, op: GatherOp<'_>) -> Result<bool, Error> {
        let GatherOp {
            from,
            to,
            part,
            total,
            widths,
            rows,
            wire: _,
            bf16,
        } = op;
        let ranks = self.mem.ranks as usize;
        let shape = ag_shape(!self.broken, (self.mem.rank as usize, ranks), op);
        let Some(AgShape {
            my_width,
            cols,
            max_width,
            cap_rows: step_rows,
        }) = shape
        else {
            return Ok(false);
        };
        if widths.iter().all(|&w| w == my_width) {
            return self.launch_gather(from, to, part, total, rows, bf16);
        }
        let elem_bytes = if bf16 { 2 } else { 4 };
        let mut packed = [0u64; 4];
        for (r, &w) in widths.iter().enumerate() {
            packed[r / 2] |= (w as u64) << ((r % 2) * 32);
        }
        let ring_bit = if self.mem.mesh { 0 } else { LANES_RING_BIT };
        let mut rem = rows;
        let kernel = &self.allgather_uneven[usize::from(bf16)];
        while rem > 0 {
            let r_cnt = rem.min(step_rows);
            let r0 = rem - r_cnt;
            let f = from + (r0 * my_width * elem_bytes) as u64;
            let t = to + (r0 * cols * elem_bytes) as u64;
            let max_bytes = r_cnt * max_width * elem_bytes;
            // Ring uneven gathers pad sends beyond peer tail.
            let single = self.mem.mesh && use_single_lane(max_bytes, self.single_lane_bytes);
            let mut args = self.base_args();
            args.u64(f).u64(t).u32(r_cnt as u32);
            for p in packed {
                args.u64(p);
            }
            self.finish_args_with(&mut args, self.lane_word(single) | ring_bit);
            let grid = if use_single_cta(max_bytes, self.single_cta_bytes) {
                1
            } else {
                self.gather_grid(r_cnt * cols, bf16, self.gather_max_grid)
            };
            self.launch_on(kernel, grid, &mut args)?;
            rem = r0;
        }
        Ok(true)
    }

    fn launch_rs(&mut self, op: SliceOp) -> Result<bool, Error> {
        let (from, to, start, len, total, wire, local_bf16) =
            (op.from, op.to, op.start, op.len, op.total, op.wire, op.bf16);
        let ranks = self.mem.ranks as usize;
        let part_align = pipe_align(wire);
        let aligned = (from & 15) == 0 && (to & 15) == 0;
        let fits = !self.broken
            && (self.mem.mesh || ranks == 4)
            && aligned
            && len > 0
            && start == self.mem.rank as usize * len
            && len * ranks == total
            && len.is_multiple_of(part_align);
        if !fits {
            return Ok(false);
        }
        let Ok(len_u32) = u32::try_from(len) else {
            return Ok(false);
        };
        let fp4 = wire == DType::Fp8 && self.fp4.as_ref().is_some_and(|k| k.rs.is_some());
        let fit = if fp4 {
            fp4_send_fit(ranks, self.wire_fp4)
        } else {
            send_fit(wire, ranks)
        };
        let max_part = ((fit / ranks) / part_align) * part_align;
        let step = balanced_part(len, max_part, part_align);
        let Ok(step_u32) = u32::try_from(step) else {
            return Ok(false);
        };
        if step == 0 {
            return Ok(false);
        }
        let mut args = self.base_args();
        args.u64(from).u64(to).u32(len_u32).u32(step_u32);
        self.finish_args_with(&mut args, self.mem.lanes);
        let elems = (len.min(step) * ranks) as u32;
        let grid = self.grid(elems.div_ceil(pipe_step(wire)), self.max_grid_cap);
        let io = usize::from(local_bf16);
        let kernel = if fp4 {
            &self.fp4.as_ref().expect("fp4").rs.as_ref().expect("rs")[io]
        } else {
            &self.rs[io][slot(wire)]
        };
        self.launch_on(kernel, grid, &mut args)?;
        Ok(true)
    }

    fn launch_gather_rows(&mut self, op: SliceOp) -> Result<bool, Error> {
        let (from, to, start, part, total, wire, local_bf16) =
            (op.from, op.to, op.start, op.len, op.total, op.wire, op.bf16);
        let ranks = self.mem.ranks as usize;
        if self.broken
            || part == 0
            || start != self.mem.rank as usize * part
            || part * ranks != total
        {
            return Ok(false);
        }
        let Ok(part_stride) = u32::try_from(part) else {
            return Ok(false);
        };
        let part_align = pipe_align(wire);
        let aligned = (from & 15) == 0 && (to & 15) == 0;
        let pipelined = (self.mem.mesh || ranks == 4)
            && aligned
            && part.is_multiple_of(part_align)
            && use_pipe_gather(wire, total, self.pipe_gather_bytes);
        let fp4 = wire == DType::Fp8 && pipelined && self.fp4.is_some();
        let max_part = match (pipelined, fp4, wire) {
            (true, true, _) => {
                let cap = (fp4_elems(ArxLink::SLOT_BYTES, self.wire_fp4) / part_align) * part_align;
                balanced_part(part, cap, part_align)
            }
            (true, false, _) => {
                let cap = (wire_elems(wire, ArxLink::SLOT_BYTES) / part_align) * part_align;
                balanced_part(part, cap, part_align)
            }
            (false, _, _) => one_shot_elems(wire),
        };
        let elem_bytes = if local_bf16 { 2usize } else { 4usize };
        let mut off = 0usize;
        while off < part {
            let mut n = (part - off).min(max_part);
            let off_bytes = (off * elem_bytes) as u64;
            let use_pipe = pipelined
                && n.is_multiple_of(part_align)
                && use_pipe_gather(wire, n * ranks, self.pipe_gather_bytes);
            if !use_pipe && fp4 {
                n = n.min(one_shot_elems(DType::Fp8));
            }
            let use_fp4 = fp4 && use_pipe;
            let wbytes = if use_fp4 {
                fp4_bytes(n, self.wire_fp4)
            } else {
                wire_bytes(wire, n)
            };
            let single = !use_pipe && use_single_lane(wbytes, self.single_lane_bytes);
            let mut args = self.base_args();
            args.u64(from + off_bytes)
                .u64(to + off_bytes)
                .u32(part_stride)
                .u32(n as u32);
            self.finish_args_with(&mut args, self.lane_word(single));
            let elems = (n * ranks) as u32;
            let grid = match (use_pipe, use_single_cta(wbytes, self.single_cta_bytes)) {
                (true, _) => self.grid(elems.div_ceil(pipe_step(wire)), self.max_grid_cap),
                (false, true) => 1,
                (false, false) => self.grid(elems.div_ceil(pipe_step(wire)), self.gather_max_grid),
            };
            let io = usize::from(local_bf16);
            let kernel = match (use_pipe, use_fp4) {
                (true, true) => &self.fp4.as_ref().expect("fp4").gr[io],
                (true, false) => &self.gr[io][slot(wire)],
                (false, _) => &self.gr1[io][slot(wire)],
            };
            self.launch_on(kernel, grid, &mut args)?;
            off += n;
        }
        Ok(true)
    }

    fn check_wire(&self, wire: DType) -> Result<(), tessera_run::Error> {
        self.carries(wire)
            .then_some(())
            .ok_or(tessera_run::Error::Wire(wire))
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
        if self.broken {
            return Err(tessera_run::Error::Sums(Box::new(Error::Plan(
                "an earlier arx sum failed".into(),
            ))));
        }
        if len == 0 {
            return Ok(());
        }
        arx_err(self.launch_sum(from, to, len, wire, bf16))
    }
}

impl<D> Sum for Arx<D>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    fn capturable(&self) -> bool {
        true
    }

    fn wire(&self) -> DType {
        DType::Bf16
    }

    fn carries(&self, wire: DType) -> bool {
        matches!(wire, DType::F32 | DType::Bf16 | DType::Fp8)
    }

    fn check(&mut self) -> Result<(), tessera_run::Error> {
        if let Err(e) = self.link.check() {
            self.broken = true;
            return Err(tessera_run::Error::Sums(Box::new(Error::Comm(e))));
        }
        Ok(())
    }

    fn timing(&mut self, on: bool) {
        if self.timed != on {
            self.timed = on;
            crate::write_timed(&self.ctx, self.state.device_ptr() + 32, on);
        }
    }

    fn set_pdl(&mut self, on: bool) {
        self.pdl = on && self.has_pdl;
    }

    fn spent(&mut self) -> Result<Option<[f64; 2]>, tessera_run::Error> {
        if !self.timed {
            return Ok(None);
        }
        crate::read_ticks(&self.ctx, self.state.device_ptr() + 40, &mut self.last)
            .map(Some)
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }

    fn sum(
        &mut self,
        from: u64,
        to: u64,
        len: usize,
        wire: DType,
    ) -> Result<(), tessera_run::Error> {
        self.sum_typed(from, to, len, wire, false)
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

    fn gather(
        &mut self,
        from: u64,
        to: u64,
        part: usize,
        total: usize,
        rows: usize,
    ) -> Result<bool, tessera_run::Error> {
        arx_err(self.launch_gather(from, to, part, total, rows, false))
    }

    fn gather_rows(&mut self, op: SliceOp) -> Result<bool, tessera_run::Error> {
        self.check_wire(op.wire)?;
        arx_err(self.launch_gather_rows(op))
    }

    fn gather_bf16(
        &mut self,
        from: u64,
        to: u64,
        part: usize,
        total: usize,
        rows: usize,
    ) -> Result<bool, tessera_run::Error> {
        arx_err(self.launch_gather(from, to, part, total, rows, true))
    }

    fn gather_parts(&mut self, op: GatherOp<'_>) -> Result<bool, tessera_run::Error> {
        arx_err(self.launch_gather_parts(op))
    }

    fn reduce_scatter(&mut self, op: SliceOp) -> Result<bool, tessera_run::Error> {
        self.check_wire(op.wire)?;
        arx_err(self.launch_rs(op))
    }

    fn sum_add_norm(&mut self, args: AddNorm) -> Result<bool, tessera_run::Error> {
        self.check_wire(args.wire)?;
        arx_err(self.launch_add_norm_inner(args, false))
    }

    fn reduce_scatter_add_norm(&mut self, args: AddNorm) -> Result<bool, tessera_run::Error> {
        self.check_wire(args.wire)?;
        arx_err(self.launch_rs_add_norm(args))
    }

    fn supports_rs_add_norm(&self, rows: usize, width: usize, wire: DType) -> bool {
        self.supports_rs_norm(rows, width, wire)
    }

    fn prep_rs_scratch(&mut self, bytes: usize) -> Result<(), tessera_run::Error> {
        arx_err(self.prep_rs_scratch_inner(bytes))
    }
    fn rs_scratch(&self, bytes: usize) -> Option<u64> {
        self.rs_scratch_ptr(bytes)
    }
    fn reclaim_scratch(&mut self) -> Result<(), tessera_run::Error> {
        arx_err(self.reclaim_scratch_inner())
    }
    fn supports_split_sum(&self, len: usize, wire: DType, _bf16: bool) -> bool {
        self.supports_split(len, wire)
    }
    fn sum_send(&mut self, op: SplitSum) -> Result<bool, tessera_run::Error> {
        self.check_wire(op.wire)?;
        arx_err(self.launch_sum_send(op))
    }
    fn sum_wait(&mut self, op: SplitSum) -> Result<bool, tessera_run::Error> {
        self.check_wire(op.wire)?;
        arx_err(self.launch_sum_wait(op))
    }

    fn sum_wait_add_norm(&mut self, args: AddNorm) -> Result<bool, tessera_run::Error> {
        self.check_wire(args.wire)?;
        arx_err(self.launch_wait_norm(args))
    }

    fn supports_split_gather_rows(&self, op: SliceOp) -> bool {
        self.supports_split_gr(op)
    }

    fn gather_rows_send(&mut self, op: SliceOp) -> Result<bool, tessera_run::Error> {
        self.check_wire(op.wire)?;
        arx_err(self.launch_gr_send(op))
    }

    fn gather_rows_wait(&mut self, op: SliceOp) -> Result<bool, tessera_run::Error> {
        self.check_wire(op.wire)?;
        arx_err(self.launch_gr_wait(op))
    }

    fn supports_split_gather(&self, op: GatherOp<'_>) -> bool {
        self.supports_split_ag(op)
    }

    fn gather_send(&mut self, op: GatherOp<'_>) -> Result<bool, tessera_run::Error> {
        arx_err(self.launch_ag_send(op))
    }

    fn gather_wait(&mut self, op: GatherOp<'_>) -> Result<bool, tessera_run::Error> {
        arx_err(self.launch_ag_wait(op))
    }

    fn supports_split_reduce_scatter(&self, op: SliceOp) -> bool {
        self.supports_split_rs(op)
    }

    fn reduce_scatter_send(&mut self, op: SliceOp) -> Result<bool, tessera_run::Error> {
        self.check_wire(op.wire)?;
        arx_err(self.launch_rs_send(op))
    }

    fn reduce_scatter_wait(&mut self, op: SliceOp) -> Result<bool, tessera_run::Error> {
        self.check_wire(op.wire)?;
        arx_err(self.launch_rs_wait(op))
    }
    fn direct_stage(&self, bytes: usize, wire: DType, bf16: bool) -> Option<DirectStage> {
        let identity = (bf16 && wire == DType::Bf16) || (!bf16 && wire == DType::F32);
        let max_bytes = self.two_shot_bytes.min(ArxLink::DIRECT_SLOT_BYTES);
        if !self.direct_stage || self.broken || !identity || bytes == 0 || bytes > max_bytes {
            return None;
        }
        Some(DirectStage {
            base: self.mem.send + (2 * ArxLink::SEND_BYTES) as u64,
            stride: ArxLink::DIRECT_SLOT_BYTES as u64,
            slots: ArxLink::DIRECT_SLOTS,
            max_bytes,
        })
    }
}

fn arx_err<T>(res: Result<T, Error>) -> Result<T, tessera_run::Error> {
    res.map_err(|e| tessera_run::Error::Sums(Box::new(e)))
}

struct Start<'a>(ArxLink, &'a Knobs, &'a Progress);

impl OnGpu for Start<'_> {
    type Out = Result<Box<dyn Sum>, Error>;
    fn on<D: Device + Launch<Kernel = <D as Device>::Kernel>>(self) -> Self::Out {
        Ok(Box::new(Arx::on(
            cached_context::<D>()?,
            self.0,
            self.1,
            self.2,
        )?))
    }
}

/// Opens arx sums over `link` on the GPU `gpu` names.
pub fn open(
    gpu: Option<Gpu>,
    link: ArxLink,
    knobs: &Knobs,
    p: &Progress,
) -> Result<Box<dyn Sum>, Error> {
    persistent(gpu, Start(link, knobs, p))
}

#[cfg(test)]
mod chunk_test;
#[cfg(test)]
mod mod_test;
#[cfg(test)]
mod split_test;
