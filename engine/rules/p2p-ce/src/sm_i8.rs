//! Single-kernel fused SM-store I8 G=128 P2P collectives.

use crate::wire::WireCodec;
use tessera_device::{Options, flatten};
use tessera_gpukit::backend::Backend as Gpu;
use tessera_gpukit::device::{Device, overlap};
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_mem::DType;
use tessera_resident::{Error, backend};

pub(crate) const SOURCE: &str = concat!(
    include_str!("i8_codec.kernel"),
    include_str!("sm_i8.kernel")
);
const MAX_BYTES: usize = 16 << 20;

/// Compiled single-kernel SM-store I8 G=128 collectives.
pub struct P2pSmI8<D: Device> {
    rs: D::Kernel,
    gr: D::Kernel,
    rank: u32,
    ranks: u32,
    threads: u32,
    grid: u32,
    max_bytes: usize,
}

impl<D> P2pSmI8<D>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    /// Compiles SM-store I8 kernels on CUDA or ROCm.
    pub fn open(
        ctx: &D,
        rank: u32,
        ranks: u32,
        threads: u32,
        grid: u32,
        max_bytes: usize,
    ) -> Result<Option<Self>, Error> {
        if !matches!(D::BACKEND, Gpu::Cuda | Gpu::Rocm) || ranks < 2 {
            return Ok(None);
        }
        let max_bytes = max_bytes.max(MAX_BYTES);
        let options = Options::plain(backend::<D>()?);
        let mut flat = flatten("sm_i8.kernel", SOURCE, &|_| None, &options)?.text;
        flat.insert_str(0, &format!("#define P2P_MAX_BYTES {max_bytes}ull\n"));
        Ok(Some(Self {
            rs: ctx.compile(&flat, "tessera_p2p_i8_rs")?,
            gr: ctx.compile(&flat, "tessera_p2p_i8_gr")?,
            rank,
            ranks,
            threads: threads.clamp(32, 1024),
            grid: grid.clamp(1, 128),
            max_bytes,
        }))
    }

    fn check(&self, from: u64, to: u64, total: usize, wire: DType, bf16: bool) -> Option<usize> {
        let nr = self.ranks as usize;
        let mask = if bf16 { 7u64 } else { 15u64 };
        if wire != DType::Fp8
            || ((from | to) & mask) != 0
            || total == 0
            || !total.is_multiple_of(nr)
        {
            return None;
        }
        let slice = total / nr;
        slice.is_multiple_of(WireCodec::I8.align()).then_some(slice)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_chunks(
        &self,
        ctx: &D,
        kernel: &<D as Device>::Kernel,
        (areas, counters, fault, seq): (u64, u64, u64, u64),
        (from, to): (u64, u64),
        (start, len, total): (usize, usize, usize),
        wire: DType,
        bf16: bool,
        dst_in_slice: Option<u32>,
        pdl: bool,
        timeout: u64,
    ) -> Result<bool, Error> {
        if len == 0 || start != self.rank as usize * len || len * self.ranks as usize != total {
            return Ok(false);
        }
        let Some(slice) = self.check(from, to, total, wire, bf16) else {
            return Ok(false);
        };
        let max_m = WireCodec::I8.max_ring_elems(self.max_bytes);
        let w_per_cta = (self.threads >> 5).max(1) as usize;
        let mut off = 0;
        while off < slice {
            let m = (slice - off).min(max_m);
            let warps = (m >> 7).max(1);
            let mut grid = warps.div_ceil(w_per_cta).clamp(1, self.grid as usize) as u32;
            if ctx.active_lane() != 0 {
                let cap = if m <= (1 << 20) { 4 } else { 16 };
                grid = grid.min(cap);
            }
            let mut a = KernelArgs::new();
            a.device_ptr(areas)
                .device_ptr(counters)
                .device_ptr(fault)
                .device_ptr(seq)
                .u64(from)
                .u64(to)
                .u32(slice as u32)
                .u32(off as u32)
                .u32(m as u32)
                .u32(self.ranks)
                .u32(self.rank)
                .u32(u32::from(bf16));
            if let Some(flag) = dst_in_slice {
                a.u32(flag);
            }
            a.u64(timeout);
            overlap(ctx, pdl);
            ctx.launch(kernel, (grid, 1, 1), (self.threads, 1, 1), 0, &mut a)?;
            off += m;
        }
        Ok(true)
    }

    /// Runs single-kernel SM-store I8 reduce-scatter on even slices.
    #[allow(clippy::too_many_arguments)]
    pub fn try_reduce_scatter(
        &self,
        ctx: &D,
        state: (u64, u64, u64, u64),
        io: (u64, u64),
        span: (usize, usize, usize),
        wire: DType,
        bf16: bool,
        pdl: bool,
        timeout: u64,
    ) -> Result<bool, Error> {
        self.run_chunks(
            ctx,
            &self.rs,
            state,
            io,
            span,
            wire,
            bf16,
            Some(1),
            pdl,
            timeout,
        )
    }

    /// Runs single-kernel SM-store I8 gather-rows on even slices.
    #[allow(clippy::too_many_arguments)]
    pub fn try_gather_rows(
        &self,
        ctx: &D,
        state: (u64, u64, u64, u64),
        io: (u64, u64),
        span: (usize, usize, usize),
        wire: DType,
        bf16: bool,
        pdl: bool,
        timeout: u64,
    ) -> Result<bool, Error> {
        self.run_chunks(
            ctx, &self.gr, state, io, span, wire, bf16, None, pdl, timeout,
        )
    }
}
