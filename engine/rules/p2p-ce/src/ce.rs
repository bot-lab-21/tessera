//! Copy-Engine DMA collectives with pluggable wire codecs.

use crate::ce_pipe::CeEvents;
use crate::wire::WireCodec;
use tessera_device::{Options, flatten};
use tessera_gpukit::backend::Backend as Gpu;
use tessera_gpukit::device::{Device, DeviceBuffer};
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_mem::DType;
use tessera_resident::{Error, backend};

const SOURCE: &str = concat!(
    include_str!("i8_codec.kernel"),
    include_str!("fp4_codec.kernel"),
    include_str!("p2p_ce.kernel")
);

/// Maximum ranks in one `p2p_ce` group.
pub const MAX_RANKS: usize = 8;

/// Ack-page byte offsets for `p2p_ce` state.
const WAR_ACK_OFF: u64 = 1024;
pub(super) const RS_FLAG_OFF: u64 = 1152;
pub(super) const AG_FLAG_OFF: u64 = 1280;
const CE_SEQ_OFF: u64 = 1408;

/// Default minimum payload bytes for `p2p_ce`.
pub const DEFAULT_MIN_BYTES: usize = 256 << 10;
/// Default minimum per-rank wire bytes for ring mode.
pub const DEFAULT_RING_MIN_BYTES: usize = 2 << 20;

/// Returns raw `p2p_ce` kernel source for tests.
#[cfg(test)]
pub(crate) fn source() -> &'static str {
    SOURCE
}

/// Configuration for opening `P2pCe` over peer memory.
#[derive(Clone, Copy, Debug)]
pub struct CeConfig {
    pub table: [u64; MAX_RANKS],
    pub areas: u64,
    pub p2p_seq: u64,
    pub base_seq: u64,
    pub max_bytes: usize,
    pub slot_bytes: usize,
    pub ack_off: u64,
    pub rank: u32,
    pub ranks: u32,
    pub grid: u32,
    pub min_bytes: usize,
    pub prefer_i8: bool,
    pub wire_fp4: u8,
    pub ring_mode: bool,
    pub ring_min_bytes: usize,
    pub shm: bool,
}

/// Resolves `(codec, slice_elems)` if `p2p_ce` can serve `total`.
pub fn eligible(
    ranks: u32,
    total: usize,
    elem_bytes: usize,
    wire: DType,
    (prefer_i8, wire_fp4): (bool, u8),
    min_bytes: usize,
) -> Option<(WireCodec, usize)> {
    let nr = ranks as usize;
    if !(2..=MAX_RANKS).contains(&nr) || total == 0 || !total.is_multiple_of(nr) {
        return None;
    }
    if total * elem_bytes < min_bytes {
        return None;
    }
    let codec = WireCodec::from_dtype(wire, prefer_i8, wire_fp4)?;
    let slice = total / nr;
    if !slice.is_multiple_of(codec.align()) {
        return None;
    }
    Some((codec, slice))
}

/// Compiled kernels and IPC addresses for `p2p_ce`.
pub struct P2pCe<D: Device> {
    begin: D::Kernel,
    sync: D::Kernel,
    ack: D::Kernel,
    drain: D::Kernel,
    signal_one: D::Kernel,
    wait_one: D::Kernel,
    pack_one: [D::Kernel; 5],
    reduce: [D::Kernel; 5],
    unpack: [D::Kernel; 5],
    rs_hop: [D::Kernel; 5],
    unpack_one: [D::Kernel; 5],
    unpack_cols: [D::Kernel; 5],
    send_buf: [DeviceBuffer<D>; 2],
    recv_buf: Option<DeviceBuffer<D>>,
    pub(super) ev: CeEvents<D>,
    pub(super) cfg: CeConfig,
}

impl<D> P2pCe<D>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    /// Compiles `p2p_ce` kernels and initializes sequence state.
    pub fn open(ctx: &D, mut cfg: CeConfig) -> Result<Option<Self>, Error> {
        if D::BACKEND != Gpu::Cuda || cfg.ranks < 2 {
            return Ok(None);
        }
        cfg.grid = cfg.grid.max(1);
        cfg.ring_mode = cfg.ring_mode && !cfg.shm && cfg.ranks >= 3;
        let options = Options::plain(backend::<D>()?);
        let base = flatten("p2p_ce.kernel", SOURCE, &|_| None, &options)?.text;
        let flat = match cfg.wire_fp4 {
            1..=3 => format!("#define P2P_CE_FP4 {}\n{base}", cfg.wire_fp4),
            _ => base,
        };
        let compile = |entry: &str| ctx.compile(&flat, entry);
        let codecs = WireCodec::compiled(cfg.wire_fp4);
        let compile_all = |kind: &str| -> Result<[<D as Device>::Kernel; 5], Error> {
            let mut out = Vec::with_capacity(5);
            for codec in codecs {
                out.push(compile(&format!(
                    "tessera_p2p_ce_{kind}_{}",
                    codec.suffix()
                ))?);
            }
            Ok(out.try_into().ok().expect("five wire codecs"))
        };
        let send_buf = [
            DeviceBuffer::alloc(ctx, cfg.max_bytes)?,
            DeviceBuffer::alloc(ctx, cfg.max_bytes)?,
        ];
        let my_area = cfg.table[cfg.rank as usize];
        let war_init = [cfg.base_seq; MAX_RANKS];
        let war_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(war_init.as_ptr().cast(), size_of_val(&war_init)) };
        let war = my_area + cfg.ack_off + WAR_ACK_OFF;
        let seq = my_area + cfg.ack_off + CE_SEQ_OFF;
        let recv_buf = if cfg.shm {
            // Stage both initial values through VRAM.
            let recv = DeviceBuffer::alloc(ctx, cfg.max_bytes)?;
            ctx.upload(send_buf[0].device_ptr(), war_bytes)?;
            ctx.copy_d2d(war, send_buf[0].device_ptr(), war_bytes.len())?;
            ctx.copy_d2d(seq, send_buf[0].device_ptr(), size_of::<u64>())?;
            Some(recv)
        } else {
            ctx.upload(war, war_bytes)?;
            ctx.upload(seq, &cfg.base_seq.to_ne_bytes())?;
            None
        };
        let ev = CeEvents::open(ctx, cfg.rank, cfg.ring_min_bytes)?;
        ctx.finish()?;
        Ok(Some(Self {
            begin: compile("tessera_p2p_ce_begin")?,
            sync: compile("tessera_p2p_ce_sync")?,
            ack: compile("tessera_p2p_ce_ack")?,
            drain: compile("tessera_p2p_ce_drain")?,
            signal_one: compile("tessera_p2p_ce_sig")?,
            wait_one: compile("tessera_p2p_ce_wait")?,
            pack_one: compile_all("pack_one")?,
            reduce: compile_all("reduce")?,
            unpack: compile_all("unpack")?,
            rs_hop: compile_all("rs_hop")?,
            unpack_one: compile_all("unpack_one")?,
            unpack_cols: compile_all("unpack_cols")?,
            send_buf,
            recv_buf,
            ev,
            cfg,
        }))
    }

    /// Resolved codec for a successful collective.
    pub fn wire_name(&self, wire: DType) -> &'static str {
        WireCodec::from_dtype(wire, self.cfg.prefer_i8, self.cfg.wire_fp4)
            .expect("eligible CE wire")
            .suffix()
    }

    pub(super) fn send_ptr(&self, idx: usize) -> u64 {
        self.send_buf[idx].device_ptr()
    }

    pub(super) fn recv_ptr(&self) -> Option<u64> {
        self.recv_buf.as_ref().map(DeviceBuffer::device_ptr)
    }

    pub(super) fn my_area(&self) -> u64 {
        self.cfg.table[self.cfg.rank as usize]
    }

    pub(super) fn next_area(&self) -> u64 {
        self.cfg.table[((self.cfg.rank + 1) % self.cfg.ranks) as usize]
    }

    pub(super) fn use_ring(&self, wbytes: usize) -> bool {
        self.cfg.ring_mode && wbytes >= self.cfg.ring_min_bytes
    }

    fn ce_seq_ptr(&self) -> u64 {
        self.my_area() + self.cfg.ack_off + CE_SEQ_OFF
    }

    pub(super) fn slot_ptr(&self, area: u64, slot: u32) -> u64 {
        area + (slot as u64) * self.cfg.slot_bytes as u64
    }

    fn begin_op(&self, ctx: &D, fault: u64, timeout: u64) -> Result<(), Error> {
        let mut a = KernelArgs::new();
        a.device_ptr(self.cfg.areas)
            .device_ptr(self.cfg.p2p_seq)
            .device_ptr(self.ce_seq_ptr())
            .u32(self.cfg.ranks)
            .u32(self.cfg.rank)
            .u64(self.cfg.ack_off)
            .device_ptr(fault)
            .u64(timeout);
        Ok(ctx.launch(&self.begin, (1, 1, 1), (1, 1, 1), 0, &mut a)?)
    }

    pub(super) fn sync_all(
        &self,
        ctx: &D,
        flag_off: u64,
        fault: u64,
        timeout: u64,
    ) -> Result<(), Error> {
        let mut a = KernelArgs::new();
        a.device_ptr(self.cfg.areas)
            .device_ptr(self.ce_seq_ptr())
            .u64(flag_off)
            .u32(self.cfg.ranks)
            .u32(self.cfg.rank)
            .u64(self.cfg.ack_off)
            .device_ptr(fault)
            .u64(timeout);
        Ok(ctx.launch(&self.sync, (1, 1, 1), (1, 1, 1), 0, &mut a)?)
    }

    pub(super) fn post_ack(&self, ctx: &D) -> Result<(), Error> {
        let mut a = KernelArgs::new();
        a.device_ptr(self.cfg.areas)
            .device_ptr(self.ce_seq_ptr())
            .u32(self.cfg.ranks)
            .u32(self.cfg.rank)
            .u64(self.cfg.ack_off);
        Ok(ctx.launch(&self.ack, (1, 1, 1), (1, 1, 1), 0, &mut a)?)
    }

    /// Waits for peers' WAR acks before SM-store `P2p` reuses `area`.
    pub fn drain_war(&self, ctx: &D, fault: u64, timeout: u64) -> Result<(), Error> {
        let mut a = KernelArgs::new();
        a.device_ptr(self.cfg.areas)
            .device_ptr(self.ce_seq_ptr())
            .u32(self.cfg.ranks)
            .u32(self.cfg.rank)
            .u64(self.cfg.ack_off)
            .device_ptr(fault)
            .u64(timeout);
        Ok(ctx.launch(&self.drain, (1, 1, 1), (1, 1, 1), 0, &mut a)?)
    }

    pub(super) fn signal_hop(&self, ctx: &D, flag_off: u64, step: u32) -> Result<(), Error> {
        let mut a = KernelArgs::new();
        a.device_ptr(self.next_area() + self.cfg.ack_off + flag_off + u64::from(step) * 8)
            .device_ptr(self.ce_seq_ptr());
        Ok(ctx.launch(&self.signal_one, (1, 1, 1), (1, 1, 1), 0, &mut a)?)
    }

    pub(super) fn wait_hop(
        &self,
        ctx: &D,
        flag_off: u64,
        step: u32,
        fault: u64,
        timeout: u64,
    ) -> Result<(), Error> {
        let mut a = KernelArgs::new();
        a.device_ptr(self.my_area() + self.cfg.ack_off + flag_off + u64::from(step) * 8)
            .device_ptr(self.ce_seq_ptr())
            .device_ptr(fault)
            .u64(timeout);
        Ok(ctx.launch(&self.wait_one, (1, 1, 1), (1, 1, 1), 0, &mut a)?)
    }

    fn check_slice(
        &self,
        from: u64,
        to: u64,
        (start, part, total): (usize, usize, usize),
        wire: DType,
        bf16: bool,
    ) -> Option<(WireCodec, usize)> {
        let mask = if bf16 { 7u64 } else { 15u64 };
        if ((from | to) & mask) != 0
            || part == 0
            || start != self.cfg.rank as usize * part
            || part * self.cfg.ranks as usize != total
        {
            return None;
        }
        eligible(
            self.cfg.ranks,
            total,
            if bf16 { 2 } else { 4 },
            wire,
            (self.cfg.prefer_i8, self.cfg.wire_fp4),
            self.cfg.min_bytes,
        )
    }

    fn launch_grid(
        &self,
        ctx: &D,
        kernel: &<D as Device>::Kernel,
        args: &mut KernelArgs,
    ) -> Result<(), Error> {
        Ok(ctx.launch(kernel, (self.cfg.grid, 1, 1), (256, 1, 1), 0, args)?)
    }

    pub(super) fn launch_pack(
        &self,
        ctx: &D,
        codec: WireCodec,
        (src, send_ptr): (u64, u64),
        (local_dst, dst_off): (u64, u32),
        (elem_off, m): (u32, u32),
        bf16: bool,
    ) -> Result<(), Error> {
        let mut a = KernelArgs::new();
        a.u64(src)
            .u64(send_ptr)
            .u64(local_dst)
            .u32(elem_off)
            .u32(dst_off)
            .u32(m)
            .u32(u32::from(bf16));
        self.launch_grid(ctx, &self.pack_one[codec.slot()], &mut a)
    }

    pub(super) fn reduce_one(
        &self,
        ctx: &D,
        codec: WireCodec,
        (from, recv, send_ptr, to): (u64, u64, u64, u64),
        (elem_off, dst_off, m): (u32, u32, usize),
        (bf16, write_dst, write_send): (bool, bool, bool),
    ) -> Result<(), Error> {
        let mut r = KernelArgs::new();
        r.u64(from)
            .u64(recv)
            .u64(send_ptr)
            .u64(to)
            .u32(elem_off)
            .u32(dst_off)
            .u32(m as u32)
            .u32(u32::from(bf16))
            .u32(u32::from(write_dst))
            .u32(u32::from(write_send));
        self.launch_grid(ctx, &self.rs_hop[codec.slot()], &mut r)
    }

    pub(super) fn unpack_peer(
        &self,
        ctx: &D,
        codec: WireCodec,
        (recv, to): (u64, u64),
        dst_off: u32,
        m: usize,
        bf16: bool,
    ) -> Result<(), Error> {
        let mut u = KernelArgs::new();
        u.u64(recv)
            .u64(to)
            .u32(dst_off)
            .u32(m as u32)
            .u32(u32::from(bf16));
        self.launch_grid(ctx, &self.unpack_one[codec.slot()], &mut u)
    }

    pub(super) fn unpack_peer_cols(
        &self,
        ctx: &D,
        codec: WireCodec,
        (recv, dst): (u64, u64),
        (r_cnt, local_w, cols): (usize, usize, usize),
        bf16: bool,
    ) -> Result<(), Error> {
        let mut u = KernelArgs::new();
        u.u64(recv)
            .u64(dst)
            .u32(r_cnt as u32)
            .u32(local_w as u32)
            .u32(cols as u32)
            .u32(u32::from(bf16));
        self.launch_grid(ctx, &self.unpack_cols[codec.slot()], &mut u)
    }

    fn run_rs_ring(
        &self,
        ctx: &D,
        codec: WireCodec,
        (from, to): (u64, u64),
        (slice, off, m): (usize, usize, usize),
        (dst_in_slice, bf16, keep_send): (bool, bool, bool),
        (fault, timeout): (u64, u64),
    ) -> Result<(), Error> {
        if !keep_send
            && self.rs_ring_pipe(
                ctx,
                codec,
                (from, to),
                (slice, off, m),
                (dst_in_slice, bf16),
                (fault, timeout),
            )?
        {
            return Ok(());
        }
        let (nr, me) = (self.cfg.ranks, self.cfg.rank);
        let send_ptr = self.send_ptr(0);
        let wbytes = codec.ring_bytes(m);
        let s0 = (me + nr - 1) % nr;
        self.launch_pack(
            ctx,
            codec,
            (from, send_ptr),
            (0, 0),
            ((s0 as usize * slice + off) as u32, m as u32),
            bf16,
        )?;
        ctx.copy_d2d(self.slot_ptr(self.next_area(), 0), send_ptr, wbytes)?;
        self.signal_hop(ctx, RS_FLAG_OFF, 0)?;
        for s in 1..nr {
            let idx = (me + nr - 1 - s) % nr;
            let last = s + 1 == nr;
            let elem_off = (idx as usize * slice + off) as u32;
            let dst_off = if dst_in_slice { off as u32 } else { elem_off };
            self.wait_hop(ctx, RS_FLAG_OFF, s - 1, fault, timeout)?;
            self.reduce_one(
                ctx,
                codec,
                (from, self.slot_ptr(self.my_area(), s - 1), send_ptr, to),
                (elem_off, dst_off, m),
                (bf16, last, !last || keep_send),
            )?;
            if !last {
                ctx.copy_d2d(self.slot_ptr(self.next_area(), s), send_ptr, wbytes)?;
                self.signal_hop(ctx, RS_FLAG_OFF, s)?;
            }
        }
        self.post_ack(ctx)
    }

    fn run_ag_ring(
        &self,
        ctx: &D,
        codec: WireCodec,
        to: u64,
        (slice, off, m): (usize, usize, usize),
        (local_my, bf16): (Option<u32>, bool),
        (fault, timeout): (u64, u64),
    ) -> Result<(), Error> {
        let wbytes = codec.ring_bytes(m);
        if self.ev.ready_for(ctx, wbytes) {
            return self.ag_ring_pipe(
                ctx,
                codec,
                to,
                (slice, off, m),
                (local_my, bf16),
                (fault, timeout),
            );
        }
        let (nr, me) = (self.cfg.ranks, self.cfg.rank);
        ctx.copy_d2d(
            self.slot_ptr(self.next_area(), nr),
            self.send_ptr(0),
            wbytes,
        )?;
        self.signal_hop(ctx, AG_FLAG_OFF, 0)?;
        if let Some(my_off) = local_my {
            self.unpack_peer(ctx, codec, (self.send_ptr(0), to), my_off, m, bf16)?;
        }
        for s in 1..nr {
            let idx = (me + nr - s) % nr;
            let dst_off = (idx as usize * slice + off) as u32;
            self.wait_hop(ctx, AG_FLAG_OFF, s - 1, fault, timeout)?;
            let src_slot = self.slot_ptr(self.my_area(), nr + s - 1);
            if s + 1 < nr {
                ctx.copy_d2d(self.slot_ptr(self.next_area(), nr + s), src_slot, wbytes)?;
                self.signal_hop(ctx, AG_FLAG_OFF, s)?;
            }
            self.unpack_peer(ctx, codec, (src_slot, to), dst_off, m, bf16)?;
        }
        self.post_ack(ctx)
    }

    pub(super) fn send_peers(
        &self,
        ctx: &D,
        par: u32,
        wbytes: usize,
        mut before: impl FnMut(u32) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let (nr, me) = (self.cfg.ranks, self.cfg.rank);
        let send_ptr = self.send_ptr(0);
        for s in 1..nr {
            let peer = (me + s) % nr;
            before(peer)?;
            let dst = self.slot_ptr(self.cfg.table[peer as usize], par * nr + me);
            ctx.copy_d2d(dst, send_ptr, wbytes)?;
        }
        Ok(())
    }

    fn run_rs_direct(
        &self,
        ctx: &D,
        (codec, par): (WireCodec, u32),
        (from, to): (u64, u64),
        (slice, off, m): (usize, usize, usize),
        (dst_in_slice, bf16, keep_send): (bool, bool, bool),
        (fault, timeout): (u64, u64),
    ) -> Result<(), Error> {
        let (nr, me) = (self.cfg.ranks, self.cfg.rank);
        let send_ptr = self.send_ptr(0);
        if nr >= 3 && self.ev.ready_for(ctx, codec.ring_bytes(m)) {
            self.rs_direct_send(ctx, (codec, par), from, (slice, off, m), bf16)?;
        } else {
            self.send_peers(ctx, par, codec.ring_bytes(m), |peer| {
                let elem_off = (peer as usize * slice + off) as u32;
                self.launch_pack(
                    ctx,
                    codec,
                    (from, send_ptr),
                    (0, 0),
                    (elem_off, m as u32),
                    bf16,
                )
            })?;
        }
        self.sync_all(ctx, RS_FLAG_OFF, fault, timeout)?;
        let elem_off = (me as usize * slice + off) as u32;
        let dst_off = if dst_in_slice { off as u32 } else { elem_off };
        let mut recv_base = self.slot_ptr(self.my_area(), par * nr);
        let mut stride = self.cfg.slot_bytes as u64;
        if nr == 2 {
            let src = self.slot_ptr(self.my_area(), par * nr + (1 - me));
            let recv_ptr = if let Some(recv) = &self.recv_buf {
                ctx.copy_d2d(recv.device_ptr(), src, codec.ring_bytes(m))?;
                recv.device_ptr()
            } else {
                src
            };
            self.reduce_one(
                ctx,
                codec,
                (from, recv_ptr, send_ptr, to),
                (elem_off, dst_off, m),
                (bf16, true, keep_send),
            )?;
            return self.post_ack(ctx);
        }
        if let Some(recv) = &self.recv_buf {
            let bytes = codec.ring_bytes(m);
            // Preserve rank order and round once after reduction.
            recv_base = recv.device_ptr();
            stride = bytes as u64;
            for peer in 0..nr {
                if peer != me {
                    let src = self.slot_ptr(self.my_area(), par * nr + peer);
                    ctx.copy_d2d(recv_base + u64::from(peer) * stride, src, bytes)?;
                }
            }
        }
        let mut r = KernelArgs::new();
        r.u64(from)
            .u64(recv_base)
            .u64(stride)
            .u64(send_ptr)
            .u64(to)
            .u32(elem_off)
            .u32(dst_off)
            .u32(m as u32)
            .u32(me)
            .u32(nr)
            .u32(u32::from(bf16))
            .u32(u32::from(keep_send));
        self.launch_grid(ctx, &self.reduce[codec.slot()], &mut r)?;
        self.post_ack(ctx)
    }

    fn run_ag_direct(
        &self,
        ctx: &D,
        (codec, par): (WireCodec, u32),
        to: u64,
        (slice, off, m): (usize, usize, usize),
        (local_my, bf16): (Option<u32>, bool),
        (fault, timeout): (u64, u64),
    ) -> Result<(), Error> {
        let (nr, me) = (self.cfg.ranks, self.cfg.rank);
        let wbytes = codec.ring_bytes(m);
        if let Some(my_off) = local_my
            && self.ev.ready_for(ctx, wbytes)
        {
            self.ag_direct_send(ctx, par, wbytes, |c| {
                self.unpack_peer(c, codec, (self.send_ptr(0), to), my_off, m, bf16)
            })?;
        } else {
            self.send_peers(ctx, par, wbytes, |_| Ok(()))?;
            if let Some(my_off) = local_my {
                self.unpack_peer(ctx, codec, (self.send_ptr(0), to), my_off, m, bf16)?;
            }
        }
        self.sync_all(ctx, AG_FLAG_OFF, fault, timeout)?;
        if nr == 2 {
            let peer = 1 - me;
            let src = self.slot_ptr(self.my_area(), par * nr + peer);
            let recv_ptr = if let Some(recv) = &self.recv_buf {
                ctx.copy_d2d(recv.device_ptr(), src, codec.ring_bytes(m))?;
                recv.device_ptr()
            } else {
                src
            };
            let dst_off = (peer as usize * slice + off) as u32;
            self.unpack_peer(ctx, codec, (recv_ptr, to), dst_off, m, bf16)?;
            return self.post_ack(ctx);
        }
        if let Some(recv) = &self.recv_buf {
            for s in 1..nr {
                let peer = (me + s) % nr;
                let src = self.slot_ptr(self.my_area(), par * nr + peer);
                ctx.copy_d2d(recv.device_ptr(), src, codec.ring_bytes(m))?;
                let dst_off = (peer as usize * slice + off) as u32;
                self.unpack_peer(ctx, codec, (recv.device_ptr(), to), dst_off, m, bf16)?;
            }
            return self.post_ack(ctx);
        }
        let mut u = KernelArgs::new();
        u.u64(self.slot_ptr(self.my_area(), par * nr))
            .u64(self.cfg.slot_bytes as u64)
            .u64(to)
            .u32(slice as u32)
            .u32(off as u32)
            .u32(m as u32)
            .u32(me)
            .u32(nr)
            .u32(u32::from(bf16));
        self.launch_grid(ctx, &self.unpack[codec.slot()], &mut u)?;
        self.post_ack(ctx)
    }

    fn for_chunks(
        &self,
        codec: WireCodec,
        slice: usize,
        mut step: impl FnMut(usize, usize) -> Result<(), Error>,
    ) -> Result<bool, Error> {
        let slots = if self.cfg.shm && self.cfg.ranks > 2 {
            self.cfg.ranks as usize
        } else {
            1
        };
        let max_m = codec.max_ring_elems(self.cfg.max_bytes / slots);
        if max_m == 0 {
            return Ok(false);
        }
        let mut off = 0;
        while off < slice {
            let m = (slice - off).min(max_m);
            step(off, m)?;
            off += m;
        }
        Ok(true)
    }

    /// Runs `p2p_ce` all-reduce when eligible.
    #[allow(clippy::too_many_arguments)]
    pub fn try_all_reduce(
        &self,
        ctx: &D,
        from: u64,
        to: u64,
        total: usize,
        wire: DType,
        bf16: bool,
        fault: u64,
        timeout: u64,
    ) -> Result<bool, Error> {
        let mask = if bf16 { 7u64 } else { 15u64 };
        if ((from | to) & mask) != 0 {
            return Ok(false);
        }
        let Some((codec, slice)) = eligible(
            self.cfg.ranks,
            total,
            if bf16 { 2 } else { 4 },
            wire,
            (self.cfg.prefer_i8, self.cfg.wire_fp4),
            self.cfg.min_bytes,
        ) else {
            return Ok(false);
        };
        self.for_chunks(codec, slice, |off, m| {
            self.begin_op(ctx, fault, timeout)?;
            if self.use_ring(codec.ring_bytes(m)) {
                self.run_rs_ring(
                    ctx,
                    codec,
                    (from, to),
                    (slice, off, m),
                    (false, bf16, true),
                    (fault, timeout),
                )?;
                self.begin_op(ctx, fault, timeout)?;
                self.run_ag_ring(
                    ctx,
                    codec,
                    to,
                    (slice, off, m),
                    (None, bf16),
                    (fault, timeout),
                )
            } else {
                self.run_rs_direct(
                    ctx,
                    (codec, 0),
                    (from, to),
                    (slice, off, m),
                    (false, bf16, true),
                    (fault, timeout),
                )?;
                self.begin_op(ctx, fault, timeout)?;
                self.run_ag_direct(
                    ctx,
                    (codec, 1),
                    to,
                    (slice, off, m),
                    (None, bf16),
                    (fault, timeout),
                )
            }
        })
    }

    /// Runs `p2p_ce` reduce-scatter on even slices.
    #[allow(clippy::too_many_arguments)]
    pub fn try_reduce_scatter(
        &self,
        ctx: &D,
        from: u64,
        to: u64,
        slice_args: (usize, usize, usize),
        wire: DType,
        bf16: bool,
        fault: u64,
        timeout: u64,
    ) -> Result<bool, Error> {
        let Some((codec, slice)) = self.check_slice(from, to, slice_args, wire, bf16) else {
            return Ok(false);
        };
        self.for_chunks(codec, slice, |off, m| {
            self.begin_op(ctx, fault, timeout)?;
            if self.use_ring(codec.ring_bytes(m)) {
                self.run_rs_ring(
                    ctx,
                    codec,
                    (from, to),
                    (slice, off, m),
                    (true, bf16, false),
                    (fault, timeout),
                )
            } else {
                self.run_rs_direct(
                    ctx,
                    (codec, 0),
                    (from, to),
                    (slice, off, m),
                    (true, bf16, false),
                    (fault, timeout),
                )
            }
        })
    }

    /// Runs `p2p_ce` 2D column-wise all-gather on even column splits.
    pub fn try_all_gather(
        &self,
        ctx: &D,
        (from, to): (u64, u64),
        (part, total, rows): (usize, usize, usize),
        (wire, bf16): (DType, bool),
        (fault, timeout): (u64, u64),
    ) -> Result<bool, Error> {
        let nr = self.cfg.ranks as usize;
        if rows == 0 || part == 0 || !part.is_multiple_of(rows) || part * nr != total {
            return Ok(false);
        }
        let elem_bytes = if bf16 { 2usize } else { 4 };
        let mask = if bf16 { 7u64 } else { 15u64 };
        if ((from | to) & mask) != 0 {
            return Ok(false);
        }
        let (Some(fb), Some(tb)) = (part.checked_mul(elem_bytes), total.checked_mul(elem_bytes))
        else {
            return Ok(false);
        };
        let (Some(fe), Some(te)) = (from.checked_add(fb as u64), to.checked_add(tb as u64)) else {
            return Ok(false);
        };
        if from < te && to < fe {
            return Ok(false);
        }
        let Some((mut codec, _)) = eligible(
            self.cfg.ranks,
            total,
            elem_bytes,
            wire,
            (self.cfg.prefer_i8, self.cfg.wire_fp4),
            self.cfg.min_bytes,
        ) else {
            return Ok(false);
        };
        let (local_w, cols) = (part / rows, total / rows);
        if !local_w.is_multiple_of(codec.align()) {
            codec = if codec == WireCodec::I8
                && self.cfg.wire_fp4 == 0
                && local_w.is_multiple_of(WireCodec::Fp8.align())
            {
                WireCodec::Fp8
            } else if bf16 {
                WireCodec::Bf16
            } else {
                WireCodec::F32
            };
            if !local_w.is_multiple_of(codec.align()) {
                return Ok(false);
            }
        }
        let step_rows = codec.max_ring_elems(self.cfg.max_bytes) / local_w;
        if step_rows == 0 {
            return Ok(false);
        }
        let send_ptr = self.send_ptr(0);
        let col_stride = (local_w * elem_bytes) as u64;
        let mut r0 = 0usize;
        while r0 < rows {
            let r_cnt = (rows - r0).min(step_rows);
            let m = r_cnt * local_w;
            let wbytes = codec.ring_bytes(m);
            let src_chunk = from + (r0 * local_w * elem_bytes) as u64;
            let row_base = to + (r0 * cols * elem_bytes) as u64;
            let shape = (r_cnt, local_w, cols);
            self.begin_op(ctx, fault, timeout)?;
            self.launch_pack(
                ctx,
                codec,
                (src_chunk, send_ptr),
                (0, 0),
                (0, m as u32),
                bf16,
            )?;
            self.ag_cols_chunk(
                ctx,
                codec,
                (row_base, col_stride),
                shape,
                (wbytes, bf16),
                (fault, timeout),
            )?;
            r0 += r_cnt;
        }
        Ok(true)
    }

    fn exact_gather_safe(&self, from: u64, to: u64, slice: usize, elem_bytes: usize) -> bool {
        let nr = self.cfg.ranks as usize;
        let Some(fb) = slice.checked_mul(elem_bytes) else {
            return false;
        };
        let Some(tb) = slice
            .checked_mul(nr)
            .and_then(|n| n.checked_mul(elem_bytes))
        else {
            return false;
        };
        let Some(my_base) = (self.cfg.rank as usize)
            .checked_mul(slice)
            .and_then(|n| n.checked_mul(elem_bytes))
        else {
            return false;
        };
        let (Some(fe), Some(te), Some(my_ptr)) = (
            from.checked_add(fb as u64),
            to.checked_add(tb as u64),
            to.checked_add(my_base as u64),
        ) else {
            return false;
        };
        fe <= to || te <= from || from == my_ptr
    }

    /// Runs `p2p_ce` gather-rows on even slices.
    #[allow(clippy::too_many_arguments)]
    pub fn try_gather_rows(
        &self,
        ctx: &D,
        from: u64,
        to: u64,
        slice_args: (usize, usize, usize),
        wire: DType,
        bf16: bool,
        fault: u64,
        timeout: u64,
    ) -> Result<bool, Error> {
        let Some((codec, slice)) = self.check_slice(from, to, slice_args, wire, bf16) else {
            return Ok(false);
        };
        let elem_bytes = if bf16 { 2 } else { 4 };
        let exact = (bf16 && codec == WireCodec::Bf16) || (!bf16 && codec == WireCodec::F32);
        let direct = exact && self.exact_gather_safe(from, to, slice, elem_bytes);
        self.for_chunks(codec, slice, |off, m| {
            self.begin_op(ctx, fault, timeout)?;
            if direct {
                return self.ag_exact(
                    ctx,
                    (from, to),
                    (slice, off, m),
                    elem_bytes,
                    (fault, timeout),
                );
            }
            let my_off = self.cfg.rank as usize * slice + off;
            let my_dst = my_off * elem_bytes;
            let my_src = off * elem_bytes;
            let lossy = codec != WireCodec::F32 && !(bf16 && codec == WireCodec::Bf16);
            let need_local = lossy || to + my_dst as u64 != from + my_src as u64;
            let defer_local = need_local && self.ev.ready_for(ctx, codec.ring_bytes(m));
            let local = if need_local && !defer_local {
                (to, my_off as u32)
            } else {
                (0, 0)
            };
            let local_my = defer_local.then_some(my_off as u32);
            self.launch_pack(
                ctx,
                codec,
                (from, self.send_ptr(0)),
                local,
                (off as u32, m as u32),
                bf16,
            )?;
            if self.use_ring(codec.ring_bytes(m)) {
                self.run_ag_ring(
                    ctx,
                    codec,
                    to,
                    (slice, off, m),
                    (local_my, bf16),
                    (fault, timeout),
                )
            } else {
                self.run_ag_direct(
                    ctx,
                    (codec, 0),
                    to,
                    (slice, off, m),
                    (local_my, bf16),
                    (fault, timeout),
                )
            }
        })
    }
}
