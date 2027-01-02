//! Dual-stream DMA and SM overlap helpers for `P2pCe`.

use crate::ce::{AG_FLAG_OFF, MAX_RANKS, P2pCe, RS_FLAG_OFF};
use crate::wire::WireCodec;
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::Launch;
use tessera_resident::Error;

/// Minimum wire bytes per half to split ring reduce-scatter.
const PIPE_RS_MIN_BYTES: usize = 3 << 20;
/// Minimum wire bytes to overlap gather DMA.
const PIPE_AG_MIN_BYTES: usize = 2 << 20;

fn sync_ev<D: Device>(ctx: &D, lane: u8, ev: u64, wait: bool) -> Result<(), Error> {
    if let Some(lanes) = ctx.lanes() {
        lanes.sync_event(lane, ev, wait)?;
    }
    Ok(())
}

/// Private device sync events and dedicated DMA lane for `P2pCe`.
pub(super) struct CeEvents<D: Device> {
    ctx: D,
    pub(super) to_dma: [u64; 2],
    pub(super) from_dma: [u64; 2],
    pub(super) join: u64,
    pub(super) dma_lane: u8,
    pub(super) pipe_min: usize,
}

impl<D: Device> CeEvents<D> {
    pub(super) fn open(ctx: &D, rank: u32, ring_min_bytes: usize) -> Result<Self, Error> {
        let dma_lane = (MAX_RANKS as u8 + 1) + rank as u8;
        let mut ev = Self {
            ctx: ctx.clone(),
            to_dma: [0; 2],
            from_dma: [0; 2],
            join: 0,
            dma_lane,
            pipe_min: ring_min_bytes.clamp(64 << 10, PIPE_AG_MIN_BYTES),
        };
        if let Some(lanes) = ctx.lanes() {
            ev.to_dma[0] = lanes.new_event()?;
            ev.to_dma[1] = lanes.new_event()?;
            ev.from_dma[0] = lanes.new_event()?;
            ev.from_dma[1] = lanes.new_event()?;
            ev.join = lanes.new_event()?;
            // Create the DMA stream before any graph capture starts.
            if ev.join != 0 {
                lanes.sync_event(dma_lane, ev.join, false)?;
            }
        }
        Ok(ev)
    }

    pub(super) fn ready(&self, ctx: &D) -> bool {
        ctx.lanes().is_some() && self.join != 0 && ctx.active_lane() != self.dma_lane
    }

    pub(super) fn ready_for(&self, ctx: &D, wbytes: usize) -> bool {
        wbytes >= self.pipe_min && self.ready(ctx)
    }
}

impl<D: Device> Drop for CeEvents<D> {
    fn drop(&mut self) {
        if let Some(lanes) = self.ctx.lanes() {
            for ev in [
                self.to_dma[0],
                self.to_dma[1],
                self.from_dma[0],
                self.from_dma[1],
                self.join,
            ] {
                lanes.drop_event(ev);
            }
        }
    }
}

struct LaneGuard<'a, D: Device> {
    ctx: &'a D,
    orig: u8,
    dma: u8,
}

impl<'a, D: Device> LaneGuard<'a, D> {
    fn enter(ctx: &'a D, dma: u8) -> Self {
        Self {
            ctx,
            orig: ctx.active_lane(),
            dma,
        }
    }

    fn on_orig(&self) {
        if let Some(lanes) = self.ctx.lanes() {
            lanes.select(self.orig);
        }
    }

    fn on_dma(&self) {
        if let Some(lanes) = self.ctx.lanes() {
            lanes.select(self.dma);
        }
    }

    fn join(&self, ev: u64) -> Result<(), Error> {
        sync_ev(self.ctx, self.dma, ev, false)?;
        sync_ev(self.ctx, self.orig, ev, true)?;
        self.on_orig();
        Ok(())
    }
}

impl<D: Device> Drop for LaneGuard<'_, D> {
    fn drop(&mut self) {
        if let Some(lanes) = self.ctx.lanes() {
            lanes.select(self.orig);
        }
    }
}

impl<D> P2pCe<D>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    fn ring_gather_hops(
        &self,
        ctx: &D,
        (src0, wbytes): (u64, usize),
        (fault, timeout): (u64, u64),
        local: impl FnOnce(&D) -> Result<(), Error>,
        mut on_hop: impl FnMut(&D, u32, u64) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let g = LaneGuard::enter(ctx, self.ev.dma_lane);
        let (nr, me) = (self.cfg.ranks, self.cfg.rank);
        let (next, mine) = (self.next_area(), self.my_area());
        sync_ev(ctx, g.orig, self.ev.to_dma[0], false)?;
        g.on_dma();
        sync_ev(ctx, g.dma, self.ev.to_dma[0], true)?;
        ctx.copy_d2d(self.slot_ptr(next, nr), src0, wbytes)?;
        self.signal_hop(ctx, AG_FLAG_OFF, 0)?;
        g.on_orig();
        local(ctx)?;
        for s in 1..nr {
            let idx = (me + nr - s) % nr;
            let src_slot = self.slot_ptr(mine, nr + s - 1);
            let ev = self.ev.from_dma[(s as usize) & 1];
            g.on_dma();
            self.wait_hop(ctx, AG_FLAG_OFF, s - 1, fault, timeout)?;
            sync_ev(ctx, g.dma, ev, false)?;
            if s + 1 < nr {
                ctx.copy_d2d(self.slot_ptr(next, nr + s), src_slot, wbytes)?;
                self.signal_hop(ctx, AG_FLAG_OFF, s)?;
            }
            g.on_orig();
            sync_ev(ctx, g.orig, ev, true)?;
            on_hop(ctx, idx, src_slot)?;
        }
        g.join(self.ev.join)
    }

    /// Splits ring reduce-scatter into two halves overlapping SM and DMA.
    pub(super) fn rs_ring_pipe(
        &self,
        ctx: &D,
        codec: WireCodec,
        (from, to): (u64, u64),
        (slice, off, m): (usize, usize, usize),
        (dst_in_slice, bf16): (bool, bool),
        (fault, timeout): (u64, u64),
    ) -> Result<bool, Error> {
        let align = codec.align();
        if !self.ev.ready(ctx) || m < 2 * align {
            return Ok(false);
        }
        let m_a = ((m / 2) / align) * align;
        let m_b = m - m_a;
        let (wb_a, wb_b) = (codec.ring_bytes(m_a), codec.ring_bytes(m_b));
        let rs_min = if self.ev.pipe_min < PIPE_AG_MIN_BYTES {
            self.ev.pipe_min
        } else {
            PIPE_RS_MIN_BYTES
        };
        if wb_a < rs_min || wb_b < rs_min {
            return Ok(false);
        }
        let g = LaneGuard::enter(ctx, self.ev.dma_lane);
        let (nr, me) = (self.cfg.ranks, self.cfg.rank);
        let (sb_a, sb_b) = (self.send_ptr(0), self.send_ptr(1));
        let (next, mine) = (self.next_area(), self.my_area());
        let s0 = (me + nr - 1) % nr;
        let off0_a = (s0 as usize * slice + off) as u32;
        let off0_b = off0_a + m_a as u32;
        self.launch_pack(ctx, codec, (from, sb_a), (0, 0), (off0_a, m_a as u32), bf16)?;
        sync_ev(ctx, g.orig, self.ev.to_dma[0], false)?;
        g.on_dma();
        sync_ev(ctx, g.dma, self.ev.to_dma[0], true)?;
        ctx.copy_d2d(self.slot_ptr(next, 0), sb_a, wb_a)?;
        self.signal_hop(ctx, RS_FLAG_OFF, 0)?;
        self.wait_hop(ctx, RS_FLAG_OFF, 0, fault, timeout)?;
        sync_ev(ctx, g.dma, self.ev.from_dma[0], false)?;
        g.on_orig();
        self.launch_pack(ctx, codec, (from, sb_b), (0, 0), (off0_b, m_b as u32), bf16)?;
        sync_ev(ctx, g.orig, self.ev.to_dma[1], false)?;
        g.on_dma();
        sync_ev(ctx, g.dma, self.ev.to_dma[1], true)?;
        ctx.copy_d2d(self.slot_ptr(next, nr), sb_b, wb_b)?;
        self.signal_hop(ctx, AG_FLAG_OFF, 0)?;
        self.wait_hop(ctx, AG_FLAG_OFF, 0, fault, timeout)?;
        sync_ev(ctx, g.dma, self.ev.from_dma[1], false)?;
        for s in 1..nr {
            let idx = (me + nr - 1 - s) % nr;
            let last = s + 1 == nr;
            let elem_a = (idx as usize * slice + off) as u32;
            let dst_a = if dst_in_slice { off as u32 } else { elem_a };
            let (elem_b, dst_b) = (elem_a + m_a as u32, dst_a + m_a as u32);
            g.on_orig();
            sync_ev(ctx, g.orig, self.ev.from_dma[0], true)?;
            self.reduce_one(
                ctx,
                codec,
                (from, self.slot_ptr(mine, s - 1), sb_a, to),
                (elem_a, dst_a, m_a),
                (bf16, last, !last),
            )?;
            if !last {
                sync_ev(ctx, g.orig, self.ev.to_dma[0], false)?;
                g.on_dma();
                sync_ev(ctx, g.dma, self.ev.to_dma[0], true)?;
                ctx.copy_d2d(self.slot_ptr(next, s), sb_a, wb_a)?;
                self.signal_hop(ctx, RS_FLAG_OFF, s)?;
                self.wait_hop(ctx, RS_FLAG_OFF, s, fault, timeout)?;
                sync_ev(ctx, g.dma, self.ev.from_dma[0], false)?;
            }
            g.on_orig();
            sync_ev(ctx, g.orig, self.ev.from_dma[1], true)?;
            self.reduce_one(
                ctx,
                codec,
                (from, self.slot_ptr(mine, nr + s - 1), sb_b, to),
                (elem_b, dst_b, m_b),
                (bf16, last, !last),
            )?;
            if !last {
                sync_ev(ctx, g.orig, self.ev.to_dma[1], false)?;
                g.on_dma();
                sync_ev(ctx, g.dma, self.ev.to_dma[1], true)?;
                ctx.copy_d2d(self.slot_ptr(next, nr + s), sb_b, wb_b)?;
                self.signal_hop(ctx, AG_FLAG_OFF, s)?;
                self.wait_hop(ctx, AG_FLAG_OFF, s, fault, timeout)?;
                sync_ev(ctx, g.dma, self.ev.from_dma[1], false)?;
            }
        }
        g.join(self.ev.join)?;
        self.post_ack(ctx)?;
        Ok(true)
    }

    /// Overlaps ring all-gather forwarding DMAs with SM unpacks.
    pub(super) fn ag_ring_pipe(
        &self,
        ctx: &D,
        codec: WireCodec,
        to: u64,
        (slice, off, m): (usize, usize, usize),
        (local_my, bf16): (Option<u32>, bool),
        (fault, timeout): (u64, u64),
    ) -> Result<(), Error> {
        let sb = self.send_ptr(0);
        self.ring_gather_hops(
            ctx,
            (sb, codec.ring_bytes(m)),
            (fault, timeout),
            |c| match local_my {
                Some(my_off) => self.unpack_peer(c, codec, (sb, to), my_off, m, bf16),
                None => Ok(()),
            },
            |c, idx, src_slot| {
                let dst_off = (idx as usize * slice + off) as u32;
                self.unpack_peer(c, codec, (src_slot, to), dst_off, m, bf16)
            },
        )?;
        self.post_ack(ctx)
    }

    /// Double-buffers peer packs behind direct reduce-scatter DMAs.
    pub(super) fn rs_direct_send(
        &self,
        ctx: &D,
        (codec, par): (WireCodec, u32),
        from: u64,
        (slice, off, m): (usize, usize, usize),
        bf16: bool,
    ) -> Result<(), Error> {
        let g = LaneGuard::enter(ctx, self.ev.dma_lane);
        let (nr, me) = (self.cfg.ranks, self.cfg.rank);
        let wbytes = codec.ring_bytes(m);
        for s in 1..nr {
            let b = ((s - 1) & 1) as usize;
            let peer = (me + s) % nr;
            let elem_off = (peer as usize * slice + off) as u32;
            g.on_orig();
            if s >= 3 {
                sync_ev(ctx, g.orig, self.ev.from_dma[b], true)?;
            }
            self.launch_pack(
                ctx,
                codec,
                (from, self.send_ptr(b)),
                (0, 0),
                (elem_off, m as u32),
                bf16,
            )?;
            sync_ev(ctx, g.orig, self.ev.to_dma[b], false)?;
            g.on_dma();
            sync_ev(ctx, g.dma, self.ev.to_dma[b], true)?;
            let dst = self.slot_ptr(self.cfg.table[peer as usize], par * nr + me);
            ctx.copy_d2d(dst, self.send_ptr(b), wbytes)?;
            if s + 2 < nr {
                sync_ev(ctx, g.dma, self.ev.from_dma[b], false)?;
            }
        }
        g.join(self.ev.join)
    }

    /// Overlaps direct all-gather peer DMAs with local write on `orig`.
    pub(super) fn ag_direct_send(
        &self,
        ctx: &D,
        par: u32,
        wbytes: usize,
        local: impl FnOnce(&D) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let g = LaneGuard::enter(ctx, self.ev.dma_lane);
        sync_ev(ctx, g.orig, self.ev.to_dma[0], false)?;
        g.on_dma();
        sync_ev(ctx, g.dma, self.ev.to_dma[0], true)?;
        self.send_peers(ctx, par, wbytes, |_| Ok(()))?;
        g.on_orig();
        local(ctx)?;
        g.join(self.ev.join)
    }

    /// Runs lossless exact gather-rows, overlapping DMAs when lanes exist.
    pub(super) fn ag_exact(
        &self,
        ctx: &D,
        (from, to): (u64, u64),
        (slice, off, m): (usize, usize, usize),
        elem_bytes: usize,
        (fault, timeout): (u64, u64),
    ) -> Result<(), Error> {
        let (nr, me) = (self.cfg.ranks, self.cfg.rank);
        let wbytes = m * elem_bytes;
        let src_ptr = from + (off * elem_bytes) as u64;
        let my_dst = to + ((me as usize * slice + off) * elem_bytes) as u64;
        let copy_local = |c: &D| -> Result<(), Error> {
            if my_dst != src_ptr {
                c.copy_d2d(my_dst, src_ptr, wbytes)?;
            }
            Ok(())
        };
        if self.use_ring(wbytes) {
            if self.ev.ready_for(ctx, wbytes) {
                self.ring_gather_hops(
                    ctx,
                    (src_ptr, wbytes),
                    (fault, timeout),
                    copy_local,
                    |c, idx, src_slot| {
                        let dst_ptr = to + ((idx as usize * slice + off) * elem_bytes) as u64;
                        Ok(c.copy_d2d(dst_ptr, src_slot, wbytes)?)
                    },
                )?;
            } else {
                ctx.copy_d2d(self.slot_ptr(self.next_area(), nr), src_ptr, wbytes)?;
                self.signal_hop(ctx, AG_FLAG_OFF, 0)?;
                copy_local(ctx)?;
                for s in 1..nr {
                    let idx = (me + nr - s) % nr;
                    let dst_ptr = to + ((idx as usize * slice + off) * elem_bytes) as u64;
                    self.wait_hop(ctx, AG_FLAG_OFF, s - 1, fault, timeout)?;
                    let src_slot = self.slot_ptr(self.my_area(), nr + s - 1);
                    if s + 1 < nr {
                        ctx.copy_d2d(self.slot_ptr(self.next_area(), nr + s), src_slot, wbytes)?;
                        self.signal_hop(ctx, AG_FLAG_OFF, s)?;
                    }
                    ctx.copy_d2d(dst_ptr, src_slot, wbytes)?;
                }
            }
            return self.post_ack(ctx);
        }
        if self.ev.ready_for(ctx, wbytes) {
            let g = LaneGuard::enter(ctx, self.ev.dma_lane);
            sync_ev(ctx, g.orig, self.ev.to_dma[0], false)?;
            g.on_dma();
            sync_ev(ctx, g.dma, self.ev.to_dma[0], true)?;
            for s in 1..nr {
                let peer = (me + s) % nr;
                let dst = self.slot_ptr(self.cfg.table[peer as usize], me);
                ctx.copy_d2d(dst, src_ptr, wbytes)?;
            }
            g.on_orig();
            copy_local(ctx)?;
            g.join(self.ev.join)?;
            self.sync_all(ctx, AG_FLAG_OFF, fault, timeout)?;
        } else {
            for s in 1..nr {
                let peer = (me + s) % nr;
                let dst = self.slot_ptr(self.cfg.table[peer as usize], me);
                ctx.copy_d2d(dst, src_ptr, wbytes)?;
            }
            self.sync_all(ctx, AG_FLAG_OFF, fault, timeout)?;
            copy_local(ctx)?;
        }
        for s in 1..nr {
            let peer = (me + s) % nr;
            let src_slot = self.slot_ptr(self.my_area(), peer);
            let dst_ptr = to + ((peer as usize * slice + off) * elem_bytes) as u64;
            ctx.copy_d2d(dst_ptr, src_slot, wbytes)?;
        }
        self.post_ack(ctx)
    }

    /// Runs one packed chunk of 2D column-wise all-gather.
    pub(super) fn ag_cols_chunk(
        &self,
        ctx: &D,
        codec: WireCodec,
        (row_base, col_stride): (u64, u64),
        shape: (usize, usize, usize),
        (wbytes, bf16): (usize, bool),
        (fault, timeout): (u64, u64),
    ) -> Result<(), Error> {
        let (nr_u, me) = (self.cfg.ranks, self.cfg.rank);
        let send_ptr = self.send_ptr(0);
        let my_col = row_base + u64::from(me) * col_stride;
        if self.use_ring(wbytes) {
            if self.ev.ready_for(ctx, wbytes) {
                self.ring_gather_hops(
                    ctx,
                    (send_ptr, wbytes),
                    (fault, timeout),
                    |c| self.unpack_peer_cols(c, codec, (send_ptr, my_col), shape, bf16),
                    |c, idx, src_slot| {
                        let dst = row_base + u64::from(idx) * col_stride;
                        self.unpack_peer_cols(c, codec, (src_slot, dst), shape, bf16)
                    },
                )?;
            } else {
                ctx.copy_d2d(self.slot_ptr(self.next_area(), nr_u), send_ptr, wbytes)?;
                self.signal_hop(ctx, AG_FLAG_OFF, 0)?;
                self.unpack_peer_cols(ctx, codec, (send_ptr, my_col), shape, bf16)?;
                for s in 1..nr_u {
                    let idx = (me + nr_u - s) % nr_u;
                    self.wait_hop(ctx, AG_FLAG_OFF, s - 1, fault, timeout)?;
                    let src_slot = self.slot_ptr(self.my_area(), nr_u + s - 1);
                    if s + 1 < nr_u {
                        ctx.copy_d2d(self.slot_ptr(self.next_area(), nr_u + s), src_slot, wbytes)?;
                        self.signal_hop(ctx, AG_FLAG_OFF, s)?;
                    }
                    let dst = row_base + u64::from(idx) * col_stride;
                    self.unpack_peer_cols(ctx, codec, (src_slot, dst), shape, bf16)?;
                }
            }
        } else {
            if self.ev.ready_for(ctx, wbytes) {
                self.ag_direct_send(ctx, 0, wbytes, |c| {
                    self.unpack_peer_cols(c, codec, (send_ptr, my_col), shape, bf16)
                })?;
                self.sync_all(ctx, AG_FLAG_OFF, fault, timeout)?;
            } else {
                self.send_peers(ctx, 0, wbytes, |_| Ok(()))?;
                self.sync_all(ctx, AG_FLAG_OFF, fault, timeout)?;
                self.unpack_peer_cols(ctx, codec, (send_ptr, my_col), shape, bf16)?;
            }
            for s in 1..nr_u {
                let peer = (me + s) % nr_u;
                let src = self.slot_ptr(self.my_area(), peer);
                let recv_ptr = if let Some(recv) = self.recv_ptr() {
                    ctx.copy_d2d(recv, src, wbytes)?;
                    recv
                } else {
                    src
                };
                let dst = row_base + u64::from(peer) * col_stride;
                self.unpack_peer_cols(ctx, codec, (recv_ptr, dst), shape, bf16)?;
            }
        }
        self.post_ack(ctx)
    }
}
