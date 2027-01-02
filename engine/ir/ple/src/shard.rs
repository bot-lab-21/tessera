//! Row-owned, packed, and head-sharded PLE feeds across ranks.

use super::format::{pad_tail, table_cache_bytes};
use super::pool::read_multi;
use std::io;
use tessera_mem::Tensor;
use tessera_mem::ple::{PleRowFormat, fp8_row_form};

/// Background prefetch output payload (decoded F32 or packed bytes).
pub(super) enum PrefetchOut {
    F32(Vec<f32>),
    Packed(Vec<u8>),
}

impl PrefetchOut {
    pub(super) fn into_f32(self) -> Vec<f32> {
        match self {
            Self::F32(v) => v,
            Self::Packed(_) => unreachable!("expected F32 prefetch"),
        }
    }
    pub(super) fn into_packed(self) -> Vec<u8> {
        match self {
            Self::Packed(v) => v,
            Self::F32(_) => unreachable!("expected packed prefetch"),
        }
    }
}

fn scatter_shards<T: Copy + Default>(
    tables: &[(usize, usize)],
    parts: &[Vec<u8>],
    (used, filled): (usize, usize),
    (row_len, elem_bytes, world): (usize, usize, usize),
    mut copy_head: impl FnMut(&mut [T], &[u8]),
) -> io::Result<Vec<T>> {
    if world == 0 || !row_len.is_multiple_of(world) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid PLE shard layout",
        ));
    }
    let my_len = row_len / world;
    let expect = used * my_len * elem_bytes;
    if used > filled || parts.len() != world || parts.iter().any(|p| p.len() != expect) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "PLE head-shard exchange size mismatch",
        ));
    }
    let mut out = vec![T::default(); filled * row_len];
    for (rk, bytes) in parts.iter().enumerate() {
        for r in 0..used {
            let (mut src, mut col_off) = (r * my_len, 0usize);
            for &(heads, span) in tables {
                for h in (rk..heads).step_by(world) {
                    let dst = &mut out[r * row_len + col_off + h * span..][..span];
                    copy_head(dst, &bytes[src * elem_bytes..(src + span) * elem_bytes]);
                    src += span;
                }
                col_off += heads * span;
            }
        }
    }
    Ok(out)
}

/// Reassembles packed head-shard rows and pads tail to `filled`.
pub fn scatter_packed_shards(
    tables: &[(usize, usize)],
    parts: &[Vec<u8>],
    rows: (usize, usize),
    row_bytes: usize,
    world: usize,
) -> io::Result<Vec<u8>> {
    let mut out = scatter_shards(tables, parts, rows, (row_bytes, 1, world), |d, s| {
        d.copy_from_slice(s);
    })?;
    pad_tail(&mut out, rows.0, rows.1, row_bytes, None);
    Ok(out)
}

fn table_rows_cap(t: &super::PleTable) -> (u64, usize) {
    let rows = t.shards.iter().map(|s| s.rows).fold(0, u64::saturating_add);
    let cap = (rows.min(usize::MAX as u64) as usize).max(1);
    (
        rows,
        cap.checked_next_power_of_two()
            .unwrap_or(1usize << (usize::BITS - 1)),
    )
}

impl super::PleConfig {
    /// Registered packed form when every table supports uniform packed transfer.
    pub fn packed_form(&self) -> Option<&'static str> {
        let first = self.tables.first()?;
        if self
            .tables
            .iter()
            .all(|t| matches!(t.format, PleRowFormat::Fp8E8m0Group32))
        {
            return Some("bf16");
        }
        let dim = first.row_dim.unwrap_or(self.row_dim);
        let ok = self.tables.iter().all(|t| {
            matches!(t.format, PleRowFormat::Fp8RowScale { .. })
                && t.row_dim.unwrap_or(self.row_dim) == dim
        });
        ok.then(|| fp8_row_form(dim)).flatten()
    }

    /// Sets per-table cache rows, capped at table rows.
    pub fn set_cache_rows(&mut self, rows: usize) {
        if rows == 0 || self.tables.is_empty() {
            return;
        }
        let target = rows.next_power_of_two();
        for t in &mut self.tables {
            t.cache_rows = Some(target.min(table_rows_cap(t).1));
        }
        self.cache_rows = target;
    }

    /// Sizes per-table cache rows within `mib` MiB total.
    pub fn set_cache_mib(&mut self, mib: usize) {
        if mib == 0 || self.tables.is_empty() {
            return;
        }
        let budget = (mib as u64).saturating_mul(1 << 20);
        let mut total_disk = 0u64;
        let meta: Vec<_> = self
            .tables
            .iter()
            .map(|t| {
                let cb = t.format.cache_bytes(t.row_dim.unwrap_or(self.row_dim));
                let (rows, max_cap) = table_rows_cap(t);
                let disk = rows.max(1).saturating_mul(cb as u64);
                total_disk = total_disk.saturating_add(disk);
                (max_cap, cb, disk)
            })
            .collect();
        if total_disk == 0 {
            return;
        }
        let mut caps = Vec::with_capacity(meta.len());
        for (t, &(max_cap, cb, disk)) in self.tables.iter_mut().zip(&meta) {
            let share = ((budget as u128 * disk as u128) / total_disk as u128) as u64;
            let mut cap = 1usize;
            while let Some(next) = cap.checked_mul(2)
                && next <= max_cap
                && table_cache_bytes(next, cb) <= share
            {
                cap = next;
            }
            t.cache_rows = Some(cap);
            caps.push(cap);
        }
        if caps.windows(2).all(|w| w[0] == w[1]) {
            self.cache_rows = caps[0];
        }
    }
}

/// Native-endian byte view of `vals` without allocation.
pub fn f32_ne_bytes(vals: &[f32]) -> &[u8] {
    // SAFETY: Every `f32` bit pattern is valid initialized bytes.
    unsafe { std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), std::mem::size_of_val(vals)) }
}

/// Reassembles active head-shard rows and pads tail to `filled`.
pub fn scatter_head_shards(
    tables: &[(usize, usize)],
    parts: &[Vec<u8>],
    rows: (usize, usize),
    embed_dim: usize,
    world: usize,
) -> io::Result<Tensor> {
    let mut out = scatter_shards(tables, parts, rows, (embed_dim, 4, world), |d, s| {
        for (o, b) in d.iter_mut().zip(s.as_chunks::<4>().0) {
            *o = f32::from_ne_bytes(*b);
        }
    })?;
    tessera_kv::ple_io::pad_tail(&mut out, rows.0, rows.1, embed_dim, None);
    Ok(Tensor::f32(vec![rows.1, embed_dim], out))
}

/// Frame target below 1 MiB RDMA inline cap.
const SCALE_FRAME_TARGET: usize = 768 * 1024;
const SCALE_REQ_ITEM_BYTES: usize = 10;
const SCALE_PAR_MIN_ITEMS: usize = 4096;

struct ScaleReqItem {
    ti: u16,
    si: u32,
    off: usize,
    row_id: u64,
}

struct RemoteScalePlan {
    per_owner: Vec<Vec<ScaleReqItem>>,
    pending: Vec<Vec<u32>>,
    fallback: Vec<Vec<bool>>,
}

impl RemoteScalePlan {
    fn empty(world: usize) -> Self {
        Self {
            per_owner: (0..world).map(|_| Vec::new()).collect(),
            pending: Vec::new(),
            fallback: Vec::new(),
        }
    }

    fn has_items(&self) -> bool {
        self.per_owner.iter().any(|v| !v.is_empty())
    }
}

fn head_owner(cfg: &super::PleTable, row_id: u64, world: usize, hint: &mut usize) -> Option<usize> {
    let n = cfg.offsets.len();
    if n == 0 || world == 0 {
        return None;
    }
    let mut h = (*hint).min(n - 1);
    while h + 1 < n && (cfg.offsets[h] + cfg.vocab_sizes[h]) as u64 <= row_id {
        h += 1;
    }
    let (lo, hi) = (
        cfg.offsets[h] as u64,
        (cfg.offsets[h] + cfg.vocab_sizes[h]) as u64,
    );
    if row_id >= lo && row_id < hi {
        *hint = h;
        return Some(h % world);
    }
    for (idx, (&o, &v)) in cfg.offsets.iter().zip(&cfg.vocab_sizes).enumerate() {
        let (s, e) = (o as u64, (o + v) as u64);
        if row_id >= s && row_id < e {
            *hint = idx;
            return Some(idx % world);
        }
    }
    None
}

fn collect_remote_scales(
    inner: &mut super::PleInner,
    rank: usize,
    world: usize,
) -> RemoteScalePlan {
    let mut per_owner: Vec<Vec<ScaleReqItem>> = (0..world).map(|_| Vec::new()).collect();
    let mut pending = Vec::with_capacity(inner.tables.len());
    let mut fallback = Vec::with_capacity(inner.tables.len());
    for (ti, table) in inner.tables.iter_mut().enumerate() {
        let n_sp = table.spans.len();
        pending.push(vec![0u32; n_sp]);
        fallback.push(vec![false; n_sp]);
        let sb = table.scale_bytes;
        if sb == 0 {
            continue;
        }
        let mut h_hint = 0usize;
        for (si, span) in table.spans.iter_mut().enumerate() {
            if span.scale_bytes == 0 {
                continue;
            }
            let r0 = table.misses[span.start].0;
            let span_rows = span.scale_bytes / sb;
            let mut need = 0u32;
            let mut miss_local = false;
            for d in 0..span_rows {
                let row_id = r0 + d as u64;
                let off = span.scale_buf_off + d * sb;
                if let Some(sc) = table.scale_cache.as_ref().and_then(|c| c.get(row_id, sb)) {
                    table.scale_buf[off..off + sb].copy_from_slice(sc);
                } else if let Some(owner) = head_owner(&table.cfg, row_id, world, &mut h_hint)
                    && owner != rank
                {
                    per_owner[owner].push(ScaleReqItem {
                        ti: ti as u16,
                        si: si as u32,
                        off,
                        row_id,
                    });
                    need += 1;
                } else {
                    miss_local = true;
                }
            }
            if need == 0 && !miss_local {
                span.scale_remote = true;
            } else {
                pending[ti][si] = need;
                fallback[ti][si] = miss_local;
            }
        }
    }
    RemoteScalePlan {
        per_owner,
        pending,
        fallback,
    }
}

fn read_u32_le(buf: &[u8], off: &mut usize) -> Option<usize> {
    let bytes: [u8; 4] = buf.get(*off..*off + 4)?.try_into().ok()?;
    *off += 4;
    Some(u32::from_le_bytes(bytes) as usize)
}

fn extract_block(
    frame: &[u8],
    mut off: usize,
    unit: usize,
    want: usize,
    world: usize,
) -> Option<&[u8]> {
    if frame.len() < off {
        return None;
    }
    for i in 0..world {
        let len = read_u32_le(frame, &mut off)?.checked_mul(unit)?;
        let end = off.checked_add(len)?;
        let slice = frame.get(off..end)?;
        if i == want {
            return Some(slice);
        }
        off = end;
    }
    None
}

fn max_scale_bytes(tables: &[super::TableReader]) -> usize {
    let max = tables.iter().map(|t| t.scale_bytes).max();
    max.expect("PLE store has tables")
}

fn fill_req_block(tables: &[super::TableReader], req_slice: &[u8]) -> Vec<u8> {
    if req_slice.is_empty() || !req_slice.len().is_multiple_of(SCALE_REQ_ITEM_BYTES) {
        return Vec::new();
    }
    let count = req_slice.len() / SCALE_REQ_ITEM_BYTES;
    let mut out = Vec::with_capacity(count.saturating_mul(max_scale_bytes(tables)));
    for chunk in req_slice.as_chunks::<SCALE_REQ_ITEM_BYTES>().0 {
        let ti = u16::from_le_bytes([chunk[0], chunk[1]]) as usize;
        let row_id = u64::from_le_bytes([
            chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7], chunk[8], chunk[9],
        ]);
        let Some(table) = tables.get(ti) else {
            out.clear();
            return out;
        };
        let Some(sc) = table
            .scale_cache
            .as_ref()
            .and_then(|c| c.get(row_id, table.scale_bytes))
        else {
            out.clear();
            return out;
        };
        out.extend_from_slice(sc);
    }
    out
}

fn build_scale_reply(
    tables: &[super::TableReader],
    reqs: &[Vec<u8>],
    rank: usize,
    world: usize,
) -> Vec<u8> {
    let slices: Vec<&[u8]> = (0..world)
        .map(|q| {
            reqs.get(q)
                .and_then(|f| extract_block(f, 1, SCALE_REQ_ITEM_BYTES, rank, world))
                .unwrap_or(&[])
        })
        .collect();
    let total_items: usize = slices.iter().map(|s| s.len() / SCALE_REQ_ITEM_BYTES).sum();
    let blocks: Vec<Vec<u8>> = if total_items >= SCALE_PAR_MIN_ITEMS && world > 1 {
        let mut out: Vec<Vec<u8>> = (0..world).map(|_| Vec::new()).collect();
        std::thread::scope(|s| {
            for (slot, &sl) in out.iter_mut().zip(&slices) {
                if !sl.is_empty() {
                    s.spawn(move || *slot = fill_req_block(tables, sl));
                }
            }
        });
        out
    } else {
        slices
            .iter()
            .map(|&sl| fill_req_block(tables, sl))
            .collect()
    };
    let total_bytes: usize = world * 4 + blocks.iter().map(Vec::len).sum::<usize>();
    let mut rep = Vec::with_capacity(total_bytes);
    for b in blocks {
        rep.extend_from_slice(&(b.len() as u32).to_le_bytes());
        rep.extend_from_slice(&b);
    }
    rep
}

fn exchange_peer_scales<E>(
    inner: &mut super::PleInner,
    plan: &mut RemoteScalePlan,
    (rank, world): (usize, usize),
    exchange: &mut impl FnMut(&[u8]) -> Result<Vec<Vec<u8>>, E>,
) -> Result<(), E> {
    let max_sb = max_scale_bytes(&inner.tables).max(8);
    let peers = world.saturating_sub(1).max(1);
    let header = 1 + world * 4;
    let per_owner_cap = ((SCALE_FRAME_TARGET.saturating_sub(header))
        / (peers * max_sb.max(SCALE_REQ_ITEM_BYTES)))
    .max(1);
    let mut cursors = vec![0usize; world];
    let mut sent = vec![(0usize, 0usize); world];
    let mut req_buf = Vec::new();
    loop {
        req_buf.clear();
        let mut more = false;
        for o in 0..world {
            let start = cursors[o];
            let end = (start + per_owner_cap).min(plan.per_owner[o].len());
            sent[o] = (start, end);
            cursors[o] = end;
            more |= end < plan.per_owner[o].len();
        }
        req_buf.push(u8::from(more));
        for (o, &(st, en)) in sent.iter().enumerate() {
            req_buf.extend_from_slice(&((en - st) as u32).to_le_bytes());
            for item in &plan.per_owner[o][st..en] {
                req_buf.extend_from_slice(&item.ti.to_le_bytes());
                req_buf.extend_from_slice(&item.row_id.to_le_bytes());
            }
        }
        let reqs = exchange(&req_buf)?;
        let rep_buf = build_scale_reply(&inner.tables, &reqs, rank, world);
        let reps = exchange(&rep_buf)?;
        if reps.len() == world {
            for (o, &(st, en)) in sent.iter().enumerate() {
                if st == en {
                    continue;
                }
                let items = &plan.per_owner[o][st..en];
                let expect: usize = items
                    .iter()
                    .map(|it| inner.tables[it.ti as usize].scale_bytes)
                    .sum();
                let block = extract_block(&reps[o], 0, 1, rank, world);
                if let Some(mut bytes) = block.filter(|b| b.len() == expect) {
                    for it in items {
                        let (ti, si) = (it.ti as usize, it.si as usize);
                        let sb = inner.tables[ti].scale_bytes;
                        inner.tables[ti].scale_buf[it.off..it.off + sb]
                            .copy_from_slice(&bytes[..sb]);
                        bytes = &bytes[sb..];
                        plan.pending[ti][si] = plan.pending[ti][si].saturating_sub(1);
                        if plan.pending[ti][si] == 0 && !plan.fallback[ti][si] {
                            inner.tables[ti].spans[si].scale_remote = true;
                        }
                    }
                } else {
                    for it in items {
                        plan.fallback[it.ti as usize][it.si as usize] = true;
                    }
                }
            }
        }
        let any_more = reqs.iter().any(|b| b.first().copied().unwrap_or(0) != 0);
        if !any_more {
            break;
        }
    }
    Ok(())
}

impl super::PleInner {
    pub(super) fn queue_rows(
        &mut self,
        rows: &[crate::Row],
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
        shard: Option<(usize, usize)>,
        (width, packed): (usize, bool),
    ) -> io::Result<(usize, bool)> {
        if !super::valid_inv(rows.len(), Some(filled), inv) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid PLE inverse permutation",
            ));
        }
        let (base, out_rows) = own.map_or((0, filled), |(lo, hi)| (lo, hi - lo));
        self.prep_jobs();
        self.repeat_buf.clear();
        self.slot_last.clear();
        self.slot_last.resize(self.tokens.len(), None);
        let last_r = rows.len().saturating_sub(1);
        let need_last =
            inv.is_none() && own.is_some_and(|(_, hi)| hi > rows.len()) && !rows.is_empty();
        let mut skipped = false;
        for (r, row) in rows.iter().enumerate() {
            let (s, pos, tok) = (row.slot as usize, row.position as usize, row.token as i32);
            self.ensure_slot(s);
            if self.slot_last.len() <= s {
                self.slot_last.resize(s + 1, None);
            }
            let dst = inv.map_or(r, |v| v[r] as usize);
            let in_slice = own.is_none_or(|(lo, hi)| (lo..hi).contains(&dst));
            let mine = in_slice || (need_last && r == last_r && out_rows > 0);
            let dst_r = if in_slice { dst - base } else { 0 };
            if let Some((at, src)) = self.slot_last[s]
                && at == row.position
                && self.tokens[s].get(pos).copied() == Some(tok)
            {
                if mine {
                    self.repeat_buf.push((src, dst_r));
                }
                continue;
            }
            if pos == 0 {
                self.tokens[s].clear();
            }
            if self.tokens[s].len() <= pos {
                self.tokens[s].resize(pos + 1, self.pad_token);
            }
            self.tokens[s][pos] = tok;
            if mine {
                let hist = &self.tokens[s][..=pos];
                super::hash_rows(&self.tables, hist, self.eos(), &mut self.ids_buf);
                skipped |= self.queue_ids(Some(dst_r * width), shard, packed);
            }
            self.slot_last[s] = mine.then_some((row.position, dst_r));
        }
        let need_zero = rows.is_empty()
            || skipped
            || own.is_some_and(|(_, hi)| hi > filled)
            || (inv.is_some() && rows.len() < filled);
        Ok((out_rows, need_zero))
    }

    fn apply_repeats<T: Copy>(&self, out: &mut [T], width: usize) {
        for &(src, dst) in &self.repeat_buf {
            out.copy_within(src * width..(src + 1) * width, dst * width);
        }
    }

    fn packed_row_bytes(&self, shard: Option<(usize, usize)>) -> usize {
        let step = shard.map_or(1, |(_, w)| w);
        self.tables
            .iter()
            .map(|t| (t.cfg.heads() / step) * t.packed_bytes)
            .sum()
    }

    /// Fills `rows` as packed bytes or decoded `f32` values.
    pub(super) fn fill_spec(&mut self, q: &super::pool::FetchQuery<'_>) -> io::Result<PrefetchOut> {
        let &super::pool::FetchQuery(rows, filled, own, inv, shard, packed) = q;
        let out = self.begin_fill_out(rows, filled, own, inv, shard, packed)?;
        self.finish_fill_out(out, (rows.len(), filled), own, inv, shard)
    }

    pub(super) fn begin_fill_out(
        &mut self,
        rows: &[crate::Row],
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
        shard: Option<(usize, usize)>,
        packed: bool,
    ) -> io::Result<PrefetchOut> {
        if packed {
            return self
                .begin_fill_packed(rows, filled, own, inv, shard)
                .map(PrefetchOut::Packed);
        }
        self.begin_fill_vec(rows, filled, own, inv, shard)
            .map(PrefetchOut::F32)
    }

    pub(super) fn finish_fill_out(
        &mut self,
        out: PrefetchOut,
        counts: (usize, usize),
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
        shard: Option<(usize, usize)>,
    ) -> io::Result<PrefetchOut> {
        match out {
            PrefetchOut::Packed(v) => self
                .finish_fill_packed(v, counts, own, inv, shard)
                .map(PrefetchOut::Packed),
            PrefetchOut::F32(v) => self
                .finish_fill_vec(v, counts, own, inv, shard)
                .map(PrefetchOut::F32),
        }
    }

    pub(super) fn begin_fill_vec(
        &mut self,
        rows: &[crate::Row],
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
        shard: Option<(usize, usize)>,
    ) -> io::Result<Vec<f32>> {
        let width = shard.map_or(self.embed_dim, |(_, w)| self.embed_dim / w);
        let (out_rows, need_zero) =
            self.queue_rows(rows, filled, own, inv, shard, (width, false))?;
        let mut out = self.take_f32(out_rows * width, need_zero);
        for (table, jobs) in self.tables.iter_mut().zip(&self.jobs) {
            table.prepare(jobs, Some(&mut out));
        }
        Ok(out)
    }

    pub(super) fn finish_fill_vec(
        &mut self,
        mut out: Vec<f32>,
        (used, filled): (usize, usize),
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
        shard: Option<(usize, usize)>,
    ) -> io::Result<Vec<f32>> {
        let width = shard.map_or(self.embed_dim, |(_, w)| self.embed_dim / w);
        self.run_spans(Some(&mut out))?;
        self.apply_repeats(&mut out, width);
        if inv.is_none() {
            pad_tail(&mut out, used, filled, width, own);
        }
        Ok(out)
    }

    pub(super) fn begin_fill_packed(
        &mut self,
        rows: &[crate::Row],
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
        shard: Option<(usize, usize)>,
    ) -> io::Result<Vec<u8>> {
        let row_bytes = self.packed_row_bytes(shard);
        let (out_rows, need_zero) =
            self.queue_rows(rows, filled, own, inv, shard, (row_bytes, true))?;
        let mut out = self.take_packed(out_rows * row_bytes, need_zero);
        for (table, jobs) in self.tables.iter_mut().zip(&self.jobs) {
            table.prepare_packed(jobs, &mut out);
        }
        Ok(out)
    }

    pub(super) fn finish_fill_packed(
        &mut self,
        mut out: Vec<u8>,
        (used, filled): (usize, usize),
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
        shard: Option<(usize, usize)>,
    ) -> io::Result<Vec<u8>> {
        let row_bytes = self.packed_row_bytes(shard);
        self.collect_spans();
        if !self.multi.is_empty() {
            read_multi(&mut self.pool, &self.multi, &mut self.cold)?;
            for table in &mut self.tables {
                table.finish_packed(&mut out);
            }
        }
        self.apply_repeats(&mut out, row_bytes);
        if inv.is_none() {
            pad_tail(&mut out, used, filled, row_bytes, own);
        }
        Ok(out)
    }
}

impl super::PleStore {
    /// Whether tables have disk scales eligible for peer sharing.
    pub fn has_sharded_scales(&self, world: usize) -> bool {
        self.has_scales && self.can_head_shard(world)
    }

    /// Returns a completed packed buffer to the store's reuse pool.
    pub fn recycle_packed(&self, buf: Vec<u8>) {
        if buf.capacity() < super::format::RECYCLE_MIN_BYTES {
            return;
        }
        self.recycle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .put_packed(buf);
    }

    /// Returns a completed `f32` buffer to the reuse pool.
    pub fn recycle_f32(&self, buf: Vec<f32>) {
        if buf.capacity().saturating_mul(4) < super::format::RECYCLE_MIN_BYTES {
            return;
        }
        self.recycle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .put_f32(buf);
    }

    fn fill_synced_out<E: From<io::Error>>(
        &mut self,
        q: super::pool::FetchQuery<'_>,
        (rank, world): (usize, usize),
        mut exchange: impl FnMut(&[u8]) -> Result<Vec<Vec<u8>>, E>,
    ) -> Result<PrefetchOut, E> {
        let super::pool::FetchQuery(rows, filled, own, inv, _, packed) = q;
        if !self.has_sharded_scales(world) {
            return Ok(self.fill_out(rows, filled, own, inv, None, packed)?);
        }
        self.last_warm.clear();
        let prefetched = self.state.take_prefetch_out(self.bg.as_ref(), &q);
        if prefetched.is_none() {
            self.state.drop_overlap(rows);
        }
        let inner = self.state.reclaim(self.bg.as_ref());
        let has_cache = inner
            .tables
            .iter()
            .all(|t| t.scale_bytes == 0 || t.scale_cache.is_some());
        let (mut prep_out, mut prep_err, mut plan) = (None, None, RemoteScalePlan::empty(world));
        if prefetched.is_none() {
            match inner.begin_fill_out(rows, filled, own, inv, None, packed) {
                Ok(out) => {
                    plan = collect_remote_scales(inner, rank, world);
                    prep_out = Some(out);
                }
                Err(e) => prep_err = Some(e),
            }
        }
        let flag = if prep_err.is_some() {
            0u8
        } else {
            (u8::from(has_cache) << 1) | u8::from(plan.has_items())
        };
        let flags = exchange(&[flag])?;
        let all_have = flags.len() == world
            && flags
                .iter()
                .all(|f| f.first().copied().unwrap_or(0) & 2 != 0);
        let any_need = flags
            .iter()
            .any(|f| f.first().copied().unwrap_or(0) & 1 != 0);
        if all_have && any_need {
            exchange_peer_scales(inner, &mut plan, (rank, world), &mut exchange)?;
        }
        if let Some(e) = prep_err {
            return Err(e.into());
        }
        let out = match (prefetched, prep_out) {
            (Some(res), _) => res?,
            (None, Some(prep)) => {
                inner.finish_fill_out(prep, (rows.len(), filled), own, inv, None)?
            }
            (None, None) => {
                return Err(io::Error::other("missing prepared packed PLE output").into());
            }
        };
        self.touch_direct_keepalive();
        Ok(out)
    }

    /// Fills owned rows, sharing non-local scales from peer RAM.
    pub fn fill_owned_synced<E: From<io::Error>>(
        &mut self,
        rows: &[crate::Row],
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
        (rank, world): (usize, usize),
        exchange: impl FnMut(&[u8]) -> Result<Vec<Vec<u8>>, E>,
    ) -> Result<Tensor, E> {
        let q = super::pool::FetchQuery(rows, filled, own, inv, None, false);
        let out = self.fill_synced_out(q, (rank, world), exchange)?.into_f32();
        Ok(super::owned_tensor(out, filled, own, self.embed_dim))
    }

    /// Fills owned packed rows, sharing non-local scales from peer RAM.
    pub fn fill_packed_synced<E: From<io::Error>>(
        &mut self,
        rows: &[crate::Row],
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
        (rank, world): (usize, usize),
        exchange: impl FnMut(&[u8]) -> Result<Vec<Vec<u8>>, E>,
    ) -> Result<Vec<u8>, E> {
        let q = super::pool::FetchQuery(rows, filled, own, inv, None, true);
        self.fill_synced_out(q, (rank, world), exchange)
            .map(PrefetchOut::into_packed)
    }

    /// Registered packed form name if tables support packed transfer.
    pub fn packed_form(&self) -> Option<&'static str> {
        self.packed_form
    }

    /// Packed byte count per token row across all tables.
    pub fn packed_row_bytes(&self) -> usize {
        self.packed_row_bytes
    }

    /// Per-table `(heads, cache_bytes)` metadata and total packed row bytes.
    pub fn packed_layout(&self) -> (&[(usize, usize)], usize) {
        (&self.packed_meta, self.packed_row_bytes)
    }

    /// Enables or disables packed background prefetch output.
    pub fn set_packed_prefetch(&mut self, on: bool) {
        if self.packed_prefetch != on {
            let _ = self.state.reclaim(self.bg.as_ref());
            self.state.clear_bufs();
            self.packed_prefetch = on;
        }
    }

    /// Fills owned packed row bytes with optional zigzag `inv`.
    pub fn fill_packed(
        &mut self,
        rows: &[crate::Row],
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
    ) -> io::Result<Vec<u8>> {
        self.fill_out(rows, filled, own, inv, None, true)
            .map(PrefetchOut::into_packed)
    }

    /// Fills this rank's head shard as packed bytes.
    pub fn fill_packed_shard(
        &mut self,
        rows: &[crate::Row],
        filled: usize,
        rank: usize,
        world: usize,
    ) -> io::Result<Vec<u8>> {
        self.fill_out(rows, filled, None, None, Some((rank, world)), true)
            .map(PrefetchOut::into_packed)
    }

    #[cfg(test)]
    pub(crate) fn remote_scale_counts(&mut self) -> (usize, usize) {
        let inner = self.state.reclaim(self.bg.as_ref());
        inner
            .tables
            .iter()
            .flat_map(|t| &t.spans)
            .filter(|s| s.scale_bytes > 0)
            .fold((0, 0), |(r, d), s| {
                (
                    r + usize::from(s.scale_remote),
                    d + usize::from(!s.scale_remote),
                )
            })
    }

    #[cfg(test)]
    pub(crate) fn drop_scale_caches(&mut self) {
        let inner = self.state.reclaim(self.bg.as_ref());
        for t in &mut inner.tables {
            t.scale_cache = None;
        }
    }
}
