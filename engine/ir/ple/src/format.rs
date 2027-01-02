//! Parallel decoders, fixtures and rank-sharding for host PLE tables.

use std::io;
use std::sync::Arc;
use tessera_graph::{Bf16, E4M3, F16};
use tessera_kv::file_at::{RangeCache, advise_random};
pub use tessera_kv::ple_io::PleShard;
pub(super) use tessera_kv::ple_io::pad_tail;
use tessera_mem::fitq;
use tessera_mem::ple::{PleRowFormat, decode_fp4_e8m0, decode_fp8_e8m0, decode_fp8_e8m0_bf16};

/// Maximum launch rows eligible for decode head-sharding.
pub const HEAD_SHARD_MAX_ROWS: usize = 256;
const DIRECT_MIN_BYTES: u64 = 1 << 30;
/// Cap on per-rank resident sharded scale tables (4 GiB).
const SCALE_RAM_CAP: u64 = 4 << 30;
/// Host RAM reserve kept above resident scales and cache.
const SCALE_RESERVE: u64 = 6 << 30;
/// Small scale tables load regardless of host reserve.
const SCALE_TINY_BYTES: u64 = 64 << 20;

/// Resident host cache bytes for one table of `cap` rows.
pub(super) fn table_cache_bytes(cap: usize, cache_bytes: usize) -> u64 {
    let ways = cap.min(4);
    let sets = cap / ways;
    (cap as u64)
        .saturating_mul(8)
        .saturating_add((cap as u64).saturating_mul(cache_bytes as u64))
        .saturating_add((sets as u64).saturating_mul(2))
}

/// Total on-disk data and scale bytes across PLE tables.
pub(super) fn ple_disk_bytes(cfg: &super::PleConfig) -> u64 {
    cfg.tables.iter().fold(0u64, |acc, t| {
        let dim = t.row_dim.unwrap_or(cfg.row_dim);
        let row =
            (t.format.disk_bytes(dim) as u64).saturating_add(t.format.scale_bytes(dim) as u64);
        t.shards
            .iter()
            .fold(acc, |a, s| a.saturating_add(s.rows.saturating_mul(row)))
    })
}

/// Whether split scale spans use OS page cache.
pub(super) fn buffer_scale_spans(disk_bytes: usize, scale_bytes: usize) -> bool {
    scale_bytes > 0 && scale_bytes.checked_mul(8).is_some_and(|n| n <= disk_bytes)
}

/// Returns whether PLE tables exceed host page-cache headroom.
pub(super) fn use_direct_io(table_bytes: u64, mem_avail: Option<u64>) -> bool {
    table_bytes >= DIRECT_MIN_BYTES
        && mem_avail.is_none_or(|avail| {
            avail
                < table_bytes
                    .saturating_mul(2)
                    .max(table_bytes.saturating_add(SCALE_RESERVE))
        })
}

/// Returns the host OS page size in bytes.
#[cfg(target_os = "linux")]
pub(super) fn os_page_size() -> usize {
    unsafe extern "C" {
        fn getpagesize() -> std::ffi::c_int;
    }
    // SAFETY: `getpagesize` has no preconditions.
    let n = unsafe { getpagesize() };
    usize::try_from(n).ok().filter(|&p| p > 0).unwrap_or(4096)
}

/// Returns the host OS page size in bytes.
#[cfg(not(target_os = "linux"))]
pub(super) fn os_page_size() -> usize {
    4096
}

/// Selects `O_DIRECT` on large-page kernels or tight RAM.
pub(super) fn direct_for_page(table_bytes: u64, mem_avail: Option<u64>, page_bytes: usize) -> bool {
    table_bytes >= DIRECT_MIN_BYTES
        && (page_bytes > super::COALESCE_BYTES as usize || use_direct_io(table_bytes, mem_avail))
}

/// Minimum buffer byte size worth retaining across launches (64 KiB).
pub(super) const RECYCLE_MIN_BYTES: usize = 64 * 1024;
/// Maximum retained buffers per element type (supports double-buffered prefetch).
const RECYCLE_SLOTS: usize = 2;

/// Bounded reusable output buffer pool avoiding per-launch `mmap`/`munmap`.
#[derive(Default)]
pub(super) struct RecyclePool {
    packed: Vec<Vec<u8>>,
    f32s: Vec<Vec<f32>>,
}

impl RecyclePool {
    pub(super) fn take_packed(&mut self, len: usize, need_zero: bool) -> Vec<u8> {
        if len >= RECYCLE_MIN_BYTES
            && let Some(pos) = best_recycle_slot(&self.packed, len)
        {
            let mut buf = self.packed.swap_remove(pos);
            prep_reused(&mut buf, len, 0u8, need_zero);
            return buf;
        }
        vec![0u8; len]
    }

    pub(super) fn put_packed(&mut self, buf: Vec<u8>) {
        if buf.capacity() >= RECYCLE_MIN_BYTES {
            store_recycle_slot(&mut self.packed, buf);
        }
    }

    pub(super) fn take_f32(&mut self, len: usize, need_zero: bool) -> Vec<f32> {
        if len.saturating_mul(4) >= RECYCLE_MIN_BYTES
            && let Some(pos) = best_recycle_slot(&self.f32s, len)
        {
            let mut buf = self.f32s.swap_remove(pos);
            prep_reused(&mut buf, len, 0.0f32, need_zero);
            return buf;
        }
        vec![0.0f32; len]
    }

    pub(super) fn put_f32(&mut self, buf: Vec<f32>) {
        if buf.capacity().saturating_mul(4) >= RECYCLE_MIN_BYTES {
            store_recycle_slot(&mut self.f32s, buf);
        }
    }
}

fn best_recycle_slot<T>(pool: &[Vec<T>], len: usize) -> Option<usize> {
    let max_cap = len.saturating_mul(4);
    pool.iter()
        .enumerate()
        .filter(|(_, b)| b.capacity() >= len && b.capacity() <= max_cap)
        .min_by_key(|(_, b)| b.capacity())
        .map(|(i, _)| i)
}

fn store_recycle_slot<T>(pool: &mut Vec<Vec<T>>, buf: Vec<T>) {
    if pool.len() < RECYCLE_SLOTS {
        pool.push(buf);
    } else if let Some((idx, smallest)) = pool.iter().enumerate().min_by_key(|(_, b)| b.capacity())
        && buf.capacity() >= smallest.capacity()
    {
        pool[idx] = buf;
    }
}

fn prep_reused<T: Copy>(buf: &mut Vec<T>, len: usize, zero: T, need_zero: bool) {
    if need_zero {
        let keep = buf.len().min(len);
        buf.truncate(keep);
        buf[..keep].fill(zero);
        buf.resize(len, zero);
    } else if buf.len() >= len {
        buf.truncate(len);
    } else {
        buf.resize(len, zero);
    }
}

/// Minimum decoded floats before fanning out across worker threads.
pub(super) const PAR_DECODE_ELEMS: usize = 524_288;

#[derive(Clone, Copy)]
struct OutPtr(*mut f32);
// SAFETY: Callers guarantee disjoint `[dst_off..dst_off + dim]` output slices.
unsafe impl Send for OutPtr {}
// SAFETY: Each item writes its own disjoint output slice.
unsafe impl Sync for OutPtr {}

#[derive(Clone, Copy)]
struct BytePtr(*mut u8);
// SAFETY: Callers guarantee disjoint `[dst_off..dst_off + packed_bytes]` slices.
unsafe impl Send for BytePtr {}
// SAFETY: Each item writes its own disjoint output slice.
unsafe impl Sync for BytePtr {}

fn par_slice<T: Sync>(items: &[T], nt: usize, run: impl Fn(&[T]) + Sync) {
    if nt <= 1 {
        return run(items);
    }
    let chunk = items.len().div_ceil(nt);
    std::thread::scope(|s| {
        for part in items.chunks(chunk) {
            s.spawn(|| run(part));
        }
    });
}

fn par_spans(
    spans: &[super::ShardSpan],
    total: usize,
    nt: usize,
    run: impl Fn(&[super::ShardSpan]) + Sync,
) {
    if nt <= 1 {
        return run(spans);
    }
    let (per, mut cur, mut acc) = (total.div_ceil(nt), 0, 0);
    let mut ranges = Vec::with_capacity(nt);
    for (si, s) in spans.iter().enumerate() {
        acc += s.end - s.start;
        if acc >= per || si + 1 == spans.len() {
            ranges.push(cur..si + 1);
            (cur, acc) = (si + 1, 0);
        }
    }
    std::thread::scope(|s| {
        for range in ranges {
            s.spawn(|| run(&spans[range]));
        }
    });
}

pub(super) fn pack_hits_par(t: &super::TableReader, hits: &[(u64, usize, usize)], out: &mut [u8]) {
    let (pb, nt) = (t.packed_bytes, decode_threads(hits.len(), t.row_dim));
    for &(_, _, d) in hits {
        assert!(d + pb <= out.len(), "PLE packed hit output out of bounds");
    }
    let ptr = BytePtr(out.as_mut_ptr());
    par_slice(hits, nt, |part| {
        let p = ptr;
        for &(_, off, d) in part {
            // SAFETY: Disjoint `d..d + pb` bounds-checked above.
            let dst = unsafe { std::slice::from_raw_parts_mut(p.0.add(d), pb) };
            t.pack_cached(off, dst);
        }
    });
}

pub(super) fn pack_misses_par(t: &super::TableReader, out: &mut [u8]) {
    let (pb, rb, sb) = (t.packed_bytes, t.disk_bytes as u64, t.scale_bytes as u64);
    let nt = decode_threads(t.misses.len(), t.row_dim);
    let is_e8m0 = matches!(t.cfg.format, PleRowFormat::Fp8E8m0Group32);
    for &(_, d) in &t.misses {
        assert!(d + pb <= out.len(), "PLE packed miss output out of bounds");
    }
    let ptr = BytePtr(out.as_mut_ptr());
    par_spans(&t.spans, t.misses.len(), nt, |spans| {
        let p = ptr;
        for s in spans {
            let r0 = t.misses[s.start].0;
            for &(id, d) in &t.misses[s.start..s.end] {
                // SAFETY: Disjoint `d..d + pb` bounds-checked above.
                let dst = unsafe { std::slice::from_raw_parts_mut(p.0.add(d), pb) };
                let rel = s.buf_off + ((id - r0) * rb) as usize;
                if is_e8m0 {
                    let sp = if s.scale_bytes > 0 {
                        let o = s.scale_buf_off + ((id - r0) * sb) as usize;
                        &t.scale_buf[o..o + t.scale_bytes]
                    } else {
                        t.scale_cache
                            .as_ref()
                            .and_then(|c| c.get(id, t.scale_bytes))
                            .expect("PLE scale")
                    };
                    decode_fp8_e8m0_bf16(&t.read_buf[rel..rel + t.disk_bytes], sp, dst);
                } else {
                    dst.copy_from_slice(&t.read_buf[rel..rel + pb]);
                }
            }
        }
    });
}

fn decode_threads(items: usize, dim: usize) -> usize {
    if items.saturating_mul(dim) < PAR_DECODE_ELEMS {
        return 1;
    }
    let avail = std::thread::available_parallelism().map_or(1, usize::from);
    avail.min(items.div_ceil(256)).max(1)
}

pub(super) fn decode_hits_par(
    t: &super::TableReader,
    hits: &[(u64, usize, usize)],
    out: &mut [f32],
) {
    let (dim, cb, nt) = (
        t.row_dim,
        t.cache_bytes,
        decode_threads(hits.len(), t.row_dim),
    );
    for &(_, _, d) in hits {
        assert!(d + dim <= out.len(), "PLE hit output out of bounds");
    }
    let ptr = OutPtr(out.as_mut_ptr());
    par_slice(hits, nt, |part| {
        let p = ptr;
        for &(id, off, d) in part {
            // SAFETY: Disjoint `d..d + dim` bounds-checked above.
            let dst = unsafe { std::slice::from_raw_parts_mut(p.0.add(d), dim) };
            t.decode(id, &t.data[off..off + cb], t.row_scale(id), dst);
        }
    });
}

pub(super) fn decode_misses_par(t: &super::TableReader, out: &mut [f32]) {
    let (dim, rb, sb) = (t.row_dim, t.disk_bytes as u64, t.scale_bytes as u64);
    let nt = decode_threads(t.misses.len(), dim);
    let one = |s: &super::ShardSpan, id: u64, rel: usize, dr: u64, sc: f32, dst: &mut [f32]| {
        if matches!(
            t.cfg.format,
            PleRowFormat::Fp8E8m0Group32 | PleRowFormat::Fp4E8m0Group32 | PleRowFormat::FitqInt8Row
        ) {
            let sp = if s.scale_bytes > 0 {
                let o = s.scale_buf_off + (dr * sb) as usize;
                &t.scale_buf[o..o + t.scale_bytes]
            } else {
                t.scale_cache
                    .as_ref()
                    .and_then(|c| c.get(id, t.scale_bytes))
                    .expect("PLE scale")
            };
            match t.cfg.format {
                PleRowFormat::FitqInt8Row => {
                    let scale = F16(u16::from_le_bytes([sp[0], sp[1]]));
                    fitq::decode_int8_row(&t.read_buf[rel..rel + t.disk_bytes], scale, dst);
                }
                PleRowFormat::Fp4E8m0Group32 => {
                    decode_fp4_e8m0(&t.read_buf[rel..rel + t.disk_bytes], sp, dst);
                }
                _ => {
                    decode_fp8_e8m0(&t.read_buf[rel..rel + t.disk_bytes], sp, dst);
                }
            }
        } else {
            t.decode(id, &t.read_buf[rel..rel + t.cache_bytes], sc, dst);
        }
    };
    for &(_, d) in &t.misses {
        assert!(d + dim <= out.len(), "PLE miss output out of bounds");
    }
    let ptr = OutPtr(out.as_mut_ptr());
    par_spans(&t.spans, t.misses.len(), nt, |spans| {
        let p = ptr;
        for s in spans {
            let (r0, sc) = (t.misses[s.start].0, t.shards[s.shard_idx].fp8_scale);
            for &(id, d) in &t.misses[s.start..s.end] {
                // SAFETY: Disjoint `d..d + dim` bounds-checked above.
                let dst = unsafe { std::slice::from_raw_parts_mut(p.0.add(d), dim) };
                let rel = s.buf_off + ((id - r0) * rb) as usize;
                one(s, id, rel, id - r0, sc, dst);
            }
        }
    });
}

/// Validates shard extents and returns required rows.
pub(super) fn check_shards(
    shards: &[PleShard],
    format: PleRowFormat,
    row_dim: usize,
    offsets: &[i64],
    vocab_sizes: &[i64],
) -> Result<u64, String> {
    let (disk, scale) = (
        format.disk_bytes(row_dim) as u64,
        format.scale_bytes(row_dim) as u64,
    );
    let is_fp8 = matches!(format, PleRowFormat::Fp8(_));
    tessera_kv::ple_io::check_shards(shards, disk, scale, is_fp8, offsets, vocab_sizes)
}

/// Writes a small single-table BF16 PLE fixture into `dir`.
pub fn ple_table_in(dir: &std::path::Path) -> (std::path::PathBuf, super::PleConfig) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    std::fs::create_dir_all(dir).unwrap();
    let (path, rows) = (dir.join(format!("ple-{id}.bin")), 128usize);
    let bytes: Vec<u8> = (0..rows)
        .flat_map(|r| Bf16::from(((r as f32) * 0.037).sin() * 0.2).0.to_le_bytes())
        .collect();
    std::fs::write(&path, &bytes).unwrap();
    let table = super::PleTable {
        shards: vec![PleShard::new(path.clone(), 0, rows as u64)],
        format: PleRowFormat::Bf16,
        multipliers: vec![100003, 200003, 300007],
        offsets: (0..16).map(|h| h * 8).collect(),
        vocab_sizes: vec![8; 16],
        token_map: None,
        row_dim: None,
        cache_rows: None,
        trellis: None,
    };
    (path, super::PleConfig::single(table, 15, 1, 64))
}

/// Writes `n_tables` Engram PLE tables into `dir`.
pub fn engram_tables(dir: &std::path::Path, n_tables: usize) -> super::PleConfig {
    std::fs::create_dir_all(dir).unwrap();
    let (row_dim, stride, vocab_sizes) = (4usize, 128usize, vec![7i64, 11, 13, 17]);
    let (offsets, total_rows) = (vec![0i64, 7, 18, 31], 48usize);
    let tables = (0..n_tables)
        .map(|t| {
            let (path, mut raw) = (
                dir.join(format!("engram_{t}.bin")),
                vec![0u8; total_rows * stride],
            );
            for r in 0..total_rows {
                let (off, sc) = (
                    r * stride,
                    Bf16::from(0.05 + (r % 7) as f32 * 0.02 + t as f32 * 0.01),
                );
                for d in 0..row_dim {
                    raw[off + d] =
                        E4M3::from((((r * 13 + d * 5 + t * 3) % 29) as f32 - 14.0) * 0.25).0;
                }
                raw[off + row_dim..off + row_dim + 2].copy_from_slice(&sc.0.to_le_bytes());
            }
            std::fs::write(&path, &raw).unwrap();
            super::PleTable {
                shards: vec![PleShard::new(path, 0, total_rows as u64)],
                format: PleRowFormat::Fp8RowScale { stride },
                multipliers: vec![101 + t as i64 * 2, 211 + t as i64 * 2, 307 + t as i64 * 2],
                offsets: offsets.clone(),
                vocab_sizes: vocab_sizes.clone(),
                token_map: Some((0..32).map(|i| (i * 3 + t as i32) % 23).collect()),
                row_dim: None,
                cache_rows: None,
                trellis: None,
            }
        })
        .collect();
    super::PleConfig {
        tables,
        pad_token: 31,
        stop_at_eos: false,
        row_dim,
        cache_rows: 16,
    }
}

impl super::TableReader {
    #[inline(always)]
    pub(super) fn pack_cached(&self, off: usize, dst: &mut [u8]) {
        if matches!(self.cfg.format, PleRowFormat::Fp8E8m0Group32) {
            let (codes, scales) = self.data[off..off + self.cache_bytes].split_at(self.row_dim);
            decode_fp8_e8m0_bf16(codes, scales, dst);
        } else {
            dst.copy_from_slice(&self.data[off..off + self.packed_bytes]);
        }
    }

    #[inline(always)]
    pub(super) fn prepare_packed(&mut self, jobs: &[(u64, usize)], out: &mut [u8]) {
        let (cb, pb) = (self.cache_bytes, self.packed_bytes);
        let par_hits = jobs.len().saturating_mul(self.row_dim) >= PAR_DECODE_ELEMS;
        self.hits.clear();
        self.misses.clear();
        self.spans.clear();
        for &(row_id, dst_off) in jobs {
            if let Some(idx) = self.lookup(row_id, true) {
                if par_hits {
                    self.hits.push((row_id, idx * cb, dst_off));
                } else {
                    self.pack_cached(idx * cb, &mut out[dst_off..dst_off + pb]);
                }
            } else {
                self.misses.push((row_id, dst_off));
            }
        }
        if par_hits && !self.hits.is_empty() {
            pack_hits_par(self, &self.hits, out);
        }
        self.build_spans();
    }

    #[inline(always)]
    pub(super) fn finish_packed(&mut self, out: &mut [u8]) {
        if self.spans.is_empty() {
            return;
        }
        let pb = self.packed_bytes;
        let par_misses = self.misses.len().saturating_mul(self.row_dim) >= PAR_DECODE_ELEMS;
        for si in 0..self.spans.len() {
            let s = &self.spans[si];
            let (start, end, bufs) = (s.start, s.end, s.bufs());
            let (r0, mut prev_cached, mut prev_at) = (self.misses[start].0, u64::MAX, 0usize);
            for k in start..end {
                let (row_id, dst_off) = self.misses[k];
                let need_cache = row_id != prev_cached;
                if par_misses && !need_cache {
                    continue;
                }
                if need_cache {
                    (prev_cached, prev_at) = (row_id, self.cache_miss(row_id, r0, bufs, false));
                }
                if !par_misses {
                    self.pack_cached(prev_at, &mut out[dst_off..dst_off + pb]);
                }
            }
        }
        if par_misses {
            pack_misses_par(self, out);
        }
    }

    pub(super) fn prewarm_direct(&mut self) -> std::io::Result<()> {
        use tessera_kv::file_at::FileExt;
        if !self.cfg.multipliers.is_empty() || self.cfg.heads() != 1 || self.scale_bytes > 0 {
            return Ok(());
        }
        let rows = (self.cfg.vocab_sizes[0] as usize).min(self.tags.len());
        if rows == 0 {
            return Ok(());
        }
        let (rb, cb) = (self.disk_bytes, self.cache_bytes);
        let chunk = (4 * 1024 * 1024 / rb).max(1).min(rows);
        let (mut buf, mut row) = (vec![0u8; chunk * rb], self.cfg.offsets[0] as u64);
        let (end_row, mut shard_idx) = (row + rows as u64, self.shard_for(row));
        while row < end_row {
            let s = &self.shards[shard_idx];
            let take = ((s.row_end - row).min(end_row - row) as usize).min(chunk);
            let at = s.data_offset + (row - s.row_start) * rb as u64;
            self.files[s.file_idx].read_exact_at(&mut buf[..take * rb], at)?;
            let row_end = s.row_end;
            for i in 0..take {
                let (row_id, src) = (row + i as u64, i * rb);
                let idx = self.insert_slot(row_id, false);
                self.data[idx * cb..idx * cb + cb].copy_from_slice(&buf[src..src + cb]);
                self.tags[idx] = row_id;
            }
            row += take as u64;
            shard_idx += usize::from(row == row_end);
        }
        Ok(())
    }
}

impl super::PleStore {
    /// Configures rank-owned head sharding and loads owned scale tables.
    pub fn set_rank_shard(&mut self, rank: usize, world: usize) {
        self.state.clear_bufs();
        let inner = self.state.reclaim(self.bg.as_ref());
        let ok = world > 1
            && rank < world
            && !inner.tables.is_empty()
            && inner
                .tables
                .iter()
                .all(|t| t.cfg.heads() >= world && t.cfg.heads().is_multiple_of(world));
        inner.shard = ok.then_some((rank, world));
        self.head_meta = inner
            .tables
            .iter()
            .map(|t| (t.cfg.heads(), t.row_dim))
            .collect();
        self.can_shard = ok;
        if !ok {
            return;
        }
        let sharded = inner
            .tables
            .iter()
            .try_fold(0u64, |a, t| {
                a.checked_add(RangeCache::strided_bytes(
                    &t.cfg.vocab_sizes,
                    t.scale_bytes,
                    rank,
                    world,
                )?)
            })
            .filter(|&n| n > 0 && n <= SCALE_RAM_CAP);
        let Some(sharded_bytes) = sharded else {
            return;
        };
        let cache_bytes = inner.tables.iter().fold(0u64, |a, t| {
            a.saturating_add(table_cache_bytes(t.tags.len(), t.cache_bytes))
        });
        let need = sharded_bytes
            .saturating_add(cache_bytes)
            .saturating_add(SCALE_RESERVE);
        if sharded_bytes > SCALE_TINY_BYTES
            && !tessera_kv::mem_available().is_some_and(|m| m >= need)
        {
            return;
        }
        for t in inner.tables.iter_mut().filter(|t| t.scale_bytes > 0) {
            let sh: Vec<_> = t
                .shards
                .iter()
                .map(|s| (s.row_start, s.row_end, s.file_idx, s.scale_offset))
                .collect();
            let heads = (t.cfg.offsets.as_slice(), t.cfg.vocab_sizes.as_slice());
            t.scale_cache =
                RangeCache::load_strided(&t.files, &sh, heads, t.scale_bytes, (rank, world)).ok();
        }
    }

    /// Resident host RAM footprint for cache and loaded scales.
    pub fn host_bytes(&mut self) -> u64 {
        let inner = self.state.reclaim(self.bg.as_ref());
        inner
            .tables
            .iter()
            .map(|t| {
                let cache = table_cache_bytes(t.tags.len(), t.cache_bytes);
                let scales = t.scale_cache.as_ref().map_or(0, RangeCache::bytes);
                cache.saturating_add(scales)
            })
            .fold(0u64, u64::saturating_add)
    }

    /// Whether decode head-sharding is enabled across `world` ranks.
    pub fn can_head_shard(&self, world: usize) -> bool {
        self.can_shard
            && world > 1
            && self
                .head_meta
                .iter()
                .all(|&(h, _)| h >= world && h.is_multiple_of(world))
    }

    /// Per-table `(heads, row_dim)` metadata and total `embed_dim`.
    pub fn shard_layout(&self) -> (&[(usize, usize)], usize) {
        (&self.head_meta, self.embed_dim)
    }

    /// Fills this rank's owned head shard as `f32` values.
    pub fn fill_head_shard(
        &mut self,
        rows: &[crate::Row],
        filled: usize,
        rank: usize,
        world: usize,
    ) -> io::Result<Vec<f32>> {
        self.fill_out(rows, filled, None, None, Some((rank, world)), false)
            .map(super::shard::PrefetchOut::into_f32)
    }
}

pub(super) fn hash_all_tables<'a>(
    tables: impl IntoIterator<Item = &'a super::PleTable>,
    history: &[i32],
    eos: (i32, bool),
    ids: &mut [u64],
) {
    let mut off = 0;
    for table in tables {
        let heads = table.heads();
        tessera_kv::ple_io::hash_token(
            &table.multipliers,
            &table.offsets,
            &table.vocab_sizes,
            table.token_map.as_deref(),
            history,
            eos,
            &mut ids[off..off + heads],
        );
        off += heads;
    }
}

/// Resolves open file handles for `shards`, preferring pinned handles.
pub(super) fn open_shard_files(
    shards: &[super::PleShard],
    open_files: &mut std::collections::HashMap<std::path::PathBuf, Arc<std::fs::File>>,
) -> std::io::Result<(Vec<Arc<std::fs::File>>, Vec<usize>)> {
    let (mut files, mut local, mut indices) = (
        Vec::new(),
        std::collections::HashMap::new(),
        Vec::with_capacity(shards.len()),
    );
    for s in shards {
        let idx = if let Some(f) = &s.file {
            files.push(Arc::clone(f));
            files.len() - 1
        } else if let Some(&i) = local.get(&s.path) {
            i
        } else {
            let file = if let Some(f) = open_files.get(&s.path) {
                Arc::clone(f)
            } else {
                let f = Arc::new(std::fs::File::open(&s.path)?);
                advise_random(&f);
                open_files.insert(s.path.clone(), Arc::clone(&f));
                f
            };
            files.push(file);
            *local
                .entry(s.path.clone())
                .insert_entry(files.len() - 1)
                .get()
        };
        indices.push(idx);
    }
    Ok((files, indices))
}
