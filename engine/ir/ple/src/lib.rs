//! Host-side n-gram embedding tables for layer PLE / Engram inputs.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};
use tessera_mem::Tensor;

mod format;
#[cfg(test)]
mod format_test;
#[cfg(test)]
mod ple_test;
mod pool;
#[cfg(test)]
mod pool_test;
mod shard;
#[cfg(test)]
mod shard_test;
pub use format::{HEAD_SHARD_MAX_ROWS, PleShard, engram_tables, ple_table_in};
use format::{
    RecyclePool, check_shards, direct_for_page, hash_all_tables, open_shard_files, os_page_size,
    ple_disk_bytes, table_cache_bytes,
};
use pool::{BgWorker, HintMode, MultiSpan, ReadPool, StoreState, read_multi};
pub use shard::{f32_ne_bytes, scatter_head_shards, scatter_packed_shards};
use tessera_kv::file_at::{RangeCache, check_extent, open_direct_map};
pub use tessera_mem::ple::{PleRowFormat, TrellisScales};
use tessera_mem::trellis::{self, Codebook};

/// A token at a position, in a slot's sequence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Row {
    pub slot: u32,
    pub token: u32,
    pub position: u32,
}

/// Checks that inverse row map is injective and in bounds.
pub(crate) fn valid_inv(rows_len: usize, filled: Option<usize>, inv: Option<&[u32]>) -> bool {
    let Some(inv) = inv else {
        return true;
    };
    if inv.len() != rows_len {
        return false;
    }
    let Some(n) = filled else {
        let mut seen = std::collections::HashSet::with_capacity(inv.len());
        return inv.iter().all(|&dst| seen.insert(dst));
    };
    let mut seen = vec![false; n];
    inv.iter().all(|&dst| {
        seen.get_mut(dst as usize)
            .is_some_and(|s| !std::mem::replace(s, true))
    })
}

/// Configuration for one on-disk n-gram embedding table.
#[derive(Clone, Debug)]
pub struct PleTable {
    /// Contiguous row shards covering logical rows `0..total_rows`.
    pub shards: Vec<PleShard>,
    pub format: PleRowFormat,
    /// One per n-gram place, the current token first.
    pub multipliers: Vec<i64>,
    /// Per head, its first row. Bigram heads come first.
    pub offsets: Vec<i64>,
    /// Per head, its row count.
    pub vocab_sizes: Vec<i64>,
    pub token_map: Option<Vec<i32>>,
    pub row_dim: Option<usize>,
    pub cache_rows: Option<usize>,
    pub trellis: Option<Arc<TrellisScales>>,
}

impl PleTable {
    pub fn heads(&self) -> usize {
        self.offsets.len()
    }

    fn misfit(&self, row_dim: usize) -> Option<String> {
        let (heads, n_v, n_m) = (self.heads(), self.vocab_sizes.len(), self.multipliers.len());
        if row_dim == 0 {
            return Some("PLE row_dim must be positive".into());
        }
        if n_v != heads {
            return Some(format!("{heads} offsets != {n_v} vocab sizes"));
        }
        if n_m == 0 {
            if heads != 1 {
                return Some(format!("direct table requires 1 head, got {heads}"));
            }
        } else {
            let orders = n_m.saturating_sub(1);
            if orders == 0 {
                return Some(format!("{n_m} multipliers, want 2 or more"));
            }
            if heads == 0 || !heads.is_multiple_of(orders) {
                return Some(format!(
                    "{heads} heads do not split over {orders} n-gram orders"
                ));
            }
        }
        if let Some(err) = self.format.validate(row_dim) {
            return Some(err);
        }
        let needed_rows = match check_shards(
            &self.shards,
            self.format,
            row_dim,
            &self.offsets,
            &self.vocab_sizes,
        ) {
            Ok(n) => n,
            Err(e) => return Some(e),
        };
        let is_trellis = matches!(self.format, PleRowFormat::RowTrellis { .. });
        match (is_trellis, &self.trellis) {
            (true, Some(sc)) if sc.suh.len() != row_dim => {
                Some(format!("trellis suh len {} != {row_dim}", sc.suh.len()))
            }
            (true, Some(sc)) if (sc.svh.len() as u64) < needed_rows => {
                Some(format!("trellis svh len {} < {needed_rows}", sc.svh.len()))
            }
            (true, None) => Some("row trellis requires scales".into()),
            (false, Some(_)) => Some("trellis scales require RowTrellis".into()),
            _ => None,
        }
    }
}

/// Configuration for on-disk PLE tables concatenated per row.
#[derive(Clone, Debug)]
pub struct PleConfig {
    pub tables: Vec<PleTable>,
    pub pad_token: i32,
    /// When true, tokens at or before `pad_token` read as `pad_token`.
    pub stop_at_eos: bool,
    pub row_dim: usize,
    pub cache_rows: usize,
}

impl PleConfig {
    /// Default cache size per table: 524,288 rows.
    pub const DEFAULT_CACHE_ROWS: usize = 1 << 19;

    /// Single-table config with EOS boundary stopping.
    pub fn single(table: PleTable, pad_token: i32, row_dim: usize, cache_rows: usize) -> Self {
        Self {
            tables: vec![table],
            pad_token,
            stop_at_eos: true,
            row_dim,
            cache_rows,
        }
    }

    /// Direct token embedding table indexed by token id.
    pub fn direct(
        path: PathBuf,
        data_offset: u64,
        format: PleRowFormat,
        vocab: usize,
        row_dim: usize,
        cache_rows: usize,
    ) -> Self {
        let table = PleTable {
            shards: vec![PleShard::new(path, data_offset, vocab as u64)],
            format,
            multipliers: Vec::new(),
            offsets: vec![0],
            vocab_sizes: vec![vocab as i64],
            token_map: None,
            row_dim: None,
            cache_rows: None,
            trellis: None,
        };
        let mut cfg = Self::single(table, 0, row_dim, cache_rows);
        cfg.stop_at_eos = false;
        cfg
    }

    /// Direct row-trellis embedding table indexed by token id.
    pub fn row_trellis(
        path: PathBuf,
        data_offset: u64,
        k: u32,
        codebook: Codebook,
        scales: Arc<TrellisScales>,
        cache_rows: usize,
    ) -> Self {
        let (vocab, row_dim) = (scales.svh.len(), scales.suh.len());
        let fmt = PleRowFormat::RowTrellis { k, codebook };
        let mut cfg = Self::direct(path, data_offset, fmt, vocab, row_dim, cache_rows);
        cfg.tables[0].trellis = Some(scales);
        cfg
    }

    pub fn heads(&self) -> usize {
        self.tables.iter().map(PleTable::heads).sum()
    }

    pub fn embed_dim(&self) -> usize {
        self.tables
            .iter()
            .map(|t| t.row_dim.unwrap_or(self.row_dim) * t.heads())
            .sum()
    }

    /// Resident host cache bytes allocated by opening this config.
    pub fn host_bytes(&self) -> u64 {
        self.tables
            .iter()
            .map(|t| {
                let dim = t.row_dim.unwrap_or(self.row_dim);
                let cap = t
                    .cache_rows
                    .unwrap_or(self.cache_rows)
                    .max(1)
                    .next_power_of_two();
                table_cache_bytes(cap, t.format.cache_bytes(dim))
            })
            .fold(0u64, u64::saturating_add)
    }

    fn misfit(&self) -> Option<String> {
        if self.tables.is_empty() {
            return Some("PLE requires at least one table".into());
        }
        self.tables
            .iter()
            .find_map(|t| t.misfit(t.row_dim.unwrap_or(self.row_dim)))
    }

    #[cfg(test)]
    pub(crate) fn hash_token(&self, history: &[i32], ids: &mut [u64]) {
        hash_all_tables(
            &self.tables,
            history,
            (self.pad_token, self.stop_at_eos),
            ids,
        );
    }
}

/// Maximum byte span for coalesced disk reads.
const COALESCE_BYTES: u64 = 4096;

struct ShardEntry {
    file_idx: usize,
    data_offset: u64,
    scale_offset: u64,
    row_start: u64,
    row_end: u64,
    fp8_scale: f32,
}

struct ShardSpan {
    file_idx: usize,
    shard_idx: usize,
    at: u64,
    bytes: usize,
    buf_off: usize,
    start: usize,
    end: usize,
    scale_at: u64,
    scale_bytes: usize,
    scale_buf_off: usize,
    scale_remote: bool,
}

impl ShardSpan {
    /// Data offset, scale offset, and whether scales are on disk.
    fn bufs(&self) -> (usize, usize, bool) {
        (self.buf_off, self.scale_buf_off, self.scale_bytes > 0)
    }
}

struct TableReader {
    files: Vec<Arc<File>>,
    direct_files: Vec<Option<Arc<File>>>,
    shards: Vec<ShardEntry>,
    uniform_scale: f32,
    has_shard_scales: bool,
    cfg: PleTable,
    row_dim: usize,
    disk_bytes: usize,
    scale_bytes: usize,
    cache_bytes: usize,
    packed_bytes: usize,
    scale_cache: Option<RangeCache>,
    tags: Vec<u64>,
    data: Vec<u8>,
    clock: Vec<u16>,
    ways: usize,
    way_mask: usize,
    set_mask: usize,
    read_buf: Vec<u8>,
    scale_buf: Vec<u8>,
    hits: Vec<(u64, usize, usize)>,
    misses: Vec<(u64, usize)>,
    spans: Vec<ShardSpan>,
}

impl TableReader {
    fn open(
        cfg: PleTable,
        row_dim: usize,
        cache_rows: usize,
        use_direct: bool,
        open_files: &mut HashMap<PathBuf, Arc<File>>,
        open_direct: &mut HashMap<PathBuf, Option<Arc<File>>>,
    ) -> io::Result<Self> {
        let (files, file_indices) = open_shard_files(&cfg.shards, open_files)?;
        let direct_files = if use_direct {
            let ent: Vec<_> = cfg
                .shards
                .iter()
                .zip(&file_indices)
                .map(|(s, &i)| (s.path.as_path(), s.file.is_some(), i))
                .collect();
            open_direct_map(&ent, &files, 0, open_direct)
        } else {
            vec![None; files.len()]
        };
        let base_scale = match cfg.format {
            PleRowFormat::Fp8(s) => s,
            _ => 1.0,
        };
        let mut row_start = 0u64;
        let shards: Vec<_> = cfg
            .shards
            .iter()
            .zip(file_indices)
            .map(|(s, file_idx)| {
                let row_end = row_start + s.rows;
                let e = ShardEntry {
                    file_idx,
                    data_offset: s.data_offset,
                    scale_offset: s.scale_offset.unwrap_or(0),
                    row_start,
                    row_end,
                    fp8_scale: s.fp8_scale.unwrap_or(base_scale),
                };
                row_start = row_end;
                e
            })
            .collect();
        let uniform_scale = shards[0].fp8_scale;
        let has_shard_scales = matches!(cfg.format, PleRowFormat::Fp8(_))
            && shards
                .iter()
                .any(|s| s.fp8_scale.to_bits() != uniform_scale.to_bits());
        let cap = cache_rows.max(1).next_power_of_two();
        let (disk_bytes, scale_bytes, cache_bytes) = (
            cfg.format.disk_bytes(row_dim),
            cfg.format.scale_bytes(row_dim),
            cfg.format.cache_bytes(row_dim),
        );
        let packed_bytes = match cfg.format {
            PleRowFormat::Fp8E8m0Group32 => row_dim * 2,
            _ => cache_bytes,
        };
        let (ways, sets) = (cap.min(4), cap / cap.min(4));
        let read_buf = vec![0u8; COALESCE_BYTES.max(disk_bytes as u64) as usize];
        Ok(Self {
            files,
            direct_files,
            shards,
            uniform_scale,
            has_shard_scales,
            row_dim,
            disk_bytes,
            scale_bytes,
            cache_bytes,
            packed_bytes,
            scale_cache: None,
            tags: vec![u64::MAX; cap],
            data: vec![0u8; cap * cache_bytes],
            clock: vec![0u16; sets],
            ways,
            way_mask: ways - 1,
            set_mask: sets - 1,
            read_buf,
            scale_buf: Vec::new(),
            hits: Vec::new(),
            misses: Vec::new(),
            spans: Vec::new(),
            cfg,
        })
    }

    fn shard_for(&self, row_id: u64) -> usize {
        if self.shards.len() == 1 {
            return 0;
        }
        self.shards.partition_point(|s| s.row_end <= row_id)
    }

    fn row_scale(&self, row_id: u64) -> f32 {
        if self.has_shard_scales {
            return self.shards[self.shard_for(row_id)].fp8_scale;
        }
        self.uniform_scale
    }

    fn decode(&self, row_id: u64, raw: &[u8], fp8_scale: f32, dst: &mut [f32]) {
        if let PleRowFormat::RowTrellis { k, codebook } = self.cfg.format {
            let sc = self.cfg.trellis.as_ref().expect("trellis scales");
            trellis::decode_row(k, codebook, raw, &sc.suh, sc.svh[row_id as usize], dst)
                .expect("validated row trellis");
            return;
        }
        self.cfg.format.decode(self.row_dim, raw, fp8_scale, dst);
    }

    #[inline(always)]
    fn set_index(&self, row_id: u64) -> usize {
        (row_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) as usize) & self.set_mask
    }

    #[inline(always)]
    fn lookup(&mut self, row_id: u64, consume: bool) -> Option<usize> {
        let set = self.set_index(row_id);
        let base = set * self.ways;
        for w in 0..self.ways {
            if self.tags[base + w] == row_id {
                if consume {
                    let wbit = 1u16 << (8 + w);
                    if (self.clock[set] & wbit) != 0 {
                        self.clock[set] &= !wbit;
                    } else {
                        self.clock[set] |= 1u16 << w;
                    }
                }
                return Some(base + w);
            }
        }
        None
    }

    #[inline(always)]
    fn insert_slot(&mut self, row_id: u64, warmed: bool) -> usize {
        let (set, ways) = (self.set_index(row_id), self.ways);
        let base = set * ways;
        if ways == 1 {
            return base;
        }
        for w in 0..ways {
            let tag = self.tags[base + w];
            if tag == row_id || tag == u64::MAX {
                let wbit = 1u16 << (8 + w);
                if tag == u64::MAX && warmed {
                    self.clock[set] |= wbit;
                } else if !warmed {
                    self.clock[set] &= !wbit;
                }
                return base + w;
            }
        }
        // Protect hot ways from scans, aging when almost full.
        let (state, wm) = (self.clock[set], (1u16 << ways) - 1);
        let (mut refs, hand) = (state & wm, ((state >> 4) as usize) & self.way_mask);
        let (mut age, mut wbits) = ((state >> 6) & 3, (state >> 8) & wm);
        let victim = if refs == wm {
            (refs, age) = (0, 0);
            hand
        } else {
            let mut v = hand;
            while (refs & (1u16 << v)) != 0 {
                v = (v + 1) & self.way_mask;
            }
            if refs.count_ones() as usize + 1 >= ways {
                age = (age + 1) & 3;
                if age == 0 {
                    refs &= !(1u16 << ((v + 1) & self.way_mask));
                }
            }
            v
        };
        if warmed {
            wbits |= 1u16 << victim;
        } else {
            wbits &= !(1u16 << victim);
        }
        let next = (victim + 1) & self.way_mask;
        self.clock[set] = (refs & wm) | ((next as u16) << 4) | (age << 6) | (wbits << 8);
        base + victim
    }

    #[inline(always)]
    fn prepare(&mut self, jobs: &[(u64, usize)], mut out: Option<&mut [f32]>) -> bool {
        let dim = self.row_dim;
        let consume = out.is_some();
        let par_hits = consume && jobs.len().saturating_mul(dim) >= format::PAR_DECODE_ELEMS;
        self.hits.clear();
        self.misses.clear();
        self.spans.clear();
        for &(row_id, dst_off) in jobs {
            if let Some(idx) = self.lookup(row_id, consume) {
                if par_hits {
                    self.hits.push((row_id, idx * self.cache_bytes, dst_off));
                } else if let Some(out) = out.as_deref_mut() {
                    let (off, scale) = (idx * self.cache_bytes, self.row_scale(row_id));
                    let raw = &self.data[off..off + self.cache_bytes];
                    self.decode(row_id, raw, scale, &mut out[dst_off..dst_off + dim]);
                }
            } else {
                self.misses.push((row_id, dst_off));
            }
        }
        if par_hits
            && !self.hits.is_empty()
            && let Some(out) = out
        {
            format::decode_hits_par(self, &self.hits, out);
        }
        self.build_spans();
        !self.spans.is_empty()
    }

    fn build_spans(&mut self) {
        if self.misses.is_empty() {
            return;
        }
        self.misses.sort_unstable_by_key(|&(row_id, _)| row_id);
        let (rb, sb) = (self.disk_bytes as u64, self.scale_bytes as u64);
        let (max_span_rows, mut total_bytes, mut total_scale) =
            ((COALESCE_BYTES / rb).max(1), 0usize, 0usize);
        let (mut i, mut shard_idx) = (0, 0usize);
        while i < self.misses.len() {
            let r0 = self.misses[i].0;
            if r0 >= self.shards[shard_idx].row_end {
                shard_idx = self.shard_for(r0);
            }
            let shard = &self.shards[shard_idx];
            let mut j = i + 1;
            while j < self.misses.len()
                && self.misses[j].0 < shard.row_end
                && self.misses[j].0 - r0 < max_span_rows
            {
                j += 1;
            }
            let last_r = self.misses[j - 1].0;
            let (span_rows, off) = (last_r - r0 + 1, r0 - shard.row_start);
            let cached = self
                .scale_cache
                .as_ref()
                .is_some_and(|s| s.covers(r0, last_r));
            let (bytes, s_bytes) = (
                (span_rows * rb) as usize,
                if cached { 0 } else { (span_rows * sb) as usize },
            );
            self.spans.push(ShardSpan {
                file_idx: shard.file_idx,
                shard_idx,
                at: shard.data_offset + off * rb,
                bytes,
                buf_off: total_bytes,
                start: i,
                end: j,
                scale_at: shard.scale_offset + off * sb,
                scale_bytes: s_bytes,
                scale_buf_off: total_scale,
                scale_remote: false,
            });
            (total_bytes, total_scale, i) = (total_bytes + bytes, total_scale + s_bytes, j);
        }
        self.read_buf
            .resize(self.read_buf.len().max(total_bytes), 0);
        self.scale_buf
            .resize(self.scale_buf.len().max(total_scale), 0);
    }

    #[inline(always)]
    fn cache_miss(
        &mut self,
        row_id: u64,
        r0: u64,
        (bo, so, disk_sc): (usize, usize, bool),
        warm: bool,
    ) -> usize {
        let (cb, db, sb) = (self.cache_bytes, self.disk_bytes, self.scale_bytes);
        let at = self.insert_slot(row_id, warm) * cb;
        let rel = bo + ((row_id - r0) * db as u64) as usize;
        if sb == 0 {
            self.data[at..at + cb].copy_from_slice(&self.read_buf[rel..rel + cb]);
        } else {
            let sc = if disk_sc {
                let srel = so + ((row_id - r0) * sb as u64) as usize;
                &self.scale_buf[srel..srel + sb]
            } else {
                self.scale_cache
                    .as_ref()
                    .and_then(|c| c.get(row_id, sb))
                    .expect("cached PLE scale")
            };
            self.data[at..at + db].copy_from_slice(&self.read_buf[rel..rel + db]);
            self.data[at + db..at + cb].copy_from_slice(sc);
        }
        self.tags[at / cb] = row_id;
        at
    }

    #[inline(always)]
    fn finish(&mut self, mut out: Option<&mut [f32]>) {
        if self.spans.is_empty() {
            return;
        }
        let dim = self.row_dim;
        let par_misses =
            out.is_some() && self.misses.len().saturating_mul(dim) >= format::PAR_DECODE_ELEMS;
        for si in 0..self.spans.len() {
            let s = &self.spans[si];
            let (start, end, bufs) = (s.start, s.end, s.bufs());
            let (r0, scale) = (self.misses[start].0, self.shards[s.shard_idx].fp8_scale);
            let (mut prev_cached, mut prev_at) = (u64::MAX, 0usize);
            for k in start..end {
                let (row_id, dst_off) = self.misses[k];
                let need_cache = row_id != prev_cached;
                if (out.is_none() || par_misses) && !need_cache {
                    continue;
                }
                if need_cache {
                    let at = self.cache_miss(row_id, r0, bufs, out.is_none());
                    (prev_cached, prev_at) = (row_id, at);
                }
                if !par_misses && let Some(out) = out.as_deref_mut() {
                    let src = &self.data[prev_at..prev_at + self.cache_bytes];
                    self.decode(row_id, src, scale, &mut out[dst_off..dst_off + dim]);
                }
            }
        }
        if par_misses && let Some(out) = out {
            format::decode_misses_par(self, out);
        }
    }
}

#[derive(Default)]
struct PleInner {
    tables: Vec<TableReader>,
    pool: Option<ReadPool>,
    pad_token: i32,
    stop_at_eos: bool,
    embed_dim: usize,
    shard: Option<(usize, usize)>,
    tokens: Vec<Vec<i32>>,
    jobs: Vec<Vec<(u64, usize)>>,
    multi: Vec<MultiSpan>,
    cold: Vec<MultiSpan>,
    ids_buf: Vec<u64>,
    warm_hist: Vec<i32>,
    repeat_buf: Vec<(usize, usize)>,
    slot_last: Vec<Option<(u32, usize)>>,
    recycle: Arc<Mutex<RecyclePool>>,
}

impl PleInner {
    fn collect_spans(&mut self) {
        self.multi.clear();
        for table in &mut self.tables {
            let buffer_scales = format::buffer_scale_spans(table.disk_bytes, table.scale_bytes);
            for s in &table.spans {
                let direct = table.direct_files[s.file_idx]
                    .as_deref()
                    .map(|f| f as *const File);
                self.multi.push(MultiSpan {
                    file: &*table.files[s.file_idx],
                    direct,
                    at: s.at,
                    bytes: s.bytes,
                    // SAFETY: Each span covers a disjoint slice of `table.read_buf`.
                    dst: unsafe { table.read_buf.as_mut_ptr().add(s.buf_off) },
                });
                if s.scale_bytes > 0 && !s.scale_remote {
                    self.multi.push(MultiSpan {
                        file: &*table.files[s.file_idx],
                        direct: (!buffer_scales).then_some(direct).flatten(),
                        at: s.scale_at,
                        bytes: s.scale_bytes,
                        // SAFETY: Disjoint slice of `table.scale_buf`.
                        dst: unsafe { table.scale_buf.as_mut_ptr().add(s.scale_buf_off) },
                    });
                }
            }
        }
    }

    fn run_spans(&mut self, mut out: Option<&mut [f32]>) -> io::Result<()> {
        self.collect_spans();
        if !self.multi.is_empty() {
            read_multi(&mut self.pool, &self.multi, &mut self.cold)?;
            for table in &mut self.tables {
                table.finish(out.as_deref_mut());
            }
        }
        Ok(())
    }

    fn fetch_all(&mut self, out: &mut [f32]) -> io::Result<()> {
        for (table, jobs) in self.tables.iter_mut().zip(&self.jobs) {
            table.prepare(jobs, Some(out));
        }
        self.run_spans(Some(out))
    }
}

/// Set-associative host cache and reader for PLE tables.
pub struct PleStore {
    stateful: bool,
    direct: Option<(usize, usize, PleRowFormat)>,
    cache_len: usize,
    embed_dim: usize,
    packed_form: Option<&'static str>,
    packed_row_bytes: usize,
    packed_prefetch: bool,
    can_shard: bool,
    has_scales: bool,
    head_meta: Vec<(usize, usize)>,
    packed_meta: Vec<(usize, usize)>,
    state: StoreState,
    recycle: Arc<Mutex<RecyclePool>>,
    bg: Option<BgWorker>,
    hint: Option<(Vec<Row>, HintMode)>,
    last_warm: Vec<Row>,
}

impl Drop for PleStore {
    fn drop(&mut self) {
        self.state.finish(self.bg.as_ref());
    }
}

impl PleInner {
    fn prewarm_direct(&mut self) -> io::Result<()> {
        for table in &mut self.tables {
            table.prewarm_direct()?;
        }
        Ok(())
    }

    fn ensure_slot(&mut self, slot: usize) {
        if self.tokens.len() <= slot {
            self.tokens.resize_with(slot + 1, Vec::new);
        }
    }

    fn seed(&mut self, slot: u32, prefix: &[u32]) {
        let s = slot as usize;
        self.ensure_slot(s);
        self.tokens[s].clear();
        self.tokens[s].extend(prefix.iter().map(|&t| t as i32));
    }

    fn total_heads(&self) -> usize {
        self.tables.iter().map(|t| t.cfg.heads()).sum()
    }

    fn queue_ids(
        &mut self,
        row_base: Option<usize>,
        shard: Option<(usize, usize)>,
        packed: bool,
    ) -> bool {
        let (mut h_off, mut col_off, mut skipped) = (0, 0, false);
        for (ti, table) in self.tables.iter().enumerate() {
            let (heads, (start, step)) = (table.cfg.heads(), shard.unwrap_or((0, 1)));
            let unit = if packed {
                table.packed_bytes
            } else {
                table.row_dim
            };
            for (lh, h) in (start..heads).step_by(step).enumerate() {
                let id = self.ids_buf[h_off + h];
                if id != u64::MAX {
                    self.jobs[ti].push((id, row_base.map_or(0, |b| b + col_off + lh * unit)));
                } else {
                    skipped = true;
                }
            }
            (h_off, col_off) = (h_off + heads, col_off + (heads / step) * unit);
        }
        skipped
    }

    fn take_packed(&self, len: usize, need_zero: bool) -> Vec<u8> {
        if len < format::RECYCLE_MIN_BYTES {
            return vec![0u8; len];
        }
        self.recycle
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take_packed(len, need_zero)
    }

    fn take_f32(&self, len: usize, need_zero: bool) -> Vec<f32> {
        if len.saturating_mul(4) < format::RECYCLE_MIN_BYTES {
            return vec![0.0f32; len];
        }
        self.recycle
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take_f32(len, need_zero)
    }

    fn prep_jobs(&mut self) {
        self.ids_buf.resize(self.total_heads(), 0);
        self.jobs.iter_mut().for_each(Vec::clear);
    }

    fn eos(&self) -> (i32, bool) {
        (self.pad_token, self.stop_at_eos)
    }

    fn fill_tokens(&mut self, tokens: &[u32], filled: usize) -> io::Result<Tensor> {
        let width = self.embed_dim;
        let mut out = vec![0.0f32; filled * width];
        self.prep_jobs();
        for (r, &tok) in tokens.iter().enumerate() {
            hash_rows(&self.tables, &[tok as i32], self.eos(), &mut self.ids_buf);
            self.queue_ids(Some(r * width), None, false);
        }
        self.fetch_all(&mut out)?;
        format::pad_tail(&mut out, tokens.len(), filled, width, None);
        Ok(Tensor::f32(vec![filled, width], out))
    }
}

fn hash_rows(tables: &[TableReader], history: &[i32], eos: (i32, bool), ids: &mut [u64]) {
    hash_all_tables(tables.iter().map(|t| &t.cfg), history, eos, ids);
}

/// Wraps `out` as the `[rows, width]` owned-slice tensor.
fn owned_tensor(out: Vec<f32>, filled: usize, own: Option<(usize, usize)>, width: usize) -> Tensor {
    Tensor::f32(vec![own.map_or(filled, |(lo, hi)| hi - lo), width], out)
}

impl PleStore {
    pub fn open(cfg: PleConfig) -> io::Result<Self> {
        if let Some(why) = cfg.misfit() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, why));
        }
        let (embed_dim, packed_form) = (cfg.embed_dim(), cfg.packed_form());
        let stateful = cfg.tables.iter().any(|t| !t.multipliers.is_empty());
        let direct = match cfg.tables.as_slice() {
            [t] if t.multipliers.is_empty() && t.token_map.is_none() && t.offsets == [0] => {
                Some((t.vocab_sizes[0] as usize, embed_dim, t.format))
            }
            _ => None,
        };
        let use_direct = direct_for_page(
            ple_disk_bytes(&cfg),
            tessera_kv::mem_available(),
            os_page_size(),
        );
        let (n_tables, mut open_files, mut open_direct) =
            (cfg.tables.len(), HashMap::new(), HashMap::new());
        let tables = cfg
            .tables
            .into_iter()
            .map(|t| {
                let (rd, cr) = (
                    t.row_dim.unwrap_or(cfg.row_dim),
                    t.cache_rows.unwrap_or(cfg.cache_rows),
                );
                TableReader::open(t, rd, cr, use_direct, &mut open_files, &mut open_direct)
            })
            .collect::<io::Result<Vec<_>>>()?;
        let has_scales = tables.iter().any(|t| t.scale_bytes > 0);
        let packed_meta: Vec<_> = tables
            .iter()
            .map(|t| (t.cfg.heads(), t.packed_bytes))
            .collect();
        let packed_row_bytes = packed_meta.iter().map(|&(h, pb)| h * pb).sum();
        let cache_len = cfg.cache_rows.max(1).next_power_of_two();
        let recycle = Arc::new(Mutex::new(RecyclePool::default()));
        Ok(Self {
            stateful,
            direct,
            cache_len,
            embed_dim,
            packed_form,
            packed_row_bytes,
            packed_prefetch: false,
            can_shard: false,
            has_scales,
            head_meta: Vec::new(),
            packed_meta,
            state: StoreState::idle(PleInner {
                tables,
                pad_token: cfg.pad_token,
                stop_at_eos: cfg.stop_at_eos,
                embed_dim,
                jobs: vec![Vec::new(); n_tables],
                recycle: Arc::clone(&recycle),
                ..PleInner::default()
            }),
            recycle,
            bg: None,
            hint: None,
            last_warm: Vec::new(),
        })
    }

    /// Whether any table depends on prior token history (n-gram multipliers).
    pub fn is_stateful(&self) -> bool {
        self.stateful
    }

    /// Direct unmapped `(vocab, hidden, format)` for plain token embeddings.
    pub fn direct_spec(&self) -> Option<(usize, usize, PleRowFormat)> {
        self.direct
    }

    /// Cache capacity in rows (power of two).
    pub fn cache_len(&self) -> usize {
        self.cache_len
    }

    /// Verifies every open backing file covers its declared shard rows.
    pub fn check_extent(&mut self) -> io::Result<()> {
        for t in &self.state.reclaim(self.bg.as_ref()).tables {
            for s in &t.shards {
                let (f, n) = (&t.files[s.file_idx], s.row_end - s.row_start);
                check_extent(f, s.data_offset, n, t.disk_bytes)?;
                if t.scale_bytes > 0 {
                    check_extent(f, s.scale_offset, n, t.scale_bytes)?;
                }
            }
        }
        Ok(())
    }

    /// Sequentially fills the direct cache prefix from disk.
    pub fn prewarm_direct(&mut self) -> io::Result<()> {
        self.last_warm.clear();
        self.state.reclaim(self.bg.as_ref()).prewarm_direct()
    }

    /// Seeds `slot`'s token history with an adopted cached `prefix`.
    pub fn seed(&mut self, slot: u32, prefix: &[u32]) {
        self.last_warm.clear();
        self.state.reclaim(self.bg.as_ref()).seed(slot, prefix);
    }

    /// Fills `[filled, embed_dim]` embeddings for `rows`, padding tail.
    pub fn fill(&mut self, rows: &[Row], filled: usize) -> io::Result<Tensor> {
        self.fill_owned(rows, filled, None)
    }

    /// Fills `[filled, embed_dim]` direct embeddings for `tokens`.
    pub fn fill_tokens(&mut self, tokens: &[u32], filled: usize) -> io::Result<Tensor> {
        self.last_warm.clear();
        self.state
            .reclaim(self.bg.as_ref())
            .fill_tokens(tokens, filled)
    }

    /// Returns `(open_files, pending_spans)` for `table`.
    #[doc(hidden)]
    pub fn table_stats(&mut self, table: usize) -> (usize, usize) {
        let t = &self.state.reclaim(self.bg.as_ref()).tables[table];
        (t.files.len(), t.spans.len())
    }

    #[cfg(test)]
    pub(crate) fn set_direct(&mut self, table: usize, direct: Option<Arc<File>>) {
        self.state.reclaim(self.bg.as_ref()).tables[table]
            .direct_files
            .fill(direct);
    }

    #[cfg(test)]
    pub(crate) fn multi_span_modes(&mut self) -> Vec<(u64, bool)> {
        self.state
            .reclaim(self.bg.as_ref())
            .multi
            .iter()
            .map(|m| (m.at, m.direct.is_some()))
            .collect()
    }
}
