//! Page-table wire patches, paged pool sizing and `Lanes`.

use crate::{Error, Kept};
use tessera_engine_comm::{Reader, Writer};
pub use tessera_kv::Lanes;
use tessera_kv::{Move, PageCopy, RunId};
use tessera_lower::{Device, Recipe};

/// Writes dirty table patches to `w`.
pub fn encode_patches(w: &mut Writer, patches: &[(u32, &[u32])]) {
    w.u32(patches.len() as u32);
    for &(offset, values) in patches {
        w.u32(offset).u32s(values);
    }
}

/// Reads dirty table patches from `r`.
pub fn decode_patches(r: &mut Reader) -> Option<Vec<(u32, Vec<u32>)>> {
    let count = r.u32()? as usize;
    let mut out = Vec::with_capacity(count.min(r.0.len() / 8));
    for _ in 0..count {
        out.push((r.u32()?, r.u32s()?));
    }
    Some(out)
}

/// Initial physical paged KV rows on Metal before growing.
const INITIAL_DYNAMIC_KV_ROWS: usize = 32_768;

/// Computes `(initial_alloc_rows, min_pool_pages, max_pool_pages)` for paged layouts.
pub fn dynamic_kv_bounds(
    recipe: &Recipe,
    slots: usize,
    context: usize,
    device: &Device,
) -> (Option<usize>, usize, usize) {
    let Some(page) = recipe.kept.page() else {
        return (None, 0, 0);
    };
    if recipe.index_rows.is_some() {
        return (None, 0, 0);
    }
    let max_rows = match recipe.kept_rows {
        Some(cap) => cap.max(context),
        None => slots * context,
    };
    let max_pages = max_rows.div_ceil(page);
    if tessera_run::sizer::counting() {
        return (None, max_pages, max_pages);
    }
    if let Some(explicit) = device.kept_alloc_rows {
        let min_pages = explicit.max(page).div_ceil(page).min(max_pages);
        return (Some(min_pages * page), min_pages, max_pages);
    }
    if device.platform.backend == "metal" && max_pages > INITIAL_DYNAMIC_KV_ROWS / page {
        let min_pages = INITIAL_DYNAMIC_KV_ROWS.div_ceil(page).min(max_pages);
        return (Some(min_pages * page), min_pages, max_pages);
    }
    (None, max_pages, max_pages)
}

type TierPrep = (Vec<(u32, usize)>, Vec<(RunId, PageCopy)>, Vec<u32>);

impl Kept {
    /// Prunes stale pending copies, grows `rows`, and partitions freed pages.
    pub(crate) fn prepare_tiered_copies(
        &mut self,
        rows: &[crate::Row],
        lanes: &mut Lanes,
    ) -> Result<TierPrep, Error> {
        // Drop pending COW forks whose runs ended before growing again.
        let mut copies = std::mem::take(&mut self.pending_copies);
        copies.retain(|&(run, c)| {
            self.runs.contains(&Some(run))
                && self
                    .pool
                    .pages(run)
                    .is_ok_and(|pages| pages.contains(&c.to))
        });
        let prev_def = std::mem::take(&mut self.pending_deferred);
        let (mut deferred, stale_def): (Vec<u32>, Vec<u32>) = prev_def
            .into_iter()
            .partition(|p| copies.iter().any(|(_, c)| c.from == *p));
        let stale_free: Vec<u32> = stale_def
            .into_iter()
            .filter(|&p| self.pool.live_holders(p) == 0)
            .collect();
        lanes.release_freed(&stale_free);

        let (grown_slots, new_copies) = match self.grow_peaks(rows) {
            Ok(res) => res,
            Err(err) => {
                self.pending_copies = copies;
                self.pending_deferred = deferred;
                return Err(err);
            }
        };
        copies.extend(new_copies);
        let freed = self.pool.take_freed();
        let (new_def, now_free): (Vec<u32>, Vec<u32>) = freed
            .into_iter()
            .partition(|p| copies.iter().any(|(_, c)| c.from == *p));
        deferred.extend(new_def);
        lanes.release_freed(&now_free);
        Ok((grown_slots, copies, deferred))
    }

    /// Restores `laned` and pending COW state after a failed `ensure_vram`.
    pub(crate) fn unwind_tiered(
        &mut self,
        grown_slots: &[(u32, usize)],
        copies: Vec<(RunId, PageCopy)>,
        deferred: Vec<u32>,
    ) {
        if let Some(laned) = &mut self.laned {
            grown_slots.iter().for_each(|&(s, p)| laned[s as usize] = p);
        }
        self.pending_copies = copies;
        self.pending_deferred = deferred;
    }
}

/// Packs a tagged metadata frame `(tag, meta_len, meta, body)`.
pub fn pack_meta_frame(tag: u32, meta: &[u8], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + meta.len() + body.len());
    out.extend_from_slice(&tag.to_le_bytes());
    out.extend_from_slice(&(meta.len() as u32).to_le_bytes());
    out.extend_from_slice(meta);
    out.extend_from_slice(body);
    out
}

/// Splits a `(meta_len, meta, body)` payload past its tag.
pub fn split_meta_frame(rest: &[u8]) -> Option<(&[u8], &[u8])> {
    let (len, tail) = rest.split_first_chunk::<4>()?;
    tail.split_at_checked(u32::from_le_bytes(*len) as usize)
}

/// Extracts optional follower metadata and trailing profile bytes.
pub fn split_follower_frame(bytes: &[u8], tag: u32) -> (Option<&[u8]>, &[u8]) {
    if let Some((head, rest)) = bytes.split_first_chunk::<4>()
        && u32::from_le_bytes(*head) == tag
        && let Some((m, p)) = split_meta_frame(rest)
    {
        return (Some(m), p);
    }
    (None, bytes)
}

/// Collects rank 0 metadata followed by follower metadata slices.
pub fn collect_rank_metas(r0: &[u8], others: &[Vec<u8>], tag: u32) -> Vec<Vec<u8>> {
    std::iter::once(r0.to_vec())
        .chain(
            others
                .iter()
                .map(|p| split_follower_frame(p, tag).0.unwrap_or(&[]).to_vec()),
        )
        .collect()
}

/// Encodes a `KV_MOVES` control message with wire `tag`.
pub fn encode_kv_moves(tag: u32, kind: Move, pairs: &[(u32, u32)]) -> Vec<u8> {
    let code = match kind {
        Move::Promote => 0,
        Move::Demote => 1,
        Move::Depart => 2,
        Move::Settle => 3,
    };
    let mut w = Writer(Vec::with_capacity(12 + pairs.len() * 8));
    w.u32(tag).u32(code).u32(pairs.len() as u32);
    for &(vram, host) in pairs {
        w.u32(vram).u32(host);
    }
    w.0
}

/// Decodes a `KV_MOVES` payload past its tag.
pub fn decode_kv_moves(bytes: &[u8]) -> Option<(Move, Vec<(u32, u32)>)> {
    let mut r = Reader(bytes);
    let kind = match r.u32()? {
        0 => Move::Promote,
        1 => Move::Demote,
        2 => Move::Depart,
        3 => Move::Settle,
        _ => return None,
    };
    let count = r.u32()? as usize;
    let raw = r.take(count.checked_mul(8)?)?;
    if !r.is_empty() || (kind == Move::Settle) != (count == 0) {
        return None;
    }
    let (chunks, _) = raw.as_chunks::<8>();
    let pairs = chunks
        .iter()
        .map(|c| {
            let v = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            let h = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
            (v, h)
        })
        .collect();
    Some((kind, pairs))
}
