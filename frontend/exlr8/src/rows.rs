//! A routed down stored as input rows of tiles.

use crate::experts::{Cut, Proj, Sizes, index_file, read_slices, sizes};
use crate::format::coded;
use crate::overlay::View;
use crate::release::Release;
use tessera_checkpoint::{Error, File};
use tessera_engine::storage::Form;
use tessera_engine::trellis::{self, Codebook};

/// Rows one width pattern covers.
const BLOCK: usize = 128;
const RECORD: &str = "rows.down.record";
const WIDTHS: &str = "rows.down.row_k";
const FIRST: &str = "rows.down.xrow_first";
const IDS: &str = "rows.down.xrow_ids";
const RESIDUAL: &str = "rows.down.xrow_res";

/// Whether the layer index stores its down as rows.
pub(crate) fn has_rows(idx: &File) -> bool {
    idx.shape(RECORD).is_some()
}

fn bad(name: &str, why: impl std::fmt::Display) -> Error {
    Error::Format(format!("{name}: {why}"))
}

/// Tensor `name` of `dtype` as unsigned integers.
fn ints(idx: View<'_>, name: &str, dtype: &str) -> Result<Vec<usize>, Error> {
    if idx.dtype(name) != Some(dtype) {
        return Err(Error::DType(format!("{name}: expected {dtype}")));
    }
    let raw = idx.bytes(name)?;
    let one = |c: &[u8]| {
        let v = match c.try_into() {
            Ok(wide) => i64::from_le_bytes(wide),
            Err(_) => i64::from(i32::from_le_bytes(c.try_into().expect("four bytes"))),
        };
        usize::try_from(v).map_err(|_| bad(name, "negative value"))
    };
    let width = if dtype == "I64" { 8 } else { 4 };
    raw.chunks_exact(width).map(one).collect()
}

/// Each expert's width pattern, and its block's bytes.
fn patterns(idx: View<'_>, s: Sizes) -> Result<(Vec<u32>, Vec<usize>), Error> {
    let raw = idx.bytes(WIDTHS)?;
    if idx.dtype(WIDTHS) != Some("U8") || raw.len() != s.experts * s.ffn {
        return Err(bad(WIDTHS, "not a U8 width for each row"));
    }
    let unit = s.hidden / 256 * 32;
    let (mut widths, mut blocks) = (Vec::with_capacity(s.experts * BLOCK), Vec::new());
    for (e, rows) in raw.chunks_exact(s.ffn).enumerate() {
        let pattern = &rows[..BLOCK];
        if rows.as_chunks::<BLOCK>().0.iter().any(|b| b != pattern) {
            return Err(bad(WIDTHS, format!("expert {e}: blocks differ in widths")));
        }
        if pattern.iter().any(|k| !(2..=6).contains(k)) {
            return Err(bad(WIDTHS, format!("expert {e}: a width outside 2..=6")));
        }
        widths.extend(pattern.iter().map(|k| u32::from(*k)));
        blocks.push(unit * pattern.iter().map(|k| *k as usize).sum::<usize>());
    }
    Ok((widths, blocks))
}

/// Each expert's first kept exact row and kept ids.
fn exact_rows(
    idx: View<'_>,
    s: Sizes,
    [e_first, n]: [usize; 2],
    [r_first, r_count]: [usize; 2],
) -> Result<Vec<(usize, Vec<u32>)>, Error> {
    if idx.shape(FIRST).is_none() {
        return Ok(vec![(0, Vec::new()); n]);
    }
    let (first, ids) = (ints(idx, FIRST, "I32")?, ints(idx, IDS, "I32")?);
    let sorted = first.windows(2).all(|w| w[0] <= w[1]);
    if first.len() != s.experts + 1 || first[0] != 0 || !sorted || first[s.experts] != ids.len() {
        return Err(bad(FIRST, "not a running count of exact rows"));
    }
    let mut out = Vec::with_capacity(n);
    for e in e_first..e_first + n {
        let own = &ids[first[e]..first[e + 1]];
        if own.windows(2).any(|w| w[0] >= w[1]) || own.last().is_some_and(|id| *id >= s.ffn) {
            return Err(bad(IDS, format!("expert {e}: ids not rising in range")));
        }
        let skip = own.partition_point(|id| *id < r_first);
        let end = own.partition_point(|id| *id < r_first + r_count);
        let kept = own[skip..end].iter().map(|id| (id - r_first) as u32);
        out.push((first[e] + skip, kept.collect()));
    }
    Ok(out)
}

/// The layer's routed down as a row set.
pub(crate) fn packed(idx: View<'_>, codes: &File, s: Sizes, cut: Cut) -> Result<Vec<u8>, Error> {
    let record = ints(idx, RECORD, "I64")?;
    if record.len() != 5 || record[..4] != [3, s.hidden, s.ffn, BLOCK] || record[4] > 1 {
        return Err(bad(RECORD, format!("{record:?} unsupported")));
    }
    // The sixteen-run map needs eight tiles a row.
    let step = if record[4] == 1 { 2048 } else { 256 };
    if !s.hidden.is_multiple_of(step) || !s.ffn.is_multiple_of(BLOCK) {
        return Err(bad(RECORD, "sizes not in whole tiles and blocks"));
    }
    let side = trellis::ROW_SIDE | if record[4] == 1 { trellis::ROW_MAP } else { 0 };
    let (e_first, e_count) = cut.experts.unwrap_or((0, s.experts));
    let (r_first, r_count) = match cut.inner {
        Some((2, f, c)) if f.is_multiple_of(BLOCK) && c.is_multiple_of(BLOCK) => (f, c),
        _ => (0, s.ffn),
    };
    let inside = e_first.saturating_add(e_count) <= s.experts
        && r_first.saturating_add(r_count) <= s.ffn
        && e_count > 0
        && r_count > 0;
    if !inside {
        return Err(bad(RECORD, "slice out of bounds"));
    }
    let (widths, blocks) = patterns(idx, s)?;
    let name = coded(View::plain(codes), "rows.down")?.0;
    let whole: usize = blocks.iter().map(|b| b * (s.ffn / BLOCK)).sum();
    if codes.byte_len(&name)? != whole as u64 {
        return Err(bad(&name, format!("not the {whole} bytes of its widths")));
    }
    let exact = exact_rows(idx, s, [e_first, e_count], [r_first, r_count])?;
    let counts: Vec<u32> = exact.iter().map(|(_, ids)| ids.len() as u32).collect();
    let row = 2 * s.hidden;
    let stored = idx.shape(IDS).map_or(0, |sh| sh.iter().product::<usize>());
    if stored > 0 && codes.byte_len(RESIDUAL)? != (stored * row) as u64 {
        return Err(bad(RESIDUAL, "not one F16 row for each exact row"));
    }
    let kept = &widths[e_first * BLOCK..(e_first + e_count) * BLOCK];
    let (mut bytes, parts) = trellis::alloc_rows([r_count, s.hidden], side, kept, &counts);
    let (mut id_at, mut res_at) = (parts.ids, parts.residual);
    for (from, ids) in &exact {
        for id in ids {
            bytes[id_at..id_at + 4].copy_from_slice(&id.to_le_bytes());
            id_at += 4;
        }
        let dst = &mut bytes[res_at..res_at + row * ids.len()];
        if !ids.is_empty() {
            codes.read_into(RESIDUAL, (from * row) as u64, dst)?;
        }
        res_at += dst.len();
    }
    let mut start: usize = blocks[..e_first].iter().map(|b| b * (s.ffn / BLOCK)).sum();
    let mut rest = &mut bytes[parts.matrices[0]..];
    let mut jobs = Vec::with_capacity(e_count);
    for block in &blocks[e_first..e_first + e_count] {
        let (dst, tail) = std::mem::take(&mut rest).split_at_mut(r_count / BLOCK * block);
        jobs.push(((start + r_first / BLOCK * block) as u64, dst));
        (rest, start) = (tail, start + s.ffn / BLOCK * block);
    }
    read_slices(codes, &name, &mut jobs)?;
    Ok(bytes)
}

impl Release {
    /// Whether `layer` stores routed `p` as rows.
    fn stores_rows(&self, layer: usize, p: Proj) -> bool {
        let found = self.with(&index_file(layer), |idx| Ok(has_rows(idx)));
        p == Proj::Down && found.unwrap_or(false)
    }

    /// Routed `p`'s widths: an expert each, else row tables.
    pub(crate) fn routed_widths(&self, layer: usize, p: Proj) -> Option<Vec<u32>> {
        let mix = self.expert_mix(layer, p);
        let mix = mix.map(|w| w.iter().map(|k4| k4 / 4).collect());
        mix.or_else(|| self.row_table(layer, p))
    }

    /// The size table of `layer`'s routed `p`, if rows.
    // A bad table is refused when its rows are read.
    fn row_table(&self, layer: usize, p: Proj) -> Option<Vec<u32>> {
        let (probe, shared) = self.probe_widths(layer);
        let read = |f: &File| {
            let s = sizes(f, probe, shared).ok_or_else(|| bad(RECORD, "no sizes"))?;
            let widths = patterns(View::plain(f), s)?.0;
            let exact = exact_rows(View::plain(f), s, [0, s.experts], [0, s.ffn])?;
            let ids: Vec<u32> = exact.iter().flat_map(|(_, ids)| ids.clone()).collect();
            let ends = exact
                .iter()
                .map(|(at, _)| *at as u32)
                .chain([ids.len() as u32]);
            Ok(trellis::row_table(&widths, &ends.collect::<Vec<_>>(), &ids))
        };
        let found = self
            .stores_rows(layer, p)
            .then(|| self.with(&index_file(layer), read));
        found.and_then(Result::ok)
    }

    /// The form of `layer`'s routed `p` at one width.
    pub(crate) fn plain_form(
        &self,
        layer: usize,
        p: Proj,
        k4: u32,
        book: Codebook,
    ) -> Option<&'static dyn Form> {
        if self.stores_rows(layer, p) {
            return trellis::rows_for(book).map(|f| f as &dyn Form);
        }
        trellis::form_for_quarter(k4, book)
    }

    /// Reads `local`: a row set where stored so.
    pub(crate) fn row_set(
        &self,
        layer: usize,
        local: &str,
        codes: &File,
        s: Sizes,
        cut: Cut,
        plain: impl FnOnce(&File) -> Result<Vec<u8>, Error>,
    ) -> Result<Vec<u8>, Error> {
        if local != "experts.down.weight" {
            return plain(codes);
        }
        self.with(&index_file(layer), |idx| match has_rows(idx) {
            true => packed(View::plain(idx), codes, s, cut),
            false => plain(codes),
        })
    }
}
