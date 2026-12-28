//! One expert's cook file, checked.

use crate::{Res, need, told};
use std::path::{Path, PathBuf};
use tessera_checkpoint::File;
use tessera_mem::trellis::{self, ROW_MAP, ROW_SIDE};

/// Rows one width pattern covers.
pub(crate) const BLOCK: usize = 128;
/// Codes in one tile.
pub(crate) const TILE: usize = 256;
/// Widths the row reader takes, in bits.
pub(crate) const WIDTHS: std::ops::RangeInclusive<usize> = 2..=6;

const SIGN: u16 = 0x8000;
const EXPONENT: u16 = 0x7C00;

/// A layer's sign vectors.
#[derive(Clone, PartialEq)]
pub(crate) struct Signs {
    pub(crate) inp: Vec<i8>,
    pub(crate) out: Vec<i8>,
}

/// One expert of a cook.
pub(crate) struct Cook {
    pub(crate) path: PathBuf,
    pub(crate) hidden: usize,
    pub(crate) inner: usize,
    /// Each stored row's width in bits.
    pub(crate) widths: Vec<u8>,
    pub(crate) mapped: bool,
    pub(crate) order: i64,
    pub(crate) format: String,
    /// F16 bytes: a scale each stored row.
    pub(crate) row_scale: Vec<u8>,
    /// F16 bytes: each column's scale, unsigned.
    pub(crate) sv: Vec<u8>,
    pub(crate) su_block: Vec<u8>,
    pub(crate) up_svh: Vec<u8>,
    /// Stored rows that carry a residual.
    pub(crate) exact: Vec<i64>,
    pub(crate) perm: Vec<i64>,
}

/// The cook file of `expert` under `root`.
pub(crate) fn locate(root: &Path, layer: usize, expert: usize) -> Res<PathBuf> {
    let own = format!("e{expert:03}");
    let nested = root.join("hb").join(format!("L{layer:02}"));
    for dir in [root.join(&own), nested.join(&own)] {
        let path = dir.join("HB.safetensors");
        if path.exists() {
            return Ok(path);
        }
    }
    Err(format!(
        "expert {expert}: no HB.safetensors under {}",
        root.display()
    ))
}

/// Integer tensor `name`, widened.
pub(crate) fn ints(f: &File, name: &str) -> Res<Vec<i64>> {
    let dtype = f.dtype(name).ok_or_else(|| format!("no tensor {name}"))?;
    let raw = told(f.bytes(name))?;
    let wide = |n: usize, one: &dyn Fn(&[u8]) -> i64| raw.chunks_exact(n).map(one).collect();
    Ok(match dtype {
        "U8" => wide(1, &|b| i64::from(b[0])),
        "I8" => wide(1, &|b| i64::from(b[0] as i8)),
        "I16" => wide(2, &|b| i64::from(i16::from_le_bytes([b[0], b[1]]))),
        "I32" => wide(4, &|b| {
            i64::from(i32::from_le_bytes(b.try_into().expect("4 bytes")))
        }),
        "I64" | "U64" => wide(8, &|b| i64::from_le_bytes(b.try_into().expect("8 bytes"))),
        other => return Err(format!("{name}: {other} is not an integer type")),
    })
}

/// Integer tensor `name` of shape `[len]`.
fn flat(f: &File, name: &str, len: usize) -> Res<Vec<i64>> {
    need(f.shape(name) == Some(&[len][..]), || {
        format!("{name}: shape {:?}, not [{len}]", f.shape(name))
    })?;
    ints(f, name)
}

/// F16 tensor `name` of one axis, as bits.
fn halves(f: &File, name: &str) -> Res<Vec<u16>> {
    let flat = f.shape(name).is_some_and(|s| s.len() == 1);
    need(flat && f.dtype(name) == Some("F16"), || {
        format!("{name}: not an F16 vector")
    })?;
    let raw = told(f.bytes(name))?;
    let pairs = raw.as_chunks::<2>().0;
    Ok(pairs.iter().map(|b| u16::from_le_bytes(*b)).collect())
}

fn bytes(bits: impl Iterator<Item = u16>) -> Vec<u8> {
    bits.flat_map(u16::to_le_bytes).collect()
}

/// The number in metadata `key`.
fn number(f: &File, key: &str) -> Option<usize> {
    f.meta(key)?.parse().ok()
}

/// Each stored row's width.
fn row_widths(f: &File, inner: usize, kblock: usize, order: i64) -> Res<Vec<i64>> {
    let groups = flat(f, "down_row.group_k", inner / kblock)?;
    if f.shape("down_row.row_group").is_none() {
        need(order == 0 || order == 1, || {
            format!("row order id {order} without down_row.row_group")
        })?;
        let dealt = |r: usize| (inner / BLOCK * (r % BLOCK) + r / BLOCK) / kblock;
        let group = |r: usize| if order == 1 { dealt(r) } else { r / kblock };
        let widths: Vec<i64> = (0..inner).map(|r| groups[group(r)]).collect();
        let first = widths[..BLOCK].iter().cycle();
        need(widths.iter().zip(first).all(|(a, b)| a == b), || {
            format!("row order id {order}: the widths differ between {BLOCK}-row blocks")
        })?;
        return Ok(widths);
    }
    let of = flat(f, "down_row.row_group", inner)?;
    let mut held = vec![0usize; groups.len()];
    for g in &of {
        let slot = usize::try_from(*g).ok().filter(|g| *g < groups.len());
        held[slot.ok_or_else(|| format!("down_row.row_group: no group {g}"))?] += 1;
    }
    need(held.iter().all(|n| *n == kblock), || {
        format!("down_row.row_group: not {kblock} rows in every group")
    })?;
    let widths: Vec<i64> = of.iter().map(|g| groups[*g as usize]).collect();
    let pattern = flat(f, "down_row.pos_k", BLOCK)?;
    let repeats = widths
        .iter()
        .zip(pattern.iter().cycle())
        .all(|(a, b)| a == b);
    need(repeats, || {
        format!("a row's width is not down_row.pos_k[row % {BLOCK}]")
    })?;
    Ok(widths)
}

/// Whether the tile map is the sixteen-run order.
fn tile_order(f: &File, hidden: usize) -> Res<bool> {
    let map = flat(f, "down_row.tile_map", hidden)?;
    let follows = |side: u32| {
        let column = |n: usize| trellis::row_column(hidden, side, n / TILE, n % TILE);
        (map.iter().enumerate()).all(|(n, col)| usize::try_from(*col) == Ok(column(n)))
    };
    if follows(ROW_SIDE) {
        return Ok(false);
    }
    let runs = hidden.is_multiple_of(8 * TILE) && follows(ROW_SIDE | ROW_MAP);
    need(runs, || {
        "the tile map is not the plain or the sixteen-run order".into()
    })?;
    Ok(true)
}

/// Checks each width's code tensor against the row count.
fn code_shapes(f: &File, widths: &[i64], hidden: usize) -> Res<()> {
    for k in WIDTHS {
        let name = format!("down_row.trellis_k{k}");
        let rows = widths.iter().filter(|w| **w == k as i64).count();
        let shape = f.shape(&name);
        let fits = match rows {
            0 => shape.is_none_or(|s| s.first() == Some(&0)),
            _ => shape == Some(&[rows, hidden / TILE, 16 * k][..]) && f.dtype(&name) == Some("I16"),
        };
        need(fits, || {
            format!("{name}: shape {shape:?} for {rows} rows of that width")
        })?;
    }
    Ok(())
}

/// Checks the up projection's tensors.
fn up_shapes(f: &File, hidden: usize, inner: usize) -> Res<()> {
    let codes = f.shape("up.trellis") == Some(&[hidden / 16, inner / 16, 64][..]);
    need(codes && f.dtype("up.trellis") == Some("I16"), || {
        format!("up.trellis: shape {:?}, not a K4 up", f.shape("up.trellis"))
    })?;
    let book = ints(f, "up.mul1")?.first().map(|v| *v as u32);
    need(book == Some(trellis::MUL1), || {
        "the up is not a mul1 encode".into()
    })
}

impl Cook {
    /// Expert `expert` of cook layer `layer`, from `path`.
    pub(crate) fn read(
        path: &Path,
        layer: usize,
        expert: usize,
        first: Option<&Signs>,
    ) -> Res<(Self, Signs)> {
        let tag = format!("layer {layer} expert {expert} ({})", path.display());
        let checked = Self::checked(path, layer, expert, first);
        checked.map_err(|why| format!("{tag}: {why}"))
    }

    fn checked(
        path: &Path,
        layer: usize,
        expert: usize,
        first: Option<&Signs>,
    ) -> Res<(Self, Signs)> {
        let f = &told(File::open(path))?;
        let format = f.meta("format").ok_or("no format")?.to_string();
        let grouped = f.shape("down_row.row_group").is_some();
        let known = (format == "hb-v1" && grouped) || (format == "hb-v0" && !grouped);
        need(known, || format!("format {format}, row groups {grouped}"))?;
        need(f.meta("packable") != Some("no"), || {
            "the cook marked this file packable: no".into()
        })?;
        let place = (number(f, "layer"), number(f, "expert"));
        need(place == (Some(layer), Some(expert)), || {
            format!("the file says layer and expert {place:?}")
        })?;
        let coded = f.meta("codebook") == Some("mul1") && f.meta("e4m3") == Some("1");
        let toy = f.meta("toy").is_some_and(|t| t != "0");
        need(coded && !toy, || {
            "needs codebook mul1, e4m3 1 and no toy codes".into()
        })?;
        let kblock = number(f, "kblock").filter(|k| *k > 0);
        let kblock = kblock.ok_or("no kblock")?;
        let tiles = (number(f, "rot_block"), number(f, "row_tile"));
        need(tiles == (Some(BLOCK), Some(TILE)), || {
            format!("rot_block and row_tile {tiles:?}")
        })?;
        let (scale, sv) = (halves(f, "down_row.row_scale")?, halves(f, "down_row.sv")?);
        let (inner, hidden) = (scale.len(), sv.len());
        let sized = hidden > 0 && inner > 0;
        let whole = sized && hidden.is_multiple_of(TILE) && inner.is_multiple_of(BLOCK);
        need(whole && inner.is_multiple_of(kblock), || {
            format!("hidden {hidden}, inner {inner}, kblock {kblock}")
        })?;
        let order = ints(f, "down_row.order")?;
        let order = *order.first().ok_or("down_row.order is empty")?;
        let widths = row_widths(f, inner, kblock, order)?;
        let known = widths.iter().all(|k| WIDTHS.contains(&(*k as usize)));
        need(known, || format!("a width outside {WIDTHS:?}"))?;
        code_shapes(f, &widths, hidden)?;
        let mapped = tile_order(f, hidden)?;
        let finite = |h: &u16| h & EXPONENT != EXPONENT;
        let nonzero = |h: &u16| h & !SIGN != 0;
        need(
            scale.iter().all(finite) && sv.iter().all(|h| finite(h) && nonzero(h)),
            || "a zero or non-finite scale on the down projection".into(),
        )?;
        let (suh, svh) = (halves(f, "up.suh")?, halves(f, "up.svh")?);
        need(suh.len() == hidden && svh.len() == inner, || {
            format!("up.suh {} and up.svh {} values", suh.len(), svh.len())
        })?;
        up_shapes(f, hidden, inner)?;
        let nan = |h: &u16| h & EXPONENT == EXPONENT && h & 0x03FF != 0;
        need(suh.iter().all(|h| nonzero(h) && !nan(h)), || {
            "a zero hidden-side scale of the up".into()
        })?;
        let sign = |h: &u16| if h & SIGN == 0 { 1i8 } else { -1 };
        let own = Signs {
            inp: suh.iter().map(sign).collect(),
            out: sv.iter().map(sign).collect(),
        };
        let signs = match first {
            Some(first) => first.clone(),
            None => own.clone(),
        };
        need(signs.inp.len() == hidden && signs.out == own.out, || {
            "sign(down_row.sv) differs from the layer's signs.out".into()
        })?;
        let lined: Vec<u16> = (suh.iter().zip(&signs.inp))
            .map(|(h, s)| if *s < 0 { h ^ SIGN } else { *h })
            .collect();
        let blocks = lined.as_chunks::<BLOCK>().0;
        let level = blocks.iter().all(|b| b.iter().all(|h| *h == b[0]));
        need(level, || {
            "up.suh is not signs.in times a block scale".into()
        })?;
        let exact = match f.shape("down_row.xrow_ids") {
            Some(_) => ints(f, "down_row.xrow_ids")?,
            None => Vec::new(),
        };
        if let (Some(low), Some(high)) = (exact.first(), exact.last()) {
            let rising = exact.windows(2).all(|w| w[0] < w[1]);
            need(rising && *low >= 0 && *high < inner as i64, || {
                format!("exact row ids not rising inside 0..{inner}")
            })?;
            let shape = f.shape("down_row.xrow_res") == Some(&[exact.len(), hidden][..]);
            need(shape && f.dtype("down_row.xrow_res") == Some("F16"), || {
                "down_row.xrow_res: not an F16 row for each exact row".into()
            })?;
        }
        let perm = flat(f, "perm", inner)?;
        let mut seen = vec![false; inner];
        for p in &perm {
            let slot = usize::try_from(*p).ok().filter(|p| *p < inner);
            let slot = slot.ok_or("perm is not a permutation")?;
            need(!std::mem::replace(&mut seen[slot], true), || {
                "perm is not a permutation".into()
            })?;
        }
        let cook = Self {
            hidden,
            inner,
            widths: widths.iter().map(|k| *k as u8).collect(),
            mapped,
            order,
            format,
            row_scale: bytes(scale.into_iter()),
            sv: bytes(sv.into_iter().map(|h| h & !SIGN)),
            su_block: bytes(lined.into_iter().step_by(BLOCK)),
            up_svh: bytes(svh.into_iter()),
            exact,
            perm,
            path: path.into(),
        };
        Ok((cook, signs))
    }

    /// Stored rows `width` bits wide.
    pub(crate) fn rows_of(&self, width: usize) -> usize {
        self.widths.iter().filter(|k| **k as usize == width).count()
    }

    /// The cook file, opened again.
    pub(crate) fn open(&self) -> Res<File> {
        told(File::open(&self.path))
    }

    /// Each width's code tensor, by width.
    pub(crate) fn codes(&self, f: &File) -> Res<Vec<Vec<u8>>> {
        let mut held = vec![Vec::new(); *WIDTHS.end() + 1];
        for k in WIDTHS {
            if self.rows_of(k) > 0 {
                held[k] = told(f.bytes(&format!("down_row.trellis_k{k}")))?;
            }
        }
        Ok(held)
    }

    /// The rows of codes in stored order.
    pub(crate) fn rows(&self, f: &File) -> Res<Vec<u8>> {
        let unit = self.hidden / TILE * 32;
        let held = self.codes(f)?;
        let mut next = vec![0usize; held.len()];
        let mut out = Vec::new();
        for k in &self.widths {
            let (k, bytes) = (*k as usize, unit * *k as usize);
            out.extend_from_slice(&held[k][next[k]..next[k] + bytes]);
            next[k] += bytes;
        }
        Ok(out)
    }
}
