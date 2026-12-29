//! A built pack read back against the cook files.

use crate::args::Flags;
use crate::cook::{BLOCK, Cook, TILE, ints, locate};
use crate::layer::slots;
use crate::{Res, need, told};
use std::path::Path;
use tessera_checkpoint::{File, Offer, Slice};
use tessera_mem::trellis::{self, Codebook};

pub(crate) const FLAGS: &[&str] = &[
    "pack",
    "manifest",
    "in",
    "layer",
    "cook-layer",
    "expert-map",
    "sample",
    "tolerance",
    "donor",
    "donor-manifest",
];

/// One bit of a tile's stream.
fn bit(tile: &[u8], at: usize) -> u32 {
    // Words are little-endian, their high bit first.
    let byte = tile[4 * (at / 32) + 3 - (at % 32) / 8];
    u32::from((byte >> (7 - at % 8)) & 1)
}

/// A tile's 256 values, `width` bits a code.
fn tile_values(book: Codebook, width: usize, tile: &[u8]) -> [f32; TILE] {
    let (bits, group) = (book.state_bits() as usize, book.group() as usize);
    let (ring, step) = (TILE * width, width * group);
    let mut out = [0.0; TILE];
    for (n, value) in out.iter_mut().enumerate() {
        // A state ends where its group's codes end.
        let first = step * (n / group + 1) + ring - bits;
        let mut state = 0;
        for i in 0..bits {
            state = (state << 1) | bit(tile, (first + i) % ring);
        }
        *value = book.weight_at(state, (n % group) as u32);
    }
    out
}

/// The orthonormal Walsh-Hadamard transform of one block.
fn turn(block: &mut [f32]) {
    let mut half = 1;
    while half < block.len() {
        for pair in block.chunks_exact_mut(2 * half) {
            let (low, high) = pair.split_at_mut(half);
            for (a, b) in low.iter_mut().zip(high) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        half *= 2;
    }
    let scale = 1.0 / (block.len() as f32).sqrt();
    for v in block {
        *v *= scale;
    }
}

/// The down rows of one cook file.
pub(crate) struct Rows<'a> {
    pub(crate) hidden: usize,
    /// Each stored row's width in bits.
    pub(crate) widths: &'a [u8],
    /// Each width's rows of codes, by width.
    pub(crate) codes: &'a [Vec<u8>],
    /// The coded column of each stream slot.
    pub(crate) map: &'a [i64],
    pub(crate) exact: &'a [i64],
    pub(crate) residual: &'a [f32],
    /// Column scales, signed, then row scales.
    pub(crate) scales: [&'a [f32]; 2],
}

impl Rows<'_> {
    /// The matrix: stored rows of hidden columns.
    pub(crate) fn decoded(&self) -> Vec<f32> {
        let hidden = self.hidden;
        let [columns, rows] = self.scales;
        let mut next = vec![0usize; self.codes.len()];
        let mut out = vec![0.0; self.widths.len() * hidden];
        for (row, dst) in out.chunks_exact_mut(hidden).enumerate() {
            let width = self.widths[row] as usize;
            let (bytes, held) = (32 * width, &self.codes[width]);
            for tile in 0..hidden / TILE {
                let at = next[width] + tile * bytes;
                let values = tile_values(Codebook::Mul1, width, &held[at..at + bytes]);
                for (j, v) in values.iter().enumerate() {
                    dst[self.map[TILE * tile + j] as usize] = *v;
                }
            }
            next[width] += hidden / TILE * bytes;
            if let Ok(x) = self.exact.binary_search(&(row as i64)) {
                for (v, r) in dst.iter_mut().zip(&self.residual[x * hidden..]) {
                    *v += *r;
                }
            }
            for block in dst.as_chunks_mut::<BLOCK>().0 {
                turn(block);
            }
            for (v, s) in dst.iter_mut().zip(columns) {
                *v *= *s * rows[row];
            }
        }
        out
    }
}

/// The cook's down matrix, from its file alone.
fn cook_down(cook: &Cook, f: &File) -> Res<Vec<f32>> {
    let residual = match cook.exact.is_empty() {
        true => Vec::new(),
        false => told(f.floats("down_row.xrow_res"))?,
    };
    let rows = Rows {
        hidden: cook.hidden,
        widths: &cook.widths,
        codes: &cook.codes(f)?,
        map: &ints(f, "down_row.tile_map")?,
        exact: &cook.exact,
        residual: &residual,
        scales: [
            &told(f.floats("down_row.sv"))?,
            &told(f.floats("down_row.row_scale"))?,
        ],
    };
    Ok(rows.decoded())
}

/// Whether a slot's up bytes are the cook's tiles.
fn up_same(pack: &[u8], cook: &[u8], hidden: usize, inner: usize) -> bool {
    let (across, down, cell) = (hidden / 16, inner / 16, 128);
    if pack.len() != cook.len() || cook.len() != across * down * cell {
        return false;
    }
    for t in 0..across {
        for i in 0..down {
            let from = (t * down + i) * cell;
            // A unit holds eight inner tiles of each hidden tile.
            let to = (((i / 8) * across + t) * 8 + i % 8) * cell;
            if cook[from..from + cell] != pack[to..to + cell] {
                return false;
            }
        }
    }
    true
}

/// The slice of `layer` whose name ends in `end`.
fn slice(slices: &[Slice], layer: usize, end: &str) -> Res<Slice> {
    let own = |s: &&Slice| {
        let stem = s.name.strip_suffix(end);
        stem.and_then(|s| s.rsplit('.').next()) == Some(layer.to_string().as_str())
    };
    let found = slices.iter().find(own).cloned();
    found.ok_or_else(|| format!("the pack does not offer {layer}{end}"))
}

/// One layer of an opened pack.
struct Read<'a> {
    pack: &'a dyn Offer,
    slices: Vec<Slice>,
    layer: usize,
}

impl Read<'_> {
    fn slice(&self, end: &str) -> Res<Slice> {
        slice(&self.slices, self.layer, end)
    }

    fn floats(&self, end: &str) -> Res<Vec<f32>> {
        told(self.pack.floats(&self.slice(end)?.name))
    }

    /// Slot `slot` of the routed matrix ending in `end`.
    fn codes(&self, end: &str, slot: usize) -> Res<Vec<u8>> {
        told(self.pack.packed_axis(&self.slice(end)?.name, 0, (slot, 1)))
    }
}

/// The largest difference and the largest reference value.
fn spread(pack: &[f32], cook: &[f32]) -> (f32, f32) {
    let (mut worst, mut peak) = (0f32, 0f32);
    for (a, b) in pack.iter().zip(cook) {
        worst = worst.max((a - b).abs());
        peak = peak.max(b.abs());
    }
    (worst, peak)
}

/// Coded tensor `name` must hold a live byte.
pub(crate) fn live_codes(name: &str, bytes: &[u8]) -> Res<()> {
    need(bytes.iter().any(|&b| b != 0), || {
        format!("{name}: all zeros")
    })
}

/// Compares the donor's shared expert with the pack's.
fn shared_same(read: &Read<'_>, flags: &Flags) -> Res<usize> {
    let Some(donor) = flags.text("donor") else {
        return Ok(0);
    };
    let donor = told(tessera_exlr8::open_manifest(
        Path::new(donor),
        flags.text("donor-manifest"),
    ))?;
    let donor: &dyn Offer = &donor;
    let part = format!(".{}.mlp.shared_experts.", read.layer);
    let mut same = 0;
    for s in read.slices.iter().filter(|s| s.name.contains(&part)) {
        // The weights are coded. The scales are floats.
        let equal = match s.name.ends_with(".weight") {
            true => {
                let packed = told(read.pack.packed(&s.name))?;
                live_codes(&s.name, &packed)?;
                packed == told(donor.packed(&s.name))?
            }
            false => told(read.pack.floats(&s.name))? == told(donor.floats(&s.name))?,
        };
        need(equal, || format!("{}: differs from the donor", s.name))?;
        same += 1;
    }
    need(same > 0, || {
        format!(
            "layer {}: the pack does not offer a shared expert",
            read.layer
        )
    })?;
    Ok(same)
}

/// Reads sampled experts back through the engine's reader.
pub(crate) fn run(flags: &Flags) -> Res<String> {
    let layer: usize = flags.count("layer")?;
    let cook_layer = match flags.number("cook-layer")? {
        Some(own) => own,
        None => layer,
    };
    let (sample, tolerance): (usize, f32) = (flags.count("sample")?, flags.count("tolerance")?);
    let root = Path::new(flags.required("in")?);
    let pack = told(tessera_exlr8::open_manifest(
        Path::new(flags.required("pack")?),
        flags.text("manifest"),
    ))?;
    let pack: &dyn Offer = &pack;
    let read = Read {
        slices: pack.slices(),
        pack,
        layer,
    };
    let down = read.slice(".mlp.experts.down.weight")?;
    let form = trellis::rows_for(Codebook::Mul1).ok_or("no row form for mul1")?;
    need(
        down.stored.name() == form.name && down.shape.len() == 3,
        || format!("{}: stored as {}", down.name, down.stored.name()),
    )?;
    let (count, hidden, inner) = (down.shape[0], down.shape[1], down.shape[2]);
    need((1..=count).contains(&sample), || {
        format!("--sample {sample} of {count} experts")
    })?;
    let (ids, _) = slots(flags, layer, Some(count))?;
    let (sv, su) = (
        read.floats(".mlp.experts.down.sv")?,
        read.floats(".mlp.experts.down.su")?,
    );
    let (up_su, up_sv) = (
        read.floats(".mlp.experts.up.su")?,
        read.floats(".mlp.experts.up.sv")?,
    );
    let (signs_in, signs_out) = (
        read.floats(".mlp.experts.signs_in")?,
        read.floats(".mlp.experts.signs_out")?,
    );
    let mut worst = 0f32;
    for slot in (0..sample).map(|n| n * count / sample) {
        let id = ids[slot];
        let tag = format!("layer {layer} slot {slot} (cook expert {id})");
        let (cook, _) = Cook::read(&locate(root, cook_layer, id)?, cook_layer, id, None)?;
        need((cook.hidden, cook.inner) == (hidden, inner), || {
            format!("{tag}: the cook is {} by {}", cook.inner, cook.hidden)
        })?;
        let f = cook.open()?;
        let columns: Vec<f32> = (sv[slot * hidden..(slot + 1) * hidden].iter())
            .zip(&signs_out)
            .map(|(scale, sign)| scale * sign)
            .collect();
        let rows = &su[slot * inner..(slot + 1) * inner];
        let bytes = read.codes(".mlp.experts.down.weight", slot)?;
        let read_back = form.decode(&bytes, 0, [&columns, rows]);
        let read_back =
            read_back.ok_or_else(|| format!("{tag}: the reader's rows do not decode"))?;
        let (off, peak) = spread(&read_back, &cook_down(&cook, &f)?);
        need(off <= tolerance * peak, || {
            format!("{tag}: the down differs by {off:e} of {peak:e}")
        })?;
        worst = worst.max(off / peak);
        let bytes = read.codes(".mlp.experts.up.weight", slot)?;
        let tiles = told(f.bytes("up.trellis"))?;
        need(
            up_same(&bytes[trellis::HEAD..], &tiles, hidden, inner),
            || format!("{tag}: the up codes differ"),
        )?;
        let signed = (up_su[slot * hidden..(slot + 1) * hidden].iter())
            .zip(&signs_in)
            .map(|(scale, sign)| scale * sign);
        let scales = signed.eq(told(f.floats("up.suh"))?)
            && up_sv[slot * inner..(slot + 1) * inner] == told(f.floats("up.svh"))?;
        need(scales, || format!("{tag}: the up scales differ"))?;
    }
    let shared = shared_same(&read, flags)?;
    Ok(format!(
        "ROWPACK-CHECK-OK L{layer}: {sample} of {count} experts read back, \
         down within {worst:.3e} of the cook, up codes and scales equal, \
         {shared} shared tensors equal to the donor's"
    ))
}
