//! The donor pack's shared expert of one layer.

use crate::cook::{Signs, ints};
use crate::placed::Spec;
use crate::{Res, need, told};
use std::path::{Path, PathBuf};
use tessera_checkpoint::File;

/// One index tensor carried over: its spec and bytes.
pub(crate) type Carried = (Spec, Vec<u8>);

/// The donor's part of a row-form layer.
pub(crate) struct Shared {
    /// Index tensors, copied as stored.
    pub(crate) tensors: Vec<Carried>,
    /// Code tensors: name and file byte range.
    pub(crate) ranges: Vec<(String, u64, u64)>,
    /// The donor file `ranges` point into.
    pub(crate) codes: PathBuf,
    pub(crate) widths: String,
    /// Sign tensors added because the donor's differ.
    pub(crate) own_signs: Vec<String>,
    /// The shared expert's own codes file.
    pub(crate) file: Option<String>,
    pub(crate) prefix: Option<String>,
}

/// A layer's index and codes file names.
pub(crate) fn layer_files(layer: usize) -> (String, String) {
    let stem = format!("exlr8-layer-{layer:03}");
    (
        format!("{stem}.index.safetensors"),
        format!("{stem}.k4.safetensors"),
    )
}

/// Tensor `name` of `f` with its spec.
fn carried(f: &File, name: &str) -> Res<Carried> {
    let missing = || format!("no tensor {name}");
    let dtype = f.dtype(name).ok_or_else(missing)?.to_string();
    let shape = f.shape(name).ok_or_else(missing)?.to_vec();
    Ok(((name.to_string(), dtype, shape), told(f.bytes(name))?))
}

/// Whether offset and length pairs stay inside `low..high`.
fn inside(pairs: &[i64], low: u64, high: u64) -> bool {
    let (low, high) = (low as i64, high as i64);
    let one = |p: &[i64; 2]| p[1] > 0 && p[0] >= low && p[0] + p[1] <= high;
    pairs.as_chunks::<2>().0.iter().all(one)
}

/// Bytes read per zero scan.
const SCAN: usize = 1 << 20;

/// Whether any tensor of `file` holds a non-zero byte.
pub(crate) fn any_live(file: &File) -> Res<bool> {
    let mut buf = vec![0u8; SCAN];
    for name in file.names() {
        let len = told(file.byte_len(name))?;
        let mut at = 0;
        while at < len {
            let take = SCAN.min((len - at) as usize);
            told(file.read_into(name, at, &mut buf[..take]))?;
            if buf[..take].iter().any(|&b| b != 0) {
                return Ok(true);
            }
            at += take as u64;
        }
    }
    Ok(false)
}

impl Shared {
    /// The shared expert of `layer` in pack `donor`.
    pub(crate) fn read(donor: &Path, layer: usize, signs: &Signs) -> Res<Self> {
        let found = Self::found(&donor.join("experts"), layer, signs);
        found.map_err(|why| format!("donor layer {layer}: {why}"))
    }

    fn found(dir: &Path, layer: usize, signs: &Signs) -> Res<Self> {
        let idx = told(File::open(&dir.join(layer_files(layer).0)))?;
        let names: Vec<&str> = idx.names().filter(|n| n.starts_with("shared.")).collect();
        for (which, own) in [("in", &signs.inp), ("out", &signs.out)] {
            let name = format!("signs.{which}");
            let fits = idx.shape(&name) == Some(&[own.len()][..]);
            need(fits && idx.dtype(&name) == Some("I8"), || {
                format!("{name}: not the layer's I8 [{}]", own.len())
            })?;
        }
        let mut tags: Vec<&str> = names.iter().filter_map(|n| n.split('.').nth(1)).collect();
        tags.retain(|t| *t != "signs");
        tags.sort_unstable();
        tags.dedup();
        let [tag] = tags[..] else {
            return Err(format!("shared widths {tags:?}, expected one"));
        };
        let entries = format!("shared.{tag}.index");
        let shape = idx.shape(&entries).ok_or_else(|| format!("no {entries}"))?;
        let paired = shape.len() == 4 && shape[3] == 2 && idx.dtype(&entries) == Some("I64");
        need(paired, || format!("{entries}: shape {shape:?}"))?;
        let mut shared = Self {
            tensors: Vec::new(),
            ranges: Vec::new(),
            codes: dir.join(layer_files(layer).1),
            widths: match idx.meta("shared_widths") {
                Some(widths) => widths.to_string(),
                None => tag.trim_start_matches('k').to_string(),
            },
            own_signs: Vec::new(),
            file: None,
            prefix: idx.meta("tensor_prefix").map(str::to_string),
        };
        for name in &names {
            shared.tensors.push(carried(&idx, name)?);
        }
        let pairs = ints(&idx, &entries)?;
        if tag == "k4" {
            need(shape[0] == 1 && shape[1] > 0, || {
                format!("{entries}: shape {shape:?}")
            })?;
            shared.within(&idx, &pairs, shape[1], signs)?;
        } else {
            shared.apart(dir, layer, tag, &pairs, &names)?;
        }
        Ok(shared)
    }

    /// A shared expert inside the layer's codes file.
    fn within(&mut self, idx: &File, pairs: &[i64], count: usize, signs: &Signs) -> Res<()> {
        let codes = told(File::open(&self.codes))?;
        let own = |t: &Carried| {
            let name = t.0.0.as_str();
            name.starts_with("shared.k4.") || name.starts_with("shared.signs.")
        };
        need(self.tensors.iter().all(own), || {
            "shared tensors of another width".into()
        })?;
        let mut coded = Vec::new();
        for proj in ["gate", "up", "down"] {
            let name = format!("shared.trellis.{proj}.mul1");
            if codes.shape(&name).is_some() {
                coded.push(name);
            }
        }
        let held = codes.names().filter(|n| n.starts_with("shared.")).count();
        need(held == coded.len() && coded.len() == count, || {
            format!(
                "{held} shared code tensors, {} mul1, {count} indexed",
                coded.len()
            )
        })?;
        let each = pairs.len() / count;
        for (own, name) in pairs.chunks_exact(each).zip(coded) {
            let (low, high) = codes.data_range(&name).ok_or("no data range")?;
            need(
                codes.dtype(&name) == Some("U8") && inside(own, low, high),
                || format!("shared.k4.index entries leave {name}"),
            )?;
            self.ranges.push((name, low, high));
        }
        for (which, own) in [("in", &signs.inp), ("out", &signs.out)] {
            let name = format!("shared.signs.{which}");
            let theirs = told(idx.bytes(&format!("signs.{which}")))?;
            let same = theirs.iter().zip(own).all(|(a, b)| *a as i8 == *b);
            if idx.shape(&name).is_none() && !same {
                let spec = (name.clone(), "I8".to_string(), vec![own.len()]);
                self.tensors.push((spec, theirs));
                self.own_signs.push(name);
            }
        }
        Ok(())
    }

    /// A shared expert in a codes file of its own.
    fn apart(
        &mut self,
        dir: &Path,
        layer: usize,
        tag: &str,
        pairs: &[i64],
        names: &[&str],
    ) -> Res<()> {
        let file = format!("exlr8-layer-{layer:03}.{tag}.safetensors");
        let path = dir.join(&file);
        let own = told(File::open(&path))?;
        let starts = own.names().filter_map(|n| own.data_range(n)).map(|r| r.0);
        let low = starts.min().ok_or_else(|| format!("{file}: no tensors"))?;
        let high = std::fs::metadata(&path)
            .map_err(|e| format!("{file}: {e}"))?
            .len();
        need(inside(pairs, low, high), || {
            format!("shared.{tag}.index entries leave {file}")
        })?;
        need(any_live(&own)?, || {
            format!("{file}: shared expert is all zeros")
        })?;
        let signed = ["shared.signs.in", "shared.signs.out"];
        need(signed.iter().all(|s| names.contains(s)), || {
            format!("{file}: a shared expert without its own signs")
        })?;
        self.file = Some(file);
        Ok(())
    }

    /// Adds `by[p]` to the offsets of code tensor `p`.
    pub(crate) fn shift(&mut self, by: &[i64]) -> Res<()> {
        if by.is_empty() {
            return Ok(());
        }
        let entries = self.tensors.iter_mut().find(|t| t.0.0 == "shared.k4.index");
        let (_, bytes) = entries.ok_or("no shared.k4.index to move")?;
        let each = bytes.len() / by.len();
        for (own, delta) in bytes.chunks_exact_mut(each).zip(by) {
            for pair in own.as_chunks_mut::<16>().0 {
                let at = i64::from_le_bytes(pair[..8].try_into().expect("8 bytes")) + delta;
                pair[..8].copy_from_slice(&at.to_le_bytes());
            }
        }
        Ok(())
    }
}
