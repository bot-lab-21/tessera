//! A safetensors file written at known offsets.

use crate::{Res, need};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

/// The pack rule: each tensor starts on this multiple.
pub(crate) const ALIGN: u64 = 1 << 16;

/// One tensor to place: name, dtype and shape.
pub(crate) type Spec = (String, String, Vec<usize>);

/// A file whose tensors are written in any order.
pub(crate) struct Placed {
    file: File,
    path: PathBuf,
    start: u64,
    size: u64,
    at: HashMap<String, (u64, u64)>,
}

/// Bytes of one element of `dtype`.
pub(crate) fn element(dtype: &str) -> Res<u64> {
    match dtype {
        "U8" | "I8" => Ok(1),
        "I16" | "F16" | "BF16" => Ok(2),
        "I32" | "F32" => Ok(4),
        "I64" | "U64" => Ok(8),
        other => Err(format!("unsupported dtype {other}")),
    }
}

/// `path` with `.tmp` after its name.
fn staging(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".tmp");
    name.into()
}

fn entry(dtype: &str, shape: &[usize], from: u64, to: u64) -> Value {
    json!({"dtype": dtype, "shape": shape, "data_offsets": [from, to]})
}

impl Placed {
    /// Starts `path` with room for each of `tensors`.
    pub(crate) fn create(path: &Path, tensors: &[Spec], meta: &[(&str, String)]) -> Res<Self> {
        let mut texts = Map::new();
        for (key, value) in meta {
            texts.insert((*key).into(), value.clone().into());
        }
        let mut header = Map::new();
        header.insert("__metadata__".into(), texts.into());
        let (mut end, mut pads) = (0u64, 0usize);
        let mut at = HashMap::new();
        for (name, dtype, shape) in tensors {
            let gap = end.next_multiple_of(ALIGN) - end;
            if gap > 0 {
                let pad = entry("U8", &[gap as usize], end, end + gap);
                header.insert(format!("__pad.{pads}"), pad);
                (end, pads) = (end + gap, pads + 1);
            }
            let bytes = shape.iter().product::<usize>() as u64 * element(dtype)?;
            header.insert(name.clone(), entry(dtype, shape, end, end + bytes));
            need(at.insert(name.clone(), (end, bytes)).is_none(), || {
                format!("{}: tensor {name} named twice", path.display())
            })?;
            end += bytes;
        }
        let text = Value::Object(header).to_string();
        let start = (8 + text.len() as u64).next_multiple_of(ALIGN);
        let mut head = (start - 8).to_le_bytes().to_vec();
        head.extend_from_slice(text.as_bytes());
        head.resize(start as usize, b' ');
        let told = |e: std::io::Error| format!("{}: {e}", path.display());
        let file = File::create(staging(path)).map_err(told)?;
        file.write_all_at(&head, 0).map_err(told)?;
        file.set_len(start + end).map_err(told)?;
        Ok(Self {
            file,
            path: path.into(),
            start,
            size: start + end,
            at,
        })
    }

    /// File offset and byte length of tensor `name`.
    pub(crate) fn spot(&self, name: &str) -> Res<(u64, u64)> {
        let (at, bytes) = self
            .at
            .get(name)
            .ok_or_else(|| format!("{}: no tensor {name}", self.path.display()))?;
        Ok((self.start + at, *bytes))
    }

    /// Writes `data` at byte `from` of tensor `name`.
    pub(crate) fn put(&self, name: &str, from: u64, data: &[u8]) -> Res<()> {
        let (at, bytes) = self.spot(name)?;
        need(from + data.len() as u64 <= bytes, || {
            format!("{name}: {} bytes at {from} leave its {bytes}", data.len())
        })?;
        self.file
            .write_all_at(data, at + from)
            .map_err(|e| format!("{}: {e}", self.path.display()))
    }

    /// Syncs, moves the file into place and returns its size.
    pub(crate) fn close(self) -> Res<u64> {
        let told = |e: std::io::Error| format!("{}: {e}", self.path.display());
        self.file.sync_all().map_err(told)?;
        std::fs::rename(staging(&self.path), &self.path).map_err(told)?;
        Ok(self.size)
    }
}
