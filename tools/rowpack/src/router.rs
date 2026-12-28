//! Which model expert sits in each slot of a pack.

use crate::args::Flags;
use crate::{Res, WRITER, last_name, need, told};
use serde_json::json;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use tessera_checkpoint::File;

pub(crate) const FLAGS: &[&str] = &["donor", "model", "out", "router", "match", "margin"];

/// The `.safetensors` files in `dir`, sorted.
fn weight_files(dir: &Path) -> Res<Vec<PathBuf>> {
    let told = |e: std::io::Error| format!("{}: {e}", dir.display());
    let mut out = Vec::new();
    for entry in fs::read_dir(dir).map_err(told)? {
        let path = entry.map_err(told)?.path();
        if path.extension().is_some_and(|e| e == "safetensors") {
            out.push(path);
        }
    }
    out.sort_unstable();
    Ok(out)
}

/// Router `name` of `f` as unit columns, one an expert.
fn columns(f: &File, name: &str) -> Res<(usize, Vec<Vec<f64>>)> {
    let shape = f.shape(name).ok_or_else(|| format!("no tensor {name}"))?;
    let &[rows, cols] = shape else {
        return Err(format!("{name}: shape {shape:?} is no matrix"));
    };
    let values = told(f.floats(name))?;
    // The shorter axis counts the experts.
    let (experts, hidden, across) = if cols < rows {
        (cols, rows, true)
    } else {
        (rows, cols, false)
    };
    let mut out = Vec::with_capacity(experts);
    for e in 0..experts {
        let at = |h: usize| if across { h * cols + e } else { e * cols + h };
        let column: Vec<f64> = (0..hidden).map(|h| f64::from(values[at(h)])).collect();
        let norm = column.iter().map(|v| v * v).sum::<f64>().sqrt();
        need(norm > 0.0, || {
            format!("{name}: expert {e} has no router weights")
        })?;
        out.push(column.iter().map(|v| v / norm).collect());
    }
    Ok((hidden, out))
}

/// Each slot's best model expert, with cosine and runner-up.
fn matched(slots: &[Vec<f64>], model: &[Vec<f64>]) -> Vec<(usize, f64, f64)> {
    let mut out = Vec::with_capacity(slots.len());
    for slot in slots {
        let (mut best, mut top, mut second) = (0, f64::MIN, f64::MIN);
        for (id, column) in model.iter().enumerate() {
            let cosine: f64 = slot.iter().zip(column).map(|(a, b)| a * b).sum();
            if cosine > top {
                (best, second, top) = (id, top, cosine);
            } else if cosine > second {
                second = cosine;
            }
        }
        out.push((best, top, second));
    }
    out
}

/// Writes each layer's slot to model expert map.
pub(crate) fn run(flags: &Flags) -> Res<String> {
    let out = Path::new(flags.required("out")?);
    need(!out.exists(), || format!("{}: exists", out.display()))?;
    let router = flags.required("router")?;
    let (floor, margin): (f64, f64) = (flags.count("match")?, flags.count("margin")?);
    let donor = Path::new(flags.required("donor")?);
    let ending = format!(".{router}");
    let mut model = BTreeMap::new();
    for dir in flags.required("model")?.split(',') {
        for path in weight_files(Path::new(dir))? {
            let f = told(File::open(&path))?;
            for name in f.names().filter(|n| n.ends_with(&ending)) {
                let layer = name
                    .strip_prefix("layers.")
                    .and_then(|r| r.split('.').next());
                if let Some(layer) = layer.and_then(|l| l.parse::<usize>().ok()) {
                    model.insert(layer, (path.clone(), name.to_string()));
                }
            }
        }
    }
    need(!model.is_empty(), || {
        format!("no layers.<n>.{router} in the model files")
    })?;
    let (mut layers, mut skipped) = (serde_json::Map::new(), Vec::new());
    let (mut worst, mut moved) = (1.0f64, 0usize);
    for path in weight_files(&donor.join("dense"))? {
        let stem = path.file_name().and_then(|n| n.to_str());
        let layer = stem.and_then(|n| n.strip_prefix("exlr8-dense-")?.split('.').next());
        let Some(layer) = layer.and_then(|l| l.parse::<usize>().ok()) else {
            continue;
        };
        let f = told(File::open(&path))?;
        if f.shape(router).is_none() {
            continue;
        }
        let Some((file, name)) = model.get(&layer) else {
            skipped.push(layer);
            continue;
        };
        let (hidden, slots) = columns(&f, router)?;
        let (width, ids) = columns(&told(File::open(file))?, name)?;
        need(hidden == width && slots.len() == ids.len(), || {
            format!("layer {layer}: the router shapes differ")
        })?;
        let pairs = matched(&slots, &ids);
        let mut taken = vec![false; ids.len()];
        for (id, cosine, second) in &pairs {
            need(!std::mem::replace(&mut taken[*id], true), || {
                format!("layer {layer}: the router match is not one to one")
            })?;
            need(*cosine > floor && *second < margin, || {
                format!("layer {layer}: weak router match ({cosine:.4}, runner-up {second:.4})")
            })?;
            worst = worst.min(*cosine);
        }
        moved += usize::from(pairs.iter().enumerate().any(|(slot, p)| p.0 != slot));
        let row: Vec<usize> = pairs.iter().map(|p| p.0).collect();
        layers.insert(layer.to_string(), row.into());
    }
    need(!layers.is_empty(), || {
        format!("{}: no dense file with {router}", donor.display())
    })?;
    let count = layers.len();
    let models: Vec<String> = (flags.required("model")?.split(','))
        .map(|dir| last_name(Path::new(dir)))
        .collect();
    let map = json!({
        "tool": WRITER,
        "donor": last_name(donor),
        "model": models.join(","),
        "router": router,
        "meaning": "layers[L][slot] = cook (model) expert id",
        "no_model_router_here": skipped,
        "layers": layers,
    });
    let text = serde_json::to_string(&map).map_err(|e| e.to_string())?;
    fs::write(out, text).map_err(|e| format!("{}: {e}", out.display()))?;
    Ok(format!(
        "ROWPACK-EXPERTMAP-OK {}: {count} layers, {moved} renumbered, min cosine {worst:.6}, \
         no model router here for {} layers",
        out.display(),
        skipped.len(),
    ))
}
