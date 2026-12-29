//! A pack of hard links around staged row-form layers.

use crate::args::Flags;
use crate::donor::layer_files;
use crate::layer::{REPORTS, donor_index, file_hash};
use crate::{Res, WRITER, last_name, need, told};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tessera_checkpoint::File;

pub(crate) const FLAGS: &[&str] = &["donor", "stage", "out", "name", "layers", "manifest"];

/// The form every row-form layer's up needs.
const UP_FORM: &str = "k4 mul1";

fn failed(path: &Path, e: impl std::fmt::Display) -> String {
    format!("{}: {e}", path.display())
}

/// The names in `dir`, sorted.
fn names(dir: &Path) -> Res<Vec<String>> {
    let mut out = Vec::new();
    for entry in fs::read_dir(dir).map_err(|e| failed(dir, e))? {
        let name = entry.map_err(|e| failed(dir, e))?.file_name();
        out.push(name.to_string_lossy().into_owned());
    }
    out.sort_unstable();
    Ok(out)
}

fn link(from: &Path, to: &Path) -> Res<usize> {
    fs::hard_link(from, to).map_err(|e| failed(to, e))?;
    Ok(1)
}

/// Hard links every file under `from` into `to`.
fn link_tree(from: &Path, to: &Path) -> Res<usize> {
    fs::create_dir_all(to).map_err(|e| failed(to, e))?;
    let mut linked = 0;
    for name in names(from)? {
        let (src, dst) = (from.join(&name), to.join(&name));
        let kind = fs::symlink_metadata(&src).map_err(|e| failed(&src, e))?;
        linked += match kind.is_dir() {
            true => link_tree(&src, &dst)?,
            false => link(&src, &dst)?,
        };
    }
    Ok(linked)
}

/// The layer of an expert file name.
fn file_layer(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("exlr8-layer-")?;
    rest.split_once('.')?.0.parse().ok()
}

fn read_json(path: &Path) -> Res<Value> {
    let text = fs::read_to_string(path).map_err(|e| failed(path, e))?;
    serde_json::from_str(&text).map_err(|e| failed(path, e))
}

fn write_json(path: &Path, value: &Value) -> Res<()> {
    let text = serde_json::to_string_pretty(value).map_err(|e| failed(path, e))?;
    fs::write(path, text).map_err(|e| failed(path, e))
}

/// The donor manifest to start from.
fn pick_manifest(donor: &Path, wanted: Option<&str>) -> Res<Value> {
    let dir = donor.join("manifests");
    let mut found = names(&dir)?;
    found.retain(|f| f.ends_with(".json"));
    if let Some(wanted) = wanted {
        found.retain(|f| *f == format!("exlr8-manifest-{wanted}.json"));
    }
    let [one] = &found[..] else {
        return Err(format!(
            "{}: expected one manifest, found {found:?}",
            dir.display()
        ));
    };
    read_json(&dir.join(one))
}

/// Refuses a report whose shared expert is not from `donor`.
pub(crate) fn same_donor(report: &Value, donor: &Path, layer: usize) -> Res<()> {
    let why = || format!("its shared expert is not from {}", donor.display());
    if let Some(claimed) = report.get("shared_donor") {
        let Some(claimed) = claimed.as_str() else {
            return Err(why());
        };
        let expected = file_hash(&donor_index(donor, layer))?;
        return need(claimed == expected, why);
    }
    let from = report["shared_from"].as_str().map(fs::canonicalize);
    need(matches!(from, Some(Ok(from)) if from == donor), why)
}

/// A staged layer's report, after its files pass.
fn staged(stage: &Path, donor: &Path, layer: usize, experts: u64) -> Res<Value> {
    let (index, codes) = layer_files(layer);
    let dir = stage.join("experts");
    let (idx, held) = (
        told(File::open(&dir.join(&index)))?,
        told(File::open(&dir.join(&codes)))?,
    );
    let shared = |n: &str| n.starts_with("shared.k") && n.ends_with(".index");
    need(
        idx.shape("rows.down.record").is_some() && idx.names().any(shared),
        || "not a row-form layer with its shared expert".into(),
    )?;
    let whole = idx.meta("experts").is_some_and(|e| !e.contains("partial"));
    let count = idx.shape("k4.up.svh").and_then(|s| s.first().copied());
    need(whole && count.map(|c| c as u64) == Some(experts), || {
        format!("a test subset, or not {experts} experts")
    })?;
    let report = read_json(&stage.join(REPORTS).join(format!("L{layer:03}.json")))?;
    for name in [&index, &codes] {
        let size = fs::metadata(dir.join(name))
            .map_err(|e| failed(&dir, e))?
            .len();
        need(
            report["files"][name]["bytes"].as_u64() == Some(size),
            || format!("{name} is not the size its report gives"),
        )?;
    }
    let ends = held.names().filter_map(|n| held.data_range(n)).map(|r| r.1);
    let size = fs::metadata(dir.join(&codes))
        .map_err(|e| failed(&dir, e))?
        .len();
    need(ends.max() == Some(size), || {
        format!("{codes}: its length differs from its header")
    })?;
    same_donor(&report, donor, layer)?;
    need(
        report["expert_map"].as_str().is_some_and(|m| !m.is_empty()),
        || "converted without an expert map".into(),
    )?;
    Ok(report)
}

/// A nested width list with each leaf at four bits.
fn all_four(widths: &Value) -> Value {
    match widths {
        Value::Array(list) => list.iter().map(all_four).collect(),
        _ => 4.into(),
    }
}

/// Edits the donor manifest for the new pack.
fn rewrite(manifest: &mut Value, name: &str, reports: &BTreeMap<usize, Value>) -> Res<String> {
    use sha2::Digest as _;
    for layer in reports.keys() {
        let entry = &mut manifest["layers"][layer.to_string()];
        need(entry.is_object(), || {
            format!("the donor's manifest has no layer {layer}")
        })?;
        // The reader takes the rows' widths from the index.
        entry["up"] = all_four(&entry["up"]);
        entry["down"] = 4.into();
    }
    let forms = &mut manifest["requires"]["trellis"];
    if forms.is_null() {
        *forms = json!([]);
    }
    let forms = forms.as_array_mut().ok_or("requires.trellis is no list")?;
    if !forms.iter().any(|f| f == UP_FORM) {
        forms.insert(0, UP_FORM.into());
    }
    let before = match &manifest["set_id"] {
        Value::String(id) => id.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    };
    let mut hasher = sha2::Sha256::new();
    hasher.update(before.as_bytes());
    for report in reports.values() {
        let files = report["files"]
            .as_object()
            .ok_or("a report without files")?;
        let mut lines: Vec<String> = Vec::new();
        for (file, facts) in files {
            let hash = facts["sha256"].as_str().ok_or("a file without a hash")?;
            lines.push(format!("{file} {hash}\n"));
        }
        lines.sort_unstable();
        for line in lines {
            hasher.update(line.as_bytes());
        }
    }
    let set = tessera_checkpoint::hessian::hex_bytes(&hasher.finalize());
    let (Some(first), Some(last)) = (reports.keys().next(), reports.keys().next_back()) else {
        return Err("no staged layer".into());
    };
    let donor = manifest["name"]
        .as_str()
        .ok_or("the donor manifest has no name")?;
    let rule = format!(
        "row-form routed down ({WRITER}) in layers {first}..{last} ({}), the rest is {donor}",
        reports.len(),
    );
    manifest["source"] = format!("{rule}, donor set {before}").into();
    manifest["rule"] = rule.into();
    manifest["name"] = name.into();
    manifest["set_id"] = set.clone().into();
    Ok(set)
}

/// Builds the pack of links and its manifest.
pub(crate) fn run(flags: &Flags) -> Res<String> {
    let started = Instant::now();
    let real = |flag: &str| -> Res<PathBuf> {
        let path = Path::new(flags.required(flag)?);
        fs::canonicalize(path).map_err(|e| failed(path, e))
    };
    let (donor, stage) = (real("donor")?, real("stage")?);
    let out = PathBuf::from(flags.required("out")?);
    need(
        donor.join("experts").is_dir() && donor.join("manifests").is_dir(),
        || format!("{}: not a pack", donor.display()),
    )?;
    need(!out.exists(), || format!("{}: exists", out.display()))?;
    let name = flags.required("name")?;
    let plain = |c: char| c.is_ascii_alphanumeric() || c == '-' || c == '_';
    need(!name.is_empty() && name.chars().all(plain), || {
        "--name: letters, digits, - and _ only".into()
    })?;
    let mut manifest = pick_manifest(&donor, flags.text("manifest"))?;
    let mut found = Vec::new();
    for file in names(&stage.join("experts"))? {
        if file.ends_with(".index.safetensors") {
            found.extend(file_layer(&file));
        }
    }
    let layers = match flags.list("layers")? {
        Some(layers) => layers,
        None => found.clone(),
    };
    need(
        !layers.is_empty() && layers.iter().all(|l| found.contains(l)),
        || format!("layers {layers:?} are not all staged: {found:?}"),
    )?;
    let above = match out.parent().filter(|p| !p.as_os_str().is_empty()) {
        Some(parent) => parent,
        None => Path::new("."),
    };
    let device = |p: &Path| fs::metadata(p).map(|m| m.dev()).map_err(|e| failed(p, e));
    need(
        device(&donor)? == device(&stage)? && device(&stage)? == device(above)?,
        || "donor, stage and the new pack must be on one filesystem".into(),
    )?;
    let experts = manifest["num_experts"].as_u64().ok_or("no num_experts")?;
    let mut reports = BTreeMap::new();
    for layer in &layers {
        let report = staged(&stage, &donor, *layer, experts);
        reports.insert(
            *layer,
            report.map_err(|e| format!("staged layer {layer}: {e}"))?,
        );
    }
    let map = reports.values().next().map(|r| r["expert_map"].clone());
    need(
        reports
            .values()
            .all(|r| Some(&r["expert_map"]) == map.as_ref()),
        || "the staged layers use different expert maps".into(),
    )?;
    fs::create_dir_all(out.join("experts")).map_err(|e| failed(&out, e))?;
    let mut linked = 0;
    for entry in names(&donor)? {
        if entry == "experts" || entry == "manifests" || entry.starts_with('.') {
            continue;
        }
        let (src, dst) = (donor.join(&entry), out.join(&entry));
        linked += match src.is_dir() {
            true => link_tree(&src, &dst)?,
            false => link(&src, &dst)?,
        };
    }
    let mut dropped: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for file in names(&donor.join("experts"))? {
        let report = file_layer(&file).and_then(|l| Some((l, reports.get(&l)?)));
        match report {
            // Only the shared expert's own file stays.
            Some((layer, r)) if r["shared_file"].as_str() != Some(file.as_str()) => {
                dropped.entry(layer).or_default().push(file);
            }
            _ => {
                linked += link(
                    &donor.join("experts").join(&file),
                    &out.join("experts").join(&file),
                )?
            }
        }
    }
    for (layer, report) in &reports {
        let (index, codes) = layer_files(*layer);
        let gone = dropped.get(layer).map_or(&[][..], Vec::as_slice);
        let replaced = match report["shared_file"].as_str().filter(|f| !f.is_empty()) {
            Some(kept) => out.join("experts").join(kept).is_file() && gone.contains(&index),
            None => gone == [index.clone(), codes.clone()],
        };
        need(replaced, || {
            format!("layer {layer}: the donor's files {gone:?} are not the expected ones")
        })?;
        for file in [index, codes] {
            linked += link(
                &stage.join("experts").join(&file),
                &out.join("experts").join(&file),
            )?;
        }
    }
    let set = rewrite(&mut manifest, name, &reports)?;
    let dir = out.join("manifests");
    fs::create_dir_all(&dir).map_err(|e| failed(&dir, e))?;
    write_json(&dir.join(format!("exlr8-manifest-{name}.json")), &manifest)?;
    let per_layer = |key: &str| -> BTreeMap<String, Value> {
        let kept = reports
            .iter()
            .filter(|(_, r)| r[key].as_array().is_none_or(|a| !a.is_empty()));
        kept.map(|(l, r)| (l.to_string(), r[key].clone())).collect()
    };
    let record = json!({
        "tool": WRITER,
        "donor": last_name(&donor),
        "stage": last_name(&stage),
        "row_form_layers": layers,
        "expert_map": map,
        "links": linked,
        "exact_rows": per_layer("exact_rows"),
        "own_shared_signs": per_layer("shared_own_signs"),
    });
    write_json(&out.join("ROWPACK_MIX.json"), &record)?;
    Ok(format!(
        "ROWPACK-MIX-OK {}: {} row-form layers, {linked} hard links, manifest {name} set {}, {:.1} s",
        out.display(),
        layers.len(),
        &set[..12],
        started.elapsed().as_secs_f64(),
    ))
}
