//! One layer's cook files to its index and codes files.

use crate::args::Flags;
use crate::cook::{BLOCK, Cook, Signs, TILE, WIDTHS, locate};
use crate::donor::{Carried, Shared, layer_files};
use crate::placed::{Placed, Spec};
use crate::{Res, WRITER, need};
use serde_json::{Value, json};
use std::fs;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub(crate) const FLAGS: &[&str] = &[
    "in",
    "layer",
    "out",
    "experts",
    "cook-layer",
    "expert-ids",
    "donor",
    "expert-map",
];
pub(crate) const BARE: &[&str] = &["no-hash"];

/// The folder of a stage's reports.
pub(crate) const REPORTS: &str = "rowpack";

const CODEBOOK: &str = "mul1 0x83DCD12D, every value rounded to E4M3 inside the search \
    (round to nearest even, saturating finite)";

/// Bytes moved in one read of a donor file.
const COPY: usize = 1 << 26;

/// The SHA-256 of the file at `path`, as hex.
pub(crate) fn file_hash(path: &Path) -> Res<String> {
    use sha2::Digest as _;
    let told = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut file = fs::File::open(path).map_err(told)?;
    let mut hasher = sha2::Sha256::new();
    let mut part = vec![0u8; COPY];
    loop {
        let held = file.read(&mut part).map_err(told)?;
        if held == 0 {
            let hex = tessera_checkpoint::hessian::hex_bytes(&hasher.finalize());
            return Ok(hex);
        }
        hasher.update(&part[..held]);
    }
}

/// The donor's index file for `layer`.
pub(crate) fn donor_index(donor: &Path, layer: usize) -> PathBuf {
    donor.join("experts").join(layer_files(layer).0)
}

/// Each slot's cook expert, and whether a test subset.
pub(crate) fn slots(
    flags: &Flags,
    layer: usize,
    experts: Option<usize>,
) -> Res<(Vec<usize>, bool)> {
    if let Some(ids) = flags.list("expert-ids")? {
        return Ok((ids, true));
    }
    let Some(path) = flags.text("expert-map").filter(|p| *p != "identity") else {
        let count = experts.ok_or("--experts is required without an expert list or map")?;
        return Ok(((0..count).collect(), false));
    };
    let told = |e: &dyn std::fmt::Display| format!("{path}: {e}");
    let text = fs::read_to_string(path).map_err(|e| told(&e))?;
    let map: Value = serde_json::from_str(&text).map_err(|e| told(&e))?;
    let row = map["layers"][layer.to_string()].as_array();
    let row = row.ok_or_else(|| format!("{path}: no layer {layer}"))?;
    let mut ids = Vec::with_capacity(row.len());
    let mut seen = vec![false; row.len()];
    for id in row {
        let id = id
            .as_u64()
            .map(|id| id as usize)
            .filter(|id| *id < row.len());
        let id = id.ok_or_else(|| format!("{path}: layer {layer} is not a permutation"))?;
        need(!std::mem::replace(&mut seen[id], true), || {
            format!("{path}: layer {layer} is not a permutation")
        })?;
        ids.push(id);
    }
    need(experts.is_none_or(|n| n == ids.len()), || {
        format!("{path}: layer {layer} has {} experts", ids.len())
    })?;
    Ok((ids, false))
}

/// The expert map's identity for reports.
pub(crate) fn map_id(flags: &Flags) -> Res<String> {
    match flags.text("expert-map") {
        None => Ok(String::new()),
        Some("identity") => Ok("identity".into()),
        Some(path) => file_hash(Path::new(path)),
    }
}

/// The up tiles regrouped: each unit's hidden tiles together.
fn by_unit(up: &[u8], tiles: usize, units: usize) -> Vec<u8> {
    let cell = 8 * BLOCK;
    let mut out = vec![0u8; up.len()];
    for tile in 0..tiles {
        for unit in 0..units {
            let (from, to) = ((tile * units + unit) * cell, (unit * tiles + tile) * cell);
            out[to..to + cell].copy_from_slice(&up[from..from + cell]);
        }
    }
    out
}

fn wide(values: impl IntoIterator<Item = i64>) -> Vec<u8> {
    values.into_iter().flat_map(i64::to_le_bytes).collect()
}

fn narrow(values: impl IntoIterator<Item = i64>) -> Res<Vec<u8>> {
    let mut out = Vec::new();
    for v in values {
        let v = i32::try_from(v).map_err(|_| format!("{v} does not fit an I32"))?;
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

fn spec(name: &str, dtype: &str, shape: &[usize]) -> Spec {
    (name.into(), dtype.into(), shape.to_vec())
}

/// One layer's cooks and what they share.
struct Layer {
    cooks: Vec<Cook>,
    signs: Signs,
    hidden: usize,
    inner: usize,
    /// Units of 128 inner channels.
    units: usize,
    /// Bytes of one up unit.
    stride: usize,
    exact: usize,
}

impl Layer {
    fn read(root: &Path, cook_layer: usize, ids: &[usize]) -> Res<Self> {
        let mut cooks: Vec<Cook> = Vec::with_capacity(ids.len());
        let mut signs = None;
        for id in ids {
            let path = locate(root, cook_layer, *id)?;
            let (cook, own) = Cook::read(&path, cook_layer, *id, signs.as_ref())?;
            if let Some(first) = cooks.first() {
                let same = (cook.hidden, cook.inner, cook.mapped)
                    == (first.hidden, first.inner, first.mapped);
                need(same, || {
                    format!(
                        "expert {id}: sizes or tile map differ from expert {}",
                        ids[0]
                    )
                })?;
            }
            signs = Some(own);
            cooks.push(cook);
        }
        let signs = signs.ok_or("no experts")?;
        let (hidden, inner) = (cooks[0].hidden, cooks[0].inner);
        Ok(Self {
            signs,
            hidden,
            inner,
            units: inner / BLOCK,
            stride: hidden * BLOCK / 2,
            exact: cooks.iter().map(|c| c.exact.len()).sum(),
            cooks,
        })
    }

    /// Each expert's bytes of down rows.
    fn down_bytes(&self) -> Vec<u64> {
        let unit = (self.hidden / TILE * 32) as u64;
        let bits = |c: &Cook| c.widths.iter().map(|k| u64::from(*k)).sum::<u64>();
        self.cooks.iter().map(|c| unit * bits(c)).collect()
    }

    /// Writes the codes file. Returns it, still open.
    fn write_codes(
        &self,
        path: &Path,
        meta: &[(&str, String)],
        shared: Option<&Shared>,
    ) -> Res<Placed> {
        let down = self.down_bytes();
        let up = self.cooks.len() * self.units * self.stride;
        let mut tensors = vec![
            spec("trellis.up.mul1", "U8", &[up]),
            spec("rows.down.mul1", "U8", &[down.iter().sum::<u64>() as usize]),
        ];
        if self.exact > 0 {
            tensors.push(spec(
                "rows.down.xrow_res",
                "F16",
                &[self.exact, self.hidden],
            ));
        }
        for (name, low, high) in shared.iter().flat_map(|s| &s.ranges) {
            tensors.push(spec(name, "U8", &[(high - low) as usize]));
        }
        let codes = Placed::create(path, &tensors, meta)?;
        let (mut row_at, mut exact_at) = (0u64, 0u64);
        for (slot, cook) in self.cooks.iter().enumerate() {
            let f = cook.open()?;
            let up = crate::told(f.bytes("up.trellis"))?;
            let at = (slot * self.units * self.stride) as u64;
            let turned = by_unit(&up, self.hidden / 16, self.units);
            codes.put("trellis.up.mul1", at, &turned)?;
            codes.put("rows.down.mul1", row_at, &cook.rows(&f)?)?;
            row_at += down[slot];
            if !cook.exact.is_empty() {
                let residual = crate::told(f.bytes("down_row.xrow_res"))?;
                codes.put("rows.down.xrow_res", exact_at, &residual)?;
                exact_at += residual.len() as u64;
            }
        }
        Ok(codes)
    }

    /// The index tensors of the routed experts.
    fn index(&self, up_at: u64) -> Res<Vec<Carried>> {
        let (count, units, stride) = (self.cooks.len(), self.units, self.stride as i64);
        let mut places = Vec::with_capacity(count * 4 * units);
        for unit in 0..count * units {
            places.extend([up_at as i64 + unit as i64 * stride, stride]);
            // The down has no units.
            if (unit + 1) % units == 0 {
                places.extend(std::iter::repeat_n(0, 2 * units));
            }
        }
        let each = |part: fn(&Cook) -> &Vec<u8>| -> Vec<u8> {
            self.cooks
                .iter()
                .flat_map(|c| part(c).iter().copied())
                .collect()
        };
        let signs = |s: &[i8]| -> Vec<u8> { s.iter().map(|v| *v as u8).collect() };
        let record = [
            3,
            self.hidden,
            self.inner,
            BLOCK,
            usize::from(self.cooks[0].mapped),
        ];
        let (hidden, inner) = (self.hidden, self.inner);
        let mut out = vec![
            (spec("signs.in", "I8", &[hidden]), signs(&self.signs.inp)),
            (spec("signs.out", "I8", &[hidden]), signs(&self.signs.out)),
            (spec("k4.index", "I64", &[count, 2, units, 2]), wide(places)),
            (
                spec("k4.checksum", "U64", &[count, 2, units]),
                vec![0u8; count * 2 * units * 8],
            ),
            (
                spec("k4.up.su_block", "F16", &[count, hidden / BLOCK]),
                each(|c| &c.su_block),
            ),
            (spec("k4.down.sv", "F16", &[count, hidden]), each(|c| &c.sv)),
            (
                spec("k4.up.svh", "F16", &[count, inner]),
                each(|c| &c.up_svh),
            ),
            (
                spec("k4.down.suh", "F16", &[count, inner]),
                each(|c| &c.row_scale),
            ),
            (
                spec("rows.down.record", "I64", &[record.len()]),
                wide(record.map(|v| v as i64)),
            ),
            (
                spec("rows.down.row_k", "U8", &[count, inner]),
                each(|c| &c.widths),
            ),
        ];
        if self.exact > 0 {
            let mut first = vec![0i64];
            for cook in &self.cooks {
                first.push(first[first.len() - 1] + cook.exact.len() as i64);
            }
            let ids = self.cooks.iter().flat_map(|c| c.exact.iter().copied());
            out.push((
                spec("rows.down.xrow_first", "I32", &[count + 1]),
                narrow(first)?,
            ));
            out.push((
                spec("rows.down.xrow_ids", "I32", &[self.exact]),
                narrow(ids)?,
            ));
        }
        Ok(out)
    }
}

/// Copies the donor's shared code tensors into `codes`.
fn copy_shared(shared: &mut Shared, codes: &Placed) -> Res<()> {
    if shared.ranges.is_empty() {
        return Ok(());
    }
    let told = |e: std::io::Error| format!("{}: {e}", shared.codes.display());
    let from = fs::File::open(&shared.codes).map_err(told)?;
    let mut moved = Vec::with_capacity(shared.ranges.len());
    let mut part = vec![0u8; COPY];
    for (name, low, high) in &shared.ranges {
        moved.push(codes.spot(name)?.0 as i64 - *low as i64);
        let mut live = false;
        let mut at = *low;
        while at < *high {
            let take = COPY.min((high - at) as usize);
            from.read_exact_at(&mut part[..take], at).map_err(told)?;
            live |= part[..take].iter().any(|&b| b != 0);
            codes.put(name, at - low, &part[..take])?;
            at += take as u64;
        }
        need(live, || {
            format!("{}: donor {name} is all zeros", shared.codes.display())
        })?;
    }
    shared.shift(&moved)
}

fn write_placed(path: &Path, tensors: &[Carried], meta: &[(&str, String)]) -> Res<u64> {
    let specs: Vec<Spec> = tensors.iter().map(|t| t.0.clone()).collect();
    let file = Placed::create(path, &specs, meta)?;
    for ((name, _, _), bytes) in tensors {
        file.put(name, 0, bytes)?;
    }
    file.close()
}

/// Writes one layer's files and report.
pub(crate) fn run(flags: &Flags) -> Res<String> {
    let started = Instant::now();
    let layer: usize = flags.count("layer")?;
    let cook_layer = match flags.number("cook-layer")? {
        Some(own) => own,
        None => layer,
    };
    let out = Path::new(flags.required("out")?);
    let listed = flags.text("expert-ids").is_some() || flags.text("expert-map").is_some();
    need(flags.text("donor").is_none() || listed, || {
        "--donor needs --expert-map <json | identity>".into()
    })?;
    let (ids, partial) = slots(flags, layer, flags.number("experts")?)?;
    let mut sorted = ids.clone();
    sorted.sort_unstable();
    sorted.dedup();
    need(!ids.is_empty() && sorted.len() == ids.len(), || {
        "the expert list is empty or repeats an expert".into()
    })?;
    let (index_name, codes_name) = layer_files(layer);
    let dir = out.join("experts");
    need(
        !dir.join(&index_name).exists() && !dir.join(&codes_name).exists(),
        || format!("{}: layer {layer} is already there", dir.display()),
    )?;
    for part in ["experts", "hashes", REPORTS] {
        let made = fs::create_dir_all(out.join(part));
        made.map_err(|e| format!("{}: {e}", out.display()))?;
    }
    let set = Layer::read(Path::new(flags.required("in")?), cook_layer, &ids)?;
    let mut shared = match flags.text("donor") {
        Some(donor) => Some(Shared::read(Path::new(donor), layer, &set.signs)?),
        None => None,
    };
    let text = |s: &str| s.to_string();
    let common = [
        ("format", text("exlr8-v2")),
        ("scheme", text("exlr8-e4m3-v2")),
        ("layer", layer.to_string()),
        ("hessian", text("unspecified")),
        ("gate_up_order", text("grouped")),
        ("down_order", text("item128")),
        ("pad_halves", text("false")),
        ("codebook", text(CODEBOOK)),
    ];
    let mut meta = common.to_vec();
    meta.extend([
        ("contents", text("trellis")),
        ("k", text("4")),
        ("index_file", index_name.clone()),
    ]);
    let codes = set.write_codes(&dir.join(&codes_name), &meta, shared.as_ref())?;
    if let Some(shared) = shared.as_mut() {
        copy_shared(shared, &codes)?;
    }
    let mut tensors = set.index(codes.spot("trellis.up.mul1")?.0)?;
    let codes_size = codes.close()?;
    let first = set.cooks[0].open()?;
    let cooked = |key: &str, absent: &str| match first.meta(key) {
        Some(value) => value.to_string(),
        None => text(absent),
    };
    let count = ids.len();
    let subset = if partial {
        " (partial: test subset)"
    } else {
        ""
    };
    let mut meta = common.to_vec();
    meta.extend([
        ("contents", text("index")),
        ("experts", format!("0-{}{subset}", count - 1)),
        ("widths", text("4")),
        (
            "shared_widths",
            shared.as_ref().map_or(String::new(), |s| s.widths.clone()),
        ),
        ("trellis_files", codes_name.clone()),
        (
            "encoder_commit",
            format!("{} / {}", cooked("encoder", "?"), cooked("rowenc", "?")),
        ),
        ("sign_seed", cooked("sign_seed", "unspecified")),
        ("checksum", text("none: zeros written")),
        ("error_inputs", text("none: no error tables")),
        ("max_heldout", text("0")),
        ("min_heldout", text("0")),
        ("writer_commit", text(WRITER)),
    ]);
    let unset = [
        "exllamav3_version",
        "hessian_rule",
        "shrink",
        "rotation",
        "sharding",
        "error_reference",
    ];
    meta.extend(unset.map(|key| (key, text("unspecified"))));
    if let Some(prefix) = shared.as_ref().and_then(|s| s.prefix.clone()) {
        meta.push(("tensor_prefix", prefix));
    }
    if let Some(shared) = shared.as_mut() {
        tensors.append(&mut shared.tensors);
    }
    let index_size = write_placed(&dir.join(&index_name), &tensors, &meta)?;
    let perm = set.cooks.iter().flat_map(|c| c.perm.iter().copied());
    let audit = (spec("perm", "I32", &[count, set.inner]), narrow(perm)?);
    let stem = format!("exlr8-layer-{layer:03}.perm.safetensors");
    let note = [
        (
            "contents",
            text("audit only: stored row -> natural inner channel"),
        ),
        ("layer", layer.to_string()),
    ];
    write_placed(&out.join(REPORTS).join(stem), &[audit], &note)?;
    let down = set.down_bytes();
    let mut files = serde_json::Map::new();
    for (name, size) in [(&codes_name, codes_size), (&index_name, index_size)] {
        let hash = match flags.text("no-hash") {
            Some(_) => "0".repeat(64),
            None => file_hash(&dir.join(name))?,
        };
        let line = format!("{hash} {size}\n");
        let side = out.join("hashes").join(format!("{name}.sha256"));
        fs::write(&side, line).map_err(|e| format!("{}: {e}", side.display()))?;
        files.insert(name.clone(), json!({"bytes": size, "sha256": hash}));
    }
    let mut per_width = serde_json::Map::new();
    for k in WIDTHS {
        let rows: usize = set.cooks.iter().map(|c| c.rows_of(k)).sum();
        per_width.insert(k.to_string(), rows.into());
    }
    let mut orders: Vec<i64> = set.cooks.iter().map(|c| c.order).collect();
    orders.sort_unstable();
    orders.dedup();
    let mut formats: Vec<&str> = set.cooks.iter().map(|c| c.format.as_str()).collect();
    formats.sort_unstable();
    formats.dedup();
    let shared_donor = match flags.text("donor") {
        Some(donor) => file_hash(&donor_index(Path::new(donor), layer))?,
        None => String::new(),
    };
    let up_bytes = count * set.units * set.stride;
    let report = json!({
        "tool": WRITER,
        "layer": layer,
        "experts": count,
        "cook_expert_ids": ids,
        "expert_map": map_id(flags)?,
        "partial_test_subset": partial,
        "hidden": set.hidden,
        "inner": set.inner,
        "map_flag": u8::from(set.cooks[0].mapped),
        "exact_rows": set.exact,
        "row_order_ids": orders,
        "shared_donor": shared_donor,
        "shared_file": shared.as_ref().and_then(|s| s.file.clone()).unwrap_or_default(),
        "cook_layer": cook_layer,
        "shared_own_signs": shared.as_ref().map_or(Vec::new(), |s| s.own_signs.clone()),
        "rows_per_K": per_width,
        "down_bytes": down.iter().sum::<u64>(),
        "down_bytes_per_expert_min_max": [down.iter().min(), down.iter().max()],
        "up_bytes": up_bytes,
        "files": files,
        "source_format": formats,
        "seconds": started.elapsed().as_secs_f64(),
    });
    let path = out.join(REPORTS).join(format!("L{layer:03}.json"));
    let pretty = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    fs::write(&path, pretty).map_err(|e| format!("{}: {e}", path.display()))?;
    let kind = match (&shared, partial) {
        (_, true) => "a test subset",
        (Some(_), false) => "with the donor's shared expert",
        (None, false) => "without a shared expert, not loadable",
    };
    Ok(format!(
        "ROWPACK-LAYER-OK L{layer} {count} experts, {kind}: codes {codes_size} bytes \
         (up {up_bytes}, down {}, exact rows {}), index {index_size} bytes, map flag {}, {:.1} s",
        down.iter().sum::<u64>(),
        set.exact,
        u8::from(set.cooks[0].mapped),
        started.elapsed().as_secs_f64(),
    ))
}
