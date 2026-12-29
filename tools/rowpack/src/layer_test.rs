use crate::cook::ints;
use crate::layer::{donor_index, file_hash};
use std::path::{Path, PathBuf};
use tessera_checkpoint::File;
use tessera_checkpoint::testing::{Tensor, write_meta};
use tessera_mem::trellis::MUL1;

const HIDDEN: usize = 256;
const INNER: usize = 256;
/// Bytes of one up unit.
const STRIDE: usize = HIDDEN * 64;

fn scratch(tag: &str) -> PathBuf {
    let dir = tessera_testkit::scratch(&format!("{}-rowpack-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// Bytes with no pattern a layout could hide.
pub(crate) fn noise(len: usize, salt: usize) -> Vec<u8> {
    let byte = |i: usize| ((i * 31 + salt * 17 + i / 251) % 251) as u8;
    (0..len).map(byte).collect()
}

/// F16 bytes of `len` values, each from `bits`.
fn halves(len: usize, bits: impl Fn(usize) -> u16) -> Vec<u8> {
    (0..len).flat_map(|i| bits(i).to_le_bytes()).collect()
}

fn words(values: impl Iterator<Item = usize>) -> Vec<u8> {
    values.flat_map(|v| (v as i32).to_le_bytes()).collect()
}

/// Writes cook expert `id`. Returns its codes and residual.
fn cook(root: &Path, id: usize, sv: u16) -> [Vec<u8>; 4] {
    let [k3, k5, up, residual] = [
        noise(128 * 96, id),
        noise(128 * 160, id + 2),
        noise(16 * 16 * 128, id + 4),
        noise(2 * HIDDEN, id + 6),
    ];
    let group = |r: usize| (2 * (r / 128) + r % 128 / 64) as u8;
    let tensors: Vec<Tensor> = vec![
        (
            "down_row.row_scale",
            "F16",
            vec![INNER],
            halves(INNER, |_| 0x3C00),
        ),
        (
            "down_row.sv",
            "F16",
            vec![HIDDEN],
            halves(HIDDEN, |c| if c % 3 == 0 { sv } else { 0x3C00 }),
        ),
        ("down_row.order", "U8", vec![1], vec![2]),
        ("down_row.group_k", "U8", vec![4], vec![3, 5, 3, 5]),
        (
            "down_row.row_group",
            "U8",
            vec![INNER],
            (0..INNER).map(group).collect(),
        ),
        (
            "down_row.pos_k",
            "U8",
            vec![128],
            (0..128).map(|p| if p < 64 { 3 } else { 5 }).collect(),
        ),
        ("down_row.trellis_k3", "I16", vec![128, 1, 48], k3.clone()),
        ("down_row.trellis_k5", "I16", vec![128, 1, 80], k5.clone()),
        ("down_row.tile_map", "I32", vec![HIDDEN], words(0..HIDDEN)),
        ("down_row.xrow_ids", "I32", vec![1], words(70..71)),
        (
            "down_row.xrow_res",
            "F16",
            vec![1, HIDDEN],
            residual.clone(),
        ),
        (
            "up.suh",
            "F16",
            vec![HIDDEN],
            halves(HIDDEN, |c| if c < 128 { 0x4000 } else { 0xBC00 }),
        ),
        ("up.svh", "F16", vec![INNER], halves(INNER, |_| 0x3C00)),
        ("up.trellis", "I16", vec![16, 16, 64], up.clone()),
        ("up.mul1", "I32", vec![], MUL1.to_le_bytes().to_vec()),
        ("perm", "I32", vec![INNER], words((0..INNER).rev())),
    ];
    let expert = id.to_string();
    let meta = [
        ("format", "hb-v1"),
        ("layer", "3"),
        ("expert", expert.as_str()),
        ("codebook", "mul1"),
        ("e4m3", "1"),
        ("toy", "0"),
        ("kblock", "64"),
        ("rot_block", "128"),
        ("row_tile", "256"),
    ];
    let dir = root.join(format!("e{id:03}"));
    std::fs::create_dir_all(&dir).unwrap();
    write_meta(&dir.join("HB.safetensors"), &meta, &tensors);
    [k3, k5, up, residual]
}

/// Stages both experts of `dir`, with its donor when `donor`.
fn staged(dir: &Path, donor: bool) -> crate::Res<String> {
    let text = |p: PathBuf| p.display().to_string();
    let mut args = vec!["layer".to_string(), "--no-hash".into()];
    args.extend(["--in".into(), text(dir.join("in"))]);
    args.extend(["--out".into(), text(dir.join("out"))]);
    args.extend(["--layer", "3", "--expert-ids", "0,1"].map(String::from));
    if donor {
        args.extend(["--donor".into(), text(dir.join("donor"))]);
        args.extend(["--expert-map", "identity"].map(String::from));
    }
    crate::run(&args)
}

/// Writes a donor with shared `up` and `down` codes.
pub(crate) fn donor(dir: &Path, up: Vec<u8>, down: Vec<u8>) {
    let experts = dir.join("donor/experts");
    std::fs::create_dir_all(&experts).unwrap();
    let codes = experts.join("exlr8-layer-003.k4.safetensors");
    let names = ["shared.trellis.up.mul1", "shared.trellis.down.mul1"];
    let tensors: Vec<Tensor> = vec![
        (names[0], "U8", vec![up.len()], up),
        (names[1], "U8", vec![down.len()], down),
    ];
    write_meta(&codes, &[], &tensors);
    let held = File::open(&codes).unwrap();
    // Each index entry is a start and a length.
    let places = names.map(|name| {
        let (low, high) = held.data_range(name).unwrap();
        [low as i64, (high - low) as i64]
    });
    let flat = places.concat();
    let index: Vec<u8> = flat.iter().flat_map(|v| v.to_le_bytes()).collect();
    let sign = |minus: bool| if minus { 255u8 } else { 1 };
    let inp: Vec<u8> = (0..HIDDEN).map(|c| sign(c >= 128)).collect();
    let out: Vec<u8> = (0..HIDDEN).map(|c| sign(c.is_multiple_of(3))).collect();
    let idx: Vec<Tensor> = vec![
        ("signs.in", "I8", vec![HIDDEN], inp),
        ("signs.out", "I8", vec![HIDDEN], out),
        ("shared.k4.index", "I64", vec![1, 2, 1, 2], index),
    ];
    let at = experts.join("exlr8-layer-003.index.safetensors");
    write_meta(&at, &[], &idx);
}

/// A staged layer holds the cook's rows, tiles and scales.
#[test]
fn layer_staged() {
    let dir = scratch("staged");
    let cooks = [0, 1].map(|id| cook(&dir.join("in"), id, 0xC000));
    let line = staged(&dir, false).unwrap();
    assert!(line.starts_with("ROWPACK-LAYER-OK L3 2 experts"), "{line}");
    let at = dir.join("out/experts");
    let idx = File::open(&at.join("exlr8-layer-003.index.safetensors")).unwrap();
    let held = File::open(&at.join("exlr8-layer-003.k4.safetensors")).unwrap();
    assert_eq!(
        ints(&idx, "rows.down.record").unwrap(),
        [3, 256, 256, 128, 0]
    );
    assert_eq!(ints(&idx, "rows.down.xrow_first").unwrap(), [0, 1, 2]);
    assert_eq!(ints(&idx, "rows.down.xrow_ids").unwrap(), [70, 70]);
    let (mut rows, mut residual) = (Vec::new(), Vec::new());
    for [k3, k5, _, exact] in &cooks {
        // Each block of 128 rows: 64 narrow, then 64 wide.
        for block in 0..2 {
            rows.extend_from_slice(&k3[block * 64 * 96..][..64 * 96]);
            rows.extend_from_slice(&k5[block * 64 * 160..][..64 * 160]);
        }
        residual.extend_from_slice(exact);
    }
    assert_eq!(held.bytes("rows.down.mul1").unwrap(), rows);
    assert_eq!(held.bytes("rows.down.xrow_res").unwrap(), residual);
    let up = held.bytes("trellis.up.mul1").unwrap();
    for (slot, [_, _, tiles, _]) in cooks.iter().enumerate() {
        for cell in 0..32 {
            let (unit, tile) = (cell / 16, cell % 16);
            let from = (tile * 2 + unit) * 1024;
            let to = slot * 2 * STRIDE + cell * 1024;
            assert_eq!(up[to..to + 1024], tiles[from..from + 1024], "{slot} {cell}");
        }
    }
    let first = held.data_range("trellis.up.mul1").unwrap().0 as i64;
    let (places, stride) = (ints(&idx, "k4.index").unwrap(), STRIDE as i64);
    assert_eq!(first % (1 << 16), 0);
    let second = [first + 2 * stride, stride, first + 3 * stride, stride];
    assert_eq!(places[8..], [second, [0; 4]].concat());
    assert_eq!(idx.bytes("signs.out").unwrap()[..4], [255, 1, 1, 255]);
    assert_eq!(idx.floats("k4.down.sv").unwrap()[..2], [2.0, 1.0]);
    assert_eq!(idx.floats("k4.up.su_block").unwrap(), [2.0, 1.0, 2.0, 1.0]);
    std::fs::remove_dir_all(dir).unwrap();
}

/// Experts whose output signs differ are refused.
#[test]
fn signs_refused() {
    let dir = scratch("refused");
    cook(&dir.join("in"), 0, 0xC000);
    cook(&dir.join("in"), 1, 0x4000);
    let why = staged(&dir, false).unwrap_err();
    assert!(why.contains("signs.out"), "{why}");
    std::fs::remove_dir_all(dir).unwrap();
}

/// A donor's codes are copied and its hash recorded.
#[test]
fn donor_copied() {
    let dir = scratch("donor");
    cook(&dir.join("in"), 0, 0xC000);
    cook(&dir.join("in"), 1, 0xC000);
    let (up, down) = (noise(4096, 11), noise(4096, 12));
    donor(&dir, up.clone(), down.clone());
    let line = staged(&dir, true).unwrap();
    assert!(line.starts_with("ROWPACK-LAYER-OK L3 2 experts"), "{line}");
    let held = File::open(&dir.join("out/experts/exlr8-layer-003.k4.safetensors")).unwrap();
    assert_eq!(held.bytes("shared.trellis.up.mul1").unwrap(), up);
    assert_eq!(held.bytes("shared.trellis.down.mul1").unwrap(), down);
    let text = std::fs::read_to_string(dir.join("out/rowpack/L003.json")).unwrap();
    let report: serde_json::Value = serde_json::from_str(&text).unwrap();
    let hash = file_hash(&donor_index(&dir.join("donor"), 3)).unwrap();
    assert_eq!(report["shared_donor"], hash);
    assert!(report.get("shared_from").is_none(), "{text}");
    assert!(!text.contains(&dir.display().to_string()), "{text}");
    std::fs::remove_dir_all(dir).unwrap();
}

/// A donor with all-zero codes fails, naming the tensor.
#[test]
fn zero_donor_refused() {
    let (live, zero) = (|| noise(4096, 11), || vec![0; 4096]);
    for (tag, up, name) in [
        ("zero-donor", zero(), "shared.trellis.up.mul1"),
        ("zero-down", live(), "shared.trellis.down.mul1"),
    ] {
        let dir = scratch(tag);
        cook(&dir.join("in"), 0, 0xC000);
        cook(&dir.join("in"), 1, 0xC000);
        donor(&dir, up, zero());
        let why = staged(&dir, true).unwrap_err();
        assert!(why.contains("all zeros") && why.contains(name), "{why}");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
