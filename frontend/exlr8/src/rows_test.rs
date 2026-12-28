use crate::experts_test::form_name;
use crate::testing::{Tensor, f16t, halves, i64s, opened, ramp, write};
use std::path::{Path, PathBuf};
use tessera_checkpoint::Offer;
use tessera_engine::storage::Form;
use tessera_engine::trellis;

const E: usize = 2;
const HIDDEN: usize = 2048;
const FFN: usize = 256;
const BLOCKS: usize = HIDDEN / 128;
const DOWN: &str = "model.layers.1.mlp.experts.down.weight";
const SV: &str = "model.layers.1.mlp.experts.down.sv";
const CODES: &str = "experts/exlr8-layer-001.k4.safetensors";
/// Exact rows of each expert, rising.
const EXACT: [&[usize]; E] = [&[3, 130, 200], &[127]];

/// Row `r`'s width in expert `e`.
fn width(e: usize, r: usize) -> usize {
    2 + (r % 128 / (3 + e) + e) % 5
}

fn i32s(values: &[usize]) -> Vec<u8> {
    let le = |v: &usize| (*v as i32).to_le_bytes();
    values.iter().flat_map(le).collect()
}

/// One expert's rows `[first, first + count)` of codes.
fn body(e: usize, [first, count]: [usize; 2]) -> Vec<u8> {
    let row = |r: usize| ramp(HIDDEN / 256 * 32 * width(e, r), 3 + 5 * e + r);
    (first..first + count).flat_map(row).collect()
}

fn residual(e: usize, id: usize) -> Vec<u8> {
    let v: Vec<f32> = (0..HIDDEN).map(|c| ((c + id + e) % 7) as f32).collect();
    halves(&v)
}

/// Writes the layer. `map`: the record's tile map.
fn put_layer(dir: &Path, map: i64, widths: &[u8]) {
    write(&dir.join("dense/exlr8-vocab.safetensors"), &[]);
    let first: Vec<usize> = (0..=E).map(|e| EXACT[..e].concat().len()).collect();
    let sv: Vec<f32> = (0..E * HIDDEN).map(|i| 1.0 + (i % 5) as f32).collect();
    let record = [3, HIDDEN as i64, FFN as i64, 128, map];
    let idx: Vec<Tensor> = vec![
        ("signs.in", "I8", vec![HIDDEN], vec![1u8; HIDDEN]),
        ("signs.out", "I8", vec![HIDDEN], vec![1u8; HIDDEN]),
        f16t("k4.up.su_block", &[E, BLOCKS], &[1.0; E * BLOCKS]),
        f16t("k4.up.svh", &[E, FFN], &[1.0; E * FFN]),
        f16t("k4.down.suh", &[E, FFN], &[2.0; E * FFN]),
        f16t("k4.down.sv", &[E, HIDDEN], &sv),
        ("rows.down.record", "I64", vec![5], i64s(&record)),
        ("rows.down.row_k", "U8", vec![E, FFN], widths.to_vec()),
        ("rows.down.xrow_first", "I32", vec![E + 1], i32s(&first)),
        ("rows.down.xrow_ids", "I32", vec![4], i32s(&EXACT.concat())),
    ];
    write(&dir.join("experts/exlr8-layer-001.index.safetensors"), &idx);
    let up = ramp(E * HIDDEN * FFN / 2, 11);
    let rows: Vec<u8> = (0..E).flat_map(|e| body(e, [0, FFN])).collect();
    let res: Vec<u8> = (0..E)
        .flat_map(|e| EXACT[e].iter().flat_map(move |id| residual(e, *id)))
        .collect();
    let codes: Vec<Tensor> = vec![
        ("trellis.up.mul1", "U8", vec![up.len()], up),
        ("rows.down.mul1", "U8", vec![rows.len()], rows),
        ("rows.down.xrow_res", "F16", vec![4, HIDDEN], res),
    ];
    write(&dir.join(CODES), &codes);
}

fn widths() -> Vec<u8> {
    (0..E * FFN)
        .map(|i| width(i / FFN, i % FFN) as u8)
        .collect()
}

/// The row set of `experts`, rows `[first, first + count)`.
fn expected(side: u32, experts: &[usize], [first, count]: [usize; 2]) -> Vec<u8> {
    let pattern = |e: &usize| (0..128).map(|r| width(*e, r) as u32).collect::<Vec<_>>();
    let ks: Vec<u32> = experts.iter().flat_map(pattern).collect();
    let kept = |e: usize| {
        EXACT[e]
            .iter()
            .filter(move |id| (first..first + count).contains(*id))
    };
    let counts: Vec<u32> = experts.iter().map(|e| kept(*e).count() as u32).collect();
    let (mut bytes, parts) = trellis::alloc_rows([count, HIDDEN], side, &ks, &counts);
    let (mut id_at, mut res_at) = (parts.ids, parts.residual);
    for (i, &e) in experts.iter().enumerate() {
        let codes = body(e, [first, count]);
        bytes[parts.matrices[i]..][..codes.len()].copy_from_slice(&codes);
        for id in kept(e) {
            bytes[id_at..id_at + 4].copy_from_slice(&((id - first) as u32).to_le_bytes());
            bytes[res_at..res_at + 2 * HIDDEN].copy_from_slice(&residual(e, *id));
            (id_at, res_at) = (id_at + 4, res_at + 2 * HIDDEN);
        }
    }
    bytes
}

fn scratch(tag: &str) -> PathBuf {
    let dir = tessera_testkit::scratch(&format!("{}-exlr8-rows-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// A row-form down reads whole, by expert, by row range.
#[test]
fn rows_read() {
    let dir = scratch("read");
    for (map, flag) in [(1, trellis::ROW_MAP), (0, 0)] {
        put_layer(&dir, map, &widths());
        let side = trellis::ROW_SIDE | flag;
        let r = opened(&dir).width(4);
        assert_eq!(form_name(&r, DOWN), "trellis_rows_mul1");
        let sv = r.slices().into_iter().find(|s| s.name == SV).unwrap();
        assert!(form_name(&r, SV) == "f16" && sv.shape == [E, HIDDEN]);
        assert_eq!(r.floats(SV).unwrap()[..6], [1.0, 2.0, 3.0, 4.0, 5.0, 1.0]);
        let whole = r.packed(DOWN, None).unwrap();
        assert_eq!(whole, expected(side, &[0, 1], [0, FFN]));
        let form = trellis::rows_for(trellis::Codebook::Mul1).unwrap();
        assert_eq!(form.unpack_all(&whole).len(), E * HIDDEN * FFN);
        let one = r.packed(DOWN, Some((1, 1))).unwrap();
        assert_eq!(one, expected(side, &[1], [0, FFN]));
        assert_eq!(form.share(&whole, [1, E, FFN * HIDDEN], [1, 1]), Some(one));
        for first in [0, 128] {
            let half = r.packed_axis(DOWN, 2, (first, 128)).unwrap();
            assert_eq!(half, expected(side, &[0, 1], [first, 128]), "{first}");
            let cut = form.share(&whole, [E * HIDDEN, FFN, 1], [first, 128]);
            assert_eq!(cut, Some(half), "{first}");
            let both = r.packed_axes(DOWN, (0, 1), (2, first, 128)).unwrap();
            assert_eq!(both, expected(side, &[0], [first, 128]), "{first}");
        }
        assert_eq!(r.packed(SV, None).unwrap().len(), 2 * E * HIDDEN);
        let table = r.mixed_widths(DOWN).unwrap();
        let sized = |m, rows| trellis::table_bytes(&table, m, rows, HIDDEN);
        assert_eq!(sized([0, E], [0, FFN]), Some(whole.len()));
        let own = expected(side, &[1], [0, FFN]).len();
        assert_eq!(sized([1, 1], [0, FFN]), Some(own));
        let last = expected(side, &[0], [128, 128]).len();
        assert_eq!(sized([0, 1], [128, 128]), Some(last));
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// Unsupported row layers are refused.
#[test]
fn rows_refused() {
    let dir = scratch("refused");
    let mut uneven = widths();
    uneven[FFN + 200] = 2 + (uneven[FFN + 200] - 1) % 5;
    let mut wide = widths();
    wide[..FFN].fill(7);
    for (map, ks) in [(1, uneven), (1, wide), (2, widths())] {
        put_layer(&dir, map, &ks);
        assert!(opened(&dir).width(4).packed(DOWN, None).is_err(), "{map}");
    }
    put_layer(&dir, 1, &widths());
    let r = opened(&dir).width(4);
    assert!(r.packed_axes(DOWN, (1, 2), (2, 0, 128)).is_err());
    assert!(r.packed_axes(DOWN, (0, 1), (2, 256, 128)).is_err());
    std::fs::remove_dir_all(dir).unwrap();
}
