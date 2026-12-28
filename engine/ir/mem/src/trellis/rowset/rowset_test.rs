use super::{row_col, row_slot, row_tile, rowset_bytes};
use crate::block_test::same_part;
use crate::form::Form;
use crate::trellis::{
    Codebook, ROW_MAP, ROW_SIDE, TRELLIS_ROWS_MUL1, alloc_rows, row_table, rows_for, rows_quarter,
    table_bytes,
};
use tessera_graph::F16;

fn row_place(out: usize, side: u32, col: usize) -> (usize, usize) {
    let [out, col] = [out, col].map(|v| v as u32);
    let (tile, slot) = (row_tile(out, side, col), row_slot(side, col));
    (tile as usize, slot as usize)
}

fn row_column(out: usize, side: u32, tile: usize, j: usize) -> usize {
    let [out, tile, j] = [out, tile, j].map(|v| v as u32);
    row_col(out, side, tile, j) as usize
}

/// Residual `n` of exact row `x`: an exact f16.
fn residual(x: usize, n: usize) -> f32 {
    ((x * 37 + n) % 512) as f32 / 64.0 - 1.0
}

/// Each matrix's 128 widths, dealt in fours like a cook's.
fn dealt(matrices: usize) -> Vec<u32> {
    let width = |i: usize| [5, 3, 6, 2, 4][(i % 128 / 4 + i / 128) % 5];
    (0..128 * matrices).map(width).collect()
}

/// The first byte of `row`, from its matrix's start.
fn start(out: usize, pattern: &[u32], row: usize) -> usize {
    let bits = |rows: &[u32]| rows.iter().sum::<u32>() as usize;
    out / 8 * (row / 128 * bits(pattern) + bits(&pattern[..row % 128]))
}

/// A set with patterned codes, and each matrix's start.
// `ids`: each matrix's exact rows.
fn filled(dims: [usize; 2], side: u32, widths: &[u32], ids: &[&[u32]]) -> (Vec<u8>, Vec<usize>) {
    let exact: Vec<u32> = ids.iter().map(|m| m.len() as u32).collect();
    let (mut set, parts) = alloc_rows(dims, side, widths, &exact);
    for (i, code) in set[parts.matrices[0]..].iter_mut().enumerate() {
        *code = (i * 31 + i / 251) as u8;
    }
    for (x, id) in ids.iter().copied().flatten().enumerate() {
        let at = parts.ids + 4 * x;
        set[at..at + 4].copy_from_slice(&id.to_le_bytes());
        for n in 0..dims[1] {
            let at = parts.residual + 2 * (x * dims[1] + n);
            set[at..at + 2].copy_from_slice(&F16::from(residual(x, n)).0.to_le_bytes());
        }
    }
    (set, parts.matrices)
}

/// Columns and tile positions pair off, in both layouts.
#[test]
fn addressing_is_bijective() {
    let mapped = ROW_SIDE | ROW_MAP;
    for (out, side) in [
        (256, ROW_SIDE),
        (2048, mapped),
        (4096, mapped),
        (8192, mapped),
    ] {
        let mut seen = vec![false; out];
        for col in 0..out {
            let (tile, j) = row_place(out, side, col);
            assert!(tile < out / 256 && j < 256, "{out} {col}");
            assert!(!std::mem::replace(&mut seen[256 * tile + j], true));
            assert_eq!(row_column(out, side, tile, j), col);
        }
    }
    // The cook's map, at its own size.
    for (t, j) in (0..32usize).flat_map(|t| (0..256usize).map(move |j| (t, j))) {
        let want = 128 * (16 * (t % 4) + j / 16) + 16 * (t / 4) + j % 16;
        assert_eq!(row_column(8192, mapped, t, j), want);
    }
    // Matrices fill the body, one after another.
    let widths = dealt(3);
    let (set, at) = filled([384, 512], ROW_SIDE, &widths, &[]);
    let ends = at.iter().zip(widths.chunks(128));
    let ends = ends.map(|(a, pattern)| a + start(512, pattern, 384));
    let next = at[1..].iter().copied().chain([set.len()]);
    assert!(ends.eq(next) && at[0].is_multiple_of(16));
    assert_eq!(rowset_bytes([384, 512], &widths, 0), set.len());
}

/// Each row decodes as a plain row at its width.
#[test]
fn rows_match_widths() {
    let (inp, out, widths) = (256, 512, dealt(2));
    let (set, at) = filled([inp, out], ROW_SIDE, &widths, &[]);
    let rows = rows_for(Codebook::Mul1).unwrap();
    let (wide, tall) = (vec![1.0f32; out], vec![1.0f32; inp]);
    for (m, pattern) in widths.chunks(128).enumerate() {
        let mut want = Vec::new();
        for four in (0..inp).step_by(4) {
            let (from, k) = (at[m] + start(out, pattern, four), pattern[four % 128]);
            let codes = &set[from..from + 4 * (out / 8) * k as usize];
            let scales = [&wide[..], &tall[..4]];
            want.extend(rows_quarter(4 * k, Codebook::Mul1, codes, scales, |v| *v).unwrap());
        }
        let got = rows.decode(&set, m, [&wide[..], &tall[..]]).unwrap();
        assert!(got == want, "matrix {m}");
    }
    assert_eq!(rows.count(&set), Some(2 * inp * out));
    assert!(rows.fits_shape(&[2, out, inp], &set) && !rows.fits_shape(&[2, inp, out], &set));
    assert!(rows.count(&set[..set.len() - 1]).is_none());
}

/// The map moves codes: nothing else changes.
#[test]
fn map_moves_codes() {
    let (inp, out) = (128, 2048);
    let (plain, _) = filled([inp, out], ROW_SIDE, &dealt(1), &[]);
    let mut mapped = plain.clone();
    mapped[8..12].copy_from_slice(&(ROW_SIDE | ROW_MAP).to_le_bytes());
    let rows = &TRELLIS_ROWS_MUL1;
    let (a, b) = (rows.unpack_all(&mapped), rows.unpack_all(&plain));
    for (i, v) in a.iter().enumerate() {
        let (col, row) = (i / inp, i % inp);
        let (tile, j) = row_place(out, ROW_SIDE | ROW_MAP, col % out);
        let twin = (col / out * out + 256 * tile + j) * inp + row;
        assert_eq!(*v, b[twin], "element {i}");
    }
    for i in (0..a.len()).step_by(97) {
        assert_eq!(rows.unpack(&mapped, i), a[i], "element {i}");
        assert_eq!(rows.unpack(&plain, i), b[i], "plain element {i}");
    }
}

/// A TP cut along rows holds that range's bytes.
#[test]
fn row_cut_exact() {
    let (inp, out, held) = (1024, 512, 2);
    let widths = dealt(held);
    let (set, at) = filled([inp, out], ROW_SIDE, &widths, &[]);
    let rows = &TRELLIS_ROWS_MUL1;
    for rank in 0..8 {
        let part = rows.share(&set, [held * out, inp, 1], [128 * rank, 128]);
        let part = part.unwrap();
        let mut want: Vec<u8> = Vec::new();
        for (a, pattern) in at.iter().zip(widths.chunks(128)) {
            let block = start(out, pattern, 128);
            want.extend(&set[a + block * rank..a + block * (rank + 1)]);
        }
        // Every rank holds the same bytes.
        assert_eq!(part.len(), rowset_bytes([128, out], &widths, 0));
        assert!(part[part.len() - want.len()..] == want, "rank {rank}");
        assert_eq!(rows.count(&part), Some(held * 128 * out));
    }
    assert!(rows.share(&set, [held, out, inp], [0, 256]).is_none());
    assert!(rows.share(&set, [held * out, inp, 1], [64, 128]).is_none());
}

/// Exact rows add their residual and follow a cut.
#[test]
fn exact_rows_follow() {
    let (inp, out, widths) = (256, 256, dealt(2));
    let ids = [(0usize, 5u32), (0, 200), (1, 130)];
    let (set, _) = filled([inp, out], ROW_SIDE, &widths, &[&[5, 200][..], &[130][..]]);
    let (bare, _) = filled([inp, out], ROW_SIDE, &widths, &[]);
    let rows = &TRELLIS_ROWS_MUL1;
    assert_eq!(rowset_bytes([inp, out], &widths, 3), set.len());
    assert!(set.len() < rows.bytes(2 * inp * out));
    let (all, base) = (rows.unpack_all(&set), rows.unpack_all(&bare));
    for (i, (got, code)) in all.iter().zip(&base).enumerate() {
        let (col, row) = (i / inp, i % inp);
        let x = ids.iter().position(|e| *e == (col / out, row as u32));
        let extra = x.map_or(0.0, |x| residual(x, col % out));
        assert_eq!(*got, code + extra, "element {i}");
    }
    same_part(rows, &set, [2 * out, inp, 1], [128, 128]);
    same_part(rows, &set, [1, 2, inp * out], [1, 1]);
    let table = row_table(&widths, &[0, 2, 3], &[5, 200, 130]);
    let sized = |m, r| table_bytes(&table, m, r, out);
    assert_eq!(sized([0, 2], [0, inp]), Some(set.len()));
    for (m, r) in [([0, 2], [128, 128]), ([1, 1], [0, 128]), ([0, 1], [0, 256])] {
        let cut = rows.share(&set, [2 * out, inp, 1], r).unwrap();
        let part = rows.share(&cut, [1, 2, r[1] * out], m).unwrap();
        assert_eq!(sized(m, r), Some(part.len()), "{m:?} {r:?}");
    }
    assert!(sized([1, 2], [0, inp]).is_none());
    assert!(table_bytes(&[], [0, 1], [0, 1], out).is_none());
}
