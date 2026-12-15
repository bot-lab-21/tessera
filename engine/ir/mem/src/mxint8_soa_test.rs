use crate::block::MXINT8;
use crate::form::{Form, named};
use crate::mxint8_soa::{
    ALIGN, BLOCK, HEAD_BYTES, Mxint8Soa, pack_matrix, pack_mxint8, parse_header,
};

fn unpack_mxint8(bytes: &[u8]) -> Option<Vec<u8>> {
    let hdr = parse_header(bytes)?;
    let elems = hdr.rows.checked_mul(hdr.cols)?;
    let groups = elems / BLOCK;
    let mut raw = vec![0u8; groups * 33];
    let q_plane = &bytes[hdr.q_off..hdr.q_off + elems];
    let s_plane = &bytes[hdr.s_off..hdr.s_off + groups];
    for (g, blk) in raw.as_chunks_mut::<33>().0.iter_mut().enumerate() {
        blk[0] = s_plane[g];
        blk[1..].copy_from_slice(&q_plane[g * BLOCK..(g + 1) * BLOCK]);
    }
    Some(raw)
}

#[test]
fn soa_matches_mxint8() {
    assert_eq!(named("mxint8_soa").unwrap().name(), "mxint8_soa");
    for (rows, cols) in [(16, 320), (32, 512), (24, 2048), (1, 128)] {
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let sign = if i % 3 == 0 { -1.0 } else { 1.0 };
                sign * (((i * 41 + 7) % 500) as f32 / 125.0)
            })
            .collect();
        let raw_mx = MXINT8.pack(&data);
        let soa = pack_mxint8(&raw_mx, rows, cols);
        assert_eq!(soa, pack_matrix(&data, rows, cols));
        let hdr = parse_header(&soa).expect("valid header");
        assert_eq!((hdr.rows, hdr.cols, hdr.q_off), (rows, cols, HEAD_BYTES));
        assert_eq!(hdr.q_off % ALIGN, 0);
        assert_eq!(hdr.s_off % ALIGN, 0);
        assert_eq!(soa.len() % ALIGN, 0);
        assert!(Mxint8Soa.fits(rows * cols, &soa));
        assert!(Mxint8Soa.fits_shape(&[rows, cols], &soa));
        assert!(Mxint8Soa.fits_shape(&[rows, cols], &Mxint8Soa.pack(&data)));
        assert_eq!(Mxint8Soa.count(&soa), Some(rows * cols));
        assert_eq!(unpack_mxint8(&soa), Some(raw_mx.clone()));

        let want = MXINT8.unpack_all(&raw_mx);
        let got = Mxint8Soa.unpack_all(&soa);
        assert_eq!(got.len(), want.len());
        for (i, (&a, &b)) in got.iter().zip(&want).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "unpack_all mismatch at {i}");
        }
        for idx in [0, 1, 31, 32, cols - 1, rows * cols - 1] {
            assert_eq!(
                Mxint8Soa.unpack(&soa, idx).to_bits(),
                want[idx].to_bits(),
                "unpack mismatch at {idx}"
            );
        }
    }
}

#[test]
fn soa_share_gemv() {
    let (rows, cols) = (32, 320);
    let data: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 29 + 3) % 257) as f32 - 128.0) / 64.0)
        .collect();
    let raw_mx = MXINT8.pack(&data);
    let soa = pack_mxint8(&raw_mx, rows, cols);

    // Row-axis share matches sliced MXINT8 bit-exactly.
    let r_share = Mxint8Soa.share(&soa, [1, rows, cols], [8, 16]).unwrap();
    assert!(Mxint8Soa.fits_shape(&[16, cols], &r_share));
    assert_eq!(
        Mxint8Soa.unpack_all(&r_share),
        MXINT8.unpack_all(&MXINT8.pack(&data[8 * cols..24 * cols]))
    );

    // Column-axis share matches sliced MXINT8 bit-exactly.
    let c_share = Mxint8Soa.share(&soa, [rows, cols, 1], [64, 192]).unwrap();
    assert!(Mxint8Soa.fits_shape(&[rows, 192], &c_share));
    let mut col_ref = Vec::with_capacity(rows * 192);
    for r in 0..rows {
        col_ref.extend_from_slice(&data[r * cols + 64..r * cols + 256]);
    }
    assert_eq!(
        Mxint8Soa.unpack_all(&c_share),
        MXINT8.unpack_all(&MXINT8.pack(&col_ref))
    );

    // Bit-exact GEMV comparison: Planar-SoA vs interleaved MXINT8.
    let x: Vec<f32> = (0..cols)
        .map(|i| (((i * 17 + 5) % 97) as f32 - 48.0) / 32.0)
        .collect();
    let hdr = parse_header(&soa).unwrap();
    let q_plane = &soa[hdr.q_off..hdr.q_off + rows * cols];
    let s_plane = &soa[hdr.s_off..hdr.s_off + rows * (cols / 32)];
    for r in 0..rows {
        let mut dot_soa = 0.0f32;
        for g in 0..cols / 32 {
            let sc = f32::from(tessera_graph::E8M0(s_plane[r * (cols / 32) + g]));
            for j in 0..32 {
                let w = sc * f32::from(q_plane[r * cols + g * 32 + j] as i8);
                dot_soa = w.mul_add(x[g * 32 + j], dot_soa);
            }
        }
        let mut dot_mx = 0.0f32;
        let row_mx = &raw_mx[r * (cols / 32) * 33..(r + 1) * (cols / 32) * 33];
        for (g, blk) in row_mx.as_chunks::<33>().0.iter().enumerate() {
            let sc = f32::from(tessera_graph::E8M0(blk[0]));
            for j in 0..32 {
                let w = sc * f32::from(blk[1 + j] as i8);
                dot_mx = w.mul_add(x[g * 32 + j], dot_mx);
            }
        }
        assert_eq!(dot_soa.to_bits(), dot_mx.to_bits(), "row {r} GEMV drift");
    }
}
