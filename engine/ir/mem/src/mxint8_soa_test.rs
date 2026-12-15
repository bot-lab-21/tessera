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
            .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 } * (((i * 41 + 7) % 500) as f32 / 125.0))
            .collect();
        let raw_mx = MXINT8.pack(&data);
        let soa = pack_mxint8(&raw_mx, rows, cols);
        assert_eq!(soa, pack_matrix(&data, rows, cols));
        let hdr = parse_header(&soa).expect("valid header");
        assert_eq!((hdr.rows, hdr.cols, hdr.q_off), (rows, cols, HEAD_BYTES));
        assert_eq!(
            (hdr.q_off % ALIGN, hdr.s_off % ALIGN, soa.len() % ALIGN),
            (0, 0, 0)
        );
        assert!(Mxint8Soa.fits(rows * cols, &soa) && Mxint8Soa.fits_shape(&[rows, cols], &soa));
        assert!(Mxint8Soa.fits_shape(&[rows, cols], &Mxint8Soa.pack(&data)));
        assert_eq!(Mxint8Soa.count(&soa), Some(rows * cols));
        assert_eq!(unpack_mxint8(&soa), Some(raw_mx.clone()));
        let (want, got) = (MXINT8.unpack_all(&raw_mx), Mxint8Soa.unpack_all(&soa));
        assert_eq!(got.len(), want.len());
        assert!(
            got.iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        for idx in [0, 1, 31, 32, cols - 1, rows * cols - 1] {
            assert_eq!(Mxint8Soa.unpack(&soa, idx).to_bits(), want[idx].to_bits());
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

    let r_share = Mxint8Soa.share(&soa, [1, rows, cols], [8, 16]).unwrap();
    assert!(Mxint8Soa.fits_shape(&[16, cols], &r_share));
    assert_eq!(
        Mxint8Soa.unpack_all(&r_share),
        MXINT8.unpack_all(&MXINT8.pack(&data[8 * cols..24 * cols]))
    );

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

    let x: Vec<f32> = (0..cols)
        .map(|i| (((i * 17 + 5) % 97) as f32 - 48.0) / 32.0)
        .collect();
    let hdr = parse_header(&soa).unwrap();
    let (q_plane, s_plane) = (
        &soa[hdr.q_off..hdr.q_off + rows * cols],
        &soa[hdr.s_off..hdr.s_off + rows * (cols / 32)],
    );
    for r in 0..rows {
        let (mut dot_soa, mut dot_mx) = (0.0f32, 0.0f32);
        let row_mx = &raw_mx[r * (cols / 32) * 33..(r + 1) * (cols / 32) * 33];
        for (g, blk) in row_mx.as_chunks::<33>().0.iter().enumerate() {
            let sc_s = f32::from(tessera_graph::E8M0(s_plane[r * (cols / 32) + g]));
            let sc_m = f32::from(tessera_graph::E8M0(blk[0]));
            for j in 0..32 {
                let xj = x[g * 32 + j];
                dot_soa =
                    (sc_s * f32::from(q_plane[r * cols + g * 32 + j] as i8)).mul_add(xj, dot_soa);
                dot_mx = (sc_m * f32::from(blk[1 + j] as i8)).mul_add(xj, dot_mx);
            }
        }
        assert_eq!(dot_soa.to_bits(), dot_mx.to_bits(), "row {r} GEMV drift");
    }
}

#[test]
fn soa_bad_share() {
    let soa = pack_matrix(&vec![1.0f32; 64], 2, 32);
    let mut bad_q = soa.clone();
    bad_q[16..24].copy_from_slice(&0u64.to_le_bytes());
    let mut bad_s = soa.clone();
    bad_s[24..32].copy_from_slice(&0u64.to_le_bytes());
    let mut bad_m = soa.clone();
    bad_m[0] = b'X';
    let mut over = soa.clone();
    over.push(0);
    for buf in [
        &bad_q[..],
        &bad_s[..],
        &bad_m[..],
        &soa[..soa.len() - 1],
        &over[..],
    ] {
        assert!(Mxint8Soa.share(buf, [1, 2, 32], [0, 1]).is_none());
        assert!(Mxint8Soa.share(buf, [2, 32, 1], [0, 32]).is_none());
    }
    assert!(Mxint8Soa.share(&soa, [1, 2, 32], [usize::MAX, 1]).is_none());
    assert!(
        Mxint8Soa
            .share(&soa, [2, 32, 1], [usize::MAX - 31, 32])
            .is_none()
    );
    assert_eq!(Mxint8Soa.bytes(usize::MAX), usize::MAX);
    assert_eq!(Mxint8Soa.bytes(usize::MAX - 1), usize::MAX);
    assert_eq!(Mxint8Soa.bytes_shape(&[usize::MAX, 2]), usize::MAX);
    assert_eq!(Mxint8Soa.bytes_shape(&[usize::MAX, 1]), usize::MAX);
}
