use crate::block::MXFP4;
use crate::form::Form;
use crate::mxfp4p::{MXFP4P, expert_bytes, repack_tensor};

#[test]
fn mxfp4p_roundtrip_and_shares() {
    let (ex, rows, cols) = (4usize, 6usize, 64usize);
    let eb = expert_bytes(rows, cols);
    let raw: Vec<u8> = (0..ex * eb).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
    let p3 = repack_tensor(&raw, [ex, rows, cols]);
    let p2 = repack_tensor(&raw[..eb], [1, rows, cols]);
    // Accepted 2D and 3D splits commute with packing.
    let check =
        |src: &[u8], packed: &[u8], shape: &[usize], axis, sl: [usize; 2], out: [usize; 3]| {
            assert!(MXFP4P.shares(shape, axis, sl[1]), "{shape:?} a={axis}");
            let cut_raw = MXFP4.share_shape(src, shape, axis, sl).unwrap();
            let cut_p = MXFP4P.share_shape(packed, shape, axis, sl).unwrap();
            assert_eq!(cut_p, repack_tensor(&cut_raw, out));
        };
    check(&raw[..eb], &p2, &[rows, cols], 0, [2, 3], [1, 3, cols]);
    check(&raw[..eb], &p2, &[rows, cols], 1, [32, 32], [1, rows, 32]);
    check(&raw, &p3, &[ex, rows, cols], 0, [1, 2], [2, rows, cols]);
    check(&raw, &p3, &[ex, rows, cols], 1, [2, 3], [ex, 3, cols]);
    check(&raw, &p3, &[ex, rows, cols], 2, [32, 32], [ex, rows, 32]);
    let bad_s = [
        (&[4, 256, 2304][..], 2, 560),
        (&[256, 2048], 1, 500),
        (&[256, 48], 0, 64),
        (&[2048], 0, 512),
        (&[256, 2048], 2, 512),
    ];
    for (shape, axis, count) in bad_s {
        assert!(!MXFP4P.shares(shape, axis, count));
        assert!(MXFP4P.share_shape(&p2, shape, axis, [0, count]).is_none());
    }
    assert!(MXFP4P.share(&p2, [1, rows, cols], [0, 3]).is_none());
    assert!(MXFP4P.share(&p3, [ex * rows, cols, 1], [0, 32]).is_none());
    assert_eq!(
        MXFP4P.share(&p3, [ex, rows, cols], [2, 3]),
        MXFP4P.share_shape(&p3, &[ex, rows, cols], 1, [2, 3])
    );
    assert!(!MXFP4P.packs() && MXFP4P.offset(0) == 0);
    assert!(std::panic::catch_unwind(|| MXFP4P.unpack(&p3, 0)).is_err());
    assert!(std::panic::catch_unwind(|| MXFP4P.unpack_all(&p3)).is_err());
    assert!(std::panic::catch_unwind(|| MXFP4P.offset(32)).is_err());
    assert!(std::panic::catch_unwind(|| MXFP4P.pack(&[0.0; 32])).is_err());
    let flat2d = MXFP4P.pack_shape(&[rows, cols], &vec![0.25f32; rows * cols]);
    assert_eq!(flat2d.len(), eb);
}
