use crate::block::INT4_G32;
use crate::form::Form;
use crate::screen::{GROUP, HEAD, Int4Bf16, MIN_SCALE, RECORD, RECORD_BYTES, err_step};
use tessera_graph::F16;

/// Error codes bound INT4 values against the BF16 rows.
#[test]
fn codes_bound_bf16() {
    // -8.0078125 rounds to -8.0 in BF16.
    let mut data = vec![-8.0078125f32; RECORD];
    data.extend((0..RECORD).map(|i| (i as f32 * 0.37).sin() * 0.031));
    let packed = Int4Bf16.pack(&data);
    for (b, block) in data.chunks(GROUP).enumerate() {
        let rec = HEAD + b / 8 * RECORD_BYTES;
        let (codes, scale) = (rec + b % 8 * 16, rec + RECORD / 2 + b % 8 * 2);
        let int4 = [&packed[scale..scale + 2], &packed[codes..codes + 16]].concat();
        let s = f32::from(F16(u16::from_le_bytes([int4[0], int4[1]]))).abs();
        let mut err = 0.0f64;
        for j in 0..block.len() {
            let d = Int4Bf16.unpack(&packed, b * GROUP + j) - INT4_G32.unpack(&int4, j);
            err += f64::from(d) * f64::from(d);
        }
        let code = f64::from(packed[rec + RECORD / 2 + RECORD / GROUP * 2 + b % 8]);
        let bound = code * f64::from(s.max(MIN_SCALE) * err_step());
        assert!(err.sqrt() <= bound, "block {b}: {} > {bound}", err.sqrt());
    }
}

#[test]
fn elements_invert_bytes() {
    for n in [32, 256, 288, 8192] {
        assert_eq!(Int4Bf16.elements(Int4Bf16.bytes(n)), n);
    }
}

#[test]
fn share_tp4_slice() {
    use crate::screen::Screen;
    let (vocab, k, ranks) = (1024usize, 256usize, 4usize);
    let per = vocab / ranks;
    let data: Vec<f32> = (0..vocab * k)
        .map(|i| ((i as f32 * 0.137).sin()) * 0.05 * (1.0 + (i / k / per) as f32))
        .collect();
    let whole = Int4Bf16.pack(&data);
    let parts = Int4Bf16.split(&whole).unwrap();
    assert_eq!(Int4Bf16.count(&whole), Some(vocab * k));
    assert_eq!(Screen.count(&parts[1]), Some(vocab * k));
    for r in 0..ranks {
        let first = r * per;
        let sl = Int4Bf16.share(&whole, [1, vocab, k], [first, per]).unwrap();
        let rp = Int4Bf16.pack(&data[first * k..(first + per) * k]);
        assert_eq!(sl, rp);
        assert_eq!(Int4Bf16.count(&sl), Some(per * k));
        let sc = Screen
            .share(&parts[1], [1, vocab, k], [first, per])
            .unwrap();
        assert_eq!(Screen.count(&sc), Some(per * k));
        let wmax = |b: &[u8]| f32::from_le_bytes(b[8..12].try_into().unwrap());
        assert_eq!(wmax(&sc), wmax(&parts[1]));
        assert!(wmax(&sc) >= wmax(&rp));
        assert_eq!(&sc[HEAD..], &Int4Bf16.split(&rp).unwrap()[1][HEAD..]);
    }
    assert!(
        Int4Bf16
            .share(&whole, [1, vocab * 2, 128], [0, 1])
            .is_none()
    );
    assert!(
        Screen
            .share(&parts[1], [1, vocab * 2, 128], [0, 1])
            .is_none()
    );
    assert!(Int4Bf16.share(&whole, [1, vocab, k], [vocab, 1]).is_none());
    // Overflowing serialized counts return None without panicking.
    for huge in [1u64 << (usize::BITS - 1), u64::MAX] {
        let bad = huge.to_le_bytes();
        assert_eq!(Int4Bf16.count(&bad), None);
        assert_eq!(Screen.count(&bad), None);
        assert!(Int4Bf16.split(&bad).is_none());
        let mut bad16 = [0u8; HEAD];
        bad16[..8].copy_from_slice(&bad);
        assert!(Int4Bf16.share(&bad16, [1, 1, RECORD], [0, 1]).is_none());
        assert!(Screen.share(&bad16, [1, 1, RECORD], [0, 1]).is_none());
    }
}
