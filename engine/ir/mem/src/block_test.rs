use crate::block::{
    INT2_G32, INT4_G32, INT4_G128, INT8_G16, INT8_G64, INT8_G128, MXFP4, MXFP8, MXINT8, NVFP4,
    NVFP4_G16, Q4_0, Q8_0, join_nvfp4,
};
use crate::form::Form;

/// Each form keeps `data` within a share of its largest.
#[test]
fn blocks_round_trip() {
    let data: Vec<f32> = (0..128)
        .map(|i| ((i * 37) % 23) as f32 * 0.01 - 0.1)
        .collect();
    let forms: [&dyn Form; 13] = [
        &Q8_0, &Q4_0, &NVFP4, &NVFP4_G16, &MXFP8, &MXINT8, &MXFP4, &INT4_G32, &INT4_G128,
        &INT2_G32, &INT8_G16, &INT8_G64, &INT8_G128,
    ];
    // Each form's share, in the order of `forms`.
    let shares = [
        0.005, 0.07, 0.17, 0.17, 0.07, 0.01, 0.17, 0.07, 0.07, 0.35, 0.005, 0.005, 0.005,
    ];
    for (form, share) in forms.into_iter().zip(shares) {
        let (back, name) = (form.roundtrip(&data), form.name());
        let top = data.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        for (x, y) in data.iter().zip(&back) {
            assert!((x - y).abs() <= top * share, "{name}: {x} came back {y}");
        }
        let bytes = form.pack(&data);
        assert_eq!(bytes.len(), form.bytes(128));
        // A dot matches the plain sum over the unpacked elements.
        let x: Vec<f32> = (0..128).map(|i| (i % 7) as f32 - 3.0).collect();
        let want: f32 = (0..128).map(|i| x[i] * form.unpack(&bytes, i)).sum();
        let got = form.dot(&x, &bytes, 0);
        assert!((got - want).abs() <= 1e-4, "{name}: {got} for {want}");
    }
    let b64: [&dyn Form; 7] = [&Q8_0, &Q4_0, &NVFP4, &NVFP4_G16, &MXFP8, &MXINT8, &MXFP4];
    assert_eq!(b64.map(|f| f.bytes(64)), [68, 36, 40, 36, 66, 66, 34]);
    assert_eq!((INT4_G128.bytes(128), Q4_0.elements(36)), (66, 64));
    assert_eq!((NVFP4.offset(32), NVFP4.offset(0)), (22, 0));
    assert_eq!((NVFP4_G16.offset(32), NVFP4_G16.offset(0)), (18, 0));
}

/// Each value's bits, so NaN and -0.0 compare exactly.
pub(crate) fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// A part decodes as the same elements of the whole.
pub(crate) fn same_part(
    form: &dyn Form,
    bytes: &[u8],
    [outer, whole, inner]: [usize; 3],
    [first, count]: [usize; 2],
) {
    let part = form
        .share(bytes, [outer, whole, inner], [first, count])
        .unwrap();
    for o in 0..outer {
        for i in 0..count * inner {
            let at = (o * whole + first) * inner + i;
            let got = form.unpack(&part, o * count * inner + i);
            assert_eq!(got, form.unpack(bytes, at), "{} element {at}", form.name());
        }
    }
}

#[test]
fn shares_round_trip() {
    let data: Vec<f32> = (0..256)
        .map(|i| ((i * 37) % 23) as f32 * 0.01 - 0.1)
        .collect();
    for form in [
        &Q8_0 as &dyn Form,
        &Q4_0,
        &NVFP4,
        &NVFP4_G16,
        &MXFP8,
        &INT4_G32,
    ] {
        let bytes = form.pack(&data);
        same_part(form, &bytes, [2, 4, 32], [1, 2]);
        same_part(form, &bytes, [4, 2, 32], [1, 1]);
        // Half a block is no part.
        assert!(form.share(&bytes, [16, 2, 8], [1, 1]).is_none());
    }
    let a: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.05).collect();
    let b: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.12).collect();
    let (pa, pb) = (NVFP4.pack(&a), NVFP4.pack(&b));
    let same = join_nvfp4(&[pa.clone(), pa.clone()]);
    assert_eq!(&same[4..pa.len()], &pa[4..]);
    let mixed = join_nvfp4(&[pa.clone(), pb.clone()]);
    let want: Vec<f32> = NVFP4
        .unpack_all(&pa)
        .into_iter()
        .chain(NVFP4.unpack_all(&pb))
        .collect();
    for (got, exp) in NVFP4.unpack_all(&mixed).into_iter().zip(want) {
        assert!((got - exp).abs() <= 0.15, "{got} vs {exp}");
    }
}

#[test]
fn pack_and_dot_edges() {
    use crate::block::{FP8_G128, INT2_G128, Nibble};

    let forms: &[&dyn Form] = &[
        &Q8_0, &Q4_0, &NVFP4, &NVFP4_G16, &MXFP8, &MXFP4, &INT4_G32, &INT4_G128, &INT2_G32,
        &INT2_G128, &FP8_G128, &INT8_G16, &INT8_G64, &INT8_G128, &MXINT8,
    ];
    // Zero blocks must unpack to zero for every code bias.
    let zeros = vec![0.0f32; 128];
    for &form in forms {
        let packed = form.pack(&zeros);
        for i in 0..128 {
            assert_eq!(form.unpack(&packed, i), 0.0, "{} zero {i}", form.name());
        }
        let dot = form.dot(&zeros, &packed, 0);
        assert_eq!(dot, 0.0, "{} zero dot", form.name());
    }
    // Partial trailing blocks and non-zero block offsets match unpack.
    let data: Vec<f32> = (0..165)
        .map(|i| ((i * 53) % 29) as f32 * 0.05 - 0.7)
        .collect();
    let x: Vec<f32> = (0..165).map(|i| ((i * 19) % 11) as f32 - 5.0).collect();
    for &form in forms {
        let packed = form.pack(&data);
        let at = form.block();
        let tail = &x[at..];
        let want: f32 = tail
            .iter()
            .enumerate()
            .map(|(i, xi)| xi * form.unpack(&packed, at + i))
            .sum();
        let (got, name) = (form.dot(tail, &packed, at), form.name());
        assert!(
            (got - want).abs() <= 1e-3,
            "{name} offset tail: {got} vs {want}"
        );
    }
    // Symmetric nibble scale preserves first-occurrence sign on ties.
    use crate::block::Encode;
    assert!(Nibble::scale(&[2.0, -2.0, 0.5]) < 0.0);
    assert!(Nibble::scale(&[-2.0, 2.0, 0.5]) > 0.0);
    // MXINT8 codes: infinities saturate to +-127, NaN packs zero.
    let mut edge = vec![0.25f32; 64];
    edge[..3].copy_from_slice(&[f32::NEG_INFINITY, f32::INFINITY, f32::NAN]);
    edge[32..].fill(f32::NAN);
    let packed = MXINT8.pack(&edge);
    let codes: Vec<u8> = [&packed[1..33], &packed[34..66]].concat();
    assert!(!codes.contains(&0x80), "mxint8 code -128");
    assert_eq!(&codes[..3], &[0x81, 0x7F, 0x00]);
    assert!(codes[32..].iter().all(|&c| c == 0), "mxint8 NaN block");
}

#[test]
fn nvfp4p_and_w4a8p_roundtrip() {
    use crate::nvfp4p::{NVFP4P, from_blocks, tensor_scale};
    use crate::{block::NVFP4, w4a8p::W4A8P};
    let data: Vec<f32> = (0..130 * 256)
        .map(|i| (((i * 19 + 7) % 97) as f32 - 48.0) / 32.0)
        .collect();
    let nv = NVFP4P.pack(&data);
    assert!(NVFP4P.fits(data.len(), &nv) && NVFP4P.count(&nv) == Some(data.len()));
    assert_eq!(NVFP4P.unpack_all(&nv), NVFP4.roundtrip(&data));
    let xs = &data[..256];
    assert!((NVFP4P.dot(xs, &nv, 256) - NVFP4.dot(xs, &NVFP4.pack(&data), 256)).abs() < 1e-5);
    let cut = NVFP4P.share(&nv, [2, 65, 256], [5, 10]).unwrap();
    assert!(NVFP4P.count(&cut) == Some(5120) && tensor_scale(&cut) == tensor_scale(&nv));
    let mut raw = NVFP4.pack(&data[..256]);
    for ts in [0.00317f32, 0.00012345] {
        raw[..4].copy_from_slice(&ts.to_le_bytes());
        let s = from_blocks(&raw[4..], Some(ts)).unwrap();
        assert!(tessera_graph::E4M3::from(ts).to_f32() != ts && tensor_scale(&s) == Some(ts));
        assert_eq!(NVFP4P.unpack_all(&s), NVFP4.unpack_all(&raw));
    }
    // Legacy zero-padded header fails loudly.
    let mut legacy = from_blocks(&raw[4..], None).unwrap();
    legacy[32..36].fill(0);
    assert!(tensor_scale(&legacy).is_none() && !NVFP4P.fits(256, &legacy));
    assert!(NVFP4P.share(&legacy, [1, 1, 256], [0, 1]).is_none());
    for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
        assert!(from_blocks(&raw[4..], Some(bad)).is_err());
    }
    let zeros = NVFP4P.pack(&[0.0; 16]);
    assert!(NVFP4P.fits(16, &zeros) && tensor_scale(&zeros) == Some(1.0));
    let w4 = W4A8P.pack_shape(&[130, 256], &data);
    assert!(W4A8P.fits_shape(&[130, 256], &w4) && W4A8P.bytes_shape(&[130, 256]) == w4.len());
    let back = W4A8P.unpack_all(&w4);
    assert!(back.len() == data.len() && back[33155] == W4A8P.unpack(&w4, 33155));
    let dot: f32 = xs.iter().zip(&back[33024..33280]).map(|(a, b)| a * b).sum();
    assert!((W4A8P.dot(xs, &w4, 33024) - dot).abs() < 1e-4);
    assert_eq!(crate::form::named("w4a8_g128p"), Some(&W4A8P as &dyn Form));
}
