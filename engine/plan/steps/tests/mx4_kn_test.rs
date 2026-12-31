//! Tests for `mx4_kn` geometry and transpose math.

use tessera_codegen::form::named;
use tessera_steps::mx4_kn::{Mx4Kind, cs_plan, cs_req, req_of, spans_overlap};
use tessera_steps::{Slot, pack_shape};

#[test]
fn mx4_kn_reqs() {
    let (dims, shape) = pack_shape(&[4, 768, 1024], 4 * 768 * 1024);
    let w = Slot {
        buffer: 1,
        offset: 256,
        len: 4 * 768 * 1024,
        form: named("mxfp4").unwrap(),
        dims,
        shape,
    };
    assert_eq!(req_of(w).unwrap().bytes, 4 * 768 * 32 * 17);
    let mut bad = w;
    bad.shape[1] = 764;
    assert!(req_of(bad).is_none());
    assert!(spans_overlap(100, 50, 140, 20) && !spans_overlap(100, 50, 150, 20));
    assert!(!spans_overlap(100, 50, 120, 0));

    let (n, kb_n) = (16usize, 2usize);
    let lut = [
        0.0f32, 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.,
    ];
    let src: Vec<u8> = (0..n * kb_n * 17)
        .map(|i| {
            if i % 17 == 0 {
                125 + (i % 5) as u8
            } else {
                (i * 37 + 11) as u8
            }
        })
        .collect();
    let (mut dq, mut ds) = (vec![0u32; kb_n * 32 * (n / 8)], vec![0u8; kb_n * n]);
    for kb in 0..kb_n {
        for wi in 0..n / 8 {
            for lane in 0..32 {
                let mut q = 0u32;
                for j in 0..8 {
                    let b = src[((wi * 8 + j) * kb_n + kb) * 17 + 1 + lane / 2];
                    q |= (((b >> ((lane & 1) * 4)) & 0xF) as u32) << (j * 4);
                }
                dq[(kb * 32 + lane) * (n / 8) + wi] = q;
            }
            for j in 0..8 {
                ds[kb * n + wi * 8 + j] = src[((wi * 8 + j) * kb_n + kb) * 17];
            }
        }
    }
    for col in 0..n {
        let (mut want, mut got) = (0.0f32, 0.0f32);
        for ki in (0..kb_n * 32).step_by(7) {
            let xk = (ki as f32 + 1.0) * 0.1;
            let bo = (col * kb_n + ki / 32) * 17;
            let ns = (src[bo + 1 + (ki & 31) / 2] >> ((ki & 1) * 4)) & 0xF;
            want = (lut[ns as usize] * f32::from_bits((src[bo] as u32) << 23)).mul_add(xk, want);
            let nd = ((dq[ki * (n / 8) + col / 8] >> ((col & 7) * 4)) & 0xF) as usize;
            let s = f32::from_bits((ds[(ki / 32) * n + col] as u32) << 23);
            got = (lut[nd] * s).mul_add(xk, got);
        }
        assert_eq!(got.to_bits(), want.to_bits());
    }
}

#[test]
#[rustfmt::skip]
fn mx4_cs_codec() {
    let (dims, shape) = pack_shape(&[4, 576, 5120], 4 * 576 * 5120);
    let mut wp = Slot { buffer: 1, offset: 0, len: 4 * 576 * 5120, form: named("mxfp4p").unwrap(), dims, shape };
    assert_eq!(cs_req(wp).map(|r| (r.kind, r.bytes)), Some((Mx4Kind::Cs, 4 * 576 * 160 * 17)));
    wp.form = named("mxfp4").unwrap();
    assert!(cs_req(wp).is_none());
    let (a_s, o_s) = cs_plan(100, 5120, 576, [0, 465_920, 40_960, 5_120]).unwrap();
    let (a_l, o_l) = cs_plan(64, 576, 5120, [500, 33_000, 3_000, 364]).unwrap();
    assert_eq!((o_s, a_s % 16, o_l, a_l % 16), (40_960, 0, 3_000, 0));
    assert_eq!(a_l, (((64 * 576 * 6 + 3) & !3) + ((3_000 * 5 + 3) & !3)) * 4);
    assert!(a_s < 100 * 5120 * 18 / 3 && a_l < 64 * 576 * 160 / 4);
    assert!(cs_plan(16, 5120, 1536, [0, 75_000, 6_000, 920]).is_some());
    assert!(cs_plan(4, 512, 576, [0, 0, 0, 2048]).is_none() && cs_plan(4, 512, 128, [2048, 0, 0, 0]).is_none() && cs_plan(4, 512, 576, [1, 0, 0, 0]).is_none());
    let cap = (1u32 << 22) - 1;
    assert_eq!(cs_plan(1024, 5120, 5120, [0, 0, cap + 100, 5_242_880 - cap - 100]).unwrap().1, cap);
    for base in [0u8, 1, 0x7A, 0x7F, 0xFC, 0xFD, 0xFE, 0xFF] {
        let b4 = u32::from(base) * 0x0101_0101u32;
        for m0 in 0..16u32 {
            for m1 in 0..16u32 {
                let d_max = (0..4).map(|j| ((m0 >> j) & 1) + (((m1 >> j) & 1) << 1)).max().unwrap();
                if u32::from(base) + d_max > 255 { continue; }
                let v = b4 + ((m0 * 0x0020_4081) & 0x0101_0101) + ((m1 * 0x0040_8102) & 0x0202_0202);
                for (j, &b) in v.to_le_bytes().iter().enumerate() { assert_eq!(b, base + (((m0 >> j) & 1) + (((m1 >> j) & 1) << 1)) as u8); }
            }
        }
    }
}
