use crate::abi::{self, Body, Layout};
use crate::layout::*;
use crate::{HEADERS, Header};
use std::io::Write;
use std::process::{Command, Stdio};
use tessera_gpukit::platform::{backend_of, rows};

/// Asserts that the compiler lays out `T` as Rust does.
fn check<T: Layout>(out: &mut String) {
    let Body::Struct(s) = T::DECL.body else {
        panic!("{:?} is no struct", T::DECL);
    };
    let name = s.name;
    let align = align_of::<T>();
    out.push_str(&format!(
        "static_assert(sizeof({name}) == {} && alignof({name}) == {align}, \"{name}\");\n",
        s.size
    ));
    for m in s.members {
        let (field, at) = (m.name, m.offset);
        out.push_str(&format!(
            "static_assert(__builtin_offsetof({name}, {field}) == {at}, \"{name}.{field}\");\n"
        ));
    }
}

fn hand(name: &str) -> &'static str {
    let found: Option<&Header> = HEADERS.iter().find(|h| h.name.ends_with(name));
    (found.unwrap().text)()
}

/// The host compiler reads `abi.h`. Without one, this skips.
#[test]
fn compiler_agrees() {
    let mut text = String::new();
    for cap in HEADERS.iter().filter_map(|h| h.cap) {
        text.push_str(&format!("#define {cap} 1\n"));
    }
    text.push_str(hand("types.h"));
    text.push_str(abi::text());
    text.push_str("namespace tessera {\n");
    check::<Ref>(&mut text);
    check::<Item>(&mut text);
    check::<Form>(&mut text);
    check::<Launch>(&mut text);
    check::<ConventionRef>(&mut text);
    check::<Fault>(&mut text);
    check::<Table>(&mut text);
    check::<Barrier>(&mut text);
    check::<Flag>(&mut text);
    check::<Lane>(&mut text);
    check::<Pool>(&mut text);
    check::<Counters>(&mut text);
    check::<PoolSet>(&mut text);
    check::<Kept>(&mut text);
    check::<KvTables>(&mut text);
    check::<Request>(&mut text);
    check::<Held>(&mut text);
    check::<StateTables>(&mut text);
    check::<LlmStep>(&mut text);
    check::<ImageStep>(&mut text);
    text.push_str("}\n");
    let args = ["-std=c++17", "-fsyntax-only", "-x", "c++", "-"];
    let child = Command::new("c++")
        .args(args)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let Ok(mut child) = child else {
        println!("no c++ here, skipped");
        return;
    };
    child
        .stdin
        .take()
        .unwrap()
        .write_all(text.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    let log = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{log}\n{text}");
}

#[test]
fn form_kinds_hold() {
    for pair in FORM_KINDS.windows(2) {
        assert_ne!(pair[0].1, pair[1].1, "{pair:?} share a code");
    }
    // `trellis.h` reads the first nine as one range.
    let trellis = |e: &&abi::Entry| e.0.starts_with("FORM_TRELLIS_K");
    let codes: Vec<u32> = FORM_KINDS.iter().filter(trellis).map(|e| e.1).collect();
    assert_eq!(codes[..9], [8, 9, 10, 11, 12, 13, 14, 15, 16]);
    assert_eq!(
        codes[9..],
        [
            23, 24, 25, 27, 28, 29, 30, 33, 34, 35, 36, 37, 43, 44, 45, 46, 47, 52, 54, 55, 56, 73,
            74
        ]
    );
    assert_eq!(
        form_kind("trellis_k0p75_q7x_rot"),
        form_kind("trellis_k0p75_q7x")
    );
    assert_eq!(form_kind("trellis_k1_q7x_rot"), form_kind("trellis_k1_q7x"));
    assert_eq!(
        form_kind("trellis_k1p25_q7x_rot"),
        form_kind("trellis_k1p25_q7x")
    );
    assert_eq!(form_kind("trellis_mix_pmul1x_f16"), 26);
    assert_eq!(form_kind("trellis_mix_pmul1x"), 38);
    assert_eq!(
        form_kind("trellis_k4_pmul1x_f16_rot"),
        form_kind("trellis_k4_pmul1x_f16")
    );
    assert_eq!(
        form_kind("trellis_k1p5_pmul1x_f16_rot"),
        form_kind("trellis_k1p5_pmul1x_f16")
    );
    assert_eq!(
        form_kind("trellis_k2p5_pmul1x_f16_rot"),
        form_kind("trellis_k2p5_pmul1x_f16")
    );
    for f in tessera_lower::form::LOADS.iter() {
        if dtype_code(f.name()) == BYTES {
            assert_ne!(form_kind(f.name()), 0, "no form_kind for {}", f.name());
        }
    }
    assert_eq!(form_kind("trellis_k4_rot"), form_kind("trellis_k4"));
}

/// Exhaustive 2^20 parity test for FP16/CVT `decode_q7x_e4m3x4`.
#[test]
fn q7x_cvt_exact() {
    const PMUL1X_1: u64 = 0x1375_5EC1;
    const PMUL1X_2: u64 = 0xF8D9_B559;
    const LUT_BYTES: [u8; 8] = [0xC4, 0xC0, 0xB8, 0x00, 0x38, 0x40, 0x44, 0x00];

    let prmt = |lo: u32, hi: u32, sel: u32| -> u32 {
        let src = (lo as u64) | ((hi as u64) << 32);
        let mut out = 0u32;
        for i in 0..4 {
            let idx = ((sel >> (4 * i)) & 0x7) as usize;
            out |= (((src >> (8 * idx)) & 0xFF) as u32) << (8 * i);
        }
        out
    };
    let f16_to_e4m3 = |h: u16| -> u8 {
        match h {
            0xC200 => 0xC4, // -3.0
            0xC000 => 0xC0, // -2.0
            0xBC00 => 0xB8, // -1.0
            0x0000 => 0x00, // +0.0
            0x3C00 => 0x38, // +1.0
            0x4000 => 0x40, // +2.0
            0x4200 => 0x44, // +3.0
            other => panic!("unexpected q7x f16 bits: 0x{other:04x}"),
        }
    };
    let sub_f16x2 = |a: u32, b: u32| -> u32 {
        // Exact subtraction for (1024 + c) - 1027 where c in 0..=6.
        let sub_one = |x: u16, y: u16| -> u16 {
            assert_eq!(y, 0x6403);
            let c = (x - 0x6400) as i32;
            match c - 3 {
                -3 => 0xC200,
                -2 => 0xC000,
                -1 => 0xBC00,
                0 => 0x0000,
                1 => 0x3C00,
                2 => 0x4000,
                3 => 0x4200,
                v => panic!("out-of-range q7x value: {v}"),
            }
        };
        (sub_one(a as u16, b as u16) as u32)
            | ((sub_one((a >> 16) as u16, (b >> 16) as u16) as u32) << 16)
    };

    let mut mismatches = 0u32;
    for state in 0u32..(1u32 << 20) {
        let x = state << 12;
        let w1 = ((x as u64 * PMUL1X_1) >> 32) as u32;
        let w2 = ((x as u64 * PMUL1X_2) >> 32) as u32;
        let r = prmt(w1, w2, 0x5410);
        let s = (r & 0x0909_0909) + ((r >> 1) & 0x0909_0909) + ((r >> 2) & 0x0909_0909);
        let c = (s + (s >> 3)) & 0x0707_0707;

        // Reference prmt LUT path.
        let t = c | (c >> 4);
        let want = prmt(0x00B8_C0C4, 0x0044_4038, prmt(t, 0, 0x4420));

        // New FP16/CVT path: decode_q7x_f16 + h2x2_e4m3x4.
        let h01 = sub_f16x2(prmt(c, 0x6464_6464, 0x4140), 0x6403_6403);
        let h23 = sub_f16x2(prmt(c, 0x6464_6464, 0x4342), 0x6403_6403);
        let got = u32::from_le_bytes([
            f16_to_e4m3(h01 as u16),
            f16_to_e4m3((h01 >> 16) as u16),
            f16_to_e4m3(h23 as u16),
            f16_to_e4m3((h23 >> 16) as u16),
        ]);

        // Also cross-check against scalar 6-bit popcount.
        let mut scalar = [0u8; 4];
        for (lane, slot) in scalar.iter_mut().enumerate() {
            let w = if lane >= 2 { w2 } else { w1 };
            let b = (if (lane & 1) != 0 { w >> 8 } else { w }) & 0x3F;
            *slot = LUT_BYTES[b.count_ones() as usize];
        }
        let ref_scalar = u32::from_le_bytes(scalar);
        if got != want || got != ref_scalar {
            mismatches += 1;
        }
    }
    assert_eq!(mismatches, 0, "decode_q7x_e4m3x4 bit mismatches over 2^20");
}

fn has(name: &str, arch: &str) -> bool {
    let feature = FEATURES.iter().find(|f| f.name == name).unwrap();
    let Some(sm) = arch.strip_prefix("sm_") else {
        return feature.gfx12 && arch.starts_with("gfx12");
    };
    let sm = 10 * sm.parse::<u32>().unwrap();
    match feature.sm {
        Sm::From(n) => sm >= n,
        Sm::Only(n) => sm == n,
        Sm::Never => false,
    }
}

/// Kernels and lowering agree on each chip's matrix tiles.
#[test]
fn matches_platform_rows() {
    let mut chips = 0;
    for row in rows().iter().filter(|r| backend_of(r) == "cuda") {
        for arch in &row.check {
            chips += 1;
            for (name, want) in [
                ("TESSERA_HAS_FP16_MMA", row.fp16_tile.is_some()),
                ("TESSERA_FP16_MMA_K4", row.fp16_tile == Some([8, 8, 4])),
                ("TESSERA_HAS_BF16", row.bf16_tile.is_some()),
                ("TESSERA_HAS_MXFP8_MMA", row.mxfp8_tile.is_some()),
            ] {
                assert_eq!(has(name, arch), want, "{name} on {arch}");
            }
        }
    }
    assert!(chips > 0);
}

crate::device_module!(two = Cuda("two.cu", "#include <tessera/1/core>\nint body;\n"; lanes = tessera_lower::Lanes::OneOf(&[32, 64])));

#[test]
fn text_takes_device_lanes() {
    for lanes in [32, 64] {
        assert!(two(lanes).starts_with(&format!("#define TESSERA_LANES {lanes}\n")));
    }
}

#[test]
#[should_panic(expected = "kernel supports one of [32, 64] lanes, not 16")]
fn text_rejects_unlisted_lanes() {
    two(16);
}
