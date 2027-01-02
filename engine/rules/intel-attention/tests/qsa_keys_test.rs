//! Verifies Intel Xe2 native QSA block key preparation.

use std::path::Path;
use std::process::Command;

use tessera_gpukit::testing;
use tessera_intel_attention::testutil as harness;

const KEYS: &str = include_str!("../src/qsa_keys.kernel");

#[test]
fn prepares_whole_keys() {
    harness::prepares_whole_keys();
}

#[test]
fn prepares_ragged_keys() {
    harness::prepares_ragged_keys();
}

#[test]
fn prepares_exlr8_keys() {
    harness::prepares_exlr8_keys();
}

#[test]
fn prepares_split_mrope() {
    harness::prepares_split_mrope();
}

#[test]
fn prepares_expand_short_context() {
    harness::prepares_expand_short_context();
}

#[test]
fn emits_slm_tables() {
    harness::emits_slm_tables();
}

#[test]
fn table_port_bits() {
    harness::table_port_bits();
}

#[test]
fn fp8_nan_decode() {
    let Some(cc) = ["clang", "cc", "gcc"]
        .into_iter()
        .find(|c| Command::new(c).arg("--version").output().is_ok())
    else {
        eprintln!("no C compiler available, skipping FP8 NaN test");
        return;
    };
    let start = KEYS
        .find("static inline float qk_e4m3_to_f32(")
        .expect("FP8 decoder");
    let rest = &KEYS[start..];
    let end = rest.find("// End qk_e4m3_to_f32.").expect("decoder end");
    let decode = &rest[..end];
    let dir =
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("qsa-fp8-nan-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("main.c");
    let binary = dir.join("main");
    std::fs::write(
        &source,
        format!(
            r#"
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
typedef uint8_t uchar;
typedef uint32_t uint;
static inline uint as_uint(float f) {{ uint u; memcpy(&u, &f, 4); return u; }}
static inline float as_float(uint u) {{ float f; memcpy(&f, &u, 4); return f; }}
{decode}
int main(void) {{
    uint bits[12] = {{
        as_uint(qk_e4m3_to_f32(0x7fu)), as_uint(qk_e4m3_to_f32(0xffu)),
        as_uint(qk_e4m3_to_f32(0x38u)), as_uint(qk_e4m3_to_f32(0xb8u)),
        as_uint(qk_e4m3_to_f32(0x00u)), as_uint(qk_e4m3_to_f32(0x80u)),
        as_uint(qk_e4m3_to_f32(0x01u)), as_uint(qk_e4m3_to_f32(0x81u)),
        as_uint(qk_e4m3_to_f32(0x7du)), as_uint(qk_e4m3_to_f32(0xfdu)),
        as_uint(qk_e4m3_to_f32(0x7eu)), as_uint(qk_e4m3_to_f32(0xfeu)),
    }};
    return fwrite(bits, sizeof(bits), 1u, stdout) == 1u ? 0 : 1;
}}
"#
        ),
    )
    .unwrap();
    let cc_out = Command::new(cc)
        .args(["-std=c11", "-O2", "-ffp-contract=off"])
        .arg(&source)
        .arg("-o")
        .arg(&binary)
        .output()
        .unwrap();
    if !cc_out.status.success() {
        let _ = std::fs::remove_dir_all(&dir);
        panic!(
            "FP8 host compile failed: {}",
            String::from_utf8_lossy(&cc_out.stderr)
        );
    }
    let out = Command::new(&binary).output().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "FP8 host run failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let bits: Vec<u32> = out
        .stdout
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_ne_bytes)
        .collect();
    let want = [
        1.0f32,
        -1.0,
        0.0,
        -0.0,
        0.001_953_125,
        -0.001_953_125,
        416.0,
        -416.0,
        448.0,
        -448.0,
    ];
    assert_eq!(bits.len(), 2 + want.len());
    assert!(f32::from_bits(bits[0]).is_nan());
    assert!(f32::from_bits(bits[1]).is_nan());
    assert_eq!((bits[0], bits[1]), (0x7fc0_0000, 0xffc0_0000));
    for (got, exp) in bits[2..].iter().zip(want) {
        assert_eq!(*got, exp.to_bits());
    }
}

#[test]
fn runs_bf16_pinned() {
    harness::runs_bf16_pinned();
}

#[test]
fn row_overflow_host() {
    harness::row_overflow_host().unwrap();
}

#[test]
fn keys_parity_whole() {
    if testing::intel_requested() {
        testing::require_gpu();
        harness::keys_parity_whole(&harness::intel_settings());
    }
}

#[test]
fn keys_parity_ragged() {
    if testing::intel_requested() {
        testing::require_gpu();
        harness::keys_parity_ragged(&harness::intel_settings());
    }
}
