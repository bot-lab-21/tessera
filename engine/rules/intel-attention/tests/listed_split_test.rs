//! Intel Xe2 SIMD16 split-K listed attention rule tests.

use tessera_intel_attention::testutil::{
    ListedCase, ListedStats, ListedVariant, listed_compile_gate, listed_helper_edges,
    listed_plan_gate, run_listed,
};

const PAGED_F32_W8: ListedVariant = ListedVariant {
    warps: 8,
    paged: true,
    out_bf16: false,
};
const PAGED_BF16_W8: ListedVariant = ListedVariant {
    warps: 8,
    paged: true,
    out_bf16: true,
};
const PAGED_F32_W4: ListedVariant = ListedVariant {
    warps: 4,
    paged: true,
    out_bf16: false,
};
const DENSE_BF16_W8: ListedVariant = ListedVariant {
    warps: 8,
    paged: false,
    out_bf16: true,
};

#[allow(clippy::too_many_arguments)]
fn mk(
    rows: usize,
    heads: usize,
    kv_heads: usize,
    keys: usize,
    picks: usize,
    seqs: usize,
    splits: usize,
    page: usize,
    ragged: bool,
    from_list: bool,
    sink_mode: usize,
    edge_mode: usize,
    seed: u32,
) -> ListedCase {
    ListedCase {
        rows,
        heads,
        kv_heads,
        keys,
        picks,
        seqs,
        splits,
        page,
        ragged,
        from_list,
        sink_mode,
        edge_mode,
        seed,
    }
}

fn verify(stats: &[ListedStats], tol: f64, tag: &str) {
    for (i, s) in stats.iter().enumerate() {
        assert!(s.checked > 0, "{tag}[{i}] empty check");
        assert_eq!(s.nan_mismatch, 0, "{tag}[{i}] nan mismatch: {s:?}");
        assert_eq!(s.rowinv_diff, 0, "{tag}[{i}] row invariance drift: {s:?}");
        assert!(s.max_abs <= tol, "{tag}[{i}] max_abs > {tol}: {s:?}");
    }
}

#[test]
fn plan_gate() {
    listed_plan_gate();
}

fn paged_cases() -> [ListedCase; 9] {
    [
        mk(8, 6, 2, 512, 256, 4, 8, 64, true, true, 0, 0, 0x101),
        mk(4, 6, 2, 512, 512, 2, 8, 64, true, true, 1, 0, 0x102),
        mk(4, 6, 2, 512, 515, 2, 8, 16, true, true, 2, 0, 0x103),
        mk(4, 6, 2, 512, 512, 2, 8, 64, true, false, 0, 0, 0x104),
        mk(4, 6, 2, 512, 512, 2, 8, 64, false, false, 1, 0, 0x105),
        mk(2, 4, 2, 512, 512, 2, 8, 64, true, true, 0, 1, 0x106),
        mk(2, 4, 2, 512, 512, 2, 8, 64, true, true, 0, 2, 0x107),
        mk(2, 4, 2, 512, 512, 2, 8, 64, true, true, 0, 3, 0x108),
        mk(2, 4, 2, 512, 512, 2, 8, 64, true, true, 1, 3, 0x109),
    ]
}

#[test]
fn host_parity_f32() {
    let cases = paged_cases();
    verify(
        &run_listed(&PAGED_F32_W8, &cases, None).unwrap(),
        1e-4,
        "paged_f32_w8",
    );
    let w4 = [mk(4, 6, 2, 512, 256, 2, 4, 64, true, true, 2, 0, 0x201)];
    verify(
        &run_listed(&PAGED_F32_W4, &w4, None).unwrap(),
        1e-4,
        "paged_f32_w4",
    );
}

#[test]
fn host_parity_bf16() {
    let cases = paged_cases();
    verify(
        &run_listed(&PAGED_BF16_W8, &cases, None).unwrap(),
        1e-3,
        "paged_bf16_w8",
    );
    let dense = [
        mk(4, 6, 2, 512, 256, 2, 8, 64, true, true, 0, 0, 0x301),
        mk(4, 6, 2, 512, 512, 2, 8, 64, true, false, 1, 0, 0x302),
    ];
    verify(
        &run_listed(&DENSE_BF16_W8, &dense, None).unwrap(),
        1e-3,
        "dense_bf16_w8",
    );
}

#[test]
fn host_helper_edges() {
    listed_helper_edges().unwrap();
}

#[test]
fn host_row_overflow() {
    let cases = [
        mk(2, 1, 1, 4, 4, 2, 2, 4, false, false, 0, 4, 0x501),
        mk(2, 1, 1, 4, 4, 2, 2, 4, false, false, 0, 6, 0x502),
    ];
    verify(
        &run_listed(&PAGED_F32_W8, &cases, None).unwrap(),
        1e-4,
        "row_overflow_paged",
    );
    verify(
        &run_listed(&DENSE_BF16_W8, &cases, None).unwrap(),
        1e-3,
        "row_overflow_dense",
    );
}

#[test]
fn host_infinite_scores() {
    let cases = [
        mk(4, 6, 2, 512, 512, 2, 8, 64, true, true, 1, 5, 0x601),
        mk(4, 6, 2, 512, 256, 2, 8, 64, true, true, 0, 5, 0x602),
    ];
    verify(
        &run_listed(&PAGED_F32_W8, &cases, None).unwrap(),
        1e-4,
        "inf_scores_f32",
    );
}

#[test]
fn ocloc_gate() {
    listed_compile_gate();
}

#[test]
fn positive_control() {
    let cases = [mk(4, 6, 2, 512, 256, 2, 8, 64, true, true, 0, 0, 0x401)];
    verify(
        &run_listed(&PAGED_F32_W8, &cases, None).unwrap(),
        1e-4,
        "ctrl_good",
    );
    let src = include_str!("../src/listed_split.kernel");
    let broken = src.replace(
        "uint d0 = (j * ILS_LANES + lane) << 1u;",
        "uint d0 = (j * ILS_LANES) << 1u;",
    );
    assert_ne!(broken, src);
    let bad = run_listed(&PAGED_F32_W8, &cases, Some(&broken)).unwrap();
    assert!(
        bad[0].max_abs > 0.05,
        "broken layout still matched: {bad:?}"
    );
}
