//! Tests for the fused Intel consumers and residency.

use super::fused::{
    FUSED_ADD_NORM, FUSED_HC_POST, HC_POST_BF16_ENTRY, HC_POST_ENTRY, ONE_SHOT_MAX, SCHED_FAST_OS,
    SCHED_FAST_SYNC, SCHED_LEAN_SUM, SUM_NORM_BF16_ENTRY, SUM_NORM_ENTRY, VERIFY_ONE_SHOT_MAX,
    ack_offset, area_bytes, fast_sched, fast_sync_sched, fused_by_wire, intel_sched, intel_source,
    lean_sched, norm_flags, report_path, resident_payload, resident_ranges, sched_kind, source,
    sum_plan, touched_ranges,
};
use super::{LARGE_GRID, MAX_BYTES, Schedule, pick, resolve_knobs, resolved_grids};
use tessera_gpukit::backend::Backend as Gpu;
use tessera_lower::Knobs;
use tessera_mem::DType;

#[test]
fn intel_only_entries() {
    let (i, c) = (intel_source(), source());
    let all = [
        SUM_NORM_ENTRY,
        SUM_NORM_BF16_ENTRY,
        HC_POST_ENTRY,
        HC_POST_BF16_ENTRY,
    ];
    for e in all {
        assert!(i.contains(e) && !c.contains(e));
    }
    assert!(i.contains("#ifdef P2P_INTEL") && !i.contains("add4(r, r * wv)"));
    assert!(i.contains("plus_one ? (r + r * wv) : (r * wv)"));
}

#[test]
fn wire_picks_the_kernel() {
    let both = (Some("sum_norm"), Some("sum_norm_bf16"));
    for (w, want) in [
        (DType::F32, Some(&"sum_norm")),
        (DType::Bf16, Some(&"sum_norm_bf16")),
        (DType::F16, None),
        (DType::Fp8, None),
    ] {
        assert_eq!(fused_by_wire(&both.0, &both.1, w), want);
    }
    let (m, h) = (None, Some("hc_post_bf16"));
    assert_eq!(fused_by_wire(&m, &h, DType::F32), None);
    assert_eq!(fused_by_wire(&m, &h, DType::Bf16), Some(&"hc_post_bf16"));
    (0..4u32).for_each(|b| assert_eq!(norm_flags(b & 1 != 0, b & 2 != 0), b));
}

#[test]
fn resident_ranges_align() {
    let (nr, area, payload) = (4u32, area_bytes(4), resident_payload(ONE_SHOT_MAX));
    let touched = touched_ranges(nr, payload);
    let touched_bytes: usize = touched.iter().map(|&(_, l)| l).sum();
    let page4k = resident_ranges(nr, payload, 4096);
    assert_eq!(page4k.iter().map(|&(_, l)| l).sum::<usize>(), touched_bytes);
    let ack = ack_offset(nr);
    for page in [4 * 1024, 64 * 1024, 2 * 1024 * 1024] {
        let ranges = resident_ranges(nr, payload, page);
        assert!(!ranges.is_empty());
        assert!(ranges.windows(2).all(|p| p[0].0 + p[0].1 < p[1].0));
        for &(off, len) in &ranges {
            assert_eq!((off % page, len % page), (0, 0));
            assert!(off + len <= area.next_multiple_of(page));
        }
        for &(off, len) in &touched {
            assert!(ranges.iter().any(|&(a, l)| a <= off && off + len <= a + l));
        }
        let whole = resident_ranges(nr, MAX_BYTES, page);
        assert!(whole.len() < touched.len());
        assert!(whole.iter().any(|&(a, l)| a <= ack && ack + 4096 <= a + l));
    }
}

#[test]
fn one_shot_select() {
    let (c, d) = (ONE_SHOT_MAX, Knobs::default());
    for (a, s, g, r, b, cap, want) in [
        (true, 0, 1, 4, c, c, (4, 1)),
        (true, 0, 1, 4, c + 1, c, (2, 1)),
        (true, 0, 1, 4, 5120, 0, (2, 1)),
        (true, 0, LARGE_GRID, 4, 5120, c, (4, 1)),
        (true, 2, 1, 4, 5120, c, (4, 1)),
        (true, 2, 1, 4, c + 1, c, (2, 1)),
        (true, 0, 1, 8, 5120, c, (2, 1)),
        (false, 0, 1, 4, 5120, c, (0, 1)),
    ] {
        assert_eq!(intel_sched(a, s, g, r, b, cap), want);
    }
    assert_eq!(resolve_knobs(&d, "sm_121").one_shot_max, c);
    assert_eq!(
        resolve_knobs(&d, "0xe223").one_shot_max,
        VERIFY_ONE_SHOT_MAX
    );
    let mut k = Knobs::default();
    k.parse("p2p_sum:one_shot_max_bytes=16384").unwrap();
    assert_eq!(resolve_knobs(&k, "0xe223").one_shot_max, c);
}

#[test]
fn fast_oneshot_audit() {
    let p = |k: &Knobs, chip, b, l, f, s| {
        let r = resolve_knobs(k, chip);
        let (sc, g) = pick(b, b, 4, Schedule::Auto, r.cross);
        let (sc, g) = intel_sched(true, sc, g, 4, b, r.one_shot_max);
        let g = [g, resolved_grids(&r, 32).0][usize::from(g > 1)];
        let sc = lean_sched(sc, g, r.lean_sum && l);
        let sc = fast_sched(sc, g, 4, r.p2p_fast && f);
        (fast_sync_sched(sc, g, 4, r.p2p_fast_sync && s), g)
    };
    let (k, lean, f0) = (Knobs::default(), 4 | SCHED_LEAN_SUM, 4 | SCHED_FAST_OS);
    let (fast, b70) = (lean | SCHED_FAST_OS, resolve_knobs(&k, "0xe223"));
    let sync = fast | SCHED_FAST_SYNC;
    assert!(b70.lean_sum && b70.p2p_fast && b70.p2p_fast_sync && b70.hc_post_sum);
    for chip in ["0xe20b", "sm_121", "sm_120", "gfx942"] {
        let r = resolve_knobs(&k, chip);
        assert!(!r.lean_sum && !r.p2p_fast && !r.p2p_fast_sync && r.hc_post_sum);
    }
    for b in [5120, 16384, 20480, 40960, 81920] {
        assert_eq!(p(&k, "0xe223", b, true, true, true), (sync, 1));
        assert_eq!(p(&k, "0xe223", b, true, true, false), (fast, 1));
        assert_eq!(p(&k, "0xe223", b, true, false, true), (lean, 1));
        assert_eq!(p(&k, "0xe223", b, false, true, true), (f0, 1));
        let g = [1, LARGE_GRID][usize::from(b >= 24 << 10)];
        let want = [(2, g), (4, 1)][usize::from(b <= ONE_SHOT_MAX)];
        assert_eq!(p(&k, "0xe20b", b, true, true, true), want);
        let sp = sum_plan(&k, "0xe223", Gpu::Intel, 4, b / 2, DType::Bf16, true);
        assert_eq!(sp, (4, 1));
    }
    for (s, g, r) in [(4, 2, 4), (4, 1, 2), (2, 1, 4)] {
        assert_eq!(fast_sched(s, g, r, true), s);
    }
    for (s, g, r) in [(lean, 1, 4), (f0, 1, 4), (fast, 2, 4), (fast, 1, 2)] {
        assert_eq!(fast_sync_sched(s, g, r, true), s);
    }
    let mut ov = Knobs::default();
    for s in "intel_lean_sum=0 intel_p2p_fast=0 intel_p2p_fast_sync=0".split(' ') {
        ov.parse(&format!("p2p_sum:{s}")).unwrap();
    }
    let r = resolve_knobs(&ov, "0xe223");
    assert!(!r.lean_sum && !r.p2p_fast && !r.p2p_fast_sync && r.hc_post_sum);
}

#[test]
fn report_codes_distinct() {
    let mut all = 0u64;
    let kinds = (0..=4u32)
        .map(sched_kind)
        .chain([FUSED_ADD_NORM, FUSED_HC_POST]);
    let kinds: Vec<u64> = kinds.collect();
    for once in [true, false] {
        for io in [false, true] {
            for w in [DType::F32, DType::Bf16, DType::F16, DType::Fp8] {
                for &kind in &kinds {
                    assert_eq!(report_path(&mut all, 0, kind, io, w, 1, 64), once);
                }
            }
        }
    }
    assert_eq!(all.count_ones(), 56);
}

#[test]
fn p2p_bounds_before_use() {
    let c = source();
    let def = c.find("#define P2P_BOUNDS").expect("P2P_BOUNDS defined");
    let first = c.find("P2P_BOUNDS void").expect("P2P_BOUNDS used");
    assert!(
        def < first,
        "P2P_BOUNDS used before its #define in the CUDA P2P source"
    );
}

#[test]
fn ce_drains_every_hit() {
    let mut drains = 0;
    for (hit, expected) in [(true, 1), (true, 2), (false, 2), (true, 3)] {
        let result = super::fused::finish_ce(hit, || {
            drains += 1;
            Ok(())
        });
        assert_eq!(result.unwrap(), hit);
        assert_eq!(drains, expected);
    }
    let mut g = Knobs::default();
    g.parse("p2p_sum:grid=2").unwrap();
    g.parse("p2p_sum:collect_grid=4").unwrap();
    assert_eq!(
        sum_plan(&g, "sm_120", Gpu::Cuda, 4, 1 << 20, DType::Bf16, true),
        (3, 4)
    );
    assert_eq!(
        sum_plan(&g, "0xe223", Gpu::Intel, 4, 1 << 20, DType::Bf16, true),
        (3, 2)
    );
}
