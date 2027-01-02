//! Launch-bound and knob-range checks.

use tessera_cuda_trellis_relu2 as _;

#[test]
fn knobs_and_bounds() {
    let mut kn = tessera_lower::Knobs::default();
    for (k, v) in [
        ("cuda_picked_mxfp4:evict", 3),
        ("cuda_picked_mxfp4:bf16_narrow_n", 1025),
        ("cuda_picked_mxfp4:bf16_tc", 2),
        ("cuda_picked_mxfp4:grp_bm", 3),
        ("cuda_picked_mxfp4:grp_bm", 33),
        ("cuda_picked_mxfp4:grp_bn128", 2),
    ] {
        assert!(kn.set(k, v).is_err());
    }
}

#[test]
fn picked_mxfp4_rejects_wrap() {
    use crate::picked_mxfp4 as pm;
    assert!(pm::check_bounds(0, 64, 32, 4, 64, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, 0, 32, 4, 64, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, 64, 0, 4, 64, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, 64, 48, 4, 64, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, 64, 32, 0, 64, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, 64, 32, 4, 0, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, 64, 32, 4, 64, 0, 0, 0).is_none());
    assert!(pm::check_bounds(8, 64, 32, 4, 64, 0, 3, 0).is_none());
    assert!(pm::check_bounds(8, 64, 32, 4, 64, 1, 1, 0).is_none());
    assert!(pm::check_bounds(pm::MAX_ROWS + 1, 64, 32, 4, 64, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, pm::MAX_N + 1, 32, 4, pm::MAX_N + 1, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, 64, pm::MAX_K + 1, 4, 64, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, 64, 32, 4, 64, 0, 1, 1usize << 32).is_none());
    assert!(pm::check_bounds(8, 4096, 8192, 256, 4096, 0, 8, 0).is_some());
    assert!(pm::check_bounds(512, 8192, 4096, 32, 8192, 0, 1, 64).is_some());
    assert_eq!(pm::max_tiles(16, 4), Some(9));
    assert_eq!(pm::max_tiles(16, 256), Some(16));
    assert!(pm::meta_len(512, 32).is_some());
    assert!(pm::meta_len(512, 2048).is_some());
}
