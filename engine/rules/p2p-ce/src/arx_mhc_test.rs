use super::arx_mhc::{mhc_grid, mhc_scratch_bytes, ranges_disjoint};
use tessera_run::fuse::MhcKind;

#[test]
fn arx_mhc_sizing() {
    assert!(mhc_scratch_bytes(48) < (256 << 10));
    assert_eq!(mhc_grid(MhcKind::PostRms, 64, 5120, 48, 48), 48);
    assert!(ranges_disjoint(0x1000, 0x400, 0x1400, 0x400));
    assert!(!ranges_disjoint(0x1000, 0x800, 0x1400, 0x400));
}
