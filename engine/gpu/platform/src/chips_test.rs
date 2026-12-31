use crate::chips::chip;

#[test]
fn chips_match_tiers() {
    let apple = |name: &str| chip("metal", "", name).map(|c| (c.units, c.bandwidth));
    assert_eq!(apple("Apple M4 Pro"), Some((Some(20), 273e9)));
    assert_eq!(apple("Apple M4 Max"), Some((Some(40), 546e9)));
    assert_eq!(apple("Unknown GPU"), None);
    let intel = |arch: &str| chip("intel", arch, "").map(|c| c.bandwidth);
    assert_eq!(intel("0xe22f"), Some(608e9));
    assert_eq!(intel("0xe210"), None);
    let ax = chip("ax8860", "neutron-v7", "AX8860P").map(|c| (c.units, c.bandwidth));
    assert_eq!(ax, Some((Some(4), 240e9)));
}
