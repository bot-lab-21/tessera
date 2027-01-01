//! Plans, compiles, host parity and card parity.

use tessera_gpukit::{Platform, testing};
use tessera_intel_relu2::testutil::{OFF, Product, card, four_cards, host};
use tessera_rules as _;

/// Launch sizes from one user to a long prompt piece.
const ROWS: [usize; 6] = [1, 2, 16, 64, 512, 2048];

#[test]
fn chip_takes_both() {
    for bf16 in [false, true] {
        let [up, down] = four_cards(512, bf16);
        for p in [
            up,
            Product { clamp: true, ..up },
            Product { n: 4096, ..up },
            Product { skip: 8, ..up },
            down,
        ] {
            let text = p.text_in(&p.plan(1, None)).expect("a step");
            for rows in ROWS {
                let plan = p.plan(rows, None);
                assert_eq!(plan.steps.len(), 1, "{p:?} at {rows} rows");
                assert_eq!(p.text_in(&plan), Some(text), "{p:?} at {rows} rows");
                assert!(p.step(&p.plan(rows, Some(OFF))).is_none(), "{p:?}");
            }
        }
        // The passes that the card test times.
        for p in [Product { clamp: true, ..up }, down] {
            assert_eq!(p.sheets(8, 1, None).steps.len(), 8, "{p:?}");
        }
    }
}

#[test]
fn repeat_and_bf16() {
    host::zero_repeat_rejected();
    host::bf16_snan_preserved();
    host::bf16_relu_square();
}

#[test]
fn rows_agree() {
    host::rows_agree();
}

#[test]
fn others_keep_theirs() {
    let sides = four_cards(512, true);
    let mut chips = Platform::presets();
    let at = chips.iter().position(|c| c.arch == "0xe223");
    let mut near = chips.swap_remove(at.expect("a preset"));
    for (chip, p) in chips.iter().flat_map(|c| sides.map(|p| (c, p))) {
        for knob in [None, Some("intel_picked_mxfp4:on=1")] {
            let plan = p.plan_on(chip.clone(), [1, 16], knob);
            assert!(p.step(&plan).is_none(), "{}", chip.arch);
        }
    }
    near.arch = "0xe20b".into();
    for p in sides {
        assert!(p.step(&p.plan_on(near.clone(), [1, 16], None)).is_none());
        // Too many inputs, no whole part, or an odd start.
        let deep = Product {
            mix: true,
            k: 4096,
            ..p
        };
        let odd = Product { k: 640, ..p };
        let askew = Product { skip: 4, ..p };
        for p in [deep, odd, askew] {
            assert!(p.step(&p.plan(1, None)).is_none(), "{p:?}");
        }
    }
}

#[test]
fn no_spills() {
    host::compile_gate();
}

#[test]
fn card_agrees() {
    if testing::intel_requested() {
        testing::require_gpu();
        card::rows_agree();
        card::clamp_agrees();
        card::experts_agree();
        card::print_distances();
        card::print_times();
    }
}
