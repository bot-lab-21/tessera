//! Pin forms by path, and expert-split sizes.

use crate::form::Pins;
use tessera_steps::Share;
use tessera_steps::form::{BF16_FORM, F32_FORM, named};

#[test]
fn expert_split_sizes() {
    let (out, inp) = (128usize, 256usize);
    let mut pins = Pins::default().pin("w", named("trellis_mix").unwrap());
    std::sync::Arc::make_mut(&mut pins.mixed).insert("w".into(), vec![2, 2, 3, 4]);
    let size = |first| {
        let share = Share {
            axis: 0,
            first,
            count: 2,
            whole: 4,
            inner: out * inp,
            outer_axis: None,
        };
        pins.mixed_bytes("w", Some(share), &[2, out, inp]).unwrap()
    };
    // Widths 3 + 4 against 2 + 2: three more bits.
    assert_eq!(size(2) - size(0), out * inp / 8 * 3);
}

#[test]
fn scoped_pins_share_widths() {
    let mut pins = Pins::default();
    std::sync::Arc::make_mut(&mut pins.mixed).insert("w".into(), vec![2; 4]);
    let scoped = pins.at("layer.0");
    assert!(std::sync::Arc::ptr_eq(&pins.mixed, &scoped.mixed));
}

#[test]
fn act_dtypes_parse_overlay() {
    use crate::form::{ActDtype, ActDtypes};
    let all = ActDtypes::parse("fp4").unwrap();
    assert_eq!((all.dense, all.moe), (ActDtype::Fp4, ActDtype::Fp4));
    assert_eq!(all.format_spec(), "fp4");
    let scoped = ActDtypes::parse("moe=fp4,dense=int8").unwrap();
    assert_eq!((scoped.dense, scoped.moe), (ActDtype::Int8, ActDtype::Fp4));
    assert_eq!(scoped.format_spec(), "dense=int8,moe=fp4");
    let overlaid = ActDtypes::parse("fp8")
        .unwrap()
        .overlay(ActDtypes::parse("moe=fp4").unwrap());
    assert_eq!(
        (overlaid.dense, overlaid.moe),
        (ActDtype::Fp8, ActDtype::Fp4)
    );
    assert!(ActDtypes::parse("other=fp4").is_err());
    assert!(ActDtypes::parse("bogus").is_err());
}

#[test]
fn pins_match_paths() {
    use tessera_graph::PathSeg::{Field, Index};
    let path = |s: &str| -> Vec<tessera_graph::PathSeg> {
        let seg = |p: &str| p.parse().map_or(Field(p.into()), Index);
        s.split('.').map(seg).collect()
    };
    let pins = Pins::all(BF16_FORM)
        .pin("embed", F32_FORM)
        .pin("layers.*.ln*", F32_FORM)
        .pin("layers.1.*", BF16_FORM);
    let form = |p: &str| pins.form(&path(p)).name();
    assert_eq!(form("embed"), "f32");
    assert_eq!(form("layers.0.ln1"), "f32");
    assert_eq!(form("layers.0.q"), "bf16");
    assert_eq!(form("layers.1.ln1"), "bf16", "the last pin wins");
    assert_eq!(form("norm"), "bf16");
    assert_eq!(Pins::default().form(&path("layers.0.q")).name(), "f32");
    // Pins round trip through their names.
    let text = serde_json::to_string(&pins).unwrap();
    assert_eq!(serde_json::from_str::<Pins>(&text).unwrap(), pins);
}
