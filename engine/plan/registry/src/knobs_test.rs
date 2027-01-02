use crate::{Knob, Knobs, find_knob, register_knob};
use tessera_steps::{define_prefix, prefixed};

#[test]
fn knobs_and_prefixes() {
    assert_eq!(Knobs::split_flag("k:n=42").unwrap(), ("k", "n", 42));
    assert!(Knobs::split_flag("bad_spec").is_err());

    register_knob(Knob {
        kernel: "guest_test_k",
        name: "tile",
        least: 8,
        most: 64,
        default: Some(16),
        legacy_env: None,
        names: &[],
    });
    assert!(find_knob("guest_test_k", "tile").is_some());
    let mut k = Knobs::default();
    k.parse("guest_test_k:tile=16").unwrap();
    assert_eq!(k.get("guest_test_k", "tile"), Some(16));
    assert!(k.parse("guest_test_k:tile=128").is_err());

    let mut explicit = Knobs::default();
    explicit.parse("ranks:own_rows=12").unwrap();
    let merged = explicit.with_legacy(&[
        ("ranks:own_rows".into(), 16),
        ("ranks:split_rows".into(), 32),
    ]);
    assert_eq!(merged.rank_thresholds(), (12, 32));

    let def = define_prefix([("BLK_N", "16"), ("USE_X", "1")]).unwrap();
    assert!(def.contains("#define BLK_N 16\n#define USE_X 1\n#line 1\n"));
    assert!(define_prefix([("1bad", "2")]).is_err());
    let base: &'static str = "void f() {}";
    assert!(std::ptr::eq(prefixed("", base), base));
    assert_ne!(prefixed(&def, base), base);

    register_knob(Knob {
        kernel: "named_test_k",
        name: "mode",
        least: 0,
        most: 2,
        default: Some(0),
        legacy_env: None,
        names: &["off", "fast", "best"],
    });
    let mut nk = Knobs::default();
    nk.parse("named_test_k:mode=best").unwrap();
    assert_eq!(nk.get("named_test_k", "mode"), Some(2));
    assert_eq!(
        Knobs::split_flag("named_test_k:mode=fast").unwrap(),
        ("named_test_k", "mode", 1)
    );
    let err = nk.parse("named_test_k:mode=2").unwrap_err();
    assert!(err.contains("takes off, fast, best"), "{err}");
}

#[test]
fn scoped_plain_knobs() {
    for name in ["k", "only"] {
        register_knob(Knob {
            kernel: "scope_test",
            name,
            least: 1,
            most: 64,
            default: None,
            legacy_env: None,
            names: &[],
        });
    }
    let mut knobs = Knobs::default();
    for spec in [
        "scope_test:k=4",
        "scope_test:k=8,rows=1..4",
        "scope_test:k=16,chip=sm_121",
        "scope_test:k=32,rows=1..4,chip=sm_121",
        "scope_test:k=2,chip=applegpu_g15s",
        "scope_test:only=12,rows=0..8",
        "scope_test:only=24,chip=sm_121",
    ] {
        knobs.parse(spec).unwrap();
    }
    assert_eq!(
        (
            knobs.get("scope_test", "k"),
            knobs.get("scope_test", "only")
        ),
        (Some(4), None)
    );
    assert_eq!(knobs.resolved(), vec![("scope_test:k".into(), 4)]);
    for (rows, chip, want_k, want_only) in [
        (Some(2), "sm_120", Some(8), Some(12)),
        (Some(16), "sm_120", Some(4), None),
        (Some(2), "sm_121", Some(32), Some(24)),
        (Some(16), "sm_121", Some(16), Some(24)),
        (Some(2), "applegpu_g15s", Some(2), Some(12)),
        (None, "sm_120", Some(4), None),
        (None, "sm_121", Some(16), Some(24)),
    ] {
        let s = knobs.for_plan(rows, chip);
        assert_eq!(
            (s.get("scope_test", "k"), s.get("scope_test", "only")),
            (want_k, want_only),
            "{rows:?} {chip}"
        );
    }
    let scoped = knobs.for_plan(Some(2), "sm_121");
    assert_eq!(
        scoped.resolved(),
        vec![("scope_test:k".into(), 32), ("scope_test:only".into(), 24)]
    );
    assert_eq!(
        knobs.for_plan(Some(16), "sm_120").resolved(),
        vec![("scope_test:k".into(), 4)]
    );
    assert_eq!(knobs, scoped);
    let raw = serde_json::to_value(&scoped).unwrap();
    assert_eq!(raw, serde_json::to_value(&knobs).unwrap());
    assert_eq!(serde_json::from_value::<Knobs>(raw).unwrap(), knobs);
    let mut later = Knobs::default();
    later.parse("scope_test:k=6").unwrap();
    assert_eq!(
        knobs
            .then(&later)
            .for_plan(Some(2), "sm_121")
            .get("scope_test", "k"),
        Some(6)
    );
    assert_eq!(
        Knobs::split_flag("k:n=42,rows=1..4,chip=sm_121").unwrap(),
        ("k", "n", 42)
    );
    assert!(Knobs::split_flag("k:n=42,cols=3").is_err());
}

#[test]
fn lossy_knobs() {
    let list = crate::LOSSY_KNOBS;
    assert!(
        list.windows(2).all(|w| w[0] < w[1]),
        "LOSSY_KNOBS must be strictly sorted and deduplicated"
    );
    for name in [
        "a4",
        "a8",
        "fast_exp",
        "fast_exp2",
        "fast_sig",
        "fast_tanh",
        "fp8_q",
        "gqa_mx8",
        "int8_f16",
        "int8_min_rpe",
        "mla_mx8",
        "mx8_dual_ob",
        "mx8_tc",
        "mx8_tc_min_rpe",
        "mxint8_bf16_x",
        "pf_atomic_mix",
        "prefill_fp8",
        "prefill_fp8_min_rows",
        "qt_mx8",
        "x_mx8",
    ] {
        assert!(crate::is_lossy_knob(name), "expected {name} to be lossy");
    }
    for name in ["tile", "min_rows_per_expert", "router", "two_shot_bytes"] {
        assert!(!crate::is_lossy_knob(name), "expected {name} lossless");
    }
    let js_src = include_str!("../../../../frontend/command/src/tune/tune.js");
    let block = js_src
        .split_once("const LOSSY_KNOBS = new Set([")
        .expect("LOSSY_KNOBS in tune.js")
        .1
        .split_once("]);")
        .expect("LOSSY_KNOBS end in tune.js")
        .0;
    let js: Vec<&str> = block
        .lines()
        .filter_map(|l| {
            l.trim()
                .trim_end_matches(',')
                .strip_prefix('"')?
                .strip_suffix('"')
        })
        .collect();
    assert_eq!(
        js.as_slice(),
        list,
        "tune.js LOSSY_KNOBS drifted from registry"
    );
}

#[test]
fn own_sketch_knob() {
    assert_eq!(Knobs::default().own_sketch(), 0);
    let mut k = Knobs::default();
    k.parse("ranks:own_sketch=8").unwrap();
    assert_eq!(k.own_sketch(), 8);
    assert_eq!(k.rank_thresholds(), Knobs::default().rank_thresholds());
    assert!(k.parse("ranks:own_sketch=64").is_err());
    assert!(!k.own_sketch_bare());
    k.parse("ranks:own_sketch_bare=1").unwrap();
    assert!(k.own_sketch_bare());
}

#[test]
fn own_part8_knob() {
    assert!(!Knobs::default().own_part8());
    let mut k = Knobs::default();
    k.parse("ranks:own_part8=1").unwrap();
    assert!(k.own_part8());
    assert!(k.parse("ranks:own_part8=2").is_err());
}

#[test]
fn phase_knobs() {
    let mut k = Knobs::default();
    assert_eq!(
        (
            k.own_router_rows(),
            k.eager_rows(),
            k.phase_heavy(),
            k.phase_lane()
        ),
        (1024, 0, 0, 3)
    );
    for set in [
        "own_router_rows=2048",
        "eager_rows=2048",
        "phase_heavy=2",
        "phase_lane=1",
    ] {
        k.parse(&format!("ranks:{set}")).unwrap();
    }
    assert_eq!(
        (
            k.own_router_rows(),
            k.eager_rows(),
            k.phase_heavy(),
            k.phase_lane()
        ),
        (2048, 2048, 2, 1)
    );
    k.parse("ranks:own_router_rows=0").unwrap();
    assert_eq!(k.own_router_rows(), 0);
    assert!(k.parse("ranks:phase_lane=0").is_err());
    assert_eq!(k.npu_stay(""), None);
    k.parse("npu_stay:most_ms=5000").unwrap();
    k.parse("npu_stay:spin_us=0").unwrap();
    assert_eq!(k.npu_stay(""), Some([5000, 100, 30_000, 0]));
}
