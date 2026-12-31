//! Dense Metal trellis decode, prefill, and Hadamard fusion parity.

use tessera_codegen::trellis::{INPUT_SIDE, packed};
use tessera_graph::DimName::{Hidden, Rows};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{Load, named};
use tessera_lower::{Device, Pins, Plan, Settings, Weight, lower};
use tessera_metal_trellis as _;
use tessera_rule_cases::testing::trellis::entries;
use tessera_rule_cases::testing::{
    any_gpu, assert_cos, codes, logits, mock_platform, run_on, tuned,
};
use tessera_run_device::testing::host;
use tessera_testkit::Noise;
use tessera_testkit::graphs::{TurnPost, TurnedLinear, turned_linear};
use tessera_trace::{
    Act, DType, Dim, EntryKind, Graph, Linear, Model, Role, TensorType, Vector, Weights,
};

const RULE: &str = "trellis_metal";
const INP: usize = 256;
const OUT: usize = 128;

use TurnPost::*;
/// Dense posts, in the order the tests number them.
const POSTS: [TurnPost; 9] = [
    Plain, Signs, Bare, Shift, PlainBias, Gelu, GeluTanh, Residual, Geglu,
];

fn dense_graph_shape(mode: u8, inp: usize, out: usize) -> Graph {
    let (k, n) = (inp as u64, out as u64);
    turned_linear(&TurnedLinear {
        k,
        n,
        max_rows: 256,
        post: POSTS[mode as usize],
    })
}

fn dense_graph(mode: u8) -> Graph {
    dense_graph_shape(mode, INP, OUT)
}

/// Random `k2`-half-bit codes for `OUT` by `inp`, packed.
fn pack_codes(inp: usize, k2: usize, draws: &mut Noise) -> Vec<u8> {
    packed(inp, OUT, INPUT_SIDE, &codes(OUT * inp * k2 / 16, draws))
}

/// Packed codes in a form, then `su` and `sv`.
type Coded<'a> = (&'static dyn Load, &'a [u8], &'a Tensor, &'a Tensor);

/// The outputs of `plan` and of the CPU on `x`.
fn outputs(settings: &Settings, plan: Plan, g: &Graph, c: Coded, x: Tensor) -> (Tensor, Tensor) {
    let (form, raw, su, sv) = c;
    let w_f32 = Tensor::f32(vec![OUT, x.shape[1]], form.unpack_all(raw));
    let x = [x];
    let mut want = run(g, &[w_f32, su.clone(), sv.clone()], 0, &x).unwrap();
    let weights = [
        Weight::Packed(form, raw.to_vec()),
        Weight::Floats(su.clone()),
        Weight::Floats(sv.clone()),
    ];
    (run_on(plan, settings, &weights, &x), want.remove(0))
}

#[test]
fn metal_trellis_matches_cpu() {
    let Some(settings) = any_gpu() else {
        return;
    };
    let mut draws = Noise(71);
    let su = draws.tensor(vec![INP]);
    let sv = draws.tensor(vec![OUT]);
    let cases: &[(&str, usize, u8, &[usize])] = &[
        ("trellis_k2_pmcgx", 4, 1, &[1, 2, 3, 5, 8, 12, 24, 64, 80]),
        ("trellis_k3_pmcgx", 6, 1, &[1, 2, 4, 7, 8, 24, 40, 80]),
        ("trellis_k4_pmcgx", 8, 2, &[1, 3, 8, 12, 40, 64, 80]),
        ("trellis_k2_pmul1x", 4, 1, &[1, 3, 24, 64]),
        ("trellis_k3_pmul1x", 6, 1, &[1, 4, 40, 80]),
        ("trellis_k4_pmul1x", 8, 0, &[1, 12, 40, 64]),
        ("trellis_k3", 6, 0, &[1, 6, 12, 40, 64]),
        ("trellis_k4", 8, 1, &[1, 8, 64, 80]),
        ("trellis_k2_mul1", 4, 1, &[1, 4, 24, 64]),
        ("trellis_k3_mul1", 6, 1, &[1, 4, 8, 24, 40, 80]),
        ("trellis_k2_pmul1x_f16", 4, 1, &[1, 3, 24, 64]),
        ("trellis_k3_pmul1x_f16", 6, 2, &[2, 12, 80]),
        ("trellis_k4_pmul1x_f16", 8, 0, &[1, 8, 40, 64]),
        ("trellis_k1p5_pmul1x_f16", 3, 1, &[1, 4, 24, 64]),
        ("trellis_k2p5_pmcgx", 5, 1, &[1, 4, 24, 64]),
        ("trellis_k2p5_pmul1x_f16", 5, 2, &[1, 5, 12, 40, 80]),
        ("trellis_k4p5_pmul1x_f16", 9, 1, &[1, 3, 8, 24, 64, 80]),
        ("trellis_k4_mul1_f16", 8, 1, &[1, 4, 24, 64]),
        ("trellis_k5_mul1_f16", 10, 1, &[1, 3, 8, 12, 40, 80]),
        (
            "trellis_k6_mul1_f16",
            12,
            1,
            &[1, 2, 5, 8, 12, 24, 64, 80, 135],
        ),
        ("trellis_k6_mul1_f16", 12, 0, &[1, 4, 40, 64]),
        ("trellis_k4_pmcgx", 8, 3, &[1, 4, 12, 40]),
        ("trellis_k4_pmcgx", 8, 5, &[1, 4, 12, 40]),
        ("trellis_k3_mul1", 6, 6, &[1, 4, 40]),
        ("trellis_k4_pmul1x", 8, 4, &[1, 4, 40]),
    ];
    for &(form_name, bits, mode, row_counts) in cases {
        let g = dense_graph(mode);
        let form = named(form_name).unwrap();
        let raw = pack_codes(INP, bits, &mut draws);
        let dev = Device::guess(&settings)
            .favoring(RULE)
            .pinned(Pins::default().pin("w", form));
        for &rows in row_counts {
            let x = draws.tensor(vec![rows, INP]);
            let want_tx = rows >= 9 && mode <= 2 && dev.platform.limits.tensor_ops;
            let run_dev = if want_tx {
                dev.clone()
                    .without(form.suffixed("trellis_turned"))
                    .without(form.suffixed("trellis_metal"))
            } else {
                dev.clone()
            };
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &run_dev).unwrap();
            if dev.platform.backend == "metal" {
                let got = entries(&plan, |r| r == RULE);
                assert!(!got.is_empty(), "{form_name} mode={mode} m={rows}");
                if mode != 2 {
                    assert!(
                        plan.steps.iter().all(|s| s.rule != "map"),
                        "{form_name} mode={mode} m={rows} unfused map"
                    );
                }
                if rows <= 8 {
                    let fallback = got.iter().any(|e| e.contains("_any_"));
                    assert_eq!(got[0] == "tm_turn_in_swiz", fallback, "{got:?}");
                } else if rows > 16 || want_tx {
                    assert_eq!(got[0], "tm_turn_in_pf");
                }
                assert!(!want_tx || got[1].starts_with("tm_densetx"), "{got:?}");
                if want_tx && form_name == "trellis_k6_mul1_f16" && rows >= 128 {
                    assert_eq!(got[1], "tm_densetx128_mul1f16_k6");
                }
            }
            let (got, want) = outputs(&settings, plan, &g, (form, &raw, &su, &sv), x);
            let (got, want) = (got.floats().unwrap(), want.floats().unwrap());
            let lbl = format!("{form_name} mode={mode} m={rows}");
            assert_cos(got, want, 0.999, &lbl);
            // Cosine misses a wrong overall scale.
            let norm = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>().sqrt();
            let ratio = norm(got) / norm(want);
            assert!((ratio - 1.0).abs() < 1e-2, "{lbl}: norm ratio {ratio}");
        }
    }
}

fn metal_dev(arch: &str, rule: &str, specs: &[&str]) -> Device {
    let dev = Device::guess(&host()).on(mock_platform("metal", arch, &format!("Apple {arch}")));
    tuned(
        &dev.favoring(rule)
            .pinned(Pins::default().pin("w", named("trellis_k3_pmcgx").unwrap())),
        specs,
    )
}

fn dense_splits(plan: &Plan) -> usize {
    plan.steps
        .iter()
        .find(|s| s.rule == RULE && s.kernel.name() == "trellis_reduce")
        .map_or(1, |s| s.kernel.sizes()[2])
}

#[test]
fn knobs_override_dense_schedule() {
    // split_cap=16 lifts auto split-K cap from 12 to 16.
    let g_sk = dense_graph_shape(1, 6144, 128);
    let splits = |specs: &[&str]| {
        let dev = metal_dev("apple9", RULE, specs);
        dense_splits(&lower(&g_sk, 0, &[(Rows, 1)], &dev).unwrap())
    };
    let goal = "trellis_metal:split_goal=128";
    assert_eq!(splits(&[goal]), 12);
    assert_eq!(splits(&[goal, "trellis_metal:split_cap=16"]), 16);
    assert_eq!(splits(&[goal, "trellis_metal:split_min_blocks=8"]), 6);
    // Residual add at m=1 must not fuse as bias.
    let g_res = dense_graph_shape(7, OUT, OUT);
    let dev = metal_dev("apple9", RULE, &[]);
    let plan = lower(&g_res, 0, &[(Rows, 1)], &dev).unwrap();
    assert!(plan.steps.iter().any(|s| s.rule == "map"));
    // Dense tx split-K activates on Metal 4 g17+ GPUs.
    let g_tx = dense_graph_shape(1, 2048, 4096);
    let form = named("trellis_k4_pmcgx").unwrap();
    let pins = Pins::default().pin("w", form);
    for (arch, units, want_sk) in [
        ("applegpu_g17d", 80, true),
        ("applegpu_g17s", 40, true),
        ("applegpu_g17g", 10, true),
        ("applegpu_g18d", 80, true),
        ("applegpu_g16g", 40, false),
    ] {
        let mut p = mock_platform("metal", arch, arch);
        p.units = units;
        p.limits.tensor_ops = true;
        let dev = Device::guess(&host())
            .on(p)
            .favoring(RULE)
            .without(form.suffixed("trellis_turned"))
            .without(form.suffixed("trellis_metal"))
            .pinned(pins.clone());
        let plan = lower(&g_tx, 0, &[(Rows, 16)], &dev).unwrap();
        assert_eq!(
            entries(&plan, |r| r == RULE)[1],
            "tm_densetx16_pmcgx_k4",
            "{arch} ({units}u)"
        );
        assert_eq!(dense_splits(&plan) > 1, want_sk, "{arch} ({units}u)");
    }
}

#[test]
fn knobs_tx_deq() {
    let mut p = mock_platform("metal", "applegpu_g17d", "applegpu_g17d");
    p.limits.tensor_ops = true;
    let plan_for = |form: &str, m: usize, n: usize, k: usize, specs: &[&str]| {
        let g = turned_linear(&TurnedLinear {
            k: k as u64,
            n: n as u64,
            max_rows: m as u64,
            post: Signs,
        });
        let pins = Pins::default().pin("w", named(form).unwrap());
        let dev = tuned(
            &Device::guess(&host())
                .on(p.clone())
                .favoring(RULE)
                .pinned(pins),
            specs,
        );
        lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap()
    };
    let k4 = "trellis_k4_pmul1x_f16";
    let k3 = "trellis_k3_pmul1x_f16";
    let smem = |pl: &Plan, e: &str| {
        pl.steps
            .iter()
            .find(|s| s.rule == RULE && s.kernel.source().entry() == e)
            .unwrap()
            .kernel
            .needs()
            .group_bytes
    };
    // Explicit tx_deq_min_rows=0 keeps tm_densetx128 on g17d (clears k3/k4_sg).
    let off = &["trellis_metal:tx_deq_min_rows=0"][..];
    let k3_off = &["trellis_metal:tx_deq_min_rows=0", "trellis_metal:k3_sg=0"][..];
    for (f, m, e128, sp) in [
        (k4, 2048, "tm_densetx128_pmul1xf16_k4", off),
        (k3, 2048, "tm_densetx128_pmul1xf16_k3", off),
        (k3, 512, "tm_densetx128_pmul1xf16_k3", k3_off),
        ("trellis_k5_mul1_f16", 512, "tm_densetx128_mul1f16_k5", off),
        ("trellis_k6_mul1_f16", 512, "tm_densetx128_mul1f16_k6", off),
        (
            "trellis_k4p5_pmul1x_f16",
            512,
            "tm_densetx128_pmul1xf16_k4p5",
            off,
        ),
    ] {
        let pl = plan_for(f, m, 2304, 5120, sp);
        assert_eq!(entries(&pl, |r| r == RULE), ["tm_turn_in_pf", e128]);
        assert_eq!(smem(&pl, e128), 10_240, "{e128} smem");
    }
    // g17d defaults tx_deq_min_rows=512 for k4 and k3.
    for (f, m, n, k) in [
        (k4, 2048, 2304, 5120),
        (k4, 2048, 5120, 2304),
        (k3, 2048, 2304, 5120),
        (k3, 512, 2304, 5120),
    ] {
        let pl = plan_for(f, m, n, k, &[]);
        assert_eq!(
            entries(&pl, |r| r == RULE),
            ["tm_turn_in_pf", "tm_dequant_f16", "tm_densetx_deq128"]
        );
        assert_eq!(
            (smem(&pl, "tm_dequant_f16"), smem(&pl, "tm_densetx_deq128")),
            (9_216, 8_192)
        );
    }
    let below = plan_for(k4, 256, 2304, 5120, &[]);
    assert!(!entries(&below, |r| r == RULE).contains(&"tm_dequant_f16"));
    // Non-g17d keeps global default tx_deq_min_rows=0.
    let mut g17s = mock_platform("metal", "applegpu_g17s", "applegpu_g17s");
    g17s.limits.tensor_ops = true;
    let form4 = named(k4).unwrap();
    let g_plain = turned_linear(&TurnedLinear {
        k: 5120,
        n: 2304,
        max_rows: 2048,
        post: Plain,
    });
    let dev_g17s = Device::guess(&host())
        .on(g17s)
        .favoring(RULE)
        .pinned(Pins::default().pin("w", form4));
    assert!(
        !entries(
            &lower(&g_plain, 0, &[(Rows, 2048)], &dev_g17s).unwrap(),
            |r| r == RULE
        )
        .contains(&"tm_dequant_f16")
    );
    // Split-K lowers cleanly for dequant-once on small shapes.
    let g_sk = turned_linear(&TurnedLinear {
        k: 512,
        n: 256,
        max_rows: 128,
        post: Signs,
    });
    let dev_tx = Device::guess(&host())
        .on(p.clone())
        .favoring(RULE)
        .pinned(Pins::default().pin("w", form4))
        .without(form4.suffixed("trellis_turned"))
        .without(form4.suffixed("trellis_metal"));
    for (specs, want) in [
        (
            &[
                "trellis_metal:tx_deq_min_rows=128",
                "trellis_metal:tx_split_goal=1",
            ][..],
            &["tm_turn_in_pf", "tm_dequant_f16", "tm_densetx_deq128"][..],
        ),
        (
            &[
                "trellis_metal:tx_deq_min_rows=128",
                "trellis_metal:tx_split_max_rows=256",
                "trellis_metal:tx_split_goal=320",
            ][..],
            &[
                "tm_turn_in_pf",
                "tm_dequant_f16",
                "tm_densetx_deq128",
                "tm_reduce",
            ][..],
        ),
    ] {
        let pl = lower(&g_sk, 0, &[(Rows, 128)], &tuned(&dev_tx, specs)).unwrap();
        assert_eq!(entries(&pl, |r| r == RULE), want);
    }
    // Unrotated dequant-once lowers cleanly, non-tensor Metal falls back.
    let dev_plain = Device::guess(&host())
        .on(p.clone())
        .favoring(RULE)
        .pinned(Pins::default().pin("w", form4));
    assert_eq!(
        entries(
            &lower(&g_plain, 0, &[(Rows, 2048)], &dev_plain).unwrap(),
            |r| r == RULE
        ),
        ["tm_turn_in_pf", "tm_dequant_f16", "tm_densetx_deq128"]
    );
    let dev_no_tx = tuned(
        &Device::guess(&host())
            .on(mock_platform("metal", "apple9", "apple9"))
            .favoring(RULE)
            .pinned(Pins::default().pin("w", form4)),
        &["trellis_metal:tx_deq_min_rows=512"],
    );
    assert!(
        !entries(
            &lower(&g_plain, 0, &[(Rows, 2048)], &dev_no_tx).unwrap(),
            |r| r == RULE
        )
        .contains(&"tm_dequant_f16")
    );
}

#[test]
fn knobs_dense_a8_pipe() {
    let mut p = mock_platform("metal", "applegpu_g17d", "applegpu_g17d");
    p.limits.tensor_ops = true;
    let g = turned_linear(&TurnedLinear {
        k: 5120,
        n: 2304,
        max_rows: 4096,
        post: Signs,
    });
    let form4 = named("trellis_k4_pmul1x_f16").unwrap();
    let mut base = Device::guess(&host())
        .on(p)
        .favoring(RULE)
        .pinned(Pins::default().pin("w", form4));
    base.pins.act_dtypes.dense = tessera_lower::form::ActDtype::Int8;
    let plan_for =
        |m: u64, specs: &[&str]| lower(&g, 0, &[(Rows, m)], &tuned(&base, specs)).unwrap();
    let smem = |pl: &Plan, e: &str| {
        pl.steps
            .iter()
            .find(|s| s.rule == RULE && s.kernel.source().entry() == e)
            .unwrap()
            .kernel
            .needs()
            .group_bytes
    };
    for (m, specs, want, want_smem) in [
        (
            3072u64,
            &[][..],
            ["tm_a8_prep", "tm_densetx128_a8tok_k4"],
            8_704usize,
        ),
        (133, &[], ["tm_a8_prep", "tm_densetx128_a8tok_k4"], 8_704),
        (70, &[], ["tm_a8_prep", "tm_densetx_a8tok_k4"], 8_448),
        (
            128,
            &["trellis_metal:a8_min_rows=128"],
            ["tm_a8_prep", "tm_densetx128_a8tok_k4"],
            8_704,
        ),
    ] {
        let pl = plan_for(m, specs);
        assert_eq!(entries(&pl, |r| r == RULE), want, "m={m} specs={specs:?}");
        assert_eq!(smem(&pl, want[1]), want_smem, "m={m} smem");
    }
    // Suppress dense A8 below a8_min_rows.
    let gate = ["trellis_metal:a8_min_rows=128"];
    let pl40 = plan_for(40, &gate);
    let e40 = entries(&pl40, |r| r == RULE);
    assert_eq!(e40[0], "tm_turn_in_pf");
    assert!(!e40.iter().any(|e| e.contains("a8")), "{e40:?}");
    let pl1 = plan_for(1, &gate);
    let e1 = entries(&pl1, |r| r == RULE);
    assert_eq!(e1[0], "tm_pmul1xf16_k4_d1_sk");
}

#[test]
fn knobs_scoped_rows_chip() {
    let pf32 = ["tm_turn_in_pf", "tm_pmcgx_k3_pf32"];
    // Both dense paths scope by plan Rows (48 vs 24).
    let s48 = "trellis_metal:mid_rows=24,rows=48,chip=apple9";
    let s24 = "trellis_metal:mid_rows=24,rows=24,chip=apple9";
    for (label, mode) in [("rotated", 1), ("unscaled", 3)] {
        let g = tessera_testkit::freeze_local_rows(dense_graph(mode), 24);
        for (spec, want) in [(s48, &["tm_pmcgx_k3_pf16"][..]), (s24, &pf32[..])] {
            let plan = lower(&g, 0, &[(Rows, 48)], &metal_dev("apple9", RULE, &[spec])).unwrap();
            assert!(
                plan.steps.iter().all(|s| s.rule != "hadamard"),
                "{label} {spec}"
            );
            assert_eq!(entries(&plan, |r| r == RULE), want, "{label} {spec}");
        }
    }
}

#[test]
fn knobs_tuned_parity() {
    let Some(settings) = any_gpu() else {
        return;
    };
    if Device::guess(&settings).platform.backend != "metal" {
        return;
    }
    let mut draws = Noise(193);
    // Dense tuned cases: mid_rows, pf32_max_rows, split_cap, uneven mul1, epilogue split-K.
    let (sw, pf, red) = ("tm_turn_in_swiz", "tm_turn_in_pf", "tm_reduce");
    let bf = named("bf16").unwrap();
    // An empty `expect` runs native bf16 inputs and outputs.
    let mut check =
        |form_name: &str, mode: u8, rows: usize, inp: usize, specs: &[&str], expect: &[&str]| {
            let (form, bf16) = (named(form_name).unwrap(), expect.is_empty());
            let k2 = tessera_mem::trellis::parse_form_half(form_name).unwrap().0 as usize;
            let g = dense_graph_shape(mode, inp, OUT);
            let raw = pack_codes(inp, k2, &mut draws);
            let (su, sv, x) = (
                draws.tensor(vec![inp]),
                draws.tensor(vec![OUT]),
                draws.tensor(vec![rows, inp]),
            );
            let mut pins = Pins::default().pin("w", form);
            if bf16 {
                pins = pins.activations(bf).outputs(bf);
            }
            let dev = Device::guess(&settings).favoring(RULE).pinned(pins);
            let knobs: Vec<_> = specs.iter().map(|spec| format!("{RULE}:{spec}")).collect();
            let dev = tuned(&dev, &knobs);
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            if !bf16 {
                assert_eq!(entries(&plan, |r| r == RULE), expect);
            }
            let fused = |s: &str| s != "map" && (!bf16 || s != "hadamard");
            assert!(plan.steps.iter().all(|s| fused(s.rule)));
            let (got, want) = outputs(&settings, plan, &g, (form, &raw, &su, &sv), x);
            let (got, want) = (got.floats().unwrap(), want.floats().unwrap());
            assert!(want.iter().all(|v| v.is_finite()));
            let min = if bf16 { 0.998 } else { 0.999 };
            assert_cos(got, want, min, &format!("{form_name} {specs:?} m={rows}"));
        };
    let (p3, m3, p4) = ("trellis_k3_pmcgx", "trellis_k3_mul1", "trellis_k4_pmcgx");
    let mid = ["mid_rows=24", "tx_min_rows=128"];
    let k64 = ["pf32_max_rows=64", "tx_min_rows=128"];
    let t32 = ["pf32_max_rows=64", "tx_tile_goal=1"];
    let sk = ["split_goal=128", "split_cap=16"];
    let tsk = ["tx_split_goal=16"];
    check(p3, 1, 24, INP, &mid, &["tm_pmcgx_k3_pf16"]);
    check(p3, 1, 40, INP, &k64, &[pf, "tm_pmcgx_k3_pf32"]);
    if Device::guess(&settings).platform.limits.tensor_ops {
        check(p3, 1, 40, INP, &t32, &[pf, "tm_densetx32_pmcgx"]);
        check(p4, 1, 32, 1024, &tsk, &[pf, "tm_densetx16_pmcgx_k4", red]);
    }
    let no_in = ["splits=2", "inline_in=0"];
    check(p3, 1, 1, 2048, &sk, &["tm_pmcgx_k3_d1", red]);
    check(p3, 1, 1, 2048, &no_in, &[sw, "tm_gen_any_d1", red]);
    check(m3, 1, 1, 640, &["splits=3"], &["tm_mul1_k3_d1", red]);
    check(p3, 5, 1, 512, &["splits=2"], &["tm_pmcgx_k3_d1", red]);
    check(p3, 1, 16, 512, &[], &["tm_pmcgx_k3_pf16", red]);
    let (f3, f4p, s2) = (
        "trellis_k3_pmul1x_f16",
        "trellis_k4_pmul1x_f16",
        ["splits=2"],
    );
    check(f4p, 1, 1, 512, &s2, &["tm_pmul1xf16_k4_d1_sk", red]);
    check(f4p, 1, 2, 512, &s2, &["tm_pmul1xf16_k4_d2_sk", red]);
    check(f4p, 1, 4, 512, &s2, &["tm_pmul1xf16_k4_d4_sk", red]);
    check(
        f4p,
        1,
        5,
        512,
        &["splits=2", "tx_min_rows=9"],
        &["tm_pmul1xf16_k4_d5_sk", red],
    );
    check(
        f4p,
        1,
        8,
        512,
        &["splits=2", "tx_min_rows=9"],
        &["tm_pmul1xf16_k4_d8_sk", red],
    );
    check(f4p, 5, 1, 512, &s2, &["tm_pmul1xf16_k4_d1_sk", red]);
    check(f4p, 1, 1, 512, &no_in, &[sw, "tm_pmul1xf16_k4_d1_ni", red]);
    check(
        f4p,
        1,
        5,
        512,
        &["splits=2", "inline_in=0", "tx_min_rows=9"],
        &[sw, "tm_pmul1xf16_k4_d5_ni", red],
    );
    check(
        f4p,
        1,
        8,
        512,
        &["splits=2", "inline_in=0", "tx_min_rows=9"],
        &[sw, "tm_pmul1xf16_k4_d8_ni", red],
    );
    check(f3, 1, 1, 512, &s2, &["tm_pmul1xf16_k3_d1_sk", red]);
    check(f3, 1, 2, 512, &s2, &["tm_pmul1xf16_k3_d2_sk", red]);
    check(f3, 1, 3, 512, &s2, &["tm_pmul1xf16_k3_d3_sk", red]);
    check(f3, 1, 2, 512, &no_in, &[sw, "tm_pmul1xf16_k3_d2_ni", red]);
    let no_tx = ["tx_min_rows=128"];
    check(f4p, 1, 17, INP, &no_tx, &[pf, "tm_pmul1xf16_k4_pf24"]);
    check(f4p, 1, 17, 512, &no_tx, &[pf, "tm_pmul1xf16_k4_pf24", red]);
    check(f3, 1, 24, 512, &no_tx, &[pf, "tm_pmul1xf16_k3_pf24", red]);
    let geglu = ["tm_turn_in_geglu", "tm_pmcgx_k3_pf32"];
    check(p3, 8, 40, INP, &k64, &geglu);
    // Native bf16 inputs and outputs across decode and prefill.
    let f4 = "trellis_k4_mul1";
    for (mode, rows) in [(1, 1), (1, 12), (1, 64), (5, 64), (8, 64)] {
        check(f4, mode, rows, INP, &[], &[]);
    }
    check(f4, 1, 1, 512, &["splits=2"], &[]);
    // Fused GeGLU ROT_OUT chain parity on pf64.
    #[derive(Weights)]
    struct SquareW {
        #[shape(Hidden, Hidden)]
        w: Linear,
        #[shape(Hidden)]
        s: Vector,
    }
    let mc = Model::new(vec![
        Dim::bounded(Rows, 128),
        Dim::fixed(Hidden, OUT as u64),
    ]);
    let cw: SquareW = tessera_trace::declare(&mc);
    let ty = logits(TensorType::new([Rows, Hidden], DType::F32));
    let [cx, cup] = mc.entry(EntryKind::Forward, [ty.clone(), ty]);
    let r = |t: tessera_trace::Tensor| {
        t.mul_vector(&cw.s)
            .hadamard(128)
            .matmul(&cw.w)
            .hadamard(128)
            .mul_vector(&cw.s)
    };
    let cg = mc.finish([(Role::Logits, &r(r(cx).act(Act::GeluTanh).mul(&cup)))]);
    let p4 = named("trellis_k4_pmul1x_f16").unwrap();
    let (gw, cs) = (pack_codes(OUT, 8, &mut draws), draws.tensor(vec![OUT]));
    let ins = [draws.tensor(vec![64, OUT]), draws.tensor(vec![64, OUT])];
    let cdev = Device::guess(&settings)
        .favoring(RULE)
        .pinned(Pins::default().pin("w", p4));
    let kn =
        ["pf_tile_goal=1", "pf_split_goal=1", "tx_min_rows=4096"].map(|k| format!("{RULE}:{k}"));
    let cplan = lower(&cg, 0, &[(Rows, 64)], &tuned(&cdev, &kn)).unwrap();
    assert!(entries(&cplan, |r| r == RULE).contains(&"tm_pmul1xf16_k4_pf64_geglu"));
    let wc = [Tensor::f32(vec![OUT, OUT], p4.unpack_all(&gw)), cs.clone()];
    let wg = [Weight::Packed(p4, gw), Weight::Floats(cs)];
    let want = run(&cg, &wc, 0, &ins).unwrap().remove(0);
    let got = run_on(cplan, &settings, &wg, &ins);
    let (got, want) = (got.floats().unwrap(), want.floats().unwrap());
    assert_cos(got, want, 0.999, "geglu chain pf64");
    for (act, tag) in [(Act::Silu, "swiglu"), (Act::Sigmoid, "sigmoid")] {
        let gm = Model::new(vec![
            Dim::bounded(Rows, 128),
            Dim::fixed(Hidden, OUT as u64),
        ]);
        let gw_decl: SquareW = tessera_trace::declare(&gm);
        let gty = logits(TensorType::new([Rows, Hidden], DType::F32));
        let [gx, gu] = gm.entry(EntryKind::Forward, [gty.clone(), gty]);
        let out = gx
            .act(act)
            .mul(&gu)
            .mul_vector(&gw_decl.s)
            .hadamard(128)
            .matmul(&gw_decl.w)
            .hadamard(128)
            .mul_vector(&gw_decl.s);
        let gg = gm.finish([(Role::Logits, &out)]);
        let gplan = lower(&gg, 0, &[(Rows, 64)], &tuned(&cdev, &kn)).unwrap();
        assert_eq!(
            entries(&gplan, |r| r == RULE),
            ["tm_turn_in_geglu", "tm_pmul1xf16_k4_pf64"]
        );
        let want = run(&gg, &wc, 0, &ins).unwrap().remove(0);
        let got = run_on(gplan, &settings, &wg, &ins);
        assert_cos(got.floats().unwrap(), want.floats().unwrap(), 0.999, tag);
    }
    if Device::guess(&settings).platform.limits.tensor_ops {
        #[derive(Weights)]
        struct MlpW {
            #[shape(Hidden, Hidden)]
            wg: Linear,
            #[shape(Hidden, Hidden)]
            wu: Linear,
            #[shape(Hidden, Hidden)]
            wd: Linear,
            #[shape(Hidden)]
            s: Vector,
        }
        let m_k = 512usize;
        let mm = Model::new(vec![Dim::bounded(Rows, 64), Dim::fixed(Hidden, m_k as u64)]);
        let mw: MlpW = tessera_trace::declare(&mm);
        let xty = logits(TensorType::new([Rows, Hidden], DType::F32));
        let [mx] = mm.entry(EntryKind::Forward, [xty]);
        let lin = |t: tessera_trace::Tensor, w: &Linear| {
            t.mul_vector(&mw.s)
                .hadamard(128)
                .matmul(w)
                .hadamard(128)
                .mul_vector(&mw.s)
        };
        let out = lin(
            lin(mx.clone(), &mw.wg).act(Act::Silu).mul(&lin(mx, &mw.wu)),
            &mw.wd,
        );
        let mg = mm.finish([(Role::Logits, &out)]);
        let f3 = named("trellis_k3_pmul1x_f16").unwrap();
        let pack_sq =
            |b, d: &mut Noise| packed(m_k, m_k, INPUT_SIDE, &codes(m_k * m_k * b / 16, d));
        let (rg, ru, rd) = (
            pack_sq(6, &mut draws),
            pack_sq(6, &mut draws),
            pack_sq(6, &mut draws),
        );
        let (ms, mx_t) = (draws.tensor(vec![m_k]), draws.tensor(vec![16, m_k]));
        let sk_kn = [
            "trellis_metal:k3_sg=1",
            "trellis_metal:swiglu_gu_fuse=1",
            "trellis_metal:tx_min_rows=4",
            "trellis_metal:tx_split_goal=320",
        ];
        let base = Device::guess(&settings).favoring(RULE);
        let mix = base
            .clone()
            .pinned(Pins::default().pin("wg", f3).pin("wu", p4).pin("wd", f3));
        let mix_p = lower(&mg, 0, &[(Rows, 16)], &tuned(&mix, &sk_kn)).unwrap();
        assert!(
            !entries(&mix_p, |r| r == RULE)
                .iter()
                .any(|e| e.contains("_gu_sg_"))
        );
        let k3_dev = base.pinned(Pins::default().pin("wg", f3).pin("wu", f3).pin("wd", f3));
        let k3_p = lower(&mg, 0, &[(Rows, 16)], &tuned(&k3_dev, &sk_kn)).unwrap();
        let es = entries(&k3_p, |r| r == RULE);
        assert!(es.contains(&"tm_densetx16_gu_sg_pmul1xf16_k3"), "{es:?}");
        let wc = [
            Tensor::f32(vec![m_k, m_k], f3.unpack_all(&rg)),
            Tensor::f32(vec![m_k, m_k], f3.unpack_all(&ru)),
            Tensor::f32(vec![m_k, m_k], f3.unpack_all(&rd)),
            ms.clone(),
        ];
        let wg = [
            Weight::Packed(f3, rg),
            Weight::Packed(f3, ru),
            Weight::Packed(f3, rd),
            Weight::Floats(ms),
        ];
        let want = run(&mg, &wc, 0, std::slice::from_ref(&mx_t))
            .unwrap()
            .remove(0);
        let got = run_on(k3_p, &settings, &wg, &[mx_t]);
        assert_cos(
            got.floats().unwrap(),
            want.floats().unwrap(),
            0.999,
            "k3_gu_sg",
        );
    }
}

#[test]
fn low_m_tx_lowering() {
    let mut g17d = mock_platform("metal", "applegpu_g17d", "Apple M5 Ultra");
    g17d.units = 80;
    g17d.bandwidth = 1228e9;
    g17d.limits.tensor_ops = true;
    let mut g17s = mock_platform("metal", "applegpu_g17s", "Apple M5 Max");
    g17s.units = 40;
    g17s.bandwidth = 546e9;
    g17s.limits.tensor_ops = true;
    let plan_for = |plat: &tessera_lower::Platform,
                    form: &str,
                    m: usize,
                    n: usize,
                    k: usize,
                    specs: &[&str]| {
        let g = dense_graph_shape(1, k, n);
        let dev = tuned(
            &Device::guess(&host())
                .on(plat.clone())
                .favoring(RULE)
                .pinned(Pins::default().pin("w", named(form).unwrap())),
            specs,
        );
        lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap()
    };
    let k4 = "trellis_k4_pmul1x_f16";
    let sg_off = ["trellis_metal:k4_sg=0"];
    // Below M=5 g17d keeps scalar and k4_sg=0 stays legacy.
    assert_eq!(
        entries(&plan_for(&g17d, k4, 3, 10240, 5120, &[]), |r| r == RULE),
        ["tm_pmul1xf16_k4_d3_sk", "tm_reduce"]
    );
    assert_eq!(
        entries(&plan_for(&g17d, k4, 4, 10240, 5120, &[]), |r| r == RULE),
        ["tm_pmul1xf16_k4_d4_sk", "tm_reduce"]
    );
    for n in [1536usize, 2304] {
        assert_eq!(
            entries(&plan_for(&g17d, k4, 5, n, 5120, &sg_off), |r| r == RULE),
            ["tm_pmul1xf16_k4_d5_sk", "tm_reduce"],
            "legacy m=5 n={n}"
        );
    }
    // Default g17d uses 16KB single-simdgroup dense k4 across M=5..255.
    for (m, n, want) in [
        (5usize, 10240usize, "tm_densetx8_sg_pmul1xf16_k4"),
        (6, 5120, "tm_densetx8_sg_pmul1xf16_k4"),
        (8, 5120, "tm_densetx8_sg_pmul1xf16_k4"),
        (12, 2304, "tm_densetx16_sg_pmul1xf16_k4"),
        (16, 2304, "tm_densetx16_sg_pmul1xf16_k4"),
        (20, 2304, "tm_densetx32_sg_pmul1xf16_k4"),
        (40, 2304, "tm_densetx48_sg_pmul1xf16_k4"),
        (64, 2304, "tm_densetx64_sg_pmul1xf16_k4"),
        (72, 2304, "tm_densetx48_sg_pmul1xf16_k4"),
        (80, 5120, "tm_densetx48_sg_pmul1xf16_k4"),
        (96, 2304, "tm_densetx48_sg_pmul1xf16_k4"),
        (128, 2304, "tm_densetx64_sg_pmul1xf16_k4"),
        (144, 2304, "tm_densetx48_sg_pmul1xf16_k4"),
        (200, 2304, "tm_densetx64_sg_pmul1xf16_k4"),
        (255, 2304, "tm_densetx64_sg_pmul1xf16_k4"),
    ] {
        let pl = plan_for(&g17d, k4, m, n, 5120, &[]);
        let want_e: &[&str] = if m <= 64 {
            &["tm_turn_in_pf", want, "tm_reduce"]
        } else {
            &["tm_turn_in_pf", want]
        };
        assert_eq!(entries(&pl, |r| r == RULE), want_e, "m={m} n={n}");
        let mm = pl.steps.iter().filter(|s| s.rule == RULE).nth(1).unwrap();
        assert_eq!(mm.kernel.needs().group_bytes, 16_384, "m={m} smem");
    }
    // Legacy k4_sg=0 at M=72 uses tm_densetx_pmul1xf16_k4.
    assert_eq!(
        entries(&plan_for(&g17d, k4, 72, 2304, 5120, &sg_off), |r| r == RULE),
        ["tm_turn_in_pf", "tm_densetx_pmul1xf16_k4"]
    );
    // Legacy k4_sg=0 still unlocks tm_densetx16 on larger weights.
    for (m, n) in [(5, 10240), (6, 5120), (8, 5120), (8, 10240)] {
        assert_eq!(
            entries(&plan_for(&g17d, k4, m, n, 5120, &sg_off), |r| r == RULE),
            ["tm_turn_in_pf", "tm_densetx16_pmul1xf16_k4", "tm_reduce"],
            "legacy m={m} n={n}"
        );
    }
    assert_eq!(
        entries(
            &plan_for(&g17d, "trellis_k6_mul1_f16", 5, 5632, 7168, &[]),
            |r| r == RULE
        ),
        ["tm_turn_in_pf", "tm_densetx16_mul1f16_k6", "tm_reduce"]
    );
    // Knob tx_min_rows=1 is accepted on g17d.
    let _ = plan_for(&g17d, k4, 1, 10240, 5120, &["trellis_metal:tx_min_rows=1"]);
    // Non-g17d keeps tx_min_rows=9 default.
    assert_eq!(
        entries(&plan_for(&g17s, k4, 8, 10240, 5120, &[]), |r| r == RULE),
        ["tm_pmul1xf16_k4_d8_sk", "tm_reduce"]
    );
    // Default g17d enables 16KB single-simdgroup dense k3.
    let k3 = "trellis_k3_pmul1x_f16";
    assert_eq!(
        entries(&plan_for(&g17d, k3, 8, 5120, 5120, &[]), |r| r == RULE),
        ["tm_turn_in_pf", "tm_densetx8_sg_pmul1xf16_k3", "tm_reduce"]
    );
    assert_eq!(
        entries(&plan_for(&g17d, k3, 48, 2304, 5120, &[]), |r| r == RULE),
        ["tm_turn_in_pf", "tm_densetx48_sg_pmul1xf16_k3", "tm_reduce"]
    );
    assert_eq!(
        entries(
            &plan_for(&g17d, k3, 8, 5120, 5120, &["trellis_metal:k3_sg=0"]),
            |r| r == RULE
        ),
        ["tm_turn_in_pf", "tm_densetx16_pmul1xf16_k3", "tm_reduce"]
    );
    assert_eq!(
        entries(&plan_for(&g17s, k3, 8, 10240, 5120, &[]), |r| r == RULE),
        ["tm_pmul1xf16_k3_d8", "tm_reduce"]
    );
    // Verify k4_sg=2..=6 lowering matches low_m_tx_parity expectations across modes/goals.
    let form = named(k4).unwrap();
    let dev_tx = Device::guess(&host())
        .on(g17d.clone())
        .favoring(RULE)
        .pinned(Pins::default().pin("w", form))
        .without(form.suffixed("trellis_turned"))
        .without(form.suffixed("trellis_metal"));
    for k4_sg in [2u8, 3, 4, 5, 6] {
        for mode in [0u8, 1, 2] {
            let g = dense_graph_shape(mode, 512, OUT);
            for rows in [1usize, 5, 8, 24, 40, 72] {
                for goal in [1usize, 320] {
                    let kb = [
                        format!("{RULE}:tx_min_rows=1"),
                        format!("{RULE}:tx_split_goal={goal}"),
                        format!("{RULE}:tx_split_max_rows=256"),
                        format!("{RULE}:k4_sg={k4_sg}"),
                    ];
                    let pl = lower(&g, 0, &[(Rows, rows as u64)], &tuned(&dev_tx, &kb)).unwrap();
                    let es = entries(&pl, |r| r == RULE);
                    let want_red = goal > 1 || (k4_sg >= 2 && mode == 1);
                    assert_eq!(
                        es.contains(&"tm_reduce"),
                        want_red,
                        "sg={k4_sg} mode={mode} rows={rows} goal={goal} es={es:?}"
                    );
                }
            }
        }
    }
}

fn tx_only_dev(settings: &Settings, form: &'static dyn Load) -> Option<Device> {
    let dev = Device::guess(settings)
        .favoring(RULE)
        .pinned(Pins::default().pin("w", form))
        .without(form.suffixed("trellis_turned"))
        .without(form.suffixed("trellis_metal"));
    (dev.platform.backend == "metal" && dev.platform.limits.tensor_ops).then_some(dev)
}

#[test]
fn low_m_tx_parity() {
    let Some(settings) = any_gpu() else {
        return;
    };
    let form = named("trellis_k4_pmul1x_f16").unwrap();
    let Some(dev) = tx_only_dev(&settings, form) else {
        return;
    };
    let mut draws = Noise(0x440b);
    let (su, sv) = (draws.tensor(vec![512]), draws.tensor(vec![OUT]));
    let raw = pack_codes(512, 8, &mut draws);
    for k4_sg in [0u8, 1, 2, 3, 4, 5, 6] {
        let rows_list: &[usize] = match k4_sg {
            0 => &[1, 4, 5, 8],
            1 => &[
                1, 4, 5, 8, 12, 16, 20, 32, 40, 48, 64, 72, 73, 96, 128, 136, 152, 200,
            ],
            _ => &[1, 5, 8, 12, 16, 20, 24, 32, 40, 48, 64, 72],
        };
        let sub_bm = (2..=4).contains(&k4_sg);
        for mode in [0u8, 1, 2] {
            let g = dense_graph_shape(mode, 512, OUT);
            for &rows in rows_list {
                let x = draws.tensor(vec![rows, 512]);
                let want_e = if k4_sg == 0 {
                    "tm_densetx16_pmul1xf16_k4".to_string()
                } else {
                    let bm = if rows <= 8 {
                        8
                    } else if rows <= 16 {
                        16
                    } else if sub_bm && rows <= 24 {
                        24
                    } else if rows <= 32 {
                        32
                    } else if sub_bm && rows <= 40 {
                        40
                    } else if rows <= 48 || (rows > 64 && rows.div_ceil(48) == rows.div_ceil(64)) {
                        48
                    } else {
                        64
                    };
                    let tag = ["", "64", "32", "16", "32c", "16c"][(k4_sg - 1) as usize];
                    format!("tm_densetx{bm}_sg{tag}_pmul1xf16_k4")
                };
                for goal in [1usize, 320] {
                    let kb = [
                        format!("{RULE}:tx_min_rows=1"),
                        format!("{RULE}:tx_split_goal={goal}"),
                        format!("{RULE}:tx_split_max_rows=256"),
                        format!("{RULE}:k4_sg={k4_sg}"),
                    ];
                    let plan = lower(&g, 0, &[(Rows, rows as u64)], &tuned(&dev, &kb)).unwrap();
                    let es = entries(&plan, |r| r == RULE);
                    assert_eq!(es[0], "tm_turn_in_pf", "{es:?}");
                    assert_eq!(es[1], want_e, "{es:?}");
                    let want_red = goal > 1 || (k4_sg >= 2 && mode == 1);
                    assert_eq!(es.contains(&"tm_reduce"), want_red, "{es:?}");
                    let (got, want) =
                        outputs(&settings, plan, &g, (form, &raw, &su, &sv), x.clone());
                    let (got, want) = (got.floats().unwrap(), want.floats().unwrap());
                    let tag = format!("low_m_tx sg={k4_sg} mode={mode} m={rows} goal={goal}");
                    assert_cos(got, want, 0.9999, &tag);
                    let norm = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>().sqrt();
                    assert!((norm(got) / norm(want) - 1.0).abs() < 1e-2, "{tag}");
                }
            }
        }
    }
}

#[test]
fn k6_tx_modes_parity() {
    let Some(settings) = any_gpu() else {
        return;
    };
    let form = named("trellis_k6_mul1_f16").unwrap();
    let Some(dev) = tx_only_dev(&settings, form) else {
        return;
    };
    let mut draws = Noise(0x6601);
    let (g, su, sv) = (
        dense_graph(1),
        draws.tensor(vec![INP]),
        draws.tensor(vec![OUT]),
    );
    let raw = pack_codes(INP, 12, &mut draws);
    for tx_mode in 1..=6 {
        let kb = [format!("{RULE}:tx_mode={tx_mode}")];
        let td = tuned(&dev, &kb);
        for rows in [16usize, 40, 80] {
            let x = draws.tensor(vec![rows, INP]);
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &td).unwrap();
            let es = entries(&plan, |r| r == RULE);
            let want_tag = format!("_m{tx_mode}_mul1f16_k6");
            assert!(es.iter().any(|e| e.ends_with(&want_tag)), "{es:?}");
            let (got, want) = outputs(&settings, plan, &g, (form, &raw, &su, &sv), x);
            assert_cos(
                got.floats().unwrap(),
                want.floats().unwrap(),
                0.999,
                &format!("tx_mode={tx_mode} m={rows}"),
            );
        }
    }
}
