//! Selection and live CUDA parity for `cuda_trellis_multi`.

use tessera_cuda_head as _;
use tessera_gpukit::backend::{Backend::Cuda, picked};
use tessera_graph::{Act, DType::F32, Dim, DimName::Rows, Graph, PathSeg::Field, TensorType as TT};
use tessera_interp::Tensor;
use tessera_lower::Compute::{Bf16, Exact};
use tessera_lower::form::{BF16_FORM, Weight, named};
use tessera_lower::{Device, Pins, Platform, Shape, Source, lower};
use tessera_mem::trellis::{INPUT_SIDE, packed};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind::Forward, Linear, Model, Port, Role::Logits as L, Vector};

const RULE: &str = "cuda_trellis_multi";

fn graph(ns: &[u64], k: u64, swi: bool, clamp: f32) -> (Graph, Vec<u64>) {
    let m = Model::new(vec![Dim::bounded(Rows, 64)]);
    let ty = TT::new(vec![Rows.into(), k.into()], F32);
    let [x] = m.entry(Forward, [Port { role: L, ty }]);
    let wts = |t: &str, n: u64| {
        let w = |s: &str, d| m.weight(&[Field(t.into()), Field(s.into())], TT::new(d, F32));
        let su = Vector::of(w("su", vec![k.into()]));
        let sv = Vector::of(w("sv", vec![n.into()]));
        (su, sv, Linear::of(w("w", vec![n.into(), k.into()])))
    };
    let turn = |(su, sv, w): &(Vector, Vector, Linear)| {
        let h = x.mul_vector(su).hadamard(128).matmul(w).hadamard(128);
        h.mul_vector(sv)
    };
    if swi {
        let (wg, wu) = (wts("g", ns[0]), wts("u", ns[0]));
        let (mut g, mut u) = (turn(&wg), turn(&wu));
        if clamp > 0.0 {
            (g, u) = (g.min(clamp), u.min(clamp).max(-clamp));
        }
        return (m.finish([(L, &g.act(Act::Silu).mul(&u))]), vec![ns[0]; 2]);
    }
    let ws: Vec<_> = (0..ns.len())
        .map(|i| wts(&format!("p{i}"), ns[i]))
        .collect();
    let os: Vec<_> = ws.iter().map(turn).collect();
    let os: Vec<_> = os.iter().map(|y| y.shift(0.25)).collect();
    let outs: Vec<_> = os.iter().map(|y| (L, y)).collect();
    (m.finish_many(&outs), ns.to_vec())
}

#[test]
fn trellis_multi_evict_knobs() {
    let pin = |f| {
        let p = Pins::default().pin("*.w", named(f).unwrap());
        p.activations(BF16_FORM)
    };
    let dev = Device::default().on(Platform::preset("cuda", "sm_121").unwrap());
    let mut base = dev.clone().with_compute(Exact).pinned(pin("trellis_k4"));
    assert!(base.knobs.set("cuda_trellis_multi:evict", 2).is_err());
    let probe = |g: &Graph, r: u64, d: &Device, w: &str| {
        let p = lower(g, 0, &[(Rows, r)], d).unwrap();
        let s = p.steps.iter().find(|s| s.rule == RULE).unwrap();
        let Source::Fixed { entry, text } = s.kernel.source() else {
            panic!()
        };
        assert_eq!(entry, w);
        let head = text[Cuda].split("#line 1 ").next().unwrap();
        (head, s.kernel.load_key(), s.kernel.launches(s)[0].shape)
    };
    let g1 = graph(&[256], 512, true, 0.0).0;
    let g3 = graph(&[256, 256, 512], 512, false, 0.0).0;
    for (g, w) in [(&g1, "tm_swiglu"), (&g3, "tm_multi")] {
        for (ks, dir) in [(2u64, 0u8), (4, 1)] {
            let mut d = base.clone();
            d.knobs.set(&format!("{RULE}:splits"), ks).unwrap();
            let (pu, ku, _) = probe(g, 1, &d, w);
            let mut ev = |v| {
                d.knobs.set(&format!("{RULE}:evict"), v).unwrap();
                probe(g, 1, &d, w)
            };
            let ((p0, k0, _), (p1, k1, _)) = (ev(0), ev(1));
            assert!(pu.contains(&format!("#define TM_DIRECT {dir}")) && !pu.contains("TM_EVICT"));
            assert!(p0.contains("#define TM_EVICT 0") && p1.contains("#define TM_EVICT 1"));
            assert!(k0 != ku && k1 != ku && k1 != k0);
        }
    }
    let has = |h: &str, k: &str, v| h.contains(&format!("#define {k} {v}"));
    for (r, nt, db, ch, ds, d) in [
        (1, 1, 0, 4, 0, &base),
        (16, 2, 1, 2, 0, &base),
        (24, 3, 1, 2, 1, &base),
        (32, 4, 1, 2, 1, &base),
        (40, 5, 1, 1, 1, &base),
        (48, 6, 0, 1, 1, &base),
    ] {
        let h = probe(&g3, r, d, "tm_multi").0;
        assert!(has(h, "TM_NT", nt) && has(h, "TM_DB", db));
        assert!(has(h, "TM_CHUNK", ch) && has(h, "TM_DUAL_STAGE", ds));
    }
    let p49 = lower(&g3, 0, &[(Rows, 49)], &base).unwrap();
    assert!(!p49.steps.iter().any(|s| s.rule == RULE));
    let sm120 = base.clone().on(Platform::preset("cuda", "sm_120").unwrap());
    for (ns, k, swi, r, a) in [
        (&[12_288u64][..], 4096, true, 1, 768),
        (&[12_288][..], 4096, true, 16, 768),
        (&[2048][..], 4096, true, 16, 256),
        (&[256, 512][..], 7168, false, 16, 168),
        (&[6144, 2048, 2048][..], 4096, false, 1, 320),
    ] {
        let w = if swi { "tm_swiglu" } else { "tm_multi" };
        let (h, _, sh) = probe(&graph(ns, k, swi, 0.0).0, r, &sm120, w);
        let ok = matches!(sh, Shape::Grid { across, .. } if across == a);
        assert!(ok && !h.contains("TM_MIN_BLK"));
    }
    let gc = graph(&[1024], 4096, true, 7.0).0;
    for (f, k2, b) in [
        ("trellis_k6_mul1_f16", 12, 5),
        ("trellis_k4p5_pmul1x_f16", 9, 3),
        ("trellis_k4_mul1", 8, 1),
    ] {
        let d0 = sm120.clone().with_compute(Bf16).pinned(pin(f));
        let d1 = dev.clone().with_compute(Bf16).pinned(pin(f));
        let h = probe(&gc, 4, &d0, "tm_swiglu").0;
        let h1 = probe(&g3, 16, &d1, "tm_multi").0;
        assert!(has(h, "TM_K2", k2) && has(h, "TM_BOOK", b));
        assert!(has(h1, "TM_MIN_BLK", [4, 3][usize::from(k2 > 8)]));
    }
    for (k, v) in [("tma", 2), ("swiglu_max_rows", 65)] {
        assert!(base.knobs.set(&format!("{RULE}:{k}"), v).is_err());
    }
    let f6 = "trellis_k6_mul1_f16";
    let mut a = dev.clone().with_compute(Bf16).pinned(pin(f6));
    let mut b = sm120.clone().with_compute(Bf16).pinned(pin(f6));
    let chk = |g: &Graph, r, d: &Device, e, tma: bool, bytes| {
        let p = lower(g, 0, &[(Rows, r)], d).unwrap();
        let st = p.steps.iter().find(|s| s.rule == RULE).unwrap();
        let h = probe(g, r, d, e).0;
        let ok = if tma {
            has(h, "TM_TMA", 1)
        } else {
            !h.contains("TM_TMA")
        };
        assert!(ok && st.kernel.needs().group_bytes == bytes);
    };
    chk(&g3, 1, &a, "tm_multi", true, 32_896);
    assert!(has(probe(&g3, 1, &a, "tm_multi").0, "TM_CHUNK", 4));
    assert!(!probe(&g3, 1, &a, "tm_multi").0.contains("TM_MIN_BLK"));
    chk(&g3, 16, &a, "tm_multi", true, 28_800);
    assert!(has(probe(&g3, 16, &a, "tm_multi").0, "TM_CHUNK", 1));
    assert!(has(probe(&g3, 16, &a, "tm_multi").0, "TM_MIN_BLK", 3));
    chk(&g3, 24, &a, "tm_multi", true, 36_992);
    assert!(has(probe(&gc, 4, &a, "tm_swiglu").0, "TM_TMA", 1));
    assert!(has(probe(&gc, 24, &a, "tm_multi").0, "TM_TMA", 1));
    chk(&g3, 1, &b, "tm_multi", false, 20_480);
    b.knobs.set(&format!("{RULE}:tma"), 1).unwrap();
    chk(&g3, 1, &b, "tm_multi", true, 32_896);
    a.knobs.set(&format!("{RULE}:swiglu_max_rows"), 24).unwrap();
    assert!(has(probe(&gc, 24, &a, "tm_swiglu").0, "TM_TMA", 1));
    a.knobs.set(&format!("{RULE}:tma"), 0).unwrap();
    chk(&g3, 1, &a, "tm_multi", false, 20_480);
    assert!(has(probe(&g3, 16, &a, "tm_multi").0, "TM_MIN_BLK", 2));
}

fn check_trellis_runs(
    rs: &mut [Box<dyn tessera_run::Run>; 2],
    pns: &[u64],
    fname: &str,
    (k, k2, rows, bf16): (usize, usize, usize, bool),
    (rng, seed): (&mut Noise, &mut u64),
    tag: &str,
) {
    let fm = named(fname).unwrap();
    let mut draw = |n: usize, sc: f32| (0..n).map(|_| rng.draw() * sc).collect::<Vec<_>>();
    let mut byte = || {
        *seed = seed.wrapping_mul(0x5851f42d4c957f2d) ^ 0x14057b7ef767814f;
        (*seed >> 56) as u8
    };
    let mut sgn = |l| {
        let sg = draw(l, 1.0).into_iter().map(f32::signum).collect();
        Weight::Floats(Tensor::f32(vec![l], sg))
    };
    for (pi, &nu) in pns.iter().enumerate() {
        let (n, bi) = (nu as usize, (pi * 3) as u32);
        let mut codes = vec![0u8; n * (k / 16) * k2];
        codes.fill_with(&mut byte);
        let pk = Weight::Packed(fm, packed(k, n, INPUT_SIDE, &codes));
        for (sub, wt) in [(0u32, sgn(k)), (1, sgn(n)), (2, pk)] {
            rs[0].load_weight(bi + sub, &wt).unwrap();
            rs[1].load_weight(bi + sub, &wt).unwrap();
        }
    }
    let x = Tensor::f32(vec![rows, k], draw(rows * k, 0.5));
    let [got, want] = rs.each_mut().map(|r| r.run(&[x.view()]).unwrap());
    for (a, b) in got.iter().zip(&want) {
        let (af, bf) = (a.floats().unwrap(), b.floats().unwrap());
        let lim = if bf16 { 5e-2 } else { 1e-3 };
        let ok = max_abs_diff(af, bf) < lim && cosine_f32(af, bf) > 0.9999;
        assert!(ok, "{tag}");
    }
}

#[test]
fn trellis_multi_cuda() {
    let s = runs().into_iter().find(|s| s.gpu() == Some(Cuda));
    let Some(s) = s.filter(|_| picked() == Some(Cuda)) else {
        return;
    };
    let (mut rng, mut seed) = (Noise(0x7e55_0042), 0x1357_9bdf_u64);
    let (n1, n3, n4): (&[u64], &[u64], &[u64]) = (&[256], &[256, 256, 512], &[256, 256, 512, 512]);
    let cases = [
        ("trellis_k4", 8usize, n4, -1.0f32, 1, true, 1, None),
        ("trellis_k4", 8, n3, -1.0, 12, false, 2, None),
        ("trellis_k4_pmcgx", 8, n1, 7.0, 4, false, 4, None),
        ("trellis_k3_mul1", 6, n3, -1.0, 24, true, 2, None),
        ("trellis_k3_mul1", 6, n3, -1.0, 40, true, 2, None),
        ("trellis_k3_mul1", 6, n1, 0.0, 4, true, 2, Some(0)),
        ("trellis_k3_pmcgx", 6, n1, 0.0, 1, false, 1, None),
        ("trellis_k2_mul1", 4, n3, -1.0, 4, true, 1, None),
        ("trellis_k2p5_pmcgx", 5, n1, 0.0, 4, true, 2, None),
        ("trellis_k1p5_pmcgx", 3, n3, -1.0, 1, true, 2, None),
        ("trellis_k4", 8, n3, -1.0, 32, true, 4, Some(0u64)),
        ("trellis_k6_mul1_f16", 12, n1, 7.0, 4, true, 2, None),
        ("trellis_k6_mul1_f16", 12, n3, -1.0, 16, true, 2, None),
        ("trellis_k5_mul1_f16", 10, n1, 0.0, 1, false, 4, None),
        ("trellis_k5_mul1_f16", 10, n3, -1.0, 16, true, 1, None),
        ("trellis_k5_mul1_f16", 10, n3, -1.0, 24, true, 1, None),
        ("trellis_k5_mul1_f16", 10, n3, -1.0, 32, true, 1, None),
        ("trellis_k5_mul1_f16", 10, n3, -1.0, 48, true, 1, None),
        ("trellis_k4p5_pmul1x_f16", 9, n1, 0.0, 4, true, 2, None),
        ("trellis_k4_pmul1x_f16", 8, n3, -1.0, 4, true, 2, None),
    ];
    for &(fname, k2, ns, clamp, rows, bf16, ks, evict) in &cases {
        let swi = clamp >= 0.0;
        let (g, pns) = graph(ns, 512, swi, clamp.max(0.0));
        let fm = named(fname).unwrap();
        let p = Pins::default().pin("*.w", fm);
        let pins = if bf16 { p.activations(BF16_FORM) } else { p };
        let comp = [Exact, Bf16][usize::from(fname.ends_with("_f16") || !k2.is_multiple_of(2))];
        let mut dev = Device::guess(&s).pinned(pins).with_compute(comp);
        let def_max = [16u64, 48][usize::from(!swi && dev.platform.arch == "sm_121")];
        let max_r = (rows as u64).max(def_max);
        dev.knobs.set(&format!("{RULE}:splits"), ks as u64).unwrap();
        dev.knobs.set(&format!("{RULE}:max_rows"), max_r).unwrap();
        if let Some(n) = evict {
            dev.knobs.set(&format!("{RULE}:evict"), n).unwrap();
        }
        let (base_dev, mut off) = (dev.clone().without(RULE), dev.clone());
        off.knobs.set(&format!("{RULE}:max_rows"), 0).unwrap();
        let low = |r, d| lower(&g, 0, &[(Rows, r)], d).unwrap();
        let has = |r, d| low(r, d).steps.iter().any(|x| x.rule == RULE);
        assert!(!has(rows as u64, &off) && !has(max_r + 1, &dev) && has(rows as u64, &dev));
        let mut rs = [&dev, &base_dev].map(|d| open(low(rows as u64, d), &s).unwrap());
        check_trellis_runs(
            &mut rs,
            &pns,
            fname,
            (512, k2, rows, bf16),
            (&mut rng, &mut seed),
            &format!("{fname}:{rows}"),
        );
    }
}

#[test]
fn tm_k4_multichunk_cuda() {
    let s = runs().into_iter().find(|s| s.gpu() == Some(Cuda));
    let Some(s) = s.filter(|_| picked() == Some(Cuda)) else {
        return;
    };
    let (mut rng, mut seed) = (Noise(0x7e55_0142), 0x2468_ace1_u64);
    let (n1, n2): (&[u64], &[u64]) = (&[256], &[256, 256]);
    // k=1280 (10 blocks): ks=2->5 (4+1), ks=1->10 (4+4+2).
    let cases = [
        ("trellis_k4_pmul1x_f16", n1, 0.0f32, 16usize, true, 2usize),
        ("trellis_k4_pmul1x_f16", n2, -1.0, 16, true, 2),
        ("trellis_k4", n1, 7.0, 12, false, 1),
    ];
    let k = 1280u64;
    let ku = k as usize;
    for &(fname, ns, clamp, rows, bf16, ks) in &cases {
        let swi = clamp >= 0.0;
        let (g, pns) = graph(ns, k, swi, clamp.max(0.0));
        let fm = named(fname).unwrap();
        let p = Pins::default().pin("*.w", fm);
        let pins = if bf16 { p.activations(BF16_FORM) } else { p };
        let comp = [Exact, Bf16][usize::from(fname.ends_with("_f16"))];
        let mut dev = Device::guess(&s).pinned(pins).with_compute(comp);
        dev.knobs.set(&format!("{RULE}:splits"), ks as u64).unwrap();
        let base_dev = dev.clone().without(RULE);
        let low = |d| lower(&g, 0, &[(Rows, rows as u64)], d).unwrap();
        assert!(low(&dev).steps.iter().any(|x| x.rule == RULE));
        let mut rs = [&dev, &base_dev].map(|d| open(low(d), &s).unwrap());
        check_trellis_runs(
            &mut rs,
            &pns,
            fname,
            (ku, 8, rows, bf16),
            (&mut rng, &mut seed),
            &format!("{fname}:{rows}:ks={ks}"),
        );
    }
}

#[test]
fn tm_pmcgx_sm121_direct() {
    let pin = Pins::default()
        .pin("*.w", named("trellis_k4_pmcgx").unwrap())
        .activations(BF16_FORM);
    let dev = Device::default()
        .on(Platform::preset("cuda", "sm_121").unwrap())
        .with_compute(Bf16)
        .pinned(pin);
    let g = graph(&[3072, 9216, 4608, 1536], 3072, false, 0.0).0;
    let chk = |r: u64, d: &Device| {
        let p = lower(&g, 0, &[(Rows, r)], d).unwrap();
        let st = p.steps.iter().find(|s| s.rule == RULE).unwrap();
        let Source::Fixed { text, .. } = st.kernel.source() else {
            panic!()
        };
        let head = text[Cuda].split("#line 1 ").next().unwrap().to_owned();
        (head, st.kernel.needs().group_bytes)
    };
    for (r, ch, bytes) in [
        (1, 4, 8_192),
        (16, 4, 16_384),
        (24, 2, 12_288),
        (32, 2, 16_384),
    ] {
        let p = lower(&g, 0, &[(Rows, r)], &dev).unwrap();
        let st = p.steps.iter().find(|s| s.rule == RULE).unwrap();
        assert_eq!(st.kernel.launches(st)[0].shape, Shape::grid((144, 1), 256));
        let (h, b) = chk(r, &dev);
        assert!(!h.contains("TM_TMA") && !h.contains("TM_MIN_BLK"), "r={r}");
        assert!(h.contains(&format!("#define TM_CHUNK {ch}\n")) && b == bytes);
    }
    let gs = graph(&[12288], 3072, true, 0.0).0;
    let ps = lower(&gs, 0, &[(Rows, 16)], &dev).unwrap();
    assert!(
        ps.steps
            .iter()
            .any(|s| s.kernel.source().entry() == "tm_swiglu")
    );
    let mut tma_on = dev.clone();
    tma_on.knobs.set(&format!("{RULE}:tma"), 1).unwrap();
    let (h, b) = chk(16, &tma_on);
    assert!(h.contains("#define TM_TMA 1\n") && h.contains("#define TM_MIN_BLK 4\n"));
    assert_eq!(b, 24_704);
}
