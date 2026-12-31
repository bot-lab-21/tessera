//! CPU lowering and ABI verification for `cuda_mxfp8_decode` and `cuda_mxfp8_decode_narrow`.

mod common;

use common::{Epi, avoids, lin_graph, prefix_def, rand_tensor};
use tessera_cuda_linear as _;
use tessera_device_linear as _;
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Graph};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Device, Pins, Platform, Settings, Shape, lower};
use tessera_rule_cases::testing::{
    cuda::assert_close, cuda::cuda_gb10, cuda::cuda_settings, cuda::cuda_sized, cuda::gpu_out,
    cuda::ref_out, cuda::step_entry, cuda::step_text, cuda::with_knobs, names, picked::act_in,
};
use tessera_testkit::Noise;

const DEC: &str = "cuda_mxfp8_decode";
const NAR: &str = "cuda_mxfp8_decode_narrow";
const GEMV: &str = "fast_gemv_mxfp8";

fn mxfp8_dev(gb10: &Platform, bf16: bool, form: &str) -> Device {
    let f = if bf16 { BF16_FORM } else { F32_FORM };
    let p = Pins::default().pin("w", named(form).unwrap());
    Device::default()
        .on(gb10.clone())
        .pinned(p.activations(f).outputs(f))
}

fn linear_graph(n: u64, k: u64, bf16: bool, epi: Epi) -> Graph {
    lin_graph(2048, n, k, if bf16 { DType::Bf16 } else { DType::F32 }, epi)
}

fn run_plan(dev: &Device, m: u64, n: u64, k: u64, bf16: bool, epi: Epi) -> tessera_lower::Plan {
    lower(&linear_graph(n, k, bf16, epi), 0, &[(Rows, m)], dev).unwrap()
}
fn plain(d: &Device, m: u64, n: u64, k: u64, b: bool) -> tessera_lower::Plan {
    run_plan(d, m, n, k, b, Epi::Plain)
}
fn kname(p: &tessera_lower::Plan) -> &'static str {
    p.steps[0].kernel.name()
}

#[test]
fn mxfp8_decode_wins_gb10() {
    let gb10 = cuda_gb10("sm_121a");
    let sm120 = cuda_sized("sm_120", "NVIDIA RTX 5090", 170, 1792e9, Some(true));
    // (m, n, k) rows.
    let wide = [
        1, 24576, 512, 2, 2048, 8192, 3, 2048, 8192, 4, 2048, 8192, 4, 8192, 2048, 4, 8192, 8192,
        4, 65536, 8192,
    ];
    let narrow = [
        2, 256, 8192, 3, 256, 8192, 4, 256, 8192, 4, 256, 4096, 4, 256, 2048, 4, 128, 8192,
    ];
    // (n, k) rows.
    let gemv = [2048, 8192, 8192, 2048, 8192, 8192, 7168, 3584, 18432, 1536];
    for bf16 in [false, true] {
        let dev = mxfp8_dev(&gb10, bf16, "mxfp8");
        let d120 = mxfp8_dev(&sm120, bf16, "mxfp8");
        for v in gemv.chunks(2) {
            let (n, k) = (v[0], v[1]);
            assert!(kname(&plain(&dev, 1, n, k, bf16)) == GEMV);
            let want120 = [GEMV, "cuda_gemv_mxfp8_narrow"][usize::from(n <= 2048 && k >= 2048)];
            assert!(kname(&plain(&d120, 1, n, k, bf16)) == want120);
        }
        let s = &plain(&d120, 1, 24576, 512, bf16).steps[0];
        assert!(s.kernel.name() == DEC && step_entry(s) == "cuda_mxfp8_dec_wide_m1");
        for v in wide.chunks(3) {
            let (m, n, k) = (v[0], v[1], v[2]);
            let p = plain(&dev, m, n, k, bf16);
            let (s, l) = (&p.steps[0], p.steps[0].kernel.launches(&p.steps[0]));
            let ok = (p.steps.len(), s.kernel.name(), l.len(), l[0].args.len());
            assert_eq!(ok, (1, DEC, 1, 7));
            assert!(step_entry(s) == format!("cuda_mxfp8_dec_wide_m{m}"));
            let want_s = Some(Shape::grid((n as usize / 4, 1), 128));
            assert_eq!(s.kernel.shape(), want_s);
        }
        for v in narrow.chunks(3) {
            let (m, n, k) = (v[0], v[1], v[2]);
            let p = plain(&dev, m, n, k, bf16);
            let (w, s) = (if k >= 4096 { 8 } else { 4 }, &p.steps[0]);
            assert!(p.steps.len() == 1 && s.kernel.name() == NAR);
            assert!(step_entry(s) == format!("cuda_mxfp8_dec_nar{w}_m{m}"));
            assert_eq!(s.kernel.shape(), Some(Shape::grid((n as usize, 1), w * 32)));
        }
    }
    for bf16 in [true, false] {
        let d = mxfp8_dev(&gb10, bf16, "mxfp8");
        let p2 = run_plan(&d, 2, 7168, 3584, bf16, Epi::Add);
        assert_eq!((p2.steps.len(), kname(&p2)), (1, DEC));
        let mid = step_text(&p2.steps[0]).contains("#define MXD_MID_BF16 1");
        assert_eq!(mid, bf16);
        let p1 = run_plan(&d, 1, 7168, 3584, bf16, Epi::Add);
        assert!(kname(&p1) == GEMV && avoids(&p1, "lanes_mxfp8"));
    }
}

#[test]
fn mxfp8_decode_keeps_rules() {
    let dev = mxfp8_dev(&cuda_gb10("sm_121a"), false, "mxfp8");
    let rf = |d: &Device, m, n, k, e| run_plan(d, m, n, k, false, e);
    let no_d = |p: &tessera_lower::Plan| avoids(p, DEC);
    assert!(kname(&rf(&dev, 1, 64, 8192, Epi::Plain)) == "cuda_gemv_mxfp8_narrow");
    assert!(no_d(&rf(&dev, 1, 256, 8192, Epi::Plain)));
    assert!(no_d(&rf(&dev, 1, 8192, 8192, Epi::Relu2)));
    assert!(no_d(&rf(&dev, 256, 2048, 8192, Epi::Plain)));
    let (mut dk4, mut dn) = (dev.clone(), dev.clone());
    dk4.knobs.parse("fast_mm_mxfp8_sk:splits=4").unwrap();
    dn.knobs.parse("mxfp8_narrow:max_narrow_n=64").unwrap();
    assert!(no_d(&rf(&dk4, 4, 2048, 8192, Epi::Plain)));
    let (mut dtr, mut dtb) = (dev.clone(), dev.clone());
    dtr.knobs.parse("fast_mm_mxfp8:tall_rows=16").unwrap();
    dtb.knobs.parse("fast_mm_mxfp8:tall_min_blocks=2").unwrap();
    assert!(no_d(&rf(&dtr, 4, 2048, 8192, Epi::Plain)));
    assert!(no_d(&rf(&dtb, 4, 2048, 8192, Epi::Plain)));
    let mut dsk = dev.clone();
    dsk.knobs
        .parse("fast_mm_mxfp8_sk:reduce_min_blocks=2")
        .unwrap();
    assert!(no_d(&rf(&dsk, 4, 2048, 8192, Epi::Plain)));
    let (mut dscope, mut dother) = (dev.clone(), dev.clone());
    dscope
        .knobs
        .parse("fast_mm_mxfp8:tall_rows=16,rows=2..4")
        .unwrap();
    dother
        .knobs
        .parse("fast_mm_mxfp8:tall_rows=16,rows=1")
        .unwrap();
    assert!(no_d(&rf(&dscope, 4, 2048, 8192, Epi::Plain)));
    assert_eq!(kname(&rf(&dother, 4, 2048, 8192, Epi::Plain)), DEC);
    // M=1 narrow opt-out uses decode and Add->Rms stays fused.
    assert_eq!(kname(&rf(&dn, 1, 256, 512, Epi::Plain)), DEC);
    let p_rms = rf(&dev, 1, 1024, 3584, Epi::AddRms);
    assert_eq!(kname(&p_rms), GEMV);
    assert!(names(&p_rms).iter().any(|s| s.contains("add_rms")));
}

#[test]
fn decode_rejects_bf16_mid() {
    let (gb10, mx8) = (cuda_gb10("sm_121a"), named("mxfp8").unwrap());
    let pin = |a, o| Pins::default().pin("w", mx8).activations(a).outputs(o);
    let base = Device::default().on(gb10);
    for (n, rule) in [(2048u64, DEC), (256, NAR)] {
        let mk = |a, o| base.clone().pinned(pin(a, o)).favoring(rule);
        let p_mid = run_plan(&mk(BF16_FORM, F32_FORM), 2, n, 8192, true, Epi::Relu2);
        assert!(p_mid.steps.len() > 1, "n={n} got {:?}", names(&p_mid));
        let p_add = run_plan(&mk(BF16_FORM, F32_FORM), 2, n, 8192, true, Epi::Add);
        assert_eq!((p_add.steps.len(), p_add.steps[0].kernel.name()), (1, rule));
        assert!(step_text(&p_add.steps[0]).contains("#define MXD_MID_BF16 1"));
        let p_f32 = run_plan(&mk(F32_FORM, BF16_FORM), 2, n, 8192, false, Epi::Relu2);
        assert_eq!((p_f32.steps.len(), p_f32.steps[0].kernel.name()), (1, rule));
    }
}

type Case = (usize, usize, usize, u8);

fn dec_entry(m: usize, kind: u8) -> String {
    let k = ["wide", "nar4", "nar8"][usize::from(kind)];
    format!("cuda_mxfp8_dec_{k}_m{m}")
}

fn cuda_run_case(
    (s, bf16): (&Settings, bool),
    c: Case,
    w: &Tensor,
    x: &[f32],
    r: Option<&[f32]>,
    (form, extra): (&str, &[&str]),
) -> Vec<f32> {
    let ((rows, n, k, kind), mx8) = (c, named(form).unwrap());
    let act = if bf16 { BF16_FORM } else { F32_FORM };
    let entry = dec_entry(rows, kind);
    let rule = [DEC, NAR][usize::from(kind != 0)];
    let pins = Pins::default().pin("w", mx8).activations(act).outputs(act);
    let mut dev = Device::guess(s).pinned(pins).favoring(rule);
    let kvs: &[&str] = match kind {
        0 => &["narrow_max_n=0", "narrow8_max_n=0"],
        2 => &["narrow8_max_n=512", "narrow8_min_k=4096"],
        _ => &["narrow_max_n=512", "narrow_min_k=2048", "narrow8_max_n=0"],
    };
    for opts in [&["max_rows=4"][..], kvs, extra] {
        dev = with_knobs(dev, DEC, opts);
    }
    let epi = if r.is_some() { Epi::Add } else { Epi::Plain };
    let plan = run_plan(&dev, rows as u64, n as u64, k as u64, bf16, epi);
    let tag = ["mxfp8_", "mxfp8p_"][usize::from(form == "mxfp8p")];
    let want = entry.replacen("mxfp8_", tag, 1);
    let step = &plan.steps[0];
    let src = step_text(step);
    assert_eq!((plan.steps.len(), step_entry(step)), (1, want.as_str()));
    assert_eq!(src.contains("#define W_I8 1"), form == "mxint8");
    for (key, def) in [("nar4_warps=", "MXD_NAR4_WARPS"), ("evict=", "MXD_EVICT")] {
        if let Some(v) = extra.iter().find_map(|kv| kv.strip_prefix(key)) {
            assert_eq!(prefix_def(src, def).as_deref(), Some(v));
        }
    }
    let mut ins = vec![act_in(vec![rows, k], x, bf16)];
    if let Some(rv) = r {
        ins.push(act_in(vec![rows, n], rv, bf16));
    }
    gpu_out(plan, s, &[w], &ins)
}

#[test]
fn mxfp8_decode_cuda_parity() {
    let Some(s) = cuda_settings() else { return };
    let cases = [
        1usize, 1024, 2048, 0, 0, 1, 1024, 256, 0, 0, 1, 1024, 512, 0, 0, 1, 1024, 768, 0, 0, 1,
        1025, 768, 0, 0, 1, 1024, 1536, 0, 0, 1, 7168, 3584, 0, 0, 2, 7168, 3584, 0, 1, 2, 1024,
        1280, 0, 0, 4, 1024, 1280, 0, 0, 3, 1024, 2048, 0, 0, 4, 1024, 2048, 0, 0, 2, 256, 2304, 1,
        0, 3, 256, 2048, 1, 0, 4, 256, 2048, 1, 0, 2, 256, 4096, 2, 0, 3, 256, 4096, 2, 0, 4, 256,
        4352, 2, 0, 2, 1024, 1536, 0, 1, 1, 1025, 576, 0, 0, 2, 1025, 608, 0, 0, 4, 1025, 896, 0,
        1, 2, 256, 2560, 1, 0, 2, 256, 3072, 1, 0, 3, 256, 3072, 1, 0, 4, 256, 3072, 1, 0, 2, 256,
        3584, 1, 0, 4, 256, 2080, 1, 1, 1, 1, 576, 0, 0, 2, 256, 5120, 1, 0, 4, 256, 5120, 1, 1,
    ];
    let tail_i8 = [
        1usize, 1025, 576, 0, 0, 2, 1025, 608, 0, 0, 4, 1025, 896, 0, 1, 2, 256, 2080, 1, 0, 4,
        256, 2080, 1, 0,
    ];
    for (wf, list) in [("mxfp8", &cases[..]), ("mxint8", &tail_i8[..])] {
        let form = named(wf).unwrap();
        for bf16 in [false, true] {
            let act = if bf16 { BF16_FORM } else { F32_FORM };
            for v in list.chunks(5) {
                let (c, add) = ((v[0], v[1], v[2], v[3] as u8), v[4] != 0);
                let (rows, n, k, kind) = c;
                let mut rng = Noise(9000 + (rows + n + k + usize::from(add)) as u64);
                let w_t = rand_tensor(&mut rng, vec![n, k], 0.25, form);
                let x_r: Vec<_> = (0..rows * k).map(|_| rng.draw() * 0.5).collect();
                let r_r = add.then(|| (0..rows * n).map(|_| rng.draw() * 0.5).collect::<Vec<_>>());
                let mut ins = vec![Tensor::f32(vec![rows, k], act.roundtrip(&x_r))];
                if let Some(rv) = &r_r {
                    ins.push(Tensor::f32(vec![rows, n], act.roundtrip(rv)));
                }
                let epi = if add { Epi::Add } else { Epi::Plain };
                let g = linear_graph(n as u64, k as u64, false, epi);
                let exp = ref_out(&g, std::slice::from_ref(&w_t), &ins);
                let extra: &[&str] = match (kind, k) {
                    (1, 2560) => &["nar4_warps=5"],
                    (1, 3072) => &["nar4_warps=6"],
                    (1, 3584) => &["nar4_warps=7"],
                    _ => &[],
                };
                let got = cuda_run_case((&s, bf16), c, &w_t, &x_r, r_r.as_deref(), (wf, extra));
                let tol = if bf16 { 0.2 } else { 1e-3 };
                let tag = format!("{wf} {} {add} {bf16} k={k}", dec_entry(rows, kind));
                // Planar layout produces matching values (lane grouping differs).
                if wf == "mxfp8" && extra.is_empty() && k.is_multiple_of(256) {
                    let planar =
                        cuda_run_case((&s, bf16), c, &w_t, &x_r, r_r.as_deref(), ("mxfp8p", &[]));
                    assert_close(&exp, &planar, 0.9999, tol, &format!("{tag} planar"));
                }
                assert_close(&exp, &got, 0.9999, tol, &tag);
            }
        }
    }
}

#[test]
fn mxfp8p_sm120_defaults() {
    let sm120 = cuda_sized("sm_120", "NVIDIA RTX 5090", 170, 1792e9, Some(true));
    let ev = |p: &tessera_lower::Plan| prefix_def(step_text(&p.steps[0]), "MXD_EVICT");
    let kn = |d: &Device, m, n, k, b| kname(&plain(d, m, n, k, b));
    for bf16 in [false, true] {
        let d = mxfp8_dev(&sm120, bf16, "mxfp8p");
        for k in [512u64, 1024, 2048, 4096, 8192] {
            let p = plain(&d, 1, 2048, k, bf16);
            let s = &p.steps[0];
            let got = (p.steps.len(), s.kernel.name(), step_entry(s));
            assert_eq!(got, (1, DEC, "cuda_mxfp8p_dec_wide_m1"), "k={k} {bf16}");
            assert_eq!(ev(&p).as_deref(), Some("2"));
        }
        for m in 2..=4u64 {
            let p = plain(&d, m, 8192, 2048, bf16);
            let pn = plain(&d, m, 256, 8192, bf16);
            let (w, n) = (step_entry(&p.steps[0]), step_entry(&pn.steps[0]));
            assert!(kname(&p) == DEC && w == format!("cuda_mxfp8p_dec_wide_m{m}"));
            assert!(kname(&pn) == NAR && n.starts_with("cuda_mxfp8p_dec_nar"));
            assert_eq!([ev(&p).as_deref(), ev(&pn).as_deref()], [Some("2"); 2]);
        }
    }
    let d = mxfp8_dev(&sm120, true, "mxfp8p");
    let kd = |kv: &[&str]| with_knobs(d.clone(), DEC, kv);
    assert_ne!(kn(&kd(&["max_rows=2"]), 3, 8192, 2048, true), DEC);
    let g = linear_graph(2048, 2048, true, Epi::Plain);
    let rep = tessera_lower::explain(&g, 0, &[(Rows, 1)], &d).unwrap();
    for (nm, val) in [("max_rows", 4usize), ("evict", 2usize)] {
        let hit = rep.knobs.iter().any(|k| {
            k.chosen && k.kernel == DEC && k.name == nm && k.value == Some(val) && k.from != "unset"
        });
        assert!(hit, "explain missing {nm}={val}: {:?}", rep.knobs);
    }
    for (kv, want) in [("evict=1", "1"), ("evict=0", "0")] {
        let p = plain(&kd(&[kv]), 1, 2048, 2048, true);
        assert_eq!(ev(&p).as_deref(), Some(want));
    }
    let d8 = with_knobs(d, GEMV, &["warps=8"]);
    assert_eq!(kn(&d8, 1, 2048, 2048, true), GEMV);
    for arch in ["sm_121", "sm_121a"] {
        for b in [false, true] {
            let dp = mxfp8_dev(&cuda_gb10(arch), b, "mxfp8p");
            assert_eq!(kn(&dp, 1, 2048, 2048, b), GEMV);
        }
    }
    let dn = mxfp8_dev(&sm120, true, "mxfp8");
    for (n, k, want) in [
        (2048u64, 1024u64, GEMV),
        (2048, 2048, "cuda_gemv_mxfp8_narrow"),
        (2048, 4096, "cuda_gemv_mxfp8_narrow"),
        (2048, 8192, "cuda_gemv_mxfp8_narrow"),
        (4096, 4096, GEMV),
    ] {
        assert_eq!(kn(&dn, 1, n, k, true), want);
    }
    for m in [3u64, 4] {
        assert_ne!(kn(&dn, m, 2048, 2048, true), DEC);
    }
}

fn planar_decode_parity_slice(s: &Settings, bf16: bool, evict: u64) {
    let (ev, mx8) = (format!("evict={evict}"), named("mxfp8p").unwrap());
    let (act, tol) = [(F32_FORM, 1e-3), (BF16_FORM, 0.2)][usize::from(bf16)];
    let specs: [(u8, usize, &[&str]); 3] = [
        (0, 128, &[]),
        (1, 256, &["narrow_min_k=256"]),
        (2, 256, &["narrow_min_k=256", "narrow8_min_k=256"]),
    ];
    for (kind, n, base_extra) in specs {
        let extra: Vec<_> = base_extra.iter().copied().chain([ev.as_str()]).collect();
        for m in (1 + usize::from(kind != 0))..=4 {
            for k in [256usize, 512, 768, 1024, 2048, 3584] {
                let mut rng = Noise(7000 + (m * 1000 + k + evict as usize * 7) as u64);
                let w_t = rand_tensor(&mut rng, vec![n, k], 0.25, mx8);
                let x_r: Vec<_> = (0..m * k).map(|_| rng.draw() * 0.5).collect();
                let g = linear_graph(n as u64, k as u64, false, Epi::Plain);
                let x_t = [Tensor::f32(vec![m, k], act.roundtrip(&x_r))];
                let exp = ref_out(&g, std::slice::from_ref(&w_t), &x_t);
                let c = (m, n, k, kind);
                let got = cuda_run_case((s, bf16), c, &w_t, &x_r, None, ("mxfp8p", &extra));
                let tag = format!("k{kind} m={m} k={k} b={bf16} e={evict}");
                assert_close(&exp, &got, 0.9999, tol, &tag);
            }
        }
    }
}
macro_rules! dec_parity {
    ($($name:ident: $b:expr, $e:expr;)*) => {$(
        #[test]
        fn $name() {
            if let Some(s) = cuda_settings() { planar_decode_parity_slice(&s, $b, $e); }
        }
    )*};
}
dec_parity!(
    mxfp8p_decode_parity_f32_ev0: false, 0;
    mxfp8p_decode_parity_f32_ev1: false, 1;
    mxfp8p_decode_parity_f32_ev2: false, 2;
    mxfp8p_decode_parity_bf16_ev0: true, 0;
    mxfp8p_decode_parity_bf16_ev1: true, 1;
    mxfp8p_decode_parity_bf16_ev2: true, 2;
);

#[test]
fn decode_knobs() {
    let base = mxfp8_dev(&cuda_gb10("sm_121a"), true, "mxfp8");
    let run = |m, n, k, fav, kvs: &[&str]| {
        let mut d = with_knobs(base.clone(), DEC, kvs);
        if fav {
            d = d.favoring(DEC);
        }
        run_plan(&d, m, n, k, true, Epi::Plain)
    };
    let hdr = |p: &tessera_lower::Plan| step_text(&p.steps[0]).split("// High").next().unwrap();
    let p0 = run(1, 2048, 8192, true, &[]);
    assert!(!hdr(&p0).contains("MXD_EVICT") && !hdr(&p0).contains("MXD_WIDE_"));
    let mut keys = Vec::new();
    let (w1, w2) = ("wide_m1_min_blocks=12", "wide_mn_min_blocks=7");
    let k_ev = ["evict=0", w1];
    let k_w8 = ["wide_warps=8", w1];
    let k_ww2 = ["wide_warps=8", w2];
    for (m, n, k, kvs, ds) in [
        (1, 2048, 8192, &k_ev[..], "EVICT 0,WIDE_M1_BLK 12"),
        (1, 2048, 8192, &k_w8, "WIDE_WARPS 8,WIDE_M1_BLK 6"),
        (2, 2048, 8192, &[w2], "WIDE_MN_BLK 7"),
        (2, 2048, 8192, &k_ww2, "WIDE_MN_BLK 3"),
        (2, 256, 2048, &["nar4_min_blocks=8"], "NAR4_BLK 8"),
        (2, 256, 8192, &["nar8_min_blocks=4"], "NAR8_BLK 4"),
    ] {
        let p = run(m, n, k, m == 1, kvs);
        for d in ds.split(',') {
            assert!(hdr(&p).contains(&format!("#define MXD_{d}")));
        }
        keys.push((p.steps[0].kernel.load_key(), p.steps[0].kernel.shape()));
    }
    assert_ne!(p0.steps[0].kernel.load_key(), keys[0].0);
    assert_eq!(keys[1].1, Some(Shape::grid((256, 1), 256)));
    for (k, kv) in [(8192, "narrow_max_n=0"), (2048, "narrow_min_k=8192")] {
        let p = run(2, 256, k, true, &[kv]);
        assert_eq!(p.steps[0].kernel.name(), DEC);
    }
    let sm120 = mxfp8_dev(&cuda_gb10("sm_120"), true, "mxfp8");
    for (m, n, k, want) in [
        (2, 256, 8192, "cuda_mxfp8_dec_nar8_m2"),
        (2, 1024, 4096, "cuda_mxfp8_dec_nar8_m2"),
        (2, 8192, 2048, "cuda_mxfp8_dec_wide_m2"),
        (3, 256, 8192, "tessera_mm_mxfp8_r8_sk"),
        (3, 8192, 2048, "tessera_mm_mxfp8_r8"),
        (4, 256, 8192, "tessera_mm_mxfp8_r8_sk"),
        (4, 8192, 2048, "tessera_mm_mxfp8_r8"),
    ] {
        let p = run_plan(&sm120, m, n, k, true, Epi::Plain);
        assert_eq!(step_entry(&p.steps[0]), want);
        if m == 2 {
            assert!(hdr(&p).contains("#define MXD_EVICT 2"));
        }
    }
    let dev = sm120.clone().favoring(NAR);
    let sm120_m4 = with_knobs(sm120, DEC, &["max_rows=4"]);
    let dev_m4 = sm120_m4.clone().favoring(NAR);
    for (m, n, k, w) in [
        (2, 256, 2560, 5),
        (2, 256, 3072, 6),
        (3, 256, 3072, 6),
        (4, 256, 3072, 6),
        (2, 256, 3584, 7),
        (2, 512, 3072, 4),
    ] {
        let d = if m > 2 { &dev_m4 } else { &dev };
        let p = plain(d, m, n, k, true);
        let kernel = &p.steps[0].kernel;
        assert_eq!(kernel.name(), NAR);
        assert_eq!(step_entry(&p.steps[0]), dec_entry(m as usize, 1));
        assert_eq!(kernel.shape(), Some(Shape::grid((n as usize, 1), 32 * w)));
        assert_eq!(kernel.needs().group_bytes, 4 * w * (136 + m as usize));
        assert!(hdr(&p).contains("MXD_EARLY 1"));
    }
    for m in [3, 4] {
        for n in [256, 257] {
            assert!(avoids(&plain(&dev, m, n, 3072, true), DEC));
        }
    }
    for (k, kv, w) in [(3072, "nar4_warps=7", 7), (4096, "nar8_warps=5", 5)] {
        let p = plain(&with_knobs(dev.clone(), DEC, &[kv]), 2, 512, k, true);
        let shape = p.steps[0].kernel.shape();
        assert_eq!(shape, Some(Shape::grid((512, 1), 32 * w)));
    }
    let p = plain(&sm120_m4, 4, 8192, 2048, true);
    assert_eq!(step_entry(&p.steps[0]), "cuda_mxfp8_dec_wide_m4");
    let sm121 = mxfp8_dev(&cuda_gb10("sm_121"), true, "mxfp8");
    for (m, n, k, want, want_w) in [
        (2, 256, 8192, "cuda_mxfp8_dec_nar4_m2", 4usize),
        (3, 4096, 2048, "cuda_mxfp8_dec_wide_m3", 4),
        (3, 4096, 5120, "cuda_mxfp8_dec_nar4_m3", 5),
        (3, 4096, 6144, "cuda_mxfp8_dec_nar4_m3", 6),
        (4, 4096, 5120, "cuda_mxfp8_dec_nar4_m4", 5),
        (4, 4096, 6144, "cuda_mxfp8_dec_nar4_m4", 6),
        (4, 3584, 7168, "cuda_mxfp8_dec_nar4_m4", 7),
    ] {
        let p = run_plan(&sm121, m, n, k, true, Epi::Plain);
        assert_eq!(step_entry(&p.steps[0]), want);
        assert!(hdr(&p).contains("#define MXD_EVICT 2"));
        if want.contains("_nar4_") {
            let grid = Some(Shape::grid((n as usize, 1), want_w * 32));
            assert_eq!(p.steps[0].kernel.shape(), grid);
            let warps = prefix_def(step_text(&p.steps[0]), "MXD_NAR4_WARPS");
            assert_eq!(warps, (want_w != 4).then(|| want_w.to_string()));
        }
    }
    let sm121_n8 = with_knobs(sm121.clone(), DEC, &["narrow8_max_n=4096"]);
    for k in [4096u64, 6144] {
        let p = plain(&sm121_n8, 4, 4096, k, true);
        assert_eq!(step_entry(&p.steps[0]), "cuda_mxfp8_dec_nar8_m4");
    }
    let mxi8 = mxfp8_dev(&cuda_gb10("sm_121"), true, "mxint8");
    let p_sg = run_plan(&mxi8, 3, 2560, 4096, true, Epi::SiluMul);
    assert!(p_sg.steps.len() == 1 && step_entry(&p_sg.steps[0]) == "cuda_mxfp8_dec_nar4_m3");
    assert!(hdr(&p_sg).contains("#define MXD_MID_BF16 1"));
    assert!(hdr(&p_sg).contains("#define MXD_ACT_BF16 1"));
    let g = linear_graph(2048, 8192, true, Epi::Plain);
    let rep = tessera_lower::explain(&g, 0, &[(Rows, 1)], &base).unwrap();
    assert!(rep.knobs.iter().any(|k| k.kernel == DEC));
}

#[test]
fn mxfp8_decode_scale_finite() {
    let (mx8, wv, xv) = (named("mxfp8").unwrap(), 2f32.powi(-96), 2f32.powi(125));
    // Tiny weight times huge activation stays finite when pre-scaled.
    assert_eq!(mx8.roundtrip(&[1.0; 32])[0], 1.0);
    assert_eq!(named("mxint8").unwrap().roundtrip(&[1.0; 32])[0], 1.0);
    let Some(s) = cuda_settings() else { return };
    for c in [
        (1, 1024, 2048, 0u8),
        (2, 1024, 2048, 0),
        (2, 256, 2048, 1),
        (2, 256, 4096, 2),
    ] {
        let (rows, n, k, kind) = c;
        let e = dec_entry(rows, kind);
        let (mut wr, mut xr) = (vec![0.0; n * k], vec![0.0; rows * k]);
        wr[0] = wv;
        (0..rows).for_each(|r| xr[r * k] = xv);
        let w_t = Tensor::f32(vec![n, k], mx8.roundtrip(&wr));
        for bf16 in [false, true] {
            let got = cuda_run_case((&s, bf16), c, &w_t, &xr, None, ("mxfp8", &[]));
            (0..rows).for_each(|r| assert_eq!(got[r * n], 2f32.powi(29), "{e} bf16={bf16}"));
        }
    }
    // BF16 intermediate rounds dot before residual add (exact cancellation).
    let (n, k, eps) = (1024, 512, 2.0f32.powi(-9));
    let (mut wr, mut xr, mut rr) = (vec![0.0; n * k], vec![0.0; 2 * k], vec![0.0; 2 * n]);
    (wr[0], wr[32], xr[0], xr[32], rr[0]) = (1.0, eps, 1.0, 1.0, -1.0);
    let w_t = Tensor::f32(vec![n, k], mx8.roundtrip(&wr));
    let run = |b| cuda_run_case((&s, b), (2, n, k, 0), &w_t, &xr, Some(&rr), ("mxfp8", &[]))[0];
    assert_eq!((run(true), run(false)), (0.0, eps));
    // Ascending tail FMA keeps [-A,0,A,A] finite.
    let (a, c_tail) = (2.0f32.powi(127), (1, 1024, 768, 0u8));
    for wf in ["mxfp8", "mxint8"] {
        let (mut wr, mut xr) = (vec![0.0; 1024 * 768], vec![0.0; 768]);
        wr[..768].fill(1.0);
        xr[512..516].copy_from_slice(&[-a, 0.0, a, a]);
        let w_t = Tensor::f32(vec![1024, 768], named(wf).unwrap().roundtrip(&wr));
        for bf16 in [false, true] {
            let got = cuda_run_case((&s, bf16), c_tail, &w_t, &xr, None, (wf, &[]));
            assert_eq!(got[0], a, "{wf} bf16={bf16}");
        }
    }
    // Cancelling chunks across nar4 stay finite via FP64 fallback.
    let (n4, k4) = (256usize, 6144usize);
    let (mut wr4, mut xr4) = (vec![0.0; n4 * k4], vec![0.0; 4 * k4]);
    wr4[..k4].fill(1.0);
    (xr4[0], xr4[512], xr4[2048]) = (a, -a, a);
    let w_t4 = Tensor::f32(vec![n4, k4], mx8.roundtrip(&wr4));
    let c4 = (4, n4, k4, 1u8);
    for bf16 in [false, true] {
        let got = cuda_run_case((&s, bf16), c4, &w_t4, &xr4, None, ("mxfp8", &[]));
        assert_eq!(got[0], a, "nar4_m4 cancel bf16={bf16}");
    }
}

#[test]
fn decode_k32_tail_lowering() {
    let gb10 = cuda_gb10("sm_121a");
    for name in ["mxfp8", "mxint8"] {
        let dev = mxfp8_dev(&gb10, true, name).favoring(DEC);
        for (m, n, k) in [(1u64, 7168u64, 576u64), (2, 7168, 608), (4, 7168, 896)] {
            let p = plain(&dev, m, n, k, true);
            assert_eq!((p.steps.len(), kname(&p)), (1, DEC));
            assert_eq!(step_entry(&p.steps[0]), format!("cuda_mxfp8_dec_wide_m{m}"));
            assert!(!step_text(&p.steps[0]).contains("#define MXD_NO_T256"));
            let w_i8 = step_text(&p.steps[0]).contains("#define W_I8 1");
            assert_eq!(w_i8, name == "mxint8");
        }
    }
}
