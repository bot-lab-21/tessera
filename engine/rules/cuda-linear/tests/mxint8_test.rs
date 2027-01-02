//! CUDA MXINT8 weight matmul tests for `fast_mm_mxfp8`.

use std::io::Write;
use std::process::{Command, Stdio};
use std::slice::from_ref;
use tessera_cuda_linear as _;
use tessera_device_linear as _;
use tessera_graph::DimName::Rows;
use tessera_graph::{Dim, Graph};
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Device, Pins, lower};
use tessera_rule_cases::testing::{
    cuda::assert_close, cuda::cuda_settings, cuda::cuda_sized, cuda::gpu_out, cuda::opt_bf16_x,
    cuda::ref_out, cuda::step_entry, cuda::step_text, cuda::with_knobs, picked::act_in,
};
use tessera_testkit::graphs::linear;
use tessera_testkit::{Noise, cosine_f32};

fn spark_dev(pins: Pins) -> Device {
    let gpu = cuda_sized("sm_121a", "NVIDIA GB10", 48, 273e9, Some(true));
    Device::default().on(gpu).pinned(pins)
}

/// CUDA parity of MXINT8 weight matmuls with the host.
#[test]
fn cuda_mxint8_parity() {
    let Some(set) = cuda_settings() else { return };
    let (form, mut rng) = (named("mxint8").expect("mxint8 form"), Noise(0x1A78_0001));
    let dev = Device::guess(&set).pinned(Pins::all(form));
    let tx = with_knobs(dev.clone(), "fast_mm_mxfp8", &["mxint8_bf16_x=0"]);
    for (k, n) in [(2048u64, 4096u64), (8192, 256), (4096, 2048), (288, 144)] {
        let g = linear(&[Dim::bounded(Rows, 1024)], k, n);
        let raw: Vec<f32> = (0..n * k).map(|_| rng.draw() * 0.5).collect();
        let w = Tensor::f32(vec![n as usize, k as usize], form.roundtrip(&raw));
        for m in [1u64, 2, 4, 8, 24, 64, 1024] {
            let xs = (0..m * k).map(|_| rng.draw()).collect();
            let x = Tensor::f32(vec![m as usize, k as usize], xs);
            let want = ref_out(&g, from_ref(&w), from_ref(&x));
            let run = |d| {
                let pl = lower(&g, 0, &[(Rows, m)], d).unwrap();
                gpu_out(pl, &set, &[&w], from_ref(&x))
            };
            let got = [&dev, &tx].map(run);
            let same = got[0]
                .iter()
                .zip(&got[1])
                .all(|(p, q)| p.to_bits() == q.to_bits());
            let cos = cosine_f32(&got[0], &want);
            assert!(cos >= 0.9999 && same, "mxint8 {m}x{n}x{k}: cos={cos}");
        }
    }
}

fn has_fixed(p: &tessera_lower::Plan, w: &str) -> bool {
    let f =
        |s: &tessera_lower::Step| matches!(s.kernel.source(), tessera_lower::Source::Fixed { .. });
    p.steps.iter().any(|s| f(s) && step_entry(s).starts_with(w))
}

#[test]
fn mxint8_m_cliff() {
    let (rows, form) = ([Dim::bounded(Rows, 256)], named("mxint8").unwrap());
    for bf16 in [false, true] {
        let af = if bf16 { BF16_FORM } else { F32_FORM };
        let dev = spark_dev(Pins::all(form).activations(af).outputs(af));
        let dsk = with_knobs(dev.clone(), "fast_mm_mxfp8_sk", &["splits=2"]).favoring("fast_mm");
        for &(n, k) in &[(2048u64, 4096u64), (4096, 2048), (10256, 4096)] {
            let g = opt_bf16_x(linear(&rows, k, n), bf16);
            for m in [16u64, 17, 32, 33, 64, 65] {
                let p = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
                if m <= 64 {
                    let tag = ["r16", "r32", "r64"][usize::from(m > 16) + usize::from(m > 32)];
                    let s = &p.steps[0];
                    assert!(step_entry(s).starts_with(&format!("tessera_mm_mxfp8_{tag}")));
                    let t = step_text(s);
                    assert!(t.contains("W_I8") && t.contains("fg_w8_scaled"));
                    assert_eq!(t.contains("#define X_BF16 1"), bf16);
                } else {
                    assert!(has_fixed(&p, "tessera_mm_mxi8"));
                }
            }
            for &(m, w) in &[(32u64, "r32_sk"), (40, "r64_sk")] {
                let p = lower(&g, 0, &[(Rows, m)], &dsk).unwrap();
                assert_eq!(step_entry(&p.steps[0]), format!("tessera_mm_mxfp8_{w}"));
            }
        }
    }
    // Pre-SM80 keeps 16-row MXINT8 cap for BF16 range.
    let bp = Pins::all(form).activations(BF16_FORM).outputs(BF16_FORM);
    let d = |c| Device::default().on(c).pinned(bp.clone());
    let sm75 = d(cuda_sized("sm_75", "T4", 40, 320e9, Some(false)));
    let sm80 = d(cuda_sized("sm_80", "A100", 108, 1555e9, Some(false)));
    let gb = opt_bf16_x(linear(&rows, 4096, 2048), true);
    for m in [17u64, 40] {
        let p75 = lower(&gb, 0, &[(Rows, m)], &sm75).unwrap();
        let p80 = lower(&gb, 0, &[(Rows, m)], &sm80).unwrap();
        assert!(has_fixed(&p75, "tessera_mm_mxi8"));
        assert!(step_entry(&p80.steps[0]).starts_with("tessera_mm_mxfp8_r"));
    }
    let Some(set) = cuda_settings() else { return };
    let (mut rng, live) = (Noise(0x4C1F_F121), Device::guess(&set).pinned(bp));
    for &(n, k) in &[(80u64, 4096u64), (2048, 4096), (4096, 2048), (10256, 4096)] {
        let (bg, g) = (linear(&rows, k, n), opt_bf16_x(linear(&rows, k, n), true));
        let raw: Vec<f32> = (0..n * k).map(|_| rng.draw() * 0.25).collect();
        let w = Tensor::f32(vec![n as usize, k as usize], form.roundtrip(&raw));
        for m in [1u64, 3, 8, 16, 17, 32, 33, 64] {
            let xs: Vec<f32> = (0..m * k).map(|_| rng.draw() * 0.5).collect();
            let xr = Tensor::f32(vec![m as usize, k as usize], BF16_FORM.roundtrip(&xs));
            let want = ref_out(&bg, from_ref(&w), from_ref(&xr));
            let xg = act_in(vec![m as usize, k as usize], &xs, true);
            let pl = lower(&g, 0, &[(Rows, m)], &live).unwrap();
            assert_close(
                &want,
                &gpu_out(pl, &set, &[&w], &[xg]),
                0.9995,
                2e-1,
                "mxint8",
            );
        }
    }
}

#[test]
fn mxint8_range_f32() {
    let (form, fp8) = (named("mxint8").unwrap(), named("mxfp8").unwrap());
    let (p2, fb) = (|e: i32| 2.0f32.powi(e), f32::from_bits);
    let (w2, w10, w12, wn, a2) = (p2(20), p2(100), p2(126), p2(-126), 448.0 * 256.0);
    let (aw, p_w2) = (448.0 * wn, [(0, w2), (1, -w2), (2, 127.0 * w2)]);
    let p_256 = [(0, 256.0), (1, a2), (32, 256.0), (33, a2), (48, 256.0)];
    let p_wn = [(0, wn), (1, aw), (32, wn), (33, aw), (48, wn)];
    let p_tc = [(0, p2(120)), (32, p2(120)), (48, p2(114))];
    let p_mb = [(0, p2(120)), (16, p2(120)), (32, 1.0)];
    type Pt = (usize, f32);
    type Case<'a> = (u8, usize, bool, &'a [Pt], &'a [Pt], f32);
    let pks: &[(bool, &[Pt], &[u8])] = &[
        (false, &[(0, 1.0), (32, 1.0), (48, 1.0)], &[121, 64]),
        (false, &[(0, 1.0), (1, 127.0 / 16.0)], &[123, 16]),
        (false, &[(0, 1.0), (1, -1.0), (2, 127.0)], &[127, 1, 0xFF]),
        (false, &[(0, 0.5), (1, 63.5)], &[126, 1]),
        (true, &[(0, wn * p2(-9)), (1, aw)], &[1, 0x01, 0x7E]),
        (false, &p_w2, &[147, 1, 0xFF, 127]),
        (false, &[(0, w10), (2, 127.0 * w10)], &[227, 1, 0, 127]),
        (false, &[(0, 2.0), (1, 254.0)], &[128, 1, 127]),
        (false, &[(0, w12), (1, w12), (2, w12)], &[247, 64, 64, 64]),
        (true, &[(0, 0.5), (1, 112.0)], &[125, 0x40, 0x7E]),
        (true, &p_256, &[135, 0x38, 0x7E]),
        (false, &[(0, 256.0), (32, 256.0), (48, 256.0)], &[129, 64]),
        (true, &p_wn, &[1, 0x38, 0x7E]),
        (false, &p_tc, &[241, 64]),
        (false, &p_mb, &[241, 64]),
    ];
    for &(fp, pts, want) in pks {
        let mut b = [0.0f32; 32];
        pts.iter()
            .filter(|&&(i, _)| i < 32)
            .for_each(|&(i, v)| b[i] = v);
        assert_eq!(&(if fp { fp8 } else { form }).pack(&b)[..want.len()], want);
    }
    let (mut bt1, mut bx1) = ([0.0f32; 32], [0.0f32; 32]);
    (bt1[0], bt1[16], bx1[0], bx1[16]) = (p2(120), p2(114), w12, w10);
    let (pk1, rx1) = (form.pack(&bt1), fp8.roundtrip(&bx1));
    let rb = BF16_FORM.roundtrip(&bx1);
    assert_eq!((pk1[0], pk1[1], pk1[17]), (241, 64, 1));
    assert_eq!((rx1[0], rx1[16], rb[16]), (w12, 0.0, w10));
    assert_eq!((p2(-9) * p2(15) * wn, 0.5 * p2(127)), (p2(-120), w12));
    let (rows, k0) = ([Dim::bounded(Rows, 64)], &["mxint8_bf16_x=0"]);
    let gf = linear(&rows, 512, 80);
    let ge4 = opt_bf16_x(linear(&rows, 512, 80), true);
    let fp8_p = Pins::all(fp8).activations(BF16_FORM);
    let no_sk = |d| with_knobs(d, "fast_mm_mxfp8_sk", &["splits=1"]).favoring("fast_mm");
    let df = no_sk(with_knobs(spark_dev(Pins::all(form)), "fast_mm_mxfp8", k0));
    let db = no_sk(spark_dev(Pins::all(form).activations(BF16_FORM)));
    let de4 = no_sk(spark_dev(fp8_p.clone()));
    let a100 = cuda_sized("sm_80", "A100", 108, 1555e9, Some(false));
    let d8 = no_sk(Device::default().on(a100).pinned(fp8_p.clone()));
    let chk_pp = |src: &str, arch: u32, want: [usize; 5]| {
        let (da, p) = (format!("-D__CUDA_ARCH__={arch}"), Stdio::piped);
        let mut c = Command::new("cc");
        c.args(["-E", "-P", "-x", "c++", &da, "-"])
            .stdin(p())
            .stdout(p());
        let mut ch = c.spawn().unwrap();
        ch.stdin.take().unwrap().write_all(src.as_bytes()).unwrap();
        let out = ch.wait_with_output().unwrap();
        assert!(out.status.success());
        let s = String::from_utf8(out.stdout).unwrap();
        let pats = "fg_mx64_sub_mma,dl_ovf_fold(,dl_ovf_fold<false>(,mma::mma_mx8(,xw >> 4u";
        let got: Vec<_> = pats.split(',').map(|q| s.matches(q).count()).collect();
        assert_eq!(got, want);
    };
    for &(m, w) in &[(32u64, "r32"), (33, "r64")] {
        let want = format!("tessera_mm_mxfp8_{w}");
        let we = format!("{want}{}", if m == 33 { "_dbuf" } else { "" });
        let lw = |g, d| lower(g, 0, &[(Rows, m)], d).unwrap().steps.remove(0);
        let st = [lw(&gf, &df), lw(&ge4, &db), lw(&ge4, &de4), lw(&ge4, &d8)];
        let [t, tb, te, t8] = st.each_ref().map(step_text);
        assert!(step_entry(&st[0]) == want && step_entry(&st[1]) == want);
        assert!(step_entry(&st[2]) == we && step_entry(&st[3]) == want);
        let d = |s: &str, p| s.contains(p);
        assert!(d(t, "#define W_I8 1") && !d(t, "#define X_BF16 1"));
        assert!(d(tb, "#define W_I8 1") && d(tb, "#define X_BF16 1"));
        assert!(!d(te, "#define W_I8") && d(te, "#define X_BF16 1"));
        assert_eq!(d(te, "#define MM_MX_W8A16 1"), m == 32);
        assert!(!d(t8, "#define W_I8") && !d(t8, "#define MM_MX_W8A16"));
        assert!(d(t8, "#define X_BF16 1"));
        chk_pp(t, 1210, [3, 3, 2, 0, 1]);
        chk_pp(t, 800, [3, 3, 2, 0, 1]);
        chk_pp(tb, 1210, [2, 3, 1, 0, 0]);
        let ew = [[0, 1, 0, 2, 0], [0, 2, 0, 1, 0]][usize::from(m == 32)];
        chk_pp(te, 1210, ew);
        chk_pp(t8, 800, [2, 3, 1, 0, 0]);
    }
    let Some(set) = cuda_settings() else { return };
    let exec = |g: &Graph, m: u64, d: &Device, w: &Tensor, x: Tensor, fp: bool| {
        let p = lower(g, 0, &[(Rows, m)], d).unwrap();
        let e = step_entry(&p.steps[0]);
        let nat = fp
            && d.platform.mxfp8_tile().is_some()
            && !step_text(&p.steps[0]).contains("#define MM_MX_W8A16 1");
        let r64 = e == "tessera_mm_mxfp8_r64" || (fp && e == "tessera_mm_mxfp8_r64_dbuf");
        assert!((m == 32 && e == "tessera_mm_mxfp8_r32") || (m != 32 && r64));
        (nat, gpu_out(p, &set, &[w], &[x]))
    };
    let (big, eps, gd) = (p2(125), p2(-10), Device::guess(&set));
    let bbf = gd.clone().pinned(Pins::all(form).activations(BF16_FORM));
    let sk = [(32, "splits=1", "r32"), (32, "splits=2", "r32_sk")];
    let sk2 = [(40, "splits=1", "r64"), (40, "splits=2", "r64_sk")];
    for &(n, k) in &[(80u64, 4096u64), (2048, 4096)] {
        let g = opt_bf16_x(linear(&rows, k, n), true);
        let mut wr = vec![0.0f32; (n * k) as usize];
        (wr[0], wr[1]) = (1.0, 127.0 / 16.0);
        let w = Tensor::f32(vec![n as usize, k as usize], form.roundtrip(&wr));
        for (m, sp, tag) in sk.into_iter().chain(sk2) {
            let d = with_knobs(bbf.clone(), "fast_mm_mxfp8_sk", &[sp]).favoring("fast_mm");
            let p = lower(&g, 0, &[(Rows, m)], &d).unwrap();
            assert_eq!(step_entry(&p.steps[0]), format!("tessera_mm_mxfp8_{tag}"));
            let mut xr = vec![0.0f32; (m * k) as usize];
            xr[0] = big;
            let x = act_in(vec![m as usize, k as usize], &xr, true);
            let got = gpu_out(p, &set, &[&w], &[x]);
            assert!(got[0] == big && got[1..].iter().all(|&v| v == 0.0));
        }
    }
    let fd = gd.clone().pinned(Pins::all(form));
    let lf = no_sk(with_knobs(fd, "fast_mm_mxfp8", k0));
    let (lb, de) = (no_sk(bbf), no_sk(gd.pinned(fp8_p)));
    let mk_w = |&(fp, pts, _): &(bool, &[Pt], &[u8])| {
        let mut r = vec![0.0f32; 80 * 512];
        pts.iter().for_each(|&(i, v)| r[i] = v);
        Tensor::f32(vec![80, 512], (if fp { fp8 } else { form }).roundtrip(&r))
    };
    let ws: Vec<_> = pks.iter().map(mk_w).collect();
    let mk_x = |m: usize, b: bool, pts: &[Pt], ex: &[Pt]| {
        let (mut r, o) = (vec![0.0f32; m * 512], (m - 1) * usize::from(b) * 512);
        pts.iter().for_each(|&(c, v)| (r[c], r[o + c]) = (v, v));
        ex.iter().for_each(|&(c, v)| r[c] = v);
        r
    };
    let (x9, xm, x0, x1) = (p2(119), -(1.0 + p2(-22)), fb(0x0000_0200), fb(0x7EFF_FFFF));
    let xc1 = [(0, -p2(26)), (32, p2(26)), (48, 1.0)];
    let xtc = [(0, -p2(-103)), (32, p2(-103)), (48, p2(-123))];
    let xmb = [(0, p2(-103)), (16, -p2(-103)), (32, p2(-10))];
    let xeo = [(0, x9), (32, x9), (48, -1.5 * x9)];
    let xnc = [(0, -w12), (32, w12), (48, w10)];
    let cases: &[Case<'_>] = &[
        (0, 3, false, &[(0, f32::MAX)], &[], f32::MAX * 0.5),
        (0, 5, true, &[(0, 1.0 - p2(-23)), (1, 1.0)], &[], -0.125),
        (0, 6, true, &[(0, x0)], &[(1, f32::MAX)], p2(-40)),
        (0, 7, true, &[(0, x1)], &[], f32::MAX),
        (0, 8, true, &[(0, 3.0), (1, xm), (2, 2.0)], &[], f32::MAX),
        (0, 0, true, &xc1, &[], 1.0),
        (0, 13, true, &xtc, &[], p2(-9)),
        (0, 14, true, &xmb, &[], p2(-10)),
        (1, 11, true, &xeo, &[], p2(126)),
        (2, 4, false, &[(0, p2(15))], &[], p2(-120)),
        (2, 9, false, &[(0, p2(127))], &[], w12),
        (2, 10, true, &[(0, -x9), (32, x9), (48, x9)], &[], p2(127)),
        (2, 10, true, &xeo, &[], p2(126)),
        (2, 12, true, &xnc, &[], p2(-26)),
    ];
    for m in [32usize, 33] {
        let xr = mk_x(m, true, &[(0, 1.0 + eps), (1, 1.0)], &[]);
        let x = Tensor::f32(vec![m, 512], xr);
        let want = ref_out(&gf, from_ref(&ws[2]), from_ref(&x));
        let (_, got) = exec(&gf, m as u64, &lf, &ws[2], x, false);
        assert!((got[0] - eps).abs() <= 1e-6 && (got[(m - 1) * 80] - eps).abs() <= 1e-6);
        assert_close(&want, &got, 0.9999, 1e-5, &format!("f32 cancel m={m}"));
        for &(md, wi, b, p, e, y) in cases {
            let xr = mk_x(m, b, p, e);
            let x = act_in(vec![m, 512], &xr, md > 0);
            let (g, d) = [(&gf, &lf), (&ge4, &lb), (&ge4, &de)][usize::from(md)];
            let (nat, got) = exec(g, m as u64, d, &ws[wi], x, md == 2);
            let t = (m - 1) * 80;
            let ok = |(i, &v): (usize, &f32)| i == 0 || (b && i == t) || v == 0.0;
            if nat && wi == 12 {
                let xq = Tensor::f32(vec![m, 512], fp8.roundtrip(&xr));
                let qr = ref_out(&gf, from_ref(&ws[wi]), from_ref(&xq));
                assert!(qr[0] == 0.0 && got == qr);
            } else {
                assert!(got[0] == y && (!b || got[t] == y) && got.iter().enumerate().all(ok));
            }
        }
    }
}
