//! Tests for ReLU^2-fused MXFP8 decode GEMV rule.

mod common;

use tessera_rule_cases::testing::cuda::{
    cuda_settings, cuda_sized, opt_bf16_x, ref_out, step_entry, step_text,
};

use tessera_cuda_linear as _;
use tessera_device_linear as _;

use common::{act_in, assert_close, gpu_out, push_relu2, with_knobs};
use tessera_graph::DimName::Rows;
use tessera_graph::{Dim, E8M0, Graph, NodeId};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Device, Pins, Shape, lower};
use tessera_testkit::graphs::linear;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

fn spark_dev(pins: Pins) -> Device {
    let gpu = cuda_sized("sm_121a", "NVIDIA GB10", 48, 273e9, Some(true));
    Device::default().on(gpu).pinned(pins)
}

fn add_relu2(g: &mut Graph) -> (NodeId, NodeId) {
    let mat = g.entries[0].outputs[0].node;
    let ty = g.nodes[mat.0 as usize].ty.clone();
    let sq = push_relu2(g, mat, ty);
    g.entries[0].outputs[0].node = sq;
    (NodeId(sq.0 - 1), sq)
}

fn relu2_graph(k: u64, n: u64, bf16: bool) -> (Graph, NodeId, NodeId) {
    let mut g = opt_bf16_x(linear(&[Dim::bounded(Rows, 64)], k, n), bf16);
    let (relu, sq) = add_relu2(&mut g);
    (g, relu, sq)
}

fn mxfp8_pins(out_bf16: bool, act_bf16: bool) -> Pins {
    let mut pins = Pins::default().pin("w", named("mxfp8").expect("mxfp8 form"));
    if out_bf16 {
        pins = pins.outputs(BF16_FORM);
    }
    if act_bf16 {
        pins = pins.activations(BF16_FORM);
    }
    pins
}

#[test]
fn decode_mxfp8_relu2() {
    for (bf16, act) in [(false, false), (true, false), (true, true)] {
        let (g, _, _) = relu2_graph(8192, 8192, bf16);
        let plan = lower(&g, 0, &[(Rows, 1)], &spark_dev(mxfp8_pins(bf16, act))).expect("lowers");
        let s = &plan.steps[0];
        assert_eq!(
            (plan.steps.len(), s.kernel.name()),
            (1, "fast_gemv_mxfp8_relu2")
        );
        assert_eq!(step_entry(s), "tessera_gemv_mxfp8_relu2");
        assert_eq!(s.kernel.shape(), Some(Shape::grid((8192 / 8, 1), 256)));
        assert_eq!(step_text(s).contains("#define MID_BF16 1"), act);
    }
}

#[test]
fn decode_relu2_scoped_knobs() {
    let pins = Pins::default().pin("w", named("mxfp8").expect("mxfp8"));
    let mut g = linear(&[Dim::bounded(Rows, 64)], 8192, 8192);
    add_relu2(&mut g);
    let run =
        |gr: &Graph, ds: &[(_, u64)], d: &Device| lower(gr, 0, ds, d).unwrap().steps.remove(0);
    let base_key = run(&g, &[(Rows, 1)], &spark_dev(pins.clone()))
        .kernel
        .load_key();
    let dev_with = |sfx: &str| {
        let mut d = spark_dev(pins.clone());
        for kv in ["min_blocks=3", "load_hint=1", "unroll=4"] {
            d.knobs
                .parse(&format!("fast_gemv_mxfp8_relu2:{kv},{sfx}"))
                .unwrap();
        }
        d
    };
    let hit = dev_with("rows=1..1,chip=sm_121a");
    let st_hit = run(&g, &[(Rows, 1)], &hit);
    assert_ne!(st_hit.kernel.load_key(), base_key);
    for d in ["RELU2_BLK 3", "RELU2_LOAD 1", "RELU2_UNROLL 4"] {
        assert!(step_text(&st_hit).contains(&format!("#define GEMV_MXFP8_{d}")));
    }
    for sfx in ["rows=2..8", "chip=sm_89"] {
        assert_eq!(
            run(&g, &[(Rows, 1)], &dev_with(sfx)).kernel.load_key(),
            base_key
        );
    }
    let mut g_st = linear(&[], 8192, 8192);
    add_relu2(&mut g_st);
    assert!(step_text(&run(&g_st, &[], &hit)).contains("#define GEMV_MXFP8_RELU2_BLK 3"));
    g_st.dims.push(Dim::bounded(Rows, 64));
    let div = dev_with("rows=9..9,chip=sm_121a");
    assert!(step_text(&run(&g_st, &[(Rows, 9)], &div)).contains("#define GEMV_MXFP8_RELU2_BLK 3"));
    assert_eq!(run(&g_st, &[(Rows, 9)], &hit).kernel.load_key(), base_key);
    let gb10 = Device::default()
        .on(cuda_sized("sm_121", "NVIDIA GB10", 48, 273e9, Some(true)))
        .pinned(pins);
    let st_gb10 = run(&g, &[(Rows, 1)], &gb10);
    for d in ["RELU2_LOAD 1", "RELU2_UNROLL 1"] {
        assert!(step_text(&st_gb10).contains(&format!("#define GEMV_MXFP8_{d}")));
    }
}

#[test]
fn decode_relu2_shared() {
    let (mut g, relu, sq) = relu2_graph(8192, 8192, false);
    let out0 = g.entries[0].outputs[0].clone();
    g.entries[0]
        .outputs
        .push(tessera_graph::Output { node: relu, ..out0 });
    assert_eq!(g.entries[0].outputs[0].node, sq);
    let plan = lower(&g, 0, &[(Rows, 1)], &spark_dev(mxfp8_pins(false, false))).unwrap();
    assert!(
        plan.steps
            .iter()
            .all(|s| s.kernel.name() != "fast_gemv_mxfp8_relu2")
    );
}

#[test]
fn decode_cuda_parity() {
    // 1 + 1/256 rounds to 1.0 in BF16.
    let probe = 1.0f32 + 1.0 / 256.0;
    assert_eq!(BF16_FORM.roundtrip(&[probe])[0], 1.0);
    let Some(settings) = cuda_settings() else {
        return;
    };
    let form = named("mxfp8").expect("mxfp8 form");
    for (k, n) in [
        (2048usize, 1024usize),
        (2304, 1024),
        (2048, 256),
        (2304, 256),
    ] {
        let (g, _, _) = relu2_graph(k as u64, n as u64, false);
        let mut x_raw = vec![0.0f32; k];
        (x_raw[0], x_raw[32]) = (1.0, 1.0 / 256.0);
        let mut w_raw = vec![0.0f32; n * k];
        (w_raw[0], w_raw[32], w_raw[k]) = (1.0, 1.0, -1.0);
        let mut rng = Noise(17 + n as u64);
        for v in &mut w_raw[2 * k..] {
            *v = rng.draw() * 0.25;
        }
        let w_t = Tensor::f32(vec![n, k], form.roundtrip(&w_raw));
        let x_f32 = Tensor::f32(vec![1, k], F32_FORM.roundtrip(&x_raw));

        // BF16 intermediate rounding preserves bf16(1 + 1/256)^2 == 1.0.
        let (g_bf, _, _) = relu2_graph(k as u64, n as u64, true);
        let dev_bf = Device::guess(&settings).pinned(mxfp8_pins(true, true));
        let plan_bf = lower(&g_bf, 0, &[(Rows, 1)], &dev_bf).expect("lower bf16");
        assert_eq!(plan_bf.steps[0].kernel.name(), "fast_gemv_mxfp8_relu2");
        let x_bf = act_in(vec![1, k], &x_raw, true);
        let bf = gpu_out(plan_bf, &settings, &[&w_t], &[x_bf]);
        assert_eq!((bf[0], bf[1]), (1.0, 0.0), "bf16 mid/relu failed");

        // F32 path matches interpreter directly.
        let want = ref_out(&g, std::slice::from_ref(&w_t), std::slice::from_ref(&x_f32));
        let dev_f = Device::guess(&settings).pinned(mxfp8_pins(false, false));
        let plan_f = lower(&g, 0, &[(Rows, 1)], &dev_f).expect("lower f32");
        assert_eq!(plan_f.steps[0].kernel.name(), "fast_gemv_mxfp8_relu2");
        let got_f = gpu_out(plan_f, &settings, &[&w_t], &[x_f32]);
        let diff = max_abs_diff(&want, &got_f);
        assert!(diff <= 1e-4, "f32 parity mismatch: {diff:e}");
    }
}

#[test]
fn relu2_scale_finite() {
    let form = named("mxfp8").expect("mxfp8 form");
    let (w_val, x_val, want) = (2.0f32.powi(-96), 2.0f32.powi(125), 2.0f32.powi(58));
    // Tiny weight times huge activation stays finite when pre-scaled.
    assert_eq!(form.roundtrip(&[w_val; 32])[0], w_val);
    let Some(settings) = cuda_settings() else {
        return;
    };
    let (k, n) = (2048usize, 1024usize);
    let (mut w_raw, mut x_raw) = (vec![0.0f32; n * k], vec![0.0f32; k]);
    (w_raw[0], x_raw[0]) = (w_val, x_val);
    let w_t = Tensor::f32(vec![n, k], form.roundtrip(&w_raw));
    for bf16 in [false, true] {
        let (g, _, _) = relu2_graph(k as u64, n as u64, bf16);
        let dev = Device::guess(&settings)
            .pinned(mxfp8_pins(bf16, bf16))
            .favoring("fast_gemv_mxfp8_relu2");
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).expect("lower");
        assert_eq!(plan.steps[0].kernel.name(), "fast_gemv_mxfp8_relu2");
        let x_in = act_in(vec![1, k], &x_raw, bf16);
        let got = gpu_out(plan, &settings, &[&w_t], &[x_in]);
        assert_eq!(got[0], want, "bf16={bf16}: got={}", got[0]);
    }
}

/// CUDA parity of MXINT8 weight matmuls with the host.
#[test]
fn cuda_mxint8_parity() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    let form = named("mxint8").expect("mxint8 form");
    let mut rng = Noise(0x1A78_0001);
    let dev = Device::guess(&settings).pinned(Pins::all(form));
    let mut tile_x = dev.clone();
    tile_x.knobs.parse("fast_mm_mxfp8:mxint8_bf16_x=0").unwrap();
    for (k, n) in [(2048u64, 4096u64), (8192, 256), (4096, 2048), (288, 144)] {
        let g = linear(&[Dim::bounded(Rows, 1024)], k, n);
        let raw: Vec<f32> = (0..n * k).map(|_| rng.draw() * 0.5).collect();
        let w = Tensor::f32(vec![n as usize, k as usize], form.roundtrip(&raw));
        for m in [1u64, 2, 4, 8, 24, 64, 1024] {
            let xs = (0..m * k).map(|_| rng.draw()).collect();
            let x = Tensor::f32(vec![m as usize, k as usize], xs);
            let want = ref_out(&g, std::slice::from_ref(&w), std::slice::from_ref(&x));
            let got = [&dev, &tile_x].map(|d| {
                let plan = lower(&g, 0, &[(Rows, m)], d).unwrap();
                gpu_out(plan, &settings, &[&w], std::slice::from_ref(&x))
            });
            let same = got[0]
                .iter()
                .zip(&got[1])
                .all(|(p, q)| p.to_bits() == q.to_bits());
            let cos = cosine_f32(&got[0], &want);
            assert!(cos >= 0.9999 && same, "mxint8 {m}x{n}x{k}: cos={cos}");
        }
    }
}

fn w8_scaled_bf16(q: u8, eb: u8) -> u16 {
    let pk = |v: f32| u16::from_le_bytes(BF16_FORM.pack(&[v]).try_into().unwrap());
    if eb <= 246 {
        let eh = (u32::from(eb) + 7) << 7;
        let h = f32::from_bits(((u32::from(q) & 0x7F) | eh) << 16);
        let b = f32::from_bits(((u32::from(q) & 0x80) + (eh | 0x8000)) << 16);
        return pk(h + b);
    }
    let sc = if eb == 0xFF {
        f32::NAN
    } else {
        f32::from_bits(u32::from(eb) << 23)
    };
    pk(f32::from(q as i8) * sc)
}

fn dl_hilo3_1(v: f32) -> (f32, f32, f32) {
    let (u, au, fb) = (v.to_bits(), v.to_bits() & 0x7FFF_FFFF, f32::from_bits);
    if au >= 0x7F80_0000 {
        let h = if au > 0x7F80_0000 {
            0x7FC0_0000
        } else {
            u & 0xFFFF_0000
        };
        return (fb(h), 0.0, 0.0);
    }
    let h = fb(u & 0xFFFF_0000);
    let r1 = v - h;
    let m = fb(r1.to_bits() & 0xFFFF_0000);
    (h, m, fb((r1 - m).to_bits() & 0xFFFF_0000))
}

fn dl_dot_model(xs: &[f32], ws: &[f32]) -> f32 {
    let fb = f32::from_bits;
    let ok = |v: f32| v == 0.0 || v.abs() >= f32::MIN_POSITIVE;
    let (mut ah, mut am, mut al, mut st, mut any_t) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, false);
    for (&x, &w) in xs.iter().zip(ws) {
        let au = x.to_bits() & 0x7FFF_FFFF;
        if au != 0 && au < 0x0C80_0000 {
            any_t = true;
            continue;
        }
        let (h, m, l) = dl_hilo3_1(x);
        assert!(!x.is_finite() || (ok(h) && ok(m) && ok(l) && h + m + l == x));
        (ah, am, al) = (ah + h * w, am + m * w, al + l * w);
    }
    let mut acc = (ah + am) + al;
    if any_t {
        for (&x, &w) in xs.iter().zip(ws) {
            let (u, au) = (x.to_bits(), x.to_bits() & 0x7FFF_FFFF);
            let up = if au == 0 || au >= 0x0C80_0000 {
                0.0
            } else if au < 0x0080_0000 {
                fb((u & 0x8000_0000) | ((au as f32) * fb(0x1500_0000)).to_bits())
            } else {
                fb(u + (64 << 23))
            };
            let (h, m, l) = dl_hilo3_1(up);
            assert!(ok(h) && ok(m) && ok(l) && h + m + l == up);
            st = (st + h * w + m * w) + l * w;
        }
        acc = st.mul_add(2.0f32.powi(-64), acc);
    }
    acc
}

fn e4m3_split(e: u8) -> (f32, f32) {
    let (fb, u) = (f32::from_bits, u32::from(e));
    match e {
        0xFF => (fb(0x7FC0_0000), 1.0),
        0..=9 => (fb((u + 64) << 23), 2.0f32.powi(-64)),
        247..=254 => (fb((u - 16) << 23), 65536.0),
        _ => (fb(u << 23), 1.0),
    }
}

fn has_fixed(p: &tessera_lower::Plan, w: &str) -> bool {
    p.steps.iter().any(|s| {
        matches!(s.kernel.source(), tessera_lower::Source::Fixed { .. })
            && step_entry(s).starts_with(w)
    })
}

#[test]
fn mxint8_m_cliff() {
    for eb in 0u8..=255 {
        let sc = f32::from(E8M0(eb));
        for q in 0u8..=255 {
            let g = w8_scaled_bf16(q, eb);
            if eb == 255 {
                assert!(f32::from_bits(u32::from(g) << 16).is_nan());
            } else {
                assert_eq!(
                    g.to_le_bytes(),
                    BF16_FORM.pack(&[f32::from(q as i8) * sc])[..]
                );
            }
        }
    }
    let we = f32::from_bits(u32::from(w8_scaled_bf16(16, 123)) << 16);
    assert_eq!((we, we * 2.0f32.powi(125)), (1.0, 2.0f32.powi(125)));
    assert!((16.0f32 * 2.0f32.powi(125)).is_infinite());
    let fb = f32::from_bits;
    assert_eq!(
        fb(u32::from(w8_scaled_bf16(0x80, 247)) << 16),
        -2.0f32.powi(127)
    );
    // Exact 3-BF16 downward split + tiny-F32 pass + E4M3 split-scale.
    let p2 = |e: i32| 2.0f32.powi(e);
    for v in [f32::MAX, -f32::MAX, fb(0x7EFF_FFFF), 1.0 - p2(-23), 0.0] {
        let (h, m, l) = dl_hilo3_1(v);
        assert!(h.is_finite() && m.is_finite() && l.is_finite() && h + m + l == v);
        assert!(h.abs() <= v.abs() && (h + m).abs() <= v.abs());
    }
    assert_eq!(dl_hilo3_1(f32::INFINITY), (f32::INFINITY, 0.0, 0.0));
    assert!(dl_hilo3_1(fb(0x7F80_0001)).0.is_nan());
    for eb in 0u8..=254 {
        let pre = e4m3_split(eb).0;
        for q in (0u8..=255).filter(|q| (q & 0x7F) != 0x7F) {
            let (s, e, m) = (if q >= 128 { -1.0 } else { 1.0 }, (q >> 3) & 15, q & 7);
            let qv = s * if e == 0 {
                f32::from(m) * p2(-9)
            } else {
                (1.0 + f32::from(m) / 8.0) * p2(i32::from(e) - 7)
            };
            let wp = BF16_FORM.roundtrip(&[qv * pre])[0];
            assert!(
                wp == qv * pre && (wp == 0.0 || (wp.is_finite() && wp.abs() >= f32::MIN_POSITIVE))
            );
        }
    }
    let ((p_lo, s_lo), (p_hi, s_hi)) = (e4m3_split(1), e4m3_split(125));
    assert_eq!(((p2(-9) * p_lo) * p2(15)) * s_lo, p2(-120));
    assert_eq!(((2.0 * p_hi) * p2(127)) * s_hi, p2(126));
    let cs: &[(&[f32], &[f32], f32)] = &[
        (&[f32::MAX], &[0.5], f32::MAX * 0.5),
        (&[fb(0x7EFF_FFFF)], &[2.0], f32::MAX),
        (&[fb(0x3FFF_FFFF)], &[p2(127)], f32::MAX),
        (&[1.0 + p2(-10), 1.0], &[1.0, -1.0], p2(-10)),
        (&[1.0 - p2(-23), 1.0], &[p2(20), -p2(20)], -0.125),
        (&[fb(0x0000_0200)], &[p2(100)], p2(-40)),
        (&[fb(0x0000_0200), f32::MAX], &[p2(100), 0.0], p2(-40)),
        (&[fb(0x8000_0001)], &[p2(127)], -p2(-22)),
        (
            &[p2(-120) * (1.0 - p2(-23)), p2(-120)],
            &[p2(120), -p2(120)],
            -p2(-23),
        ),
    ];
    for &(xs, ws, want) in cs {
        assert_eq!(dl_dot_model(xs, ws), want);
    }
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
                    let tag = if m <= 16 {
                        "r16"
                    } else if m <= 32 {
                        "r32"
                    } else {
                        "r64"
                    };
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
    let sm75 = Device::default()
        .on(cuda_sized("sm_75", "T4", 40, 320e9, Some(false)))
        .pinned(bp.clone());
    let sm80 = Device::default()
        .on(cuda_sized("sm_80", "A100", 108, 1555e9, Some(false)))
        .pinned(bp.clone());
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
        for &m in &[1u64, 3, 8, 16, 17, 32, 33, 64] {
            let xs: Vec<f32> = (0..m * k).map(|_| rng.draw() * 0.5).collect();
            let xr = Tensor::f32(vec![m as usize, k as usize], BF16_FORM.roundtrip(&xs));
            let want = ref_out(&bg, std::slice::from_ref(&w), std::slice::from_ref(&xr));
            let xg = act_in(vec![m as usize, k as usize], &xs, true);
            let got = gpu_out(
                lower(&g, 0, &[(Rows, m)], &live).unwrap(),
                &set,
                &[&w],
                &[xg],
            );
            assert_close(&want, &got, 0.9995, 2e-1, &format!("mxint8 {m}x{n}x{k}"));
        }
    }
}

#[test]
fn mxint8_range_f32() {
    let (form, fp8, p2) = (named("mxint8").unwrap(), named("mxfp8").unwrap(), |e| {
        2.0f32.powi(e)
    });
    let pk = |is_fp8: bool, pts: &[(usize, f32)], want: &[u8]| {
        let mut b = [0.0f32; 32];
        for &(i, v) in pts {
            b[i] = v;
        }
        let f = if is_fp8 { fp8 } else { form };
        assert_eq!(&f.pack(&b)[..want.len()], want);
    };
    pk(false, &[(0, 1.0), (1, 127.0 / 16.0)], &[123, 16]);
    pk(false, &[(0, 1.0), (1, -1.0), (2, 127.0)], &[127, 1, 0xFF]);
    pk(false, &[(0, 0.5), (1, 63.5)], &[126, 1]);
    pk(
        true,
        &[(0, p2(-126) * p2(-9)), (1, 448.0 * p2(-126))],
        &[1, 0x01, 0x7E],
    );
    pk(
        false,
        &[(0, p2(20)), (1, -p2(20)), (2, 127.0 * p2(20))],
        &[147, 1, 0xFF, 127],
    );
    pk(
        false,
        &[(0, p2(100)), (2, 127.0 * p2(100))],
        &[227, 1, 0, 127],
    );
    pk(false, &[(0, 2.0), (1, 254.0)], &[128, 1, 127]);
    pk(true, &[(0, 0.5), (1, 112.0)], &[125, 0x40, 0x7E]);
    assert_eq!(
        (p2(-9) * p2(15) * p2(-126), 0.5 * p2(127)),
        (p2(-120), p2(126))
    );
    let (rows, k0) = ([Dim::bounded(Rows, 64)], &["mxint8_bf16_x=0"]);
    let gf = linear(&rows, 512, 80);
    let df = with_knobs(spark_dev(Pins::all(form)), "fast_mm_mxfp8", k0);
    for &(m, w) in &[(32u64, "r32"), (33, "r64")] {
        let p = lower(&gf, 0, &[(Rows, m)], &df).unwrap();
        let t = step_text(&p.steps[0]);
        assert!(step_entry(&p.steps[0]).starts_with(&format!("tessera_mm_mxfp8_{w}")));
        assert!(
            !t.contains("#define X_BF16 1")
                && t.contains("dl_hilo3_1")
                && t.contains("dl_tiny_up")
                && t.contains("dl_hilo3_norm")
        );
    }
    // E4M3 W8A16 uses split-scale for both small-weight and large-X range.
    let fp8_p = Pins::all(fp8).activations(BF16_FORM);
    let ge4 = opt_bf16_x(linear(&rows, 512, 80), true);
    let pe4 = lower(&ge4, 0, &[(Rows, 32)], &spark_dev(fp8_p.clone())).unwrap();
    let te4 = step_text(&pe4.steps[0]);
    assert!(
        step_entry(&pe4.steps[0]).starts_with("tessera_mm_mxfp8_r")
            && te4.contains("#define MM_MX_W8A16 1")
    );
    assert!(
        !te4.contains("#define W_I8")
            && te4.contains("fg_e4m3_split")
            && te4.contains("fg_e4m3_scaled")
    );
    let Some(set) = cuda_settings() else { return };
    let exec = |g: &Graph, m: u64, d: &Device, w: &Tensor, x: Tensor| {
        gpu_out(lower(g, 0, &[(Rows, m)], d).unwrap(), &set, &[w], &[x])
    };
    let (big, eps) = (p2(125), p2(-10));
    let bbf = Device::guess(&set).pinned(Pins::all(form).activations(BF16_FORM));
    for &(n, k) in &[(80u64, 4096u64), (2048, 4096)] {
        let g = opt_bf16_x(linear(&rows, k, n), true);
        let mut wr = vec![0.0f32; (n * k) as usize];
        (wr[0], wr[1]) = (1.0, 127.0 / 16.0);
        let w = Tensor::f32(vec![n as usize, k as usize], form.roundtrip(&wr));
        for &(m, sp, tag) in &[
            (32, "splits=1", "r32"),
            (32, "splits=2", "r32_sk"),
            (40, "splits=1", "r64"),
            (40, "splits=2", "r64_sk"),
        ] {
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
    let lf = with_knobs(
        Device::guess(&set).pinned(Pins::all(form)),
        "fast_mm_mxfp8",
        k0,
    );
    let mk_w = |pts: &[(usize, f32)]| {
        let mut r = vec![0.0f32; 80 * 512];
        for &(i, v) in pts {
            r[i] = v;
        }
        Tensor::f32(vec![80, 512], form.roundtrip(&r))
    };
    let wtc = mk_w(&[(0, 1.0), (1, -1.0), (2, 127.0)]);
    let wth = mk_w(&[(0, 0.5), (1, 63.5)]);
    let wtb = mk_w(&[(0, p2(20)), (1, -p2(20)), (2, 127.0 * p2(20))]);
    let wtt = mk_w(&[(0, p2(100)), (2, 127.0 * p2(100))]);
    let wto = mk_w(&[(0, 2.0), (1, 254.0)]);
    for m in [32usize, 33] {
        let (mut xr, mut xm, mut xb, mut xt, mut xo) = (
            vec![0.0f32; m * 512],
            vec![0.0f32; m * 512],
            vec![0.0f32; m * 512],
            vec![0.0f32; m * 512],
            vec![0.0f32; m * 512],
        );
        for r in [0, m - 1] {
            (xr[r * 512], xr[r * 512 + 1]) = (1.0 + eps, 1.0);
            (xb[r * 512], xb[r * 512 + 1]) = (1.0 - p2(-23), 1.0);
            (xt[r * 512], xo[r * 512]) = (f32::from_bits(0x0000_0200), f32::from_bits(0x7EFF_FFFF));
        }
        (xm[0], xt[1]) = (f32::MAX, f32::MAX);
        let x = Tensor::f32(vec![m, 512], xr);
        let want = ref_out(&gf, std::slice::from_ref(&wtc), std::slice::from_ref(&x));
        let got = exec(&gf, m as u64, &lf, &wtc, x);
        assert!((got[0] - eps).abs() <= 1e-6 && (got[(m - 1) * 80] - eps).abs() <= 1e-6);
        assert_close(&want, &got, 0.9999, 1e-5, &format!("f32 cancel m={m}"));
        let gb = exec(&gf, m as u64, &lf, &wtb, Tensor::f32(vec![m, 512], xb));
        assert!(gb[0] == -0.125 && gb[(m - 1) * 80] == -0.125);
        let gt = exec(&gf, m as u64, &lf, &wtt, Tensor::f32(vec![m, 512], xt));
        assert!(gt[0] == p2(-40) && gt[(m - 1) * 80] == p2(-40));
        let go = exec(&gf, m as u64, &lf, &wto, Tensor::f32(vec![m, 512], xo));
        assert!(go[0] == f32::MAX && go[(m - 1) * 80] == f32::MAX);
        let gm = exec(&gf, m as u64, &lf, &wth, Tensor::f32(vec![m, 512], xm));
        assert!(gm[0] == f32::MAX * 0.5 && gm[1..].iter().all(|&v| v == 0.0));
    }
    let de = Device::guess(&set).pinned(fp8_p);
    for &(w0, w1, x0, want) in &[
        (p2(-126) * p2(-9), 448.0 * p2(-126), p2(15), p2(-120)),
        (0.5, 112.0, p2(127), p2(126)),
    ] {
        let (mut we4, mut xe4) = (vec![0.0f32; 80 * 512], vec![0.0f32; 32 * 512]);
        (we4[0], we4[1], xe4[0]) = (w0, w1, x0);
        let wte = Tensor::f32(vec![80, 512], fp8.roundtrip(&we4));
        let ge = exec(&ge4, 32, &de, &wte, act_in(vec![32, 512], &xe4, true));
        assert!(ge[0] == want && ge[1..].iter().all(|&v| v == 0.0));
    }
}
