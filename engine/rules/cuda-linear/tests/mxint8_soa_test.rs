//! CPU lowering, PTX PDL ordering, and CUDA parity for `cuda_mxint8_soa`.

mod common;

use common::{Epi, act_in, assert_close, cuda_gb10, gpu_out, lin_graph};
use std::path::Path;
use tessera_cuda_linear as _;
use tessera_device_linear as _;
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, Graph, PathSeg, TensorType};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Device, Pins, Shape, lower};
use tessera_rule_cases::testing::cuda::{cuda_settings, ref_out, step_entry, step_text};
use tessera_testkit::{Noise, Scratch, run};
use tessera_trace::{EntryKind, Linear, Model, Port, Role};

fn chain_g(n: u64, k: u64, dt: DType) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 16)]);
    let wt = TensorType::new(vec![n.into(), k.into()], dt);
    let w = Linear::of(m.weight(&[PathSeg::Field("w".into())], wt));
    let ty = TensorType::new(vec![Rows.into(), k.into()], dt);
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty,
        }],
    );
    m.finish([(Role::Logits, &x.rms(1e-5).matmul(&w))])
}

fn nvcc_run(src: &str, args: &[&str]) -> (bool, String) {
    let p = "/usr/local/cuda/bin/nvcc";
    let bin = if Path::new(p).exists() { p } else { "nvcc" };
    let dir = Scratch::new("soa");
    let cu = dir.join("k.cu");
    std::fs::write(&cu, src).unwrap();
    let full: Vec<_> = args.iter().copied().chain([cu.to_str().unwrap()]).collect();
    run(bin, &full, &dir)
}

fn parse_spills(log: &str) -> Vec<(usize, usize, usize)> {
    let n = |p: &str, s: &str| p.trim().strip_suffix(s)?.trim().parse().ok();
    log.lines()
        .filter_map(|l| {
            let mut i = l.split(',');
            let a = n(i.next()?, "bytes stack frame")?;
            let b = n(i.next()?, "bytes spill stores")?;
            let c = n(i.next()?, "bytes spill loads")?;
            i.next().is_none().then_some((a, b, c))
        })
        .collect()
}

#[test]
fn mxint8_soa_ling_gb10() {
    let (gb10, soa) = (cuda_gb10("sm_121"), named("mxint8_soa").unwrap());
    let wide = [
        (1, 4096, 320),
        (3, 4096, 320),
        (1, 4096, 2048),
        (3, 4096, 2048),
    ];
    let w2 = [(4, 4096, 2048), (1, 2048, 4096), (1, 5, 320), (4, 17, 576)];
    let nar = [
        (2, 2048, 4096),
        (3, 2048, 4096),
        (4, 2048, 4096),
        (2, 17, 2560),
    ];
    for bf16 in [false, true] {
        let (f, dt) = if bf16 {
            (BF16_FORM, DType::Bf16)
        } else {
            (F32_FORM, DType::F32)
        };
        let pins = Pins::default().pin("w", soa).activations(f).outputs(f);
        let dev = Device::default().on(gb10.clone()).pinned(pins);
        let check = |m: u64, n: u64, k: u64, epi: Epi, is_n: bool| {
            let p = lower(&lin_graph(16, n, k, dt, epi), 0, &[(Rows, m)], &dev).unwrap();
            let s = &p.steps[0];
            let (kn, tag, sm, gx) = if is_n {
                (
                    "cuda_mxint8_soa_narrow",
                    "nar4",
                    m as usize * 16,
                    n as usize,
                )
            } else {
                ("cuda_mxint8_soa", "wide", 0, (n as usize).div_ceil(4))
            };
            let want = format!("cuda_mxint8_soa_{tag}_m{m}");
            assert_eq!(
                (p.steps.len(), s.kernel.name(), step_entry(s)),
                (1, kn, want.as_str())
            );
            assert_eq!(s.kernel.needs().group_bytes, sm);
            assert_eq!(s.kernel.shape(), Some(Shape::grid((gx, 1), 128)));
            let t = step_text(s);
            assert!(t.contains("W_I8 1") && t.contains("SOA_EARLY 1"));
            assert!(is_n || t.contains("SOA_EVICT 1"));
            assert!(!(bf16 && matches!(epi, Epi::SiluMul)) || t.contains("SOA_ACT_BF16 1"));
        };
        for &(m, n, k) in wide.iter().chain(&w2) {
            check(m, n, k, Epi::Plain, false);
        }
        for &(m, n, k) in &nar {
            check(m, n, k, Epi::Plain, true);
        }
        check(3, 2560, 4096, Epi::SiluMul, true);
        let pc = lower(&chain_g(64, 320, dt), 0, &[(Rows, 2)], &dev).unwrap();
        let last = step_entry(pc.steps.last().unwrap());
        assert!(pc.steps.len() >= 2 && last == "cuda_mxint8_soa_wide_m2");
    }
}

#[test]
fn ptxas_spill_parser() {
    let s = "ptxas: a\n 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n\
             8 bytes stack frame, 40 bytes spill stores, 0 bytes spill loads\n";
    assert_eq!(parse_spills(s), vec![(0, 0, 0), (8, 40, 0)]);
    assert!(parse_spills("").is_empty());
}

#[test]
#[ignore = "requires nvcc (CUDA toolkit)"]
fn mxint8_soa_ptx() {
    let soa = named("mxint8_soa").unwrap();
    let pins = Pins::default()
        .pin("w", soa)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let dev = Device::default().on(cuda_gb10("sm_121")).pinned(pins);
    let g = lin_graph(16, 64, 320, DType::Bf16, Epi::Plain);
    let src1 = step_text(&lower(&g, 0, &[(Rows, 1)], &dev).unwrap().steps[0]);
    assert!(src1.contains("#define SOA_EARLY 1\n"));
    let src0 = src1.replace("#define SOA_EARLY 1\n", "");
    let (ok, ptx) = nvcc_run(&src0, &["-arch=sm_121a", "--std=c++17", "-ptx", "-o", "-"]);
    assert!(ok, "nvcc ptx failed:\n{ptx}");
    let ents: Vec<_> = ptx
        .split(".visible .entry cuda_mxint8_soa_")
        .skip(1)
        .collect();
    assert_eq!(ents.len(), 7);
    for c in ents {
        let body = c.split("\n}").next().unwrap_or(c);
        let w = body.find("griddepcontrol.wait;").expect("missing pdl wait");
        assert!(
            !body[..w].contains("ld.global"),
            "global load before pdl wait"
        );
    }
    let fl = [
        "-arch=sm_121a",
        "--std=c++17",
        "-cubin",
        "--ptxas-options=-v",
        "-o",
        "k.cubin",
    ];
    for (tag, src) in [("early0", src0.as_str()), ("early1", src1)] {
        let (ok, log) = nvcc_run(src, &fl);
        assert!(ok, "nvcc cubin {tag} failed:\n{log}");
        let sp = parse_spills(&log);
        assert!(
            sp.len() == 7 && sp.iter().all(|&v| v == (0, 0, 0)),
            "{tag}: {sp:?}"
        );
    }
}

#[test]
fn mxint8_soa_cuda() {
    let Some(set) = cuda_settings() else { return };
    let (soa, mut rng) = (named("mxint8_soa").unwrap(), Noise(0x50A0_121A));
    let mut draw = |n: usize, s: f32| (0..n).map(|_| rng.draw() * s).collect::<Vec<_>>();
    let exec = |g: &Graph, m: u64, d: &Device, w: &Tensor, xs: &[Tensor]| {
        gpu_out(lower(g, 0, &[(Rows, m)], d).unwrap(), &set, &[w], xs)
    };
    let cs = [
        (1, 64, 320, false),
        (3, 17, 576, false),
        (4, 5, 320, false),
        (2, 64, 2560, false),
        (3, 17, 2560, true),
    ];
    for bf16 in [false, true] {
        let (f, dt, tol) = if bf16 {
            (BF16_FORM, DType::Bf16, 5e-2)
        } else {
            (F32_FORM, DType::F32, 2e-3)
        };
        let pins = Pins::default().pin("w", soa).activations(f).outputs(f);
        let dev = Device::guess(&set).pinned(pins);
        for (m, n, k, sw) in cs {
            let epi = if sw { Epi::SiluMul } else { Epi::Plain };
            let (mu, nu, ku) = (m as usize, n as usize, k as usize);
            let w = Tensor::f32(vec![nu, ku], soa.roundtrip(&draw(nu * ku, 0.25)));
            let rx = draw(mu * ku, 0.5);
            let mut xr = vec![Tensor::f32(vec![mu, ku], f.roundtrip(&rx))];
            let mut xg = vec![act_in(vec![mu, ku], &rx, bf16)];
            if sw {
                let ro = draw(mu * nu, 0.5);
                xr.push(Tensor::f32(vec![mu, nu], f.roundtrip(&ro)));
                xg.push(act_in(vec![mu, nu], &ro, bf16));
            }
            let p = lower(&lin_graph(16, n, k, dt, epi), 0, &[(Rows, m)], &dev).unwrap();
            assert!(p.steps[0].kernel.name().starts_with("cuda_mxint8_soa"));
            let want = ref_out(
                &lin_graph(16, n, k, DType::F32, epi),
                std::slice::from_ref(&w),
                &xr,
            );
            assert_close(&want, &gpu_out(p, &set, &[&w], &xg), 0.9995, tol, "soa");
        }
        let w = Tensor::f32(vec![17, 320], soa.roundtrip(&draw(17 * 320, 0.25)));
        let rx = draw(2 * 320, 0.5);
        let wr = [Tensor::f32(vec![2, 320], f.roundtrip(&rx))];
        let want = ref_out(&chain_g(17, 320, DType::F32), std::slice::from_ref(&w), &wr);
        let got = exec(
            &chain_g(17, 320, dt),
            2,
            &dev,
            &w,
            &[act_in(vec![2, 320], &rx, bf16)],
        );
        assert_close(&want, &got, 0.999, tol, "soa chain");
    }
    let (eps, big) = (2.0f32.powi(-10), 2.0f32.powi(125));
    let (mut wc, mut xc) = (vec![0.0f32; 17 * 320], vec![0.0f32; 2 * 320]);
    (wc[0], wc[1], wc[2]) = (1.0, -1.0, 127.0);
    (xc[0], xc[1], xc[320], xc[321]) = (1.0 + eps, 1.0, 1.0 + eps, 1.0);
    let wt = Tensor::f32(vec![17, 320], soa.roundtrip(&wc));
    let df = Device::guess(&set).pinned(Pins::default().pin("w", soa));
    let gf = lin_graph(16, 17, 320, DType::F32, Epi::Plain);
    let got = exec(&gf, 2, &df, &wt, &[Tensor::f32(vec![2, 320], xc)]);
    assert!((got[0] - eps).abs() <= 1e-6 && (got[17] - eps).abs() <= 1e-6);
    let (mut wh, mut xh) = (vec![0.0f32; 17 * 320], vec![0.0f32; 320]);
    (wh[0], wh[1], xh[0]) = (1.0, 127.0 / 16.0, big);
    let wth = Tensor::f32(vec![17, 320], soa.roundtrip(&wh));
    let pbf = Pins::default()
        .pin("w", soa)
        .activations(BF16_FORM)
        .outputs(F32_FORM);
    let dbf = Device::guess(&set).pinned(pbf);
    let gbf = lin_graph(16, 17, 320, DType::Bf16, Epi::Plain);
    let gh = exec(&gbf, 1, &dbf, &wth, &[act_in(vec![1, 320], &xh, true)]);
    assert!(gh[0] == big && gh[1..].iter().all(|&v| v == 0.0));
}
