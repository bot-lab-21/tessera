//! CPU lowering, PTX PDL ordering, and CUDA parity for `cuda_mxint8_soa`.

mod common;

use common::{Epi, act_in, assert_close, cuda_gb10, gpu_out, lin_graph};
use std::process::Command;
use tessera_cuda_linear as _;
use tessera_device_linear as _;
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, Graph, PathSeg, TensorType};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Device, Pins, Shape, lower};
use tessera_rule_cases::testing::cuda::{cuda_settings, ref_out, step_entry, step_text};
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Linear, Model, Port, Role};

fn soa_chain_graph(n: u64, k: u64, dt: DType) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 16)]);
    let w = Linear::of(m.weight(
        &[PathSeg::Field("w".into())],
        TensorType::new(vec![n.into(), k.into()], dt),
    ));
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty: TensorType::new(vec![Rows.into(), k.into()], dt),
        }],
    );
    m.finish([(Role::Logits, &x.rms(1e-5).matmul(&w))])
}

#[allow(clippy::disallowed_methods, reason = "scratch dir for nvcc check")]
fn nvcc_run(src: &str, args: &[&str]) -> (bool, String) {
    let dir = std::env::temp_dir().join(format!("tessera_soa_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let cu = dir.join("kernel.cu");
    std::fs::write(&cu, src).expect("write cu");
    let out = Command::new("nvcc")
        .args(args)
        .arg(&cu)
        .current_dir(&dir)
        .output()
        .expect("nvcc");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let _ = std::fs::remove_dir_all(&dir);
    (out.status.success(), text)
}

#[test]
fn mxint8_soa_ling_gb10() {
    let (gb10, soa) = (cuda_gb10("sm_121"), named("mxint8_soa").unwrap());
    let cases = [
        (1u64, 4096u64, 320u64, Epi::Plain, false),
        (3, 4096, 320, Epi::Plain, false),
        (1, 4096, 2048, Epi::Plain, false),
        (3, 4096, 2048, Epi::Plain, false),
        (4, 4096, 2048, Epi::Plain, false),
        (1, 2048, 4096, Epi::Plain, false),
        (1, 5, 320, Epi::Plain, false),
        (4, 17, 576, Epi::Plain, false),
        (2, 2048, 4096, Epi::Plain, true),
        (3, 2048, 4096, Epi::Plain, true),
        (4, 2048, 4096, Epi::Plain, true),
        (3, 2560, 4096, Epi::SiluMul, true),
        (2, 17, 2560, Epi::Plain, true),
    ];
    for bf16 in [false, true] {
        let (f, dt) = if bf16 {
            (BF16_FORM, DType::Bf16)
        } else {
            (F32_FORM, DType::F32)
        };
        let dev = Device::default()
            .on(gb10.clone())
            .pinned(Pins::default().pin("w", soa).activations(f).outputs(f));
        for (m, n, k, epi, narrow) in cases {
            let p = lower(&lin_graph(16, n, k, dt, epi), 0, &[(Rows, m)], &dev).unwrap();
            let s = &p.steps[0];
            let (kname, tag, smem, gx) = if narrow {
                (
                    "cuda_mxint8_soa_narrow",
                    "nar4",
                    m as usize * 16,
                    n as usize,
                )
            } else {
                ("cuda_mxint8_soa", "wide", 0, (n as usize).div_ceil(4))
            };
            let entry = format!("cuda_mxint8_soa_{tag}_m{m}");
            assert_eq!(
                (p.steps.len(), s.kernel.name(), step_entry(s)),
                (1, kname, entry.as_str())
            );
            assert_eq!(s.kernel.needs().group_bytes, smem);
            assert_eq!(s.kernel.shape(), Some(Shape::grid((gx, 1), 128)));
            let src = step_text(s);
            assert!(src.contains("W_I8 1") && src.contains("SOA_EARLY 1"));
            assert!(narrow || src.contains("SOA_EVICT 1"));
            if bf16 && matches!(epi, Epi::SiluMul) {
                assert!(src.contains("SOA_ACT_BF16 1"));
            }
        }
        let pc = lower(&soa_chain_graph(64, 320, dt), 0, &[(Rows, 2)], &dev).unwrap();
        assert!(
            pc.steps.len() >= 2
                && step_entry(pc.steps.last().unwrap()) == "cuda_mxint8_soa_wide_m2"
        );
    }
}

#[test]
fn mxint8_soa_ptx() {
    if Command::new("nvcc").arg("--version").output().is_err() {
        return;
    }
    let soa = named("mxint8_soa").unwrap();
    let dev_w = Device::default().on(cuda_gb10("sm_121")).pinned(
        Pins::default()
            .pin("w", soa)
            .activations(BF16_FORM)
            .outputs(BF16_FORM),
    );
    let p1 = lower(
        &lin_graph(16, 64, 320, DType::Bf16, Epi::Plain),
        0,
        &[(Rows, 1)],
        &dev_w,
    )
    .unwrap();
    let src1 = step_text(&p1.steps[0]);
    assert!(src1.contains("#define SOA_EARLY 1\n"));
    let src0 = src1.replace("#define SOA_EARLY 1\n", "");
    let (ok, ptx0) = nvcc_run(&src0, &["-arch=sm_121a", "--std=c++17", "-ptx", "-o", "-"]);
    assert!(ok, "nvcc ptx SOA_EARLY=0 failed:\n{ptx0}");
    let entries: Vec<_> = ptx0
        .split(".visible .entry cuda_mxint8_soa_")
        .skip(1)
        .collect();
    assert_eq!(entries.len(), 7, "expected all 7 SoA entry points");
    for chunk in entries {
        let body = chunk.split("\n}").next().unwrap_or(chunk);
        let wait = body.find("griddepcontrol.wait;").expect("missing pdl wait");
        assert!(
            !body[..wait].contains("ld.global"),
            "global load before pdl wait"
        );
    }
    for (tag, src) in [("early0", src0.as_str()), ("early1", src1)] {
        let (ok, log) = nvcc_run(
            src,
            &[
                "-arch=sm_121a",
                "--std=c++17",
                "-cubin",
                "--ptxas-options=-v",
                "-o",
                "k.cubin",
            ],
        );
        assert!(ok, "nvcc cubin {tag} failed:\n{log}");
        for l in log.lines().filter(|l| l.contains("spill")) {
            assert!(
                l.contains("0 bytes spill stores, 0 bytes spill loads"),
                "{tag}: {l}"
            );
        }
    }
}

#[test]
fn mxint8_soa_cuda() {
    let Some(set) = cuda_settings() else { return };
    let (soa, mut rng) = (named("mxint8_soa").unwrap(), Noise(0x50A0_121A));
    let mut draw = |n: usize, s: f32| (0..n).map(|_| rng.draw() * s).collect::<Vec<_>>();
    for bf16 in [false, true] {
        let (f, dt, tol) = if bf16 {
            (BF16_FORM, DType::Bf16, 5e-2)
        } else {
            (F32_FORM, DType::F32, 2e-3)
        };
        let dev =
            Device::guess(&set).pinned(Pins::default().pin("w", soa).activations(f).outputs(f));
        for (m, n, k, epi) in [
            (1u64, 64u64, 320u64, Epi::Plain),
            (3, 17, 576, Epi::Plain),
            (4, 5, 320, Epi::Plain),
            (2, 64, 2560, Epi::Plain),
            (3, 17, 2560, Epi::SiluMul),
        ] {
            let (mu, nu, ku) = (m as usize, n as usize, k as usize);
            let w = Tensor::f32(vec![nu, ku], soa.roundtrip(&draw(nu * ku, 0.25)));
            let rx = draw(mu * ku, 0.5);
            let mut x_ref = vec![Tensor::f32(vec![mu, ku], f.roundtrip(&rx))];
            let mut x_gpu = vec![act_in(vec![mu, ku], &rx, bf16)];
            if matches!(epi, Epi::SiluMul) {
                let ro = draw(mu * nu, 0.5);
                x_ref.push(Tensor::f32(vec![mu, nu], f.roundtrip(&ro)));
                x_gpu.push(act_in(vec![mu, nu], &ro, bf16));
            }
            let plan = lower(&lin_graph(16, n, k, dt, epi), 0, &[(Rows, m)], &dev).unwrap();
            assert!(plan.steps[0].kernel.name().starts_with("cuda_mxint8_soa"));
            let want = ref_out(
                &lin_graph(16, n, k, DType::F32, epi),
                std::slice::from_ref(&w),
                &x_ref,
            );
            let got = gpu_out(plan, &set, &[&w], &x_gpu);
            assert_close(
                &want,
                &got,
                0.9995,
                tol,
                &format!("soa {m}x{n}x{k} bf16={bf16}"),
            );
        }
        // Chained producer -> SoA launch exercises live PDL ordering.
        let w = Tensor::f32(vec![17, 320], soa.roundtrip(&draw(17 * 320, 0.25)));
        let rx = draw(2 * 320, 0.5);
        let plan = lower(&soa_chain_graph(17, 320, dt), 0, &[(Rows, 2)], &dev).unwrap();
        let want = ref_out(
            &soa_chain_graph(17, 320, DType::F32),
            std::slice::from_ref(&w),
            &[Tensor::f32(vec![2, 320], f.roundtrip(&rx))],
        );
        let got = gpu_out(plan, &set, &[&w], &[act_in(vec![2, 320], &rx, bf16)]);
        assert_close(&want, &got, 0.999, tol, &format!("soa chain bf16={bf16}"));
    }
    // F32 cancellation and scale-range finite checks on SoA GEMV.
    let (eps, big) = (2.0f32.powi(-10), 2.0f32.powi(125));
    let (mut w_can, mut x_can) = (vec![0.0f32; 17 * 320], vec![0.0f32; 2 * 320]);
    (w_can[0], w_can[1], w_can[2]) = (1.0, -1.0, 127.0);
    (x_can[0], x_can[1], x_can[320], x_can[321]) = (1.0 + eps, 1.0, 1.0 + eps, 1.0);
    let wt = Tensor::f32(vec![17, 320], soa.roundtrip(&w_can));
    let dev_f = Device::guess(&set).pinned(Pins::default().pin("w", soa));
    let got = gpu_out(
        lower(
            &lin_graph(16, 17, 320, DType::F32, Epi::Plain),
            0,
            &[(Rows, 2)],
            &dev_f,
        )
        .unwrap(),
        &set,
        &[&wt],
        &[Tensor::f32(vec![2, 320], x_can)],
    );
    assert!((got[0] - eps).abs() <= 1e-6 && (got[17] - eps).abs() <= 1e-6);

    let (mut w_hi, mut x_hi) = (vec![0.0f32; 17 * 320], vec![0.0f32; 320]);
    (w_hi[0], w_hi[1], x_hi[0]) = (1.0, 127.0 / 16.0, big);
    let wt_hi = Tensor::f32(vec![17, 320], soa.roundtrip(&w_hi));
    let dev_bf = Device::guess(&set).pinned(
        Pins::default()
            .pin("w", soa)
            .activations(BF16_FORM)
            .outputs(F32_FORM),
    );
    let got_hi = gpu_out(
        lower(
            &lin_graph(16, 17, 320, DType::Bf16, Epi::Plain),
            0,
            &[(Rows, 1)],
            &dev_bf,
        )
        .unwrap(),
        &set,
        &[&wt_hi],
        &[act_in(vec![1, 320], &x_hi, true)],
    );
    assert!(got_hi[0] == big && got_hi[1..].iter().all(|&v| v == 0.0));
}
