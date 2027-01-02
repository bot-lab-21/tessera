//! Tests for coalesced chunk128 and WY scan fast paths.
use tessera_attention as _;
use tessera_cuda_delta as _;
use tessera_cuda_delta_hh as _;
use tessera_graph::{DType::Bf16 as Bf, DimName::Rows};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_kernels as _;
use tessera_lower::{Backend, Compute, Device, Pins, form::BF16_FORM, lower};
use tessera_rule_cases::testing::cuda::step_entry;
use tessera_rule_cases::testing::delta::{delta_io, hh_graph};
use tessera_rule_cases::testing::live::bf16_io;
use tessera_rule_cases::testing::{diff_cos, gpu_runs, retyped, to_f32, tuned, visible};
use tessera_run::open;

#[test]
fn co128_chunk_scan_parity() {
    let Some(settings) = gpu_runs(Backend::Cuda).filter(visible) else {
        return;
    };
    let base = Device::guess(&settings).with_compute(Compute::Bf16);
    let bp = bf16_io(Pins::all(BF16_FORM));

    // Coalesced chunk128 fast path (width=64) and fallback (width=24).
    for (hh, width) in [(2u32, 64usize), (3, 64), (5, 64), (3, 24)] {
        for bf in [false, true] {
            {
                let dtype = 0u32;
                let gr = hh_graph(4, [4, 2, 128, width as u64], hh);
                let (g, d0) = if bf {
                    (retyped(gr.clone(), Bf, Bf), base.clone().pinned(bp.clone()))
                } else {
                    (gr.clone(), base.clone())
                };
                let dev = tuned(
                    &d0,
                    &["cuda_delta_hh_wy:enabled=0", "cuda_delta_hh_co:enabled=0"],
                );
                let p = lower(&g, 0, &[(Rows, 64)], &dev).unwrap();
                assert_eq!(
                    step_entry(&p.steps[0]),
                    if bf {
                        "cuda_delta_hh_128_bf16"
                    } else {
                        "cuda_delta_hh_128"
                    }
                );
                let mut st = Store::default();
                let mut run = open(p, &settings).unwrap();
                let sl: Vec<u32> = (0..64u32).map(|i| i % 3).collect();
                let mut cur = [0u32; 3];
                let po: Vec<u32> = sl
                    .iter()
                    .enumerate()
                    .map(|(i, &s)| {
                        let c = &mut cur[s as usize];
                        if i == 25 {
                            *c = 0;
                        } else if i == 40 && *c > 0 {
                            return *c - 1;
                        }
                        let v = *c;
                        *c += 1;
                        v
                    })
                    .collect();
                let dm = [4, 2, 128, width, hh as usize];
                let (di, ri) = delta_io(
                    dm,
                    [&sl, &po],
                    bf,
                    940 + u64::from(hh) * 7 + u64::from(dtype),
                );
                let got = to_f32(&run.run(&di.each_ref().map(Tensor::view)).unwrap().remove(0));
                let want = run_kept(&gr, &[], &mut st, 0, &ri).unwrap().remove(0);
                let (err, cos) = diff_cos(&got, want.floats().unwrap());
                let (tol, mc) = if bf || dtype != 0 {
                    (2e-2, 0.998)
                } else {
                    (1e-3, 0.9999)
                };
                assert!(
                    got.iter().all(|x| x.is_finite()) && err < tol && cos >= mc,
                    "co128 hh={hh} dv={width} bf={bf} dtype={dtype}: {err:.4e} {cos:.6}"
                );
            }
        }
    }

    // Scan v2 fast path and seqs > 32 fallback.
    if base.platform.bf16_tile().is_none() {
        return;
    }
    let dbf = base.clone().pinned(bp);
    let d_f4 = tuned(&dbf, &["cuda_delta_hh_wy:fused=4"]);
    for (seqs, sl, po, seed) in [
        (
            8u64,
            (0..512u32).map(|i| i / 64).collect::<Vec<_>>(),
            (0..512u32).map(|i| i % 64).collect::<Vec<_>>(),
            960u64,
        ),
        (
            8u64,
            (0..300u32)
                .map(|i| [0u32, 3, 7][(i / 100) as usize])
                .collect::<Vec<_>>(),
            (0..300u32).map(|i| i % 100).collect::<Vec<_>>(),
            961u64,
        ),
        (
            36u64,
            (0..288u32).map(|i| i / 8).collect::<Vec<_>>(),
            (0..288u32).map(|i| i % 8).collect::<Vec<_>>(),
            962u64,
        ),
    ] {
        let gr = hh_graph(seqs, [4, 2, 128, 64], 3);
        let g = retyped(gr.clone(), Bf, Bf);
        let p = lower(&g, 0, &[(Rows, sl.len() as u64)], &d_f4).unwrap();
        assert_eq!(step_entry(&p.steps[0]), "cuda_delta_hh_wy_scan_v2");
        assert_eq!(step_entry(&p.steps[1]), "cuda_delta_hh_wy_bf16_v32");
        let mut run = open(p, &settings).unwrap();
        let mut st = Store::default();
        let (di, ri) = delta_io([4, 2, 128, 64, 3], [&sl, &po], true, seed);
        let got = to_f32(&run.run(&di.each_ref().map(Tensor::view)).unwrap().remove(0));
        let want = run_kept(&gr, &[], &mut st, 0, &ri).unwrap().remove(0);
        let (err, cos) = diff_cos(&got, want.floats().unwrap());
        assert!(
            got.iter().all(|x| x.is_finite()) && err < 2e-2 && cos >= 0.999,
            "scan seqs={seqs}: {err:.4e} {cos:.6}"
        );
    }
}
