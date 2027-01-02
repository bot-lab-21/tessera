//! CUDA and ROCm multi-Householder delta parity checks.
use tessera_attention as _;
use tessera_cuda_delta as _;
use tessera_cuda_delta_hh as _;
use tessera_gpukit::platform::Platform;
use tessera_graph::DType::Bf16 as Bf;
use tessera_graph::DimName::Rows;
use tessera_graph::Graph;
use tessera_interp::{Store, Tensor, run_kept};
use tessera_kernels as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::*;
use tessera_rule_cases::testing::cuda::{step_entry, step_text};
use tessera_rule_cases::testing::delta::{
    cuda_plat, delta_io, hh_graph, hh_graph_bounded, row_entry,
};
use tessera_rule_cases::testing::live::bf16_io;
use tessera_rule_cases::testing::{diff_cos, gpu_runs, grid, retyped, to_f32, tuned, visible};
use tessera_run::{Run, open};
use tessera_testkit::graphs::ragged_delta;

const S16: [u32; 16] = [0, 0, 0, 1, 0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 0, 1];
const P16: [u32; 16] = [u32::MAX, u32::MAX, 0, 0, 1, 1, 0, 1, 2, 2, 3, 3, 2, 2, 4, 4];

#[test]
fn rocm_hh_parity() {
    let rd = Device::guess(&Settings::default()).on(Platform::preset("rocm", "gfx1151").unwrap());
    let (g0, f) = (hh_graph(2, [24, 8, 128, 64], 3), BF16_FORM);
    let altk = ["rocm_delta_hh:dec_v4=0", "rocm_delta_hh:chunk_v4=1"];
    let (da, bp) = (tuned(&rd, &altk), Pins::all(f).activations(f).outputs(f));
    let e = |g, r, d, w| assert_eq!(row_entry(g, r, d), format!("rocm_delta_hh_{w}"));
    let _ = [(1, "one128_v4"), (16, "dec128_v4"), (2048, "128_v2")].map(|(r, w)| e(&g0, r, &rd, w));
    let _ = [(1, "one128_v2"), (16, "dec128_v2"), (132, "128_v4")].map(|(r, w)| e(&g0, r, &da, w));
    let (gb, db) = (retyped(g0.clone(), Bf, Bf), rd.clone().pinned(bp.clone()));
    e(&gb, 1, &db, "one128_v4_bf16");
    e(&hh_graph(2, [4, 2, 64, 32], 2), 8, &rd, "64");
    let lw = |g: &Graph, d: &Device| lower(g, 0, &[(Rows, 1)], d).unwrap();
    let p1 = lw(&g0, &tuned(&rd, &["rocm_delta_hh:waves_per_eu=4"]));
    let ok = matches!(p1.steps[0].kernel.source(), Source::Fixed { text, .. } if text[Backend::Rocm].starts_with("#define ROCM_CDH_WAVES 4\n"));
    assert!(ok && lw(&g0, &rd).steps[0].kernel.load_key() != p1.steps[0].kernel.load_key());
    assert!(lw(&ragged_delta(2, [4, 2, 128, 64], 64), &rd).steps[0].rule != "rocm_delta_hh");
    assert!(lw(&hh_graph(2, [4, 2, 128, 64], 1 << 24), &rd).steps[0].rule != "rocm_delta_hh");
    if let Some(s) = gpu_runs(Backend::Rocm) {
        let (base, p132) = (Device::guess(&s), Vec::from_iter(0..132u32));
        let (s64, p64): (Vec<_>, Vec<_>) = (0..64).map(|i| (i % 3, 5 + i / 3)).unzip();
        let c0 = [(3, 128, 0u8), (3, 128, 1), (3, 128, 2)];
        for (hh, dk, m) in c0.into_iter().chain([(2, 128, 3), (2, 64, 0), (2, 64, 1)]) {
            let (b, gr) = ((m & 1) as usize, hh_graph(3, [6, 2, dk, dk / 2], hh));
            let g = [gr.clone(), retyped(gr.clone(), Bf, Bf)][b].clone();
            let d0 = [base.clone(), base.clone().pinned(bp.clone())][b].clone();
            let dev = [d0.clone(), tuned(&d0, &altk)][(m >> 1) as usize].clone();
            let (mut st, tol, mc) = (Store::default(), [1e-4, 5e-3][b], [0.999999, 0.999][b]);
            let dm = [6, 2, dk as usize, (dk / 2) as usize, hh as usize];
            let mut run = open(lower(&g, 0, &[(Rows, 132)], &dev).unwrap(), &s).unwrap();
            let eq = |g: &Tensor, w: &Tensor| {
                let (d, c) = diff_cos(&to_f32(g), w.floats().unwrap());
                assert!(d < tol && c >= mc, "{hh} {dk} {b}: {d:.3e} {c:.6}");
            };
            let chk = |r: &mut dyn Run, st: &mut Store, sp: [&[u32]; 2], sd: u64| {
                let p = lower(&g, 0, &[(Rows, sp[0].len() as u64)], &dev).unwrap();
                assert_eq!(p.steps[0].rule, "rocm_delta_hh");
                r.replan(&p).unwrap();
                let (di, ri) = delta_io(dm, sp, b != 0, sd);
                let got = r.run(&di.each_ref().map(Tensor::view)).unwrap().remove(0);
                eq(&got, &run_kept(&gr, &[], st, 0, &ri).unwrap().remove(0));
            };
            let _ = [0u32, 1].map(|p| chk(run.as_mut(), &mut st, [&[0], &[p]], 700 + p as u64));
            chk(run.as_mut(), &mut st, [&S16, &P16], 702);
            chk(run.as_mut(), &mut st, [&s64, &p64], 703);
            chk(run.as_mut(), &mut st, [&[0; 132], &p132], 704);
            let pk = lower(&g, 0, &[(Rows, 4), (PEEK, 1)], &dev).unwrap();
            assert_eq!((pk.steps[0].rule, pk.promotes), ("rocm_delta_hh", 0));
            run.replan(&pk).unwrap();
            let (di, hd) = delta_io(dm, [&[0; 4], &[132, 133, 134, 135]], b != 0, 900);
            let pw = run_kept(&gr, &[], &mut st.clone(), 0, &hd).unwrap();
            let vs = di.each_ref().map(Tensor::view);
            for c in [0u32, 2] {
                run.bind(COMMIT, c);
                eq(&run.run(&vs).unwrap()[0], &pw[0]);
            }
            let hd = tessera_rule_cases::testing::head_rows(&hd, 2);
            run_kept(&gr, &[], &mut st, 0, &hd).unwrap();
            chk(run.as_mut(), &mut st, [&[0], &[134]], 901);
        }
    }
}

fn hh_pack(n: usize, start: u32, [kh, h]: [usize; 2], x: [&[f32]; 5]) -> [Tensor; 7] {
    let bf = |shape, xs: &[f32]| Tensor::from_bytes(shape, Bf, &BF16_FORM.pack(xs));
    [
        bf(vec![n, kh, 128], x[0]),
        bf(vec![n, kh, 3, 128], x[1]),
        bf(vec![n, h, 3, 64], x[2]),
        bf(vec![n, h], x[3]),
        bf(vec![n, h, 3], x[4]),
        Tensor::u32(vec![n], vec![0; n]),
        Tensor::u32(vec![n], (start..start + n as u32).collect()),
    ]
}

fn hh_sparse_input(
    n: usize,
    start: u32,
    q_split: usize,
    writes: &[(usize, f32, f32)],
    k_ovr: &[(usize, &[f32])],
    q_tail: &[f32],
    g_ovr: &[(usize, f32)],
) -> [Tensor; 7] {
    let mut q = vec![0.; n * 2 * 128];
    let mut k = vec![0.; n * 2 * 3 * 128];
    let mut v = vec![0.; n * 4 * 3 * 64];
    let mut g = vec![0.; n * 4];
    let mut rate = vec![0.; n * 4 * 3];
    for (i, row) in q.as_chunks_mut::<256>().0.iter_mut().enumerate() {
        if start == 0 && i < q_split {
            (row[1], row[129]) = (1., 1.);
        } else {
            row[..q_tail.len()].copy_from_slice(q_tail);
            row[128..128 + q_tail.len()].copy_from_slice(q_tail);
        }
    }
    for row in k.as_chunks_mut::<128>().0 {
        row[0] = 1.;
    }
    if start == 0 {
        for &(i, ks) in k_ovr {
            for kh in 0..2 {
                let row = &mut k[((i * 2 + kh) * 3) * 128..][..128];
                row[0] = 0.;
                row[..ks.len()].copy_from_slice(ks);
            }
        }
        for &(i, dv) in g_ovr {
            g[i * 4..][..4].fill(dv);
        }
        for &(i, val, r) in writes {
            for h in 0..4 {
                let j = (i * 4 + h) * 3;
                rate[j] = r;
                v[j * 64..][..64].fill(val);
            }
        }
    }
    hh_pack(n, start, [2, 4], [&q, &k, &v, &g, &rate])
}

fn hh_range_input(n: usize, start: u32, split: usize) -> [Tensor; 7] {
    // Huge-scale chunks fall back before chunk 2 cancels RHS.
    let ws = [
        (0, -0.75 * 2_f32.powi(63), 1.0),
        (21, 0.75 * 2_f32.powi(64), 1.0),
        (split - 1, 0.0, 1.0),
        (split, 1.0, 1.0),
    ];
    hh_sparse_input(n, start, split, &ws, &[], &[1.0], &[])
}

fn hh_drift_input(n: usize, start: u32, h: usize, kh: usize, read_only: bool) -> [Tensor; 7] {
    let mut q = vec![0.; n * kh * 128];
    let mut k = vec![0.; n * kh * 3 * 128];
    let mut v = vec![0.; n * h * 3 * 64];
    let rate = vec![if read_only { 0. } else { 1. }; n * h * 3];
    for row in q.as_chunks_mut::<128>().0 {
        row[0] = 1.;
    }
    for row in k.as_chunks_mut::<128>().0 {
        row[0] = 1.;
    }
    if !read_only {
        for (j, row) in v.as_chunks_mut::<64>().0.iter_mut().enumerate() {
            row.fill([1.0, -1.0, 3.0 / 1024.0][j % 3]);
        }
    }
    hh_pack(n, start, [kh, h], [&q, &k, &v, &vec![0.; n * h], &rate])
}

#[test]
fn cuda_hh_wy_prefill() {
    let g = hh_graph(2, [4, 2, 128, 64], 3);
    let dev = Device::guess(&Settings::default())
        .on(cuda_plat("sm_121", 99))
        .with_compute(Compute::Bf16);
    let (scan, prep) = ("cuda_delta_hh_wy_scan_v2", "cuda_delta_hh_wy_prep");
    let (wy, wy8, wy32, wy_bf, wy_bf32) = (
        "cuda_delta_hh_wy_v16_v2",
        "cuda_delta_hh_wy_v8_v2",
        "cuda_delta_hh_wy_fused_v32",
        "cuda_delta_hh_wy_bf16_v16",
        "cuda_delta_hh_wy_bf16_v32",
    );
    let old = "cuda_delta_hh_128";
    let ents = |gr: &Graph, r: u64, d: &Device| {
        let p = lower(gr, 0, &[(Rows, r)], d).unwrap();
        Vec::from_iter(p.steps.iter().map(step_entry))
    };
    let pipe = |gr: &Graph, d: &Device, rec| assert_eq!(ents(gr, 256, d), [scan, prep, rec]);
    let fell = |gr: &Graph, r, d: &Device| assert_eq!(row_entry(gr, r, d), old);
    let tile = |d: &Device, t: u32| tuned(d, &[format!("cuda_delta_hh_wy:rec_v_tile={t}")]);
    pipe(&g, &dev, wy);
    fell(&g, 224, &dev);
    fell(&g, 256, &dev.clone().with_compute(Compute::Exact));
    fell(&g, 256, &dev.clone().on(cuda_plat("sm_75", 64)));
    pipe(&g, &dev.clone().on(cuda_plat("sm_70", 96)), wy8);
    // On sm_121, TP=1 uses v16 and TP=2 single-seq uses v8.
    let g_tp1 = hh_graph(1, [24, 24, 128, 64], 3);
    let g_tp2 = hh_graph(1, [12, 12, 128, 64], 3);
    pipe(&g_tp1, &dev, wy);
    pipe(&g_tp2, &dev, wy8);
    pipe(&hh_graph(16, [12, 12, 128, 64], 3), &dev, wy);
    pipe(&g_tp1, &tile(&dev, 1), wy8);
    pipe(&g_tp2, &tile(&dev, 2), wy);
    let sm120 = dev.clone().on(cuda_plat("sm_120", 99));
    pipe(&g_tp1, &sm120, wy8);
    pipe(&hh_graph(32, [24, 24, 128, 64], 3), &sm120, wy8);
    pipe(&hh_graph(1, [24, 24, 128, 128], 3), &sm120, wy);
    pipe(&hh_graph(32, [24, 24, 128, 128], 3), &sm120, wy);
    // Long sm_121 prefill auto-fuses 32-col WY past L2 capacity.
    let g_tp1_bf = retyped(g_tp1.clone(), Bf, Bf);
    let dev_bf = dev.clone().pinned(bf16_io(Pins::all(BF16_FORM)));
    assert_eq!(ents(&g_tp1_bf, 256, &dev_bf), [scan, prep, wy]);
    let p_f = lower(&g_tp1_bf, 0, &[(Rows, 4096)], &dev_bf).unwrap();
    assert_eq!(
        Vec::from_iter(p_f.steps.iter().map(step_entry)),
        [scan, wy32]
    );
    assert_eq!(grid(&p_f.steps[1]), (2, 24, 512));
    assert_eq!(p_f.steps[1].kernel.needs().dynamic_shared, 68_736);
    assert!(p_f.steps[1].kernel.load(0).unwrap().reads.len() == 7);
    let f_off = tuned(&dev_bf, &["cuda_delta_hh_wy:fused=1"]);
    let f_on = tuned(&dev, &["cuda_delta_hh_wy:fused=2"]);
    assert_eq!(ents(&g_tp1_bf, 4096, &f_off), [scan, prep, wy]);
    assert_eq!(ents(&g_tp2, 4096, &dev), [scan, prep, wy8]);
    assert_eq!(ents(&g_tp1, 256, &f_on), [scan, wy32]);
    assert_eq!(
        ents(&g_tp1, 256, &tuned(&sm120, &["cuda_delta_hh_wy:fused=2"])),
        [scan, wy32]
    );
    pipe(
        &g,
        &tuned(
            &dev.clone().on(cuda_plat("sm_70", 96)),
            &["cuda_delta_hh_wy:fused=2"],
        ),
        wy8,
    );
    let f_bf = tuned(&dev_bf, &["cuda_delta_hh_wy:fused=3"]);
    let p_bf = lower(&g_tp1_bf, 0, &[(Rows, 256)], &f_bf).unwrap();
    assert_eq!(
        Vec::from_iter(p_bf.steps.iter().map(step_entry)),
        [scan, wy_bf]
    );
    let bf_ls = p_bf.steps[1].launches();
    assert_eq!(bf_ls.len(), 4);
    assert_eq!(bf_ls[0].shape, Shape::grid((16, 24), 256));
    assert_eq!(bf_ls[1].shape, Shape::grid((4, 24), 256));
    assert_eq!(p_bf.steps[1].kernel.needs().group_bytes, 47_104);
    assert_eq!(p_bf.steps[1].kernel.needs().dynamic_shared, 0);
    let p_bf_long = lower(&g_tp1_bf, 0, &[(Rows, 1024)], &f_bf).unwrap();
    assert!(p_bf_long.steps[1].launches().len() >= 8);
    assert_ne!(
        p_bf.steps[1].kernel.load_key(),
        lower(&g_tp1_bf, 0, &[(Rows, 256)], &f_on).unwrap().steps[1]
            .kernel
            .load_key()
    );
    let f_bf32 = tuned(&dev_bf, &["cuda_delta_hh_wy:fused=4"]);
    let p_bf32 = lower(&g_tp1_bf, 0, &[(Rows, 1024)], &f_bf32).unwrap();
    assert_eq!(
        Vec::from_iter(p_bf32.steps.iter().map(step_entry)),
        [scan, wy_bf32]
    );
    assert_eq!(p_bf32.steps[1].launches().len(), 1);
    assert_eq!(grid(&p_bf32.steps[1]), (2, 24, 512));
    assert_eq!(p_bf32.steps[1].kernel.needs().dynamic_shared, 98_304);
    assert_ne!(
        p_bf32.steps[1].kernel.load_key(),
        p_bf.steps[1].kernel.load_key()
    );
    assert_ne!(
        p_bf32.steps[1].kernel.load_key(),
        lower(&g_tp1_bf, 0, &[(Rows, 256)], &f_on).unwrap().steps[1]
            .kernel
            .load_key()
    );
    assert!(dev.knobs.clone().parse("cuda_delta_hh_wy:fused=5").is_err());
    let lp256 = |gr: &Graph, dv: &Device| lower(gr, 0, &[(Rows, 256)], dv).unwrap();
    let p_g1 = lp256(&g, &tuned(&dev, &["cuda_delta_hh_wy:groups=1"]));
    assert!(step_text(&p_g1.steps[2]).contains("#define CDH_WY_GROUPS 1\n"));
    let p_g2 = lp256(&g, &dev);
    for legacy in ["cuda_delta_hh_wy:groups=3", "cuda_delta_hh_wy:groups=4"] {
        let p_leg = lp256(&g, &tuned(&dev, &[legacy]));
        assert!(step_text(&p_leg.steps[2]).contains("#define CDH_WY_GROUPS 2\n"));
        assert_eq!(
            p_leg.steps[2].kernel.load_key(),
            p_g2.steps[2].kernel.load_key()
        );
    }
    // Check load ops, form-aware bytes, width-free prep, and tile traffic.
    let ld = |p: &Plan, i: usize| p.steps[i].kernel.load(0).unwrap();
    let (l_scan, l_prep, l_rec16) = (ld(&p_g2, 0), ld(&p_g2, 1), ld(&p_g2, 2));
    assert!(l_scan.trip.loads > 0.0 && l_scan.reads.len() == 2);
    assert!(l_prep.trip.bf16_flops > 0.0 && l_prep.loaded() > 0.0 && l_prep.reads.len() == 5);
    assert!(l_rec16.trip.bf16_flops > 0.0 && l_rec16.loaded() > 0.0 && l_rec16.reads.len() == 8);
    let g_w128 = hh_graph(2, [4, 2, 128, 128], 3);
    let p_w128 = lp256(&g_w128, &dev);
    assert_eq!(p_g2.steps[1].kernel.work(0), p_w128.steps[1].kernel.work(0));
    assert_eq!(p_g2.steps[1].kernel.load(0), p_w128.steps[1].kernel.load(0));
    let l_rec8 = ld(&lp256(&g, &tile(&dev, 1)), 2);
    assert_eq!(l_rec8.reads, l_rec16.reads);
    assert!(l_rec8.loaded() > l_rec16.loaded());
    let bp = bf16_io(Pins::all(BF16_FORM));
    let p_bf16 = lp256(&retyped(g.clone(), Bf, Bf), &dev.clone().pinned(bp.clone()));
    let (l_prep_bf, l_rec_bf) = (ld(&p_bf16, 1), ld(&p_bf16, 2));
    assert!(l_prep_bf.reads[0] < l_prep.reads[0] && l_rec_bf.reads[2] < l_rec16.reads[2]);
    // Synthetic extreme boundary checks avoid integer overflow during lowering.
    let g_big = hh_graph_bounded(1, [4096, 4096, 128, 1 << 20], 16, 1 << 20);
    let d_big = dev.clone().without("delta_rows").without("cpu_delta_rows");
    let p_big = lower(&g_big, 0, &[(Rows, 1 << 20)], &d_big).unwrap();
    assert_eq!(step_entry(&p_big.steps[2]), wy);
    assert!(p_big.steps.iter().all(|s| {
        s.kernel.work(0).is_finite()
            && s.kernel
                .load(0)
                .is_some_and(|l| l.written.is_finite() && l.loaded().is_finite())
    }));
    let g_max = hh_graph_bounded(1, [16, 16, 128, 1024], 16, 1 << 20);
    let p_max = lower(&g_max, 0, &[(Rows, 1 << 20)], &dev).unwrap();
    assert_eq!(step_entry(&p_max.steps[2]), wy8);
    assert!(p_max.steps.iter().all(|s| s.kernel.work(0).is_finite()));
    let g_over_rows = hh_graph_bounded(1, [4, 2, 128, 64], 3, (u32::MAX as u64) - 31);
    assert_eq!(row_entry(&g_over_rows, (u32::MAX as u64) - 31, &dev), old);
    let g_over_w = hh_graph_bounded(1, [4, 2, 128, (u32::MAX as u64) - 15], 3, 256);
    assert_eq!(row_entry(&g_over_w, 256, &dev), old);
    let g_over_y = hh_graph_bounded(2, [32_768, 32_768, 128, 8], 3, 256);
    assert_eq!(row_entry(&g_over_y, 256, &dev), old);
    // Extreme-scale values trigger fallback before clean resumption.
    let range = hh_range_input(256, 0, 43);
    let off = ["cuda_delta_hh_wy:enabled=0"];
    let disabled = tuned(&dev, &off);
    assert_eq!(row_entry(&g, 256, &disabled), old);
    let short = hh_graph(16, [24, 8, 128, 64], 3);
    for n in [1, 4, 12, 16, 48, 56, 64, 192, 224] {
        let plan = |d| lower(&short, 0, &[(Rows, n)], d).unwrap();
        let (a, b) = (plan(&dev), plan(&disabled));
        let (x, y) = (&a.steps[0], &b.steps[0]);
        assert_ne!(step_entry(x), scan);
        assert_eq!(step_entry(x), step_entry(y));
        assert_eq!(step_text(x), step_text(y));
        assert_eq!(x.kernel.load_key(), y.kernel.load_key());
    }
    let dynamic = lower_upto(&g, 0, Wants::ALL, &[(Rows, 256)], &[Rows], &dev).unwrap();
    assert_eq!(step_entry(&dynamic.steps[0]), old);
    let Some(settings) = gpu_runs(Backend::Cuda).filter(visible) else {
        return;
    };
    let d = Device::guess(&settings).with_compute(Compute::Bf16);
    if d.platform.bf16_tile().is_none() && d.platform.arch != "sm_70" {
        return;
    }
    let ov_pos: Vec<u32> = (0..256).map(|i| i & 1).collect();
    let dup_pos: Vec<u32> = (0..256).map(|i| if i == 42 { 41 } else { i }).collect();
    let rst_pos = Vec::from_iter((0..256u32).map(|i| if i < 100 { i } else { i - 100 }));
    for bf in [false, true] {
        let (graph, device) = if bf {
            (retyped(g.clone(), Bf, Bf), d.clone().pinned(bp.clone()))
        } else {
            (g.clone(), d.clone())
        };
        let plan = |r, dev: &Device| lower(&graph, 0, &[(Rows, r)], dev).unwrap();
        let pf = plan(257, &device);
        let want_wy = [wy, wy8]
            [usize::from(device.platform.arch == "sm_70" || device.platform.arch == "sm_120")];
        let got = Vec::from_iter(pf.steps.iter().map(step_entry));
        assert_eq!(got, [scan, prep, want_wy]);
        let mut fast = open(pf, &settings).unwrap();
        let reference = tuned(&device, &off);
        let mut base = open(plan(257, &reference), &settings).unwrap();
        let mut compare = |n, input: &[Tensor; 7]| {
            let views = input.each_ref().map(Tensor::view);
            let run = |r: &mut dyn Run, dev: &Device| {
                r.replan(&plan(n, dev)).unwrap();
                to_f32(&r.run(&views).unwrap().remove(0))
            };
            (run(base.as_mut(), &reference), run(fast.as_mut(), &device))
        };
        let mut check = |s: &[u32], p: &[u32], seed| {
            let (di, _) = delta_io([4, 2, 128, 64, 3], [s, p], bf, seed);
            let (a, b) = compare(s.len() as u64, &di);
            let (err, cos) = diff_cos(&a, &b);
            eprintln!("bf16={bf} rows={} max_abs={err:.8} cos={cos:.8}", s.len());
            assert!(b.iter().all(|x| x.is_finite()) && err < 0.005 && cos > 0.999);
        };
        check(&[0; 257], &(0..257).collect::<Vec<_>>(), 701);
        let (slots, pos): (Vec<_>, Vec<_>) = (0..259)
            .map(|i| (i % 2, if i % 2 == 0 { 257 + i / 2 } else { i / 2 }))
            .unzip();
        check(&slots, &pos, 702);
        check(&[0], &[387], 703);
        check(&[0; 256], &ov_pos, 704);
        check(&[0; 256], &dup_pos, 705);
        check(&[0; 256], &rst_pos, 706);
        if bf {
            // Check RHS overflow, cancellation, WY resume, Cq precision, and decode.
            let (k_tilt, k_unit): (&[f32], &[f32]) = (&[1.0, 0.125], &[0.5, 0.5, 0.5, 0.5]);
            let sp30 = |ws: &[(usize, f32, f32)], ko: &[(usize, &[f32])]| {
                hh_sparse_input(256, 0, 30, ws, ko, &[1.0], &[])
            };
            let mut hilos: Vec<_> = [
                (0.0, 1.0, 1.0, &[][..]),
                (0.0, 3.0, 1.0, &[]),
                (0.0, 42.0, 1.0, &[]),
                (16_384.0, 1.0, 1.0, &[]),
                (16_384.0, 3.0, 1.0, &[]),
                (16_384.0, 42.0, 1.0, &[]),
                (16_384.0, -16_256.0, 0.5, &[]),
                (34_048.0, -55_808.0, 0.378_906_25, &[]),
                (96_256.0, -62_720.0, 0.605_468_75, &[]),
                (34_048.0, -55_808.0, 0.378_906_25, &[(30, k_tilt)]),
                (96_256.0, -62_720.0, 0.605_468_75, &[(30, k_tilt)]),
                (8_256.0, -32_000.0, 117.0 / 256.0, &[(30, k_unit)]),
                (-13_312.0, 47_872.0, 125.0 / 256.0, &[(30, k_unit)]),
            ]
            .into_iter()
            .map(|(a, b, r, ko)| sp30(&[(0, 1_056_768.0, 0.625), (29, a, 1.0), (30, b, r)], ko))
            .collect();
            // Shifted boundary, 3-term U_dec/S0 carry, and FP32 RHS/dot/Cq guards.
            for (v0, v29, r29, v30, r30) in [
                (2_f32.powi(26), 0.0, 1.0, 1.0, 1.0),
                (-1_048_576.0, 37_888.0, 0.496_093_75, 27_264.0, 0.949_218_75),
                (33_554_432.0, 96_256.0, 1.0, -62_720.0, 155.0 / 256.0),
                (67_108_864.0, 34_048.0, 1.0, -55_808.0, 97.0 / 256.0),
            ] {
                hilos.push(sp30(&[(0, v0, 1.0), (29, v29, r29), (30, v30, r30)], &[]));
            }
            for (v0, v20, v29, v30) in [
                (-4.0, 1_056_768.0, 16_384.0, 1.0),
                (-1.0 / 128.0, 2_064.0, 32.0, 1.0 / 512.0),
            ] {
                let (w0, w20) = ((0, v0, 1.0), (20, v20, 0.625));
                hilos.push(sp30(&[w0, w20, (29, v29, 1.0), (30, v30, 1.0)], &[]));
            }
            let (q_cq, k_cq): (&[f32], &[f32]) =
                (&[1.0, 0.0, 3.0 / 1024.0], &[0.5, 0.0, 0.5, 0.5, 0.5]);
            let cq_ws = [(29, 64.0, 1.0), (30, -1.0 / 32.0, 1.0)];
            let cq_qk = hh_sparse_input(256, 0, 30, &cq_ws, &[(29, k_cq)], q_cq, &[]);
            let cq_dec = hh_sparse_input(1, 256, 0, &[], &[], q_cq, &[]);
            let cqg_ws = [(29, 128.0, 1.0), (30, 0.0625, 1.0)];
            let cqg = hh_sparse_input(256, 0, 30, &cqg_ws, &[], &[1.0], &[(30, -0.25)]);
            hilos.push(cqg);
            let mut go: Vec<_> = (21..=39).map(|r| (r, -64.0_f32)).collect();
            let mut go2: Vec<_> = (21..=39).map(|r| (r, -120.0_f32)).collect();
            go.push((40, -1.0 / 16384.0));
            go2.push((40, -1.0 / 16384.0));
            let decays: Vec<_> = [
                (2048.0_f32, -0.5_f32, &go),
                (1984.0, -0.5, &go),
                (512.0, -7.0 / 64.0, &go),
                (512.0, -7.0 / 64.0, &go2),
            ]
            .into_iter()
            .map(|(a, v41, gs)| {
                let ws = [(39, -a, 1.0), (40, a, 0.5), (41, v41, 0.0625)];
                hh_sparse_input(256, 0, 40, &ws, &[], &[1.0], gs)
            })
            .collect();
            let resumed = hh_range_input(256, 0, 42);
            let dec_zero = hh_range_input(1, 256, 43);
            let drift_pf = hh_drift_input(256, 0, 4, 2, false);
            let drift_dec = hh_drift_input(1, 256, 4, 2, true);
            for (t, want_rec) in [(2, wy), (1, wy8)] {
                let dt = tile(&device, t);
                let p_t = plan(256, &dt);
                assert_eq!(step_entry(&p_t.steps[2]), want_rec);
                let run_pair = |rt: &mut dyn Run, rb: &mut dyn Run, n: u64, inp: &[Tensor; 7]| {
                    let vs = inp.each_ref().map(Tensor::view);
                    rt.replan(&plan(n, &dt)).unwrap();
                    rb.replan(&plan(n, &reference)).unwrap();
                    (
                        to_f32(&rt.run(&vs).unwrap().remove(0)),
                        to_f32(&rb.run(&vs).unwrap().remove(0)),
                    )
                };
                for (split, pref, dec) in [
                    (43usize, &range, &dec_zero),
                    (42, &resumed, &dec_zero),
                    (30, &cq_qk, &cq_dec),
                ]
                .into_iter()
                .chain(hilos.iter().map(|h| (30, h, &dec_zero)))
                .chain(decays.iter().map(|d| (40, d, &dec_zero)))
                {
                    let mut rt = open(p_t.clone(), &settings).unwrap();
                    let mut rb = open(plan(256, &reference), &settings).unwrap();
                    for (n, inp) in [(256u64, pref), (1, dec)] {
                        let (got, expected) = run_pair(rt.as_mut(), rb.as_mut(), n, inp);
                        assert_eq!(got, expected);
                        let tail = if n == 256 {
                            assert!(got[..split * 4 * 64].iter().all(|&x| x == 0.));
                            &got[split * 4 * 64..]
                        } else {
                            &got[..]
                        };
                        assert!(tail.iter().all(|&x| x.is_finite() && x > 0.));
                    }
                }
                // Adversarial U-residual cancellation check plus decode on both tiles.
                let mut rt = open(p_t, &settings).unwrap();
                let mut rb = open(plan(256, &reference), &settings).unwrap();
                for (n, inp, tag) in [(256u64, &drift_pf, "pf"), (1, &drift_dec, "dec")] {
                    let (got, expected) = run_pair(rt.as_mut(), rb.as_mut(), n, inp);
                    let (err, cos) = diff_cos(&expected, &got);
                    assert!(
                        got.iter().all(|&x| x.is_finite() && x > 0.) && err < 0.005 && cos > 0.999,
                        "{want_rec} drift_{tag}: max_abs={err:.6} cos={cos:.6}"
                    );
                }
            }
        }
    }
    // Live TP=1 and TP=2 parity across resume, duplicates, and overflow.
    let dbf = d.clone().pinned(bp.clone());
    let run_live = |gr: &Graph, shape: [usize; 5], want_rec: &str, cases: &[(Vec<u32>, u64)]| {
        let gbf = retyped(gr.clone(), Bf, Bf);
        let lp = |n, dv: &Device| lower(&gbf, 0, &[(Rows, n)], dv).unwrap();
        let dbf = if shape[3].is_multiple_of(16) {
            dbf.clone()
        } else {
            tile(&dbf, 2)
        };
        let p_fast = lp(257, &dbf);
        assert_eq!(step_entry(&p_fast.steps[2]), want_rec);
        let d_ref = tuned(&dbf, &off);
        let mut r_fast = open(p_fast, &settings).unwrap();
        let mut r_ref = open(lp(257, &d_ref), &settings).unwrap();
        for (pos, seed) in cases {
            let n = pos.len();
            let (di, _) = delta_io(shape, [&vec![0; n], pos], true, *seed);
            let vs = di.each_ref().map(Tensor::view);
            r_fast.replan(&lp(n as u64, &dbf)).unwrap();
            r_ref.replan(&lp(n as u64, &d_ref)).unwrap();
            let a = to_f32(&r_ref.run(&vs).unwrap().remove(0));
            let b = to_f32(&r_fast.run(&vs).unwrap().remove(0));
            let (err, cos) = diff_cos(&a, &b);
            assert!(
                b.iter().all(|x| x.is_finite()) && err < 0.005 && cos > 0.999,
                "{want_rec} seed={seed} n={n}: max_abs={err:.6} cos={cos:.6}"
            );
        }
    };
    let pad_dup_pos: Vec<u32> = (0..160u32)
        .chain(std::iter::repeat_n(159u32, 80))
        .chain(160..176u32)
        .collect();
    let tp_cases = [
        ((0..257).collect::<Vec<_>>(), 710u64),
        ((257..514).collect::<Vec<_>>(), 711),
        (vec![514], 712),
        (dup_pos, 713),
        (pad_dup_pos.clone(), 716),
        (rst_pos, 714),
        (ov_pos, 715),
    ];
    let tp1 = [wy, wy8][usize::from(dbf.platform.arch == "sm_120")];
    for (gr, h, want_rec) in [(&g_tp1, 24usize, tp1), (&g_tp2, 12usize, wy8)] {
        run_live(gr, [h, h, 128, 64, 3], want_rec, &tp_cases);
    }
    // Fused 32-col GPU parity for H=24, dk=128, dv=64, hh=3.
    if d.platform.bf16_tile().is_some() {
        let d_ref = tuned(&dbf, &off);
        for (mode, want_f) in [(2u32, wy32), (3u32, wy_bf), (4u32, wy_bf32)] {
            let df = tuned(&dbf, &[format!("cuda_delta_hh_wy:fused={mode}")]);
            for (h, kh, dv, hh, rows, seed) in [
                (24usize, 24usize, 64usize, 3u32, 257usize, 730u64),
                (24, 24, 64, 3, 1024, 731),
                (24, 8, 24, 3, 257, 732),
                (4, 2, 64, 2, 257, 733),
                (4, 2, 64, 16, 257, 734),
            ] {
                let g_t = retyped(
                    hh_graph(1, [h as u64, kh as u64, 128, dv as u64], hh),
                    Bf,
                    Bf,
                );
                let lp = |n, dv_: &Device| lower(&g_t, 0, &[(Rows, n)], dv_).unwrap();
                let pf = lp(rows as u64, &df);
                assert_eq!(
                    Vec::from_iter(pf.steps.iter().map(step_entry)),
                    [scan, want_f]
                );
                let mut rf = open(pf, &settings).unwrap();
                let mut rr = open(lp(rows as u64, &d_ref), &settings).unwrap();
                for pos in [(0..rows as u32).collect::<Vec<_>>(), vec![rows as u32]] {
                    let n = pos.len();
                    let (di, _) = delta_io(
                        [h, kh, 128, dv, hh as usize],
                        [&vec![0; n], &pos],
                        true,
                        seed,
                    );
                    let vs = di.each_ref().map(Tensor::view);
                    rf.replan(&lp(n as u64, &df)).unwrap();
                    rr.replan(&lp(n as u64, &d_ref)).unwrap();
                    let a = to_f32(&rr.run(&vs).unwrap().remove(0));
                    let b = to_f32(&rf.run(&vs).unwrap().remove(0));
                    let (err, cos) = diff_cos(&a, &b);
                    assert!(
                        b.iter().all(|x| x.is_finite()) && err < 0.005 && cos > 0.999,
                        "fused={mode} h={h} dv={dv} hh={hh} n={n}: {err:.6} {cos:.6}"
                    );
                }
            }
        }
        // Multi-seq, reset, dup, and overflow checks (fused=3,4).
        let g_ms = retyped(hh_graph(2, [24, 24, 128, 64], 3), Bf, Bf);
        let lp_ms = |n, dv_: &Device| lower(&g_ms, 0, &[(Rows, n)], dv_).unwrap();
        let mut rr = open(lp_ms(512, &d_ref), &settings).unwrap();
        let s_ms: Vec<u32> = (0..512u32).map(|i| i & 1).collect();
        let p_ms: Vec<u32> = (0..512u32)
            .map(|i| {
                let k = i >> 1;
                if k == 120 {
                    0
                } else if k == 200 {
                    199
                } else if k > 120 {
                    k - 120
                } else {
                    k
                }
            })
            .collect();
        let ov512: Vec<u32> = (0..512u32).map(|i| i & 1).collect();
        for mode in [3u32, 4u32] {
            let dfm = tuned(&dbf, &[format!("cuda_delta_hh_wy:fused={mode}")]);
            let mut rm = open(lp_ms(512, &dfm), &settings).unwrap();
            for (sl, po, sd) in [(&s_ms, &p_ms, 740u64), (&vec![0u32; 512], &ov512, 741)] {
                let (di, _) = delta_io([24, 24, 128, 64, 3], [sl, po], true, sd);
                let vs = di.each_ref().map(Tensor::view);
                rm.replan(&lp_ms(512, &dfm)).unwrap();
                rr.replan(&lp_ms(512, &d_ref)).unwrap();
                let a = to_f32(&rr.run(&vs).unwrap().remove(0));
                let b = to_f32(&rm.run(&vs).unwrap().remove(0));
                let (err, cos) = diff_cos(&a, &b);
                assert!(
                    b.iter().all(|x| x.is_finite()) && err < 0.005 && cos > 0.999,
                    "fused={mode} edge seed={sd}: {err:.6} {cos:.6}"
                );
            }
        }
    }
    // Live checks for HH=2, HH=16, and width-24 v16 tail.
    for (h, kh, dv, hh, want_rec, seed) in [
        (4usize, 2usize, 64usize, 2u32, wy8, 720u64),
        (4, 2, 64, 16, wy8, 721),
        (24, 8, 24, 3, wy, 722),
    ] {
        let g_t = hh_graph(1, [h as u64, kh as u64, 128, dv as u64], hh);
        let cases = [((0..257).collect(), seed), (vec![257], seed + 10)];
        run_live(&g_t, [h, kh, 128, dv, hh as usize], want_rec, &cases);
    }
    // Check scan coalescing overflow, dup counts, and benign decay.
    let step_u32 = |g: &Graph, r: u64, dev: &Device, k: usize, ins: &[Tensor]| -> Vec<u32> {
        let mut p = lower(g, 0, &[(Rows, r)], dev).unwrap();
        let slot = p.steps[k - 1].write;
        p.steps.truncate(k);
        p.outputs = vec![Output {
            slot,
            shape: vec![slot.len],
        }];
        let vs: Vec<_> = ins.iter().map(Tensor::view).collect();
        let o = open(p, &settings).unwrap().run(&vs).unwrap().remove(0);
        o.bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_ne_bytes)
            .collect()
    };
    let n = pad_dup_pos.len();
    let (di, _) = delta_io([24, 24, 128, 64, 3], [&vec![0; n], &pad_dup_pos], true, 716);
    let sw = step_u32(&retyped(g_tp1.clone(), Bf, Bf), n as u64, &dbf, 1, &di);
    assert_eq!(sw[1], 0, "scan overflowed on 80 consecutive dups");
    let cnts: Vec<u32> = (0..sw[0] as usize)
        .filter_map(|c| (sw[34 + c * 28] != u32::MAX).then_some(sw[32 + c * 28]))
        .collect();
    assert_eq!(cnts, vec![21, 21, 21, 17]);
    let gd = retyped(hh_graph(2, [4, 2, 128, 64], 3), Bf, Bf);
    let din = hh_sparse_input(256, 0, 20, &[(18, 1.0, 0.5)], &[], &[1.0], &[(19, -120.0)]);
    let pw = step_u32(&gd, 256, &dbf, 2, &din);
    assert!((0..8usize).all(|i| pw[i * 2884 + 2880] == 0));
    let vs = din.each_ref().map(Tensor::view);
    let run_d = |dev: &Device| {
        let p = lower(&gd, 0, &[(Rows, 256)], dev).unwrap();
        to_f32(&open(p, &settings).unwrap().run(&vs).unwrap().remove(0))
    };
    assert_eq!(run_d(&dbf), run_d(&tuned(&dbf, &off)));
}

/// Narrow-tile lowering on sm_120 and sm_121.
#[test]
fn cuda_hh_narrow_lowering() {
    let sm90 = Device::guess(&Settings::default()).on(cuda_plat("sm_90", 99));
    let sm120 = sm90.clone().on(cuda_plat("sm_120", 99));
    let sm121 = Device::guess(&Settings::default()).on(cuda_plat("sm_121", 99));
    let g = hh_graph(2, [2, 2, 128, 64], 3);
    let wide = ["cuda_delta_rows:wide_rows=16"];
    let narrow = ["cuda_delta_hh_dec:dec_narrow=1"];
    let chk = |g: &Graph, rows: u64, d: &Device, entry: &str, threads: usize, blocks: usize| {
        let p = lower(g, 0, &[(Rows, rows)], d).unwrap();
        let (s, (across, _, t)) = (&p.steps[0], grid(&p.steps[0]));
        assert_eq!(step_entry(s), entry, "rows={rows}");
        assert_eq!((across, t), (blocks, threads), "{entry} rows={rows}");
    };
    let wide90 = tuned(&sm90, &wide);
    chk(&g, 1, &sm90, "cuda_delta_hh_one128", 128, 4);
    chk(&g, 4, &sm90, "cuda_delta_hh_dec128", 128, 4);
    chk(&g, 32, &wide90, "cuda_delta_hh_wide128", 128, 4);
    let sm70 = sm90.clone().on(cuda_plat("sm_70", 96));
    let sm120_n = tuned(&sm120, &["cuda_delta_hh_co:enabled=0"]);
    let sm121_n = tuned(&sm121, &["cuda_delta_hh_co:enabled=0"]);
    for dev in [&sm70, &sm120_n, &sm121_n] {
        let wide = tuned(dev, &wide);
        chk(&g, 1, dev, "cuda_delta_hh_one128_n16", 64, 16);
        chk(&g, 4, dev, "cuda_delta_hh_dec128_n16", 64, 16);
        chk(&g, 32, &wide, "cuda_delta_hh_wide128_n16", 64, 16);
    }
    // Explicit knob overrides in both directions.
    let standard = tuned(&sm121_n, &["cuda_delta_hh_dec:dec_narrow=0"]);
    let narrow = tuned(&sm90, &narrow);
    chk(&g, 4, &standard, "cuda_delta_hh_dec128", 128, 4);
    chk(&g, 4, &narrow, "cuda_delta_hh_dec128_n16", 64, 16);
    // BF16 entries follow the same selection.
    let gb = retyped(g.clone(), Bf, Bf);
    let db = sm120_n.pinned(bf16_io(Pins::all(BF16_FORM)));
    chk(&gb, 4, &db, "cuda_delta_hh_dec128_n16_bf16", 64, 16);
    let standard = tuned(&db, &["cuda_delta_hh_dec:dec_narrow=0"]);
    chk(&gb, 4, &standard, "cuda_delta_hh_dec128_bf16", 128, 4);
}

/// GPU parity of N16 entries against the reference.
#[test]
fn cuda_hh_n16_parity() {
    let Some(settings) = gpu_runs(Backend::Cuda).filter(visible) else {
        return;
    };
    let base = Device::guess(&settings);
    let knobs = [
        "cuda_delta_hh_co:enabled=0",
        "cuda_delta_hh_dec:dec_narrow=1",
        "cuda_delta_rows:wide_rows=64",
    ];
    let bp = bf16_io(Pins::all(BF16_FORM));
    for hh in [2u32, 3] {
        for width in [64usize, 32] {
            for bf in [false, true] {
                let gr = hh_graph(3, [4, 2, 128, width as u64], hh);
                let (g, dev) = if bf {
                    (retyped(gr.clone(), Bf, Bf), base.clone().pinned(bp.clone()))
                } else {
                    (gr.clone(), base.clone())
                };
                let dev = tuned(&dev, &knobs);
                let dm = [4, 2, 128, width, hh as usize];
                let (tol, mc) = if bf { (2e-2, 0.99) } else { (2e-3, 0.999) };
                let sfx = if bf { "_bf16" } else { "" };
                let mut st = Store::default();
                let mut run = open(lower(&g, 0, &[(Rows, 64)], &dev).unwrap(), &settings).unwrap();
                let chk = |r: &mut dyn Run,
                           st: &mut Store,
                           sp: [&[u32]; 2],
                           rows: u64,
                           mode: &str,
                           seed: u64| {
                    let p = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
                    let want_entry = format!("cuda_delta_hh_{mode}_n16{sfx}");
                    assert_eq!(step_entry(&p.steps[0]), want_entry, "rows={rows}");
                    r.replan(&p).unwrap();
                    let (di, ri) = delta_io(dm, sp, bf, seed);
                    let got = r.run(&di.each_ref().map(Tensor::view)).unwrap().remove(0);
                    let want = run_kept(&gr, &[], st, 0, &ri).unwrap().remove(0);
                    let (d, c) = diff_cos(&to_f32(&got), want.floats().unwrap());
                    assert!(
                        d < tol && c >= mc,
                        "hh={hh} width={width} bf={bf} rows={rows}: {d:.3e} {c:.6}"
                    );
                };
                // One-row decode: pos 0 reset, then non-zero pos.
                chk(run.as_mut(), &mut st, [&[0], &[0]], 1, "one128", 700);
                chk(run.as_mut(), &mut st, [&[0], &[5]], 1, "one128", 701);
                // Multi-row decode across seqs, mid-sequence reset.
                chk(run.as_mut(), &mut st, [&S16, &P16], 16, "dec128", 702);
                // Wide decode with pos 0 resets.
                let (s64, p64): (Vec<u32>, Vec<u32>) =
                    (0..64).map(|i| (i % 2, (i / 2) * 3 % 7)).unzip();
                chk(run.as_mut(), &mut st, [&s64, &p64], 64, "wide128", 703);
            }
        }
    }
}
