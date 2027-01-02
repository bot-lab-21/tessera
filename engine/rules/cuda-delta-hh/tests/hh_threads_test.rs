//! Householder thread schedules, including the split-Q path.
use tessera_attention as _;
use tessera_cuda_delta as _;
use tessera_cuda_delta_hh as _;
use tessera_graph::{DType::Bf16 as Bf, DimName::Rows};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_kernels as _;
use tessera_lower::{
    Backend, COMMIT, Compute, Device, PEEK, Pins, Settings, Shape, Step, form::BF16_FORM, lower,
};
use tessera_rule_cases::testing::cuda::{step_entry, step_text};
use tessera_rule_cases::testing::delta::{cuda_plat, delta_io, hh_graph, row_entry};
use tessera_rule_cases::testing::live::bf16_io;
use tessera_rule_cases::testing::{
    assert_bad_knobs, bits, diff_cos, gpu_runs, grid, retyped, run_step, to_f32, tuned, visible,
};
use tessera_run::{Run, open};

const SPLIT: &str = "cuda_delta_hh_wy:wy_threads=384";
const SMALL: &str = "cuda_delta_hh_dec:cdh_threads=32";
const NARROW: &str = "cuda_delta_hh_dec:cdh_n16_threads=32";
const CO_OFF: &str = "cuda_delta_hh_co:enabled=0";
const CO_ON: [&str; 4] = ["enabled=1", "evict=2", "fast_exp=1", "lds4=1"];

fn check(s: &Step, entry: &str, grid: (usize, usize), threads: usize) {
    let name = match entry {
        e if e.contains("_n16") => "CDH_N16_THREADS",
        e if e.contains("_wy_") => "WY_THREADS",
        _ => "CDH_THREADS",
    };
    assert_eq!(step_entry(s), entry);
    assert_eq!(s.kernel.needs().group_threads, threads);
    assert_eq!(s.kernel.launches(s)[0].shape, Shape::grid(grid, threads));
    assert!(step_text(s).contains(&format!("#define {name} {threads}\n")));
}

#[test]
fn cuda_hh_thread_knobs() {
    let d = Device::guess(&Settings::default())
        .on(cuda_plat("sm_120", 99))
        .with_compute(Compute::Bf16);
    let g = hh_graph(1, [24, 24, 128, 64], 3);
    let plan = |r, dev: &Device| lower(&g, 0, &[(Rows, r)], dev).unwrap();
    for (spec, min, max) in [(SPLIT, 256, 384), (SMALL, 32, 128), (NARROW, 32, 64)] {
        let (name, _) = spec.split_once('=').unwrap();
        for v in [min - 1, max + 1] {
            assert!(d.knobs.clone().parse(&format!("{name}={v}")).is_err());
        }
    }
    let v16 = tuned(&d, &["cuda_delta_hh_wy:rec_v_tile=2"]);
    let split = tuned(&v16, &[SPLIT]);
    let p = plan(2048, &split);
    let base = plan(2048, &v16);
    check(&p.steps[1], "cuda_delta_hh_wy_prep_t384", (116, 24), 384);
    check(&p.steps[2], "cuda_delta_hh_wy_v16_t384_v2", (4, 24), 384);
    for i in [1, 2] {
        let s = &p.steps[i];
        assert_eq!(s.kernel.load(0).unwrap().group, 384);
        assert_ne!(s.kernel.load_key(), base.steps[i].kernel.load_key());
        assert!(step_text(s).contains("#define CDH_WY_GROUPS 1\n"));
    }
    let v8 = plan(2048, &tuned(&d, &[SPLIT, "cuda_delta_hh_wy:rec_v_tile=1"]));
    assert_eq!(
        v8.steps[2].kernel.load_key(),
        plan(2048, &d).steps[2].kernel.load_key()
    );
    for (plan, held) in [(&v8, 99.0), (&base, 104.0), (&p, 122.0)] {
        assert_eq!(plan.steps[2].kernel.load(0).unwrap().trip.held, held);
    }
    check(&v8.steps[2], "cuda_delta_hh_wy_v8_v2", (8, 24), 256);
    for dev in [
        split.clone().with_compute(Compute::Exact),
        split.on(cuda_plat("sm_75", 64)),
    ] {
        let p = plan(2048, &dev);
        assert_eq!(p.steps.len(), 1);
        check(&p.steps[0], "cuda_delta_hh_128", (48, 1), 128);
    }
    let d_no_co = tuned(&d, &[CO_OFF]);
    let wide = tuned(&d_no_co, &["cuda_delta_hh_dec:dec_narrow=0"]);
    let small = tuned(&wide, &[SMALL]);
    for (r, mode, blocks) in [(1, "one128", 96), (8, "dec128", 96), (128, "128", 192)] {
        let (p, entry) = (plan(r, &small), format!("cuda_delta_hh_{mode}_t32"));
        check(&p.steps[0], &entry, (blocks, 1), 32);
        let wide_key = plan(r, &wide).steps[0].kernel.load_key();
        assert_ne!(p.steps[0].kernel.load_key(), wide_key);
    }
    let src = step_text(&plan(4, &d_no_co).steps[0]);
    for (k, n) in [("DEC", 2), ("C128", 3), ("C64", 4), ("N16", 6)] {
        let def = format!("#define CDH_{k}_GROUPS {n}\n");
        assert!(src.contains(&def), "{def}");
    }
    let p = plan(4, &tuned(&wide, &["cuda_delta_hh_dec:cdh_threads=49"]));
    check(&p.steps[0], "cuda_delta_hh_dec128_t64", (48, 1), 64);
    let p = plan(4, &tuned(&d.on(cuda_plat("sm_121", 99)), &[NARROW, CO_OFF]));
    check(&p.steps[0], "cuda_delta_hh_dec128_n16_t32", (192, 1), 32);
}

fn co_dev(d: &Device, xs: &[&str]) -> Device {
    let ks: Vec<_> = xs.iter().map(|s| format!("cuda_delta_hh_co:{s}")).collect();
    let refs: Vec<&str> = ks.iter().map(String::as_str).collect();
    tuned(d, &refs)
}

#[test]
fn cuda_hh_co_lowering() {
    let sm121 = Device::guess(&Settings::default())
        .on(cuda_plat("sm_121", 48))
        .with_compute(Compute::Bf16);
    for bad in ["warps=1", "warps=5", "evict=3", "groups=0", "groups=13"] {
        assert_bad_knobs(&sm121, &[format!("cuda_delta_hh_co:{bad}").as_str()]);
    }
    let g = hh_graph(16, [20, 20, 128, 64], 3);
    let plan = |r, d: &Device| lower(&g, 0, &[(Rows, r)], d).unwrap();
    // Default sm_120 and sm_121: active-slot grid, 4 warps, fast_exp/evict/lds4/hh3.
    let sm120 = sm121.clone().on(cuda_plat("sm_120", 48));
    for dev in [&sm120, &sm121] {
        for (r, want_grid) in [(1u64, 40usize), (4, 160), (8, 320), (64, 640)] {
            let p = plan(r, dev);
            let s = &p.steps[0];
            assert_eq!(step_entry(s), "cuda_delta_hh_co128");
            assert_eq!(grid(s), (want_grid, 1, 128));
            assert_eq!(s.kernel.needs().group_bytes, 3584);
            let txt = step_text(s);
            for def in ["FAST_EXP 1", "EVICT 2", "LDS4 1", "HH 3"] {
                assert!(txt.contains(&format!("#define CDH_CO_{def}\n")), "{def}");
            }
        }
    }
    // Prefill >= 256 still uses WY pipeline.
    assert_eq!(row_entry(&g, 256, &sm121), "cuda_delta_hh_wy_scan_v2");
    // Peeks -> Commits twin specializes entry and shrinks SMEM.
    let pk = lower(&g, 0, &[(Rows, 8), (PEEK, 1)], &sm121).unwrap();
    let s = &pk.steps[0];
    let cm = s.kernel.commit().expect("commit twin");
    assert_eq!(cm.needs().group_bytes, 2560);
    assert_ne!(cm.load_key(), s.kernel.load_key());
    assert!(matches!(
        cm.source(),
        tessera_lower::Source::Fixed {
            entry: "cuda_delta_hh_co128_commit",
            ..
        }
    ));
    // Warps=2, BF16, dynamic hh=5, width=48 fallback.
    let w2 = co_dev(&sm121, &["warps=2", "groups=8", "evict=1", "lds4=0"]);
    let sw2 = &plan(8, &w2).steps[0];
    assert_eq!(step_entry(sw2), "cuda_delta_hh_co128_w2");
    assert_eq!(sw2.kernel.needs().group_bytes, 2816);
    assert_eq!(grid(sw2), (320, 1, 64));
    let dbf = sm121.clone().pinned(bf16_io(Pins::all(BF16_FORM)));
    let gbf = retyped(g.clone(), Bf, Bf);
    let sbf = &lower(&gbf, 0, &[(Rows, 8), (PEEK, 1)], &dbf).unwrap().steps[0];
    assert_eq!(step_entry(sbf), "cuda_delta_hh_co128_bf16");
    assert!(step_text(sbf).contains("#define CDH_CO_IO_MASK 63\n"));
    let cbf = sbf.kernel.commit().expect("bf16 commit");
    assert!(matches!(
        cbf.source(),
        tessera_lower::Source::Fixed {
            entry: "cuda_delta_hh_co128_commit_bf16",
            ..
        }
    ));
    let g5 = hh_graph(4, [4, 2, 128, 32], 5);
    let s5 = &lower(&g5, 0, &[(Rows, 4)], &sm121).unwrap().steps[0];
    assert_eq!(s5.kernel.needs().group_bytes, 4096);
    assert!(!step_text(s5).contains("#define CDH_CO_HH 5\n"));
    let g48 = hh_graph(2, [4, 2, 128, 48], 3);
    assert_eq!(row_entry(&g48, 4, &sm121), "cuda_delta_hh_dec128_n16");
}

#[test]
fn cuda_hh_co_parity() {
    let Some(settings) = gpu_runs(Backend::Cuda).filter(visible) else {
        return;
    };
    let base = Device::guess(&settings);
    let bp = bf16_io(Pins::all(BF16_FORM));
    let (s16, p16): ([u32; 16], [u32; 16]) = (
        [0, 0, 1, 9, 0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 0, 1],
        [0, 0, 0, 1, 1, 1, 0, 1, 2, 2, 3, 3, 2, 2, 0, 4],
    );
    for warps in [4usize, 2] {
        let (w, gk) = (format!("warps={warps}"), format!("groups={}", 16 / warps));
        let kn = [&CO_ON[..], &[w.as_str(), gk.as_str()][..]].concat();
        for (hh, width, seqs) in [(3u32, 64usize, 16u64), (2, 32, 4), (5, 32, 48)] {
            for bf in [false, true] {
                let gr = hh_graph(seqs, [4, 2, 128, width as u64], hh);
                let (g, d0) = if bf {
                    (retyped(gr.clone(), Bf, Bf), base.clone().pinned(bp.clone()))
                } else {
                    (gr.clone(), base.clone())
                };
                let dev = co_dev(&d0, &kn);
                let dm = [4, 2, 128, width, hh as usize];
                let (tol, mc) = if bf { (2e-2, 0.99) } else { (2e-3, 0.999) };
                let mut st = Store::default();
                let mut run = open(lower(&g, 0, &[(Rows, 40)], &dev).unwrap(), &settings).unwrap();
                let mut chk = |sp: [&[u32]; 2], rows: u64, seed: u64| {
                    let p = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
                    run.replan(&p).unwrap();
                    let (di, ri) = delta_io(dm, sp, bf, seed);
                    let got = run.run(&di.each_ref().map(Tensor::view)).unwrap().remove(0);
                    let want = run_kept(&gr, &[], &mut st, 0, &ri).unwrap().remove(0);
                    let (d, c) = diff_cos(&to_f32(&got), want.floats().unwrap());
                    assert!(
                        d < tol && c >= mc,
                        "w={warps} hh={hh} dv={width} bf={bf} r={rows}: {d:.3e} {c:.6}"
                    );
                };
                chk([&[0], &[0]], 1, 800);
                chk([&[0], &[5]], 1, 801);
                chk([&s16.map(|s| s.min(seqs as u32 - 1)), &p16], 16, 802);
                let (s40, p40): (Vec<u32>, Vec<u32>) = (0..40u32)
                    .map(|i| (i % 3, if i == 32 { 10 } else { i / 3 }))
                    .unzip();
                chk([&s40, &p40], 40, 803);
            }
        }
    }
    // Peek + Commit round-trip parity on Mistral 5 Flash TP=2 geometry.
    let gr = hh_graph(16, [20, 20, 128, 64], 3);
    let g = retyped(gr.clone(), Bf, Bf);
    let kn = [&CO_ON[..], &["warps=4"][..]].concat();
    let dev = co_dev(&base.clone().pinned(bp), &kn);
    let pp = lower(&g, 0, &[(Rows, 8), (PEEK, 1)], &dev).unwrap();
    let cm = pp.commit();
    let mut run = open(pp, &settings).unwrap();
    let mut st = Store::default();
    let dm = [20, 20, 128, 64, 3];
    let (sl, po) = ([0u32, 0, 1, 1, 2, 2, 3, 3], [0u32, 1, 0, 1, 0, 1, 0, 1]);
    let (di, ri) = delta_io(dm, [&sl, &po], true, 900);
    run.feed(&di.each_ref().map(Tensor::view)).unwrap();
    let fwd = run.plan().forward();
    run.submit(fwd).unwrap();
    let pk_out = run.read(run.plan().outputs[0].slot).unwrap();
    let want_pk = run_kept(&gr, &[], &mut st.clone(), 0, &ri)
        .unwrap()
        .remove(0);
    let (d, c) = diff_cos(&to_f32(&pk_out), want_pk.floats().unwrap());
    assert!(d < 2e-2 && c >= 0.99, "peek: {d:.3e} {c:.6}");
    run.bind(COMMIT, 6);
    run.submit(cm).unwrap();
    let sub = tessera_rule_cases::testing::head_rows(&ri, 6);
    let _ = run_kept(&gr, &[], &mut st, 0, &sub).unwrap();
    run.replan(&lower(&g, 0, &[(Rows, 4)], &dev).unwrap())
        .unwrap();
    let (sl2, po2) = ([0u32, 1, 2, 3], [2u32, 2, 2, 0]);
    let (di2, ri2) = delta_io(dm, [&sl2, &po2], true, 901);
    let out2 = run_step(run.as_mut(), &di2);
    let want2 = run_kept(&gr, &[], &mut st, 0, &ri2).unwrap().remove(0);
    let (d2, c2) = diff_cos(&to_f32(&out2), want2.floats().unwrap());
    assert!(d2 < 2e-2 && c2 >= 0.99, "after commit: {d2:.3e} {c2:.6}");
}

#[test]
fn cuda_hh_thread_parity() {
    let Some(settings) = gpu_runs(Backend::Cuda).filter(visible) else {
        return;
    };
    let d = Device::guess(&settings).with_compute(Compute::Bf16);
    if d.platform.bf16_tile().is_none() {
        return;
    }
    for bf in [false, true] {
        let mut g = hh_graph(2, [4, 2, 128, 48], 3);
        let mut dev = d.clone();
        if bf {
            g = retyped(g, Bf, Bf);
            dev = dev.pinned(bf16_io(Pins::all(BF16_FORM)));
        }
        let plan = |r, d: &Device| lower(&g, 0, &[(Rows, r)], d).unwrap();
        for narrow in [0, 1].map(|n| format!("cuda_delta_hh_dec:dec_narrow={n}")) {
            let base = tuned(&dev, &[narrow.as_str(), CO_OFF]);
            let test = tuned(&base, &[SPLIT, SMALL, NARROW]);
            let mut a = open(plan(257, &base), &settings).unwrap();
            let mut b = open(plan(257, &test), &settings).unwrap();
            for (seed, n) in [257, 8, 1, 33, 256, 4].into_iter().enumerate() {
                let slots: Vec<u32> = (0..n).map(|i| i % 2).collect();
                let pos: Vec<u32> = (0..n)
                    .map(|i| {
                        if n == 256 || (seed == 0 && i < 2) {
                            0
                        } else if i == 48 {
                            24
                        } else if i == 66 {
                            0
                        } else {
                            i / 2 + 1
                        }
                    })
                    .collect();
                let (io, _) = delta_io([4, 2, 128, 48, 3], [&slots, &pos], bf, 300 + seed as u64);
                let views = io.each_ref().map(Tensor::view);
                let run = |r: &mut dyn Run, d| {
                    r.replan(&plan(u64::from(n), d)).unwrap();
                    to_f32(&r.run(&views).unwrap().remove(0))
                };
                let x = run(a.as_mut(), &base);
                let y = run(b.as_mut(), &test);
                assert!(
                    x.iter().all(|v| v.is_finite()) && bits(&x) == bits(&y),
                    "{narrow} bf={bf} rows={n}"
                );
            }
        }
    }
}

#[test]
fn hh_co_sm121_defaults() {
    let sm121 = Device::guess(&Settings::default())
        .on(cuda_plat("sm_121", 48))
        .with_compute(Compute::Bf16);
    let sm120 = sm121.clone().on(cuda_plat("sm_120", 48));
    let g = hh_graph(16, [24, 24, 128, 64], 3);
    for dev in [&sm121, &sm120] {
        for r in [1u64, 16, 128, 192] {
            let p = lower(&g, 0, &[(Rows, r)], dev).unwrap();
            assert_eq!(step_entry(&p.steps[0]), "cuda_delta_hh_co128");
            assert!(step_text(&p.steps[0]).contains("#define CDH_CO_GROUPS 5\n"));
        }
        assert_eq!(row_entry(&g, 224, dev), "cuda_delta_hh_128");
    }
    let ovr = co_dev(&sm121, &["groups=4", "max_rows=64"]);
    let p = lower(&g, 0, &[(Rows, 16)], &ovr).unwrap();
    assert!(!step_text(&p.steps[0]).contains("#define CDH_CO_GROUPS 5\n"));
    assert_eq!(row_entry(&g, 128, &ovr), "cuda_delta_hh_128");
}
