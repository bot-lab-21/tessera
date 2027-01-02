//! Selection and CUDA parity for D=512 flash prefill and decode.

use tessera_attention as _;
use tessera_cuda_attention as _;
use tessera_cuda_gqa256 as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Segments, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, Port, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load, NVFP4_FORM, Pins};
use tessera_lower::{Compute, Device, Settings, kept, lower};
use tessera_rule_cases::testing::cuda::{cuda_runs, find_step, step_entry, step_text};
use tessera_rule_cases::testing::{close, has_step, reverse_pages, run_step, test_platform};
use tessera_run::open;
use tessera_testkit::Noise;
use tessera_trace::Model;

/// Sequences, context bound, row bound and head counts.
type Dims = [u64; 5];

fn graph([seqs, ctx, rows, h, kvh]: Dims, mask: Mask, sinks: u8, tied: bool) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, rows),
        Dim::fixed(Heads, h),
        Dim::fixed(KvHeads, kvh),
        Dim::fixed(HeadDim, 512),
    ]);
    let kv = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (kk, vk) = (m.kept(kv.clone()), m.kept(kv));
    let p = |r, ty| Port { role: r, ty };
    let t = |h| {
        p(
            Role::Tokens,
            TensorType::new([Rows, h, HeadDim], DType::F32),
        )
    };
    let u = |r| p(r, TensorType::new([Rows], DType::U32));
    let mut ps = vec![
        t(Heads),
        t(KvHeads),
        t(KvHeads),
        u(Role::Slots),
        u(Role::Positions),
    ];
    if sinks == 1 {
        ps.push(p(Role::Tokens, TensorType::new([Heads], DType::F32)));
    } else if sinks > 1 {
        ps.push(p(Role::Tokens, TensorType::new([Rows, Heads], DType::F32)));
    }
    let ins = m.entry_many(EntryKind::Step, &ps);
    let by = [&ins[3], &ins[4]];
    let (q, k) = (ins[0].scale(1.0), ins[1].append(&kk, by));
    let v = (!tied).then(|| ins[2].append(&vk, by));
    let qkv = [&q, &k, v.as_ref().unwrap_or(&k)];
    let sc = (512.0f32).powf(-0.5);
    let y = if sinks > 0 {
        m.attend_rows_sinks(mask, sc, qkv, by, None, &ins[5])
    } else {
        m.attend_rows(mask, sc, qkv, by, None)
    };
    m.finish([(Role::Logits, &y)])
}

/// `base` on `plat`. Flags: paged KV, BF16 I/O, exact compute.
fn dev_on(base: Device, plat: Platform, kv: &'static dyn Load, [pg, bf, ex]: [bool; 3]) -> Device {
    let mut pins = Pins::default().kept(kv);
    if bf {
        pins = pins.activations(BF16_FORM).outputs(BF16_FORM);
    }
    let c = if ex { Compute::Exact } else { Compute::Bf16 };
    let mut d = base.on(plat).with_compute(c).pinned(pins);
    if pg {
        d.kept = &kept::PAGED16;
    }
    d
}

fn mock_dev(chip: [&str; 2], kv: &'static dyn Load, pg: bool, bf: bool, ex: bool) -> Device {
    let [chip, name] = chip;
    let plat = Platform {
        name: name.into(),
        ..test_platform("cuda", chip, 96 << 10)
    };
    dev_on(Device::guess(&Settings::default()), plat, kv, [pg, bf, ex])
}

const GB10: [&str; 2] = ["sm_121", "NVIDIA GB10"];

fn draw(rng: &mut Noise, s: Vec<usize>) -> Tensor {
    Tensor::f32(
        s.clone(),
        (0..s.iter().product()).map(|_| rng.draw() * 0.4).collect(),
    )
}

/// Q, K, V, slots, positions, then sinks per `sk`.
fn feeds(
    rng: &mut Noise,
    (r, hu, ku): (usize, usize, usize),
    slots: Vec<u32>,
    pos: Vec<u32>,
    sk: u8,
) -> Vec<Tensor> {
    let mut ins = vec![
        draw(rng, vec![r, hu, 512]),
        draw(rng, vec![r, ku, 512]),
        draw(rng, vec![r, ku, 512]),
        Tensor::u32(vec![r], slots),
        Tensor::u32(vec![r], pos),
    ];
    if sk == 1 {
        ins.push(Tensor::f32(
            vec![hu],
            (0..hu).map(|i| -2.0 + i as f32 * 0.2).collect(),
        ));
    } else if sk == 2 {
        ins.push(Tensor::f32(
            vec![r, hu],
            (0..r * hu).map(|i| -1.5 + (i % 7) as f32 * 0.2).collect(),
        ));
    }
    ins
}

#[test]
fn flash512_selection_and_bounds() {
    assert!(tessera_lower::knob_faults().is_empty());
    let src = include_str!("../src/flash512/prefill.cu");
    assert_eq!(tessera_lower::module::bare_bounds(src, Backend::Cuda), 0);
    let (m, fb) = ("fast_flash512_cuda", "fast_flash512_cuda_fallback");
    let (bf, fp, f3, n4) = (BF16_FORM, FP8_FORM, F32_FORM, NVFP4_FORM);
    let chk = |ch, kv: &'static dyn Load, pg, io, rule, want| {
        let g = graph([2, 1024, 256, 8, 2], Mask::Causal, 0, kv.name() != "nvfp4");
        let dev = mock_dev([ch, ch], kv, pg, io, false);
        let p = lower(&g, 0, &[(Context, 1024), (Rows, 64)], &dev).unwrap();
        let st = p.steps.iter().find(|s| s.rule == rule).unwrap();
        assert_eq!(step_entry(st), want);
        (st.kernel.needs(), step_text(st))
    };
    chk("sm_121", bf, false, false, m, "tessera_flash512_bf16");
    chk("sm_121", bf, true, true, m, "bf16xy_tessera_flash512_bf16");
    let (n121, t121) = chk("sm_121", fp, true, true, m, "bf16xy_tessera_flash512_fp8");
    assert_eq!((n121.dynamic_shared, n121.mxfp8_tile), (49_920, true));
    assert!(!t121.contains("#define F512_FP8_MIN_BLOCKS 2"));
    chk("sm_89", fp, false, false, m, "tessera_flash512_fp8");
    let (n89, t89) = chk("sm_89", fp, true, true, m, "bf16xy_tessera_flash512_fp8");
    assert_eq!((n89.dynamic_shared, n89.mxfp8_tile), (49_920, false));
    assert!(t89.contains("#define F512_FP8_MIN_BLOCKS 2"));
    let (n89b, t89b) = chk("sm_89", bf, true, true, m, "bf16xy_tessera_flash512_bf16");
    assert_eq!(n89b.dynamic_shared, 41_984);
    assert!(!t89b.contains("#define F512_MIN_BLOCKS 2"));
    let (n86, _) = chk(
        "sm_86",
        fp,
        true,
        true,
        fb,
        "bf16xy_tessera_flash512_fp8_bf16",
    );
    assert_eq!((n86.dynamic_shared, n86.mxfp8_tile), (41_984, false));
    chk("sm_86", fp, false, false, fb, "tessera_flash512_fp8_bf16");
    chk("sm_80", fp, false, false, fb, "tessera_flash512_fp8_bf16");
    chk("sm_121", f3, false, false, m, "tessera_flash512_f32");
    chk("sm_121", n4, false, false, m, "tessera_flash512_nvfp4");
    let biased = tessera_testkit::graphs::slot_bias_step([8, 2, 512], 512, 1.0, true);
    let sizes = [(Seqs, 2), (Context, 512), (Rows, 64)];
    for (chip, kv) in [("sm_121", bf), ("sm_80", fp)] {
        let dev = mock_dev([chip, chip], kv, true, false, false);
        let p = lower(&biased, 0, &sizes, &dev).unwrap();
        assert!(has_step(&p, "listed_attend"));
    }
    let g = graph([1, 512, 256, 8, 2], Mask::Causal, 0, false);
    for (r, ex) in [(8u64, false), (64, true)] {
        let dev = mock_dev(["sm_121"; 2], bf, false, false, ex);
        let p = lower(&g, 0, &[(Context, 512), (Rows, r)], &dev).unwrap();
        assert!(p.steps.iter().all(|s| !s.rule.starts_with(m)));
    }
    let mla_g = graph([16, 2048, 256, 16, 1], Mask::Back(127), 1, true);
    let mla_dev = mock_dev(GB10, fp, true, true, false);
    for (rows, segs, want_f512) in [(16u64, 16u64, false), (48, 16, false), (64, 4, true)] {
        let sz = [(Context, 2048), (Rows, rows), (Segments, segs)];
        let p = lower(&mla_g, 0, &sz, &mla_dev).unwrap();
        assert_eq!(has_step(&p, m), want_f512, "mla r={rows} segs={segs}");
        assert_eq!(has_step(&p, "fast_mla_attend"), !want_f512);
    }
    let gqa_g = graph([16, 2048, 256, 16, 2], Mask::Back(127), 1, true);
    let sz16 = [(Context, 2048), (Rows, 16), (Segments, 16)];
    assert!(has_step(&lower(&gqa_g, 0, &sz16, &mla_dev).unwrap(), m));
    let n4_g = graph([16, 2048, 256, 16, 1], Mask::Causal, 0, false);
    let n4_dev = mock_dev(GB10, n4, false, false, false);
    assert!(has_step(&lower(&n4_g, 0, &sz16, &n4_dev).unwrap(), m));
}

#[test]
fn flash512_cuda_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let settings = cuda_runs().into_iter().next().expect("a CUDA run");
    let mut rng = Noise(5122);
    let (bf, fp, f3, n4) = (BF16_FORM, FP8_FORM, F32_FORM, NVFP4_FORM);
    let mut run_case = |rows, mask, kv: &'static dyn Load, pg, sk, io, tied, ms, tol| {
        let g = graph([2, 256, 256, 8, 2], mask, sk, tied);
        let sz = [(Context, 256), (Rows, rows)];
        let probe = lower(&g, 0, &sz, &Device::guess(&settings)).unwrap();
        let plat = open(probe, &settings).unwrap().platform();
        let dev = dev_on(Device::guess(&settings), plat, kv, [pg, io, false]);
        let plan = lower(&g, 0, &sz, &dev).unwrap();
        let flash = |s: &tessera_lower::Step| s.rule.starts_with("fast_flash512");
        assert!(plan.steps.iter().any(flash));
        let mut runner = open(plan, &settings).unwrap();
        if pg {
            reverse_pages(runner.as_mut()).unwrap();
        }
        let (mut store, r) = (Store::default(), rows as usize);
        let (mut gv, mut wv) = (Vec::new(), Vec::new());
        for st in 0..2usize {
            let cut = r / 2 + 3;
            let slots: Vec<u32> = (0..r).map(|i| u32::from(ms && i >= cut)).collect();
            let pos: Vec<u32> = (0..r)
                .map(|i| {
                    let v = if ms && i >= cut {
                        st * (r - cut) + i - cut
                    } else if ms {
                        st * cut + i
                    } else {
                        st * r + i
                    };
                    v as u32
                })
                .collect();
            let ins = feeds(&mut rng, (r, 8, 2), slots, pos, sk);
            wv = run_kept(&g, &[], &mut store, 0, &ins)
                .unwrap()
                .remove(0)
                .floats()
                .unwrap()
                .to_vec();
            gv = run_step(runner.as_mut(), &ins).floats().unwrap().to_vec();
        }
        let tag = format!("r={r} kv={} ms={ms}", kv.name());
        close(&gv, &wv, tol, 0.99, &tag);
    };
    run_case(64, Mask::Causal, bf, false, 0, true, true, false, 2.5e-2);
    run_case(73, Mask::Back(47), fp, true, 1, true, true, false, 7e-2);
    run_case(50, Mask::Causal, bf, true, 2, false, false, true, 2.5e-2);
    run_case(40, Mask::Causal, fp, false, 1, false, false, true, 7e-2);
    run_case(35, Mask::Causal, f3, false, 0, false, false, false, 2e-2);
    run_case(32, Mask::Causal, n4, false, 0, false, false, false, 1.8e-1);
}

#[test]
fn gqa512_selection_and_bounds() {
    assert_eq!(
        tessera_lower::module::bare_bounds(include_str!("../src/gqa512/decode.cu"), Backend::Cuda),
        0
    );
    for (h, kvh, rows, kv, paged, want) in [
        (8, 2, 1, BF16_FORM, false, "tessera_gqa512_dec4_bf16"),
        (8, 2, 1, FP8_FORM, true, "tessera_gqa512_dec4_fp8"),
        (8, 2, 1, NVFP4_FORM, false, "tessera_gqa512_dec4_nvfp4"),
        (32, 4, 1, BF16_FORM, false, "tessera_gqa512_dec8_bf16"),
        (8, 1, 1, F32_FORM, true, "tessera_gqa512_dec8_f32"),
        (8, 2, 8, BF16_FORM, false, "tessera_gqa512_verify_bf16"),
        (16, 1, 1, BF16_FORM, false, "tessera_gqa512_dec16_bf16"),
        (16, 1, 15, BF16_FORM, true, "tessera_gqa512_dec16_bf16"),
        (12, 1, 1, FP8_FORM, true, "tessera_gqa512_dec16_fp8"),
        (16, 1, 1, NVFP4_FORM, false, "tessera_gqa512_dec16_nvfp4"),
        (16, 1, 1, F32_FORM, false, "tessera_gqa512_dec16_f32"),
    ] {
        let g = graph([2, 4096, 64, h, kvh], Mask::Causal, 0, false);
        let dev = mock_dev(GB10, kv, paged, false, false);
        let p = lower(&g, 0, &[(Context, 4096), (Rows, rows)], &dev).unwrap();
        assert_eq!(step_entry(find_step(&p, "fast_gqa512_decode")), want);
        assert!(has_step(&p, "fast_gqa512_merge"));
    }
    let g_bf = graph([1, 128, 64, 8, 2], Mask::Causal, 1, true);
    let dev_io = mock_dev(GB10, BF16_FORM, false, true, false);
    let p_one = lower(&g_bf, 0, &[(Context, 128), (Rows, 1)], &dev_io).unwrap();
    let one = step_entry(find_step(&p_one, "fast_gqa512_decode"));
    assert_eq!(one, "bf16xy_tessera_gqa512_dec4_bf16");
    assert!(!has_step(&p_one, "fast_gqa512_merge"));
    let g = graph([1, 512, 64, 8, 2], Mask::Causal, 0, false);
    let dev = mock_dev(GB10, BF16_FORM, false, false, false);
    let p_pre = lower(&g, 0, &[(Context, 512), (Rows, 16)], &dev).unwrap();
    assert!(p_pre.steps.iter().all(|s| s.rule != "fast_gqa512_decode"));
    let g16 = graph([2, 4096, 64, 16, 1], Mask::Causal, 0, false);
    let mut off = dev.clone();
    off.knobs.set("fast_gqa512_decode:dec16", 0).unwrap();
    for (rows, want) in [
        (1, "tessera_gqa512_dec8_bf16"),
        (15, "tessera_gqa512_verify_bf16"),
    ] {
        let p = lower(&g16, 0, &[(Context, 4096), (Rows, rows)], &off).unwrap();
        assert_eq!(step_entry(find_step(&p, "fast_gqa512_decode")), want);
    }
    let g120 = graph([2, 16384, 64, 16, 2], Mask::Causal, 0, false);
    let sm120 = mock_dev(["sm_120", "RTX PRO 6000"], BF16_FORM, false, true, false);
    let p120 = lower(&g120, 0, &[(Context, 16384), (Rows, 1)], &sm120).unwrap();
    let sizes = find_step(&p120, "fast_gqa512_decode").kernel.sizes();
    assert_eq!(sizes[4], 188);
    let p120_r16 = lower(&g120, 0, &[(Context, 16384), (Rows, 16)], &sm120).unwrap();
    assert!(has_step(&p120_r16, "fast_flash512_cuda"));
    let sm89 = mock_dev(["sm_89", "RTX 4090"], BF16_FORM, false, true, false);
    let g89 = graph([2, 65536, 64, 16, 1], Mask::Causal, 0, false);
    for (g, ctx, want) in [(&g89, 16384, 128), (&g89, 65536, 256), (&g120, 16384, 128)] {
        let p = lower(g, 0, &[(Context, ctx), (Rows, 1)], &sm89).unwrap();
        assert_eq!(find_step(&p, "fast_gqa512_decode").kernel.sizes()[4], want);
    }
}

#[test]
fn gqa512_cuda_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let settings = cuda_runs().into_iter().next().expect("a CUDA run");
    let mut rng = Noise(5121);
    let (bf, fp, f3, n4) = (BF16_FORM, FP8_FORM, F32_FORM, NVFP4_FORM);
    const PAGED: u8 = 1;
    const EXACT: u8 = 2;
    const BF_IO: u8 = 4;
    const TIED: u8 = 8;
    const ALL_BF: u8 = PAGED | BF_IO | TIED;
    let mut run = |shape: [u64; 4], mask, kv: &'static dyn Load, sk, flags: u8, tol| {
        let [h, kvh, rows, ctx] = shape;
        let [pg, ex, io, td] = [PAGED, EXACT, BF_IO, TIED].map(|f| flags & f != 0);
        let g = graph([2, ctx, 64, h, kvh], mask, sk, td);
        let sz = [(Context, ctx), (Rows, rows)];
        let probe = lower(&g, 0, &sz, &Device::guess(&settings)).unwrap();
        let plat = open(probe, &settings).unwrap().platform();
        let dev = dev_on(Device::guess(&settings), plat, kv, [pg, io, ex]);
        let plan = lower(&g, 0, &sz, &dev).unwrap();
        assert!(plan.steps.iter().any(|s| s.rule == "fast_gqa512_decode"));
        let mut runner = open(plan, &settings).unwrap();
        if pg {
            reverse_pages(runner.as_mut()).unwrap();
        }
        let mut store = Store::default();
        let (r, hu, ku) = (rows as usize, h as usize, kvh as usize);
        let steps = (ctx as usize / r).min(if r == 1 { 200 } else { 40 });
        let (mut last_got, mut last_want) = (Vec::new(), Vec::new());
        for st in 0..steps {
            let slots: Vec<u32> = (0..r).map(|i| u32::from(i + 1 == r && r > 4)).collect();
            let pos: Vec<u32> = (0..r)
                .map(|i| {
                    if slots[i] == 1 {
                        st as u32
                    } else {
                        (st * (r - usize::from(r > 4)) + i) as u32
                    }
                })
                .collect();
            let ins = feeds(&mut rng, (r, hu, ku), slots, pos, sk);
            let want = run_kept(&g, &[], &mut store, 0, &ins).unwrap().remove(0);
            let got = run_step(runner.as_mut(), &ins);
            last_got = got.floats().unwrap().to_vec();
            last_want = want.floats().unwrap().to_vec();
        }
        let tag = format!("h={h}/{kvh} r={r} kv={}", kv.name());
        close(&last_got, &last_want, tol, 0.99, &tag);
    };
    run([8, 2, 1, 512], Mask::Causal, bf, 0, BF_IO | TIED, 1.5e-2);
    run([8, 2, 1, 128], Mask::Causal, bf, 1, BF_IO | TIED, 1.5e-2);
    run([8, 2, 1, 512], Mask::Back(127), fp, 1, PAGED, 4e-2);
    run([32, 4, 1, 512], Mask::Causal, bf, 2, ALL_BF, 1.5e-2);
    run([8, 1, 1, 256], Mask::Causal, f3, 0, EXACT, 2e-4);
    run([8, 2, 1, 256], Mask::Causal, n4, 0, 0, 1.5e-1);
    run([8, 2, 6, 512], Mask::Causal, bf, 1, PAGED | BF_IO, 1.5e-2);
    run([16, 1, 1, 512], Mask::Causal, bf, 0, PAGED | BF_IO, 1.5e-2);
    run([16, 1, 15, 512], Mask::Causal, bf, 1, PAGED | BF_IO, 1.5e-2);
    run([16, 1, 6, 256], Mask::Causal, f3, 0, EXACT, 2e-4);
    run([11, 1, 4, 128], Mask::Causal, fp, 2, PAGED, 4e-2);
    run([16, 1, 1, 128], Mask::Causal, n4, 0, 0, 1.5e-1);
}
