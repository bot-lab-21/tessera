use tessera_graph::{Dim, DimName::*, EntryKind::Forward, Role::Logits};
use tessera_lower::form::{BF16_FORM as BF, PrefillShadow::All, Weight as W, named};
use tessera_rule_cases::testing::{compact_scale_pins, trellis::*};
use tessera_testkit::{Noise, cosine_f32, graphs::floats};
use {super::*, tessera_cuda_matmul as _, tessera_cuda_trellis_moe as _};
use {tessera_device_linear as _, tessera_kernels as _, tessera_mem as tm, tessera_trace as tr};
#[test]
fn c8_shadow_guard() {
    let (f, k3, fx) = ("trellis_k4_pmul1x_f16", "trellis_k3_pmul1x_f16", Dim::fixed);
    let (lm, tl) = ("tessera_nvfp4_large_m", "tessera_nvfp4_tail_128x64");
    let (nf, gu, mut rng) = (named(f).unwrap(), "ds41_mx4_gu4_bn128p_q4", Noise(90));
    let rot = |m0, k, n| {
        let m = tr::Model::new(vec![Dim::bounded(Rows, m0), fx(Hidden, k), fx(Ffn, n)]);
        let w: tr::Rotated = tr::part(&m, &mut vec![], "w", &[Hidden.into(), Ffn.into()]);
        let [x] = m.entry(Forward, [floats([Rows, Hidden])]);
        let y = x.mul_vector(&w.suh).hadamard(128).matmul(&w.w);
        m.finish([(Logits, &y.hadamard(128).mul_vector(&w.svh))])
    };
    let dev = |p: &_, mode, dt| {
        let mut d = pinned(p, Compute::Bf16, f);
        let p0 = d.pins.activations(BF).outputs(BF);
        (d.pins, d.pins.act_dtypes.dense) = (p0.pin("*.w", nf).with_prefill_shadow(mode), dt);
        d
    };
    let h = |g: &_, r, d: &_, k| entries(&low(g, r, d), |_| true).contains(&k);
    let (w, mut d) = (rot(4096, 2048, 2048), dev(&gb10(), All, ActDtype::Int8));
    let (q, p, a4) = (low(&w, 4096, &d), sm120("P", 188, 1e12), "tessera_nvfp4_a4");
    let z = |x: &tessera_lower::Step| x.kernel.needs().dynamic_shared == 0;
    assert!(q.steps.iter().any(z) && entries(&q, |_| true).contains(&lm));
    assert!(h(&rot(4096, 2048, 512), 4096, &d, tl));
    let (mut sp, mut m1) = (MoeSpec::default(), pinned(&gb10(), Compute::Bf16, k3));
    sp.experts = 64;
    let q4 = moe_graph(sp, None);
    m1.pins = compact_scale_pins(k3, true).with_prefill_shadow(PrefillShadow::Moe);
    set_knobs(&mut m1, "cuda_trellis_fp4_shadow", ["w4a4=1"]);
    assert!(!h(&w, 1280, &d, lm) && !h(&q4, 512, &m1, gu) && h(&q4, 768, &m1, gu));
    assert!(h(&w, 256, &d.clone().on(p.clone()), a4) && h(&q4, 256, &m1.clone().on(p), gu));
    set_knobs(&mut d, "trellis_nvfp4_shadow", ["min_rows=256"]);
    set_knobs(&mut m1, "cuda_trellis_fp4_shadow", ["min_rpe=6"]);
    assert!(h(&w, 256, &d, a4) && h(&q4, 256, &m1, gu));
    if let Some((t, live)) = live_cuda().filter(|(_, p)| sm_arch(&p.arch) >= Some(120)) {
        for (mh, ml, k, n, we) in [(1024, 900, 2048, 4096, lm), (4096, 1300, 4096, 512, tl)] {
            let g = rot(mh as u64, k as u64, n as u64);
            let b = pack_form([1, k, n], f, None, tm::trellis::INPUT_SIDE, &mut rng);
            let vf = |d, r: &mut _| W::Floats(fill_f32(vec![d], 0.8, r));
            let ws = [W::Packed(nf, b), vf(k, &mut rng), vf(n, &mut rng)];
            let run = |rows, mode, x: &[f32]| {
                let pl = low(&g, rows as u64, &dev(&live, mode, ActDtype::Auto));
                assert!(mode != All || entries(&pl, |_| true).contains(&we));
                let mut r = tessera_run::open(pl, &t).unwrap();
                (0..3).for_each(|i| r.load_weight(i, &ws[i as usize]).unwrap());
                first_out(&mut *r, &[tm::Tensor::f32(vec![rows, k], x.to_vec())])
            };
            let xt = fill_f32(vec![mh, k], 0.7, &mut rng);
            let (xh, got) = (xt.floats().unwrap(), run(mh, All, xt.floats().unwrap()));
            let c = cosine_f32(&got, &run(mh, PrefillShadow::Off, xh));
            assert!(c >= 0.988, "{we} {mh}x{n} {c:.4}");
            assert_eq!(&got[..ml * n], &run(ml, All, &xh[..ml * k])[..]);
        }
    }
}
