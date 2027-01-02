//! Sampling, spec-length drift, guided head and plan order checks.

use tessera_engine_cases::testing::{drift, guided_head, ranks_state, sampling};

/// One `#[test]` per list of shared check bodies.
macro_rules! checks {
    ($($name:ident => $($body:path),+;)*) => {$(
        #[test]
        fn $name() {
            $($body();)+
        }
    )*};
}

checks! {
    sampling_think_phase => sampling::run_sampling_checks;
    ds41_yoco_dspark_parity => guided_head::yoco_dspark_parity;
    yoco_model_guard => guided_head::yoco_model_guard, guided_head::gemma4_yoco_parity;
    dflash_adaptive_no_drift => drift::kimi_prose_calibration, drift::kimi_concave_no_drift;
    guided_head_ranks => guided_head::guided_head_ranks, guided_head::guided_head_cuda;
    glm54_split_phased => ranks_state::glm54_split_phased;
    kv_bounds_align => ranks_state::kv_bounds_align, ranks_state::owned_dynamic_kv, ranks_state::largest_weight_copy;
    owned_reclaim_32k => ranks_state::owned_reclaim_32k;
    owned_agreed_reprobe => ranks_state::owned_agreed_reprobe;
}

#[cfg(feature = "ax8860")]
#[test]
fn decoder_device_match() {
    use std::collections::HashMap;
    use tessera_gpukit::{ax8860::Context, device::Device as _};
    use tessera_graph::DimName::{Context as Ctx, Rows, Seqs};
    use tessera_interp::{Store, Tensor, run_kept};
    use tessera_lower::{Device, Launching, Pins, Settings, form::BF16_FORM, lower};
    use tessera_models::{Stack, decoder::*, shared::Swiglu};
    use tessera_run_device::testing::device;
    use tessera_testkit::{Noise, argmax, group_index::u32t, weights};
    use tessera_trace::Norm;
    tessera_ax8860_rt::driver::simulate();
    let plat = Context::new(0).unwrap().platform();
    let dev = Device::default()
        .on(plat)
        .pinned(Pins::all(BF16_FORM).activations(BF16_FORM));
    let mut cfg = Config::toy(8, 16);
    (cfg.stack, cfg.kv_heads) = (Stack::small(64, 32, 128), 1);
    let g = stepper::<Norm, Swiglu>(&cfg);
    let lo = |s, r| {
        let p = lower(&g, 0, &[(Seqs, s), (Rows, r), (Ctx, 16)], &dev).unwrap();
        let npu = ["ax8860_", "npu_"];
        let on_npu = |rule: &str| npu.iter().any(|name| rule.starts_with(name));
        assert!(p.steps.iter().all(|st| on_npu(st.rule)));
        p
    };
    let (p0, mut w) = (lo(4, 4), weights(&g, &mut Noise(7)));
    let mut r = device::<Context>(p0.clone(), &Settings::default()).unwrap();
    assert!(r.device() == "ax8860 AX8860P" && !r.can_sample_rows());
    r.launching(Launching {
        graphs: true,
        ..Default::default()
    });
    for lw in &p0.weights {
        let (t, f) = (&mut w[lw.weight as usize], lw.slot.form);
        if let Ok(v) = t.floats() {
            *t = Tensor::f32(t.shape.clone(), f.unpack_all(&f.pack(v)));
        }
        r.load(lw.weight, t.view()).unwrap();
    }
    let (mut store, mut plans) = (Store::default(), HashMap::from([((4, 4), p0)]));
    let (mut first, mut most, mut profiled) = (0u32, 0.0f64, 0usize);
    let a = [(4, 4, 0, 0), (4, 1, 0, 0), (4, 1, 0, 0), (4, 1, 1, 1)];
    for (s, n, q, pf) in a.into_iter().chain([(8, 1, 0, 0), (8, 1, 1, 0)]) {
        let p = plans.entry((s, n)).or_insert_with(|| lo(s, n)).clone();
        r.replan(&p).unwrap();
        let u = |f: fn(u32) -> u32| u32t((first..first + n as u32).map(f).collect());
        let inputs = [u(|i| (i * 7 + 3) % 64), u(|i| i / 3), u(|i| i % 3)];
        for (slot, t) in p.inputs.iter().zip(&inputs) {
            r.write(*slot, t.view()).unwrap();
        }
        r.profiling(pf == 1);
        let k = 0..p.steps.len();
        (if q == 1 { r.queue(k) } else { r.submit(k) }).unwrap();
        if pf == 1 {
            let pr = r.take_profile().expect("profile captured");
            profiled = pr.spent.values().map(|s| s.count as usize).sum();
            assert_eq!(profiled, p.steps.len());
            r.profiling(false);
        }
        let want = run_kept(&g, &w, &mut store, 0, &inputs).unwrap();
        let got_tok = r.read(p.outputs[0].slot).unwrap();
        let got_log = r.read(p.outputs[1].slot).unwrap().into_f32().unwrap();
        let (mut err, mut sig) = (0.0f64, 0.0f64);
        for (&x, &y) in got_log.iter().zip(want[1].floats().unwrap()) {
            err += f64::from(x - y).powi(2);
            sig += f64::from(y).powi(2);
        }
        most = most.max((err / sig).sqrt());
        let width = got_log.len() / n as usize;
        for (row, &ch) in got_tok.bytes().as_chunks::<4>().0.iter().enumerate() {
            let tok = u32::from_le_bytes(ch) as usize;
            assert_eq!(tok, argmax(&got_log[row * width..][..width]));
        }
        first += n as u32;
    }
    assert!(most < 3e-2 && profiled > 0, "rms={most}");
}
