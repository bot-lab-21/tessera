//! Unit tests for tree-mask verify `on_taps` overlap.

use crate::testing::{float_weights, row};
use crate::{Engine, Hooks, Recipe};
use tessera_engine_hooks::{Pick, VerifyOut};
use tessera_models::mla;

#[test]
fn tree_taps_cb() {
    let mut cfg = mla::Config::glm53_small();
    (
        cfg.stack.max_seqs,
        cfg.stack.max_context,
        cfg.stack.taps,
        cfg.tree_verify,
    ) = (1, 32, vec![2], true);
    let g = mla::stepper::<mla::RotatedMoe>(&cfg);
    let w = float_weights(&g, 19);
    let pre = [row(0, 1, 0), row(0, 2, 1)];
    let tr = [row(0, 3, 2), row(0, 4, 3), row(0, 5, 4), row(0, 6, 5)];
    let rp = [2u32, 3, 4, 3];
    let meta = [2u32, 1, 0, 2, 3, 0, 2, 7, 0, 2, 9, 0];
    for set in tessera_run_device::testing::runs() {
        for pick in [Pick::Top, Pick::Host] {
            let mut a = Engine::open(g.clone(), 32, &Recipe::default(), &set).unwrap();
            let mut b = Engine::open(g.clone(), 32, &Recipe::default(), &set).unwrap();
            a.load(&w).unwrap();
            b.load(&w).unwrap();
            a.fill_local(&pre).unwrap();
            b.fill_local(&pre).unwrap();
            let picks = [pick; 4];
            let (oa, ta) = Hooks::step_tree_verify(&mut a, &tr, &rp, &meta, &picks).unwrap();
            let mut hit = None;
            let mut cb = |addr: u64, elem: usize| {
                hit = Some((addr, elem));
                Ok(())
            };
            let (ob, tb) =
                Hooks::tree_verify_on_taps(&mut b, &tr, &rp, &meta, &picks, Some(&mut cb)).unwrap();
            let tw = a.taps.unwrap();
            let ha = ta.into_host(a.runner.as_ref(), tw).unwrap();
            let hb = tb.into_host(b.runner.as_ref(), tw).unwrap();
            assert_eq!(ha, hb);
            match (oa, ob) {
                (VerifyOut::Ids(x), VerifyOut::Ids(y)) => assert_eq!(x, y),
                (VerifyOut::Logits(x, vx), VerifyOut::Logits(y, vy)) => {
                    assert_eq!(vx, vy);
                    assert_eq!(x, y);
                }
                _ => panic!("mismatched verify output"),
            }
            if b.runner.supports_overlap() {
                let (addr, elem) = hit.expect("on_taps should fire on overlap runner");
                assert!(addr != 0 && (elem == 2 || elem == 4));
            }
        }
    }
}

#[test]
fn matmul_form_probe() {
    use tessera_gpukit::platform::{Asked, Platform};
    use tessera_lower::form::named;
    use tessera_lower::{Device, Limits};
    let cpu = Device::default();
    let mut lim = Limits::assumed();
    (lim.lanes, lim.group_threads) = (16, 1);
    let npu = Device::default().on(Platform::new(Asked {
        backend: "ax8860",
        arch: "neutron-v7".into(),
        name: "maix2027".into(),
        driver: String::new(),
        limits: lim,
        units: 4,
        bandwidth: 215e9,
        integrated: true,
        memory: 120 << 30,
    }));
    for f in ["bf16", "mxfp8", "nvfp4", "fp8_g128"] {
        assert!(crate::owned::lowers_matmul_form_on(&cpu, named(f).unwrap()));
    }
    for (f, want) in [
        ("bf16", true),
        ("nvfp4p", true),
        ("mxfp8p", true),
        ("nvfp4", false),
        ("mxfp8", false),
        ("fp8_g128", false),
    ] {
        assert_eq!(
            crate::owned::lowers_matmul_form_on(&npu, named(f).unwrap()),
            want
        );
    }
}
