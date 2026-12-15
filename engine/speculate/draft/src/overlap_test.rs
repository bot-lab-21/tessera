use crate::speculate_test::{loaded, spec};
use tessera_engine::Settings;
use tessera_engine_hooks::TapsIn;
use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs};
use tessera_graph::Role;
use tessera_interp::Tensor;
use tessera_lower::{Cache, Device, Wants};
use tessera_models::dflash;
use tessera_models::{decoder, shared::Swiglu};

#[test]
fn ctx_pre_matches_entry0() {
    let conv = dflash::ConvConfig {
        taps: 2,
        group_size: 4,
    };
    for (causal, cv) in [(true, None), (false, Some(conv))] {
        let mut cfg = dflash::Config::toy(&spec(24, 16, 4, false), 4, 0, 1, 32);
        (cfg.causal, cfg.conv, cfg.target_layers) = (causal, cv, vec![1, 2]);
        let g = dflash::stepper::<()>(&cfg);
        assert_eq!(g.entries.len(), 3);
        let parts = tessera_graph::Parts::even(4);
        assert!(tessera_models::dflash_shard::shard(&g, &parts, &|_, _, _, _| true).is_ok());
        let open = || {
            let mut d = loaded(&g, 32, 4, 77, &Settings::default());
            d.set_causal(causal);
            d
        };
        let (mut r, mut o) = (open(), open());
        let tw = r.tap_width();
        let wants = Wants::roles(&g, 0, &[Role::Tokens, Role::Logits]);
        let seed: Vec<f32> = (0..4 * tw)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
            .collect();
        let r0 = r.run_taps(0, 3, 4, 0, TapsIn::Host(&seed), wants).unwrap();
        let o0 = o.run_taps(0, 3, 4, 0, TapsIn::Host(&seed), wants).unwrap();
        assert_eq!(r.read_draft(&r0).unwrap(), o.read_draft(&o0).unwrap());
        let blk: Vec<f32> = (0..4 * tw)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.04)
            .collect();
        let r1 = r
            .run_taps(0, 7, 6, 4, TapsIn::Host(&blk[..2 * tw]), wants)
            .unwrap();
        let pre = [
            Some(Tensor::f32(vec![4, tw], blk)),
            Some(Tensor::u32(vec![4], vec![4, 5, 6, 7])),
            Some(Tensor::u32(vec![4], vec![0; 4])),
        ];
        o.core
            .exec_entry(2, &pre, &[], &o.ctx_pre_sizes(8), Wants::NONE, true)
            .unwrap();
        let o1 = o.run_cached_query(0, 7, 6, wants).unwrap();
        assert_eq!(r.read_draft(&r1).unwrap(), o.read_draft(&o1).unwrap());
        let (rl, ol) = (
            r.core.runner.read(r1[1]).unwrap(),
            o.core.runner.read(o1[1]).unwrap(),
        );
        let (rf, of) = (rl.floats().unwrap(), ol.floats().unwrap());
        assert_eq!(rf.len(), of.len());
        let diff = rf.iter().zip(of).fold(0.0f32, |acc, (&a, &b)| {
            assert!(a.is_finite() && b.is_finite(), "non-finite: {a} vs {b}");
            acc.max((a - b).abs())
        });
        assert!(diff < 1e-4, "causal={causal} logit diff={diff}");

        // Intermediate prefill ingestion uses Entry-2 and matches Entry-0 KV.
        let (mut pr, mut po) = (open(), open());
        let chunk: Vec<f32> = (0..6 * tw)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.04)
            .collect();
        pr.run_taps(0, 5, 6, 0, TapsIn::Host(&chunk), wants)
            .unwrap();
        po.ingest_prefill_taps(0, 5, 6, 0, TapsIn::Host(&chunk))
            .unwrap();
        assert_eq!(po.last_entry, 2);
        let pr1 = pr
            .run_taps(0, 9, 9, 6, TapsIn::Host(&seed[..3 * tw]), wants)
            .unwrap();
        let po1 = po
            .run_taps(0, 9, 9, 6, TapsIn::Host(&seed[..3 * tw]), wants)
            .unwrap();
        assert_eq!(pr.read_draft(&pr1).unwrap(), po.read_draft(&po1).unwrap());
    }

    let mut t_cfg = decoder::Config::toy(1, 32);
    (t_cfg.stack.layers, t_cfg.stack.taps) = (4, vec![1, 2]);
    let tg = decoder::stepper::<(), Swiglu>(&t_cfg);
    let tw = Wants::roles(&tg, 0, &[Role::Tokens, Role::Taps]);
    let ts = [
        (Seqs, 1),
        (Rows, 4),
        (Context, 32),
        (Segments, 1),
        (Picks, 4),
    ];
    let mut cache = Cache::default();
    let (tp, _) = cache
        .wanting(&tg, 0, tw, &ts, &[], &Device::default())
        .unwrap();
    let ti = tg.entries[0]
        .outputs
        .iter()
        .filter(|o| matches!(o.role, Role::Tokens | Role::Taps))
        .position(|o| o.role == Role::Taps)
        .unwrap();
    assert!(
        tessera_run::slice::tap_split(tp, tp.outputs[ti].slot)
            .is_some_and(|s| s < tp.forward().end)
    );
}
