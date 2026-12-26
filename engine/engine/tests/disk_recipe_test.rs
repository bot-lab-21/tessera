//! Disk KV prefix isolation, kept plans, bounded guards, unembed picks.

use tessera_engine::kv::{KvConfig, StoreStats};
use tessera_engine::testing::{open_engine, run_reuse, toy_decoder};
use tessera_engine::{Graph, Pick, Tensor};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Compute, Pins, Recipe, Settings, kept};
use tessera_rules as _;
use tessera_testkit::Scratch;

/// Ids, kept rows and store stats of one reusing run.
fn ssd_run(
    (g, w, prompt): (&Graph, &[Tensor], &[u32]),
    recipe: &Recipe,
    store: &KvConfig,
) -> (Vec<u32>, Option<usize>, StoreStats) {
    let cpu = Settings {
        backend: Pick::Cpu,
        ..Settings::default()
    };
    let mut e = open_engine(g, w, 64, recipe, &cpu);
    e.set_kv_store(store).unwrap();
    let (toks, kept) = run_reuse(&mut e, prompt, 3);
    (toks, kept, e.kv_store_stats().unwrap())
}

/// A paged recipe and an SSD store in scratch.
fn paged_ssd(name: &str, size: &str) -> (Recipe, KvConfig, Scratch) {
    let dir = Scratch::new(name);
    let spec = format!("ssd:{},size={size},persist=on,keep=all", dir.display());
    let recipe = Recipe {
        kept: &kept::PAGED16,
        ..Recipe::default()
    };
    (recipe, KvConfig::parse(&spec).unwrap(), dir)
}

#[test]
fn disk_recipe_isolation() {
    let (g, w) = toy_decoder(2, 64, 71);
    let (base, store, _dir) = paged_ssd("disk-recipe", "16M");
    let prompt: Vec<u32> = (0..35).map(|i| 1 + i % 7).collect();
    let bf16 = Recipe {
        compute: Compute::Bf16,
        ..base.clone()
    };
    let act = Recipe {
        pins: Pins {
            activations: BF16_FORM,
            ..base.pins.clone()
        },
        ..base.clone()
    };
    let mixed = |split: Vec<u32>| {
        let mut r = base.clone();
        std::sync::Arc::make_mut(&mut r.pins.mixed).insert("w0".into(), split);
        r
    };
    let scaled = |scale: f32| {
        let mut r = base.clone();
        std::sync::Arc::make_mut(&mut r.pins.input_scales).insert("w0".into(), scale);
        r
    };
    let (mixed_a, mixed_b) = (mixed(vec![2, 4]), mixed(vec![4, 2]));
    let (cal_a, cal_b) = (scaled(0.125), scaled(0.25));
    let case = (&g, w.as_slice(), prompt.as_slice());
    // A recipe hits the store from its second run.
    let runs = [&bf16, &base, &base, &bf16, &act, &mixed_a, &mixed_a];
    let mut first: Vec<(&Recipe, Vec<u32>)> = Vec::new();
    for recipe in runs.into_iter().chain([&mixed_b, &cal_a, &cal_b, &cal_a]) {
        let (toks, _, st) = ssd_run(case, recipe, &store);
        let seen = first.iter().position(|(r, _)| std::ptr::eq(*r, recipe));
        let hit = seen.is_some();
        assert_eq!((st.hits > 0, st.saves == 0), (hit, hit));
        match seen {
            Some(i) => assert_eq!(toks, first[i].1),
            None => first.push((recipe, toks)),
        }
    }
}

#[test]
fn stateful_kv_spill_restore() {
    use tessera_models::qwen4_exp::{Config as Q4, Moe, stepper as q4};
    use tessera_testkit::{Noise, weights};
    let mut cfg = Q4::tiny();
    cfg.ple = None;
    (cfg.stack.max_seqs, cfg.stack.max_context) = (1, 64);
    let g = q4::<Moe>(&cfg);
    let w = weights(&g, &mut Noise(7));
    let (recipe, store, _dir) = paged_ssd("stateful-kv-store", "32M");
    let prompt: Vec<u32> = (0..35).map(|i| 1 + i % 7).collect();
    let case = (&g, w.as_slice(), prompt.as_slice());
    let (toks_cold, kept_cold, st_cold) = ssd_run(case, &recipe, &store);
    assert!(st_cold.saves > 0 && st_cold.hits == 0 && kept_cold.is_none());
    let (toks_warm, kept_warm, st_warm) = ssd_run(case, &recipe, &store);
    assert!(st_warm.hits > 0 && st_warm.saves == 0);
    assert_eq!((kept_warm, toks_warm), (Some(32), toks_cold));
}

#[test]
fn split_kept_multi_step() {
    use std::collections::HashSet;
    use tessera_engine::drama3::{Config, tower_stepper, tts_stepper};
    use tessera_engine::shared::PlainExperts;
    use tessera_graph::DimName::{Context, Rows, Segments, Seqs};
    use tessera_lower::{Device, lower};
    let cfg = Config::small();
    let dev = Device::default();
    let sizes = [(Seqs, 2), (Rows, 1), (Context, 16), (Segments, 1)];
    // Single-step graph packs kept tensors into one arena.
    let single = lower(&tts_stepper::<PlainExperts>(&cfg), 0, &sizes, &dev).unwrap();
    let single_bufs: HashSet<u32> = single.kept.iter().map(|(_, s)| s.buffer).collect();
    assert!(single.kept.len() > 1);
    assert_eq!(single_bufs.len(), 1);
    // Multi-step graph gives each kept tensor its own buffer.
    let tower = tower_stepper(&cfg.tower, 2, 16);
    for entry in [0, 1] {
        let plan = lower(&tower, entry, &sizes, &dev).unwrap();
        let bufs: HashSet<u32> = plan.kept.iter().map(|(_, s)| s.buffer).collect();
        assert!(plan.kept.len() > 1);
        assert_eq!(bufs.len(), plan.kept.len());
        assert!(plan.kept.iter().all(|(_, s)| s.offset == 0));
    }
}

#[test]
fn bounded_rejects_int4() {
    use tessera_engine::form::INT4_FORM;
    use tessera_engine::testing::small_band;
    use tessera_engine::{Engine, Pick, Settings};
    let (g, _) = tessera_engine::testing::toy_decoder(1, 256, 5);
    let recipe = Recipe {
        pins: Pins::default().kept(INT4_FORM),
        ..Recipe::default()
    };
    let settings = Settings {
        backend: Pick::Cpu,
        ..Settings::default()
    };
    let cfg = small_band();
    let err = Engine::open_bounded(g, 256, &recipe, &settings, cfg)
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("float kept cache"), "{err}");
}

#[test]
fn mistral5_unembed_topk_lp() {
    use tessera_engine::testing::{host_settings, open_target};
    use tessera_engine_hooks::{Hooks, top1_lp};
    use tessera_interp::{Tensor, run};
    use tessera_models::mistral5::{Config, Moe, mtp_tap_layer, stepper};
    use tessera_testkit::{Noise, argmax, weights};

    let mut cfg = Config::mistral5_small();
    cfg.stack.ffn = 512;
    cfg.stack.taps = vec![mtp_tap_layer(&cfg)];
    let g = stepper::<Moe>(&cfg);
    let tws = weights(&g, &mut Noise(41));
    let mut engine = open_target(&g, &tws, cfg.stack.max_context as usize, &host_settings());
    assert_eq!(engine.draft_vocab_cap(), Some(cfg.stack.vocab as usize));
    let hid = cfg.stack.hidden as usize;
    let h_vals: Vec<f32> = (0..hid).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
    let full = run(&g, &tws, 1, &[Tensor::f32(vec![1, hid], h_vals.clone())]).unwrap();
    let full_logits = full[1].floats().unwrap();
    for limit in [32usize, 8] {
        let slice = &full_logits[..limit];
        let mut sorted = slice.to_vec();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let want_id = argmax(slice) as u32;
        let k = if limit >= 16 { 16 } else { limit };
        let want_lp = top1_lp(sorted.first().copied(), sorted[..k].iter().copied());
        let (ids_no, lp_no) = engine
            .pick_hidden_ext(None, Some(&h_vals), 1, Some(limit), false)
            .unwrap();
        assert_eq!(ids_no, [want_id], "limit={limit} no_lp");
        assert!(lp_no.is_none());
        let (ids_lp, lp) = engine
            .pick_hidden_ext(None, Some(&h_vals), 1, Some(limit), true)
            .unwrap();
        assert_eq!(ids_lp, [want_id], "limit={limit} with_lp");
        let got_lp = lp.unwrap()[0];
        assert!(
            (got_lp - want_lp).abs() < 1e-4,
            "limit={limit}: got={got_lp} want={want_lp}"
        );
    }
}
