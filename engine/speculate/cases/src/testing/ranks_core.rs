//! Two engines as ranks against one engine alone.

use tessera_engine::comm::{Sockets, Transport};
use tessera_engine::testing::{
    collect_ids, float_weights, host_settings, loopback_links, req, row, two_place,
};
use tessera_engine::{Batch, Engine, Fair, PleConfig, PleRowFormat, PleStore};
use tessera_graph::Graph;
use tessera_lower::{Recipe, Settings, kept};
use tessera_models::decoder::{Config, stepper};
use tessera_models::mla;
use tessera_models::shared::Swiglu;
use tessera_run::Profile;
use tessera_trace::Norm;

fn opened(
    graph: fn() -> Graph,
    links: Option<[Sockets; 2]>,
    recipe: &Recipe,
    context: usize,
    moe_tp: bool,
) -> Engine {
    let settings = Settings {
        profile: Some(1),
        ..host_settings()
    };
    let g = graph();
    let stored = float_weights(&g, 3);
    let mut engine = match links {
        Some([sums, control]) => {
            let control: Box<dyn Transport> = Box::new(control);
            let cfg = (recipe, &settings);
            Engine::open_ranked(g, context, cfg, two_place(moe_tp), sums, control).unwrap()
        }
        None => Engine::open(g, context, recipe, &settings).unwrap(),
    };
    engine.load(&stored).unwrap();
    engine
}

/// Owned-row prefill scatters and gathers rows.
fn assert_owned(lead: &Engine) {
    let kernels = lead.kernels();
    for k in ["reduce_scatter", "gather_rows"] {
        assert!(kernels.contains_key(k), "missing {k}: {kernels:?}");
    }
}

/// Runs `body` on a two-rank leader and matching single engine.
fn with_ranks(
    graph: fn() -> Graph,
    recipe: &Recipe,
    context: usize,
    moe_tp: bool,
    tune: impl Fn(&mut Engine) + Send + Clone + 'static,
    body: impl FnOnce(&mut Engine, &mut Engine),
) -> Engine {
    let [[s0, s1], [c0, c1]] = loopback_links();
    let theirs = recipe.clone();
    let tune_f = tune.clone();
    let follower = std::thread::spawn(move || {
        let mut e = opened(graph, Some([s1, c1]), &theirs, context, moe_tp);
        tune_f(&mut e);
        e.follow().unwrap();
    });
    let mut lead = opened(graph, Some([s0, c0]), recipe, context, moe_tp);
    tune(&mut lead);
    let mut alone = opened(graph, None, recipe, context, false);
    body(&mut lead, &mut alone);
    lead.dismiss().unwrap();
    follower.join().unwrap();
    lead
}

fn qwen3() -> Graph {
    stepper::<Norm, Swiglu>(&Config::qwen3_small())
}

fn glm53() -> Graph {
    mla::stepper::<mla::RotatedMoe>(&mla::Config::glm53_small())
}

fn wide_glm53_cfg() -> mla::Config {
    let mut c = mla::Config::glm53_small();
    c.stack.ffn = 512;
    c
}

fn wide_glm53() -> Graph {
    mla::stepper::<mla::RotatedMoe>(&wide_glm53_cfg())
}

fn wide_glm53_ple() -> Graph {
    mla::stepper_host_embed::<mla::RotatedMoe>(&wide_glm53_cfg())
}

const MODELS: [(fn() -> Graph, bool); 3] = [(qwen3, false), (glm53, false), (wide_glm53, true)];

/// Rank 0 leads, rank 1 follows on a thread.
fn agree(graph: fn() -> Graph, moe_tp: bool) {
    let lead = with_ranks(
        graph,
        &Recipe::default(),
        16,
        moe_tp,
        |_| {},
        |lead, alone| {
            for rows in [
                vec![row(1, 5, 0), row(1, 7, 1), row(0, 9, 0)],
                vec![row(0, 4, 1), row(1, 3, 2)],
            ] {
                assert_eq!(lead.step(&rows).unwrap(), alone.step(&rows).unwrap());
                assert_eq!(lead.last(&rows).unwrap(), alone.last(&rows).unwrap());
            }
            assert!(lead.kernels().contains_key("all_reduce"));
        },
    );
    let ranks = lead.ranks().unwrap();
    let reduced = |p: &Option<Profile>| {
        p.as_ref()
            .is_some_and(|p| p.spent.contains_key("all_reduce: wait"))
    };
    assert!(ranks.profiles.len() == 2 && ranks.profiles.iter().all(reduced));
}

pub fn ranks_match_one() {
    for (graph, moe_tp) in MODELS {
        agree(graph, moe_tp);
    }
}

/// Answers to a prompt, then two that continue it.
fn continued(engine: &mut Engine) -> Vec<Vec<u32>> {
    let mut batch = Batch::new(engine, Box::new(Fair));
    batch.reuse();
    batch.budget(1);
    let base: Vec<u32> = (0..20).map(|i| (i * 7 + 3) % 32).collect();
    let later = [
        [&base[..18], &[1, 2]].concat(),
        [&base[..17], &[5]].concat(),
    ];
    let mut answers = Vec::new();
    for round in [vec![base.clone()], later.to_vec()] {
        let taken: Vec<_> = round
            .into_iter()
            .map(|tokens| {
                let (tx, rx) = std::sync::mpsc::channel();
                batch.submit(req(&tokens, 3), Box::new(move |e| tx.send(e).is_ok()));
                rx
            })
            .collect();
        while batch.step().unwrap() {}
        answers.extend(
            taken
                .into_iter()
                .map(|r| collect_ids(&r.try_iter().collect::<Vec<_>>())),
        );
    }
    answers
}

pub fn ranks_share_pages() {
    let recipe = Recipe {
        kept: &kept::PAGED16,
        ..Recipe::default()
    };
    let graph = || stepper::<Norm, Swiglu>(&Config::toy(2, 64));
    with_ranks(
        graph,
        &recipe,
        64,
        false,
        |_| {},
        |lead, alone| {
            assert_eq!(continued(lead), continued(alone));
        },
    );
}

/// Runs two-rank prefill, split or owned, against one rank.
fn agree_mode(graph: fn() -> Graph, moe_tp: bool, split: bool) {
    let tune = move |e: &mut Engine| {
        if split {
            e.set_split_rows(4);
        } else {
            e.set_own_rows(4);
        }
    };
    with_ranks(
        graph,
        &Recipe::default(),
        16,
        moe_tp,
        tune,
        |lead, alone| {
            let first = vec![row(0, 5, 0), row(0, 7, 1), row(0, 9, 2), row(0, 2, 3)];
            let second = vec![row(1, 3, 0), row(1, 8, 1), row(0, 4, 4), row(0, 6, 5)];
            for rows in [&first, &second] {
                assert_eq!(lead.step(rows).unwrap(), alone.step(rows).unwrap());
                assert_eq!(lead.last(rows).unwrap(), alone.last(rows).unwrap());
            }
            let kernels = lead.kernels();
            if split {
                assert!(
                    kernels.get("slice_u32").copied().unwrap_or(0) >= 2,
                    "got: {kernels:?}"
                );
                assert!(kernels.contains_key("all_reduce"), "missing all_reduce");
                return;
            }
            assert_owned(lead);
            // Odd batches and 1-row decode use all_reduce.
            let odd: Vec<_> = (1..=5).map(|i| row(0, i, i + 5)).collect();
            assert_eq!(lead.step(&odd).unwrap(), alone.step(&odd).unwrap());
            let decode = [row(0, 1, 11)];
            assert_eq!(lead.step(&decode).unwrap(), alone.step(&decode).unwrap());
            assert!(lead.kernels().contains_key("all_reduce"));
        },
    );
}

pub fn split_batch_matches_one() {
    for (graph, moe_tp) in MODELS {
        agree_mode(graph, moe_tp, true);
    }
}

pub fn zigzag_matches_one() {
    let raw: Vec<u8> = (0..64 * 128)
        .flat_map(|i| (((i as f32) * 0.013).sin() * 0.25).to_le_bytes())
        .collect();
    let path = tessera_testkit::stage("zigzag-ple.f32", &raw);
    let ple = PleConfig::direct(path, 0, PleRowFormat::F32, 64, 128, 16);
    for (graph, host) in [(wide_glm53 as fn() -> _, None), (wide_glm53_ple, Some(ple))] {
        let cfg = host.clone();
        let tune = move |e: &mut Engine| {
            e.set_split_rows(8);
            e.set_own_rows(4);
            if let Some(c) = &cfg {
                e.set_ple(PleStore::open(c.clone()).unwrap());
            }
        };
        with_ranks(graph, &Recipe::default(), 16, true, tune, |lead, alone| {
            if let Some(c) = &host {
                alone.set_ple(PleStore::open(c.clone()).unwrap());
            }
            // 8 rows activate zigzag across both halves and ranks.
            let first: Vec<_> = (0..8).map(|i| row(0, (i * 3 + 1) % 32, i)).collect();
            lead.fill(&first).unwrap();
            alone.fill(&first).unwrap();
            // 13 rows pad to 16 and remap every pick.
            let next: Vec<_> = (0..13).map(|i| row(1, (i * 5 + 2) % 32, i)).collect();
            assert_eq!(lead.step(&next).unwrap(), alone.step(&next).unwrap());
            let decode = [row(0, 7, 8)];
            assert_eq!(lead.last(&decode).unwrap(), alone.last(&decode).unwrap());
        });
    }
}

pub fn own_rows_matches_one() {
    for (graph, moe_tp) in MODELS {
        agree_mode(graph, moe_tp, false);
    }
    let q4 = || {
        let mut c = tessera_models::qwen4_exp::Config::tiny();
        c.ple = None;
        tessera_models::qwen4_exp::stepper::<tessera_models::qwen4_exp::Moe>(&c)
    };
    let ergo = || {
        let mut c = tessera_models::ergo::Config::ergo_small();
        c.stack.ffn = 512;
        tessera_models::ergo::stepper(&c)
    };
    agree_mode(q4, false, false);
    agree_mode(ergo, true, false);
}

pub fn tapped_own_rows() {
    for multimodal in [false, true] {
        let mut c = mla::Config::glm53_small();
        (c.stack.taps, c.multimodal) = (vec![1, 2], multimodal);
        let g0 = tessera_graph::trim(&mla::stepper::<mla::RotatedMoe>(&c), 0).unwrap();
        let (parts, mode) = (tessera_graph::Parts::even(4), tessera_graph::MoeShard::Tp);
        let sh = tessera_graph::shard_mode(&g0, &parts, &|_, _, _, _| true, mode).unwrap();
        for g in [
            sh.graph.clone(),
            tessera_graph::split_batch(&sh.graph, 0).unwrap(),
        ] {
            tessera_graph::verify(&tessera_graph::own_rows(&g).unwrap()).unwrap();
            tessera_graph::verify(&tessera_graph::own_rows_attn(&g).unwrap()).unwrap();
        }
    }
    let graph = || {
        let mut c = mla::Config::glm53_small();
        c.stack.taps = vec![1, 2];
        mla::stepper::<mla::RotatedMoe>(&c)
    };
    with_ranks(
        graph,
        &Recipe::default(),
        16,
        true,
        |e| e.set_own_rows(4),
        |lead, alone| {
            let rows = [row(0, 5, 0), row(0, 7, 1), row(0, 9, 2), row(0, 2, 3)];
            let ((lt, lh), (at, ah)) = (
                lead.step_taps(&rows).unwrap(),
                alone.step_taps(&rows).unwrap(),
            );
            let max_diff = tessera_testkit::max_abs_diff(&lh, &ah);
            assert!(lt == at && max_diff < 1e-3, "tap max_diff={max_diff}");
            assert_owned(lead);
        },
    );
}
