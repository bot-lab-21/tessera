//! Integration tests for DFlash skip-drafting, tap alignment, and TP lockstep.

use tessera_engine::comm::{Sockets, Transport};
use tessera_engine::testing::{collect_ids, gen_ids, host_settings, open_target, req};
use tessera_engine::{Engine, Prefix};
use tessera_engine_hooks::Error;
use tessera_models::decoder::{Config, stepper};
use tessera_models::dflash;
use tessera_models::shared::Swiglu;
use tessera_speculate::{Drafter, Speculate};
use tessera_speculate_cases::testing::d2d::fast_skip_policy;
use tessera_speculate_cases::testing::tp_kv_grow::CollectiveKvHooks;
use tessera_speculate_cases::testing::{
    asks, dflash2_cfg, ids_of, open_dflash as open_dr, open_tp_pair, ranks, run_all, spec_events,
    target_spec, toy_dflash_pair, toy_tapped,
};
use tessera_speculate_flash::BatchDFlash;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;
#[test]
fn dflash_skip_resume() {
    let settings = host_settings();
    let mut t_cfg = Config::toy(1, 48);
    t_cfg.stack.taps = vec![1, 2];
    let t_graph = stepper::<Norm, Swiglu>(&t_cfg);
    let t_w = weights(&t_graph, &mut Noise(101));
    let s = &t_cfg.stack;
    let spec = target_spec(s.vocab, s.hidden, s.layers, t_cfg.tied);
    let mut win_cfg = dflash2_cfg(&spec, 48);
    win_cfg.sliding_window = Some(8);
    let long_p = [3u32, 9, 4, 11, 2, 7, 1, 5, 6, 8, 10, 3];
    let plain_g = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 1, 48));
    let (plain_w, win_g) = (
        weights(&plain_g, &mut Noise(103)),
        dflash::stepper::<Norm>(&win_cfg),
    );
    let win_w = weights(&win_g, &mut Noise(107));
    for (dg, dw, prompt, exact_rows) in [
        (&plain_g, &plain_w, &[3u32, 9, 4, 11][..], true),
        (&win_g, &win_w, &long_p[..], false),
    ] {
        let mut ref_t = open_target(&t_graph, &t_w, 48, &settings);
        let want = gen_ids(&mut ref_t, req(prompt, 24));
        let mut target = open_target(&t_graph, &t_w, 48, &settings);
        let mut dr = open_dr(dg, dw, 48, &settings);
        let sl = fast_skip_policy(3, true);
        let win = tessera_engine::SpecStats::metrics_window();
        let (got, _) = spec_events(|e| {
            Speculate::new(&mut target, &mut dr)
                .unwrap()
                .with_spec_len(sl)
                .generate(req(prompt, 24), e)
        });
        let m = win.finish();
        assert_eq!(collect_ids(&got), want);
        assert!(
            m["tessera:spec_skip_steps_total"] > 0
                && m["tessera:spec_draft_us_total"] > 0
                && m["tessera:spec_verify_us_total"] > 0,
            "{m:?}"
        );
        assert!((2..=11).contains(&dr.launches()), "{}", dr.launches());
        if exact_rows {
            let (tap_rows, max_end) = dr.tap_stats();
            assert!(tap_rows == max_end as u64 && max_end > prompt.len() + 4);
        }
    }
    let guided = || {
        let mut r = req(&[3u32, 9, 4, 11], 20);
        r.guide = Some(Box::new(Prefix(vec![1; 10])));
        r
    };
    let want_g = gen_ids(&mut open_target(&t_graph, &t_w, 48, &settings), guided());
    let (mut target, mut dr) = (
        open_target(&t_graph, &t_w, 48, &settings),
        open_dr(&plain_g, &plain_w, 48, &settings),
    );
    let sl = fast_skip_policy(3, true);
    let (got_g, _) = spec_events(|e| {
        Speculate::new(&mut target, &mut dr)
            .unwrap()
            .with_spec_len(sl)
            .generate(guided(), e)
    });
    assert_eq!(collect_ids(&got_g), want_g);
}

#[test]
fn dflash_batch_skip() {
    let settings = host_settings();
    let (t_graph, d_graph) = toy_dflash_pair(2, 48);
    let spec2 = toy_tapped(2, 48).1;
    let (t_w, d_w) = (
        weights(&t_graph, &mut Noise(109)),
        weights(&d_graph, &mut Noise(113)),
    );
    let prompts: [(&[u32], usize); 2] = [(&[2, 6, 1, 4], 20), (&[7, 3, 5], 20)];
    let mut base = open_target(&t_graph, &t_w, 48, &settings);
    let wants: Vec<Vec<u32>> = prompts
        .iter()
        .map(|&(p, m)| gen_ids(&mut base, req(p, m)))
        .collect();
    let run_checked = |batch: &mut BatchDFlash<'_>, ps: &[(&[u32], usize)], ws: &[Vec<u32>]| {
        assert_eq!(ids_of(&run_all(batch, asks(ps))), ws);
    };
    let mut base_c2 = 0u64;
    for (count, d_ctx) in [(1usize, 48usize), (2, 48), (1, 16)] {
        let d_g = dflash::stepper::<Norm>(&dflash::Config::toy(&spec2, 4, 0, 2, d_ctx as u64));
        let d_w_cur = if d_ctx == 48 {
            d_w.clone()
        } else {
            weights(&d_g, &mut Noise(113))
        };
        let run_one = |allow_zero: bool| {
            let mut te = open_target(&t_graph, &t_w, 48, &settings);
            let mut dr = open_dr(&d_g, &d_w_cur, d_ctx, &settings);
            let mut batch = BatchDFlash::new(&mut te, &mut dr)
                .unwrap()
                .with_spec_len(fast_skip_policy(3, allow_zero))
                .with_prefill_chunk(3);
            let win = tessera_engine::SpecStats::metrics_window();
            run_checked(&mut batch, &prompts[..count], &wants[..count]);
            let m = win.finish();
            assert!(
                m["tessera:spec_draft_us_total"] > 0 && m["tessera:spec_verify_us_total"] > 0,
                "{m:?}"
            );
            if allow_zero {
                assert!(m["tessera:spec_skip_steps_total"] > 0, "{m:?}");
            }
            dr.launches()
        };
        let (skip_n, base_n) = (run_one(true), run_one(false));
        if count == 2 {
            base_c2 = base_n;
        }
        let margin = if count == 1 { 4 } else { 2 };
        assert!(
            skip_n + margin <= base_n,
            "C={count} ctx={d_ctx}: {skip_n} vs {base_n}"
        );
    }
    let tp_run = |batched: bool| {
        let links = |s: Sockets, c: Sockets| (Box::new(s) as Box<dyn Transport>, c);
        let open = |_, s, c| open_tp_pair((&t_graph, 109), (&d_graph, 113), &settings, links(s, c));
        let follow = |(te, dr): &mut (Engine, Drafter)| {
            if batched {
                let policy = fast_skip_policy(3, true);
                BatchDFlash::new(te, dr)
                    .unwrap()
                    .with_spec_len(policy)
                    .follow()
            } else {
                Speculate::new(te, dr).unwrap().follow()
            }
        };
        let lead = |(te, dr): &mut (Engine, Drafter)| {
            if batched {
                let mut batch = BatchDFlash::new(te, dr)
                    .unwrap()
                    .with_spec_len(fast_skip_policy(3, true));
                run_checked(&mut batch, &prompts, &wants);
                let n = dr.launches();
                assert!(n + 2 <= base_c2, "TP: {n} vs {base_c2}");
            } else {
                let mut spec = Speculate::new(te, dr)
                    .unwrap()
                    .with_spec_len(fast_skip_policy(3, true));
                for ((p, m), want) in prompts.iter().zip(&wants) {
                    let (got, _) = spec_events(|e| spec.generate(req(p, *m), e));
                    assert_eq!(&collect_ids(&got), want);
                }
            }
            te.dismiss().unwrap();
        };
        ranks(open, lead, follow).1.unwrap();
    };
    tp_run(true);
    tp_run(false);
}

/// One `#[test]` per shared check in `tessera_speculate_cases::testing`.
macro_rules! check_tests {
    ($($name:ident => $($check:ident)::+;)*) => {$(
        #[test]
        fn $name() {
            tessera_speculate_cases::testing::$($check)::+();
        }
    )*};
}

check_tests! {
    dflash_gumbel_coupled => run_gumbel_checks;
    dflash_staged_d2d_parity => d2d::dflash_staged_d2d_parity;
    dflash_online_ttt => run_ttt_checks;
    dflash_beam_tree => run_beam_checks;
    spec_len_dual => run_spec_len_checks;
    host_embed_tp_dual => ple::host_embed_tp_dual;
    host_embed_gpu_variants => ple::host_embed_gpu_variants;
    dflash_suffix_stitch => run_suffix_checks;
    mla_kfly_tree_parity => run_tree_checks;
    glm53f_tree_verify => run_glm53f_tree;
    mistral5_tree_verify => run_mistral5_tree;
    bailing_tree_verify => run_bailing_tree;
    bailing_tree_reuse => tree_reuse::bailing_tree_reuse;
    ring_store_restore => tree_reuse::ring_store_restore;
    ring_store_fork => tree_reuse::ring_store_fork;
    ring_store_ranks => tree_reuse::ring_store_ranks;
    mla_tree_shards => mla_tree_shards;
    mla_tree_parity => mla_tree_parity;
    stateful_tree_verify => stateful_tree_verify;
    ple_mtp_reuses => mtp_reuse::ple_mtp_reuses;
    short_mtp_keeps => mtp_reuse::short_mtp_keeps;
    mixed_mtp_keeps => mtp_reuse::mixed_mtp_keeps;
    paged_mismatch_err => mtp_reuse::paged_mismatch_err;
}

/// `BatchDFlash` grows paged KV mid-decode and on follower admit.
#[test]
fn dflash_grows_kv_pool() {
    use tessera_engine::testing::open_engine;
    use tessera_engine::{Recipe, Sampling, Settings};
    use tessera_speculate::SlotDraft;
    use tessera_speculate_cases::testing::{open_drafter, run_each};

    let (t_graph, d_graph) = toy_dflash_pair(2, 64);
    let (tw, dw) = (
        weights(&t_graph, &mut Noise(197)),
        weights(&d_graph, &mut Noise(199)),
    );
    let settings = Settings::default();
    let p_edge: Vec<u32> = (0..14).map(|i| (i % 7) + 1).collect();
    let p_long: Vec<u32> = (0..22).map(|i| ((i * 3) % 7) + 1).collect();
    let mut base = open_engine(&t_graph, &tw, 64, &Recipe::default(), &settings);
    let want_edge = gen_ids(&mut base, req(&p_edge, 10));
    let want_long = gen_ids(&mut base, req(&p_long, 8));

    let mut recipe = Recipe {
        kept: &tessera_lower::kept::PAGED16,
        ..Recipe::default()
    };
    recipe.shape.parse("kv:keep_percent=100").unwrap();
    let mut te = open_engine(&t_graph, &tw, 64, &recipe, &settings);
    let mut dr = open_drafter(&d_graph, &dw, 64, 4, 0, &settings);
    let mut hooks = CollectiveKvHooks::new(&mut te, 1, None);
    let knob = hooks.knobs();
    {
        let mut batch = BatchDFlash::new(&mut hooks, &mut dr)
            .unwrap()
            .with_knobs(knob);
        let mut sampled_edge = req(&p_edge, 10);
        sampled_edge.sampling = Sampling {
            temperature: 0.9,
            top_k: 1,
            seed: Some(7),
            ..Default::default()
        };
        let got = ids_of(&run_each(
            &mut batch,
            vec![req(&p_edge, 10), sampled_edge, req(&p_long, 8)],
        ));
        assert_eq!(got, vec![want_edge.clone(), want_edge, want_long]);
    }
    // Grows past 1 page on decode, shrinks when idle.
    assert!(hooks.resizes.iter().any(|&p| p >= 2), "{:?}", hooks.resizes);
    assert_eq!(
        hooks.resizes.last().copied(),
        Some(1),
        "{:?}",
        hooks.resizes
    );

    // Follower rank grows when admitting prompts past initial pool.
    let mut te_l = open_engine(&t_graph, &tw, 64, &recipe, &settings);
    let mut dr_l = open_drafter(&d_graph, &dw, 64, 4, 0, &settings);
    let mut te_f = open_engine(&t_graph, &tw, 64, &recipe, &settings);
    let mut dr_f = open_drafter(&d_graph, &dw, 64, 4, 0, &settings);
    let mut hooks_l = CollectiveKvHooks::new(&mut te_l, 1, None);
    let mut hooks_f = CollectiveKvHooks::new(&mut te_f, 1, None);
    {
        let mut lead = BatchDFlash::new(&mut hooks_l, &mut dr_l).unwrap();
        let mut follower = BatchDFlash::new(&mut hooks_f, &mut dr_f).unwrap();
        lead.submit(req(&p_long, 4), Box::new(|_| true));
        let admitted = SlotDraft::admit_local(&mut lead, false).unwrap();
        assert_eq!(admitted.len(), 1);
        SlotDraft::admit(&mut follower, admitted, true).unwrap();
    }
    assert!(
        hooks_l.resizes.iter().any(|&p| p >= 2),
        "{:?}",
        hooks_l.resizes
    );
    assert!(
        hooks_f.resizes.iter().any(|&p| p >= 2),
        "{:?}",
        hooks_f.resizes
    );
}

/// 2-rank batch on ungated hooks, follower capped at `$cap` pages.
macro_rules! resize_run {
    ($open:expr, |$h:ident, $dr:ident| $new:expr, $cap:expr, |$b:ident| $lead:expr) => {
        kv_ranks(
            $open,
            (1, false),
            |$h, $dr| {
                let knob = $h.knobs();
                let $b = &mut $new.with_knobs(knob);
                $lead
            },
            |$h, $dr| {
                if let Some(cap) = $cap {
                    $h.max_pages = cap;
                }
                $new.follow()
            },
        )
    };
}

/// Checks grow, idle shrink, and 1-page cap rejection.
macro_rules! resize_case {
    ($open:expr, |$h:ident, $dr:ident| $new:expr, $asks:expr, $want:expr, $prompts:expr) => {{
        let ((got, l_rs), (f_res, f_rs)) = resize_run!($open, |$h, $dr| $new, None::<usize>, |b| {
            ids_of(&run_each(b, $asks))
        });
        assert!(f_res.is_ok() && got == $want);
        grew(&l_rs, 2);
        grew(&f_rs, 2);
        for p in $prompts {
            let ((err_l, l_rs), (err_f, f_rs)) = resize_run!($open, |$h, $dr| $new, Some(1), |b| {
                b.lockstep(Some(req(p, 8)))
            });
            assert!(no_room(&err_l) && no_room(&err_f));
            assert!(l_rs.last().is_none_or(|&n| n == 1) && f_rs.last().is_none_or(|&n| n == 1));
        }
    }};
}

fn no_room(e: &Result<(), Error>) -> bool {
    matches!(e, Err(Error::Kept(tessera_engine::kv::Error::NoRoom(_))))
}

/// 2-rank paged `BatchDFlash` and `BatchMtp` sync grow and shrink.
#[test]
fn tp_spec_kv_resize() {
    use tessera_engine::{Recipe, Settings};
    use tessera_speculate::BatchMtp;
    use tessera_speculate_cases::testing::tp_kv_grow::{
        dflash_pair, dflash_rank, greedy, grew, kv_ranks, mtp_pair, mtp_rank, paged_recipe, ramp,
    };
    use tessera_speculate_cases::testing::{Lockstep, run_each};

    let (recipe, dense, settings) = (paged_recipe(), Recipe::default(), host_settings());
    let (p_edge, p_long) = (ramp(14, 1), ramp(22, 3));
    let prompts = [&p_long[..], &p_edge[..]];
    // Ranked paged BatchDFlash: grow, idle shrink, and cap rejection.
    let (tg, dg) = dflash_pair();
    let asks = || vec![req(&p_edge, 8), req(&p_long, 6)];
    let want = greedy(&tg, 197, &Settings::default(), asks());
    let opts = (&recipe, &dense, &settings);
    let open = |_, s, c| dflash_rank((&tg, &dg), (197, Some(199)), opts, (s, c));
    resize_case!(
        open,
        |h, dr| BatchDFlash::new(h, dr).unwrap(),
        asks(),
        want,
        prompts
    );
    // Ranked paged BatchMtp: grow, idle shrink, and cap rejection.
    let (tg, dg) = mtp_pair();
    let asks = || vec![req(&p_long, 6), req(&p_edge, 6)];
    let want = greedy(&tg, 211, &Settings::default(), asks());
    let open = |_, s, c| {
        let (te, mut dr) = mtp_rank((&tg, &dg), (211, 223), (&recipe, &settings), (s, c));
        dr.lanes_mut().unwrap().set_pool(1);
        (te, dr)
    };
    resize_case!(
        open,
        |h, dr| BatchMtp::new(h, dr, 2).unwrap(),
        asks(),
        want,
        prompts
    );
}

#[derive(Default)]
struct FillCounts {
    fills: usize,
    plain_fills: usize,
    taps_only: usize,
    logits_no_taps: usize,
    logits_with_taps: usize,
}

struct FillSpy<'a> {
    inner: &'a mut Engine,
    counts: FillCounts,
}

impl<'a> FillSpy<'a> {
    fn new(inner: &'a mut Engine) -> Self {
        Self {
            inner,
            counts: FillCounts::default(),
        }
    }
}

impl tessera_engine_hooks::Hooks for FillSpy<'_> {
    tessera_speculate_cases::fwd_hooks_common!(@spy);
    fn fill_local(&mut self, r: &[tessera_engine::Row]) -> Result<(), tessera_engine::Error> {
        self.counts.fills += 1;
        tessera_engine_hooks::Hooks::fill_local(self.inner, r)
    }
    fn fill_no_taps_local(
        &mut self,
        r: &[tessera_engine::Row],
    ) -> Result<(), tessera_engine::Error> {
        self.counts.plain_fills += 1;
        tessera_engine_hooks::Hooks::fill_no_taps_local(self.inner, r)
    }
    fn step_taps_only(
        &mut self,
        r: &[tessera_engine::Row],
    ) -> Result<tessera_engine_hooks::TapsBuf, tessera_engine::Error> {
        self.counts.taps_only += 1;
        tessera_engine_hooks::Hooks::step_taps_only(self.inner, r)
    }
    fn logits_local(
        &mut self,
        r: &[tessera_engine::Row],
        p: &[u32],
        t: bool,
        k: bool,
    ) -> Result<(Vec<f32>, usize, Option<tessera_engine_hooks::TapsBuf>), tessera_engine::Error>
    {
        if t {
            self.counts.logits_with_taps += 1;
        } else {
            self.counts.logits_no_taps += 1;
        }
        tessera_engine_hooks::Hooks::logits_local(self.inner, r, p, t, k)
    }
}

#[test]
fn prewindow_plain_fill() {
    use tessera_engine::testing::gen_events;
    use tessera_engine::{Event, Request};
    use tessera_speculate_cases::testing::{kept_count, open_drafter, run_each};
    let settings = host_settings();
    let (cfg, spec) = toy_tapped(2, 48);
    let t_graph = stepper::<Norm, Swiglu>(&cfg);
    let mut win_cfg = dflash::Config::toy(&spec, 4, 0, 2, 48);
    win_cfg.sliding_window = Some(6);
    let d_graph = dflash::stepper::<Norm>(&win_cfg);
    let (tw, dw) = (
        weights(&t_graph, &mut Noise(179)),
        weights(&d_graph, &mut Noise(181)),
    );
    let open_t = || open_target(&t_graph, &tw, 48, &settings);
    let open_d = || open_dr(&d_graph, &dw, 48, &settings);
    let solo_ids = |p: &[u32], m: usize| {
        let (mut t, mut d) = (open_t(), open_d());
        let (evs, _) = spec_events(|e| {
            Speculate::new(&mut t, &mut d)
                .unwrap()
                .with_prefill_chunk(3)
                .generate(req(p, m), e)
        });
        collect_ids(&evs)
    };
    let p1: Vec<u32> = (0..22).map(|i| (i % 7) + 1).collect();
    let p_short = [3u32, 5, 2];
    let mut p3 = p1.clone();
    p3.extend_from_slice(&[5, 2, 4, 1, 6, 3, 2, 7, 1, 4, 2, 5, 3, 6]);
    let (want_p1, want_short, want_p3) =
        (solo_ids(&p1, 8), solo_ids(&p_short, 6), solo_ids(&p3, 6));

    // 1. Windowed BatchDFlash skips pre-window taps via fill_no_taps_local.
    let (mut te, mut dr) = (open_t(), open_d());
    let mut spy = FillSpy::new(&mut te);
    {
        let mut b = BatchDFlash::new(&mut spy, &mut dr)
            .unwrap()
            .with_prefill_chunk(3);
        assert_eq!(ids_of(&run_all(&mut b, asks(&[(&p1, 8)])))[0], want_p1);
    }
    assert_eq!(
        (
            spy.counts.plain_fills,
            spy.counts.fills,
            spy.counts.taps_only
        ),
        (5, 0, 2)
    );
    let batch_stats = dr.tap_stats();

    // 2. Single-chunk prompt finishes in one launch.
    let (mut te_s, mut dr_s) = (open_t(), open_d());
    let mut spy_s = FillSpy::new(&mut te_s);
    {
        let mut b = BatchDFlash::new(&mut spy_s, &mut dr_s)
            .unwrap()
            .with_prefill_chunk(3);
        assert_eq!(
            ids_of(&run_all(&mut b, asks(&[(&p_short, 6)]))),
            [want_short]
        );
    }
    assert_eq!(
        (
            spy_s.counts.plain_fills,
            spy_s.counts.fills,
            spy_s.counts.taps_only
        ),
        (0, 0, 0)
    );

    // 3. Prefix-cache resume skips pre-window taps via fill_no_taps_local.
    let (mut te_r, mut dr_r) = (open_t(), open_d());
    let mut spy_r = FillSpy::new(&mut te_r);
    let (got_r, kept_r) = {
        let mut b = BatchDFlash::new(&mut spy_r, &mut dr_r)
            .unwrap()
            .with_prefill_chunk(3);
        b.reuse();
        let evs = run_each(&mut b, asks(&[(&p1, 6), (&p3, 6)]));
        (ids_of(&evs), kept_count(&evs[1]))
    };
    assert_eq!(kept_r, 22);
    assert_eq!(got_r[1], want_p3);
    assert_eq!(
        (
            spy_r.counts.plain_fills,
            spy_r.counts.fills,
            spy_r.counts.taps_only
        ),
        (7, 0, 4)
    );

    // 4. Solo windowed Speculate matches taps via fill_no_taps_local.
    let (mut te_solo, mut dr_solo) = (open_t(), open_d());
    let mut spy_solo = FillSpy::new(&mut te_solo);
    let (solo_evs, _) = spec_events(|e| {
        Speculate::new(&mut spy_solo, &mut dr_solo)
            .unwrap()
            .with_prefill_chunk(3)
            .generate(req(&p1, 8), e)
    });
    assert_eq!(collect_ids(&solo_evs), want_p1);
    assert_eq!(dr_solo.tap_stats(), batch_stats);
    assert_eq!(
        (
            spy_solo.counts.plain_fills,
            spy_solo.counts.fills,
            spy_solo.counts.taps_only
        ),
        (5, 0, 2)
    );

    // 5. Windowed BatchDFlash prompt_logprobs gates taps via RoundHost::need_taps.
    let lp_req = || Request {
        prompt_logprobs: Some(1),
        ..req(&p1, 6)
    };
    let want_lp = gen_events(&mut open_t(), lp_req());
    let (solo_lp, _) = spec_events(|e| {
        let (mut t, mut d) = (open_t(), open_d());
        Speculate::new(&mut t, &mut d)
            .unwrap()
            .with_prefill_chunk(3)
            .generate(lp_req(), e)
    });
    let lp_scores = |evs: &[Event]| -> Vec<(u32, f32)> {
        evs.iter()
            .filter_map(|e| match e {
                Event::PromptLogprobs(v) => Some(v),
                _ => None,
            })
            .flatten()
            .map(|lp| (lp.token, lp.logprob))
            .collect()
    };
    let (mut te_lp, mut dr_lp) = (open_t(), open_d());
    let mut spy_lp = FillSpy::new(&mut te_lp);
    let got_lp = {
        let mut b = BatchDFlash::new(&mut spy_lp, &mut dr_lp)
            .unwrap()
            .with_prefill_chunk(3);
        run_all(&mut b, vec![lp_req()]).pop().unwrap()
    };
    assert_eq!(collect_ids(&got_lp), collect_ids(&want_lp));
    let (got_s, want_s, solo_s) = (lp_scores(&got_lp), lp_scores(&want_lp), lp_scores(&solo_lp));
    assert_eq!(got_s.len(), want_s.len());
    for ((gt, gl), (wt, wl)) in got_s.iter().zip(&want_s) {
        assert_eq!(gt, wt);
        assert!((gl - wl).abs() < 1e-5, "{gl} vs {wl}");
    }
    assert_eq!(
        got_s
            .iter()
            .map(|(t, l)| (*t, l.to_bits()))
            .collect::<Vec<_>>(),
        solo_s
            .iter()
            .map(|(t, l)| (*t, l.to_bits()))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        (spy_lp.counts.logits_no_taps, spy_lp.counts.logits_with_taps),
        (5, 3)
    );

    // 6. Non-windowed drafter remains on fill_local to preserve plan-sharing.
    let plain_dg = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 2, 16));
    let mut te_nw = open_target(&t_graph, &weights(&t_graph, &mut Noise(191)), 48, &settings);
    let mut dr_nw = open_drafter(
        &plain_dg,
        &weights(&plain_dg, &mut Noise(193)),
        16,
        4,
        0,
        &settings,
    );
    let mut spy_nw = FillSpy::new(&mut te_nw);
    {
        let mut b = BatchDFlash::new(&mut spy_nw, &mut dr_nw)
            .unwrap()
            .with_prefill_chunk(3);
        let _ = run_all(&mut b, asks(&[(&p1, 6)]));
    }
    assert!(spy_nw.counts.fills > 0 && spy_nw.counts.plain_fills == 0);
}

#[test]
fn headroom_grows_kv() {
    use std::sync::mpsc;
    use tessera_engine::Settings;
    use tessera_engine::testing::{float_weights, open_engine};
    use tessera_engine_hooks::Kept;
    use tessera_speculate::{BatchMtp, MtpDrafter};
    use tessera_speculate_cases::testing::open_drafter;
    use tessera_speculate_cases::testing::tp_kv_grow::{
        dflash_pair, greedy, mtp_pair, paged_recipe, ramp,
    };

    // Prompts near context still request full headroom without clamping.
    let mut full = Kept::paged(4, 131_072, 512, 64);
    let s0 = full.admit(&vec![1u32; 15_479], 0).unwrap().0;
    full.grow(s0, 15_479).unwrap();
    assert_eq!(
        (
            full.admit_hard_grow(15_482),
            full.admit_grow_pages(15_482, 15_482, 2048),
            full.admit_grow_pages(15_482, 0, 2048),
        ),
        (None, Some(516), None)
    );
    let mut near = Kept::paged(4, 1024, 24, 64);
    let n0 = near.admit(&vec![3u32; 512], 0).unwrap().0;
    near.grow(n0, 512).unwrap();
    assert_eq!(near.admit_hard_grow(960), None);
    assert_eq!(near.admit_grow_pages(960, 960, 256), Some(27));

    let (recipe, settings) = (paged_recipe(), Settings::default());
    let (p0, p1) = (ramp(14, 1), ramp(14, 3));
    let asks = || vec![req(&p0, 10), req(&p1, 10)];

    // BatchDFlash grows a 2-page pool to seat both concurrently.
    let (tg, dg) = dflash_pair();
    let (tw, dw) = (weights(&tg, &mut Noise(197)), weights(&dg, &mut Noise(199)));
    let want_df = greedy(&tg, 197, &settings, asks());
    let mut te = open_engine(&tg, &tw, 64, &recipe, &settings);
    let mut dr = open_drafter(&dg, &dw, 64, 4, 0, &settings);
    let mut hooks = CollectiveKvHooks::new(&mut te, 2, None);
    let mut max_live = 0usize;
    let rxs = {
        let mut b = BatchDFlash::new(&mut hooks, &mut dr)
            .unwrap()
            .with_knobs(|k, n| (k == "spec" && n == "headroom_rows").then_some(16));
        let mut rxs = Vec::new();
        for r in asks() {
            let (tx, rx) = mpsc::channel();
            b.submit(r, Box::new(move |e| tx.send(e).is_ok()));
            rxs.push(rx);
        }
        while b.step().unwrap() {
            max_live = max_live.max(b.active.len() + b.prefilling.len());
        }
        rxs
    };
    let got_df: Vec<_> = rxs
        .into_iter()
        .map(|rx| collect_ids(&rx.try_iter().collect::<Vec<_>>()))
        .collect();
    assert_eq!(got_df, want_df);
    assert_eq!(max_live, 2, "BatchDFlash serialized under headroom");
    assert!(hooks.resizes.iter().any(|&p| p >= 3), "{:?}", hooks.resizes);

    // BatchMtp grows a 2-page pool to seat both concurrently.
    let (tg, mg) = mtp_pair();
    let (tw, mw) = (weights(&tg, &mut Noise(211)), float_weights(&mg, 223));
    let want_mtp = greedy(&tg, 211, &settings, asks());
    let mut te = open_engine(&tg, &tw, 64, &recipe, &settings);
    let mut mtp = MtpDrafter::open(mg, 64, &recipe, &settings).unwrap();
    mtp.load(&mw).unwrap();
    mtp.lanes_mut().unwrap().set_pool(2);
    let mut hooks = CollectiveKvHooks::new(&mut te, 2, None);
    let mut max_live = 0usize;
    let rxs = {
        let mut b = BatchMtp::new(&mut hooks, &mut mtp, 2)
            .unwrap()
            .with_admit_headroom(16);
        let mut rxs = Vec::new();
        for r in asks() {
            let (tx, rx) = mpsc::channel();
            b.submit(r, Box::new(move |e| tx.send(e).is_ok()));
            rxs.push(rx);
        }
        while b.step().unwrap() {
            max_live = max_live.max(b.active.len() + b.prefilling.len());
        }
        rxs
    };
    let got_mtp: Vec<_> = rxs
        .into_iter()
        .map(|rx| collect_ids(&rx.try_iter().collect::<Vec<_>>()))
        .collect();
    assert_eq!(got_mtp, want_mtp);
    assert_eq!(max_live, 2, "BatchMtp serialized under headroom");
    assert!(hooks.resizes.iter().any(|&p| p >= 3), "{:?}", hooks.resizes);
}
