//! Multi-slot DFlash batching, prefix reuse, and sampling tests.

use super::*;
use tessera_speculate_flash::BatchDFlash;

#[test]
fn dflash_sampling_seeded() {
    let toy = Toy::new(toy_pair(2, 24, None), 24, (113, 127));
    let prompt = [2u32, 5, 1, 4, 3];
    let greedy = toy.solo(&[(&prompt, 8)]).pop().unwrap();
    let solo_events = |r| toy.spec_once(r).0;
    let ask = |sampling| Request {
        sampling,
        ..req(&prompt, 8)
    };
    let top1 = tessera_engine::Sampling {
        temperature: 0.9,
        top_k: 1,
        seed: Some(7),
        ..Default::default()
    };
    assert_eq!(collect_ids(&solo_events(ask(top1))), greedy);
    let sampled = tessera_engine::Sampling {
        temperature: 1.5,
        top_p: 0.95,
        seed: Some(42),
        ..Default::default()
    };
    let a = collect_ids(&solo_events(ask(sampled)));
    assert_eq!(a, collect_ids(&solo_events(ask(sampled))));
    assert_eq!(a.len(), 8);
    // BatchDFlash with 2-rank TP agrees with single-rank sampled output.
    let evs = solo_events(Request {
        logprobs: Some(3),
        ..req(&prompt, 4)
    });
    let top3 = |e: &&Event| matches!(e, Event::Logprob(lp) if lp.top.len() == 3);
    assert_eq!(evs.iter().filter(top3).count(), 4);
    let lead = |batch: &mut BatchDFlash<'_>| ids_of(&run_all(batch, vec![ask(sampled)]));
    assert_eq!(with_tp_batch(&toy, None, lead), [a]);
}

/// Batched DFlash forces close at the budget, then bans stops.
#[test]
fn dflash_holds_think_limit() {
    let toy = Toy::new(toy_pair(2, 24, None), 24, (131, 137));
    let ask = |think, stop: &[u32]| Request {
        think,
        stop: stop.to_vec(),
        ..req(&[2, 5, 1, 4, 3], 8)
    };
    let mut base = toy.target();
    let plain = gen_ids(&mut base, ask(None, &[]));
    let close = u32::from(plain[2] == 0);
    let think = Some(ThinkLimit {
        open: tessera_engine::TokenSeq::one(plain[0]),
        close: tessera_engine::TokenSeq::one(close),
        budget: 2,
        inside: true,
    });
    let stop = [gen_ids(&mut base, ask(think, &[]))[3]];
    let want = gen_ids(&mut base, ask(think, &stop));
    assert_eq!(want[..3], [plain[0], plain[1], close]);
    assert!(
        want[3] != stop[0] && !want[3..].contains(&plain[0]),
        "{want:?}"
    );
    let got = toy.run(toy.target(), None, vec![ask(think, &stop), ask(None, &[])]);
    assert_eq!(got, [want, plain]);
}

#[test]
fn batch_dflash_packs_prefill() {
    let toy = Toy::new(toy_pair(2, 32, None), 32, (131, 137));
    let p_long: Vec<u32> = (0..18).map(|i| (i % 7) + 1).collect();
    let p_short: Vec<u32> = vec![3, 5, 2];
    let p_mid: Vec<u32> = vec![4, 1, 6, 2, 7];
    let step_once = |items| {
        toy.with_batch(toy.target(), Some(10), |b| stepped(b, items))
            .0
    };
    // Two short prompts pack into one prefill step.
    let pair: &[(&[u32], usize)] = &[(&p_mid, 4), (&p_short, 4)];
    let (steps, first, got) = step_once(pair);
    assert!(steps > 1 && !first[0].is_empty() && !first[1].is_empty());
    assert_eq!(got, toy.solo(pair));

    // Short prompt finishes prefill ahead of a queued long prompt.
    let mixed: &[(&[u32], usize)] = &[(&p_long, 4), (&p_short, 4)];
    let (steps, first, got) = step_once(mixed);
    assert!(steps > 1 && first[0].is_empty() && !first[1].is_empty());
    assert_eq!(got, toy.solo(mixed));

    // Sampled multi-lane prefill packs cleanly and matches 2-rank TP.
    let sampled = tessera_engine::Sampling {
        temperature: 1.2,
        top_p: 0.9,
        seed: Some(99),
        ..Default::default()
    };
    let reqs = || {
        let mut reqs = asks(pair);
        for r in &mut reqs {
            r.sampling = sampled;
        }
        reqs
    };
    let want_sampled = toy.run(toy.target(), Some(10), reqs());
    let got_tp = with_tp_batch(&toy, Some(10), |b| ids_of(&run_all(b, reqs())));
    assert_eq!(got_tp, want_sampled);
}

#[test]
fn batch_dflash2_and_kfly() {
    let mut cfg = Config::toy(2, 32);
    cfg.stack.taps = vec![1, 2];
    let st = &cfg.stack;
    let spec = target_spec(st.vocab, st.hidden, st.layers, cfg.tied);
    let t_graph = stepper::<Norm, Swiglu>(&cfg);
    let prompts: &[(&[u32], usize)] = &[(&[2, 5, 1, 7], 8), (&[4, 2, 6, 3], 8)];
    let conv = Some(dflash::ConvConfig {
        taps: 2,
        group_size: 4,
    });
    let mut d2 = dflash::Config::toy(&spec, 4, 0, 2, 32);
    d2.conv = conv;
    d2.selector = Some(dflash::SelectorConfig {
        rank: 4,
        top_k: 3,
        svd_rank: None,
    });
    let mut d3 = dflash::Config::toy(&spec, 4, 0, 2, 32);
    d3.conv = conv;
    d3.bridge = Some(dflash::BridgeConfig {
        code_size: 4,
        rank: 4,
        top_k: 3,
        eps: 1e-6,
    });
    let mut d4 = dflash::Config::toy(&spec, 4, 0, 2, 32);
    d4.sample_from_anchor = true;
    d4.markov = markov(4);

    for (label, d_cfg, seed) in [("dflash2", d2, 163), ("kfly", d3, 167), ("dspark", d4, 173)] {
        let graphs = (t_graph.clone(), dflash::stepper::<Norm>(&d_cfg));
        let mut toy = Toy::new(graphs, 32, (157, seed));
        for settings in runs() {
            toy.s = settings;
            let mut solo_launches = 0u64;
            let mut want = Vec::with_capacity(prompts.len());
            for &(p, max) in prompts {
                let (ev, dr) = toy.spec_once(req(p, max));
                solo_launches += dr.launches();
                want.push(collect_ids(&ev));
            }
            let run = |b: &mut BatchDFlash<'_>| ids_of(&run_all(b, asks(prompts)));
            let (got, dr) = toy.with_batch(toy.target(), None, run);
            assert_eq!(got, want, "{label}");
            assert!(
                dr.launches() < solo_launches,
                "{label}: batched launches {} should be fewer than solo sum {solo_launches}",
                dr.launches()
            );
        }
    }
}

/// Stateful target and DFlash drafter graphs without PLE.
fn stateful_pair(seqs: u64, ctx: u64) -> (tessera_graph::Graph, tessera_graph::Graph) {
    use tessera_engine::qwen4_exp::{self, Moe};
    let mut cfg = qwen4_exp::Config::tiny();
    cfg.ple = None;
    (cfg.stack.max_seqs, cfg.stack.max_context) = (seqs, ctx);
    let st = &cfg.stack;
    let spec = target_spec(st.vocab, st.hidden, st.layers, cfg.tied);
    let d_cfg = dflash::Config::toy(&spec, 4, 0, seqs, ctx);
    cfg.stack.taps = d_cfg.tap_layers();
    (
        qwen4_exp::stepper::<Moe>(&cfg),
        dflash::stepper::<Norm>(&d_cfg),
    )
}

/// Stateful `BatchDFlash` without PLE matches greedy and exact-tail reuse.
#[test]
fn stateful_exact_reuse() {
    use tessera_engine::{Batch, Fair};
    let toy = Toy::new(stateful_pair(4, 32), 32, (173, 179));
    let plain_one = |p: &[u32], max: usize| {
        let mut e = toy.target();
        let mut b = Batch::new(&mut e, Box::new(Fair));
        collect_ids(&answer(&mut b, req(p, max)))
    };
    let prompts: &[(&[u32], usize)] = &[(&[1, 3, 5, 2], 7), (&[4, 9, 2, 6, 1], 9), (&[7, 2, 8], 6)];
    let want: Vec<Vec<u32>> = prompts.iter().map(|&(p, m)| plain_one(p, m)).collect();
    for paged in [false, true] {
        let recipe = paged_recipe(paged);
        for slice in [&prompts[..1], prompts] {
            let got = toy.run(toy.engine(&recipe), Some(3), asks(slice));
            assert_eq!(got, want[..slice.len()]);
        }
        let te = toy.engine(&recipe);
        assert!(te.stateful() && te.exact_tail_reusable());
        toy.with_batch(te, Some(6), |batch| {
            batch.reuse();
            let base = [1u32, 3, 5, 2, 7];
            let (ids1, kept1) = run_reuse_seq(batch, &[(&base, 4)]);
            let longer = [&base[..], &ids1[0][..], &[9]].concat();
            let diverged = [1, 3, 11, 2, 7];
            let (ids2, kept2) = run_reuse_seq(batch, &[(&longer, 4), (&diverged, 4)]);
            assert_eq!((kept1[0], kept2[1]), (0, 0));
            assert!(kept2[0] >= base.len() + ids1[0].len() - 1);
            assert_eq!(ids1[0], plain_one(&base, 4));
            assert_eq!(ids2[0], plain_one(&longer, 4));
            assert_eq!(ids2[1], plain_one(&diverged, 4));

            // Multi-chunk prefill saves rolling boundaries preserved across queries.
            let doc: Vec<u32> = (0..13).map(|i| (i % 7) + 1).collect();
            let queries = [
                ([&doc[..], &[4, 5]].concat(), 0),
                ([&doc[..], &[6, 7]].concat(), 12),
                ([&doc[..], &[8, 2]].concat(), 12),
                ([&doc[..7], &[9, 8, 7]].concat(), 6),
            ];
            for (q, kept) in queries {
                let (r, k) = run_reuse_seq(batch, &[(&q, 4)]);
                assert_eq!((k[0], &r[0]), (kept, &plain_one(&q, 4)));
            }
        });
    }
}

/// Sampled stateful `BatchDFlash` preserves the 64-token tail split.
#[test]
fn sampled_tail_split() {
    let toy = Toy::new(stateful_pair(2, 600), 600, (181, 191));
    let base: Vec<u32> = (0..520).map(|i| ((i % 7) + 1) as u32).collect();
    let mut q2 = base.clone();
    q2[480] = 9;
    let mut q3 = base.clone();
    q3[470] = 10;
    let got = toy.with_batch(toy.target(), Some(512), |batch| {
        batch.reuse();
        let mut kept = |toks: &[u32]| {
            let mut r = req(toks, 2);
            (r.sampling.temperature, r.sampling.seed) = (0.8, Some(11));
            kept_steps(batch, r).0
        };
        [kept(&base), kept(&q2), kept(&q3)]
    });
    assert_eq!(got.0, [0, 456, 456]);
}

/// Short continuations skip the tail split in one pass.
#[test]
fn warm_skips_tail_split() {
    let toy = Toy::new(stateful_pair(2, 1400), 1400, (183, 193));
    let runs = toy.with_batch(toy.target(), Some(1024), |batch| {
        batch.reuse();
        let mut run = |n: usize| {
            let toks: Vec<u32> = (0..n).map(|i| ((i % 7) + 1) as u32).collect();
            kept_steps(batch, req(&toks, 1))
        };
        [run(600), run(700), run(780), run(1300)]
    });
    let [(k1, s1), (k2, s2), (k3, s3), (k4, s4)] = runs.0;
    assert_eq!((k1, k2, k3, k4), (0, 600, 700, 780));
    assert_eq!((s2 + 1, s3, s4), (s1, s2, s1));
}

/// Followers that pick another slot or start cold fail.
#[test]
fn dflash_follower_errs() {
    use tessera_engine::Error::RowPlace;
    use tessera_speculate::SlotDraft;
    let toy = Toy::new(toy_pair(2, 24, None), 24, (71, 73));
    let (slot_res, _) = toy.with_batch(toy.target(), None, |batch| {
        batch.reuse();
        batch.submit(req(&[1, 3, 5], 4), Box::new(|_| true));
        // Rank 0 holds one slot. The follower picks the other.
        let admitted = SlotDraft::admit_local(batch, false).unwrap();
        SlotDraft::admit(batch, admitted, true)
    });
    let (mut te, mut dr) = (toy.target(), toy.drafter());
    let mut follower = BatchDFlash::new(&mut te, &mut dr).unwrap();
    follower.reuse();
    let (cold_res, _) = toy.with_batch(toy.target(), None, |lead| {
        lead.reuse();
        kept_steps(lead, req(&[1, 3, 5, 2, 4, 6, 1, 2], 2));
        lead.submit(req(&[1, 3, 5, 2, 4, 6, 1, 2, 7, 3], 2), Box::new(|_| true));
        let admitted = SlotDraft::admit_local(lead, false).unwrap();
        SlotDraft::admit(&mut follower, admitted, true)
    });
    for res in [slot_res, cold_res] {
        assert!(matches!(res, Err(RowPlace)), "{res:?}");
    }
}

#[test]
fn batch_dflash_knobs() {
    let mut toy = Toy::new(toy_pair(2, 32, None), 32, (83, 89));
    toy.s = Settings::default();
    let prompts: &[(&[u32], usize)] = &[(&[2, 5, 1, 7, 3, 4, 6], 6), (&[4, 2, 6], 5)];
    let run = |shape: &[&str], chunk: Option<usize>| {
        shaped(&toy, shape, |batch| {
            let mut batch = match chunk {
                Some(rows) => batch.with_prefill_chunk(rows),
                None => batch,
            };
            let (steps, _, ids) = stepped(&mut batch, prompts);
            (steps, ids)
        })
    };
    let (steps, want) = run(&[], None);
    // Two prompt rows a step: more steps, the same tokens.
    let (chunked, got) = run(&["batch:rows=2"], None);
    assert!(chunked > steps && got == want, "{chunked} vs {steps}");
    // `--max-batch-rows` goes after the knobs and wins.
    assert_eq!(run(&["batch:rows=2"], Some(2048)), (steps, want.clone()));
    // `batch:prefill_rows` leaves solo prefill uncapped, caps while decoding.
    let solo = |shape: &[&str]| shaped(&toy, shape, |mut b| stepped(&mut b, &[prompts[0]]).0);
    assert_eq!(solo(&["batch:prefill_rows=2"]), solo(&[]));
    let staggered = |shape: &[&str]| {
        shaped(&toy, shape, |mut batch| {
            let (tx1, rx1) = sink();
            batch.submit(req(&[4, 2, 6], 6), tx1);
            batch.step().unwrap();
            let (tx2, rx2) = sink();
            batch.submit(req(&[2, 5, 1, 7, 3, 4, 6], 4), tx2);
            let mut n = 1;
            while batch.step().unwrap() {
                n += 1;
            }
            (
                n,
                collect_ids(&rx1.try_iter().collect::<Vec<_>>()),
                collect_ids(&rx2.try_iter().collect::<Vec<_>>()),
            )
        })
    };
    let (base_n, base_a, base_b) = staggered(&["spec:headroom_rows=0"]);
    let (cap_n, cap_a, cap_b) = staggered(&["spec:headroom_rows=0", "batch:prefill_rows=2"]);
    assert!(
        cap_n > base_n && (cap_a, cap_b) == (base_a, base_b),
        "{cap_n} vs {base_n}"
    );
    let pool = [
        "kv:grow_percent=150",
        "kv:keep_percent=1000",
        "spec:headroom_rows=0",
    ];
    assert_eq!(run(&pool, None).1, want);
    // Live in-place knob swap keeps greedy output identical.
    let (mut te, mut dr) = (toy.engine(&paged_recipe(true)), toy.drafter());
    let mut batch = BatchDFlash::new(&mut te, &mut dr).unwrap();
    let mut live = tessera_lower::Knobs::default();
    live.parse("spec:suffix_max=8").unwrap();
    batch.apply_knobs(&live, None);
    assert_eq!(stepped(&mut batch, prompts).2, want);
    batch.apply_knobs(&tessera_lower::Knobs::default(), None);
    assert_eq!(stepped(&mut batch, prompts).2, want);
    // Every `spec:*` knob is live or boot-only.
    let boot: std::collections::BTreeSet<&str> = "batch_depth dflash_overlap ttt_lr ttt_every \
        beam_passes beam_width beam_chain_conf beam_fork_gap tree_budget tree_width tree_depth \
        tree_temp tree_gumbel_tau tree_gumbel_mix tree_min_prob tree_cost_prune wide_block \
        dual_dwell dual_margin"
        .split_whitespace()
        .collect();
    let mut seen = std::collections::BTreeSet::new();
    for k in tessera_lower::knobs()
        .into_iter()
        .filter(|k| k.kernel == "spec")
    {
        let live = tessera_speculate::is_live_spec(k.name);
        assert!(live ^ boot.contains(k.name), "spec:{}", k.name);
        seen.insert(k.name);
    }
    assert!(seen.len() > boot.len());
}

#[test]
fn sliding_window_matches_solo() {
    let toy = Toy::new(toy_pair(2, 48, Some(6)), 48, (157, 163));
    let p1: Vec<u32> = (0..22).map(|i| (i % 7) + 1).collect();
    let p2: Vec<u32> = (0..17).map(|i| ((i * 3) % 7) + 1).collect();
    let mut p3 = p1.clone();
    p3.extend_from_slice(&[5, 2, 4, 1, 6, 3, 2, 7]);
    let prompts: &[(&[u32], usize)] = &[(&p1, 10), (&p2, 8)];
    let want = toy.solo(prompts);
    for chunk in [3usize, 10] {
        let (got, dr) = toy.with_batch(toy.target(), Some(chunk), |b| {
            ids_of(&run_all(b, asks(prompts)))
        });
        assert_eq!(dr.sliding_window(), Some(6));
        assert_eq!(got, want, "chunk={chunk}");
        let (tap_rows, max_tap_end) = dr.tap_stats();
        assert!(
            tap_rows <= 12 + 18 && max_tap_end <= 6 + 10,
            "chunk={chunk}: expected windowed taps <= 30 / end <= 16, got {tap_rows} / {max_tap_end}"
        );
    }
    let reuse_prompts: &[(&[u32], usize)] = &[(&p1, 6), (&p3, 6)];
    let ((got_reuse, kept), dr) = toy.with_batch(toy.target(), Some(6), |batch| {
        batch.reuse();
        run_reuse_seq(batch, reuse_prompts)
    });
    assert_eq!(got_reuse, toy.solo(reuse_prompts));
    assert_eq!(kept, vec![0, 22]);
    let (tap_rows, max_tap_end) = dr.tap_stats();
    assert!(
        tap_rows <= 12 + 12 && max_tap_end <= 6 + 6,
        "reuse: expected windowed taps <= 24 / end <= 12, got {tap_rows} / {max_tap_end}"
    );
}

/// DFlash2 sampling with pre-QSA taps populates final `block_cache`.
#[test]
fn dflash_qsa_sampling() {
    use tessera_engine::qwen4_exp::{self, DenseMlp};
    let mut cfg = qwen4_exp::Config::dense_tiny();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (2, 24);
    let st = &cfg.stack;
    let spec = target_spec(st.vocab, st.hidden, st.layers, cfg.tied);
    let mut d_cfg = dflash2_cfg(&spec, 24);
    d_cfg.stack.max_seqs = 2;
    d_cfg.target_layers = vec![0];
    cfg.stack.taps = d_cfg.tap_layers();
    let graphs = (
        qwen4_exp::stepper::<DenseMlp>(&cfg),
        dflash::stepper::<Norm>(&d_cfg),
    );
    let toy = Toy::new(graphs, 24, (29, 31));
    let prompt = [1u32, 17, 5, 22, 7, 41, 9, 6, 33, 2, 58, 13];
    let want = gen_ids(&mut toy.target(), req(&prompt, 6));
    let ask = || Request {
        sampling: tessera_engine::Sampling {
            temperature: 0.9,
            top_k: 1,
            seed: Some(7),
            ..Default::default()
        },
        ..req(&prompt, 6)
    };
    assert!(!ask().fast_greedy());
    assert_eq!(collect_ids(&toy.spec_once(ask()).0), want);
    assert_eq!(toy.run(toy.target(), None, vec![ask()]), vec![want]);
}

fn parse_knobs(spec: &str) -> tessera_lower::Knobs {
    let mut k = tessera_lower::Knobs::default();
    spec.split_whitespace().for_each(|s| k.parse(s).unwrap());
    k
}

fn adp_spec(k: usize) -> tessera_speculate_core::spec_len::SpecLen {
    tessera_speculate_core::spec_len::SpecLen::adaptive(
        k,
        tessera_speculate_core::spec_len::CostModel::dflash(),
    )
    .with_block_draft()
    .with_fine_levels()
    .with_conf_prior()
    .with_allow_zero()
}

/// Live `spec:draft_mode=1` bypasses drafting, keeps timing, and syncs TP.
#[test]
fn draft_mode_off() {
    use tessera_speculate_core::spec_len::{SpecLen, SpecStats};
    let toy = Toy::new(toy_pair(2, 32, None), 32, (83, 89));
    let prompts: &[(&[u32], usize)] = &[(&[2, 5, 1, 7, 3, 4, 6], 6)];
    let want = toy.solo(prompts);
    let off = parse_knobs("spec:draft_mode=1 spec:suffix_min=0");
    let def = tessera_lower::Knobs::default();
    // Fresh batched `draft_mode=1` executes zero drafter taps.
    let (mut te, mut dr) = (toy.engine(&paged_recipe(true)), toy.drafter());
    let got_off = {
        let mut b = BatchDFlash::new(&mut te, &mut dr).unwrap();
        b.apply_knobs(&off, None);
        stepped(&mut b, prompts).2
    };
    assert_eq!((got_off, dr.tap_stats()), (want.clone(), (0, 0)));
    // Same batch `off -> on` preserves learned `StepTiming`.
    let (mut te, mut dr) = (toy.engine(&paged_recipe(true)), toy.drafter());
    let mut adp = adp_spec(3);
    adp.observe_draft(2.5);
    adp.observe_draft(2.5);
    let mut b = BatchDFlash::new(&mut te, &mut dr)
        .unwrap()
        .with_spec_len(adp);
    let run_s = |b: &mut BatchDFlash, k: &tessera_lower::Knobs| {
        b.apply_knobs(k, None);
        let ev = run_all(b, asks(prompts));
        (ids_of(&ev), SpecStats::from_events(&ev[0]).drafted)
    };
    assert_eq!(run_s(&mut b, &off), (want.clone(), 0));
    b.apply_knobs(&def, None);
    assert_eq!(b.cfg.spec_len.timing().draft_ms(), Some(2.5));
    let (g2, d2) = run_s(&mut b, &def);
    assert!(g2 == want && d2 > 0);
    // Solo `draft_mode=1` runs zero drafter taps with greedy parity.
    let (mut te, mut dr) = (toy.target(), toy.drafter());
    let solo_off = {
        let mut s = Speculate::new(&mut te, &mut dr).unwrap();
        s.apply_knobs(&off);
        collect_ids(&spec_events(|e| s.generate(req(prompts[0].0, 6), e)).0)
    };
    assert_eq!((solo_off, dr.tap_stats()), (want[0].clone(), (0, 0)));
    // 2-rank TP syncs live `SpecLen` knobs to followers.
    let tp_a = parse_knobs("spec:draft_mode=3 spec:max_k=2 spec:lp_scale=1450 spec:skip_min=2");
    let tp_b = parse_knobs("spec:draft_mode=2 spec:max_k=1");
    let (ta, tb) = with_tp_batch(&toy, None, |b| (run_s(b, &tp_a).0, run_s(b, &tp_b).0));
    assert_eq!((ta, tb), (want.clone(), want));
    let dk = parse_knobs("spec:dual_dwell=12 spec:dual_margin=150 spec:lp_scale=1450");
    let sel = tessera_speculate::DualSelector::new(SpecLen::fixed(4), SpecLen::fixed(4))
        .with_knobs(|k, n| dk.get(k, n));
    assert_eq!((sel.dwell, sel.margin), (12, 0.15));
    assert_eq!(sel.dflash.lp_scale_milli(), 1450);
    assert_eq!(sel.mtp.lp_scale_milli(), 1450);
}

/// `SpecLen::tuned` handles `lp_scale`, `max_k`, `SkipCfg`, and wire round-trip.
#[test]
fn tuned_spec_len() {
    use tessera_lower::{Reader, Writer};
    use tessera_speculate_core::spec_len::{DraftAction as A, SkipEvent as E, SkipState, SpecLen};
    let boot = adp_spec(7);
    let tune = |s: &str| {
        let k = parse_knobs(s);
        boot.tuned(&|c, n| k.get(c, n))
    };
    assert_eq!(boot.tuned(&|_, _| None), boot);
    let sharp = tune("spec:lp_scale=1450");
    let soft = tune("spec:lp_scale=500");
    let lp = 0.70_f32.ln();
    assert!(sharp.cond(1, Some(lp)) > boot.cond(1, Some(lp)));
    assert!(soft.cond(1, Some(lp)) < boot.cond(1, Some(lp)));
    assert_eq!(sharp.cond(1, Some(f32::NAN)), boot.cond(1, Some(f32::NAN)));
    let fixed = tune("spec:draft_mode=2 spec:max_k=12");
    assert!(!fixed.is_adaptive() && !fixed.allow_zero() && fixed.max_k() == 7);
    let capped = tune(
        "spec:draft_mode=3 spec:max_k=3 spec:lp_scale=1450 spec:cal_prior=2500 \
         spec:cal_pos_decay=850 spec:skip_min=1 spec:skip_max=6 spec:zero_streak=2",
    );
    let sk = capped.skip_cfg();
    assert_eq!((capped.max_k(), capped.lp_scale_milli()), (3, 1450));
    assert_eq!((capped.prior, capped.pos_decay), (2.5, 0.85));
    assert_eq!((sk.min, sk.max, sk.zero_streak), (1, 6, 2));
    let mut st = SkipState::default();
    let z = E::Verified(&capped, 3, 0, 0);
    let r = E::Ready(&capped, 3);
    assert_eq!((st.step(z), st.step(z)), (A::Run, A::Run));
    assert_eq!((st.step(r), st.step(r)), (A::Skip, A::Probe));
    let mut w = Writer(Vec::new());
    capped.encode(&mut w);
    assert_eq!(SpecLen::decode(&mut Reader(&w.0)), Some(capped));
    let n = w.0.len();
    w.0[n - 16..n - 12].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(SpecLen::decode(&mut Reader(&w.0)), None);
}

#[test]
fn dflash_prompt_lp_matches() {
    use tessera_graph::{Mask, Op};
    let mut graphs = toy_pair(2, 512, None);
    for node in &mut graphs.0.nodes {
        if let Op::Attend(a) = &mut node.op {
            a.mask = Mask::Back(31);
        }
    }
    let mut toy = Toy::new(graphs, 512, (181, 191));
    toy.s.legacy_knobs = vec![("kv:ring_chunk".into(), 64)];
    let run = |batch, prompt_lp: bool, chunk| {
        let ask = Request {
            tokens: (0..160).map(|i| (i * 5 % 13) + 1).collect(),
            max_tokens: 1,
            logprobs: Some(32),
            prompt_logprobs: prompt_lp.then_some(1),
            ..Request::default()
        };
        let ev = if batch {
            toy.with_batch(toy.target(), Some(chunk), |b| {
                run_all(b, vec![ask]).pop().unwrap()
            })
            .0
        } else {
            let (mut te, mut dr) = (toy.target(), toy.drafter());
            spec_events(|e| {
                Speculate::new(&mut te, &mut dr)
                    .unwrap()
                    .with_prefill_chunk(chunk)
                    .generate(ask, e)
            })
            .0
        };
        let out: Vec<_> = ev
            .into_iter()
            .flat_map(|e| match e {
                Event::Logprob(lp) => vec![lp],
                Event::PromptLogprobs(lps) => lps,
                _ => Vec::new(),
            })
            .collect();
        assert_eq!(out.len(), if prompt_lp { 160 } else { 1 });
        out
    };
    for (batch, lp) in [(false, false), (false, true), (true, true)] {
        assert!(run(batch, lp, 256) == run(batch, lp, 64), "{batch} {lp}");
    }
}

/// Reuse keeps only the prompt rows that scoring computed.
#[test]
fn dflash_keeps_computed_rows() {
    let toy = Toy::new(toy_pair(2, 512, None), 512, (181, 191));
    let prompt: Vec<u32> = (0..65).map(|i| (i * 5 % 13) + 1).collect();
    let score = Request {
        tokens: prompt.clone(),
        max_tokens: 0,
        prompt_logprobs: Some(1),
        ..Request::default()
    };
    let longer: Vec<u32> = prompt.iter().copied().chain([3, 4, 5]).collect();
    let (kept, _) = toy.with_batch(toy.target(), Some(64), |batch| {
        batch.reuse();
        run_all(batch, vec![score]);
        kept_steps(batch, req(&longer, 1)).0
    });
    assert!((1..=64).contains(&kept), "kept {kept} of 64 rows");
}

#[test]
fn cold_timing_guard() {
    use tessera_speculate_core::spec_len::{StepTiming, is_single_timing_tag};
    assert_eq!(StepTiming::pack_draft(0.0), None);
    assert_eq!(StepTiming::pack_draft(f64::NAN), None);
    let (dtag, dms) = StepTiming::pack_draft(3.5).unwrap();
    assert!(StepTiming::is_draft_tag(dtag));
    assert!(!is_single_timing_tag(dtag));
    assert!(!StepTiming::is_draft_tag(dtag | (1 << 16)));
    let mut st = StepTiming::default();
    assert_eq!(st.apply_tagged(dtag, dms), (false, None));
    assert_eq!(st.apply_tagged(dtag, dms), (true, None));
    assert_eq!((st.draft_ms(), st.verify_ms(1)), (Some(3.5), None));
    let toy = Toy::new(toy_pair(2, 64, None), 64, (83, 89));
    // Single-slot cold verify skips verify timing while warm rounds learn.
    let (mut te, mut dr) = (toy.engine(&paged_recipe(true)), toy.drafter());
    let mut b = BatchDFlash::new(&mut te, &mut dr)
        .unwrap()
        .with_spec_len(adp_spec(3));
    let (tx, _rx) = sink();
    b.submit(req(&[2, 5, 1, 7, 3, 4, 6], 20), tx);
    let (mut cold_v, mut warm_v) = (0usize, 0usize);
    while {
        let had = !b.active.is_empty();
        let c0 = b.core.target.runner().cold_events();
        let more = b.step().unwrap();
        if had {
            if b.core.target.runner().cold_events() != c0 {
                cold_v += 1;
                let t = b.cfg.pending_timing;
                assert!(t.is_none_or(|(g, _)| StepTiming::is_draft_tag(g)), "{t:?}");
            } else {
                warm_v += 1;
            }
        }
        more
    } {}
    assert!(cold_v > 0 && warm_v > 0, "cold={cold_v} warm={warm_v}");
    assert!(b.cfg.spec_len.timing().has_measurements());
    // Multi-slot cold rounds skip StepCost while warm rounds calibrate.
    let (mut te2, mut dr2) = (toy.target(), toy.drafter());
    let mut b2 = BatchDFlash::new(&mut te2, &mut dr2)
        .unwrap()
        .with_spec_len(adp_spec(3));
    let _rxs = submit_all(&mut b2, asks(&[([2u32, 5], 20), ([3, 4], 20)]));
    let mut multi_cold = 0usize;
    while {
        let c0 = b2.core.target.runner().cold_events();
        let more = b2.step().unwrap();
        if b2.active.len() > 1 && b2.core.target.runner().cold_events() != c0 {
            multi_cold += 1;
            assert_eq!(b2.cfg.pending_timing, None);
        }
        more
    } {}
    assert!(multi_cold > 0);
    assert!(b2.cfg.adaptive.cost_observations() > 0);
}

#[test]
fn regime_split_c64() {
    use tessera_speculate_core::adaptive::{BatchAdaptive, SlotAsk};
    let mut ctl = BatchAdaptive::new(7, (12.0, 0.5, 1.5), Some((384, 6)));
    ctl.set_regime_cut(64);
    for _ in 0..30 {
        for r in [4, 8, 16, 32] {
            ctl.observe_step_for(r, 11.2 + 0.12 * r as f64, true);
        }
        ctl.observe_draft_at(64, 2.5);
        for (r, d) in [(64, false), (128, true), (192, true), (256, true)] {
            let j = if d { 2.5 } else { 0.0 };
            ctl.observe_step_for(r, 36.0 + j + 0.12 * r as f64, d);
        }
    }
    let (lo, h64, h192) = (
        ctl.step_cost(16),
        ctl.step_cost_for(64, false),
        ctl.step_cost_for(192, true),
    );
    assert!(lo < 18.0 && (h64 - 43.7).abs() < 6.0 && (h192 - 61.5).abs() < 8.0);
    let (s, p70) = (ctl.new_slot(), [0.7025; 7]);
    let ask = || SlotAsk {
        rates: &s,
        avail: 7,
        cond: Some(&p70),
    };
    let asks: Vec<_> = (0..64).map(|_| ask()).collect();
    let ks = ctl.alloc_drafts((0, 0, 0.0), &asks);
    assert!(ks.iter().all(|&k| k >= 2), "c64 false skip: {ks:?}");
}
