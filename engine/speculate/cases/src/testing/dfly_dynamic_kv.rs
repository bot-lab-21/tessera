//! TP warm and BatchDfly dynamic KV checks.

use super::solo_dynamic_kv::{SoloDynamicHooks, dfly_graphs};
use super::target_spec;
use std::sync::mpsc::channel;
use tessera_engine::testing::{
    collect_ids, float_weights, gen_ids, host_settings, loopback_links, req, two_place,
};
use tessera_engine::{Engine, Event, Weight};
use tessera_engine_hooks::Hooks;
use tessera_lower::Recipe;
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_models::{dflash, mla, mtp};
use tessera_speculate::{BatchDFlash, BatchDfly, DflyDrafter, Drafter, MtpDrafter, SpecLen};
use tessera_trace::Norm;

pub fn tp_warm_mismatch() {
    let s = host_settings();
    let r = Recipe::default();

    // Headed vs headless MTP ranks reject at open.
    let mut mc = mla::Config::glm53_small();
    (mc.stack.max_seqs, mc.stack.max_context) = (2, 64);
    let g_head = mtp::stepper::<mla::Moe>(&mtp::config(&mc, false));
    let g_less = mtp::headless_stepper::<mla::Moe>(&mtp::config(&mc, false));
    let [[s0, s1], _] = loopback_links();
    let (rf, sf) = (r.clone(), s.clone());
    let f = std::thread::spawn(move || {
        MtpDrafter::open_ranked(g_less, 64, (&rf, &sf), two_place(true), s1).err()
    });
    let r0 = MtpDrafter::open_ranked(g_head, 64, (&r, &s), two_place(true), s0).err();
    let r1 = f.join().unwrap();
    assert!(matches!(r0, Some(tessera_engine_hooks::Error::Rows)));
    assert!(matches!(r1, Some(tessera_engine_hooks::Error::Rows)));

    // Mismatched DFlash block sizes reject at open.
    let mut dc = Config::toy(1, 64);
    (dc.tied, dc.stack.taps) = (false, vec![1, 2]);
    let spec = target_spec(dc.stack.vocab, dc.stack.hidden, dc.stack.layers, false);
    let g4 = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 1, 64));
    let g8 = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 8, 0, 1, 64));
    let [[s0, s1], _] = loopback_links();
    let (rf, sf) = (r.clone(), s.clone());
    let f = std::thread::spawn(move || {
        Drafter::open_ranked(g8, 64, 8, 0, (&rf, &sf), two_place(true), s1, None).err()
    });
    let r0 = Drafter::open_ranked(g4, 64, 4, 0, (&r, &s), two_place(true), s0, None).err();
    let r1 = f.join().unwrap();
    assert!(matches!(r0, Some(tessera_engine_hooks::Error::Rows)));
    assert!(matches!(r1, Some(tessera_engine_hooks::Error::Rows)));

    // Matched TP ranks agree warm limits without stranding.
    let g4a = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 1, 64));
    let g4b = g4a.clone();
    let [[s0, s1], _] = loopback_links();
    let (rf, sf) = (r.clone(), s.clone());
    let f = std::thread::spawn(move || {
        let mut d =
            Drafter::open_ranked(g4b, 64, 4, 0, (&rf, &sf), two_place(true), s1, None).unwrap();
        d.warm(4)
    });
    let mut d0 = Drafter::open_ranked(g4a, 64, 4, 0, (&r, &s), two_place(true), s0, None).unwrap();
    d0.warm(8).unwrap();
    f.join().unwrap().unwrap();
}

fn open_dfly(
    g: tessera_graph::Graph,
    mask: u32,
    r: &Recipe,
    s: &tessera_engine::Settings,
    dw: &[Weight],
) -> DflyDrafter {
    let mut d = DflyDrafter::open(g, 32, mask, r, s).unwrap();
    for (at, w) in dw.iter().enumerate() {
        d.load_weight(at as u32, w).unwrap();
    }
    d
}

pub fn dfly_verify_reserves() {
    let settings = host_settings();
    let (plain_g, tap_g, dfly_g, dcfg) = dfly_graphs(2, 32);

    let tw = float_weights(&plain_g, 263);
    let dw = float_weights(&dfly_g, 269);
    let p0: Vec<u32> = (0..12).map(|i| ((i * 3) % 13) + 1).collect();

    let mut base = Engine::open(plain_g, 32, &Recipe::default(), &settings).unwrap();
    base.load(&tw).unwrap();
    let want2 = gen_ids(&mut base, req(&p0, 2));
    let want3 = gen_ids(&mut base, req(&p0, 3));
    let want4 = gen_ids(&mut base, req(&p0, 4));

    let pr = Recipe {
        kept: &tessera_lower::kept::PAGED16,
        ..Recipe::default()
    };
    let mut target = Engine::open(tap_g.clone(), 32, &pr, &settings).unwrap();
    target.load(&tw).unwrap();
    let mut drafter = open_dfly(dfly_g.clone(), dcfg.mask_token, &pr, &settings, &dw);
    drafter.lanes_mut().unwrap().set_pool(1);

    // 1-page pool fits max_tokens 2 and 3.
    let mut hooks1 = SoloDynamicHooks::new(&mut target, 1, 1);
    let mut tight = BatchDfly::new(&mut hooks1, &mut drafter)
        .unwrap()
        .with_spec_len(SpecLen::fixed(dcfg.draft_k as usize));
    for (n, want) in [(2, &want2), (3, &want3)] {
        let (tx, rx) = channel();
        tight.submit(req(&p0, n), Box::new(move |e| tx.send(e).is_ok()));
        while tight.step().unwrap() {}
        assert_eq!(&collect_ids(&rx.try_iter().collect::<Vec<_>>()), want);
    }
    // max_tokens=4 needs pos 16 and hits NoRoom.
    tight.submit(req(&p0, 4), Box::new(|_| true));
    let err = tight.step().unwrap_err();
    assert!(
        matches!(
            err,
            tessera_engine_hooks::Error::Kept(tessera_kv::Error::NoRoom(_))
        ),
        "{err:?}"
    );
    drop(tight);

    // Growable pool expands before verify writes pos 16.
    let mut target2 = Engine::open(tap_g, 32, &pr, &settings).unwrap();
    target2.load(&tw).unwrap();
    let mut drafter2 = open_dfly(dfly_g, dcfg.mask_token, &pr, &settings, &dw);
    drafter2.lanes_mut().unwrap().set_pool(1);
    let mut hooks2 = SoloDynamicHooks::new(&mut target2, 1, 2);
    let mut batch = BatchDfly::new(&mut hooks2, &mut drafter2)
        .unwrap()
        .with_spec_len(SpecLen::fixed(dcfg.draft_k as usize));
    let (tx0, rx0) = channel();
    batch.submit(req(&p0, 4), Box::new(move |e| tx0.send(e).is_ok()));
    while batch.step().unwrap() {}
    drop(batch);

    assert!(
        hooks2.resizes.iter().any(|&p| p >= 2),
        "{:?}",
        hooks2.resizes
    );
    assert_eq!(collect_ids(&rx0.try_iter().collect::<Vec<_>>()), want4);
}

pub fn dfly_unequal_peer() {
    let settings = host_settings();
    let (plain_g, tap_g, dfly_g, dcfg) = dfly_graphs(2, 32);
    let (tw, dw) = (float_weights(&plain_g, 271), float_weights(&dfly_g, 277));
    let p0: Vec<u32> = (0..10).map(|i| ((i * 5) % 13) + 1).collect();
    let p1: Vec<u32> = (0..18).map(|i| ((i * 7) % 13) + 1).collect();

    let mut base = Engine::open(plain_g, 32, &Recipe::default(), &settings).unwrap();
    base.load(&tw).unwrap();
    let (want0, want1) = (
        gen_ids(&mut base, req(&p0, 3)),
        gen_ids(&mut base, req(&p1, 2)),
    );

    let full = Recipe {
        kept: &tessera_lower::kept::PAGED16,
        ..Recipe::default()
    };
    let mut capped = full.clone();
    capped.share_kept(32);

    // Capped 2-page target pairs with 4-page DFly drafter.
    let mut target = Engine::open(tap_g.clone(), 32, &capped, &settings).unwrap();
    target.load(&tw).unwrap();
    let mut drafter = open_dfly(dfly_g.clone(), dcfg.mask_token, &full, &settings, &dw);
    assert_eq!(target.lanes().unwrap().pages(), 2);
    assert_eq!(drafter.lanes().unwrap().pages(), 4);
    let mut batch = BatchDfly::new(&mut target, &mut drafter)
        .unwrap()
        .with_spec_len(SpecLen::fixed(dcfg.draft_k as usize));
    let (tx0, rx0) = channel();
    batch.submit(req(&p0, 3), Box::new(move |e| tx0.send(e).is_ok()));
    while batch.step().unwrap() {}
    drop(batch);
    assert_eq!(collect_ids(&rx0.try_iter().collect::<Vec<_>>()), want0);

    // Dynamic target grows and shrinks beside 4-page drafter.
    let mut dyn_t = Engine::open(tap_g.clone(), 32, &full, &settings).unwrap();
    dyn_t.load(&tw).unwrap();
    let mut hooks = SoloDynamicHooks::new(&mut dyn_t, 1, 4);
    let mut batch = BatchDfly::new(&mut hooks, &mut drafter)
        .unwrap()
        .with_spec_len(SpecLen::fixed(dcfg.draft_k as usize));
    let ((tx0, rx0), (tx1, rx1)) = (channel(), channel());
    batch.submit(req(&p0, 3), Box::new(move |e| tx0.send(e).is_ok()));
    batch.submit(req(&p1, 2), Box::new(move |e| tx1.send(e).is_ok()));
    while batch.step().unwrap() {}
    drop(batch);
    assert!(hooks.resizes.iter().any(|&p| p >= 3), "{:?}", hooks.resizes);
    assert_eq!(Hooks::lanes(&hooks).unwrap().pages(), 1);
    assert_eq!(drafter.lanes().unwrap().pages(), 4);
    assert_eq!(collect_ids(&rx0.try_iter().collect::<Vec<_>>()), want0);
    assert_eq!(collect_ids(&rx1.try_iter().collect::<Vec<_>>()), want1);

    // Target grows to 2-page peer cap, then gates admission.
    let mut cap_d = open_dfly(dfly_g.clone(), dcfg.mask_token, &capped, &settings, &dw);
    let mut hooks2 = SoloDynamicHooks::new(&mut dyn_t, 1, 4);
    let mut batch2 = BatchDfly::new(&mut hooks2, &mut cap_d)
        .unwrap()
        .with_spec_len(SpecLen::fixed(dcfg.draft_k as usize));
    let ((tx0, rx0), (tx1, rx1)) = (channel(), channel());
    batch2.submit(req(&p1, 2), Box::new(move |e| tx0.send(e).is_ok()));
    batch2.submit(req(&p1, 2), Box::new(move |e| tx1.send(e).is_ok()));
    while batch2.step().unwrap() {}
    drop(batch2);
    assert!(hooks2.resizes.contains(&2), "{:?}", hooks2.resizes);
    assert!(
        hooks2.resizes.iter().all(|&p| p <= 2),
        "{:?}",
        hooks2.resizes
    );
    assert_eq!(Hooks::lanes(&hooks2).unwrap().pages(), 2);
    assert_eq!(cap_d.lanes().unwrap().pages(), 2);
    assert_eq!(collect_ids(&rx0.try_iter().collect::<Vec<_>>()), want1);
    assert_eq!(collect_ids(&rx1.try_iter().collect::<Vec<_>>()), want1);

    // Ranked TP pairs 2-page target with 4-page drafter.
    let (dk, mask) = (dcfg.draft_k as usize, dcfg.mask_token);
    let open_tp = |lead: bool,
                   tr: &Recipe,
                   ts: tessera_engine::comm::Sockets,
                   tc: tessera_engine::comm::Sockets,
                   ds: tessera_engine::comm::Sockets| {
        let (tw_l, dw_l) = (float_weights(&tap_g, 271), float_weights(&dfly_g, 277));
        let mut t = Engine::open_ranked(
            tap_g.clone(),
            32,
            (tr, &settings),
            two_place(lead),
            ts,
            Box::new(tc),
        )
        .unwrap();
        t.load(&tw_l).unwrap();
        let mut d = DflyDrafter::open_ranked(
            dfly_g.clone(),
            32,
            mask,
            (&full, &settings),
            two_place(lead),
            ds,
        )
        .unwrap();
        for (at, w) in dw_l.iter().enumerate() {
            d.load_weight(at as u32, w).unwrap();
        }
        (t, d)
    };
    let [[ts0, ts1], [tc0, tc1]] = loopback_links();
    let [[ds0, ds1], _] = loopback_links();
    let got_tp = std::thread::scope(|sc| {
        let f = sc.spawn(|| {
            let (mut t1, mut d1) = open_tp(false, &capped, ts1, tc1, ds1);
            let mut b1 = BatchDfly::new(&mut t1, &mut d1)
                .unwrap()
                .with_spec_len(SpecLen::fixed(dk));
            b1.follow().unwrap();
        });
        let (mut t0, mut d0) = open_tp(true, &capped, ts0, tc0, ds0);
        let mut b0 = BatchDfly::new(&mut t0, &mut d0)
            .unwrap()
            .with_spec_len(SpecLen::fixed(dk));
        let (tx0, rx0) = channel();
        b0.submit(req(&p0, 3), Box::new(move |e| tx0.send(e).is_ok()));
        while b0.step().unwrap() {}
        t0.dismiss().unwrap();
        f.join().unwrap();
        collect_ids(&rx0.try_iter().collect::<Vec<_>>())
    });
    assert_eq!(got_tp, want0);

    // TP live-run OOM rollback returns NoRoom, not Inconsistent.
    let [[ts0, ts1], [tc0, tc1]] = loopback_links();
    let [[ds0, ds1], _] = loopback_links();
    std::thread::scope(|sc| {
        let f = sc.spawn(|| {
            let (mut t1, mut d1) = open_tp(false, &full, ts1, tc1, ds1);
            let mut h1 = SoloDynamicHooks::new(&mut t1, 1, 4);
            h1.oom_above = Some(2);
            let mut b1 = BatchDfly::new(&mut h1, &mut d1)
                .unwrap()
                .with_spec_len(SpecLen::fixed(dk));
            let err = b1.follow().unwrap_err();
            assert!(
                matches!(
                    err,
                    tessera_engine_hooks::Error::Kept(tessera_kv::Error::NoRoom(_))
                ),
                "follower err: {err:?}"
            );
            drop(b1);
            assert_eq!(Hooks::lanes(&h1).unwrap().pages(), 2);
            assert_eq!(d1.lanes().unwrap().pages(), 4);
        });
        let (mut t0, mut d0) = open_tp(true, &full, ts0, tc0, ds0);
        let mut h0 = SoloDynamicHooks::new(&mut t0, 1, 4);
        let mut b0 = BatchDfly::new(&mut h0, &mut d0)
            .unwrap()
            .with_spec_len(SpecLen::fixed(dk));
        // Request 0 grows target to 2, stays live.
        b0.submit(req(&p0, 6), Box::new(|_| true));
        assert!(b0.step().unwrap());
        // Request 1 triggers OOM while slot 0 lives.
        b0.submit(req(&p1, 2), Box::new(|_| true));
        let err = b0.step().unwrap_err();
        assert!(
            matches!(
                err,
                tessera_engine_hooks::Error::Kept(tessera_kv::Error::NoRoom(_))
            ),
            "leader err: {err:?}"
        );
        drop(b0);
        assert_eq!(Hooks::lanes(&h0).unwrap().pages(), 2);
        assert_eq!(d0.lanes().unwrap().pages(), 4);
        f.join().unwrap();
    });
}

/// TP rollback preserves LIFO free slot order across ranks.
fn open_tp_dflash(
    tap_g: &tessera_graph::Graph,
    dg: &tessera_graph::Graph,
    full: &Recipe,
    settings: &tessera_engine::Settings,
    lead: bool,
    links: [tessera_engine::comm::Sockets; 3],
) -> (Engine, Drafter) {
    let [ts, tc, ds] = links;
    let mut t = Engine::open_ranked(
        tap_g.clone(),
        64,
        (full, settings),
        two_place(lead),
        ts,
        Box::new(tc),
    )
    .unwrap();
    t.load(&float_weights(tap_g, 277)).unwrap();
    let mut d = Drafter::open_ranked(
        dg.clone(),
        64,
        4,
        0,
        (&Recipe::default(), settings),
        two_place(lead),
        ds,
        None,
    )
    .unwrap();
    d.load(&float_weights(dg, 281)).unwrap();
    (t, d)
}

fn run_tp_dflash_pair(
    oom_above: Option<usize>,
    reuse: bool,
    on_follower: impl FnOnce(&mut BatchDFlash<'_>) + Send,
    on_leader: impl FnOnce(&mut BatchDFlash<'_>),
) {
    let settings = host_settings();
    let full = Recipe {
        kept: &tessera_lower::kept::PAGED16,
        ..Recipe::default()
    };
    let mut cfg = Config::toy(2, 64);
    (cfg.tied, cfg.stack.taps) = (false, vec![1, 2]);
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let tap_g = stepper::<Norm, Swiglu>(&cfg);
    let dg = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 2, 64));
    let [[ts0, ts1], [tc0, tc1]] = loopback_links();
    let [[ds0, ds1], _] = loopback_links();
    std::thread::scope(|sc| {
        let f = sc.spawn(|| {
            let (mut t1, mut d1) =
                open_tp_dflash(&tap_g, &dg, &full, &settings, false, [ts1, tc1, ds1]);
            let mut h = SoloDynamicHooks::new(&mut t1, 1, 4);
            h.oom_above = oom_above;
            let mut b = BatchDFlash::new(&mut h, &mut d1).unwrap();
            if reuse {
                assert!(b.reuse());
            }
            on_follower(&mut b);
        });
        let (mut t0, mut d0) = open_tp_dflash(&tap_g, &dg, &full, &settings, true, [ts0, tc0, ds0]);
        let mut h = SoloDynamicHooks::new(&mut t0, 1, 4);
        {
            let mut b = BatchDFlash::new(&mut h, &mut d0)
                .unwrap()
                .with_knobs(|_, name| (name == "headroom_rows").then_some(0));
            if reuse {
                assert!(b.reuse());
            }
            on_leader(&mut b);
        }
        let _ = t0.dismiss();
        f.join().unwrap();
    });
}

fn check_no_room_two(err: tessera_engine_hooks::Error, side: &str) {
    assert!(
        matches!(
            err,
            tessera_engine_hooks::Error::Kept(tessera_kv::Error::NoRoom(2))
        ),
        "{side} err: {err:?}"
    );
}

fn drain_kept_tokens(rx: std::sync::mpsc::Receiver<Event>) -> (usize, Vec<u32>) {
    let (mut kept, mut got) = (0, Vec::new());
    for ev in rx.try_iter() {
        match ev {
            Event::Kept(n) => kept = n,
            Event::Token(id) => got.push(id),
            _ => {}
        }
    }
    (kept, got)
}

pub fn tp_rollback_slot_order() {
    run_tp_dflash_pair(
        Some(1),
        false,
        |b| {
            check_no_room_two(b.follow().unwrap_err(), "rank1");
            let k = b.core.kept.as_mut().unwrap();
            assert_eq!((k.pool_pages(), k.is_idle()), (1, true));
            assert_eq!(k.admit(&[3, 4], 0), Some((0, 0)));
        },
        |b| {
            for _ in 0..2 {
                b.submit(req(&[3, 4], 2), Box::new(|_| true));
            }
            check_no_room_two(b.step().unwrap_err(), "rank0");
            let k = b.core.kept.as_mut().unwrap();
            assert_eq!((k.pool_pages(), k.is_idle()), (1, true));
            assert_eq!(k.admit(&[3, 4], 0), Some((0, 0)));
        },
    );
}

/// TP resize rollback and growth keep prefix reuse aligned.
pub fn tp_reuse_rollback() {
    let settings = host_settings();
    let mut cfg = Config::toy(2, 64);
    (cfg.tied, cfg.stack.taps) = (false, vec![1, 2]);
    let tap_g = stepper::<Norm, Swiglu>(&cfg);
    let mut base = Engine::open(tap_g.clone(), 64, &Recipe::default(), &settings).unwrap();
    base.load(&float_weights(&tap_g, 277)).unwrap();
    let want = gen_ids(&mut base, req(&[3, 4, 5], 2));
    let capture = |tx: std::sync::mpsc::Sender<Event>| {
        Box::new(move |ev: Event| {
            let _ = tx.send(ev);
            true
        })
    };

    // Part 1: warm reuse survives follower OOM rollback and retry.
    run_tp_dflash_pair(
        Some(1),
        true,
        |b| {
            check_no_room_two(b.follow().unwrap_err(), "rank1");
            let k = b.core.kept.as_ref().unwrap();
            assert_eq!((k.pool_pages(), k.totals().pool.kept_runs), (1, 1));
            assert_eq!(k.clone().admit(&[3, 4, 5], 2), Some((0, 2)));
            b.follow().unwrap();
        },
        |b| {
            b.submit(req(&[3, 4], 1), Box::new(|_| true));
            while b.step().unwrap() {}
            assert_eq!(b.core.kept.as_ref().unwrap().totals().pool.kept_runs, 1);
            for _ in 0..2 {
                b.submit(req(&[3, 4, 5], 2), Box::new(|_| true));
            }
            check_no_room_two(b.step().unwrap_err(), "rank0");
            assert!(b.core.waiting.is_empty());
            let k = b.core.kept.as_ref().unwrap();
            assert_eq!((k.pool_pages(), k.totals().pool.kept_runs), (1, 1));
            assert_eq!(k.clone().admit(&[3, 4, 5], 2), Some((0, 2)));
            let (tx, rx) = channel();
            b.submit(req(&[3, 4, 5], 2), capture(tx));
            while b.step().unwrap() {}
            assert_eq!(drain_kept_tokens(rx), (2, want.clone()));
        },
    );

    // Part 2: warm reuse stays aligned across happy-path TP growth.
    run_tp_dflash_pair(
        None,
        true,
        |b| b.follow().unwrap(),
        |b| {
            b.submit(req(&[3, 4], 1), Box::new(|_| true));
            while b.step().unwrap() {}
            let (tx0, rx0) = channel();
            let (tx1, rx1) = channel();
            b.submit(req(&[3, 4, 5], 2), capture(tx0));
            b.submit(req(&[3, 4, 5], 2), capture(tx1));
            while b.step().unwrap() {}
            assert_eq!(drain_kept_tokens(rx0), (2, want.clone()));
            assert_eq!(drain_kept_tokens(rx1), (2, want.clone()));
        },
    );
}

/// Failed DFly prefill growth releases runs and returns NoRoom.
pub fn dfly_prefill_no_leak() {
    let settings = host_settings();
    let (plain_g, tap_g, dfly_g, dcfg) = dfly_graphs(2, 32);
    let tw = float_weights(&plain_g, 263);
    let dw = float_weights(&dfly_g, 269);
    let p0: Vec<u32> = (0..13).map(|i| ((i * 3) % 13) + 1).collect();
    let pr = Recipe {
        kept: &tessera_lower::kept::PAGED16,
        ..Recipe::default()
    };
    let mut target = Engine::open(tap_g, 32, &pr, &settings).unwrap();
    target.load(&tw).unwrap();
    let mut drafter = open_dfly(dfly_g, dcfg.mask_token, &pr, &settings, &dw);
    drafter.lanes_mut().unwrap().set_pool(1);

    for (cap, lp, chunk) in [
        (4usize, None, 32usize),
        (1, None, 32),
        (1, Some(1), 32),
        (4, Some(1), 32),
        (4, None, 8),
    ] {
        let mut hooks = SoloDynamicHooks::new(&mut target, 1, cap);
        hooks.oom_above = Some(1);
        let mut batch = BatchDfly::new(&mut hooks, &mut drafter)
            .unwrap()
            .with_prefill_chunk(chunk);

        // Control request succeeds before and after failed growth.
        let mk_ctrl = || {
            let mut r = req(&p0[..4], 2);
            r.prompt_logprobs = lp;
            r
        };
        batch.submit(mk_ctrl(), Box::new(|_| true));
        assert!(batch.step().unwrap());
        let k = batch.core.kept.as_ref().unwrap();
        assert!(!batch.busy() && batch.active.is_empty() && batch.prefilling.is_empty());
        assert_eq!(k.totals().pool.live_runs, 0);
        assert!(k.is_idle());

        // 13-token prompt with draft_k=3 fails page-2 growth cleanly.
        let mut big = req(&p0[..13], 3);
        big.prompt_logprobs = lp;
        batch.submit(big, Box::new(|_| true));
        let err = loop {
            match batch.step() {
                Ok(true) => continue,
                Ok(false) => panic!("expected NoRoom for cap={cap} lp={lp:?} chunk={chunk}"),
                Err(e) => break e,
            }
        };
        assert!(
            matches!(
                err,
                tessera_engine_hooks::Error::Kept(tessera_kv::Error::NoRoom(_))
            ),
            "cap={cap} lp={lp:?} chunk={chunk} err={err:?}"
        );
        let k = batch.core.kept.as_ref().unwrap();
        assert!(!batch.busy() && batch.active.is_empty() && batch.prefilling.is_empty());
        assert_eq!(k.totals().pool.live_runs, 0);
        assert!(k.is_idle());

        // Subsequent control request still succeeds with zero leaked runs.
        batch.submit(mk_ctrl(), Box::new(|_| true));
        assert!(batch.step().unwrap());
        let k = batch.core.kept.as_ref().unwrap();
        assert!(!batch.busy() && batch.active.is_empty() && batch.prefilling.is_empty());
        assert_eq!(k.totals().pool.live_runs, 0);
        assert!(k.is_idle());
    }
}
