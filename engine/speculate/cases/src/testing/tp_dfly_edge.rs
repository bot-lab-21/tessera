//! Edge-case regression tests for DFly capped pools and peer context.
use super::drive::{Lockstep, Solo};
use super::ranks;
use super::tp_kv_grow::{
    DflyTp, dflash_pair, dflash_rank, dfly_graphs, dfly_pair, dfly_pair_ext, dfly_rank, done_sink,
    greedy, load_dfly, lockstep, mtp_pair, mtp_rank, open_target, paged_recipe, ramp, rejects,
    run_dfly_tp, tier,
};
use crate::testing::run_all;
use tessera_engine::testing::{
    collect_ids, float_weights, gen_ids, host_settings, image, open_on, req, two_place,
};
use tessera_engine::{Engine, Event, Graph, Recipe, Request, Settings};
use tessera_engine_hooks::{Error, Hooks, TapsIn};
use tessera_graph::DType;
use tessera_models::hy4::Config;
use tessera_run::{Error as RunError, Sum};
use tessera_speculate::{
    BatchMtp, DflyDrafter, DflySpeculate, Drafter, MtpDrafter, MtpSpeculate, SlotDraft, SpecLen,
    SpecStats, Speculate,
};
use tessera_speculate_flash::{BatchDFlash, BatchDfly};
/// Token ids of an answer and whether it finished.
fn toks_done(evs: &[Event]) -> (Vec<u32>, bool) {
    let done = evs.iter().any(|e| matches!(e, Event::Done(_)));
    (collect_ids(evs), done)
}
/// Runs one DFly request and returns tokens and completion.
fn run_one(b: &mut BatchDfly<'_>, ask: Request) -> (Vec<u32>, bool) {
    toks_done(&run_all(b, vec![ask])[0])
}
/// 2-rank capped 1-page `BatchDfly` finishes fitting tokens without aborting.
pub fn dfly_capped_fits_final() {
    let (plain_g, tg, dg, dcfg) = dfly_graphs();
    let (p13, p12) = (ramp(13, 1), ramp(12, 2));
    let mut base = open_plain(&plain_g, 64, &Recipe::default(), &Settings::default(), 7);
    let want_a = gen_ids(&mut base, req(&p13, 1));
    let want_b = gen_ids(&mut base, req(&p12, 2));
    let want_c = gen_ids(&mut base, req(&p12, 4));
    let mk_stop = || {
        let mut r = req(&p12, 3);
        r.stop = vec![want_c[1]];
        r
    };
    let want_d = gen_ids(&mut base, mk_stop());
    let tp = DflyTp {
        pool: Some(1),
        cap: Some(1),
        reuse: [true; 2],
        drift: false,
    };
    let ((got_a, got_b, got_c, got_d), _, _, f_res, _, _) =
        run_dfly_tp((&tg, &dg, dcfg.mask_token), tp, |b| {
            let a = run_one(b, req(&p13, 1));
            let bb = run_one(b, req(&p12, 2));
            let c = run_one(b, req(&p12, 4));
            // Prefill drafts, then stop hits ended NoRoom on verify.
            let d = run_one(b, mk_stop());
            assert!(!b.step().unwrap(), "finished slots must retire");
            (a, bb, c, d)
        });
    f_res.unwrap();
    assert_eq!(got_a, (want_a, true));
    assert_eq!(got_b, (want_b, true));
    assert_eq!(got_d, (want_d, true));
    assert_eq!(got_c, (want_c, true));
}
fn open_plain(g: &Graph, ctx: usize, r: &Recipe, s: &Settings, seed: u64) -> Engine {
    let mut e = Engine::open(g.clone(), ctx, r, s).unwrap();
    e.load(&float_weights(g, seed)).unwrap();
    e
}
fn open_local_dfly(g: &Graph, ctx: usize, mask: u32, r: &Recipe, s: &Settings) -> DflyDrafter {
    let mut dr = DflyDrafter::open(g.clone(), ctx, mask, r, s).unwrap();
    load_dfly(&mut dr, &float_weights(g, 19));
    dr
}
/// Larger DFly peer context stays within mapped `max_ctx` pages.
pub fn dfly_peer_larger_context() {
    let (plain_g, tg, dg, dcfg) = dfly_pair_ext(64, 128, false);
    let p8 = ramp(8, 3);
    let want_p8 = greedy(&plain_g, 7, &Settings::default(), [req(&p8, 6)]).remove(0);
    let (recipe, settings) = (paged_recipe(), host_settings());
    let mut te = open_plain(&tg, 64, &recipe, &settings, 7);
    let mut dr = open_local_dfly(&dg, 128, dcfg.mask_token, &recipe, &settings);
    let mut non_greedy = req(&ramp(64, 1), 1);
    non_greedy.sampling.temperature = 0.7;
    non_greedy.sampling.seed = Some(42);
    let mut b = BatchDfly::new(&mut te, &mut dr).unwrap();
    assert!(b.reuse());
    // Concurrent slot 0 catches unmapped page-4 aliasing.
    let (cap0, cb0) = done_sink();
    let (cap1, cb1) = done_sink();
    b.submit(req(&p8, 6), cb0);
    b.submit(non_greedy, cb1);
    while b.step().unwrap() {}
    let ((t0, d0), (t1, d1)) = (cap0.lock().unwrap().clone(), cap1.lock().unwrap().clone());
    assert!(d0 && d1 && t1.len() == 1 && t0 == want_p8);
}
/// Dense DFly batches split activations exceeding aggregate drafter context.
pub fn dfly_batch_chunks_ctx() {
    let (plain_g, tg, dg, dcfg) = dfly_pair_ext(128, 64, false);
    let p0 = ramp(40, 1);
    let p1: Vec<u32> = (0..40).map(|i| ((i * 3 + 1) % 7) + 1).collect();
    let mut base = open_plain(&plain_g, 128, &Recipe::default(), &Settings::default(), 7);
    let (want0, want1) = (
        gen_ids(&mut base, req(&p0, 4)),
        gen_ids(&mut base, req(&p1, 4)),
    );
    let (recipe, settings) = (Recipe::default(), host_settings());
    let mut te = open_plain(&tg, 128, &recipe, &settings, 7);
    let mut dr = open_local_dfly(&dg, 64, dcfg.mask_token, &recipe, &settings);
    let mut b = BatchDfly::new(&mut te, &mut dr)
        .unwrap()
        .with_prefill_chunk(128);
    let got = run_all(&mut b, vec![req(&p0, 4), req(&p1, 4)]);
    for (evs, want) in got.iter().zip([want0, want1]) {
        assert_eq!(toks_done(evs), (want, true));
    }
}
/// Chunked DFly prefill preserves the last real KV row.
pub fn dfly_chunk_feed_tail() {
    let (plain_g, tg, dg, dcfg) = dfly_graphs();
    let p0 = ramp(12, 1);
    let mut p1 = p0[..8].to_vec();
    p1.extend_from_slice(&[6, 5, 4, 3]);
    let asks = || [req(&p0, 4), req(&p1, 4)];
    let want = greedy(&plain_g, 7, &Settings::default(), asks());
    let (recipe, settings) = (paged_recipe(), host_settings());
    let mut te = open_plain(&tg, 64, &recipe, &settings, 7);
    let mut dr = open_local_dfly(&dg, 64, dcfg.mask_token, &recipe, &settings);
    let mut b = BatchDfly::new(&mut te, &mut dr)
        .unwrap()
        .with_prefill_chunk(8);
    assert!(b.reuse());
    for (ask, want) in asks().into_iter().zip(want) {
        assert_eq!(run_one(&mut b, ask), (want, true));
    }
}
/// Multi-slot shared paged DFlash peers are rejected at open.
pub fn dflash_rejects_shared() {
    let (tg, dg) = dflash_pair();
    let mut recipe = paged_recipe();
    recipe.share_kept(64);
    let settings = host_settings();
    let mut te = open_plain(&tg, 64, &recipe, &settings, 197);
    let mut dr = Drafter::open(dg.clone(), 64, 4, 0, &recipe, &settings).unwrap();
    dr.load(&float_weights(&dg, 199)).unwrap();
    assert!(matches!(
        BatchDFlash::new(&mut te, &mut dr),
        Err(Error::Rows)
    ));
    assert!(matches!(Speculate::new(&mut te, &mut dr), Err(Error::Rows)));
}
/// Host taps for one 4-row synced drafter run.
fn run_taps(te: &mut Engine, dr: &mut Drafter) -> Result<(), Error> {
    let taps = vec![0.1f32; 4 * dr.tap_width()];
    let w = dr.draft_wants();
    dr.run_taps_synced(te, 0, 1, 4, 0, TapsIn::Host(&taps), w)
        .map(drop)
}
/// 2-rank sharded DFlash and Engine unembed prep votes avoid deadlock.
pub fn tp_prep_vote_paths() {
    let (tg, dg) = dflash_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let opts = (&recipe, &recipe, &settings);
    let (lead, fol) = ranks(
        |_, s, c| dflash_rank((&tg, &dg), (197, Some(199)), opts, (s, c)),
        |(te, dr)| {
            let d_res = run_taps(te, dr);
            let hid = vec![0.1f32; dr.tap_width() / 2];
            (
                d_res,
                Hooks::pick_hidden_ext(te, None, Some(&hid), 1, None, false),
            )
        },
        |(te, dr)| {
            dr.runner_mut().base_mut().budget = Some(1);
            let d_err = run_taps(te, dr);
            // Rank-local host-width mismatch before unembed submit.
            let t_err = Hooks::pick_hidden_ext(te, None, Some(&[0.0]), 1, None, false);
            (d_err.is_err(), t_err.is_err())
        },
    );
    assert!(fol.0 && fol.1);
    assert!(matches!(
        lead.0,
        Err(Error::Run(RunError::OverBudget { .. }))
    ));
    assert!(lead.1.is_err());
}
/// Solo DFly and MTP map shared pages, rejecting tiered.
pub fn solo_rejects_shared() {
    let (plain_g, tg, dg, dcfg) = dfly_graphs();
    let prompt = ramp(20, 1);
    let want = greedy(&plain_g, 7, &Settings::default(), [req(&prompt, 4)]).remove(0);
    let mut recipe = paged_recipe();
    recipe.share_kept(64);
    let settings = host_settings();
    let mut te = open_plain(&tg, 64, &recipe, &settings, 7);
    let mut dr = open_local_dfly(&dg, 64, dcfg.mask_token, &recipe, &settings);
    let toks = DflySpeculate::new(&mut te, &mut dr)
        .unwrap()
        .ids(req(&prompt, 4));
    assert_eq!(toks, want);
    assert_solo_tiered_rejected(&recipe, &settings, false);
}
fn assert_solo_tiered_rejected(recipe: &Recipe, settings: &Settings, on_target: bool) {
    let tiered = |lanes: Option<&mut tessera_engine_hooks::Lanes>| {
        let lanes = lanes.unwrap();
        let p = lanes.pages();
        tier(lanes, p);
    };
    let (_, tg, dg, dcfg) = dfly_graphs();
    let mut te = Engine::open(tg, 64, recipe, settings).unwrap();
    let mut dr = DflyDrafter::open(dg, 64, dcfg.mask_token, recipe, settings).unwrap();
    tiered(if on_target {
        te.lanes_mut()
    } else {
        dr.lanes_mut()
    });
    assert!(matches!(
        DflySpeculate::new(&mut te, &mut dr),
        Err(Error::Rows)
    ));
    let (mtp_tg, mtp_dg) = mtp_pair();
    let mut m_te = Engine::open(mtp_tg, 64, recipe, settings).unwrap();
    let mut m_dr = MtpDrafter::open(mtp_dg, 64, recipe, settings).unwrap();
    tiered(if on_target {
        m_te.lanes_mut()
    } else {
        m_dr.lanes_mut()
    });
    assert!(matches!(
        MtpSpeculate::new(&mut m_te, &mut m_dr, 2),
        Err(Error::Rows)
    ));
}
/// Ranked overlap stays off and mismatched layouts reject symmetrically.
pub fn tp_overlap_and_layout() {
    let (tg, dg) = dflash_pair();
    let settings = host_settings();
    let paged = paged_recipe();
    let dense = Recipe::default();
    let open = |rank, s: tessera_engine::comm::Sockets, c: tessera_engine::comm::Sockets| {
        let o = (&dense, &settings);
        let dr = Drafter::open_ranked(dg.clone(), 64, 4, 0, o, two_place(false), Box::new(s), None)
            .unwrap();
        let ov = dr.supports_overlap();
        let bad_r = if rank == 0 { &dense } else { &paged };
        let bad = Drafter::open_ranked(
            dg.clone(),
            64,
            4,
            0,
            (bad_r, &settings),
            two_place(false),
            Box::new(c),
            None,
        );
        (dr, (ov, bad.is_err()))
    };
    let (l, f) = ranks(open, |r| r.1, |r| r.1);
    assert!(!l.0 && !f.0 && l.1 && f.1);
    // Isolated vs shared capturable grid agreement across ranks.
    struct CapSum;
    impl Sum for CapSum {
        fn sum(&mut self, _: u64, _: u64, _: usize, _: DType) -> Result<(), RunError> {
            Ok(())
        }
        fn capturable(&self) -> bool {
            true
        }
    }
    let open_iso = |rank, s: tessera_engine::comm::Sockets, c: tessera_engine::comm::Sockets| {
        let o = (&dense, &settings);
        let d_iso = Drafter::open_ranked(
            dg.clone(),
            64,
            4,
            0,
            o,
            two_place(false),
            Box::new(s),
            Some(Box::new(CapSum)),
        )
        .unwrap();
        let [g0, _g1] = Drafter::share_sum(Box::new(CapSum));
        let grid: Box<dyn Sum> = if rank == 0 { Box::new(CapSum) } else { g0 };
        let bad = Drafter::open_ranked(
            dg.clone(),
            64,
            4,
            0,
            o,
            two_place(false),
            Box::new(c),
            Some(grid),
        );
        (
            d_iso.has_isolated_comm(),
            d_iso.prep_crosses(),
            bad.is_err(),
        )
    };
    let (il, ir) = ranks(open_iso, |r| *r, |r| *r);
    assert_eq!((il, ir), ((true, false, true), (true, false, true)));
    super::tp_rank_abort::check_ranked_tap_overlap();
    // Sampled BatchDFlash prefill agrees taps on non-fast-greedy path.
    let opts = (&dense, &dense, &settings);
    let (got, f) = ranks(
        |_, s, c| dflash_rank((&tg, &dg), (197, Some(199)), opts, (s, c)),
        |(te, dr)| {
            let mut b = BatchDFlash::new(te, dr).unwrap();
            let mut r = req(&[1, 2, 3, 4, 1, 2, 3, 4], 4);
            r.logprobs = Some(1);
            let (cap, cb) = done_sink();
            b.submit(r, cb);
            while b.step().unwrap() {}
            drop(b);
            let _ = te.dismiss();
            cap.lock().unwrap().clone()
        },
        |(te, dr)| BatchDFlash::new(te, dr).unwrap().follow(),
    );
    f.unwrap();
    assert!(got.1 && got.0.len() == 4);
}
/// Asymmetric pre-runner open failure exits both ranks cleanly.
pub fn tp_open_early_err() {
    let (mtp_tg, mtp_dg) = mtp_pair();
    let (dense, settings) = (Recipe::default(), host_settings());
    let open = |rank, s, c: tessera_engine::comm::Sockets| {
        let [ts, ds] = Drafter::share_transport(Box::new(s));
        let te = open_target(&mtp_tg, 197, (&dense, &settings), ts, Box::new(c));
        let ctx = if rank == 0 { 1 } else { 64 };
        let o = (&dense, &settings);
        let res = MtpDrafter::open_ranked(mtp_dg.clone(), ctx, o, two_place(false), ds);
        (te, res.map(drop))
    };
    let (lead, fol) = ranks(
        open,
        |(te, res)| {
            let _ = te.dismiss();
            std::mem::replace(res, Ok(()))
        },
        |(te, res)| {
            let ok = matches!(res, Err(Error::Run(RunError::RankOrder)));
            let _ = te.follow();
            ok
        },
    );
    assert!(matches!(lead, Err(Error::Rows)));
    assert!(fol);
}
/// Solo MTP skips tail prefill when prompt exceeds mapped pages.
pub fn solo_mtp_prompt_cap() {
    let (mtp_tg, mtp_dg) = mtp_pair();
    let settings = host_settings();
    let dense = Recipe::default();
    let prompt = ramp(40, 1);
    let want = greedy(&mtp_tg, 23, &settings, [req(&prompt, 4)]).remove(0);
    let mut recipe = paged_recipe();
    recipe.share_kept(32);
    let mut te = open_plain(&mtp_tg, 64, &dense, &settings, 23);
    let mut dr = MtpDrafter::open(mtp_dg.clone(), 32, &recipe, &settings).unwrap();
    dr.load(&float_weights(&mtp_dg, 29)).unwrap();
    dr.lanes_mut().unwrap().set_pool(2);
    assert_eq!(dr.lanes().unwrap().pages() * dr.lanes().unwrap().page, 32);
    let (evs, stats) = MtpSpeculate::new(&mut te, &mut dr, 2)
        .unwrap()
        .answer(req(&prompt, 4));
    assert_eq!(collect_ids(&evs), want);
    assert_eq!(stats.drafted, 0);
}
/// Grid whose trailing `check()` fails after all crossings finish.
struct FailCheckSum(bool);
impl Sum for FailCheckSum {
    fn sum(&mut self, _: u64, _: u64, _: usize, _: DType) -> Result<(), RunError> {
        Ok(())
    }
    fn check(&mut self) -> Result<(), RunError> {
        if self.0 {
            Err(RunError::Sizing)
        } else {
            Ok(())
        }
    }
}
/// Rank-1 post-cross submit failure exits both ranks without deadlock.
pub fn tp_submit_fail_sync() {
    let t0 = std::time::Instant::now();
    let (mtp_tg, mtp_dg) = mtp_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let open = |rank, s, c| {
        let [ts, ds] = Drafter::share_transport(Box::new(s));
        let mut place = two_place(false);
        place.grid = Some(Box::new(FailCheckSum(rank == 1)));
        let mut te = Engine::open_ranked(
            mtp_tg.clone(),
            64,
            (&recipe, &settings),
            place,
            ts,
            Box::new(c),
        )
        .unwrap();
        te.load(&float_weights(&mtp_tg, 23)).unwrap();
        let o = (&recipe, &settings);
        let mut dr = MtpDrafter::open_ranked(mtp_dg.clone(), 64, o, two_place(false), ds).unwrap();
        dr.load(&float_weights(&mtp_dg, 29)).unwrap();
        (te, dr)
    };
    let [lead, fol] = lockstep(open, req(&[1, 2, 3, 4], 2), |(te, dr), r| {
        BatchMtp::new(te, dr, 2).unwrap().lockstep(r)
    });
    assert!(matches!(fol, Err(Error::Run(RunError::Sizing))), "{fol:?}");
    assert!(
        matches!(lead, Err(Error::Run(RunError::RankOrder))),
        "{lead:?}"
    );
    // Also cover drafter `exec_entry_with` post-cross submit failure.
    let (tg, dg) = dflash_pair();
    let open = |rank, s, c| {
        let [ts, ds] = Drafter::share_transport(Box::new(s));
        let te = open_target(&tg, 197, (&recipe, &settings), ts, Box::new(c));
        let grid: Option<Box<dyn Sum>> = Some(Box::new(FailCheckSum(rank == 1)));
        let o = (&recipe, &settings);
        let mut dr =
            Drafter::open_ranked(dg.clone(), 64, 4, 0, o, two_place(false), ds, grid).unwrap();
        dr.load(&float_weights(&dg, 199)).unwrap();
        (te, dr)
    };
    let taps = |(te, dr): &mut (Engine, Drafter)| run_taps(te, dr);
    let (d_lead, d_fol) = ranks(open, taps, taps);
    assert!(
        matches!(d_fol, Err(Error::Run(RunError::Sizing))),
        "{d_fol:?}"
    );
    assert!(
        matches!(d_lead, Err(Error::Run(RunError::RankOrder))),
        "{d_lead:?}"
    );
    assert!(t0.elapsed().as_secs() < 5);
}
/// Solo DFly TP visual request avoids duplicate SET_VISUAL broadcasts.
pub fn tp_dfly_solo_visual() {
    let (plain_g, tg, dg, dcfg) = dfly_pair_ext(64, 64, true);
    let emb = (0..2 * dcfg.hidden).map(|i| if i % 2 == 0 { 2.5 } else { -1.5 });
    let vis = image(1, [1, 2], emb.collect());
    let mk_vis = || {
        let mut r = req(&[2, 9, 9, 4, 1, 3], 4);
        r.visual = Some(vis.clone());
        r
    };
    let mk_txt = || req(&[2, 5, 6, 4], 3);
    let (recipe, settings) = (Recipe::default(), host_settings());
    let want = greedy(&plain_g, 7, &settings, [mk_vis(), mk_txt()]);
    let (got, f) = ranks(
        |_, s, c| dfly_rank((&tg, &dg, dcfg.mask_token), (&recipe, &settings), (s, c)),
        |(te, dr)| {
            let mut s = DflySpeculate::new(te, dr).unwrap();
            let got = vec![s.ids(mk_vis()), s.ids(mk_txt())];
            drop(s);
            te.dismiss().unwrap();
            got
        },
        |(te, dr)| DflySpeculate::new(te, dr).unwrap().follow(),
    );
    f.unwrap();
    assert_eq!(got, want);
}
/// Solo speculative wrappers reject tiered targets at new and runtime.
pub fn solo_target_tiered() {
    let mut recipe = paged_recipe();
    recipe.share_kept(64);
    let settings = host_settings();
    assert_solo_tiered_rejected(&recipe, &settings, true);
    // Single-rank tiered targets fail at solo `Speculate::new`.
    let (d_tg, d_dg) = dflash_pair();
    let dense = Recipe::default();
    let mut d_te = Engine::open(d_tg, 64, &recipe, &settings).unwrap();
    let mut d_dr = Drafter::open(d_dg, 64, 4, 0, &dense, &settings).unwrap();
    let tp = d_te.lanes().unwrap().pages();
    tier(d_te.lanes_mut().unwrap(), tp);
    assert!(matches!(
        Speculate::new(&mut d_te, &mut d_dr),
        Err(Error::Rows)
    ));
}
/// Solo MTP depth and post-open DFlash settings agree across ranks.
pub fn tp_solo_cfg_agree() {
    let (mtp_tg, mtp_dg) = mtp_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let open = |_, s, c| mtp_rank((&mtp_tg, &mtp_dg), (23, 29), (&recipe, &settings), (s, c));
    let res = lockstep(open, req(&[1, 2, 3, 4], 2), |(te, dr), r| {
        let depth = if r.is_some() { 2 } else { 1 };
        MtpSpeculate::new(te, dr, depth).unwrap().lockstep(r)
    });
    rejects!(res, Error::Rows);
    // Post-open DFlash `set_stage_cap` mismatch exits both ranks cleanly.
    let (tg, dg) = dflash_pair();
    let opts = (&recipe, &recipe, &settings);
    let open = |rank, s, c| {
        let (te, mut dr) = dflash_rank((&tg, &dg), (197, Some(199)), opts, (s, c));
        dr.set_stage_cap(if rank == 0 { 64 } else { 0 });
        (te, dr)
    };
    let res = lockstep(open, req(&[1, 2, 3, 4], 2), |(te, dr), r| {
        Speculate::new(te, dr).unwrap().lockstep(r)
    });
    rejects!(res, Error::Rows);
}
/// Unequal solo target context and permuted D2T reject symmetrically.
pub fn tp_solo_preflight() {
    let t0 = std::time::Instant::now();
    let (tg, dg) = dflash_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let open = |rank, s, c| {
        let [ts, ds] = Drafter::share_transport(Box::new(s));
        let ctx = if rank == 0 { 64 } else { 32 };
        let o = (&recipe, &settings);
        let mut te =
            Engine::open_ranked(tg.clone(), ctx, o, two_place(false), ts, Box::new(c)).unwrap();
        te.load(&float_weights(&tg, 197)).unwrap();
        let mut dr =
            Drafter::open_ranked(dg.clone(), 64, 4, 0, o, two_place(false), ds, None).unwrap();
        dr.load(&float_weights(&dg, 199)).unwrap();
        (te, dr)
    };
    let res = lockstep(open, req(&ramp(33, 1), 2), |(te, dr), r| {
        Speculate::new(te, dr).unwrap().lockstep(r)
    });
    rejects!(res, Error::Rows);
    // Equal-length permuted D2T tables reject in solo preflight.
    super::tp_solo_edge::assert_d2t_perm_rejected(true);
    assert!(t0.elapsed().as_secs() < 5);
}

pub fn dfly_open_pair(
    g: (Graph, Graph),
    c: (usize, u32, u64, u64),
    o: (&Recipe, &Settings),
) -> (Engine, DflyDrafter) {
    let ((tg, dg), (ctx, mask, ts, ds), (r, s)) = (g, c, o);
    let te = open_on(tg, None, (ctx, r, s), (ts, false));
    let mut dr = DflyDrafter::open(dg.clone(), ctx, mask, r, s).unwrap();
    load_dfly(&mut dr, &float_weights(&dg, ds));
    (te, dr)
}
pub fn dfly_batch<'a>(t: &'a mut Engine, d: &'a mut DflyDrafter, k: usize) -> BatchDfly<'a> {
    BatchDfly::new(t, d)
        .unwrap()
        .with_spec_len(SpecLen::fixed(k))
        .with_prefill_chunk(4)
}
fn dfly_one(b: &mut BatchDfly<'_>, q: Request) -> Vec<Event> {
    run_all(b, vec![q]).remove(0)
}
pub fn dfly_solo_ids(spec: &mut DflySpeculate<'_>, p: &[u32], max: usize) -> Vec<u32> {
    let mut out = vec![];
    spec.generate(req(p, max), &mut |ev| {
        if let Event::Token(t) = ev {
            out.push(t);
        }
        true
    })
    .unwrap();
    spec.settle().unwrap();
    out
}
pub fn dfly_v21_pair(slots: u64) -> (Graph, Graph, Graph, tessera_models::hy4::dfly::DflyConfig) {
    use tessera_models::hy4::{Config, dfly};
    let (p, t, _, mut c) = dfly_pair(Config::hy4_small(), (32, 32), (2048, slots));
    c.fusion = dfly::DflyFusion::Fuse012;
    c.correction = dfly::DflyCorrection::Logit {
        intermediate: c.hidden,
        rank: 8,
        num_slots: Some(3),
    };
    (c.sample_from_anchor, c.confidence) = (true, Some(dfly::DflyConfidence { with_lc: true }));
    (p, t, dfly::stepper(&c), c)
}
fn dfly_adp(k: usize) -> SpecLen {
    SpecLen::adaptive(k, tessera_speculate::CostModel::dflash())
        .with_block_draft()
        .with_fine_levels()
        .with_conf_prior()
        .with_allow_zero()
}
/// Turns two and four reuse turns one and three.
pub fn dfly_batch_reuses() {
    let ((pg, tg, dg, dc), s, first) = (
        dfly_pair(Config::hy4_small_sparse(), (4096, 4096), (8, 2)),
        Settings::default(),
        [1, 3, 5, 7, 9, 11],
    );
    let mut base = open_on(pg, None, (4096, &Recipe::default(), &s), (11, false));
    let ids = gen_ids(&mut base, req(&first, 12));
    let mut asks = vec![(first.to_vec(), 12), ([&first[..], &ids, &[9]].concat(), 4)];
    let mut want = super::greedy_answers(&mut base, &asks);
    let cut = want[0][..5].to_vec();
    let next = ([&first[..], &cut, &[9]].concat(), 4);
    want.extend([cut, gen_ids(&mut base, req(&next.0, 4))]);
    asks.extend([(first.to_vec(), 12), next]);
    for (is_paged, r) in [(false, Recipe::default()), (true, paged_recipe())] {
        let (mut te, mut dr) = dfly_open_pair(
            (tg.clone(), dg.clone()),
            (4096, dc.mask_token, 11, 38),
            (&r, &s),
        );
        assert_eq!(
            (te.lanes().is_some(), dr.lanes().is_none()),
            (is_paged, true)
        );
        assert!(tessera_speculate::dfly_ring_slack(&dr) < usize::MAX);
        let mut b = dfly_batch(&mut te, &mut dr, dc.draft_k as usize);
        assert!(b.reuse());
        let mut kept = Vec::new();
        for (n, ((p, max), w)) in asks.iter().zip(&want).enumerate() {
            let stop = want[0][5..6].repeat(usize::from(n == 2));
            let evs = dfly_one(
                &mut b,
                Request {
                    stop,
                    ..req(p, *max)
                },
            );
            assert_eq!(&collect_ids(&evs), w);
            kept.push(super::kept_count(&evs));
            assert!(n != 2 || matches!(&evs[evs.len() - 2], Event::Spec { accepted: 1.., .. }));
        }
        assert_eq!(kept, [0, 17, 4, 11]);
        if is_paged {
            let other = [2, 4, 6, 8, 10, 12];
            let oe = run_all(&mut b, vec![req(&other, 6), req(&asks[1].0, 4)]);
            assert_eq!(
                [collect_ids(&oe[0]), collect_ids(&oe[1])],
                [gen_ids(&mut base, req(&other, 6)), want[1].clone()]
            );
            assert!(super::kept_count(&oe[1]) >= 4);
        }
    }
}
/// A follower whose kept pool picks another slot fails.
pub fn dfly_follower_slot_err() {
    let (_, tg, dg, dc) = dfly_pair(Config::hy4_small(), (32, 32), (2048, 2));
    let (r, s) = (paged_recipe(), Settings::default());
    let mut te = open_on(tg, None, (32, &r, &s), (7, false));
    let mut dr = DflyDrafter::open(dg.clone(), 32, dc.mask_token, &r, &s).unwrap();
    let mut b = dfly_batch(&mut te, &mut dr, dc.draft_k as usize);
    b.submit(req(&[1, 3, 5], 4), Box::new(|_| true));
    let adm = SlotDraft::admit_local(&mut b, false).unwrap();
    assert!(matches!(
        SlotDraft::admit(&mut b, adm, true),
        Err(Error::RowPlace)
    ));
    let mut dense = DflyDrafter::open(dg, 32, dc.mask_token, &Recipe::default(), &s).unwrap();
    assert!(!dfly_batch(&mut te, &mut dense, dc.draft_k as usize).reuse());
}
/// Prompt logprobs match plain target across `max_tokens = 0, 1, 2`.
pub fn dfly_prompt_lp() {
    let (pg, tg, dg, dc) = dfly_pair(Config::hy4_small(), (32, 32), (2048, 2));
    let (r, s, p) = (paged_recipe(), Settings::default(), [1, 3, 5, 7, 9, 11]);
    let mk = |max| Request {
        prompt_logprobs: Some(1),
        ..req(&p, max)
    };
    let plps = |evs: &[Event]| -> Vec<f32> {
        evs.iter()
            .flat_map(|e| match e {
                Event::PromptLogprobs(v) => v.iter().map(|x| x.logprob).collect::<Vec<_>>(),
                _ => Vec::new(),
            })
            .collect()
    };
    let mut base = open_on(pg, None, (32, &Recipe::default(), &s), (7, false));
    let mut rb = tessera_engine::Batch::new(&mut base, Box::new(tessera_engine::Fair));
    let refs = [0, 1, 2].map(|m| tessera_engine::testing::answer(&mut rb, mk(m)));
    let (mut te, mut dr) = dfly_open_pair((tg, dg), (32, dc.mask_token, 7, 19), (&r, &s));
    let mut b = dfly_batch(&mut te, &mut dr, dc.draft_k as usize);
    assert!(b.reuse());
    for (max, want) in [0, 1, 2].into_iter().zip(&refs) {
        let got = dfly_one(&mut b, mk(max));
        assert_eq!(
            (collect_ids(&got), super::kept_count(&got)),
            (collect_ids(want), 0)
        );
        let (gp, wp) = (plps(&got), plps(want));
        assert!(gp.len() == p.len() - 1 && gp.iter().zip(&wp).all(|(g, w)| (g - w).abs() < 1e-4));
        if max == 1 {
            let after = dfly_one(&mut b, req(&p, 4));
            assert_eq!(
                (super::kept_count(&after), collect_ids(&after)),
                (0, gen_ids(&mut base, req(&p, 4)))
            );
        }
    }
}
/// DFly v2.1 matches target in fixed, adaptive, and solo-knob modes.
pub fn dfly_v21_matches_target() {
    let ((pg, tg, dg, dc), s, r, p) = (
        dfly_v21_pair(1),
        Settings::default(),
        Recipe::default(),
        [1, 3, 5, 7, 9, 11],
    );
    let want = gen_ids(
        &mut open_on(pg, None, (32, &r, &s), (7, false)),
        req(&p, 10),
    );
    let (mut te, mut dr) = dfly_open_pair((tg, dg), (32, dc.mask_token, 7, 23), (&r, &s));
    assert_eq!(
        (dr.block(), dr.draft_k(), dr.has_conf()),
        (dc.draft_k as usize, dc.draft_k as usize, true)
    );
    let (mut off, def) = (
        tessera_lower::Knobs::default(),
        tessera_lower::Knobs::default(),
    );
    off.parse("spec:draft_mode=1").unwrap();
    for sl in [
        SpecLen::fixed(dc.draft_k as usize),
        dfly_adp(dc.draft_k as usize),
    ] {
        let mut sp = DflySpeculate::new(&mut te, &mut dr)
            .unwrap()
            .with_spec_len(sl)
            .with_knobs(|k, n| off.get(k, n))
            .with_prefill_chunk(4);
        assert_eq!(dfly_solo_ids(&mut sp, &p, 10), want);
        sp.apply_knobs(&def);
        assert_eq!(dfly_solo_ids(&mut sp, &p, 10), want);
    }
}
/// Live knobs work on `BatchDfly` without dropping timing.
pub fn dfly_live_knobs() {
    let parse = |s: &str| {
        let mut k = tessera_lower::Knobs::default();
        s.split_whitespace().for_each(|x| k.parse(x).unwrap());
        k
    };
    let ((pg, tg, dg, dc), (r, s, p)) = (
        dfly_v21_pair(2),
        (paged_recipe(), Settings::default(), [1, 3, 5, 7, 9, 11]),
    );
    let want = gen_ids(
        &mut open_on(pg, None, (32, &Recipe::default(), &s), (7, false)),
        req(&p, 8),
    );
    let (off, tuned, def) = (
        parse("spec:draft_mode=1 spec:suffix_min=0"),
        parse("spec:draft_mode=3 spec:max_k=2 spec:lp_scale=1450 spec:suffix_max=16"),
        tessera_lower::Knobs::default(),
    );
    let (mut te, mut dr) = dfly_open_pair((tg, dg), (32, dc.mask_token, 7, 41), (&r, &s));
    let mut adp = dfly_adp(dc.draft_k as usize);
    for _ in 0..2 {
        adp.observe_draft(2.5);
    }
    let mut b = BatchDfly::new(&mut te, &mut dr)
        .unwrap()
        .with_spec_len(adp)
        .with_knobs(|k, n| off.get(k, n))
        .with_prefill_chunk(4);
    assert!(b.reuse());
    let e0 = dfly_one(&mut b, req(&p, 8));
    assert!(collect_ids(&e0) == want && SpecStats::from_events(&e0).drafted == 0);
    b.apply_knobs(&tuned, Some(4));
    let sl = &b.cfg.spec_len;
    assert_eq!(
        (sl.timing().draft_ms(), sl.max_k(), sl.lp_scale_milli()),
        (Some(2.5), 2, 1450)
    );
    let e1 = dfly_one(&mut b, req(&p, 8));
    assert!(collect_ids(&e1) == want && super::kept_count(&e1) == 0);
    b.apply_knobs(&def, Some(4));
    let e2 = dfly_one(&mut b, req(&p, 8));
    assert!(collect_ids(&e2) == want && SpecStats::from_events(&e2).drafted > 0);
}
/// Pre-window prefill skip preserves ring parity and reuse.
pub fn dfly_window_skip() {
    let ((pg, tg, dg, dc), r, s) = (
        dfly_pair(Config::hy4_small_sparse(), (4096, 4096), (8, 2)),
        Recipe::default(),
        Settings::default(),
    );
    let short_p: Vec<u32> = (0..24).map(|i| (i % 13) + 1).collect();
    let mut base = open_on(pg, None, (4096, &r, &s), (17, false));
    let (want_s, (mut te, mut dr)) = (
        gen_ids(&mut base, req(&short_p, 8)),
        dfly_open_pair((tg, dg), (4096, dc.mask_token, 17, 53), (&r, &s)),
    );
    let cap = dr
        .ring_cap()
        .filter(|_| dr.ring_window() == Some(8))
        .unwrap();
    let mut b = dfly_batch(&mut te, &mut dr, dc.draft_k as usize);
    assert_eq!(collect_ids(&dfly_one(&mut b, req(&short_p, 8))), want_s);
    let long_p: Vec<u32> = (0..(cap + 64)).map(|i| ((i % 13) + 1) as u32).collect();
    let w1 = gen_ids(&mut base, req(&long_p, 6));
    let turn2 = [&long_p[..], &w1, &[5]].concat();
    let w2 = gen_ids(&mut base, req(&turn2, 4));
    let mut b = b.with_prefill_chunk(512);
    assert!(b.reuse());
    assert_eq!(collect_ids(&dfly_one(&mut b, req(&long_p, 6))), w1);
    let ev2 = dfly_one(&mut b, req(&turn2, 4));
    assert!(collect_ids(&ev2) == w2 && super::kept_count(&ev2) >= long_p.len());
    let (_, ts, ds, dcs) = dfly_pair(Config::hy4_small_sparse(), (4096, 4096), (8, 1));
    let (mut tes, mut drs) = dfly_open_pair((ts, ds), (4096, dcs.mask_token, 17, 53), (&r, &s));
    let mut sp = DflySpeculate::new(&mut tes, &mut drs)
        .unwrap()
        .with_spec_len(SpecLen::fixed(dcs.draft_k as usize))
        .with_prefill_chunk(4);
    assert_eq!(dfly_solo_ids(&mut sp, &short_p, 8), want_s);
}
/// Boot warming eliminates cold plan events during batched DFly decode.
pub fn dfly_warm_buckets() {
    let (plain_g, tg, dg, c) = dfly_v21_pair(2);
    let (r, s) = (paged_recipe(), Settings::default());
    let (p0, p1) = ([1, 3, 5, 7, 9, 11], [2, 4, 6, 8]);
    let mut b = open_on(plain_g, None, (32, &Recipe::default(), &s), (7, false));
    let want = [&p0[..], &p1[..]].map(|p| gen_ids(&mut b, req(p, 6)));
    let (mut t, mut d) = dfly_open_pair((tg, dg), (32, c.mask_token, 7, 19), (&r, &s));
    d.warm_buckets(16, &[]).unwrap();
    let c0 = d.cold_events();
    let mut bd = dfly_batch(&mut t, &mut d, c.draft_k as usize);
    let got: [_; 2] = super::run_all(&mut bd, vec![req(&p0, 6), req(&p1, 6)])
        .try_into()
        .unwrap();
    assert_eq!((got.map(|e| collect_ids(&e)), d.cold_events()), (want, c0));
}
/// Full-size Hy4.1 DFly v2.1 lowers fused conf/step_peaks/int8_g64 cleanly.
pub fn dfly_v21_sm121_lower() {
    use tessera_graph::DimName::*;
    use tessera_lower::form::{BF16_FORM, F32_FORM, named};
    use tessera_lower::{Cache, Compute, Device, Pins, Platform, Recipe, kept};
    use tessera_models::hy4::dfly::{DflyConfig, DflyCorrection::Logit, stepper};
    let mut c = DflyConfig::small_v21();
    (c.layers, c.vocab, c.hidden, c.heads, c.intermediate) = (5, 120_832, 3072, 32, 9216);
    (c.q_lora, c.kv_lora, c.nope, c.rope, c.v_head) = (1024, 512, 192, 64, 256);
    (c.draft_k, c.slots, c.window, c.max_context) = (7, 8, 2048, 131_072);
    c.target_kv_layers = vec![25, 29, 33, 37, 41];
    c.correction = Logit {
        intermediate: 3072,
        rank: 128,
        num_slots: Some(7),
    };
    let (g, pg) = (stepper(&c), kept::named("paged").unwrap());
    let (b, m, i8, i4) = ("bf16", "mxfp8", "int8_g64", "int4_g32");
    let mk = |f: [&str; 7]| {
        let mut p = Pins::all(BF16_FORM).kept(BF16_FORM).default_native();
        p.activations = BF16_FORM;
        for s in "q_a q_b kv_a linear_gate o mlp.gate mlp.up mlp.down".split(' ') {
            p = p.pin(&format!("layers.*.{s}"), named(f[0]).unwrap());
        }
        let ks = "layers.*.kv_b mtp_eh_proj lc_gate lc_up lc_down lc_out_proj head";
        for (k, v) in ks
            .split(' ')
            .zip([f[2], f[1], f[3], f[3], f[4], f[5], f[6]])
        {
            p = p.pin(k, named(v).unwrap());
        }
        p.pin("layers.*.sinks", F32_FORM)
            .pin("lc_slot_scale", F32_FORM)
    };
    let dev = |be, arch, pins| {
        let r = Recipe {
            compute: Compute::Bf16,
            pins,
            kept: pg,
            ..Default::default()
        };
        Device::stored(Platform::preset(be, arch).unwrap(), &Default::default())
            .unwrap()
            .with(&r)
    };
    let cnt = |p: &tessera_lower::Plan, x| p.steps.iter().filter(|s| s.kernel.name() == x).count();
    let i4p = mk([i4, m, i8, i4, m, i4, i4]);
    for (pins, stk) in [
        (mk([m, m, b, m, b, b, m]), false),
        (mk([m, m, i8, m, m, b, m]), true),
        (i4p.clone(), true),
        (mk([i4, i4, i8, i4, i4, i4, i4]), true),
    ] {
        let (d, mut ca) = (dev("cuda", "sm_121", pins), Cache::default());
        for (pk, rw) in [(1u64, 7u64), (8, 56)] {
            let sz = [(Seqs, 8), (Rows, rw), (Context, 2048), (Picks, pk)];
            let p = ca.lower(&g, 0, &sz, &d).unwrap();
            assert_eq!(
                (
                    cnt(&p, "cuda_dspark_conf"),
                    cnt(&p, "cuda_dspark_step_peaks"),
                    cnt(&p, "cuda_mm_bf16_narrow")
                ),
                (1, 7, 0)
            );
            assert!(cnt(&p, "block_norm") <= [20, 26][usize::from(pk == 1)]);
            assert!(
                !stk || (cnt(&p, "fast_stacked_lanes") == 5 && cnt(&p, "fast_stacked_wide") == 5)
            );
        }
    }
    let md = dev("metal", "applegpu_g15s", i4p);
    let mp = Cache::default()
        .lower(
            &g,
            0,
            &[(Seqs, 8), (Rows, 7), (Context, 2048), (Picks, 1)],
            &md,
        )
        .unwrap();
    assert_eq!(
        (
            cnt(&mp, "stacked_lanes_int8_g64"),
            cnt(&mp, "stacked_wide_int8_g64")
        ),
        (5, 5)
    );
}
