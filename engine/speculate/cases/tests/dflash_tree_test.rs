//! Distributed tree-verify fallback and multi-slot transition tests.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;
use tessera_engine::comm::Transport;
use tessera_engine::testing::{
    collect_ids, float_weights, host_settings, loopback_links, open_engine, req, two_place,
};
use tessera_engine::{Engine, Event, Recipe};
use tessera_engine_hooks::lanes::Lanes;
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{
    Allowed, Edit, Error, Head, Hooks, Kept, Pick, Row, Rules, TapsBuf, VerifyOut, VisualPrompt,
};
use tessera_graph::Graph;
use tessera_lower::Slot;
use tessera_models::{dflash, mla};
use tessera_run::{Profile, Run};
use tessera_speculate::{BatchDFlash, Drafter};
use tessera_speculate_cases::testing::{open_drafter, sink, target_spec};
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

#[derive(Default)]
struct Spy {
    hits: AtomicUsize,
    calls: AtomicUsize,
    big: AtomicUsize,
    slots: Mutex<Vec<u32>>,
}

struct TreeHooks<'a> {
    inner: &'a mut Engine,
    fault: Option<bool>,
    spy: Arc<Spy>,
}

macro_rules! fwd {
    () => {};
    (fn $n:ident(&self $(, $a:ident: $t:ty)*) -> $r:ty; $($rest:tt)*) => {
        fn $n(&self $(, $a: $t)*) -> $r { Hooks::$n(self.inner $(, $a)*) }
        fwd!($($rest)*);
    };
    (fn $n:ident(&mut self $(, $a:ident: $t:ty)*) -> $r:ty; $($rest:tt)*) => {
        fn $n(&mut self $(, $a: $t)*) -> $r { Hooks::$n(self.inner $(, $a)*) }
        fwd!($($rest)*);
    };
}

impl Hooks for TreeHooks<'_> {
    fwd! {
        fn context(&self) -> usize; fn slots(&self) -> usize; fn words(&self) -> Option<usize>;
        fn edits_fit(&self, n: usize) -> bool; fn stateful(&self) -> bool;
        fn tap_width(&self) -> Option<usize>; fn draft_taps(&self) -> Result<usize, Error>;
        fn draft_vocab_cap(&self) -> Option<usize>; fn rank(&self) -> Option<u32>;
        fn lanes(&self) -> Option<&Lanes>; fn lanes_mut(&mut self) -> Option<&mut Lanes>;
        fn min_pool_pages(&self) -> usize; fn max_pool_pages(&self) -> usize;
        fn resize_kv_pool(&mut self, t: usize) -> Result<usize, Error>; fn runner(&self) -> &dyn Run;
        fn copy_from(&mut self, d: Slot, o: usize, s: u64, b: usize) -> Result<(), Error>;
        fn edited(&self, a: &[&Allowed], e: &[&[Edit]]) -> Result<Head, Error>;
        fn settle(&mut self) -> Result<(), Error>;
        fn told(&mut self, m: &[u8]) -> Result<Option<Vec<u8>>, Error>;
        fn set_slot_visual(&mut self, s: u32, v: Option<VisualPrompt>) -> ();
        fn set_slot_visual_local(&mut self, s: u32, v: Option<VisualPrompt>) -> ();
        fn take_slot_visual_local(&mut self, s: u32) -> Option<VisualPrompt>;
        fn clear_slot_visual_local(&mut self, s: u32) -> ();
        fn has_slot_visual(&self, s: u32) -> bool; fn slot_visual_cut(&self, s: u32, l: usize) -> usize;
        fn take_held(&mut self) -> Option<Profile>; fn sync(&mut self, s: bool, h: u32) -> Result<bool, Error>;
        fn commit(&mut self, r: usize) -> Result<(), Error>; fn commit_rows(&mut self, k: &[bool]) -> Result<(), Error>;
        fn copy_kept_pages(&mut self, p: usize, c: &[tessera_kv::PageCopy], sp: Option<bool>) -> Result<(), Error>;
        fn restore_kv(&mut self, k: Option<&mut Kept>, s: u32, t: &[u32], sk: usize, l: bool) -> Result<usize, Error>;
        fn spill_kv(&mut self, k: Option<&Kept>, s: u32, h: &[u32], l: bool) -> ();
        fn sync_min(&mut self, v: usize) -> Result<usize, Error>;
        fn kv_prefix_local(&self, t: &[u32], s: usize) -> Option<(usize, usize)>;
        fn fill_local(&mut self, r: &[Row]) -> Result<(), Error>; fn step_taps_only(&mut self, r: &[Row]) -> Result<TapsBuf, Error>;
        fn step_verify_rows(&mut self, r: &[Row], p: &[Pick]) -> Result<(VerifyOut, TapsBuf), Error>;
        fn prefill_pick(&mut self, r: &[Row], s: &mut Sampler) -> Result<(u32, TapsBuf), Error>;
        fn logits_local(&mut self, r: &[Row], p: &[u32], t: bool, pk: bool) -> Result<(Vec<f32>, usize, Option<TapsBuf>), Error>;
        fn launch_local(&mut self, r: &[Row], p: &[u32], h: Head, t: bool, pk: bool) -> Result<(Vec<u32>, Option<TapsBuf>), Error>;
        fn pick_last(&mut self, r: &[Row], rl: &Rules, t: bool) -> Result<(u32, Option<TapsBuf>), Error>;
        fn has_tree_verify(&self) -> bool; fn compact_kv(&mut self, s: &[u32], a: &[u32], b: &[u32]) -> Result<(), Error>;
    }
    fn grow_kept(&mut self, kept: &mut Kept, rows: &[Row]) -> Result<(), Error> {
        if let Some(tier_full) = self.fault.filter(|_| rows.len() > 4) {
            self.spy.hits.fetch_add(1, Ordering::SeqCst);
            return Err(if tier_full {
                Error::Kept(tessera_kv::Error::TierFull)
            } else {
                Error::Wire
            });
        }
        Hooks::grow_kept(self.inner, kept, rows)
    }
    fn step_tree_verify(
        &mut self,
        r: &[Row],
        rp: &[u32],
        m: &[u32],
        p: &[Pick],
    ) -> Result<(VerifyOut, TapsBuf), Error> {
        self.spy.calls.fetch_add(1, Ordering::SeqCst);
        if r.len() > 4 {
            self.spy.big.fetch_add(1, Ordering::SeqCst);
        }
        if let Some(first) = r.first() {
            self.spy.slots.lock().unwrap().push(first.slot);
        }
        Hooks::step_tree_verify(self.inner, r, rp, m, p)
    }
}

fn tree_pair(seqs: u64, ctx: u64) -> (Graph, Graph) {
    let mut c = mla::Config::glm53_small();
    (
        c.stack.max_seqs,
        c.stack.max_context,
        c.stack.taps,
        c.tree_verify,
    ) = (seqs, ctx, vec![2], true);
    let spec = target_spec(c.stack.vocab, c.stack.hidden, c.stack.layers, false);
    let mut d = dflash::Config::toy(&spec, 4, 0, seqs, ctx);
    d.target_layers = vec![2];
    d.selector = Some(dflash::SelectorConfig {
        rank: 4,
        top_k: 3,
        svd_rank: None,
    });
    (
        mla::stepper::<mla::RotatedMoe>(&c),
        dflash::stepper::<Norm>(&d),
    )
}

fn tree_knob(cat: &str, name: &str) -> Option<usize> {
    match (cat, name) {
        ("spec", "tree_budget") => Some(8),
        ("spec", "tree_width") => Some(2),
        _ => None,
    }
}

fn open_local((tg, dg): &(Graph, Graph), (ts, ds): (u64, u64)) -> (Engine, Drafter) {
    let (s, r) = (host_settings(), Recipe::default());
    let te = open_engine(tg, &weights(tg, &mut Noise(ts)), 48, &r, &s);
    let dr = open_drafter(dg, &weights(dg, &mut Noise(ds)), 48, 4, 0, &s);
    (te, dr)
}

fn open_tp(
    (tg, dg): &(Graph, Graph),
    (sum, ctl): (Box<dyn Transport>, Box<dyn Transport>),
) -> (Engine, Drafter) {
    let (mut r, s, [ts, ds]) = (
        Recipe::default(),
        host_settings(),
        Drafter::share_transport(sum),
    );
    r.kept = &tessera_lower::kept::PAGED16;
    let mut te = Engine::open_ranked(tg.clone(), 48, (&r, &s), two_place(true), ts, ctl).unwrap();
    te.load(&float_weights(tg, 211)).unwrap();
    let dr_r = (&Recipe::default(), &s);
    let mut dr =
        Drafter::open_ranked(dg.clone(), 48, 4, 0, dr_r, two_place(false), ds, None).unwrap();
    dr.load(&float_weights(dg, 223)).unwrap();
    (te, dr)
}

fn solo_run(g: &(Graph, Graph), seeds: (u64, u64), prompt: &[u32], max: usize) -> Vec<u32> {
    let (mut te, mut dr) = open_local(g, seeds);
    let mut b = BatchDFlash::new(&mut te, &mut dr).unwrap();
    let (tx, rx) = sink();
    b.submit(req(prompt, max), tx);
    while b.step().unwrap() {}
    collect_ids(&rx.try_iter().collect::<Vec<_>>())
}

fn run_tp_fault(tier_full: bool) {
    let (graphs, prompt) = (tree_pair(2, 48), [3u32, 9, 4]);
    let want = solo_run(&graphs, (211, 223), &prompt, 6);
    let (done_tx, done_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let (spy0, spy1) = (Arc::new(Spy::default()), Arc::new(Spy::default()));
        let (g1, spy1_f) = (graphs.clone(), spy1.clone());
        let follower = std::thread::spawn(move || {
            let (mut te, mut dr) = open_tp(&g1, (Box::new(s1), Box::new(c1)));
            let mut h = TreeHooks {
                inner: &mut te,
                fault: Some(tier_full),
                spy: spy1_f,
            };
            BatchDFlash::new(&mut h, &mut dr)
                .unwrap()
                .with_knobs(tree_knob)
                .follow()
        });
        let (mut te, mut dr) = open_tp(&graphs, (Box::new(s0), Box::new(c0)));
        let (res0, ids) = {
            let mut h = TreeHooks {
                inner: &mut te,
                fault: None,
                spy: spy0.clone(),
            };
            let mut b = BatchDFlash::new(&mut h, &mut dr)
                .unwrap()
                .with_knobs(tree_knob);
            let (tx, rx) = sink();
            b.submit(req(&prompt, 6), tx);
            let r = (|| {
                while b.step()? {}
                Ok::<_, Error>(())
            })();
            (r, collect_ids(&rx.try_iter().collect::<Vec<_>>()))
        };
        if res0.is_ok() {
            te.dismiss().unwrap();
        }
        let res1 = follower.join().unwrap();
        let ld = |a: &AtomicUsize| a.load(Ordering::SeqCst);
        let msg = (
            res0,
            res1,
            ids,
            ld(&spy1.hits),
            (ld(&spy0.big), ld(&spy1.big)),
            (ld(&spy0.calls), ld(&spy1.calls)),
        );
        let _ = done_tx.send(msg);
    });
    let (res0, res1, ids, hits, big, calls) = done_rx
        .recv_timeout(Duration::from_secs(20))
        .expect("distributed tree fallback timed out");
    assert!(
        hits >= 1 && big == (0, 0) && calls.0 == calls.1,
        "hits={hits} big={big:?} calls={calls:?}"
    );
    if tier_full {
        res0.and(res1).unwrap();
        assert_eq!(ids, want);
    } else {
        assert!(res0.is_err() && res1.is_err());
    }
}

#[test]
fn tp_tree_fallback_sync() {
    run_tp_fault(true);
    run_tp_fault(false);
}

#[test]
fn slot_transition_nonzero_tree() {
    let (graphs, p0, p1) = (tree_pair(2, 48), [3u32, 9, 4, 11], [7u32, 2, 12, 5]);
    let (want0, want1) = (
        solo_run(&graphs, (227, 229), &p0, 8),
        solo_run(&graphs, (227, 229), &p1, 18),
    );
    let ((mut te, mut dr), spy) = (open_local(&graphs, (227, 229)), Arc::new(Spy::default()));
    let mut h = TreeHooks {
        inner: &mut te,
        fault: None,
        spy: spy.clone(),
    };
    let mut b = BatchDFlash::new(&mut h, &mut dr)
        .unwrap()
        .with_knobs(tree_knob);
    let ((tx0, rx0), (tx1, rx1)) = (sink(), sink());
    b.submit(req(&p0, 8), tx0);
    let (mut evs0, mut evs1) = (Vec::new(), Vec::new());
    while spy.calls.load(Ordering::SeqCst) == 0 {
        assert!(b.step().unwrap());
        evs0.extend(rx0.try_iter());
    }
    let done = |evs: &[Event]| evs.iter().any(|e| matches!(e, Event::Done(_)));
    assert!(!done(&evs0), "req 0 finished before overlap");
    let before_p1 = spy.calls.load(Ordering::SeqCst);
    b.submit(req(&p1, 18), tx1);
    let mut after_p0 = None;
    while b.step().unwrap() {
        evs0.extend(rx0.try_iter());
        evs1.extend(rx1.try_iter());
        if after_p0.is_none() && done(&evs0) {
            after_p0 = Some(spy.calls.load(Ordering::SeqCst));
        }
    }
    evs0.extend(rx0.try_iter());
    evs1.extend(rx1.try_iter());
    let slots = spy.slots.lock().unwrap().clone();
    assert!(before_p1 >= 1 && spy.calls.load(Ordering::SeqCst) > after_p0.unwrap());
    assert!(slots.contains(&0) && slots.contains(&1), "slots={slots:?}");
    assert_eq!((collect_ids(&evs0), collect_ids(&evs1)), (want0, want1));
}
