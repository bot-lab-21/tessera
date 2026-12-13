//! 2-rank collective speculative KV growth and shrink tests.

use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::testing::{ids_of, run_each, target_spec};
use tessera_engine::kv::Aged;
use tessera_engine::testing::{float_weights, gen_ids, host_settings, loopback_links, two_place};
use tessera_engine::{Engine, Event, Graph, Recipe, Request, Settings, Tensor, Weight};
use tessera_engine_hooks::{Error, Hooks, Lanes};
use tessera_models::decoder::{Config, stepper};
use tessera_models::hy4::{self, PlainLatent, dfly};
use tessera_models::shared::Swiglu;
use tessera_models::{dflash, mla, mtp};
use tessera_speculate::{BatchDFlash, BatchDfly, BatchMtp, DflyDrafter, Drafter, MtpDrafter};
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

pub(super) fn req(tokens: &[u32], max_tokens: usize) -> Request {
    Request {
        tokens: tokens.to_vec(),
        max_tokens,
        ..Request::default()
    }
}

/// Models `Rank::replan -> agree_replan` collective barrier on resize.
pub(super) struct ResizeGate {
    state: Mutex<GateState>,
    cv: Condvar,
}

#[derive(Default)]
struct GateState {
    epoch: u64,
    votes: [Option<(usize, bool)>; 2],
    last_fail: bool,
    fault: Option<String>,
}

impl ResizeGate {
    pub(super) fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(GateState::default()),
            cv: Condvar::new(),
        })
    }

    fn agree(&self, rank: usize, target: usize, fail: bool) -> Result<(), Error> {
        let mut g = self.state.lock().unwrap();
        if let Some(msg) = &g.fault {
            panic!("resize gate faulted: {msg}");
        }
        let my_epoch = g.epoch;
        g.votes[rank] = Some((target, fail));
        let peer = 1 - rank;
        if g.votes[peer].is_some() {
            let (t0, f0) = g.votes[0].unwrap();
            let (t1, f1) = g.votes[1].unwrap();
            if t0 != t1 {
                let msg = format!("mismatched resize target: rank0={t0} rank1={t1}");
                g.fault = Some(msg.clone());
                self.cv.notify_all();
                panic!("{msg}");
            }
            let any_fail = f0 || f1;
            g.last_fail = any_fail;
            g.epoch += 1;
            g.votes = [None, None];
            self.cv.notify_all();
            return match any_fail {
                true => Err(Error::Run(tessera_run::Error::OverBudget {
                    planned: target as u64,
                    budget: 0,
                })),
                false => Ok(()),
            };
        }
        let deadline = Instant::now() + Duration::from_secs(10);
        while g.epoch == my_epoch && g.fault.is_none() {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                let msg = format!(
                    "deadlock: rank {rank} entered resize_kv_pool({target}) collective without peer"
                );
                g.fault = Some(msg.clone());
                self.cv.notify_all();
                panic!("{msg}");
            }
            g = self.cv.wait_timeout(g, rem).unwrap().0;
        }
        if let Some(msg) = &g.fault {
            panic!("resize gate faulted: {msg}");
        }
        match g.last_fail {
            true => Err(Error::Run(tessera_run::Error::OverBudget {
                planned: target as u64,
                budget: 0,
            })),
            false => Ok(()),
        }
    }
}

/// Target hooks shim enforcing collective `resize_kv_pool` agreement.
pub(super) struct CollectiveKvHooks<'a> {
    inner: &'a mut Engine,
    min_pages: usize,
    pub(super) max_pages: usize,
    gate: Option<Arc<ResizeGate>>,
    fail_over: Option<usize>,
    pub(super) fail_wire: bool,
    pub(super) anchor_xor: u32,
    pub(super) resizes: Vec<usize>,
}

impl<'a> CollectiveKvHooks<'a> {
    pub(super) fn new(
        inner: &'a mut Engine,
        min_pages: usize,
        gate: Option<Arc<ResizeGate>>,
    ) -> Self {
        let max_pages = inner.lanes().expect("paged target").pages();
        inner.lanes_mut().expect("paged target").set_pool(min_pages);
        Self {
            inner,
            min_pages,
            max_pages,
            gate,
            fail_over: None,
            fail_wire: false,
            anchor_xor: 0,
            resizes: Vec::new(),
        }
    }

    pub(super) fn with_xor(inner: &'a mut Engine, anchor_xor: u32) -> Self {
        let (min_pages, max_pages) = (inner.min_pool_pages(), inner.max_pool_pages());
        Self {
            inner,
            min_pages,
            max_pages,
            gate: None,
            fail_over: None,
            fail_wire: false,
            anchor_xor,
            resizes: Vec::new(),
        }
    }
}

macro_rules! fwd_hooks {
    () => {};
    (fn $name:ident(&self $(, $a:ident: $t:ty)*) -> $r:ty; $($rest:tt)*) => {
        fn $name(&self $(, $a: $t)*) -> $r {
            Hooks::$name(self.inner $(, $a)*)
        }
        fwd_hooks!($($rest)*);
    };
    (fn $name:ident(&mut self $(, $a:ident: $t:ty)*) -> $r:ty; $($rest:tt)*) => {
        fn $name(&mut self $(, $a: $t)*) -> $r {
            Hooks::$name(self.inner $(, $a)*)
        }
        fwd_hooks!($($rest)*);
    };
}

impl Hooks for CollectiveKvHooks<'_> {
    fwd_hooks! {
        fn context(&self) -> usize;
        fn slots(&self) -> usize;
        fn words(&self) -> Option<usize>;
        fn edits_fit(&self, n: usize) -> bool;
        fn stateful(&self) -> bool;
        fn exact_tail_reusable(&self) -> bool;
        fn exact_tail_slack(&self) -> usize;
        fn tap_width(&self) -> Option<usize>;
        fn draft_taps(&self) -> Result<usize, Error>;
        fn draft_vocab_cap(&self) -> Option<usize>;
        fn vocab_width(&self) -> Option<usize>;
        fn moe_shape(&self) -> Option<(usize, usize)>;
        fn has_ple(&self) -> bool;
        fn has_tree_verify(&self) -> bool;
        fn rank(&self) -> Option<u32>;
        fn lanes(&self) -> Option<&Lanes>;
        fn lanes_mut(&mut self) -> Option<&mut Lanes>;
        fn runner(&self) -> &dyn tessera_run::Run;
        fn copy_from(&mut self, dst: tessera_lower::Slot, off: usize, src: u64, n: usize) -> Result<(), Error>;
        fn edited(&self, a: &[&tessera_engine_hooks::Allowed], e: &[&[tessera_engine_hooks::Edit]]) -> Result<tessera_engine_hooks::Head, Error>;
        fn settle(&mut self) -> Result<(), Error>;
        fn told(&mut self, m: &[u8]) -> Result<Option<Vec<u8>>, Error>;
        fn set_slot_visual(&mut self, s: u32, v: Option<tessera_engine_hooks::VisualPrompt>) -> ();
        fn set_slot_visual_local(&mut self, s: u32, v: Option<tessera_engine_hooks::VisualPrompt>) -> ();
        fn take_slot_visual_local(&mut self, s: u32) -> Option<tessera_engine_hooks::VisualPrompt>;
        fn clear_slot_visual_local(&mut self, s: u32) -> ();
        fn has_slot_visual(&self, s: u32) -> bool;
        fn slot_visual_cut(&self, s: u32, len: usize) -> usize;
        fn take_held(&mut self) -> Option<tessera_run::Profile>;
        fn sync(&mut self, stop: bool, h: u32) -> Result<bool, Error>;
        fn commit(&mut self, rows: usize) -> Result<(), Error>;
        fn commit_rows(&mut self, keep: &[bool]) -> Result<(), Error>;
        fn grow_kept(&mut self, k: &mut tessera_engine_hooks::Kept, rows: &[tessera_engine_hooks::Row]) -> Result<(), Error>;
        fn copy_kept_pages(&mut self, page: usize, copies: &[tessera_engine::kv::PageCopy], sparse: Option<bool>) -> Result<(), Error>;
        fn restore_kv(&mut self, k: Option<&mut tessera_engine_hooks::Kept>, s: u32, t: &[u32], sk: usize, lead: bool) -> Result<usize, Error>;
        fn spill_kv(&mut self, k: Option<&tessera_engine_hooks::Kept>, s: u32, h: &[u32], lead: bool) -> ();
        fn sync_min(&mut self, v: usize) -> Result<usize, Error>;
        fn kv_prefix_local(&self, t: &[u32], sk: usize) -> Option<(usize, usize)>;
        fn fill_local(&mut self, rows: &[tessera_engine_hooks::Row]) -> Result<(), Error>;
        fn step_taps_only(&mut self, rows: &[tessera_engine_hooks::Row]) -> Result<tessera_engine_hooks::TapsBuf, Error>;
        fn step_verify_rows(&mut self, rows: &[tessera_engine_hooks::Row], p: &[tessera_engine_hooks::Pick]) -> Result<(tessera_engine_hooks::VerifyOut, tessera_engine_hooks::TapsBuf), Error>;
        fn prefill_pick(&mut self, rows: &[tessera_engine_hooks::Row], sm: &mut tessera_engine_hooks::sample::Sampler) -> Result<(u32, tessera_engine_hooks::TapsBuf), Error>;
        fn agree_sums_range(&mut self, v: u64) -> Result<(u64, u64), Error>;
        fn agree_sums_bytes(&mut self, bytes: &[u8]) -> Result<bool, Error>;
        fn agree_sums_prep(&mut self, res: Result<(), tessera_run::Error>) -> Result<(), tessera_run::Error>;
    }

    fn min_pool_pages(&self) -> usize {
        self.min_pages
    }

    fn max_pool_pages(&self) -> usize {
        self.max_pages
    }

    fn launch_local(
        &mut self,
        rows: &[tessera_engine_hooks::Row],
        p: &[u32],
        hd: tessera_engine_hooks::Head,
        t: bool,
        pk: bool,
    ) -> Result<(Vec<u32>, Option<tessera_engine_hooks::TapsBuf>), Error> {
        let (mut ids, taps) = Hooks::launch_local(self.inner, rows, p, hd, t, pk)?;
        if self.anchor_xor != 0
            && let Some(first) = ids.first_mut()
        {
            *first ^= self.anchor_xor;
        }
        Ok((ids, taps))
    }

    fn logits_local(
        &mut self,
        rows: &[tessera_engine_hooks::Row],
        p: &[u32],
        t: bool,
        pk: bool,
    ) -> Result<(Vec<f32>, usize, Option<tessera_engine_hooks::TapsBuf>), Error> {
        let (mut l, v, taps) = Hooks::logits_local(self.inner, rows, p, t, pk)?;
        if self.anchor_xor != 0 && v > 0 && l.len() >= v {
            l[self.anchor_xor as usize % v] += 1000.0;
        }
        Ok((l, v, taps))
    }

    fn resize_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error> {
        let cur = self.inner.lanes().expect("paged target").pages();
        let new = target_pages.clamp(self.min_pages, self.max_pages);
        if new == cur {
            return Ok(cur);
        }
        if self.fail_wire {
            return Err(Error::Wire);
        }
        let fail = self.fail_over.is_some_and(|cap| new > cap);
        if let Some(gate) = &self.gate {
            let rank = self.inner.rank().expect("ranked") as usize;
            gate.agree(rank, new, fail)?;
        } else if fail {
            return Err(Error::Run(tessera_run::Error::OverBudget {
                planned: new as u64,
                budget: 0,
            }));
        }
        self.inner.lanes_mut().expect("paged target").set_pool(new);
        self.resizes.push(new);
        Ok(new)
    }
}

pub(super) fn paged_recipe() -> Recipe {
    let mut recipe = Recipe {
        kept: &tessera_lower::kept::PAGED16,
        ..Recipe::default()
    };
    recipe.shape.parse("kv:keep_percent=100").unwrap();
    recipe
}

pub(super) fn load_dfly(dr: &mut DflyDrafter, w: &[Weight]) {
    for (at, weight) in w.iter().enumerate() {
        dr.load_weight(at as u32, weight).unwrap();
    }
}

pub(super) fn open_target(
    tg: &Graph,
    seed: u64,
    opts: (&Recipe, &Settings),
    sum: impl tessera_engine::comm::Transport + 'static,
    ctl: Box<dyn tessera_engine::comm::Transport>,
) -> Engine {
    let mut te = Engine::open_ranked(tg.clone(), 64, opts, two_place(false), sum, ctl).unwrap();
    te.load(&float_weights(tg, seed)).unwrap();
    te
}

pub(super) fn dflash_pair() -> (Graph, Graph, Vec<Tensor>) {
    let mut cfg = Config::toy(2, 64);
    (cfg.tied, cfg.stack.taps) = (false, vec![1, 2]);
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let tg = stepper::<Norm, Swiglu>(&cfg);
    let dg = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 2, 64));
    let tw = weights(&tg, &mut Noise(197));
    (tg, dg, tw)
}

fn run_dflash_tp<T>(
    tg: Graph,
    dg: Graph,
    reuse: bool,
    f_cap: Option<usize>,
    drive: impl FnOnce(&mut BatchDFlash<'_>) -> T,
) -> (T, Vec<usize>, Result<(), Error>, Vec<usize>) {
    let (recipe, settings) = (paged_recipe(), host_settings());
    let gate = ResizeGate::new();
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, s_f, g_f) = (
        tg.clone(),
        dg.clone(),
        recipe.clone(),
        settings.clone(),
        Arc::clone(&gate),
    );
    let f = std::thread::spawn(move || {
        let (tw_f, dw_f) = (float_weights(&tg_f, 197), float_weights(&dg_f, 199));
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let mut te =
            Engine::open_ranked(tg_f, 64, (&r_f, &s_f), two_place(false), ts, Box::new(c1))
                .unwrap();
        te.load(&tw_f).unwrap();
        let mut dr = Drafter::open_ranked(
            dg_f,
            64,
            4,
            0,
            (&Recipe::default(), &s_f),
            two_place(false),
            ds,
            None,
        )
        .unwrap();
        dr.load(&dw_f).unwrap();
        let mut h = CollectiveKvHooks::new(&mut te, 1, Some(g_f));
        if let Some(cap) = f_cap {
            h.max_pages = cap;
        }
        let mut b = BatchDFlash::new(&mut h, &mut dr).unwrap();
        if reuse {
            assert!(b.reuse());
        }
        (b.follow(), h.resizes)
    });
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut te = open_target(&tg, 197, (&recipe, &settings), ts, Box::new(c0));
    let mut dr = Drafter::open_ranked(
        dg.clone(),
        64,
        4,
        0,
        (&Recipe::default(), &settings),
        two_place(false),
        ds,
        None,
    )
    .unwrap();
    dr.load(&float_weights(&dg, 199)).unwrap();
    let knob = te.knob_reader();
    let mut h = CollectiveKvHooks::new(&mut te, 1, Some(gate));
    let out = {
        let mut b = BatchDFlash::new(&mut h, &mut dr).unwrap().with_knobs(knob);
        if reuse {
            assert!(b.reuse());
        }
        drive(&mut b)
    };
    let l_rs = h.resizes;
    let _ = te.dismiss();
    let (f_res, f_rs) = f.join().unwrap();
    (out, l_rs, f_res, f_rs)
}

pub(super) fn mtp_pair() -> (Graph, Graph, Vec<Tensor>) {
    let mut mc = mla::Config::glm53_small();
    (mc.stack.max_seqs, mc.stack.max_context) = (2, 64);
    mc.stack.taps = vec![mtp::tap_layer(&mc)];
    let tg = mla::stepper::<mla::Moe>(&mc);
    let dg = mtp::stepper::<mla::Moe>(&mtp::config(&mc, false));
    let tw = weights(&tg, &mut Noise(211));
    (tg, dg, tw)
}

fn run_mtp_tp<T>(
    tg: Graph,
    dg: Graph,
    use_gate: bool,
    f_fail_over: Option<usize>,
    drive: impl FnOnce(&mut BatchMtp<'_>) -> T,
) -> (T, Vec<usize>, Vec<usize>, (usize, usize)) {
    let (recipe, settings) = (paged_recipe(), host_settings());
    let gate = use_gate.then(ResizeGate::new);
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, s_f, g_f) = (
        tg.clone(),
        dg.clone(),
        recipe.clone(),
        settings.clone(),
        gate.clone(),
    );
    let f = std::thread::spawn(move || {
        let (tw_f, dw_f) = (float_weights(&tg_f, 211), float_weights(&dg_f, 223));
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let mut te =
            Engine::open_ranked(tg_f, 64, (&r_f, &s_f), two_place(false), ts, Box::new(c1))
                .unwrap();
        te.load(&tw_f).unwrap();
        let mut dr = MtpDrafter::open_ranked(dg_f, 64, (&r_f, &s_f), two_place(false), ds).unwrap();
        dr.load(&dw_f).unwrap();
        dr.lanes_mut().unwrap().set_pool(1);
        let mut h = CollectiveKvHooks::new(&mut te, 1, g_f);
        h.fail_over = f_fail_over;
        let res = BatchMtp::new(&mut h, &mut dr, 2).unwrap().follow();
        (res, h.resizes, dr.lanes().unwrap().pages())
    });
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut te = open_target(&tg, 211, (&recipe, &settings), ts, Box::new(c0));
    let mut dr =
        MtpDrafter::open_ranked(dg.clone(), 64, (&recipe, &settings), two_place(false), ds)
            .unwrap();
    dr.load(&float_weights(&dg, 223)).unwrap();
    dr.lanes_mut().unwrap().set_pool(1);
    let knob = te.knob_reader();
    let mut h = CollectiveKvHooks::new(&mut te, 1, gate);
    let out = {
        let mut b = BatchMtp::new(&mut h, &mut dr, 2).unwrap().with_knobs(knob);
        drive(&mut b)
    };
    let (l_rs, l_pages) = (h.resizes, dr.lanes().unwrap().pages());
    let _ = te.dismiss();
    let (f_res, f_rs, f_pages) = f.join().unwrap();
    assert!(f_res.is_ok(), "{f_res:?}");
    (out, l_rs, f_rs, (l_pages, f_pages))
}

/// 2-rank `BatchDFlash` runs collective admit growth without deadlock.
pub fn tp_dflash_collective_grow() {
    let (tg, dg, tw) = dflash_pair();
    let p_edge: Vec<u32> = (0..14).map(|i| (i % 7) + 1).collect();
    let p_long: Vec<u32> = (0..34).map(|i| ((i * 3) % 7) + 1).collect();
    let mut base = tessera_engine::testing::open_engine(
        &tg,
        &tw,
        64,
        &Recipe::default(),
        &Settings::default(),
    );
    let want = vec![
        gen_ids(&mut base, req(&p_long, 6)),
        gen_ids(&mut base, req(&p_edge, 6)),
    ];
    let (got, l_rs, f_res, f_rs) = run_dflash_tp(tg, dg, false, None, |b| {
        ids_of(&run_each(b, vec![req(&p_long, 6), req(&p_edge, 6)]))
    });
    assert!(f_res.is_ok(), "{f_res:?}");
    assert_eq!(got, want);
    assert_eq!(l_rs, f_rs);
    assert!(
        l_rs.iter().any(|&p| p >= 3) && l_rs.last() == Some(&1),
        "{l_rs:?}"
    );
}

/// 2-rank `BatchMtp` runs collective admit growth without deadlock.
pub fn tp_mtp_collective_grow() {
    let (tg, dg, tw) = mtp_pair();
    let p_edge: Vec<u32> = (0..14).map(|i| (i % 7) + 1).collect();
    let p_long: Vec<u32> = (0..34).map(|i| ((i * 3) % 7) + 1).collect();
    let mut base = tessera_engine::testing::open_engine(
        &tg,
        &tw,
        64,
        &Recipe::default(),
        &Settings::default(),
    );
    let want = vec![
        gen_ids(&mut base, req(&p_long, 6)),
        gen_ids(&mut base, req(&p_edge, 6)),
    ];
    let (got, l_rs, f_rs, (l_pages, f_pages)) = run_mtp_tp(tg, dg, true, None, |b| {
        ids_of(&run_each(b, vec![req(&p_long, 6), req(&p_edge, 6)]))
    });
    assert_eq!(got, want);
    assert_eq!(l_rs, f_rs);
    assert!(
        l_rs.iter().any(|&p| p >= 3) && l_rs.last() == Some(&1),
        "{l_rs:?}"
    );
    assert!(l_pages == f_pages && l_pages >= 3, "{l_pages} {f_pages}");
}

pub(super) fn dfly_graphs() -> (Graph, Graph, Graph, dfly::DflyConfig) {
    let mut cfg = hy4::Config::hy4_small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (2, 64);
    let dcfg = dfly::DflyConfig {
        layers: 1,
        vocab: cfg.stack.vocab,
        hidden: cfg.stack.hidden,
        heads: cfg.stack.heads,
        q_lora: cfg.q_latent,
        kv_lora: cfg.latent,
        nope: cfg.nope,
        rope: cfg.rope,
        v_head: cfg.stack.head_dim,
        intermediate: 48,
        hc_intermediate: cfg.stack.hidden,
        rope_theta: cfg.rope_theta_dsa,
        eps: cfg.eps,
        mask_token: (cfg.stack.vocab - 1) as u32,
        target_kv_layers: vec![1],
        draft_k: 3,
        slots: 2,
        max_context: 64,
        window: 2048,
        post_proj_norm: cfg.post_proj_norm,
        kfly_hid_ffn: 0,
        kfly_kv_ffn: 0,
    };
    let mut plain_cfg = cfg.clone();
    plain_cfg.stack.taps.clear();
    let plain_g = hy4::stepper::<PlainLatent>(&plain_cfg);
    cfg.stack.taps = dcfg.target_taps(cfg.stack.layers);
    (
        plain_g,
        hy4::stepper::<PlainLatent>(&cfg),
        dfly::stepper(&dcfg),
        dcfg,
    )
}

/// 2-rank `BatchDfly` runs collective admit growth without deadlock.
pub fn tp_dfly_collective_grow() {
    let (plain_g, tg, dg, dcfg) = dfly_graphs();
    let tw = float_weights(&plain_g, 7);
    let p_edge: Vec<u32> = (0..6).map(|i| (i % 7) + 1).collect();
    let p_long: Vec<u32> = (0..34).map(|i| ((i * 3) % 7) + 1).collect();
    let mut base = Engine::open(plain_g, 64, &Recipe::default(), &Settings::default()).unwrap();
    base.load(&tw).unwrap();
    let want = vec![
        gen_ids(&mut base, req(&p_long, 5)),
        gen_ids(&mut base, req(&p_edge, 5)),
    ];
    let (recipe, settings) = (paged_recipe(), host_settings());
    let gate = ResizeGate::new();
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, s_f, g_f, mask) = (
        tg.clone(),
        dg.clone(),
        recipe.clone(),
        settings.clone(),
        Arc::clone(&gate),
        dcfg.mask_token,
    );
    let f = std::thread::spawn(move || {
        let (tw_f, dw_f) = (float_weights(&tg_f, 7), float_weights(&dg_f, 19));
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let mut te =
            Engine::open_ranked(tg_f, 64, (&r_f, &s_f), two_place(false), ts, Box::new(c1))
                .unwrap();
        te.load(&tw_f).unwrap();
        let mut dr =
            DflyDrafter::open_ranked(dg_f, 64, mask, (&r_f, &s_f), two_place(false), ds).unwrap();
        load_dfly(&mut dr, &dw_f);
        dr.lanes_mut().unwrap().set_pool(1);
        let mut h = CollectiveKvHooks::new(&mut te, 1, Some(g_f));
        let res = BatchDfly::new(&mut h, &mut dr).unwrap().follow();
        (res, h.resizes, dr.lanes().unwrap().pages())
    });
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut te = open_target(&tg, 7, (&recipe, &settings), ts, Box::new(c0));
    let mut dr = DflyDrafter::open_ranked(
        dg.clone(),
        64,
        dcfg.mask_token,
        (&recipe, &settings),
        two_place(false),
        ds,
    )
    .unwrap();
    load_dfly(&mut dr, &float_weights(&dg, 19));
    dr.lanes_mut().unwrap().set_pool(1);
    let mut h = CollectiveKvHooks::new(&mut te, 1, Some(gate));
    let got = {
        let mut b = BatchDfly::new(&mut h, &mut dr).unwrap();
        let mut out = Vec::new();
        for ask in [req(&p_long, 5), req(&p_edge, 5)] {
            let toks = Arc::new(Mutex::new(Vec::<u32>::new()));
            let sink = Arc::clone(&toks);
            b.submit(
                ask,
                Box::new(move |ev| {
                    if let Event::Token(t) = ev {
                        sink.lock().unwrap().push(t);
                    }
                    true
                }),
            );
            while b.step().unwrap() {}
            out.push(toks.lock().unwrap().clone());
        }
        out
    };
    let (l_rs, l_pages) = (h.resizes, dr.lanes().unwrap().pages());
    let _ = te.dismiss();
    let (f_res, f_rs, f_pages) = f.join().unwrap();
    assert!(f_res.is_ok(), "{f_res:?}");
    assert_eq!(got, want);
    assert_eq!(l_rs, f_rs);
    assert!(
        l_rs.iter().any(|&p| p >= 3) && l_rs.last() == Some(&1),
        "{l_rs:?}"
    );
    assert!(l_pages == f_pages && l_pages >= 3, "{l_pages} {f_pages}");
}

/// Heterogeneous follower cap keeps an active request alive.
pub fn tp_busy_cap_active() {
    let (tg, dg, tw) = dflash_pair();
    let p_short: Vec<u32> = vec![1, 2, 3, 4, 5, 6];
    let p_long: Vec<u32> = (0..22).map(|i| ((i * 3) % 7) + 1).collect();
    let mut base = tessera_engine::testing::open_engine(
        &tg,
        &tw,
        64,
        &Recipe::default(),
        &Settings::default(),
    );
    let want_short = gen_ids(&mut base, req(&p_short, 4));
    let ((got_short, err_l), l_rs, err_f, f_rs) = run_dflash_tp(tg, dg, false, Some(1), |b| {
        let evs = Arc::new(Mutex::new((Vec::<u32>::new(), false)));
        let sink = Arc::clone(&evs);
        b.submit(
            req(&p_short, 4),
            Box::new(move |ev| {
                let mut s = sink.lock().unwrap();
                match ev {
                    Event::Token(t) => s.0.push(t),
                    Event::Done(_) => s.1 = true,
                    _ => {}
                }
                true
            }),
        );
        assert!(b.step().unwrap());
        b.submit(req(&p_long, 4), Box::new(|_| true));
        while !evs.lock().unwrap().1 {
            assert!(b.step().unwrap());
        }
        assert_eq!(b.core.waiting.len(), 1);
        let idle_err = b.step();
        (evs.lock().unwrap().0.clone(), idle_err)
    });
    assert_eq!(got_short, want_short);
    assert!(matches!(
        err_l,
        Err(Error::Kept(tessera_engine::kv::Error::NoRoom(_)))
    ));
    assert!(matches!(
        err_f,
        Err(Error::Kept(tessera_engine::kv::Error::NoRoom(_)))
    ));
    assert!(l_rs.is_empty() && f_rs.is_empty(), "{l_rs:?} {f_rs:?}");
}

/// Collective follower OOM keeps active request alive without peer drift.
pub fn tp_mtp_target_oom() {
    let (tg, dg, tw) = mtp_pair();
    let p_short: Vec<u32> = vec![1, 2, 3, 4, 5, 6];
    let p_long: Vec<u32> = (0..22).map(|i| ((i * 3) % 7) + 1).collect();
    let mut base = tessera_engine::testing::open_engine(
        &tg,
        &tw,
        64,
        &Recipe::default(),
        &Settings::default(),
    );
    let want_short = gen_ids(&mut base, req(&p_short, 4));
    let (got_short, l_rs, f_rs, dr_pages) = run_mtp_tp(tg, dg, true, Some(1), |b| {
        let evs = Arc::new(Mutex::new((Vec::<u32>::new(), false)));
        let sink = Arc::clone(&evs);
        b.submit(
            req(&p_short, 4),
            Box::new(move |ev| {
                let mut s = sink.lock().unwrap();
                match ev {
                    Event::Token(t) => s.0.push(t),
                    Event::Done(_) => s.1 = true,
                    _ => {}
                }
                true
            }),
        );
        assert!(b.step().unwrap());
        b.submit(req(&p_long, 4), Box::new(|_| true));
        while !evs.lock().unwrap().1 {
            assert!(b.step().unwrap());
        }
        assert_eq!(b.core.waiting.len(), 1);
        evs.lock().unwrap().0.clone()
    });
    assert_eq!(got_short, want_short);
    assert!(l_rs.is_empty() && f_rs.is_empty(), "{l_rs:?} {f_rs:?}");
    assert_eq!(dr_pages, (1, 1));
}

/// Queuing short then long defers growth until follower replays short.
pub fn tp_short_then_long() {
    let (tg, dg, tw) = dflash_pair();
    let p_short: Vec<u32> = vec![1, 2, 3, 4, 5, 6];
    let p_long: Vec<u32> = (0..22).map(|i| ((i * 3) % 7) + 1).collect();
    let mut base = tessera_engine::testing::open_engine(
        &tg,
        &tw,
        64,
        &Recipe::default(),
        &Settings::default(),
    );
    let want = vec![
        gen_ids(&mut base, req(&p_short, 5)),
        gen_ids(&mut base, req(&p_long, 5)),
    ];
    let (got, l_rs, f_res, f_rs) = run_dflash_tp(tg, dg, true, None, |b| {
        let out = Arc::new(Mutex::new([Vec::<u32>::new(), Vec::<u32>::new()]));
        for (idx, ask) in [req(&p_short, 5), req(&p_long, 5)].into_iter().enumerate() {
            let sink = Arc::clone(&out);
            b.submit(
                ask,
                Box::new(move |ev| {
                    if let Event::Token(t) = ev {
                        sink.lock().unwrap()[idx].push(t);
                    }
                    true
                }),
            );
        }
        assert!(b.step().unwrap());
        assert_eq!(b.core.kept.as_ref().unwrap().pool_pages(), 1);
        assert_eq!(b.core.waiting.len(), 1);
        while b.step().unwrap() {}
        out.lock().unwrap().to_vec()
    });
    assert!(f_res.is_ok(), "{f_res:?}");
    assert_eq!(got, want);
    assert_eq!(l_rs, f_rs);
    assert!(l_rs.iter().any(|&p| p >= 3), "{l_rs:?}");
}

/// Capped target opens with larger full-context DFly drafter pool.
pub fn dfly_capped_target_open() {
    let (plain_g, tg, dg, dcfg) = dfly_graphs();
    let (tw, dw) = (float_weights(&plain_g, 7), float_weights(&dg, 19));
    let prompt: Vec<u32> = (0..18).map(|i| ((i * 3) % 7) + 1).collect();
    let mut base = Engine::open(plain_g, 64, &Recipe::default(), &Settings::default()).unwrap();
    base.load(&tw).unwrap();
    let want = gen_ids(&mut base, req(&prompt, 5));
    let settings = host_settings();
    let d_recipe = paged_recipe();
    let mut t_recipe = paged_recipe();
    t_recipe.share_kept(64);
    let mut te = Engine::open(tg, 64, &t_recipe, &settings).unwrap();
    te.load(&tw).unwrap();
    let mut dr = DflyDrafter::open(dg, 64, dcfg.mask_token, &d_recipe, &settings).unwrap();
    load_dfly(&mut dr, &dw);
    let t_pages = te.lanes().unwrap().pages();
    let d_pages = dr.lanes().unwrap().pages();
    assert!(
        t_pages < d_pages,
        "expected capped target: {t_pages} vs {d_pages}"
    );
    let got = {
        let mut b = BatchDfly::new(&mut te, &mut dr).unwrap();
        let toks = Arc::new(Mutex::new(Vec::<u32>::new()));
        let sink = Arc::clone(&toks);
        b.submit(
            req(&prompt, 5),
            Box::new(move |ev| {
                if let Event::Token(t) = ev {
                    sink.lock().unwrap().push(t);
                }
                true
            }),
        );
        while b.step().unwrap() {}
        toks.lock().unwrap().clone()
    };
    assert_eq!(got, want);
    dr.lanes_mut().unwrap().set_pool(t_pages - 1);
    assert!(matches!(BatchDfly::new(&mut te, &mut dr), Err(Error::Rows)));
}

/// MTP and DFly reject tiered pools while DFlash opens.
pub fn dual_open_rejects_tiered() {
    let (recipe, settings) = (paged_recipe(), host_settings());
    let (_, dfly_tg, dfly_dg, dcfg) = dfly_graphs();
    let mut te = Engine::open(dfly_tg, 64, &recipe, &settings).unwrap();
    let mut dr = DflyDrafter::open(dfly_dg, 64, dcfg.mask_token, &recipe, &settings).unwrap();
    te.lanes_mut()
        .unwrap()
        .enable_tier(8, Box::new(Aged::default()));
    assert!(matches!(BatchDfly::new(&mut te, &mut dr), Err(Error::Rows)));

    let (mtp_tg, mtp_dg, _) = mtp_pair();
    let mut m_te = Engine::open(mtp_tg.clone(), 64, &recipe, &settings).unwrap();
    let mut m_dr = MtpDrafter::open(mtp_dg.clone(), 64, &recipe, &settings).unwrap();
    let pages = m_dr.lanes().unwrap().pages();
    m_te.lanes_mut()
        .unwrap()
        .enable_tier(pages, Box::new(Aged::default()));
    assert_eq!(m_te.lanes().unwrap().pages(), pages);
    assert!(matches!(
        BatchMtp::new(&mut m_te, &mut m_dr, 2),
        Err(Error::Rows)
    ));
    let mut m_te2 = Engine::open(mtp_tg.clone(), 64, &recipe, &settings).unwrap();
    m_dr.lanes_mut()
        .unwrap()
        .enable_tier(pages, Box::new(Aged::default()));
    assert!(matches!(
        BatchMtp::new(&mut m_te2, &mut m_dr, 2),
        Err(Error::Rows)
    ));

    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, s_f) = (
        mtp_tg.clone(),
        mtp_dg.clone(),
        recipe.clone(),
        settings.clone(),
    );
    let f = std::thread::spawn(move || {
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let mut t = Engine::open_ranked(tg_f, 64, (&r_f, &s_f), two_place(false), ts, Box::new(c1))
            .unwrap();
        let mut d = MtpDrafter::open_ranked(dg_f, 64, (&r_f, &s_f), two_place(false), ds).unwrap();
        let p = d.lanes().unwrap().pages();
        t.lanes_mut()
            .unwrap()
            .enable_tier(p, Box::new(Aged::default()));
        matches!(BatchMtp::new(&mut t, &mut d, 2), Err(Error::Rows))
    });
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut t0 = Engine::open_ranked(
        mtp_tg,
        64,
        (&recipe, &settings),
        two_place(false),
        ts,
        Box::new(c0),
    )
    .unwrap();
    let mut d0 =
        MtpDrafter::open_ranked(mtp_dg, 64, (&recipe, &settings), two_place(false), ds).unwrap();
    let p0 = d0.lanes().unwrap().pages();
    t0.lanes_mut()
        .unwrap()
        .enable_tier(p0, Box::new(Aged::default()));
    let r0 = matches!(BatchMtp::new(&mut t0, &mut d0, 2), Err(Error::Rows));
    assert_eq!((r0, f.join().unwrap()), (true, true));

    let (df_tg, df_dg, _) = dflash_pair();
    let mut d_te = Engine::open(df_tg, 64, &recipe, &settings).unwrap();
    let mut d_dr = Drafter::open(df_dg, 64, 4, 0, &Recipe::default(), &settings).unwrap();
    d_te.lanes_mut()
        .unwrap()
        .enable_tier(8, Box::new(Aged::default()));
    assert!(BatchDFlash::new(&mut d_te, &mut d_dr).is_ok());
}

fn open_mtp_rank(
    tg: Graph,
    dg: Graph,
    opts: (&Recipe, &Settings),
    sum: impl tessera_engine::comm::Transport + 'static,
    ctl: Box<dyn tessera_engine::comm::Transport>,
) -> (Engine, MtpDrafter) {
    let [ts, ds] = Drafter::share_transport(Box::new(sum));
    let t = Engine::open_ranked(tg, 64, opts, two_place(false), ts, ctl).unwrap();
    let d = MtpDrafter::open_ranked(dg, 64, opts, two_place(false), ds).unwrap();
    (t, d)
}

/// Asymmetric constructor errors reject both ranks without hanging.
pub fn tp_open_asym_err() {
    let (recipe, settings) = (paged_recipe(), host_settings());
    let (mtp_tg, mtp_dg, _) = mtp_pair();
    let mut plain_mc = mla::Config::glm53_small();
    (plain_mc.stack.max_seqs, plain_mc.stack.max_context) = (2, 64);
    let plain_tg = mla::stepper::<mla::Moe>(&plain_mc);

    let [[s0, s1], [c0, c1]] = loopback_links();
    let (dg_f, r_f, s_f) = (mtp_dg.clone(), recipe.clone(), settings.clone());
    let f = std::thread::spawn(move || {
        let (mut t, mut d) = open_mtp_rank(plain_tg, dg_f, (&r_f, &s_f), s1, Box::new(c1));
        matches!(BatchMtp::new(&mut t, &mut d, 2), Err(Error::Taps))
    });
    let (mut t0, mut d0) = open_mtp_rank(
        mtp_tg.clone(),
        mtp_dg.clone(),
        (&recipe, &settings),
        s0,
        Box::new(c0),
    );
    let taps0 = matches!(BatchMtp::new(&mut t0, &mut d0, 2), Err(Error::Rows));
    assert_eq!((taps0, f.join().unwrap()), (true, true));

    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, s_f) = (
        mtp_tg.clone(),
        mtp_dg.clone(),
        recipe.clone(),
        settings.clone(),
    );
    let f2 = std::thread::spawn(move || {
        let (mut t, mut d) = open_mtp_rank(tg_f, dg_f, (&r_f, &s_f), s1, Box::new(c1));
        let zero = matches!(BatchMtp::new(&mut t, &mut d, 0), Err(Error::Rows));
        let diff_d = matches!(BatchMtp::new(&mut t, &mut d, 1), Err(Error::Rows));
        let p = d.lanes().unwrap().pages();
        t.lanes_mut()
            .unwrap()
            .enable_tier(p, Box::new(Aged::default()));
        let tier = matches!(BatchMtp::new(&mut t, &mut d, 2), Err(Error::Rows));
        (zero, diff_d, tier)
    });
    let (mut t0, mut d0) = open_mtp_rank(mtp_tg, mtp_dg, (&recipe, &settings), s0, Box::new(c0));
    let zero0 = matches!(BatchMtp::new(&mut t0, &mut d0, 2), Err(Error::Rows));
    let diff_d0 = matches!(BatchMtp::new(&mut t0, &mut d0, 4), Err(Error::Rows));
    let tier0 = matches!(BatchMtp::new(&mut t0, &mut d0, 2), Err(Error::Rows));
    assert_eq!(
        ((zero0, diff_d0, tier0), f2.join().unwrap()),
        ((true, true, true), (true, true, true))
    );
    check_dflash_slot_mismatch(&recipe, &settings);
}

fn check_dflash_pair(
    df_tg: &Graph,
    (dg0, dg1): (Graph, Graph),
    at_open: bool,
    (r, s): (&Recipe, &Settings),
) {
    let run = move |tg, dg, r: &Recipe, s: &Settings, tr, c| {
        let [ts, ds] = Drafter::share_transport(Box::new(tr));
        let mut t = Engine::open_ranked(tg, 64, (r, s), two_place(false), ts, Box::new(c)).unwrap();
        let o = (&Recipe::default(), s);
        match Drafter::open_ranked(dg, 64, 4, 0, o, two_place(false), ds, None) {
            Err(Error::Rows) => at_open,
            Ok(mut d) => !at_open && matches!(BatchDFlash::new(&mut t, &mut d), Err(Error::Rows)),
            Err(_) => false,
        }
    };
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, r_f, s_f) = (df_tg.clone(), r.clone(), s.clone());
    let f = std::thread::spawn(move || run(tg_f, dg1, &r_f, &s_f, s1, c1));
    assert_eq!(
        (run(df_tg.clone(), dg0, r, s, s0, c0), f.join().unwrap()),
        (true, true)
    );
}

fn check_dflash_slot_mismatch(recipe: &Recipe, settings: &Settings) {
    let mut cfg = Config::toy(2, 64);
    (cfg.tied, cfg.stack.taps) = (false, vec![1, 2]);
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let df_tg = stepper::<Norm, Swiglu>(&cfg);
    let base_c = dflash::Config::toy(&spec, 4, 0, 2, 64);
    let dg_base = dflash::stepper::<Norm>(&base_c);
    let dg_s1 = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 1, 64));
    let dg_s6 = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 6, 64));
    let mut win_c = base_c;
    win_c.sliding_window = Some(16);
    let dg_win = dflash::stepper::<Norm>(&win_c);
    check_dflash_pair(&df_tg, (dg_base.clone(), dg_s1), true, (recipe, settings));
    check_dflash_pair(&df_tg, (dg_base.clone(), dg_s6), true, (recipe, settings));
    check_dflash_pair(&df_tg, (dg_base, dg_win), true, (recipe, settings));
}
