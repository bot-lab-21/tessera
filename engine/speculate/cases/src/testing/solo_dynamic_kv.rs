//! Regression tests for solo speculative dynamic KV pool growth.

use super::{open_drafter, spec_events, target_spec};
use tessera_engine::testing::{
    collect_ids, float_weights, gen_ids, host_settings, loopback_links, open_engine, req, two_place,
};
use tessera_engine::{Allowed, Edit, Engine, Error, Event, Guide, Reason, Recipe, Row};
use tessera_engine_hooks::{Hooks, Lanes};
use tessera_models::decoder::{Config, stepper};
use tessera_models::dflash;
use tessera_models::hy4::{self, PlainLatent, dfly};
use tessera_models::keys::{Keys, Offered};
use tessera_models::shared::Swiglu;
use tessera_models::{mla, mtp};
use tessera_speculate::{
    DflyDrafter, DflySpeculate, Drafter, DualSpeculate, MtpDrafter, MtpSpeculate, Speculate,
};
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

#[derive(Clone, Copy)]
enum ResizeFault {
    OverBudget,
    AllocOom,
    FatalGpu,
}

/// Target hooks shim starting a paged pool below `max_pages`.
pub(crate) struct SoloDynamicHooks<'a> {
    inner: &'a mut Engine,
    view: Lanes,
    min_pages: usize,
    max_pages: usize,
    pub(crate) oom_above: Option<usize>,
    fault: ResizeFault,
    pub(crate) resizes: Vec<usize>,
}

impl<'a> SoloDynamicHooks<'a> {
    pub(crate) fn new(inner: &'a mut Engine, min_pages: usize, max_pages: usize) -> Self {
        let l = inner.lanes().expect("paged target");
        let slots = inner.slots();
        let entries = slots * inner.context().div_ceil(l.page);
        let view = Lanes::new(l.page, entries, slots, min_pages);
        Self {
            inner,
            view,
            min_pages,
            max_pages,
            oom_above: None,
            fault: ResizeFault::OverBudget,
            resizes: Vec::new(),
        }
    }

    fn sync_view(&mut self) {
        let patches: Vec<(u32, Vec<u32>)> = self
            .view
            .pending()
            .into_iter()
            .map(|(off, vals)| (off, vals.to_vec()))
            .collect();
        if !patches.is_empty() {
            if let Some(lanes) = self.inner.lanes_mut() {
                lanes.apply(&patches);
            }
            let _ = self.view.take_dirty();
        }
    }

    fn check_rows(&mut self, rows: &[Row]) {
        let cap = self.view.pages() * self.view.page;
        for r in rows {
            assert!(
                (r.position as usize) < cap,
                "row pos {} exceeds physical pool capacity {cap}",
                r.position
            );
        }
        self.sync_view();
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

impl Hooks for SoloDynamicHooks<'_> {
    fwd_hooks! {
        fn context(&self) -> usize;
        fn slots(&self) -> usize;
        fn words(&self) -> Option<usize>;
        fn vocab(&self) -> Option<usize>;
        fn edits_fit(&self, n: usize) -> bool;
        fn stateful(&self) -> bool;
        fn exact_tail_reusable(&self) -> bool;
        fn exact_tail_slack(&self) -> usize;
        fn tap_width(&self) -> Option<usize>;
        fn draft_taps(&self) -> Result<usize, Error>;
        fn draft_vocab_cap(&self) -> Option<usize>;
        fn moe_shape(&self) -> Option<(usize, usize)>;
        fn has_ple(&self) -> bool;
        fn has_tree_verify(&self) -> bool;
        fn rank(&self) -> Option<u32>;
        fn runner(&self) -> &dyn tessera_run::Run;
        fn copy_from(&mut self, dst: tessera_lower::Slot, off: usize, src: u64, n: usize) -> Result<(), Error>;
        fn edited(&self, a: &[&Allowed], e: &[&[Edit]]) -> Result<tessera_engine_hooks::Head, Error>;
        fn settle(&mut self) -> Result<(), Error>;
        fn told(&mut self, m: &[u8]) -> Result<Option<Vec<u8>>, Error>;
        fn told_meta(&mut self, m: &[u8], meta: &[u8]) -> Result<Option<tessera_engine_hooks::ToldMeta>, Error>;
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
        fn grow_kept(&mut self, k: &mut tessera_engine_hooks::Kept, rows: &[Row]) -> Result<(), Error>;
        fn copy_kept_pages(&mut self, page: usize, copies: &[tessera_kv::PageCopy], sparse: Option<bool>) -> Result<(), Error>;
        fn restore_kv(&mut self, k: Option<&mut tessera_engine_hooks::Kept>, s: u32, t: &[u32], sk: usize, lead: bool) -> Result<usize, Error>;
        fn spill_kv(&mut self, k: Option<&tessera_engine_hooks::Kept>, s: u32, h: &[u32], lead: bool) -> ();
        fn sync_min(&mut self, v: usize) -> Result<usize, Error>;
        fn kv_prefix_local(&self, t: &[u32], sk: usize) -> Option<(usize, usize)>;
    }

    fn lanes(&self) -> Option<&Lanes> {
        Some(&self.view)
    }

    fn lanes_mut(&mut self) -> Option<&mut Lanes> {
        Some(&mut self.view)
    }

    fn min_pool_pages(&self) -> usize {
        self.min_pages
    }

    fn max_pool_pages(&self) -> usize {
        self.max_pages
    }

    fn resize_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error> {
        let cur = self.view.pages();
        let got = target_pages.clamp(self.min_pages, self.max_pages);
        if got > cur && self.oom_above.is_some_and(|cap| got > cap) {
            return Err(match self.fault {
                ResizeFault::OverBudget => Error::Run(tessera_run::Error::OverBudget {
                    planned: got as u64,
                    budget: cur as u64,
                }),
                ResizeFault::AllocOom => Error::Run(tessera_run::Error::Gpu(
                    tessera_gpukit::Error::Gpu("buffer allocation"),
                )),
                ResizeFault::FatalGpu => Error::Run(tessera_run::Error::Gpu(
                    tessera_gpukit::Error::Gpu("command buffer"),
                )),
            });
        }
        self.view.set_pool(got);
        self.resizes.push(got);
        Ok(got)
    }

    fn fill_local(&mut self, rows: &[Row]) -> Result<(), Error> {
        self.check_rows(rows);
        Hooks::fill_local(self.inner, rows)
    }

    fn step_taps_only(&mut self, rows: &[Row]) -> Result<tessera_engine_hooks::TapsBuf, Error> {
        self.check_rows(rows);
        Hooks::step_taps_only(self.inner, rows)
    }

    fn step_verify_rows(
        &mut self,
        rows: &[Row],
        picks: &[tessera_engine_hooks::Pick],
    ) -> Result<
        (
            tessera_engine_hooks::VerifyOut,
            tessera_engine_hooks::TapsBuf,
        ),
        Error,
    > {
        self.check_rows(rows);
        Hooks::step_verify_rows(self.inner, rows, picks)
    }

    fn prefill_pick(
        &mut self,
        rows: &[Row],
        sm: &mut tessera_engine_hooks::sample::Sampler,
    ) -> Result<(u32, tessera_engine_hooks::TapsBuf), Error> {
        self.check_rows(rows);
        Hooks::prefill_pick(self.inner, rows, sm)
    }

    fn logits_local(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        taps: bool,
        peek: bool,
    ) -> Result<(Vec<f32>, usize, Option<tessera_engine_hooks::TapsBuf>), Error> {
        self.check_rows(rows);
        Hooks::logits_local(self.inner, rows, picks, taps, peek)
    }

    fn launch_local(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        head: tessera_engine_hooks::Head,
        taps: bool,
        peek: bool,
    ) -> Result<(Vec<u32>, Option<tessera_engine_hooks::TapsBuf>), Error> {
        self.check_rows(rows);
        Hooks::launch_local(self.inner, rows, picks, head, taps, peek)
    }
}

fn paged_recipe() -> Recipe {
    Recipe {
        kept: &tessera_lower::kept::PAGED16,
        ..Recipe::default()
    }
}

fn done_reason(events: &[Event]) -> Option<Reason> {
    events.iter().rev().find_map(|e| match *e {
        Event::Done(r) => Some(r),
        _ => None,
    })
}

/// Guide forcing a burst after the first free anchor token.
struct DelayedBurst {
    seen_free: bool,
    burst: Vec<u32>,
    pos: usize,
}

impl Guide for DelayedBurst {
    fn allowed(&mut self) -> Result<Allowed, Box<dyn std::error::Error + Send + Sync>> {
        if self.seen_free
            && let Some(&tok) = self.burst.get(self.pos)
        {
            return Ok(Allowed::One(tok));
        }
        Ok(Allowed::Any)
    }

    fn accept(&mut self, token: u32) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        if !self.seen_free {
            self.seen_free = true;
        } else if let Some(&want) = self.burst.get(self.pos) {
            if token != want {
                return Err("unexpected token".into());
            }
            self.pos += 1;
        }
        Ok(())
    }
}

/// Guide forcing a fixed prefix before free generation.
struct ForcedPrefix {
    prefix: Vec<u32>,
    pos: usize,
}

impl Guide for ForcedPrefix {
    fn allowed(&mut self) -> Result<Allowed, Box<dyn std::error::Error + Send + Sync>> {
        if let Some(&tok) = self.prefix.get(self.pos) {
            Ok(Allowed::One(tok))
        } else {
            Ok(Allowed::Any)
        }
    }

    fn accept(&mut self, token: u32) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        if let Some(&want) = self.prefix.get(self.pos)
            && token != want
        {
            return Err("unexpected token".into());
        }
        self.pos += 1;
        Ok(())
    }
}

pub fn solo_dflash_grows() {
    let settings = host_settings();
    let p_long: Vec<u32> = (0..40).map(|i| ((i * 5) % 13) + 1).collect();
    let p_short: Vec<u32> = (0..24).map(|i| ((i * 3) % 13) + 1).collect();

    for slots in [1usize, 2] {
        let mut cfg = Config::toy(slots as u64, 64);
        cfg.tied = false;
        cfg.stack.taps = vec![1, 2];
        let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
        let t_graph = stepper::<Norm, Swiglu>(&cfg);
        let d_graph = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, slots as u64, 64));
        let tw = weights(&t_graph, &mut Noise(211));
        let dw = weights(&d_graph, &mut Noise(213));

        let mut base = open_engine(&t_graph, &tw, 64, &Recipe::default(), &settings);
        let want_long = gen_ids(&mut base, req(&p_long, 10));
        let want_short = gen_ids(&mut base, req(&p_short, 16));

        let mut te = open_engine(&t_graph, &tw, 64, &paged_recipe(), &settings);
        let mut dr = open_drafter(&d_graph, &dw, 64, 4, 0, &settings);
        let max_pages = slots * 4;
        let mut hooks = SoloDynamicHooks::new(&mut te, 2, max_pages);

        let (evs, _) = spec_events(|e| {
            Speculate::new(&mut hooks, &mut dr)
                .unwrap()
                .generate(req(&p_long, 10), e)
        });
        assert_eq!(done_reason(&evs), Some(Reason::Length), "slots={slots}");
        assert_eq!(collect_ids(&evs), want_long, "slots={slots} long prompt");
        assert!(hooks.view.pages() >= 3, "slots={slots} {:?}", hooks.resizes);

        // Decode-time growth crossing the initial pool boundary.
        let mut te2 = open_engine(&t_graph, &tw, 64, &paged_recipe(), &settings);
        let mut dr2 = open_drafter(&d_graph, &dw, 64, 4, 0, &settings);
        let mut hooks2 = SoloDynamicHooks::new(&mut te2, 2, max_pages);
        let (evs2, _) = spec_events(|e| {
            Speculate::new(&mut hooks2, &mut dr2)
                .unwrap()
                .generate(req(&p_short, 16), e)
        });
        assert_eq!(done_reason(&evs2), Some(Reason::Length), "slots={slots}");
        assert_eq!(collect_ids(&evs2), want_short, "slots={slots} mid-decode");
        assert!(
            hooks2.view.pages() >= 3,
            "slots={slots} {:?}",
            hooks2.resizes
        );
    }
}

pub fn solo_mtp_dual_grow() {
    let settings = host_settings();
    let p_long: Vec<u32> = (0..40).map(|i| ((i * 7) % 13) + 1).collect();

    for slots in [1usize, 2] {
        let mut mc = mla::Config::glm53_small();
        (mc.stack.max_seqs, mc.stack.max_context) = (slots as u64, 64);
        mc.stack.taps = vec![mtp::tap_layer(&mc)];
        let t_graph = mla::stepper::<mla::Moe>(&mc);
        let m_graph = mtp::stepper::<mla::Moe>(&mtp::config(&mc, false));
        let tw = weights(&t_graph, &mut Noise(223));
        let mw = float_weights(&m_graph, 227);

        let mut base = open_engine(&t_graph, &tw, 64, &Recipe::default(), &settings);
        let want = gen_ids(&mut base, req(&p_long, 10));

        // MtpSpeculate on reduced initial target pool.
        let mut te = open_engine(&t_graph, &tw, 64, &paged_recipe(), &settings);
        let mut mtp_dr =
            MtpDrafter::open(m_graph.clone(), 64, &Recipe::default(), &settings).unwrap();
        mtp_dr.load(&mw).unwrap();
        let mut hooks = SoloDynamicHooks::new(&mut te, 2, slots * 4);
        let (evs, _) = spec_events(|e| {
            MtpSpeculate::new(&mut hooks, &mut mtp_dr, 2)
                .unwrap()
                .generate(req(&p_long, 10), e)
        });
        assert_eq!(done_reason(&evs), Some(Reason::Length), "mtp slots={slots}");
        assert_eq!(collect_ids(&evs), want, "mtp slots={slots}");
        assert!(hooks.view.pages() >= 3);

        // Shorter MTP drafter context skips tail prefill cleanly.
        if slots == 1 {
            let mut te_s = open_engine(&t_graph, &tw, 64, &paged_recipe(), &settings);
            let mut mtp_s =
                MtpDrafter::open(m_graph.clone(), 32, &Recipe::default(), &settings).unwrap();
            mtp_s.load(&mw).unwrap();
            let mut hooks_s = SoloDynamicHooks::new(&mut te_s, 2, 4);
            let (evs_s, _) = spec_events(|e| {
                MtpSpeculate::new(&mut hooks_s, &mut mtp_s, 2)
                    .unwrap()
                    .generate(req(&p_long, 6), e)
            });
            assert_eq!(done_reason(&evs_s), Some(Reason::Length));
            assert_eq!(collect_ids(&evs_s), want[..6]);
        }

        // DualSpeculate on reduced initial target pool.
        let mut dc = mla::Config::glm53_small();
        (dc.stack.max_seqs, dc.stack.max_context) = (slots as u64, 64);
        let mtp_tap = mtp::tap_layer(&dc);
        dc.stack.taps = vec![1, mtp_tap];
        let dt_graph = mla::stepper::<mla::Moe>(&dc);
        let d_cfg = dflash::Config::toy(
            &target_spec(dc.stack.vocab, dc.stack.hidden, 1, false),
            4,
            0,
            slots as u64,
            64,
        );
        let d_graph = dflash::stepper::<Norm>(&d_cfg);
        let dtw = weights(&dt_graph, &mut Noise(223));
        let dw = weights(&d_graph, &mut Noise(229));

        let mut base2 = open_engine(&dt_graph, &dtw, 64, &Recipe::default(), &settings);
        let want2 = gen_ids(&mut base2, req(&p_long, 10));

        let mut te2 = open_engine(&dt_graph, &dtw, 64, &paged_recipe(), &settings);
        let mut dr2 = open_drafter(&d_graph, &dw, 64, 4, 0, &settings);
        let mut mtp2 = MtpDrafter::open(m_graph, 64, &Recipe::default(), &settings).unwrap();
        mtp2.load(&mw).unwrap();
        let mut hooks2 = SoloDynamicHooks::new(&mut te2, 2, slots * 4);
        let (evs2, _) = spec_events(|e| {
            DualSpeculate::new(&mut hooks2, &mut dr2, &mut mtp2, 2)
                .unwrap()
                .generate(req(&p_long, 10), e)
        });
        assert_eq!(
            done_reason(&evs2),
            Some(Reason::Length),
            "dual slots={slots}"
        );
        assert_eq!(collect_ids(&evs2), want2, "dual slots={slots}");
        assert!(hooks2.view.pages() >= 3);
    }
}

/// Builds plain, tapped, and DFly2 graphs for `hy4_small`.
pub(crate) fn dfly_graphs(
    slots: u64,
    ctx: u64,
) -> (
    tessera_graph::Graph,
    tessera_graph::Graph,
    tessera_graph::Graph,
    dfly::DflyConfig,
) {
    let mut cfg = hy4::Config::hy4_small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (slots, ctx);
    let offers = [Offered::value(
        "config.json",
        serde_json::json!({
            "dfly_num_hidden_layers": 1,
            "dfly_target_kv_layers": [1],
            "dfly_mask_token_id": cfg.stack.vocab - 1,
        }),
    )];
    let dcfg = dfly::DflyConfig::read(&mut Keys::new(&offers), &cfg, 3).unwrap();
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

pub fn solo_dfly_grows() {
    let settings = host_settings();
    let (plain_g, tap_g, dfly_g, dcfg) = dfly_graphs(1, 64);

    let tw = float_weights(&plain_g, 233);
    let dw = float_weights(&dfly_g, 239);
    let p_long: Vec<u32> = (0..40).map(|i| ((i * 5) % 13) + 1).collect();

    let mut base = Engine::open(plain_g, 64, &Recipe::default(), &settings).unwrap();
    base.load(&tw).unwrap();
    let want = gen_ids(&mut base, req(&p_long, 8));

    let mut te = Engine::open(tap_g, 64, &paged_recipe(), &settings).unwrap();
    te.load(&tw).unwrap();
    let mut dr =
        DflyDrafter::open(dfly_g, 64, dcfg.mask_token, &Recipe::default(), &settings).unwrap();
    for (at, w) in dw.iter().enumerate() {
        dr.load_weight(at as u32, w).unwrap();
    }
    let mut hooks = SoloDynamicHooks::new(&mut te, 2, 4);
    let (evs, _) = spec_events(|e| {
        DflySpeculate::new(&mut hooks, &mut dr)
            .unwrap()
            .generate(req(&p_long, 8), e)
    });
    assert_eq!(done_reason(&evs), Some(Reason::Length));
    assert_eq!(collect_ids(&evs), want);
    assert!(hooks.view.pages() >= 3);
}

pub fn solo_guided_grows() {
    let settings = host_settings();
    let mut cfg = Config::toy(1, 64);
    cfg.tied = false;
    cfg.stack.taps = vec![1, 2];
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let t_graph = stepper::<Norm, Swiglu>(&cfg);
    let d_graph = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 1, 64));
    let tw = weights(&t_graph, &mut Noise(241));
    let dw = weights(&d_graph, &mut Noise(251));

    // 29 prompt plus 5 forced tokens crosses 32 rows.
    let prompt: Vec<u32> = (0..29).map(|i| ((i * 3) % 13) + 1).collect();
    let forced = vec![2u32, 4, 6, 8, 10];
    let make_req = || {
        let mut r = req(&prompt, 12);
        r.guide = Some(Box::new(ForcedPrefix {
            prefix: forced.clone(),
            pos: 0,
        }));
        r
    };

    let mut base = open_engine(&t_graph, &tw, 64, &Recipe::default(), &settings);
    let want = gen_ids(&mut base, make_req());

    let mut te = open_engine(&t_graph, &tw, 64, &paged_recipe(), &settings);
    let mut dr = open_drafter(&d_graph, &dw, 64, 4, 0, &settings);
    let mut hooks = SoloDynamicHooks::new(&mut te, 2, 4);
    let (evs, _) = spec_events(|e| {
        Speculate::new(&mut hooks, &mut dr)
            .unwrap()
            .generate(make_req(), e)
    });
    assert_eq!(done_reason(&evs), Some(Reason::Length));
    assert_eq!(collect_ids(&evs), want);
    assert!(hooks.view.pages() >= 3);

    // Post-anchor forced burst drains a long queue across 32 rows.
    let burst = vec![2u32, 3, 4, 5, 6, 7, 8, 9];
    let make_delayed = || {
        let mut r = req(&prompt, 12);
        r.guide = Some(Box::new(DelayedBurst {
            seen_free: false,
            burst: burst.clone(),
            pos: 0,
        }));
        r
    };
    let mut base_d = open_engine(&t_graph, &tw, 64, &Recipe::default(), &settings);
    let want_d = gen_ids(&mut base_d, make_delayed());

    let mut te_d = open_engine(&t_graph, &tw, 64, &paged_recipe(), &settings);
    let mut dr_d = open_drafter(&d_graph, &dw, 64, 4, 0, &settings);
    let mut hooks_d = SoloDynamicHooks::new(&mut te_d, 2, 4);
    let (evs_d, _) = spec_events(|e| {
        Speculate::new(&mut hooks_d, &mut dr_d)
            .unwrap()
            .with_prefill_chunk(4)
            .generate(make_delayed(), e)
    });
    assert_eq!(done_reason(&evs_d), Some(Reason::Length));
    assert_eq!(collect_ids(&evs_d), want_d);
    assert!(hooks_d.view.pages() >= 3);
}

pub fn solo_fixed_oom_cap() {
    let settings = host_settings();
    let p_long: Vec<u32> = (0..40).map(|i| ((i * 5) % 13) + 1).collect();
    let p_over: Vec<u32> = (0..65).map(|i| ((i * 3) % 13) + 1).collect();

    for slots in [1usize, 2] {
        let mut cfg = Config::toy(slots as u64, 64);
        cfg.tied = false;
        cfg.stack.taps = vec![1, 2];
        let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
        let t_graph = stepper::<Norm, Swiglu>(&cfg);
        let d_graph = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, slots as u64, 64));
        let tw = weights(&t_graph, &mut Noise(257));
        let dw = weights(&d_graph, &mut Noise(263));

        // Fixed small pool rejects prompts above its max_pages.
        let mut te = open_engine(&t_graph, &tw, 64, &paged_recipe(), &settings);
        let mut dr = open_drafter(&d_graph, &dw, 64, 4, 0, &settings);
        let mut fixed = SoloDynamicHooks::new(&mut te, 2, 2);
        let (evs, _) = spec_events(|e| {
            Speculate::new(&mut fixed, &mut dr)
                .unwrap()
                .generate(req(&p_long, 8), e)
        });
        assert!(collect_ids(&evs).is_empty());
        assert_eq!(done_reason(&evs), Some(Reason::Context));

        // Growable pool hitting OverBudget rejects cleanly with Context.
        let mut te2 = open_engine(&t_graph, &tw, 64, &paged_recipe(), &settings);
        let mut dr2 = open_drafter(&d_graph, &dw, 64, 4, 0, &settings);
        let mut oom = SoloDynamicHooks::new(&mut te2, 2, slots * 4);
        oom.oom_above = Some(0);
        let (evs2, _) = spec_events(|e| {
            Speculate::new(&mut oom, &mut dr2)
                .unwrap()
                .generate(req(&p_long, 8), e)
        });
        assert!(collect_ids(&evs2).is_empty());
        assert_eq!(done_reason(&evs2), Some(Reason::Context));

        // Doubled goal OOM retries at exact need for both faults.
        for fault in [ResizeFault::OverBudget, ResizeFault::AllocOom] {
            let mut te_r = open_engine(&t_graph, &tw, 64, &paged_recipe(), &settings);
            let mut dr_r = open_drafter(&d_graph, &dw, 64, 4, 0, &settings);
            let mut retry = SoloDynamicHooks::new(&mut te_r, 2, slots * 4);
            retry.oom_above = Some(3);
            retry.fault = fault;
            let mut base_r = open_engine(&t_graph, &tw, 64, &Recipe::default(), &settings);
            let want_r = gen_ids(&mut base_r, req(&p_long, 4));
            let (evs_r, _) = spec_events(|e| {
                Speculate::new(&mut retry, &mut dr_r)
                    .unwrap()
                    .generate(req(&p_long, 4), e)
            });
            assert_eq!(done_reason(&evs_r), Some(Reason::Length), "slots={slots}");
            assert_eq!(collect_ids(&evs_r), want_r, "slots={slots}");
            assert_eq!(retry.view.pages(), 3, "slots={slots}");
        }

        // Non-OOM GPU error aborts instead of falling back to Context.
        let mut te_f = open_engine(&t_graph, &tw, 64, &paged_recipe(), &settings);
        let mut dr_f = open_drafter(&d_graph, &dw, 64, 4, 0, &settings);
        let mut fatal = SoloDynamicHooks::new(&mut te_f, 2, slots * 4);
        fatal.oom_above = Some(0);
        fatal.fault = ResizeFault::FatalGpu;
        let err = Speculate::new(&mut fatal, &mut dr_f)
            .unwrap()
            .generate(req(&p_long, 4), &mut |_| true);
        assert!(
            matches!(err, Err(Error::Run(tessera_run::Error::Gpu(_)))),
            "expected fatal GPU error, got {err:?}"
        );

        // Prompt past target context still returns Context.
        let (evs3, _) = spec_events(|e| {
            Speculate::new(&mut oom, &mut dr2)
                .unwrap()
                .generate(req(&p_over, 8), e)
        });
        assert!(collect_ids(&evs3).is_empty());
        assert_eq!(done_reason(&evs3), Some(Reason::Context));

        // Mid-decode OOM truncates drafts and stops cleanly with Context.
        let p_short: Vec<u32> = (0..24).map(|i| ((i * 3) % 13) + 1).collect();
        let mut base = open_engine(&t_graph, &tw, 64, &Recipe::default(), &settings);
        let want_short = gen_ids(&mut base, req(&p_short, 20));
        let (evs4, _) = spec_events(|e| {
            Speculate::new(&mut oom, &mut dr2)
                .unwrap()
                .generate(req(&p_short, 20), e)
        });
        let got4 = collect_ids(&evs4);
        assert_eq!(done_reason(&evs4), Some(Reason::Context), "slots={slots}");
        assert!(!got4.is_empty() && got4.len() <= 9, "got {}", got4.len());
        // Wide linear proposal OOM retries mandatory anchor before capping.
        if slots == 1 {
            let p32: Vec<u32> = (0..32).map(|i| ((i * 5) % 13) + 1).collect();
            let dg17 = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 17, 0, 1, 64));
            let dw17 = weights(&dg17, &mut Noise(271));
            let mut te_w = open_engine(&t_graph, &tw, 64, &paged_recipe(), &settings);
            let mut dr_w = open_drafter(&dg17, &dw17, 64, 17, 0, &settings);
            let mut cap3 = SoloDynamicHooks::new(&mut te_w, 2, 4);
            cap3.oom_above = Some(3);
            let mut base_w = open_engine(&t_graph, &tw, 64, &Recipe::default(), &settings);
            let want_w = gen_ids(&mut base_w, req(&p32, 20));
            let (evs_w, _) = spec_events(|e| {
                Speculate::new(&mut cap3, &mut dr_w)
                    .unwrap()
                    .generate(req(&p32, 20), e)
            });
            let got_w = collect_ids(&evs_w);
            assert_eq!(done_reason(&evs_w), Some(Reason::Context));
            assert_eq!(cap3.view.pages(), 3);
            assert_eq!(got_w.len(), 17);
            assert_eq!(got_w, want_w[..got_w.len()]);
        }
        assert_eq!(got4, want_short[..got4.len()], "slots={slots}");
    }
}

pub fn solo_resets_slot0() {
    let settings = host_settings();
    let mut cfg = Config::toy(1, 64);
    cfg.tied = false;
    cfg.stack.taps = vec![1, 2];
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let t_graph = stepper::<Norm, Swiglu>(&cfg);
    let d_graph = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 1, 64));
    let tw = weights(&t_graph, &mut Noise(269));
    let dw = weights(&d_graph, &mut Noise(271));
    let prompt: Vec<u32> = (0..40).map(|i| ((i * 5) % 13) + 1).collect();

    let mut base = open_engine(&t_graph, &tw, 64, &Recipe::default(), &settings);
    let want = gen_ids(&mut base, req(&prompt, 10));

    for min_pages in [2usize, 4] {
        let mut te = open_engine(&t_graph, &tw, 64, &paged_recipe(), &settings);
        let mut dr = open_drafter(&d_graph, &dw, 64, 4, 0, &settings);
        let mut hooks = SoloDynamicHooks::new(&mut te, min_pages, 4);
        // Simulate a prior Batch scrambling slot zero's page table.
        hooks.view.set(0, &[1, 0, 3, 2]);
        hooks.sync_view();
        let (evs, _) = spec_events(|e| {
            Speculate::new(&mut hooks, &mut dr)
                .unwrap()
                .generate(req(&prompt, 10), e)
        });
        assert_eq!(done_reason(&evs), Some(Reason::Length));
        assert_eq!(collect_ids(&evs), want, "min_pages={min_pages}");
    }
}

/// Opens one paged rank engine and loads weights from `seed`.
fn open_ranked_paged<S, C>(
    graph: tessera_graph::Graph,
    settings: &tessera_engine::Settings,
    seed: u64,
    sums: S,
    control: C,
) -> Engine
where
    S: tessera_engine::comm::Transport + 'static,
    C: tessera_engine::comm::Transport + 'static,
{
    let tw = float_weights(&graph, seed);
    let mut te = Engine::open_ranked(
        graph,
        64,
        (&paged_recipe(), settings),
        two_place(false),
        sums,
        Box::new(control),
    )
    .unwrap();
    te.load(&tw).unwrap();
    te
}

/// Runs a 2-rank paged TP solo test.
fn run_tp_pair<F, L>(
    t_graph: &tessera_graph::Graph,
    settings: &tessera_engine::Settings,
    seed: u64,
    (l_max, f_max, f_oom): (usize, usize, bool),
    follow: F,
    lead: L,
) -> (Vec<Event>, usize, usize)
where
    F: FnOnce(
            &mut SoloDynamicHooks<'_>,
            Box<dyn tessera_engine::comm::Transport>,
        ) -> Result<(), Error>
        + Send
        + 'static,
    L: FnOnce(
        &mut SoloDynamicHooks<'_>,
        Box<dyn tessera_engine::comm::Transport>,
        &mut dyn FnMut(Event) -> bool,
    ) -> Result<tessera_speculate::SpecStats, Error>,
{
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, s_f) = (t_graph.clone(), settings.clone());
    let handle = std::thread::spawn(move || {
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let mut te = open_ranked_paged(tg_f, &s_f, seed, ts, c1);
        let mut hooks = SoloDynamicHooks::new(&mut te, 2, f_max);
        hooks.oom_above = f_oom.then_some(0);
        let res = follow(&mut hooks, Box::new(ds));
        (res, hooks.view.pages())
    });

    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut te = open_ranked_paged(t_graph.clone(), settings, seed, ts, c0);
    let mut hooks = SoloDynamicHooks::new(&mut te, 2, l_max);
    let (evs, _) = spec_events(|e| lead(&mut hooks, Box::new(ds), e));
    let l_pages = hooks.view.pages();
    te.dismiss().unwrap();
    let (f_res, f_pages) = handle.join().unwrap();
    f_res.unwrap();
    (evs, l_pages, f_pages)
}

pub fn solo_tp_grows() {
    let settings = host_settings();
    let p_long: Vec<u32> = (0..40).map(|i| ((i * 5) % 13) + 1).collect();

    for slots in [1usize, 2] {
        let mut cfg = Config::toy(slots as u64, 64);
        cfg.tied = false;
        cfg.stack.taps = vec![1, 2];
        let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
        let t_graph = stepper::<Norm, Swiglu>(&cfg);
        let d_graph = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, slots as u64, 64));
        let tw_plain = weights(&t_graph, &mut Noise(277));
        let mut base = open_engine(&t_graph, &tw_plain, 64, &Recipe::default(), &settings);
        let want = gen_ids(&mut base, req(&p_long, 8));

        let run_tp = |f_oom: bool, f_max: usize| {
            let (dg_f, s_f) = (d_graph.clone(), settings.clone());
            let (dg_l, s_l) = (d_graph.clone(), settings.clone());
            run_tp_pair(
                &t_graph,
                &settings,
                277,
                (slots * 4, f_max, f_oom),
                move |hooks, ds| {
                    let dw = float_weights(&dg_f, 281);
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
                    dr.load(&dw).unwrap();
                    Speculate::new(hooks, &mut dr).unwrap().follow()
                },
                |hooks, ds, emit| {
                    let dw = float_weights(&dg_l, 281);
                    let mut dr = Drafter::open_ranked(
                        dg_l,
                        64,
                        4,
                        0,
                        (&Recipe::default(), &s_l),
                        two_place(false),
                        ds,
                        None,
                    )
                    .unwrap();
                    dr.load(&dw).unwrap();
                    Speculate::new(hooks, &mut dr)
                        .unwrap()
                        .generate(req(&p_long, 8), emit)
                },
            )
        };

        // Both ranks grow in lockstep and match non-paged baseline.
        let (evs, l_pages, f_pages) = run_tp(false, slots * 4);
        assert_eq!(done_reason(&evs), Some(Reason::Length), "tp slots={slots}");
        assert_eq!(collect_ids(&evs), want, "tp slots={slots}");
        assert!(l_pages >= 3 && l_pages == f_pages, "{l_pages} vs {f_pages}");

        // Asymmetric OOM rolls rank 0 back and returns Context cleanly.
        let (evs_oom, l_pages_oom, f_pages_oom) = run_tp(true, slots * 4);
        assert!(collect_ids(&evs_oom).is_empty(), "tp oom slots={slots}");
        assert_eq!(
            done_reason(&evs_oom),
            Some(Reason::Context),
            "tp oom slots={slots}"
        );
        assert_eq!((l_pages_oom, f_pages_oom), (2, 2));

        // Lower follower max_pages agrees Context without desync.
        let (evs_cap, l_pages_cap, f_pages_cap) = run_tp(false, 2);
        assert!(collect_ids(&evs_cap).is_empty(), "tp cap slots={slots}");
        assert_eq!(
            done_reason(&evs_cap),
            Some(Reason::Context),
            "tp cap slots={slots}"
        );
        assert_eq!((l_pages_cap, f_pages_cap), (2, 2));
    }
}

pub fn solo_tp_paged_drafter() {
    let settings = host_settings();
    let mut mc = mla::Config::glm53_small();
    (mc.stack.max_seqs, mc.stack.max_context) = (1, 64);
    mc.stack.taps = vec![mtp::tap_layer(&mc)];
    let t_graph = mla::stepper::<mla::Moe>(&mc);
    let d_graph = mtp::stepper::<mla::Moe>(&mtp::config(&mc, false));
    let p_mid: Vec<u32> = (0..24).map(|i| ((i * 3) % 13) + 1).collect();
    let p_long: Vec<u32> = (0..40).map(|i| ((i * 5) % 13) + 1).collect();

    let tw_plain = weights(&t_graph, &mut Noise(293));
    let mut base = open_engine(&t_graph, &tw_plain, 64, &Recipe::default(), &settings);
    let want_mid = gen_ids(&mut base, req(&p_mid, 16));
    let want_long = gen_ids(&mut base, req(&p_long, 8));

    // Asymmetric paged and dense MTP contexts agree cap and padding.
    for (paged_dr, f_dctx, prompt, max_toks, want) in [
        (true, 64usize, &p_long[..], 8usize, &want_long),
        (true, 48usize, &p_long[..], 8usize, &want_long),
        (true, 32usize, &p_mid[..], 16usize, &want_mid),
        (false, 32usize, &p_long[..], 8usize, &want_long),
    ] {
        let (dg_f, s_f) = (d_graph.clone(), settings.clone());
        let (dg_l, s_l) = (d_graph.clone(), settings.clone());
        let dr_recipe = if paged_dr {
            paged_recipe()
        } else {
            Recipe::default()
        };
        let dr_recipe_f = dr_recipe.clone();
        let (evs, l_pages, f_pages) = run_tp_pair(
            &t_graph,
            &settings,
            293,
            (4, 4, false),
            move |hooks, ds| {
                let dw = float_weights(&dg_f, 307);
                let mut dr = MtpDrafter::open_ranked(
                    dg_f,
                    f_dctx,
                    (&dr_recipe_f, &s_f),
                    two_place(false),
                    ds,
                )
                .unwrap();
                dr.load(&dw).unwrap();
                MtpSpeculate::new(hooks, &mut dr, 2).unwrap().follow()
            },
            |hooks, ds, emit| {
                let dw = float_weights(&dg_l, 307);
                let mut dr =
                    MtpDrafter::open_ranked(dg_l, 64, (&dr_recipe, &s_l), two_place(false), ds)
                        .unwrap();
                dr.load(&dw).unwrap();
                MtpSpeculate::new(hooks, &mut dr, 2)
                    .unwrap()
                    .generate(req(prompt, max_toks), emit)
            },
        );
        assert_eq!(done_reason(&evs), Some(Reason::Length));
        assert_eq!(&collect_ids(&evs), want);
        assert!(l_pages >= 3 && l_pages == f_pages);
    }
}
