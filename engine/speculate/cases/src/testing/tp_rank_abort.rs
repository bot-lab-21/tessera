//! Rank host-transport abort and separate-control drain tests.

use super::tp_kv_grow::{dflash_pair, dfly_graphs, load_dfly, open_target, req};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use tessera_engine::Recipe;
use tessera_engine::comm::{Error as CommError, Transport};
use tessera_engine::testing::{float_weights, host_settings, loopback_links, two_place};
use tessera_engine_hooks::{Error as HookError, Hooks, TapsIn};
use tessera_graph::{DType, DimExpr, DimName, Node, NodeId, Op, Role, Shape, TensorType, View};
use tessera_lower::kernels::{AllGather, AllReduce};
use tessera_lower::{KernelRef, Plan, Slot, Step};
use tessera_run::testing::host;
use tessera_run::{Error as RunError, Rank, Run};
use tessera_speculate::{BatchDFlash, DflyDrafter, Drafter};
use tessera_speculate_core::dfly::DflySeq;

struct CapTransport<T> {
    inner: T,
    cap: usize,
    armed: Arc<AtomicBool>,
}

impl<T: Transport> Transport for CapTransport<T> {
    fn rank(&self) -> u32 {
        self.inner.rank()
    }
    fn ranks(&self) -> u32 {
        self.inner.ranks()
    }
    fn exchange(&mut self, part: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        if self.armed.load(Ordering::SeqCst) && part.len() > self.cap {
            return Err(CommError::Fit("cap".into()));
        }
        self.inner.exchange(part)
    }
}

fn cross_step(kernel: KernelRef, rule: &'static str, read: Slot, write: Slot) -> Step {
    Step {
        kernel,
        rule,
        site: None,
        reads: vec![read],
        write,
        also: Vec::new(),
        covers: vec![NodeId(0)],
        lane: 1,
        table: None,
        index_table: None,
        zone: 0,
    }
}

/// Ragged Fit and U32 AllReduce abort cleanly across ranks.
pub fn tp_rank_fit_u32() {
    let ag_plan = |rank, in_len, out_len| Plan {
        id: Plan::fresh(),
        rank,
        ranks: 2,
        buffers: vec![in_len * 4, out_len * 4],
        zones: vec![0, 0],
        steps: vec![cross_step(
            KernelRef::new(AllGather {
                len: out_len,
                rows: 1,
                bf16: false,
                widths: Vec::new(),
            }),
            "all_gather",
            Slot::floats(0, in_len),
            Slot::floats(1, out_len),
        )],
        ..Plan::default()
    };
    let [[l0, l1], _] = loopback_links();
    let armed = Arc::new(AtomicBool::new(true));
    let c0 = CapTransport {
        inner: l0,
        cap: 16,
        armed: armed.clone(),
    };
    let c1 = CapTransport {
        inner: l1,
        cap: 16,
        armed,
    };
    let (p0, p1) = (ag_plan(0, 8, 12), ag_plan(1, 4, 12));
    let h = std::thread::spawn(move || {
        let mut r1 = Rank::open(p1, &host(), c1).unwrap();
        r1.write(
            Slot::floats(0, 4),
            tessera_interp::Tensor::f32(vec![4], vec![1.0; 4]).view(),
        )
        .unwrap();
        let ran = r1.submit(0..1);
        assert!(matches!(r1.agree_prep(ran), Err(RunError::RankOrder)));
        r1.agree_prep(Ok(())).unwrap();
    });
    let mut r0 = Rank::open(p0, &host(), c0).unwrap();
    r0.write(
        Slot::floats(0, 8),
        tessera_interp::Tensor::f32(vec![8], vec![1.0; 8]).view(),
    )
    .unwrap();
    let ran = r0.submit(0..1);
    assert!(matches!(
        r0.agree_prep(ran),
        Err(RunError::Comm(CommError::Fit(_)))
    ));
    r0.agree_prep(Ok(())).unwrap();
    h.join().unwrap();

    // Non-float U32 AllReduce aborts instead of panicking.
    let u32_plan = |rank| Plan {
        id: Plan::fresh(),
        rank,
        ranks: 2,
        buffers: vec![16, 16],
        zones: vec![0, 0],
        steps: vec![cross_step(
            KernelRef::new(AllReduce {
                len: 4,
                wire: DType::F32,
                bf16: false,
            }),
            "all_reduce",
            Slot {
                form: tessera_lower::form::U32_FORM,
                ..Slot::floats(0, 4)
            },
            Slot::floats(1, 4),
        )],
        ..Plan::default()
    };
    let [[u0, u1], _] = loopback_links();
    let (p0, p1) = (u32_plan(0), u32_plan(1));
    let h = std::thread::spawn(move || {
        let mut r1 = Rank::open(p1, &host(), u1).unwrap();
        let ran = r1.submit(0..1);
        assert!(matches!(r1.agree_prep(ran), Err(RunError::RankOrder)));
        r1.agree_prep(Ok(())).unwrap();
    });
    let mut r0 = Rank::open(p0, &host(), u0).unwrap();
    let ran = r0.submit(0..1);
    assert!(matches!(r0.agree_prep(ran), Err(RunError::RankOrder)));
    r0.agree_prep(Ok(())).unwrap();
    h.join().unwrap();
}

/// Separate-control drafter agrees on sums before control on Fit.
pub fn tp_drafter_sums_first() {
    let (tg, dg, _) = dflash_pair();
    let prompt = [1u32, 2, 3];
    let (recipe, settings) = (Recipe::default(), host_settings());
    let [[s0, s1], [c0, c1]] = loopback_links();
    let [[ds0, ds1], _] = loopback_links();
    let armed = Arc::new(AtomicBool::new(false));
    let (tg_f, dg_f, r_f, st_f) = (tg.clone(), dg.clone(), recipe.clone(), settings.clone());
    let f = std::thread::spawn(move || {
        let mut te = open_target(&tg_f, 197, (&r_f, &st_f), Box::new(s1), Box::new(c1));
        let mut dr = Drafter::open_ranked(
            dg_f.clone(),
            64,
            4,
            0,
            (&Recipe::default(), &st_f),
            two_place(false),
            Box::new(ds1),
            None,
        )
        .unwrap();
        dr.load(&float_weights(&dg_f, 211)).unwrap();
        let mut b = tessera_speculate::BatchDFlash::new(&mut te, &mut dr).unwrap();
        b.follow().is_err()
    });
    let capped = CapTransport {
        inner: ds0,
        cap: 16,
        armed: armed.clone(),
    };
    let mut te = open_target(&tg, 197, (&recipe, &settings), Box::new(s0), Box::new(c0));
    let mut dr = Drafter::open_ranked(
        dg.clone(),
        64,
        4,
        0,
        (&Recipe::default(), &settings),
        two_place(false),
        Box::new(capped),
        None,
    )
    .unwrap();
    dr.load(&float_weights(&dg, 211)).unwrap();
    let mut b = tessera_speculate::BatchDFlash::new(&mut te, &mut dr).unwrap();
    armed.store(true, Ordering::SeqCst);
    b.submit(req(&prompt, 4), Box::new(|_| true));
    let mut res = Ok(true);
    while matches!(res, Ok(true)) {
        res = b.step();
    }
    assert!(f.join().unwrap() && res.is_err());
}

fn open_dflash_cap(
    dg: tessera_graph::Graph,
    st: &tessera_engine::Settings,
    ds: Box<dyn Transport>,
) -> Drafter {
    Drafter::open_ranked(
        dg,
        64,
        4,
        0,
        (&Recipe::default(), st),
        two_place(false),
        ds,
        None,
    )
    .unwrap()
}

/// Ragged `agree_bytes` Fit aborts cleanly across ranks.
pub fn tp_agree_bytes_fit() {
    let (tg, dg, _) = dflash_pair();
    let vocab = dg
        .dims
        .iter()
        .find(|d| d.name == DimName::Vocab)
        .unwrap()
        .size
        .max() as u32;
    let (recipe, settings) = (Recipe::default(), host_settings());
    let [[s0, s1], [c0, c1]] = loopback_links();
    let armed = Arc::new(AtomicBool::new(false));
    let bar = Arc::new(Barrier::new(2));
    let (tg_f, dg_f, r_f, st_f) = (tg.clone(), dg.clone(), recipe.clone(), settings.clone());
    let (armed_f, bar_f) = (Arc::clone(&armed), Arc::clone(&bar));
    let f = std::thread::spawn(move || {
        let cap1 = CapTransport {
            inner: s1,
            cap: 256,
            armed: armed_f,
        };
        let [ts, ds] = Drafter::share_transport(Box::new(cap1));
        let mut te = open_target(&tg_f, 197, (&r_f, &st_f), ts, Box::new(c1));
        let mut dr = open_dflash_cap(dg_f, &st_f, Box::new(ds));
        bar_f.wait();
        bar_f.wait();
        let err = dr.agree_solo_cfg(&mut te, 64, false);
        let ok = matches!(err, Err(HookError::Rows));
        te.agree_sums_prep(Ok(())).unwrap();
        ok
    });
    let cap0 = CapTransport {
        inner: s0,
        cap: 256,
        armed: Arc::clone(&armed),
    };
    let [ts, ds] = Drafter::share_transport(Box::new(cap0));
    let mut te = open_target(&tg, 197, (&recipe, &settings), ts, Box::new(c0));
    let mut dr = open_dflash_cap(dg, &settings, Box::new(ds));
    dr.set_d2t((0..vocab).collect()).unwrap();
    bar.wait();
    armed.store(true, Ordering::SeqCst);
    bar.wait();
    let err = dr.agree_solo_cfg(&mut te, 64, false);
    let ok = matches!(err, Err(HookError::Run(RunError::Comm(CommError::Fit(_)))));
    te.agree_sums_prep(Ok(())).unwrap();
    assert!(f.join().unwrap() && ok);
}

/// Short DFly `Tokens` output fails vote without panicking.
pub fn tp_dfly_short_ids() {
    let (_, tg, dg, dcfg) = dfly_graphs();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let [[s0, s1], [c0, c1]] = loopback_links();
    fn mk_seqs(taps: &[f32]) -> [DflySeq<'_>; 2] {
        [0u32, 1].map(|slot| DflySeq {
            slot,
            ctx_start: 0,
            ctx_len: 1,
            taps: TapsIn::Host(taps),
            anchor_row: 0,
            anchor_pos: 1,
            mrope_delta: 0,
            bonus_tok: 1,
        })
    }
    let mask = dcfg.mask_token;
    let open = move |tg_g: &tessera_graph::Graph,
                     dg_g: &tessera_graph::Graph,
                     r: &Recipe,
                     st: &tessera_engine::Settings,
                     s,
                     c| {
        let [ts, ds] = Drafter::share_transport(Box::new(s));
        let te = open_target(tg_g, 7, (r, st), ts, Box::new(c));
        let mut dr =
            DflyDrafter::open_ranked(dg_g.clone(), 64, mask, (r, st), two_place(false), ds)
                .unwrap();
        load_dfly(&mut dr, &float_weights(dg_g, 19));
        (te, dr)
    };
    let (tg_f, dg_f, r_f, st_f) = (tg.clone(), dg.clone(), recipe.clone(), settings.clone());
    let f = std::thread::spawn(move || {
        let (mut te, mut dr) = open(&tg_f, &dg_f, &r_f, &st_f, s1, c1);
        let outs = &mut dr.core.graph.entries[0].outputs;
        let at = outs.iter().position(|p| p.role == Role::Tokens).unwrap();
        let src = outs[at].node;
        let n = dr.core.graph.node(src);
        let ty = TensorType {
            shape: Shape(vec![DimExpr::Const(1)]),
            ..n.ty.clone()
        };
        let (sliced, numerics) = (NodeId(dr.core.graph.nodes.len() as u32), n.numerics);
        dr.core.graph.nodes.push(Node {
            op: Op::View(View::Slice {
                axis: 0,
                start: 0.into(),
                len: 1.into(),
            }),
            args: vec![src],
            ty,
            numerics,
        });
        dr.core.graph.entries[0].outputs[at].node = sliced;
        let taps = vec![0.0f32; dr.tap_width()];
        let seqs = mk_seqs(&taps);
        let wants = dr.draft_wants();
        let ok = matches!(
            dr.step_batch_synced(&mut te, &seqs, wants, true),
            Err(HookError::Rows)
        );
        te.agree_sums_prep(Ok(())).unwrap();
        ok
    });
    let (mut te, mut dr) = open(&tg, &dg, &recipe, &settings, s0, c0);
    let taps = vec![0.0f32; dr.tap_width()];
    let seqs = mk_seqs(&taps);
    let wants = dr.draft_wants();
    let ok = matches!(
        dr.step_batch_synced(&mut te, &seqs, wants, true),
        Err(HookError::RowPlace)
    );
    te.agree_sums_prep(Ok(())).unwrap();
    assert!(f.join().unwrap() && ok);
}

/// Batched D2T preflight and control Fit abort cleanly across ranks.
pub fn tp_batch_d2t_cap() {
    let (tg, dg, _) = dflash_pair();
    let vocab = dg
        .dims
        .iter()
        .find(|d| d.name == DimName::Vocab)
        .unwrap()
        .size
        .max() as u32;
    let d2t: Vec<u32> = (0..vocab).collect();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let [[s0, s1], [c0, c1]] = loopback_links();
    let armed_c = Arc::new(AtomicBool::new(false));
    let armed_s = Arc::new(AtomicBool::new(false));
    let bar = Arc::new(Barrier::new(2));
    let (tg_f, dg_f, r_f, st_f, d2t_f) = (
        tg.clone(),
        dg.clone(),
        recipe.clone(),
        settings.clone(),
        d2t.clone(),
    );
    let (ac_f, as_f, bar_f) = (Arc::clone(&armed_c), Arc::clone(&armed_s), Arc::clone(&bar));
    let f = std::thread::spawn(move || {
        let cs = CapTransport {
            inner: s1,
            cap: 64,
            armed: as_f,
        };
        let cc = CapTransport {
            inner: c1,
            cap: 64,
            armed: ac_f,
        };
        let [ts, ds] = Drafter::share_transport(Box::new(cs));
        let mut te = open_target(&tg_f, 197, (&r_f, &st_f), ts, Box::new(cc));
        let mut dr = open_dflash_cap(dg_f, &st_f, Box::new(ds));
        dr.set_d2t(d2t_f).unwrap();
        bar_f.wait();
        bar_f.wait();
        let ok_ctrl = BatchDFlash::new(&mut te, &mut dr).is_ok();
        bar_f.wait();
        bar_f.wait();
        let ok_sums = matches!(
            BatchDFlash::new(&mut te, &mut dr),
            Err(HookError::Run(RunError::Comm(CommError::Fit(_))))
        );
        te.agree_sums_prep(Ok(())).unwrap();
        let ok_told = matches!(te.told(&[]), Err(HookError::Wire));
        [ok_ctrl, ok_sums, ok_told]
    });
    let cs = CapTransport {
        inner: s0,
        cap: 64,
        armed: Arc::clone(&armed_s),
    };
    let cc = CapTransport {
        inner: c0,
        cap: 64,
        armed: Arc::clone(&armed_c),
    };
    let [ts, ds] = Drafter::share_transport(Box::new(cs));
    let mut te = open_target(&tg, 197, (&recipe, &settings), ts, Box::new(cc));
    let mut dr = open_dflash_cap(dg, &settings, Box::new(ds));
    dr.set_d2t(d2t).unwrap();
    bar.wait();
    armed_c.store(true, Ordering::SeqCst);
    bar.wait();
    let ok_ctrl = BatchDFlash::new(&mut te, &mut dr).is_ok();
    bar.wait();
    armed_s.store(true, Ordering::SeqCst);
    bar.wait();
    let ok_sums = matches!(
        BatchDFlash::new(&mut te, &mut dr),
        Err(HookError::Run(RunError::Comm(CommError::Fit(_))))
    );
    te.agree_sums_prep(Ok(())).unwrap();
    let ok_told = matches!(
        te.told(&[1u8; 80]),
        Err(HookError::Run(RunError::Comm(CommError::Fit(_))))
    );
    assert_eq!(f.join().unwrap(), [true, true, true]);
    assert!(ok_ctrl && ok_sums && ok_told);
}

struct MemGroup {
    slots: std::sync::Mutex<Vec<Vec<u8>>>,
    bar: Barrier,
}

struct MemLink {
    rank: u32,
    ranks: u32,
    group: Arc<MemGroup>,
}

impl MemLink {
    fn group(ranks: usize) -> Vec<Self> {
        let group = Arc::new(MemGroup {
            slots: std::sync::Mutex::new(vec![Vec::new(); ranks]),
            bar: Barrier::new(ranks),
        });
        (0..ranks)
            .map(|r| Self {
                rank: r as u32,
                ranks: ranks as u32,
                group: Arc::clone(&group),
            })
            .collect()
    }
}

impl Transport for MemLink {
    fn rank(&self) -> u32 {
        self.rank
    }
    fn ranks(&self) -> u32 {
        self.ranks
    }
    fn exchange(&mut self, part: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        self.group.slots.lock().unwrap()[self.rank as usize] = part.to_vec();
        self.group.bar.wait();
        let out = self.group.slots.lock().unwrap().clone();
        self.group.bar.wait();
        Ok(out)
    }
}

/// TP=3 follower Fit, visual Fit, and solo TTT abort cleanly.
pub fn tp_ctrl_abort_edges() {
    use tessera_engine::{Engine, Parts, Place, VisualPrompt};
    use tessera_lower::{Cluster, ZoneKind};
    use tessera_models::{decoder, dflash, shared::Swiglu};
    use tessera_speculate::Speculate;
    use tessera_trace::Norm;

    // TP=3 follower Fit aborts rank 0 and rank 2.
    let mut c3 = decoder::Config::toy(1, 16);
    c3.stack.layers = 1;
    (c3.stack.vocab, c3.stack.hidden, c3.stack.heads) = (36, 18, 3);
    (c3.stack.head_dim, c3.stack.ffn, c3.kv_heads) = (6, 18, 3);
    let g3 = decoder::stepper::<Norm, Swiglu>(&c3);
    let (mut sums3, mut ctl3) = (MemLink::group(3).into_iter(), MemLink::group(3).into_iter());
    let armed3 = Arc::new(AtomicBool::new(true));
    let mut handles = Vec::new();
    for rank in 0..3u32 {
        let (g, s, c) = (g3.clone(), sums3.next().unwrap(), ctl3.next().unwrap());
        let arm = Arc::clone(&armed3);
        handles.push(std::thread::spawn(move || {
            let p = Place::new(Cluster::mesh(3, ZoneKind::Gpu), Parts::even(3));
            let (r, st) = (Recipe::default(), host_settings());
            let ctl: Box<dyn Transport> = if rank == 1 {
                Box::new(CapTransport {
                    inner: c,
                    cap: 64,
                    armed: arm,
                })
            } else {
                Box::new(c)
            };
            let mut e = Engine::open_ranked(g.clone(), 16, (&r, &st), p, Box::new(s), ctl).unwrap();
            e.load(&float_weights(&g, 211)).unwrap();
            match rank {
                0 => matches!(e.told(&[1, 2, 3, 4]), Err(HookError::Wire)),
                1 => matches!(
                    e.told(&[1u8; 80]),
                    Err(HookError::Run(RunError::Comm(CommError::Fit(_))))
                ),
                _ => matches!(e.told(&[]), Err(HookError::Wire)),
            }
        }));
    }
    for h in handles {
        assert!(h.join().unwrap());
    }

    // Oversized visual or owned-sync vote poisons control on both ranks.
    let mut mc = tessera_models::mla::Config::glm53_small();
    (mc.stack.ffn, mc.stack.max_context) = (256, 64);
    let g2 = tessera_models::mla::stepper::<tessera_models::mla::RotatedMoe>(&mc);
    let (r, st) = (Recipe::default(), host_settings());
    for (lcap, fcap) in [(64usize, 64usize), (16, 16), (16, 64)] {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let armed2 = Arc::new(AtomicBool::new(true));
        let (g2_f, r_f, st_f, a_f) = (g2.clone(), r.clone(), st.clone(), Arc::clone(&armed2));
        let f = std::thread::spawn(move || {
            let cc1 = CapTransport {
                inner: c1,
                cap: fcap,
                armed: a_f,
            };
            let mut te = open_target(&g2_f, 213, (&r_f, &st_f), Box::new(s1), Box::new(cc1));
            let r0 = te.told(&[]);
            let ok = if fcap == 16 {
                matches!(r0, Err(HookError::Run(RunError::Comm(CommError::Fit(_)))))
            } else {
                matches!(r0, Err(HookError::Wire))
            };
            ok && matches!(te.sync_min(4), Err(HookError::Wire))
                && matches!(te.ready(), Err(HookError::Wire))
        });
        let cc0 = CapTransport {
            inner: c0,
            cap: lcap,
            armed: armed2,
        };
        let mut lead = open_target(&g2, 213, (&r, &st), Box::new(s0), Box::new(cc0));
        lead.set_slot_visual(
            0,
            Some(VisualPrompt {
                embeddings: vec![1.0; 64],
                hidden: 16,
                spans: Vec::new(),
            }),
        );
        assert!(f.join().unwrap());
        assert!(matches!(lead.told(&[1, 2, 3, 4]), Err(HookError::Wire)));
        assert!(matches!(lead.sync(false, 0), Err(HookError::Wire)));
        assert!(matches!(lead.sync_min(4), Err(HookError::Wire)));
        assert!(matches!(lead.ready(), Err(HookError::Wire)));
    }
    // Short picks slice returns Rows.
    let mut one = tessera_engine::testing::open_target(
        &g2,
        &tessera_testkit::weights(&g2, &mut tessera_testkit::Noise(215)),
        16,
        &st,
    );
    let r3 = [
        tessera_engine::testing::row(0, 1, 0),
        tessera_engine::testing::row(0, 2, 1),
        tessera_engine::testing::row(0, 3, 2),
    ];
    let p2 = [
        tessera_engine_hooks::Pick::Top,
        tessera_engine_hooks::Pick::Host,
    ];
    assert!(matches!(
        one.step_verify_rows(&r3, &p2),
        Err(HookError::Rows)
    ));

    // Oversized solo TTT delta aborts without deadlock.
    let mut tc = decoder::Config::toy(1, 48);
    (tc.tied, tc.stack.taps) = (false, vec![1, 2]);
    let tg = decoder::stepper::<Norm, Swiglu>(&tc);
    let sp = crate::testing::target_spec(tc.stack.vocab, tc.stack.hidden, tc.stack.layers, false);
    let mut dc = dflash::Config::toy(&sp, 4, 0, 1, 48);
    dc.sample_from_anchor = true;
    dc.markov = Some(dflash::MarkovConfig {
        rank: 8,
        confidence: Some(true),
    });
    let dg = dflash::stepper::<Norm>(&dc);
    let mut tr = Recipe::default();
    tr.shape.parse("spec:ttt_lr=1000").unwrap();
    tr.shape.parse("spec:ttt_every=1").unwrap();
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, tr_f, st_f) = (tg.clone(), dg.clone(), r.clone(), tr.clone(), st.clone());
    let f = std::thread::spawn(move || {
        let mut te = open_target(&tg_f, 221, (&r_f, &st_f), Box::new(s1), Box::new(c1));
        let mut dr = Drafter::open(dg_f.clone(), 48, 4, 0, &tr_f, &st_f).unwrap();
        dr.load(&float_weights(&dg_f, 223)).unwrap();
        matches!(
            Speculate::new(&mut te, &mut dr).unwrap().follow(),
            Err(HookError::Wire)
        )
    });
    let armed_t = Arc::new(AtomicBool::new(false));
    let cc = CapTransport {
        inner: c0,
        cap: 16,
        armed: Arc::clone(&armed_t),
    };
    let mut te = open_target(&tg, 221, (&r, &st), Box::new(s0), Box::new(cc));
    let mut dr = Drafter::open(dg.clone(), 48, 4, 0, &tr, &st).unwrap();
    dr.load(&float_weights(&dg, 223)).unwrap();
    let mut seen = 0usize;
    let lead_err =
        Speculate::new(&mut te, &mut dr)
            .unwrap()
            .generate(req(&[1, 2, 3, 4], 4), &mut |ev| {
                if matches!(ev, tessera_engine::Event::Token(_)) {
                    seen += 1;
                    armed_t.store(true, Ordering::SeqCst);
                }
                true
            });
    assert!(
        seen > 0
            && matches!(
                lead_err,
                Err(HookError::Run(RunError::Comm(CommError::Fit(_))))
            )
            && f.join().unwrap(),
        "seen={seen} lead={lead_err:?}"
    );
}

fn finish_rank(mut lead: tessera_engine::Engine, peer: std::thread::JoinHandle<()>) {
    lead.dismiss().unwrap();
    peer.join().unwrap();
}

pub fn stage_owned_budget() {
    use tessera_engine::testing::row;
    use tessera_engine::{Engine, Memory, sizer};
    use tessera_lower::Settings;
    use tessera_models::mla;
    let mut cfg = mla::Config::glm53_small();
    cfg.stack.layers = 2;
    cfg.stack.max_context = 4096;
    let g = mla::stepper::<mla::RotatedMoe>(&cfg);
    let mut r = Recipe::default();
    r.shape.set("ranks:own_rows", 4).unwrap();
    r.shape.set("batch:rows", 4).unwrap();
    let mem_cfg = |memory| Settings {
        memory,
        ..host_settings()
    };
    let open = |context, memory| {
        let guard = sizer::sizing();
        let [[s0, s1], [c0, c1]] = loopback_links();
        let s_cfg = mem_cfg(memory);
        let rs = (&r, &s_cfg);
        let mk = |s, c| {
            Engine::open_ranked(g.clone(), context, rs, two_place(false), s, Box::new(c)).unwrap()
        };
        let (_e0, _e1) = (mk(s0, c0), mk(s1, c1));
        let s = guard.sized();
        (
            s.weights / 2,
            s.weights / 2 + s.kept / 2 + s.scratch / 2 + s.largest,
        )
    };
    let (staged, need_16) = open(16, Memory::Off);
    let (skipped, _) = open(16, Memory::Bytes(1));
    assert!(staged > skipped);
    let (mut lo, mut hi) = (0u64, need_16 + 64 * 1024 * 1024);
    assert_eq!(open(16, Memory::Bytes(hi)).0, staged);
    while hi - lo > 32 * 1024 {
        let mid = lo + (hi - lo) / 2;
        if open(16, Memory::Bytes(mid)).0 == staged {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    assert_eq!(open(16, Memory::Bytes(hi)).0, staged);
    assert_eq!(open(4096, Memory::Bytes(hi)).0, skipped);
    let tight = lo;
    assert_eq!(open(16, Memory::Bytes(tight)).0, skipped);
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (stored, g1, r1) = (float_weights(&g, 5), g.clone(), r.clone());
    let peer = std::thread::spawn(move || {
        let cfg = mem_cfg(Memory::Bytes(tight));
        let (w1, p) = (float_weights(&g1, 5), two_place(false));
        let mut e1 = Engine::open_ranked(g1, 16, (&r1, &cfg), p, s1, Box::new(c1)).unwrap();
        e1.ready().unwrap();
        e1.load(&w1).unwrap();
        e1.follow().unwrap();
    });
    let cfg0 = mem_cfg(Memory::Off);
    let mut e0 =
        Engine::open_ranked(g, 16, (&r, &cfg0), two_place(false), s0, Box::new(c0)).unwrap();
    e0.ready().unwrap();
    e0.load(&stored).unwrap();
    let rows: Vec<_> = (0..4u32).map(|p| row(0, p + 1, p)).collect();
    assert!(!e0.last_logits(&rows).unwrap().0.is_empty());
    finish_rank(e0, peer);
}

pub fn bounded_taps_and_err() {
    use tessera_engine::comm::Sockets;
    use tessera_engine::testing::row;
    use tessera_engine::{BoundedKvConfig, BoundedKvMode, Engine, Error};
    use tessera_models::decoder::{Config, stepper};
    use tessera_models::shared::Swiglu;
    use tessera_trace::Norm;
    fn open(links: Option<[Sockets; 2]>) -> Engine {
        let mut c = Config::qwen3_small();
        (c.stack.vocab, c.stack.max_seqs, c.stack.max_context) = (64, 1, 512);
        (c.stack.layers, c.stack.heads, c.kv_heads, c.stack.taps) = (2, 4, 2, vec![1]);
        let g = stepper::<Norm, Swiglu>(&c);
        let stored = float_weights(&g, 11);
        let bcfg = BoundedKvConfig {
            mode: BoundedKvMode::Merge,
            sinks: 64,
            pinned: 0,
            merged: 64,
            window: 64,
            slack: 64,
            ..BoundedKvConfig::default()
        };
        let (r, s, p) = (Recipe::default(), host_settings(), two_place(false));
        let mut e = match links {
            Some([sm, ct]) => {
                Engine::open_ranked_bounded(g, 512, (&r, &s), p, sm, Box::new(ct), bcfg)
            }
            None => Engine::open_bounded(g, 512, &r, &s, bcfg),
        }
        .unwrap();
        e.load(&stored).unwrap();
        e
    }
    let rows: Vec<_> = (0..300)
        .map(|i| row(0, ((i * 5 + 1) % 30 + 1) as u32, i as u32))
        .collect();
    let mut alone = open(None);
    assert!(matches!(alone.verify(&rows[..4]), Err(Error::Rows)));
    let [[s0, s1], [c0, c1]] = loopback_links();
    let peer = std::thread::spawn(move || open(Some([s1, c1])).follow().unwrap());
    let mut lead = open(Some([s0, c0]));
    let ((lt, lh), (at, ah)) = (
        lead.step_taps(&rows).unwrap(),
        alone.step_taps(&rows).unwrap(),
    );
    assert!(lt == at && tessera_testkit::max_abs_diff(&lh, &ah) < 1e-3);
    assert!(lead.bounded_stats(0).unwrap().compactions >= 1);
    finish_rank(lead, peer);
    let dir = tessera_testkit::scratch(&format!("tessera_bp_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("slot_0.pool")).unwrap();
    let ([[s0, s1], [c0, c1]], d1) = (loopback_links(), dir.clone());
    let peer = std::thread::spawn(move || {
        let mut e = open(Some([s1, c1]));
        e.set_bounded_pool_dir(d1).unwrap();
        e.follow()
    });
    let mut lead = open(Some([s0, c0]));
    assert!(matches!(
        lead.step_taps(&rows),
        Err(Error::Run(RunError::RankOrder))
    ));
    assert!(matches!(peer.join().unwrap(), Err(Error::Rows)));
    let _ = std::fs::remove_dir_all(&dir);
}

pub fn edited_launch_tp() {
    use tessera_engine::comm::Sockets;
    use tessera_engine::testing::row;
    use tessera_engine::{Allowed, Edit, Engine, Steps};
    use tessera_models::decoder::{Config, stepper};
    use tessera_models::shared::Swiglu;
    use tessera_trace::Norm;
    fn open(links: Option<[Sockets; 2]>) -> Engine {
        let mut c = Config::toy(2, 16);
        c.stack.steps = Steps::Masked;
        let g = stepper::<Norm, Swiglu>(&c);
        let (stored, r, s, p) = (
            float_weights(&g, 19),
            Recipe::default(),
            host_settings(),
            two_place(false),
        );
        let mut e = match links {
            Some([sm, ct]) => Engine::open_ranked(g, 16, (&r, &s), p, sm, Box::new(ct)),
            None => Engine::open(g, 16, &r, &s),
        }
        .unwrap();
        e.load(&stored).unwrap();
        e
    }
    let (rows, allow) = ([row(0, 3, 0), row(0, 7, 1)], [Allowed::Any]);
    let edit = [Edit {
        id: 5,
        add: 100.0,
        rep: 1.0,
    }];
    let edits: [&[Edit]; 1] = [&edit];
    let want = open(None).last_edited(&rows, &allow, &edits).unwrap();
    let [[s0, s1], [c0, c1]] = loopback_links();
    let peer = std::thread::spawn(move || open(Some([s1, c1])).follow().unwrap());
    let mut lead = open(Some([s0, c0]));
    assert_eq!(lead.last_edited(&rows, &allow, &edits).unwrap(), want);
    finish_rank(lead, peer);
}

pub fn ready_waits_for_ranks() {
    use std::sync::{Arc, atomic::AtomicBool, atomic::Ordering};
    use tessera_engine::Engine;
    use tessera_engine::comm::Sockets;
    use tessera_models::decoder::{Config, stepper};
    use tessera_models::shared::Swiglu;
    use tessera_trace::Norm;
    let open = |links: [Sockets; 2]| {
        let g = stepper::<Norm, Swiglu>(&Config::toy(2, 16));
        let (stored, r, s, p) = (
            float_weights(&g, 3),
            Recipe::default(),
            host_settings(),
            two_place(false),
        );
        let [sm, ct] = links;
        let mut e = Engine::open_ranked(g, 16, (&r, &s), p, sm, Box::new(ct)).unwrap();
        e.load(&stored).unwrap();
        e
    };
    let [[sums, others], [control, told]] = loopback_links();
    let done = Arc::new(AtomicBool::new(false));
    let theirs = Arc::clone(&done);
    let follower = std::thread::spawn(move || {
        let mut eng = open([others, told]);
        std::thread::sleep(std::time::Duration::from_millis(80));
        theirs.store(true, Ordering::Release);
        eng.ready().unwrap();
        eng.follow().unwrap();
    });
    let mut lead = open([sums, control]);
    lead.ready().unwrap();
    assert!(done.load(Ordering::Acquire));
    finish_rank(lead, follower);
    let [[s2, _], [c2, t2]] = loopback_links();
    drop(t2);
    assert!(open([s2, c2]).ready().is_err());
}
