//! Rank host-transport abort and separate-control drain tests.
use super::drive::Lockstep;
use super::ranks;
use super::tp_kv_grow::vocab_of;
use super::tp_kv_grow::{
    dflash_pair, dfly_graphs, dfly_rank, lockstep, open_target, ranked_dflash,
};
use super::tp_solo_edge::ttt_pair;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use tessera_engine::comm::{Error as CommError, Sockets, Transport};
use tessera_engine::testing::{float_weights, host_settings, loopback_links, req};
use tessera_engine::{Engine, Recipe};
use tessera_engine_hooks::{Error as HookError, Hooks, TapsIn};
use tessera_graph::{DimExpr, Node, NodeId, Op, Role, Shape, TensorType, View};
use tessera_run::Error as RunError;
use tessera_speculate::{DflyDrafter, Drafter, Speculate};
use tessera_speculate_core::dfly::DflySeq;
use tessera_speculate_flash::BatchDFlash;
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
fn capped(inner: Sockets, cap: usize, armed: &Arc<AtomicBool>) -> CapTransport<Sockets> {
    let armed = Arc::clone(armed);
    CapTransport { inner, cap, armed }
}
fn fit<T>(res: Result<T, HookError>) -> bool {
    matches!(res, Err(HookError::Run(RunError::Comm(CommError::Fit(_)))))
}
/// Separate-control drafter agrees on sums before control on Fit.
pub fn tp_drafter_sums_first() {
    let (tg, dg) = dflash_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let [[ds0, ds1], _] = loopback_links();
    let armed = Arc::new(AtomicBool::new(false));
    let ds = [ds0, ds1].map(|d| Mutex::new(Some(d)));
    let open = |rank: u32, s, c| {
        let te = open_target(&tg, 197, (&recipe, &settings), Box::new(s), Box::new(c));
        let d = ds[rank as usize].lock().unwrap().take().unwrap();
        let tr: Box<dyn Transport> = match rank {
            0 => Box::new(capped(d, 16, &armed)),
            _ => Box::new(d),
        };
        (te, ranked_dflash(&dg, Some(211), (&recipe, &settings), tr))
    };
    let res = lockstep(open, req(&[1, 2, 3], 4), |(te, dr), r| {
        let mut b = BatchDFlash::new(te, dr).unwrap();
        armed.fetch_or(r.is_some(), Ordering::SeqCst);
        b.lockstep(r)
    });
    assert!(res.iter().all(Result::is_err));
}
/// Ragged `agree_bytes` Fit aborts cleanly across ranks.
pub fn tp_agree_bytes_fit() {
    let (tg, dg) = dflash_pair();
    let vocab = vocab_of(&dg);
    let (recipe, settings) = (Recipe::default(), host_settings());
    let armed = Arc::new(AtomicBool::new(false));
    let bar = Barrier::new(2);
    let open = |_, s, c| {
        let [ts, ds] = Drafter::share_transport(Box::new(capped(s, 256, &armed)));
        let te = open_target(&tg, 197, (&recipe, &settings), ts, Box::new(c));
        (te, ranked_dflash(&dg, None, (&recipe, &settings), ds))
    };
    let (lead, fol) = ranks(
        open,
        |(te, dr)| {
            dr.set_d2t((0..vocab).collect()).unwrap();
            bar.wait();
            armed.store(true, Ordering::SeqCst);
            bar.wait();
            let ok = fit(dr.agree_solo_cfg(te, 64, false));
            te.agree_sums_prep(Ok(())).unwrap();
            ok
        },
        |(te, dr)| {
            bar.wait();
            bar.wait();
            let ok = matches!(dr.agree_solo_cfg(te, 64, false), Err(HookError::Rows));
            te.agree_sums_prep(Ok(())).unwrap();
            ok
        },
    );
    assert!(fol && lead);
}
/// Short DFly `Tokens` output fails vote without panicking.
pub fn tp_dfly_short_ids() {
    let (_, tg, dg, dcfg) = dfly_graphs();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let step = |te: &mut Engine, dr: &mut DflyDrafter| {
        let taps = vec![0.0f32; dr.tap_width()];
        let seqs = [0u32, 1].map(|slot| DflySeq {
            slot,
            ctx_start: 0,
            ctx_len: 1,
            taps: TapsIn::Host(&taps),
            anchor_row: 0,
            anchor_pos: 1,
            mrope_delta: 0,
            bonus_tok: 1,
        });
        let wants = dr.draft_wants();
        let res = dr.step_batch_synced(te, &seqs, wants, true).map(drop);
        te.agree_sums_prep(Ok(())).unwrap();
        res
    };
    let (lead, fol) = ranks(
        |_, s, c| dfly_rank((&tg, &dg, dcfg.mask_token), (&recipe, &settings), (s, c)),
        |(te, dr)| step(te, dr),
        |(te, dr)| {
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
            step(te, dr)
        },
    );
    assert!(matches!(lead, Err(HookError::RowPlace)), "{lead:?}");
    assert!(matches!(fol, Err(HookError::Rows)), "{fol:?}");
}
/// Batched D2T preflight and control Fit abort cleanly across ranks.
pub fn tp_batch_d2t_cap() {
    let (tg, dg) = dflash_pair();
    let d2t: Vec<u32> = (0..vocab_of(&dg)).collect();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let armed_c = Arc::new(AtomicBool::new(false));
    let armed_s = Arc::new(AtomicBool::new(false));
    let bar = Barrier::new(2);
    let open = |_, s, c| {
        let [ts, ds] = Drafter::share_transport(Box::new(capped(s, 64, &armed_s)));
        let te = open_target(
            &tg,
            197,
            (&recipe, &settings),
            ts,
            Box::new(capped(c, 64, &armed_c)),
        );
        let mut dr = ranked_dflash(&dg, None, (&recipe, &settings), ds);
        dr.set_d2t(d2t.clone()).unwrap();
        (te, dr)
    };
    let opens = |(te, dr): &mut (Engine, Drafter), lead: bool| {
        bar.wait();
        armed_c.fetch_or(lead, Ordering::SeqCst);
        bar.wait();
        let ok_ctrl = BatchDFlash::new(te, dr).is_ok();
        bar.wait();
        armed_s.fetch_or(lead, Ordering::SeqCst);
        bar.wait();
        let ok_sums = fit(BatchDFlash::new(te, dr));
        te.agree_sums_prep(Ok(())).unwrap();
        (ok_ctrl, ok_sums)
    };
    let (lead, fol) = ranks(
        open,
        |p| {
            let (ok_ctrl, ok_sums) = opens(p, true);
            [ok_ctrl, ok_sums, fit(p.0.told(&[1u8; 80]))]
        },
        |p| {
            let (ok_ctrl, ok_sums) = opens(p, false);
            [
                ok_ctrl,
                ok_sums,
                matches!(p.0.told(&[]), Err(HookError::Wire)),
            ]
        },
    );
    assert_eq!(fol, [true, true, true]);
    assert_eq!(lead, [true, true, true]);
}
/// Oversized solo TTT delta aborts cleanly without deadlock.
pub fn tp_ctrl_abort_edges() {
    let (tg, dg) = ttt_pair();
    let (r, st) = (Recipe::default(), host_settings());
    let mut tr = Recipe::default();
    tr.shape.parse("spec:ttt_lr=1000").unwrap();
    tr.shape.parse("spec:ttt_every=1").unwrap();
    let armed_t = Arc::new(AtomicBool::new(false));
    let open = |rank, s, c| {
        let ctl: Box<dyn Transport> = match rank {
            0 => Box::new(capped(c, 16, &armed_t)),
            _ => Box::new(c),
        };
        let te = open_target(&tg, 221, (&r, &st), Box::new(s), ctl);
        let mut dr = Drafter::open(dg.clone(), 48, 4, 0, &tr, &st).unwrap();
        dr.load(&float_weights(&dg, 223)).unwrap();
        (te, dr)
    };
    let ((seen, lead_err), fol) = ranks(
        open,
        |(te, dr)| {
            let mut seen = 0usize;
            let res = Speculate::new(te, dr)
                .unwrap()
                .generate(req(&[1, 2, 3, 4], 4), &mut |ev| {
                    if matches!(ev, tessera_engine::Event::Token(_)) {
                        seen += 1;
                        armed_t.store(true, Ordering::SeqCst);
                    }
                    true
                });
            (seen, res.map(drop))
        },
        |(te, dr)| Speculate::new(te, dr).unwrap().follow(),
    );
    assert!(seen > 0);
    assert!(matches!(fol, Err(HookError::Wire)), "{fol:?}");
    let fit_err = matches!(
        &lead_err,
        Err(HookError::Run(RunError::Comm(CommError::Fit(_))))
    );
    assert!(fit_err, "{lead_err:?}");
}

pub(crate) fn check_ranked_tap_overlap() {
    use std::ops::Range;
    use tessera_graph::DType;
    use tessera_lower::kernels::{AllGather, Map, MapStage};
    use tessera_lower::{Home, KernelRef, Op, Plan, Selected, Slot, Val, assign, schedule};
    use tessera_run::slice::{OVERLAP_EV_TAPS, run_with_taps, tap_split_for};
    use tessera_run::testing::{op, value as fval};
    use tessera_run::{Base, Run};
    struct Tr(Base, bool, Vec<String>);
    impl Run for Tr {
        fn base(&self) -> &Base {
            &self.0
        }
        fn base_mut(&mut self) -> &mut Base {
            &mut self.0
        }
        fn replan(&mut self, _: &Plan) -> Result<(), RunError> {
            Ok(())
        }
        fn submit(&mut self, s: Range<usize>) -> Result<(), RunError> {
            self.2.push(format!("sub:{}..{}", s.start, s.end));
            Ok(())
        }
        fn queue(&mut self, s: Range<usize>) -> Result<(), RunError> {
            self.2.push(format!("q:{}..{}", s.start, s.end));
            Ok(())
        }
        fn supports_overlap(&self) -> bool {
            true
        }
        fn has_isolated_comm(&self) -> bool {
            self.1
        }
        fn record_lane(&mut self, l: u8, ev: usize) -> Result<(), RunError> {
            self.2.push(format!("rec:{l}:{ev}"));
            Ok(())
        }
        fn address(&self, _: Slot) -> Option<u64> {
            Some(0x2000)
        }
        fn repeat(&mut self, _: usize, _: usize) -> Result<f64, RunError> {
            Ok(0.0)
        }
        fn device(&self) -> String {
            "trace".into()
        }
    }
    let mk = |cross: bool, post: bool| {
        let sc = |x| KernelRef::new(Map::plain(vec![MapStage::Scale(x)]));
        let mo = |k, s: &str, r, w| Op {
            rule: "m",
            site: Some(s.into()),
            ..op(k, r, w)
        };
        let mut ops = vec![
            mo(sc(2.0), "layer.39.tap", vec![Val(0)], Val(1)),
            mo(sc(0.5), "tail.head", vec![Val(1)], Val(2)),
        ];
        let mut vals = vec![
            fval(16, Home::Input(0)),
            fval(16, Home::Temp),
            fval(16, Home::Temp),
        ];
        let mut last = 2u32;
        if cross {
            let ag = KernelRef::new(AllGather {
                len: 16,
                rows: 1,
                wire: DType::F32,
                bf16: false,
                widths: Vec::new(),
            });
            vals.push(fval(16, Home::Temp));
            ops.push(mo(ag, "tail.ag", vec![Val(last)], Val(3)));
            last = 3;
        }
        if post {
            vals.push(fval(16, Home::Temp));
            ops.push(mo(sc(1.0), "tail.sample", vec![Val(last)], Val(last + 1)));
            last += 1;
        }
        let sel = Selected {
            values: vals,
            ops,
            inputs: vec![Val(0)],
            outputs: vec![(Val(1), vec![16]), (Val(last), vec![16])],
            ..Selected::default()
        };
        let mut p = assign(&sel, &schedule(&sel));
        p.ranks = 2;
        p
    };
    let go = |p: Plan, iso: bool| {
        let slot = p.outputs[0].slot;
        let mut r = Tr(Base::default(), iso, Vec::new());
        r.0.plan = std::sync::Arc::new(p);
        let hit = std::cell::RefCell::new(Vec::new());
        run_with_taps(&mut r, Some(slot), |a, b| -> Result<(), RunError> {
            hit.borrow_mut().push((a, b));
            Ok(())
        })
        .unwrap();
        assert_eq!(*hit.borrow(), vec![(0x2000, 4)]);
        r.2
    };
    let (pf, pt, pl) = (mk(true, true), mk(true, false), mk(false, true));
    let ev = format!("rec:0:{OVERLAP_EV_TAPS}");
    assert_eq!(tap_split_for(&pf, pf.outputs[0].slot, true), Some(1));
    assert_eq!(tap_split_for(&pf, pf.outputs[0].slot, false), Some(3));
    assert_eq!(
        go(pf.clone(), true),
        vec!["q:0..1".into(), ev.clone(), "sub:1..4".into()]
    );
    assert_eq!(
        go(pf, false),
        vec!["q:0..3".into(), ev.clone(), "sub:3..4".into()]
    );
    assert_eq!(tap_split_for(&pt, pt.outputs[0].slot, false), Some(3));
    assert_eq!(go(pt, false), vec!["sub:0..3".into(), ev.clone()]);
    assert_eq!(tap_split_for(&pl, pl.outputs[0].slot, false), Some(1));
    assert_eq!(go(pl, false), vec!["q:0..1".into(), ev, "sub:1..3".into()]);
}
