use crate::testing::{host_settings, open_engine, row};
use crate::{Allowed, Steps};
use tessera_graph::Role;
use tessera_lower::{Recipe, Wants};
use tessera_models::decoder::{Config, stepper};
use tessera_models::inkling2::{self, Plain};
use tessera_models::shared::Swiglu;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

#[test]
fn device_needs_argmax() {
    let mut g = stepper::<Norm, Swiglu>(&Config::toy(1, 16));
    assert!(Wants::top_of_logits(&g, 0));
    let ink = inkling2::stepper::<Plain>(&inkling2::Config::small());
    assert!(Wants::top_of_logits(&ink, 0));
    // Two token outputs, or two logits outputs.
    for at in [0, 1] {
        let mut two = g.clone();
        let extra = g.entries[0].outputs[at].clone();
        two.entries[0].outputs.push(extra);
        assert!(!Wants::top_of_logits(&two, 0));
    }
    // Token ids that are not the logits' argmax.
    g.entries[0].outputs[0].node = g.entries[0].outputs[1].node;
    assert!(!Wants::top_of_logits(&g, 0));
    g.entries[0].outputs.retain(|o| o.role != Role::Tokens);
    assert!(!Wants::top_of_logits(&g, 0));
}

fn scored_toy() -> (crate::Graph, Vec<crate::Tensor>) {
    let mut c = Config::toy(4, 16);
    c.stack.steps = Steps::Scored;
    let g = stepper::<Norm, Swiglu>(&c);
    let w = weights(&g, &mut Noise(29));
    (g, w)
}

#[test]
fn tight_budget_picks() {
    let (g, w) = scored_toy();
    let mut engine = open_engine(&g, &w, 16, &Recipe::default(), &host_settings());
    let rows = [row(0, 3, 0), row(1, 9, 0), row(2, 5, 0), row(3, 7, 0)];
    let sets = [0, 0, 0, 0].map(|id| Allowed::Except(vec![id]));
    let (logits, vocab) = engine.last_logits(&rows).unwrap();
    let am = |k, a| crate::sample::argmax(&logits[k * vocab..(k + 1) * vocab], Some(a));
    let expected: Vec<u32> = sets.iter().enumerate().map(|(k, a)| am(k, a)).collect();
    let want = engine.last_guided(&rows, &sets).unwrap();
    assert_eq!(want, expected);
    assert_eq!(engine.runner.base().plan.outputs.len(), 2);
    // Only the logits plan, now in place, fits the budget.
    engine.last_logits(&rows).unwrap();
    let base = engine.runner.base_mut();
    base.budget = Some(base.plan.buffers.iter().map(|&b| b as u64).sum());
    assert_eq!(engine.last_guided(&rows, &sets).unwrap(), want);
    assert_eq!(engine.runner.base().plan.outputs.len(), 1);
}

#[test]
fn launch_short_ids() {
    use crate::testing::{loopback_links, open_on};
    use crate::{Engine, Error, Head, Slot, target::tap_fits};
    use tessera_engine_hooks::Pick;
    use tessera_graph::{DimExpr, Node, NodeId, Op, Shape, TensorType, View};
    use tessera_models::hy4::{Config as Hy4, PlainLatent, stepper as hy4_stepper};
    use tessera_run::{SampleRow, VerifyRow};
    for (r, w) in [(2, 4), (usize::MAX, 2)] {
        assert!(matches!(
            tap_fits(Slot::floats(0, 1), r, w),
            Err(Error::Rows)
        ));
    }
    assert!(matches!(tap_fits(Slot::floats(0, 8), 2, 4), Ok((8, true))));
    let mut cfg = Hy4::hy4_small();
    cfg.stack.taps = vec![1];
    let g = hy4_stepper::<PlainLatent>(&cfg);
    let (rows, picks) = ([row(0, 1, 0), row(0, 2, 1)], [Pick::Top; 2]);
    let open = |g, s, c| {
        open_on(
            g,
            Some([s, c]),
            (32, &Recipe::default(), &host_settings()),
            (19, false),
        )
    };
    let run = move |e: &mut Engine, role: Role, fail_cb: bool| match role {
        Role::Tokens => e.verify_picks(&rows, &picks, None).map(drop),
        Role::Logits => {
            let d = VerifyRow::new(SampleRow::new(1.0, 1.0, 0.0, 0.5, 0), 0, 0);
            e.verify_picks(&rows, &[Pick::Draw(d), Pick::Host], None)
                .map(drop)
        }
        _ => {
            let mut cb = |_: u64, _: usize| if fail_cb { panic!("short tap") } else { Ok(()) };
            let head = (Head::Full(None), false);
            e.tapped(
                &rows,
                &[0, 1],
                head,
                &[Role::Tokens],
                (true, false),
                Some(&mut cb),
            )
            .map(drop)
        }
    };
    for role in [Role::Tokens, Role::Taps, Role::Logits] {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let g1 = g.clone();
        let f = std::thread::spawn(move || {
            let mut te = open(g1, s1, c1);
            let outs = &te.graph.entries[te.full].outputs;
            let at = outs.iter().position(|p| p.role == role).unwrap();
            let (src, n) = (outs[at].node, te.graph.node(outs[at].node));
            let mut dims = n.ty.shape.0.clone();
            dims[0] = DimExpr::Const(1);
            let ty = TensorType {
                shape: Shape(dims),
                ..n.ty.clone()
            };
            let op = Op::View(View::Slice {
                axis: 0,
                start: 0.into(),
                len: 1.into(),
            });
            let (id, numerics) = (NodeId(te.graph.nodes.len() as u32), n.numerics);
            te.graph.nodes.push(Node {
                op,
                args: vec![src],
                ty,
                numerics,
            });
            te.graph.entries[te.full].outputs[at].node = id;
            let want = if role == Role::Logits {
                Error::Scores
            } else {
                Error::Rows
            };
            matches!(run(&mut te, role, true), Err(e) if std::mem::discriminant(&e) == std::mem::discriminant(&want))
        });
        let mut lead = open(g.clone(), s0, c0);
        let r = run(&mut lead, role, false);
        assert!(f.join().unwrap() && matches!(r, Err(Error::Run(tessera_run::Error::RankOrder))));
    }
}

/// Sampled prefill anchors read the last row.
#[test]
fn sampled_anchor_last() {
    use crate::testing::open_target;
    use tessera_engine_hooks::Hooks;
    use tessera_engine_hooks::sample::{Sampler, Sampling};
    let mut c = Config::toy(2, 32);
    c.stack.taps = vec![1];
    let g = stepper::<Norm, Swiglu>(&c);
    let w = weights(&g, &mut Noise(41));
    let mut rows = Vec::new();
    crate::testing::push_rows(&mut rows, 0, &[3, 9, 4, 7, 1, 5], 0..6);
    let last = [rows.len() as u32 - 1];
    let mut same = 0;
    for seed in 0..24 {
        let cfg = Sampling {
            temperature: 1.0,
            top_k: 0,
            seed: Some(seed),
            ..Sampling::default()
        };
        let mut e = open_target(&g, &w, 32, &host_settings());
        let (got, _) = Hooks::prefill_pick(&mut e, &rows, &mut Sampler::new(cfg)).unwrap();
        let mut e = open_target(&g, &w, 32, &host_settings());
        let (mut logits, _, _) = Hooks::logits_local(&mut e, &rows, &last, false, false).unwrap();
        let (want, _) = Sampler::new(cfg).draw_lp(&mut logits, None, &[], None);
        same += usize::from(got == want);
    }
    assert_eq!(same, 24);
}

/// Masked head checks width and keeps BF16/stateful device heads.
#[test]
fn sparse_vocab_width_guard() {
    use crate::pick::{has_allowed_bit as ok, safe_edits as se};
    use crate::{Allowed::*, Edit, Engine, Pins, Site, form::BF16_FORM, form::F32_FORM};
    assert!(!ok(&[1 << 31], 31) && ok(&[1 << 30], 31) && ok(&[1 << 31], 32) && !ok(&[0], 32));
    assert!(!ok(&[0, !1], 33) && ok(&[0, 1], 33) && !ok(&[0], 33) && !ok(&[u32::MAX], 0));
    assert!(!ok(&[0, !((1u32 << 28) - 1)], 60) && ok(&[0, 1 << 27], 60));
    let ed = |id, add, rep| Edit { id, add, rep };
    assert!(se(&[]) && se(&[ed(18, -0.5, 1.2), ed(18, 100., 1.)]) && !se(&[ed(18, -2e38, 1.); 2]));
    assert!(!se(&[ed(18, -f32::INFINITY, 1.0)]) && !se(&[ed(18, f32::NAN, 1.0)]));
    assert!(!se(&[ed(18, 0.0, 2e38)]) && !se(&[ed(18, 0.0, 1e-38)]) && !se(&[ed(18, 0.0, -1.0)]));
    let mut c = Config::toy(4, 32);
    (c.stack.steps, c.stack.vocab) = (Steps::Masked, 32);
    let g = stepper::<Norm, Swiglu>(&c);
    let (mut rf, pins) = (Recipe::default(), Pins::default().activations(BF16_FORM));
    rf.pins = pins.site(Site::Logits, F32_FORM);
    let mut eb = open_engine(&g, &weights(&g, &mut Noise(41)), 32, &rf, &host_settings());
    let (rows, be) = ([row(0, 3, 0)], [ed(8, -10.0, 1.0)]);
    let (mut ref_l, _) = eb.last_logits(&rows).unwrap();
    crate::guide::edit(&mut ref_l, &be);
    let want_ed = crate::sample::argmax(&ref_l, Some(&Few(vec![5, 8])));
    let at = |e: usize, r| eb.graph.entries[e].inputs.iter().position(|p| p.role == r);
    let (ci, ai) = (
        at(eb.sparse.unwrap(), Role::Candidates).unwrap(),
        at(eb.full, Role::Allowed).unwrap(),
    );
    let sh = |e: &Engine, p: usize| (e.runner.plan().outputs.len(), e.runner.plan().inputs[p].len);
    for st in [false, true] {
        eb.stateful = st;
        let sp = eb.last_guided(&rows, &[Few(vec![0, 3])]).unwrap();
        assert_eq!(sh(&eb, ci), (1, 2));
        let mk = eb.last_guided(&rows, &[Bits(vec![9])]).unwrap();
        assert_eq!((mk, sh(&eb, ai)), (sp, (1, 1)));
        let got = eb.last_edited(&rows, &[Few(vec![5, 8])], &[&be]).unwrap();
        assert_eq!((got, sh(&eb, ai)), (vec![want_ed], (1, 4)));
    }
}

#[test]
fn bias_sync_guards() {
    use crate::{BoundedKvConfig, BoundedKvMode, Engine, Error, Slot};
    use std::sync::Arc;
    use tessera_lower::form::{BF16_FORM, U32_FORM};
    use tessera_mem::Buffer;
    use tessera_run::Error::InputShape;

    let mut cfg = Config::toy(2, 512);
    (cfg.stack.layers, cfg.stack.heads, cfg.kv_heads) = (1, 4, 2);
    let g = stepper::<Norm, Swiglu>(&cfg);
    let mut bcfg = BoundedKvConfig::default();
    (bcfg.mode, bcfg.sinks, bcfg.merged, bcfg.window, bcfg.slack) =
        (BoundedKvMode::Merge, 64, 64, 64, 64);
    let mut eng =
        Engine::open_bounded(g.clone(), 512, &Recipe::default(), &host_settings(), bcfg).unwrap();
    let ws = crate::testing::float_weights(&g, 77);
    eng.load(&ws).unwrap();
    eng.step(&[row(0, 1, 0)]).unwrap();
    let ins = &eng.graph.entries[eng.full].inputs;
    let bi = ins.iter().position(|p| p.role == Role::SlotBias).unwrap();
    let (pid, orig) = (eng.runner.plan().id, eng.runner.plan().inputs[bi]);
    // Non-SlotBias feed invalidates cache. Generation bump forces full upload.
    let _ = eng.feed_with_ple((&[], &[], &[], pid), (&[], 0, None, None), &mut []);
    let upload = |e: &Engine| {
        e.bounded
            .as_ref()
            .unwrap()
            .bias_upload()
            .map(|u| u.held_gen)
    };
    assert!(upload(&eng).is_none());
    eng.sync_slot_bias(pid, &[bi]).unwrap();
    let (cur, g0) = (eng.runner.plan().clone(), eng.runner.held().generation());
    let mut big = cur.clone();
    big.buffers[0] += 4096;
    let host = |z, n, _| Ok(Buffer::host(z, n));
    eng.runner.held_mut().bind(&big, host).unwrap();
    eng.runner.held_mut().bind(&cur, host).unwrap();
    assert_ne!(eng.runner.held().generation(), g0);
    eng.sync_slot_bias(pid, &[bi]).unwrap();
    assert_eq!(upload(&eng), Some(eng.runner.held().generation()));
    // Shape and dtype mismatches reject with InputShape.
    let refused = |e: &mut Engine, at| {
        let got = e.sync_slot_bias(pid, &[at]);
        matches!(got, Err(Error::Run(InputShape(i))) if i == at)
    };
    assert!(refused(&mut eng, 999));
    Arc::make_mut(&mut eng.runner.base_mut().plan).inputs[bi].len = orig.len - 1;
    assert!(refused(&mut eng, bi));
    for form in [BF16_FORM, U32_FORM] {
        Arc::make_mut(&mut eng.runner.base_mut().plan).inputs[bi] = Slot { form, ..orig };
        eng.invalidate_bias_upload();
        assert!(refused(&mut eng, bi));
    }
    Arc::make_mut(&mut eng.runner.base_mut().plan).inputs[bi] = orig;
}

#[test]
fn steering_logits() {
    let tmp = tessera_testkit::Scratch::new("steer-logits");
    let path = tmp.join("demo.safetensors");
    for mode in ["add", "project"] {
        let (mut g, w) = scored_toy();
        let (h, l) = crate::steer::dimensions(&g).unwrap();
        tessera_testkit::steer_fixture(&path, "demo", "full", mode, h, l);
        let plan = crate::SteeringPlan::load(path.to_str().unwrap(), None, h, l, None).unwrap();
        let open = |g: &crate::Graph| open_engine(g, &w, 16, &Recipe::default(), &host_settings());
        let rows = [row(0, 3, 0), row(1, 3, 0)];
        let (plain, n) = open(&g).last_logits(&rows).unwrap();
        let tables = crate::steer::rewrite(&mut g, &plan).unwrap();
        let mut e = open(&g);
        e.load_steering(w.len() as u32, tables).unwrap();
        let (stock, _) = e.last_logits(&rows).unwrap();
        assert!(tessera_testkit::max_abs_diff(&plain, &stock) < 1e-5);
        let selected = plan.resolve(Some("demo"), None).unwrap();
        e.steer_slot(1, selected).unwrap();
        let (mixed, _) = e.last_logits(&rows).unwrap();
        for (a, b) in mixed[..n].iter().zip(&stock) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_ne!(mixed[n..], stock[n..]);
        e.steer_slot(1, Default::default()).unwrap();
        assert_eq!(e.last_logits(&rows).unwrap().0, stock);
    }
}
