//! Decoupled sliding-window ring parity, reuse, rewind, and retune tests.

use tessera_engine::kv::KvConfig;
use tessera_engine::testing::{
    answer, batch_events, collect_ids, host_settings, kept_k, open_engine, req, row, step_feeds,
};
use tessera_engine::{Batch, Engine, Event, Fair, Recipe, Request};
use tessera_engine_hooks::Hooks;
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::Role::{Logits, Positions, Slots, Tokens};
use tessera_graph::{DType, Dim, Graph, Mask, Op, PathSeg, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::{
    Device, Pins, RING_SLACK, View, knob_faults, lower, sliding_ring_with as swa_ring,
};
use tessera_models::ds41::{Config, Moe, rope_tables, stepper};
use tessera_models::{decoder, inkling2, shared::Swiglu};
use tessera_rules as _;
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, Scratch, max_abs_diff, weights};
use tessera_trace::{EntryKind, Model, Norm, Port};

fn ds41_graph(ctx: u64, win: u64, slim: bool) -> (Config, Graph, Vec<Tensor>) {
    let mut c = Config::ds41_small();
    (c.stack.max_seqs, c.stack.max_context, c.sliding_window) = (2, ctx, win);
    if slim {
        (c.stack.hidden, c.stack.ffn, c.shared_ffn) = (64, 64, 64);
        (c.experts, c.stack.heads, c.stack.head_dim) = (4, 4, 16);
        (c.rope, c.q_latent, c.o_groups, c.o_rank) = (4, 8, 2, 8);
    }
    let (stp, tables) = (stepper::<Moe>(&c), rope_tables(&c));
    let names = "plain_cos plain_sin yarn_cos yarn_sin yarn_cos_r2 yarn_sin_r2";
    let mut ws = weights(&stp, &mut Noise(7));
    for (w, t) in stp.weights.iter().zip(&mut ws) {
        let nm = PathSeg::dotted(&w.path);
        if let Some(i) = names.split(' ').position(|n| n == nm) {
            *t = Tensor::f32(t.shape.clone(), tables[i / 2][i % 2].clone());
        } else if nm.ends_with(".scale") {
            *t = Tensor::f32(t.shape.clone(), vec![0.1; t.len()]);
        }
    }
    (c, stp, ws)
}

fn rec_for(rc: u64, slack: Option<u64>) -> Recipe {
    let mut r = Recipe::default();
    r.shape.set("kv:ring_chunk", rc).unwrap();
    if let Some(s) = slack {
        r.shape.set("kv:ring_slack", s).unwrap();
    }
    r
}

fn gen_ids(e: &mut Engine, toks: &[u32], n: usize) -> Vec<u32> {
    collect_ids(&batch_events(&mut Batch::new(e, Box::new(Fair)), toks, n))
}

#[test]
fn ds41_ring_parity() {
    use tessera_engine_hooks::lanes::{INITIAL_DYNAMIC_KV_ROWS as D0, dynamic_kv_bounds as kvb};
    assert!(knob_faults().is_empty(), "{:?}", knob_faults());
    let (hs, mut krec) = (host_settings(), Recipe::default());
    let mut mdev = Device::guess(&hs);
    mdev.platform.backend = "metal".into();
    krec.share_kept(524_288);
    assert_eq!(kvb(&krec, 4, 131_072, &mdev, &hs).0, Some(D0));
    krec.shape.set("kv:initial_rows", 262_144).unwrap();
    assert_eq!(kvb(&krec, 4, 131_072, &mdev, &hs).0, Some(262_144));
    let fl = stepper::<Moe>(&Config::ds41_flash(32, 131_072));
    let k = rec_for(24_576, Some(64)).shape;
    let rs: Vec<_> = (0..fl.kept.len() as u32)
        .filter_map(|i| swa_ring(&fl, i, &k))
        .collect();
    assert_eq!(rs, vec![192; 40]);
    let (cfg, stp, ws) = ds41_graph(512, 16, false);
    let specs: &[&[(u32, u32, u32)]] = &[
        &[(0, 0, 150), (1, 0, 10)],
        &[(0, 150, 1), (1, 10, 1)],
        &[(0, 151, 119), (1, 11, 1)],
        &[(0, 270, 4)],
        &[(0, 272, 2), (1, 12, 2)],
    ];
    let (mut st, mut refs) = (Store::default(), Vec::new());
    for &sp in specs {
        let mut rs = Vec::new();
        for &(s, p0, c) in sp {
            let tok = |p| (s * 31 + p * 17 + 5) % cfg.stack.vocab as u32;
            rs.extend((p0..p0 + c).map(|p| row(s, tok(p), p)));
        }
        let out = run_kept(&stp, &ws, &mut st, 0, &step_feeds(&rs)).unwrap();
        let ids = out[0].indices().unwrap();
        let w: Vec<u32> = ids.iter().map(|&x| x as u32).collect();
        refs.push((rs.len(), rs, w));
    }
    let rec = rec_for(2048, Some(64));
    for s in runs() {
        let mut dev = Device::guess(&s).pinned(Pins::all(F32_FORM));
        dev.set_knobs(&rec.shape);
        let mut eng = open_engine(&stp, &ws, 512, &rec, &s);
        assert_eq!(eng.exact_tail_slack(), 112);
        for (n, rows, want) in &refs {
            let sz = [(Seqs, 2), (Context, 512), (Rows, *n as u64)];
            let p = lower(&stp, 0, &sz, &dev).unwrap();
            assert_eq!(p.steps.iter().any(|x| x.rule == "swa_save"), *n > 112);
            assert_eq!(&eng.step(rows).unwrap(), want);
        }
    }
}

#[test]
fn swa_stage_parity() {
    let (f, b) = (Dim::fixed, Dim::bounded);
    let mut dims = vec![f(Seqs, 3), b(Context, 1024), f(Heads, 2)];
    dims.extend([f(KvHeads, 2), f(HeadDim, 16), b(Rows, 512)]);
    let m = Model::new(dims);
    let t = |h| TensorType::new([Rows, h, HeadDim], DType::F32);
    let u = TensorType::new([Rows], DType::U32);
    let k = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (keys, vals, pt) = (m.kept(k.clone()), m.kept(k), |role, ty| Port { role, ty });
    let (qp, kvp) = (pt(Tokens, t(Heads)), pt(Tokens, t(KvHeads)));
    let ps = [qp, kvp.clone(), kvp, pt(Slots, u.clone()), pt(Positions, u)];
    let [q, k, v, s, pos] = m.entry(EntryKind::Step, ps);
    let (ka, va) = (k.append(&keys, [&s, &pos]), v.append(&vals, [&s, &pos]));
    let out = m.attend_rows(Mask::Back(127), 0.25, [&q, &ka, &va], [&s, &pos], None);
    let g = m.finish([(Logits, &out)]);
    let specs: &[&[(u32, u32, u32)]] = &[
        &[(0, 0, 256), (1, 0, 16)],
        &[(0, 256, 2), (1, 16, 2)],
        &[(2, 0, 198), (0, 258, 1), (1, 18, 1)],
        &[(0, 259, 200), (2, 198, 2)],
        &[(0, 459, 8)],
        &[(0, 463, 4), (1, 19, 3), (2, 200, 3)],
    ];
    let (mut draws, mut st, mut batches) = (Noise(89), Store::default(), Vec::new());
    for &sp in specs {
        let (mut sl, mut po) = (vec![], vec![]);
        for &(s, p0, c) in sp {
            (0..c).for_each(|k| (sl.push(s), po.push(p0 + k)).0);
        }
        let n = sl.len();
        let mut f = || Tensor::f32(vec![n, 2, 16], (0..n * 32).map(|_| draws.draw()).collect());
        let (sl, po) = (Tensor::u32(vec![n], sl), Tensor::u32(vec![n], po));
        let ins = [f(), f(), f(), sl, po];
        let out = run_kept(&g, &[], &mut st, 0, &ins).unwrap();
        batches.push((n as u64, ins, out[0].floats().unwrap().to_vec()));
    }
    let knobs = rec_for(2048, Some(64)).shape;
    for s in runs() {
        for &(kv_f, tol) in &[(F32_FORM, 1e-4f32), (BF16_FORM, 2e-2), (FP8_FORM, 2e-1)] {
            let mut dev = Device::guess(&s).pinned(Pins::default().kept(kv_f));
            dev.set_knobs(&knobs);
            let mut run: Option<Box<dyn Run>> = None;
            for (n, ins, want) in &batches {
                let p = lower(&g, 0, &[(Seqs, 3), (Rows, *n), (Context, 1024)], &dev).unwrap();
                let staged = p.steps.iter().any(|x| x.rule == "swa_save");
                assert_eq!((p.kept_info[0].context, staged), (192, *n > 64));
                let r = if let Some(r) = run.as_mut() {
                    r.replan(&p).unwrap();
                    r
                } else {
                    run.insert(open(p, &s).unwrap())
                };
                let vs: Vec<View> = ins.iter().map(Tensor::view).collect();
                assert!(max_abs_diff(r.run(&vs).unwrap()[0].floats().unwrap(), want) < tol);
            }
        }
    }
}

fn check_rewind(g: &Graph, w: &[Tensor], ctx: usize, rec: &Recipe, want: usize) {
    let mut r = rec.clone();
    if r.shape.get("kv", "snap_floor_mib").is_none() {
        r.shape.set("kv:snap_floor_mib", 0).unwrap();
    }
    let mut e = open_engine(g, w, ctx, &r, &host_settings());
    assert_eq!(e.exact_tail_slack(), want);
    let mut b = Batch::new(&mut e, Box::new(Fair));
    let seq = |n| (0..n as u32).map(|i| i % 50 + 1).collect::<Vec<_>>();
    let id = b.live_open().unwrap();
    b.live_set(id, &seq(120)).unwrap();
    let mark = b.live_mark(id).unwrap();
    b.live_set(id, &seq(220)).unwrap();
    b.live_rewind(id, mark).unwrap();
    b.live_close(id);
}

#[test]
fn swa_reuse_rewind() {
    let mut g = decoder::stepper::<Norm, Swiglu>(&decoder::Config::toy(2, 4096));
    for n in &mut g.nodes {
        if let Op::Attend(a) = &mut n.op {
            a.mask = Mask::Back(63);
        }
    }
    let w = weights(&g, &mut Noise(43));
    let mut rec = rec_for(24_576, None);
    rec.shape.set("kv:snap_floor_mib", 0).unwrap();
    let prompt: Vec<u32> = (0..540).map(|i| (i * 7 + 3) % 50 + 1).collect();
    let next = [&prompt[..], &[51, 52, 53, 54, 55, 56]].concat();
    let mut ce = open_engine(&g, &w, 4096, &rec, &host_settings());
    assert_eq!(ce.exact_tail_slack(), RING_SLACK);
    let cold = gen_ids(&mut ce, &next, 3);
    let mut e = open_engine(&g, &w, 4096, &rec, &host_settings());
    let mut b = Batch::new(&mut e, Box::new(Fair));
    b.reuse();
    let _ = batch_events(&mut b, &prompt, 100);
    let ev = batch_events(&mut b, &next, 3);
    assert!(kept_k(&ev).is_some_and(|k| k + 64 >= 540) && collect_ids(&ev) == cold);
    check_rewind(&g, &w, 4096, &rec, RING_SLACK);
}

#[test]
fn swa_rewind_retune() {
    let (def, big) = (Recipe::default(), rec_for(24_576, None));
    let mut ic = inkling2::Config::small();
    (ic.stack.max_seqs, ic.stack.layers, ic.sliding_window) = (2, 2, 64);
    (ic.global, ic.loop_start, ic.loop_end, ic.loop_passes) = (vec![false, true], 0, 0, 1);
    for (ctx, rec, slack) in [(2048, &def, usize::MAX), (4096, &big, RING_SLACK)] {
        ic.stack.max_context = ctx as u64;
        let ig = inkling2::stepper::<inkling2::Plain>(&ic);
        check_rewind(&ig, &weights(&ig, &mut Noise(43)), ctx, rec, slack);
        let (_, g, w) = ds41_graph(ctx as u64, 64, true);
        check_rewind(&g, &w, ctx, rec, slack);
    }
    let (_, g, w) = ds41_graph(4096, 64, true);
    let compact = rec_for(24_576, Some(64));
    assert_eq!(swa_ring(&g, 0, &compact.shape), Some(128));
    let prompt: Vec<u32> = (0..80).map(|i| (i * 5 + 1) % 50 + 1).collect();
    let mut cold = open_engine(&g, &w, 4096, &def, &host_settings());
    let mut eng = open_engine(&g, &w, 4096, &compact, &host_settings());
    let got = (eng.exact_tail_slack(), gen_ids(&mut eng, &prompt, 4));
    assert_eq!(got, (64, gen_ids(&mut cold, &prompt, 4)));
    // Changing kv:ring_slack must force a reload.
    assert!(eng.retune(&compact).unwrap());
    let mut wider = compact.clone();
    wider.shape.set("kv:ring_slack", 512).unwrap();
    assert!(!eng.retune(&wider).unwrap() && !eng.retune(&def).unwrap());
}

/// Kept rows, ids and logprobs of one answer.
fn ask(b: &mut Batch, toks: &[u32], n: usize) -> (Option<usize>, Vec<u32>, Vec<f32>) {
    let logprobs = Some(0);
    let ev = answer(
        b,
        Request {
            logprobs,
            ..req(toks, n)
        },
    );
    let lp = ev.iter().filter_map(|e| match e {
        Event::Logprob(l) => Some(l.logprob),
        _ => None,
    });
    (kept_k(&ev), collect_ids(&ev), lp.collect())
}

#[test]
fn ring_store_restore() {
    let (_, g, w) = ds41_graph(1024, 64, true);
    let mut rec = rec_for(24_576, Some(64));
    rec.kept = tessera_lower::kept::named("paged").unwrap();
    for (k, v) in [("batch:rows", 256), ("batch:tail_fold", 0)] {
        rec.shape.set(k, v).unwrap();
    }
    for s in runs() {
        let dir = Scratch::new("ring-store");
        let spec = format!("ssd:{},size=64M,persist=on,keep=all", dir.display());
        let store = KvConfig::parse(&spec).unwrap();
        // Answers of 80 outlast the 64 spare ring rows.
        for (n, held) in [(150, 128), (640, 576)] {
            let prompt: Vec<u32> = (0..n).map(|i| (i * 5 + held) % 50 + 1).collect();
            let run = || {
                let mut e = open_engine(&g, &w, 1024, &rec, &s);
                e.set_kv_store(&store).unwrap();
                let mut b = Batch::new(&mut e, Box::new(Fair));
                b.reuse();
                ask(&mut b, &prompt, 80)
            };
            let (cold, warm) = (run(), run());
            assert_eq!((cold.0, warm.0), (None, Some(held as usize)), "{n}");
            assert_eq!(warm.1, cold.1, "{n}");
            assert!(max_abs_diff(&warm.2, &cold.2) < 1e-3, "{n}");
        }
    }
}
