//! Ranked recurrent state and PLE replay parity tests.

use super::ranks;
use super::tp_host_kv::{Doomed, Fault, SharedState, SpyRun, lose_store};
use std::sync::{Arc, Mutex};
use tessera_engine::comm::{Error as CommError, Sockets, Transport};
use tessera_engine::kv::KvConfig;
use tessera_engine::testing::{
    ask_scored, batch_events, collect_ids, float_weights, host_settings, kept_k, loopback_links,
    ple_table, row, two_place,
};
use tessera_engine::{Batch, Engine, Error, Fair, PleStore, Row};
use tessera_engine_hooks::{
    self as hk, Head, Hooks, Kept, StateOp, encode_launch, encode_state_frame,
};
use tessera_graph::Graph;
use tessera_lower::{Recipe, Settings, Wants, kept};
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_models::{ds41, inkling2 as ik, qwen4_exp as q4};
use tessera_testkit::Scratch;
use tessera_trace::Norm;

/// A recipe with no free memory floor for snapshots.
fn snap_recipe() -> Recipe {
    let mut r = Recipe::default();
    r.shape.set("kv:snap_floor_mib", 0).unwrap();
    r
}

fn open_ctl(g: fn() -> Graph, l: Option<(Sockets, Box<dyn Transport>)>, r: &Recipe) -> Engine {
    let settings = Settings {
        profile: Some(1),
        ..host_settings()
    };
    let g = g();
    let stored = float_weights(&g, 3);
    let mut engine = match l {
        Some((s, c)) => Engine::open_ranked(g, 16, (r, &settings), two_place(false), s, c).unwrap(),
        None => Engine::open(g, 16, r, &settings).unwrap(),
    };
    engine.load(&stored).unwrap();
    engine
}

fn open_pair(graph: fn() -> Graph, links: Option<[Sockets; 2]>, recipe: &Recipe) -> Engine {
    open_ctl(graph, links.map(|[s, c]| (s, Box::new(c) as _)), recipe)
}

fn with_ranks(
    graph: fn() -> Graph,
    recipe: &Recipe,
    tune: impl Fn(&mut Engine) + Send + Clone + 'static,
    body: impl FnOnce(&mut Engine, &mut Engine),
) -> Engine {
    let [[s0, s1], [c0, c1]] = loopback_links();
    let theirs = recipe.clone();
    let tune_f = tune.clone();
    let follower = std::thread::spawn(move || {
        let mut e = open_pair(graph, Some([s1, c1]), &theirs);
        tune_f(&mut e);
        e.follow().unwrap();
    });
    let mut lead = open_pair(graph, Some([s0, c0]), recipe);
    tune(&mut lead);
    let mut alone = open_pair(graph, None, recipe);
    body(&mut lead, &mut alone);
    lead.dismiss().unwrap();
    follower.join().unwrap();
    lead
}

fn is_wire<T>(r: Result<T, Error>) -> bool {
    matches!(r, Err(Error::Wire))
}

fn same_logits(lead: &mut Engine, alone: &mut Engine, slot: u32, pos: u32) -> bool {
    let q = [row(slot, 12, pos)];
    let (x, y) = (
        lead.last_logits(&q).unwrap().0,
        alone.last_logits(&q).unwrap().0,
    );
    tessera_testkit::max_abs_diff(&x, &y) < 1e-4
}

fn check_reuse(lead: &mut Engine, alone: &mut Engine, modulo: u32) {
    let (mut lb, mut ab) = (
        Batch::new(lead, Box::new(Fair)),
        Batch::new(alone, Box::new(Fair)),
    );
    lb.reuse();
    ab.reuse();
    let mut run = |prompt: &[u32], kept| {
        let (e, b) = (
            batch_events(&mut lb, prompt, 3),
            batch_events(&mut ab, prompt, 3),
        );
        assert_eq!((kept_k(&e), collect_ids(&e)), (kept, collect_ids(&b)));
        collect_ids(&e)
    };
    let p1 = [&[1, 3, 5, 2, 7][..], &run(&[1, 3, 5, 2, 7], None), &[9]].concat();
    let mut p2 = [&p1[..], &run(&p1, Some(p1.len() - 2))].concat();
    p2[p1.len()] = (p2[p1.len()] + 1) % modulo + 1;
    run(&p2, Some(p1.len()));
}

fn ink() -> Graph {
    let mut c = ik::Config::small();
    c.stack.steps = tessera_engine::Steps::Masked;
    ik::stepper::<ik::Plain>(&c)
}

fn peek(e: &mut Engine) -> bool {
    e.logits_local(&[row(0, 2, 0)], &[0], false, true).is_ok()
}

fn save(l: &mut Engine, a: &mut Engine, s: bool) -> bool {
    l.copy_state(0, 4, s).unwrap() && a.copy_state(0, 4, s).unwrap()
}

/// Verifies ranked recurrent snapshot replay parity.
pub fn ranks_replay_snaps() {
    let (r, z) = (snap_recipe(), [row(0, 2, 0)]);
    let pick = |e: &mut Engine| is_wire(e.pick_hidden_ext(None, Some(&[0.0]), 1, None, false));
    let blocked = |e: &mut Engine| {
        is_wire(e.sync_min(4))
            && is_wire(e.fill_local(&z))
            && is_wire(e.start_slice(&z, 1))
            && is_wire(Hooks::resize_kv_pool(e, 2))
    };
    let step_eq =
        |l: &mut Engine, a: &mut Engine, q: &[Row]| l.step(q).unwrap() == a.step(q).unwrap();

    let [[s0, s1], [c0, c1]] = loopback_links();
    let follower = std::thread::spawn(move || {
        let d = snap_recipe();
        let mut e = open_pair(ink, Some([s1, c1]), &d);
        assert!(e.heed().unwrap().as_deref() == Some(b"1") && !e.retune(&d).unwrap());
        assert!(e.heed().unwrap().as_deref() == Some(b"2") && e.retune(&d).unwrap());
        assert!(e.follow().is_ok() && Hooks::copy_state_local(&mut e, 0, 5, true).unwrap());
        assert!(peek(&mut e) && e.follow().is_ok() && e.commit(1).is_ok() && e.follow().is_ok());
    });
    let mut l = open_pair(ink, Some([s0, c0]), &r);
    let mut a = open_pair(ink, None, &r);
    check_reuse(&mut l, &mut a, 50);
    l.clear_state_snaps(99, &[]);
    assert!(!l.copy_state(99, 4, true).unwrap() && step_eq(&mut l, &mut a, &z));
    assert!(save(&mut l, &mut a, true) && step_eq(&mut l, &mut a, &[row(0, 8, 1)]));
    assert!(l.restore_state(1, 0, 4).unwrap() && a.restore_state(1, 0, 4).unwrap());
    assert!(same_logits(&mut l, &mut a, 1, 1) && l.tune_ranks(b"1").is_ok());
    assert!(save(&mut l, &mut a, true) && !l.retune(&r).unwrap() && blocked(&mut l));
    assert!(
        is_wire(l.logits_local(&z, &[0], false, false))
            && is_wire(Hooks::copy_state_local(&mut l, 0, 5, true))
    );
    assert!(is_wire(Hooks::told(&mut l, b"x")) && step_eq(&mut l, &mut a, &[row(0, 16, 2)]));
    assert!(save(&mut l, &mut a, false) && l.tune_ranks(b"2").is_ok());
    assert!(l.retune(&r).unwrap() && a.retune(&r).unwrap() && same_logits(&mut l, &mut a, 0, 2));
    assert!(l.dismiss().is_ok() && Hooks::copy_state_local(&mut l, 0, 5, true).unwrap());
    assert!(peek(&mut l) && peek(&mut a) && save(&mut l, &mut a, true));
    assert!(
        is_wire(l.commit(1))
            && is_wire(l.commit_rows(&[true]))
            && pick(&mut l)
            && l.dismiss().is_ok()
    );
    assert!(is_wire(Hooks::resize_kv_pool(&mut l, 2)));
    assert!(l.commit(1).is_ok() && a.commit(1).is_ok());
    assert!(same_logits(&mut l, &mut a, 0, 1) && l.restore_state(0, 0, 4).unwrap());
    assert!(a.restore_state(0, 0, 4).unwrap() && same_logits(&mut l, &mut a, 0, 3));
    assert!(l.dismiss().is_ok() && follower.join().is_ok() && l.restore_state(1, 0, 4).unwrap());
    Hooks::clear_state_snaps_local(&mut l, 0, &[]);
    assert!(
        is_wire(l.dismiss())
            && is_wire(Hooks::restore_state_local(&mut l, 0, 0, 4))
            && blocked(&mut l)
    );
    assert!(is_wire(l.step(&z)) && is_wire(l.copy_state(0, 4, true)));
}

/// Verifies ranked score checks and PLE replay parity.
pub fn ranks_replay_ple() {
    fn q3m() -> Graph {
        let mut c = Config::qwen3_small();
        c.stack.steps = tessera_engine::Steps::Masked;
        stepper::<Norm, Swiglu>(&c)
    }
    let (r, z, v) = (snap_recipe(), [row(0, 2, 0)], [vec![2], vec![2]]);
    let (ple_path, cfg) = ple_table();
    let ple = move |e: &mut Engine| e.set_ple(PleStore::open(cfg.clone()).unwrap());
    with_ranks(
        q3m,
        &r,
        |_| {},
        |l, _| {
            assert!(l.scores(&z, &[0], &v[..1]).is_ok() && l.scores(&z, &[], &[]).is_err());
            assert!(l.scores(&z, &[1], &v[..1]).is_err() && l.scores(&z, &[0, 0], &v).is_err());
        },
    );
    let qwen = || {
        let mut c = q4::Config::tiny();
        c.stack.taps = vec![1];
        c.stack.steps = tessera_engine::Steps::Masked;
        q4::stepper::<q4::Moe>(&c)
    };
    let hid = vec![0.1f32; q4::Config::tiny().stack.hidden as usize];
    let [[s0, s1], [c0, c1]] = loopback_links();
    let pf = ple.clone();
    let qf = std::thread::spawn(move || {
        let mut e = open_pair(qwen, Some([s1, c1]), &snap_recipe());
        pf(&mut e);
        assert!(e.follow().is_ok() && peek(&mut e) && e.follow().is_ok());
        assert!(e.commit(1).is_ok() && e.follow().is_ok());
    });
    struct Tap(Sockets, Arc<Mutex<Vec<Vec<u8>>>>);
    impl Transport for Tap {
        fn rank(&self) -> u32 {
            self.0.rank()
        }
        fn ranks(&self) -> u32 {
            self.0.ranks()
        }
        fn exchange(&mut self, m: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
            self.1.lock().unwrap().push(m.to_vec());
            self.0.exchange(m)
        }
    }
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut ql = open_ctl(qwen, Some((s0, Box::new(Tap(c0, seen.clone())))), &r);
    let mut qa = open_pair(qwen, None, &r);
    ple(&mut ql);
    ple(&mut qa);
    check_reuse(&mut ql, &mut qa, 30);
    ql.hint_next_ple(vec![row(0, 1, 1), row(0, 2, 2)]);
    ql.hint_next_ple(vec![row(0, 9, 1), row(0, 10, 3)]);
    ql.hint_next_ple(vec![row(0, 1, 15), row(0, 2, 16)]);
    ql.seed_ple(99, &[1]);
    ql.seed_ple(0, &[1, 3, 5]);
    qa.seed_ple(0, &[1, 3, 5]);
    seen.lock().unwrap().clear();
    assert!(same_logits(&mut ql, &mut qa, 0, 3));
    ql.hint_next_ple(vec![row(0, 5, 1), row(0, 7, 2)]);
    assert!(same_logits(&mut ql, &mut qa, 0, 4));
    Hooks::hint_next_ple_local(&mut ql, vec![row(0, 7, 2)]);
    assert!(same_logits(&mut ql, &mut qa, 0, 5));
    ql.hint_next_ple(vec![row(0, 9, 3)]);
    assert!(ql.dismiss().is_ok());
    let mut got = Vec::new();
    for b in seen.lock().unwrap().drain(..) {
        if let Some(l) = b.strip_prefix(&[0; 4]).and_then(hk::decode_launch) {
            got.push((0u8, l.state_ops));
        } else if let Some(r) = b.strip_prefix(&[6, 0, 0, 0]) {
            got.push((6u8, hk::decode_state_frame(r).unwrap()));
        }
    }
    let hp = got[0].1.iter().any(|o| matches!(o, StateOp::HintPle(..)));
    assert!(got[0].0 == 0 && !hp && got[0].1.contains(&StateOp::SeedPle(0, vec![1, 3, 5])));
    let h1 = StateOp::HintPle(0, 1, vec![5, 7]);
    let h2 = StateOp::HintPle(0, 3, vec![9]);
    assert_eq!(got[1..], [(0, vec![h1]), (0, vec![]), (6, vec![h2])]);
    assert!(peek(&mut ql) && peek(&mut qa) && save(&mut ql, &mut qa, true));
    assert!(
        is_wire(ql.commit(1))
            && is_wire(ql.pick_hidden_ext(None, Some(&hid), 1, None, false))
            && ql.dismiss().is_ok()
    );
    assert!(ql.commit(1).is_ok() && qa.commit(1).is_ok() && same_logits(&mut ql, &mut qa, 0, 1));
    assert!(ql.dismiss().is_ok() && qf.join().is_ok());
    assert!(peek(&mut qa) && qa.pick_hidden_ext(None, Some(&hid), 1, None, false).is_ok());
    assert!(is_wire(qa.commit(1)));
    ql.seed_ple(0, &[1, 3, 4]);
    Hooks::seed_ple_local(&mut ql, 0, &[1, 3, 5]);
    assert!(is_wire(ql.step(&z)) && std::fs::remove_file(ple_path).is_ok());
}

/// Verifies paged ranked replay and rejection of bad state frames.
pub fn ranks_replay_paged() {
    let z = [row(0, 2, 0)];
    let r = Recipe {
        kept: &kept::PAGED16,
        ..snap_recipe()
    };
    let mut pl = with_ranks(ink, &r, |_| {}, |l, a| check_reuse(l, a, 50));
    let mut k = Kept::paged(2, 16, 4, 16);
    assert!(pl.copy_state(0, 4, true).unwrap());
    Hooks::clear_state_snaps_local(&mut pl, 0, &[]);
    assert!(is_wire(pl.grow_kept_local(&mut k, &z)) && k.pages(0).is_none_or(<[u32]>::is_empty));

    let (n, c) = (Wants::NONE, StateOp::Clear(0, vec![]));
    let oob = StateOp::HintPle(0, 15, vec![1, 2]);
    let [[_, s1], [mut c0, c1]] = loopback_links();
    let enc = |h, o: &[StateOp]| [vec![0; 4], encode_launch(&z, &[0], &h, n, &[], &[], o)].concat();
    let bads = [
        vec![0; 4],
        vec![6, 0, 0, 0, 1, 0, 0, 0, 99, 0, 0, 0],
        enc(Head::Full(Some(vec![])), std::slice::from_ref(&c)),
        enc(Head::Full(None), &[c.clone(), StateOp::Restore(1, 0, 6)]),
        encode_state_frame(6, &[c.clone(), StateOp::Restore(1, 0, 4)]),
        enc(Head::Full(None), &[c.clone(), oob.clone()]),
        encode_state_frame(6, &[c, oob]),
    ];
    let bad_f = std::thread::spawn(move || {
        let mut e = open_pair(ink, Some([s1, c1]), &snap_recipe());
        assert!(Hooks::copy_state_local(&mut e, 0, 4, true).unwrap());
        for i in 0..7 {
            let r = e.heed();
            assert!(match i {
                5.. => matches!(r, Err(Error::RowPlace)),
                _ => is_wire(r) == (i < 2),
            });
            assert!(Hooks::restore_state_local(&mut e, 0, 0, 4).unwrap());
        }
    });
    let ack = [vec![1], vec![1]];
    assert!(ack.iter().chain(&bads).all(|b| c0.exchange(b).is_ok()) && bad_f.join().is_ok());
}

/// Verifies 2-rank ERNIE-5.5 paged warm prefix replay parity.
pub fn ranks_ernie_warm_replay() {
    use tessera_models::ernie55;

    let mut cfg = ernie55::Config::ernie55_small();
    cfg.stack.max_context = 32;
    let g = ernie55::stepper::<ernie55::Moe>(&cfg);
    let recipe = Recipe {
        kept: &kept::PAGED16,
        ..Recipe::default()
    };
    let settings = host_settings();
    let open = |links: Option<[Sockets; 2]>| {
        let stored = float_weights(&g, 7);
        let mut e = match links {
            Some([sums, ctrl]) => {
                let place = two_place(false);
                let ctrl: Box<dyn Transport> = Box::new(ctrl);
                Engine::open_ranked(g.clone(), 32, (&recipe, &settings), place, sums, ctrl)
            }
            None => Engine::open(g.clone(), 32, &recipe, &settings),
        }
        .unwrap();
        e.load(&stored).unwrap();
        e
    };
    let lead = |lead: &mut Engine| {
        let mut alone = open(None);
        let (mut lb, mut ab) = (
            Batch::new(lead, Box::new(Fair)),
            Batch::new(&mut alone, Box::new(Fair)),
        );
        lb.budget(6);
        ab.budget(6);
        lb.reuse();
        ab.reuse();
        // Cold multi-chunk prefill saves HCA snaps, warm replay restores them.
        let p1: Vec<u32> = (1..=20).collect();
        let (e1, a1) = (batch_events(&mut lb, &p1, 3), batch_events(&mut ab, &p1, 3));
        assert_eq!((kept_k(&e1), collect_ids(&e1)), (None, collect_ids(&a1)));
        let (e2, a2) = (batch_events(&mut lb, &p1, 3), batch_events(&mut ab, &p1, 3));
        assert!(kept_k(&e2).is_some_and(|k| k > 0));
        assert_eq!(
            (kept_k(&e2), collect_ids(&e2)),
            (kept_k(&a2), collect_ids(&a2))
        );
        // Diverging tail reuses warm prefix with COW partial-page copy.
        let mut p2 = p1.clone();
        p2[19] = 42;
        let (e3, a3) = (batch_events(&mut lb, &p2, 3), batch_events(&mut ab, &p2, 3));
        assert!(kept_k(&e3).is_some_and(|k| k > 0));
        assert_eq!(
            (kept_k(&e3), collect_ids(&e3)),
            (kept_k(&a3), collect_ids(&a3))
        );
        drop(lb);
        lead.dismiss().unwrap();
    };
    let ((), res) = ranks(|_, s, c| open(Some([s, c])), lead, |e| e.follow());
    res.unwrap();
}

/// Verifies the split GLM-5.4 plan orders phased sums.
pub fn glm54_split_phased() {
    use tessera_engine::Launch;
    use tessera_models::mla;

    let g = mla::stepper::<mla::Moe>(&mla::Config::glm54_small());
    let mut r = Recipe::default();
    r.shape.set("ranks:split_rows", 8).unwrap();
    r.shape.set("ranks:phase_heavy", 2).unwrap();
    let [[s0, _], [c0, _]] = loopback_links();
    // Only rank 0's plan is lowered. No peer exchange.
    let (hs, place) = (host_settings(), two_place(true));
    let e = Engine::open_ranked(g, 16, (&r, &hs), place, s0, Box::new(c0)).unwrap();
    let lowered = e.probe().explain(&r, Launch::Prefill(16)).unwrap();
    assert_eq!(format!("{:?}", lowered.picked), "Split");
    assert_eq!(lowered.plan.steps.len(), lowered.report.total_ops);
}

/// Verifies dynamic KV row bounds alignment and device override.
pub fn kv_bounds_align() {
    use tessera_engine::LAYOUTS;
    use tessera_engine_hooks::lanes::{INITIAL_DYNAMIC_KV_ROWS as I, dynamic_kv_bounds as b};
    use tessera_lower::{Device, Knobs};

    let layout = LAYOUTS
        .iter()
        .find_map(|e| (e.value.page() == Some(16)).then_some(e.value))
        .unwrap();
    let (p, s, ip) = (layout.page().unwrap(), Settings::default(), I / 16);
    assert_eq!(p, 16);
    let mk = |r, f: &[&str]| {
        let mut shape = Knobs::default();
        f.iter().for_each(|x| shape.parse(x).unwrap());
        let mut rec = Recipe::default();
        (rec.kept, rec.kept_rows, rec.shape) = (layout, Some(r), shape);
        rec
    };
    let mut d = Device::default();
    let f = &["kv:initial_rows=1025"][..];
    for (be, r, fl, sl, w) in [
        ("metal", I, &[][..], 2, (None, ip, ip)),
        ("metal", I * 2, &[], 4, (Some(I), ip, ip * 2)),
        ("metal", 65 * p, f, 2, (None, 65, 65)),
        ("metal", 128 * p, f, 4, (Some(65 * p), 65, 128)),
        ("cuda", I * 2, &[], 4, (Some(I), ip, ip * 2)),
    ] {
        d.platform.backend = be.into();
        assert_eq!(b(&mk(r, fl), sl, p, &d, &s), w);
    }
    d.kept_alloc_rows = Some(p + 1);
    assert_eq!(b(&mk(p * 2, &[]), 2, p, &d, &s), (Some(p * 2), 2, 2));
}

/// Dynamic paged KV preserves dedicated buffers during owned-attention probing.
pub fn owned_dynamic_kv() {
    use tessera_engine::{Memory, sizer};

    let mut cfg = ds41::Config::ds41_small();
    cfg.stack.max_context = 2048;
    let graph = ds41::stepper::<ds41::Moe>(&cfg);
    let mut recipe = Recipe {
        kept: Engine::paged_layout(),
        kept_rows: Some(16_384),
        ..Recipe::default()
    };
    for k in [
        "kv:initial_rows=1024",
        "ranks:own_rows=4",
        "batch:rows=4",
        "shard:own_unshard_elems=16000000",
    ] {
        recipe.shape.parse(k).unwrap();
    }
    let measure = |memory, starting| {
        let guard = if starting {
            sizer::sizing().starting_pool()
        } else {
            sizer::sizing()
        };
        let [[s0, s1], [c0, c1]] = loopback_links();
        let cfg = Settings {
            memory,
            ..host_settings()
        };
        let pair = (
            Engine::open_ranked(
                graph.clone(),
                2048,
                (&recipe, &cfg),
                two_place(false),
                s0,
                Box::new(c0),
            )
            .unwrap(),
            Engine::open_ranked(
                graph.clone(),
                2048,
                (&recipe, &cfg),
                two_place(false),
                s1,
                Box::new(c1),
            )
            .unwrap(),
        );
        drop(pair);
        guard.sized()
    };
    let full = measure(Memory::Off, false);
    let staged = measure(Memory::Off, true).weights / 2;
    let skipped = measure(Memory::Bytes(1), true).weights / 2;
    assert!(staged > skipped);
    let (fk, w, sc) = (full.kept / 2, full.weights / 2, full.scratch / 2);
    // Tight budget below 2*fk must still admit owned-attention.
    let tight = w + fk + fk / 2 + sc + full.largest + (4 << 20);
    assert!(tight < w + 2 * fk + sc + full.largest);
    assert_eq!(measure(Memory::Bytes(tight), true).weights / 2, staged);
}

/// Narrow and packed weights stream without F32 decode in `largest_full_weight`.
pub fn largest_weight_copy() {
    use tessera_engine::sizer;
    use tessera_graph::{DType, DimExpr, Graph, Shape, TensorType, Weight as GWeight};
    use tessera_lower::form::{BF16_FORM, F32_FORM, INT4_G32_FORM};
    use tessera_lower::{Loaded, Plan, Slot};

    let mut g = Graph::new(Vec::new());
    let ty = TensorType::new(Shape(vec![DimExpr::Const(1024)]), DType::F32);
    g.weights.push(GWeight {
        path: Vec::new(),
        ty,
    });
    let plan = |form: &'static dyn tessera_lower::form::Load, part| {
        let mut s = Slot::floats(0, 1024);
        s.form = form;
        Plan {
            id: Plan::fresh(),
            zones: vec![0],
            buffers: vec![form.bytes(1024)],
            weights: vec![Loaded {
                weight: 0,
                slot: s,
                share: None,
                part,
                bytes: None,
            }],
            ..Plan::default()
        }
    };
    let empty = Plan::default();
    assert_eq!(
        sizer::largest_full_weight(&g, &empty, &plan(BF16_FORM, None), 4),
        2048
    );
    let i4 = INT4_G32_FORM.bytes(1024) as u64;
    assert_eq!(
        sizer::largest_full_weight(&g, &empty, &plan(INT4_G32_FORM, None), 4),
        i4
    );
    assert_eq!(
        sizer::largest_full_weight(&g, &empty, &plan(F32_FORM, None), 4),
        1024 * 12
    );
    assert_eq!(
        sizer::largest_full_weight(&g, &empty, &plan(BF16_FORM, Some(0)), 4),
        8192
    );
}

/// Verifies every rank skips a snapshot that one rank lacks.
pub fn ranks_vote_snaps() {
    let rec = Recipe {
        kept: Engine::paged_layout(),
        ..Recipe::default()
    };
    let (g, s) = (ink(), host_settings());
    let dir = Scratch::new("vote-snaps");
    for deny in [0, 1] {
        let open = |rank: u32, sm: Sockets, ct: Sockets| {
            let at = (&rec, &s);
            let ct = Box::new(ct);
            let mut e = Engine::open_ranked(g.clone(), 16, at, two_place(false), sm, ct).unwrap();
            e.load(&float_weights(&g, 3)).unwrap();
            let fault = [Fault::None, Fault::DenySaves(0b11)][usize::from(rank == deny)];
            SpyRun::wrap(&mut e, rank, 0, fault, false, SharedState::new());
            let spec = format!("ssd:{}/{deny}-{rank},size=4M", dir.display());
            e.set_kv_store(&KvConfig::parse(&spec).unwrap()).unwrap();
            e
        };
        // Each rank saves snapshot 1 for itself.
        let local = |e: &mut Engine| [(); 2].map(|()| e.copy_state_local(0, 1, true).unwrap());
        let lead = |e: &mut Engine| {
            e.step(&[row(0, 2, 0)]).unwrap();
            let told = [(); 2].map(|()| e.copy_state(0, 0, true).unwrap());
            let want = e.step(&[row(0, 8, 1)]).unwrap();
            assert!(e.restore_state(0, 0, 0).unwrap());
            assert_eq!(e.step(&[row(0, 8, 1)]).unwrap(), want);
            e.dismiss().unwrap();
            (told, local(e))
        };
        let follow = |e: &mut Engine| {
            e.follow().unwrap();
            local(e)
        };
        let (got, theirs) = ranks(open, lead, follow);
        assert_eq!(
            (got, theirs),
            (([false, true], [false, true]), [false, true])
        );
    }
}

/// DS4.1 model with 64-row sliding windows.
pub fn ring_config(ctx: u64) -> ds41::Config {
    let mut c = ds41::Config::ds41_small();
    (c.stack.max_seqs, c.stack.max_context, c.sliding_window) = (2, ctx, 64);
    (c.stack.hidden, c.stack.ffn, c.shared_ffn) = (64, 64, 64);
    (c.experts, c.stack.heads, c.stack.head_dim) = (4, 4, 16);
    (c.rope, c.q_latent, c.o_groups, c.o_rank) = (4, 8, 2, 8);
    c
}

/// Paged recipe without owned rows, to plan fewer sizes.
fn store_recipe() -> Recipe {
    let mut rec = Recipe {
        kept: Engine::paged_layout(),
        ..snap_recipe()
    };
    rec.shape.set("ranks:own_rows", 0).unwrap();
    rec
}

/// Keeps `ring_config` windows in 128-row rings.
pub fn ring_recipe() -> Recipe {
    let mut rec = store_recipe();
    for (k, v) in [("kv:ring_chunk", 24_576), ("kv:ring_slack", 64)] {
        rec.shape.set(k, v).unwrap();
    }
    rec
}

const LOSE_CTX: usize = 256;

/// Checks two-rank answers as stored state is reused or lost.
fn lose_state(g: &Graph, rec: &Recipe) {
    let (s, dir, doomed) = (
        host_settings(),
        Scratch::new("lose-state"),
        Doomed::default(),
    );
    let run = |asks: &[&[u32]]| {
        let open = |rank: u32, sm: Sockets, ct: Sockets| {
            let (at, place) = ((rec, &s), two_place(false));
            let mut e =
                Engine::open_ranked(g.clone(), LOSE_CTX, at, place, sm, Box::new(ct)).unwrap();
            e.load(&float_weights(g, 3)).unwrap();
            let at = dir.join(format!("r{rank}"));
            let spec = format!("ssd:{},size=64M,persist=on,keep=all", at.display());
            e.set_kv_store(&KvConfig::parse(&spec).unwrap()).unwrap();
            lose_store(
                &mut e,
                if rank == 1 {
                    doomed.clone()
                } else {
                    Doomed::default()
                },
            );
            e
        };
        let lead = |e: &mut Engine| {
            let mut b = Batch::new(e, Box::new(Fair));
            b.reuse();
            let ask = |(i, p): (usize, &&[u32])| {
                // Rank 1 loses its store during the fourth ask.
                *doomed.lock().unwrap() = (i == 3).then(|| dir.join("r1"));
                ask_scored(&mut b, p, 4)
            };
            let got: Vec<_> = asks.iter().enumerate().map(ask).collect();
            drop(b);
            e.dismiss().unwrap();
            got
        };
        ranks(open, lead, |e| e.follow().unwrap()).0
    };
    let [x, y] = [5, 7].map(|by| (0..193).map(|i| (i * by) % 12 + 1).collect::<Vec<u32>>());
    let cold = run(&[&x, &y]);
    let warm = run(&[&x[..65], &x, &y[..65], &y]);
    assert_eq!(
        [&cold[0], &cold[1], &warm[0], &warm[2]].map(|a| a.0),
        [None; 4]
    );
    assert_eq!((warm[1].0, warm[3].0 == Some(192)), (Some(192), false));
    for (w, c) in [(&warm[1], &cold[0]), (&warm[3], &cold[1])] {
        assert_eq!((&w.1, w.2.len()), (&c.1, 4));
        assert!(tessera_testkit::max_abs_diff(&w.2, &c.2) < 1e-3);
    }
    assert!(doomed.lock().unwrap().is_none());
}

/// Two ranks reuse or lose stored recurrent state.
pub fn ranks_lose_state() {
    let mut c = ik::Config::small();
    (c.stack.max_context, c.stack.layers) = (LOSE_CTX as u64, 4);
    (c.loop_start, c.loop_end, c.loop_passes) = (0, 0, 1);
    c.global.truncate(4);
    lose_state(&ik::stepper::<ik::Plain>(&c), &store_recipe());
}

/// Two ranks reuse or lose stored rings.
pub fn ranks_lose_rings() {
    let (c, rec) = (ring_config(LOSE_CTX as u64), ring_recipe());
    let g = ds41::stepper::<ds41::Moe>(&c);
    let ring = |i| tessera_lower::sliding_ring_with(&g, i, &rec.shape).is_some();
    assert!((0..g.kept.len() as u32).any(ring));
    lose_state(&g, &rec);
}

/// Owned staging reclaims unreachable fallback scratch at 32K rows.
pub fn owned_reclaim_32k() {
    use tessera_engine::{Memory, sizer};

    let mut cfg = ds41::Config::ds41_flash(1, 32_768);
    cfg.stack.layers = 2;
    cfg.stack.vocab = 256;
    cfg.stack.hidden = 2048;
    cfg.stack.heads = 32;
    cfg.stack.head_dim = 128;
    cfg.stack.ffn = 256;
    cfg.shared_ffn = 256;
    cfg.q_latent = 512;
    cfg.o_rank = 512;
    cfg.experts = 4;
    cfg.top_k = 2;
    cfg.hc_sinkhorn_iters = 1;
    cfg.compress_ratios = vec![0, 1];
    cfg.kv_sources = vec![1];
    cfg.index_sources = vec![1];
    cfg.index.candidate_source = None;
    cfg.engram = None;
    let graph = ds41::stepper::<ds41::Moe>(&cfg);
    let mut r_own = Recipe {
        kept: Engine::paged_layout(),
        kept_rows: Some(32_768),
        ..Recipe::default()
    };
    for k in [
        "kv:initial_rows=1024",
        "kv:ring_chunk=32768",
        "ranks:own_rows=64",
        "ranks:split_rows=0",
        "batch:rows=32768",
        "shard:own_unshard_elems=200000000",
    ] {
        r_own.shape.parse(k).unwrap();
    }
    let open_one = |r: &Recipe, memory| {
        let guard = sizer::sizing();
        let [[s0, _], [c0, _]] = loopback_links();
        let s_cfg = Settings {
            memory,
            ..host_settings()
        };
        let eng = Engine::open_ranked(
            graph.clone(),
            32_768,
            (r, &s_cfg),
            two_place(true),
            s0,
            Box::new(c0),
        )
        .unwrap();
        let probe = eng.probe();
        drop(eng);
        (guard.sized(), probe)
    };
    let (full, own_probe) = open_one(&r_own, Memory::Off);
    let staged = full.weights;
    let mut base_rec = r_own.clone();
    base_rec.shape.set("ranks:own_rows", 0).unwrap();
    let (base_full, base_probe) = open_one(&base_rec, Memory::Off);
    let skipped = base_full.weights;
    assert!(staged > skipped);
    // Measure direct 32K base vs owned compute scratch delta.
    let own_plan = own_probe
        .explain(&Recipe::default(), tessera_engine::Launch::Prefill(32_768))
        .unwrap();
    assert!(!std::ptr::eq(
        own_probe.graph_of(&own_plan),
        own_probe.graph()
    ));
    let base_plan = base_probe
        .explain(&Recipe::default(), tessera_engine::Launch::Prefill(32_768))
        .unwrap();
    let own_p = sizer::plan_parts(&own_plan.plan);
    let base_p = sizer::plan_parts(&base_plan.plan);
    let (own_sc, base_sc) = (own_p[5], base_p[5]);
    let saved = base_sc.saturating_sub(own_sc);
    assert!(
        saved >= (128 << 20),
        "expected >=128 MiB scratch reclaim, got {} MiB (base={} own={})",
        saved >> 20,
        base_sc >> 20,
        own_sc >> 20
    );
    // Budget 128 MiB below 32K base peak admits owned.
    let old_floor = staged + own_p[1] + own_p[4] + base_sc;
    let admit_cap = old_floor - (128 << 20);
    assert_eq!(open_one(&r_own, Memory::Bytes(admit_cap)).0.weights, staged);
    // Budget below owned 32K peak still fails closed.
    let reject_cap = staged + own_p[1] + own_p[4] + own_sc / 2;
    assert_eq!(
        open_one(&r_own, Memory::Bytes(reject_cap)).0.weights,
        skipped
    );
}

/// Raising `agreed_min` re-checks fallback plans and fails closed.
pub fn owned_agreed_reprobe() {
    use tessera_engine::{Launch, Memory, sizer};

    let mut cfg = ds41::Config::ds41_small();
    cfg.stack.layers = 1;
    cfg.stack.max_context = 1024;
    cfg.hc_sinkhorn_iters = 1;
    cfg.compress_ratios = vec![1];
    cfg.kv_sources = vec![0];
    cfg.index_sources = vec![0];
    cfg.index.candidate_source = None;
    let graph = ds41::stepper::<ds41::Moe>(&cfg);
    let weights = float_weights(&graph, 7);
    let n_weights = graph.weights.len() as u32;
    let make_recipe = |own_rows: usize, batch_rows: usize| {
        let mut r = Recipe::default();
        for k in [
            "kv:ring_chunk=1024".into(),
            format!("ranks:own_rows={own_rows}"),
            "ranks:split_rows=0".into(),
            format!("batch:rows={batch_rows}"),
            "shard:own_unshard_elems=16000000".into(),
        ] {
            r.shape.parse(&k).unwrap();
        }
        r
    };
    let count_rep = |e: &Engine| (0..n_weights).filter(|&i| e.share(i).is_none()).count();
    let r4 = make_recipe(4, 512);
    let r16 = make_recipe(16, 512);
    let r1024 = make_recipe(1024, 1024);
    // Compute exact 512-row owned peak directly (no binary search).
    let (own_lo, own_hi) = {
        let guard = sizer::sizing();
        let [[s0, _], [c0, _]] = loopback_links();
        let s_cfg = Settings {
            memory: Memory::Off,
            ..host_settings()
        };
        let eng = Engine::open_ranked(
            graph.clone(),
            1024,
            (&r4, &s_cfg),
            two_place(true),
            s0,
            Box::new(c0),
        )
        .unwrap();
        let p512 = sizer::plan_parts(
            &eng.probe()
                .explain(&Recipe::default(), Launch::Prefill(512))
                .unwrap()
                .plan,
        );
        drop(eng);
        let full = guard.sized();
        let peak =
            (full.weights + p512[1] + p512[4] + p512[5]).max(full.weights + p512[1] + full.largest);
        (peak.saturating_sub(128 << 10), peak + (512 << 10))
    };
    let run_pair = |r0: Recipe, m0: Memory, r1: Recipe, m1: Memory, run_fwd: bool| {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let (g0, g1) = (graph.clone(), graph.clone());
        let peer = std::thread::spawn(move || {
            let s = Settings {
                memory: m1,
                ..host_settings()
            };
            let w1 = run_fwd.then(|| float_weights(&g1, 7));
            let mut e = Engine::open_ranked(g1, 1024, (&r1, &s), two_place(true), s1, Box::new(c1))
                .unwrap();
            e.ready().unwrap();
            let rep = (0..n_weights).filter(|&i| e.share(i).is_none()).count();
            if let Some(w1) = &w1 {
                e.load(w1).unwrap();
                e.follow().unwrap();
            }
            rep
        });
        let s = Settings {
            memory: m0,
            ..host_settings()
        };
        let mut e0 =
            Engine::open_ranked(g0, 1024, (&r0, &s), two_place(true), s0, Box::new(c0)).unwrap();
        e0.ready().unwrap();
        let rep0 = count_rep(&e0);
        let (mut is_base8, mut is_own16) = (false, false);
        if run_fwd {
            e0.load(&weights).unwrap();
            let rows: Vec<_> = (0..4u32).map(|p| row(0, p + 1, p)).collect();
            assert!(!e0.last_logits(&rows).unwrap().0.is_empty());
            let probe = e0.probe();
            let p8 = probe
                .explain(&Recipe::default(), Launch::Prefill(8))
                .unwrap();
            let p16 = probe
                .explain(&Recipe::default(), Launch::Prefill(16))
                .unwrap();
            is_base8 = std::ptr::eq(probe.graph_of(&p8), probe.graph());
            is_own16 = !std::ptr::eq(probe.graph_of(&p16), probe.graph());
            e0.dismiss().unwrap();
        }
        let rep1 = peer.join().unwrap();
        (rep0, rep1, is_base8, is_own16)
    };
    let (off0, off1, _, _) = run_pair(
        r4.clone(),
        Memory::Bytes(own_lo),
        r4.clone(),
        Memory::Off,
        false,
    );
    assert_eq!(off0, off1);
    let (on0, on1, _, _) = run_pair(
        r4.clone(),
        Memory::Bytes(own_hi),
        r4.clone(),
        Memory::Off,
        false,
    );
    assert_eq!(on0, on1);
    assert!(on0 > off0, "homogeneous cap must admit owned attention");
    // Raising agreed_min to 1024 exposes 512-row base fallback.
    let (fail0, fail1, _, _) =
        run_pair(r4.clone(), Memory::Bytes(own_hi), r1024, Memory::Off, true);
    assert_eq!((fail0, fail1), (off0, off0), "raised min must fail closed");
    // Raising agreed_min to 16 fits and updates runtime threshold.
    let (ok0, ok1, base8, own16) =
        run_pair(r4.clone(), Memory::Bytes(own_hi), r16, Memory::Off, true);
    assert_eq!((ok0, ok1), (on0, on0), "fitting raised min must stage");
    assert!(
        base8 && own16,
        "agreed_min=16 must pick base@8 and owned@16"
    );
    // Peer voting min=0 declines owned attention cleanly.
    let r0 = make_recipe(0, 512);
    let (z0, z1, _, _) = run_pair(r4, Memory::Off, r0, Memory::Off, false);
    assert_eq!((z0, z1), (off0, off0), "agreed_min=0 must decline staging");
}
