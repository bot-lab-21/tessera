//! Prefix and KV store reuse on stateful targets.

use super::tree::{bailing_parts, knob};
use crate::testing::{
    kept_count, open_dflash, open_drafter, ranks, run_each, spec_events, target_spec,
};
use std::iter::zip;
use std::path::Path;
use tessera_engine::comm::Sockets;
use tessera_engine::kv::KvConfig;
use tessera_engine::testing::{
    collect_ids, float_weights, gen_events, host_settings, open_engine, req, two_place,
};
use tessera_engine::{Engine, Event, Recipe, Request, SpecStats};
use tessera_engine_cases::testing::ranks_state::{ring_config, ring_recipe};
use tessera_engine_cases::testing::tp_host_kv::{Doomed, lose_store};
use tessera_graph::Graph;
use tessera_lower::{Pins, form::F32_FORM};
use tessera_models::{dflash, ds41};
use tessera_speculate::{Drafter, Speculate};
use tessera_speculate_flash::BatchDFlash;
use tessera_testkit::{Noise, Scratch, weights};
use tessera_trace::Norm;

type Answer = (Vec<u32>, Vec<f32>);

/// Ids and logprobs of one answer.
fn answer(evs: &[Event]) -> Answer {
    let lps = evs.iter().filter_map(|e| match e {
        Event::Logprob(l) => Some(l.logprob),
        _ => None,
    });
    (collect_ids(evs), lps.collect())
}

/// Same ids, and logprobs within `1e-3`.
fn same(a: &Answer, b: &Answer) -> bool {
    let near = zip(&a.1, &b.1).all(|(x, y)| (x - y).abs() <= 1e-3);
    a.0 == b.0 && a.1.len() == b.1.len() && near
}

/// Reuse after a turn that ends in tree rounds.
pub fn bailing_tree_reuse() {
    let ctx = 48;
    let ((tg, tw), _, mk_d) = bailing_parts(ctx);
    let (dg, dw) = mk_d(4, true);
    let (s, pins) = (host_settings(), Pins::all(F32_FORM));
    let rec = Recipe {
        pins,
        ..Recipe::default()
    };
    let open = || open_engine(&tg, &tw, ctx, &rec, &s);
    let ask = |q: &[u32]| Request {
        logprobs: Some(1),
        ..req(q, 10)
    };
    let fresh = |q: &[u32]| answer(&gen_events(&mut open(), ask(q)));
    let p1 = [3u32, 9, 4, 11, 2, 7];
    let stop = fresh(&p1).0[4];
    // Turn one stops on a token, or the client leaves.
    for leave in [false, true] {
        let (mut t, mut d) = (open(), open_drafter(&dg, &dw, ctx, 4, 0, &s));
        d.set_causal(true);
        let sp = Speculate::new(&mut t, &mut d).unwrap();
        let mut sp = sp.with_knobs(knob(16, false, 0));
        assert!(sp.reuse());
        let mut r1 = ask(&p1);
        if !leave {
            r1.stop = vec![stop];
        }
        let (win, mut p2) = (SpecStats::metrics_window(), p1.to_vec());
        let mut emit = |e: Event| {
            if let Event::Token(id) = e {
                p2.push(id);
            }
            !leave || p2.len() < p1.len() + 4
        };
        sp.generate(r1, &mut emit).unwrap();
        assert!(win.finish()["tessera:spec_tree_nodes_total"] > 0);
        p2.extend([5, 12]);
        let (e2, _) = spec_events(|e| sp.generate(ask(&p2), e));
        let (got, want, kept) = (answer(&e2), fresh(&p2), kept_count(&e2));
        assert!(
            kept > 0 && same(&got, &want),
            "leave {leave}, kept {kept}: {got:?} vs {want:?}"
        );
    }
}

const RING_CTX: usize = 512;

/// DS4.1 target with 64-row rings and a windowed drafter.
fn ring_graphs() -> (Graph, Graph) {
    let mut c = ring_config(RING_CTX as u64);
    let st = &c.stack;
    // DS4.1 taps read layer inputs, so layer 4 has none.
    let spec = target_spec(st.vocab, st.hidden, st.layers - 1, false);
    let mut d = dflash::Config::toy(&spec, 4, 0, 2, RING_CTX as u64);
    d.sliding_window = Some(16);
    c.stack.taps = d.tap_layers();
    (ds41::stepper::<ds41::Moe>(&c), dflash::stepper::<Norm>(&d))
}

/// Attaches an SSD store in `dir` that outlives the engine.
fn attach_ssd(te: &mut Engine, dir: &Path) {
    let spec = format!("ssd:{},size=64M,persist=on,keep=all", dir.display());
    te.set_kv_store(&KvConfig::parse(&spec).unwrap()).unwrap();
}

fn ring_prompt(n: u32, by: u32) -> Vec<u32> {
    (0..n).map(|i| (i * by) % 50 + 1).collect()
}

/// A reusing batch whose 64-row chunks let prefill skip layers.
fn ring_batch<'a>(te: &'a mut Engine, dr: &'a mut Drafter) -> BatchDFlash<'a> {
    let mut b = BatchDFlash::new(te, dr).unwrap().with_prefill_chunk(64);
    b.reuse();
    b
}

/// Kept rows and the answer of each ask.
fn ring_answers(b: &mut BatchDFlash<'_>, asks: &[(&[u32], usize)]) -> Vec<(usize, Answer)> {
    let scored = asks.iter().map(|&(p, n)| Request {
        logprobs: Some(0),
        ..req(p, n)
    });
    let got = run_each(b, scored.collect());
    got.iter().map(|ev| (kept_count(ev), answer(ev))).collect()
}

/// Asks a new engine with its store in `dir`.
fn ring_run(dir: Option<&Path>, asks: &[(&[u32], usize)]) -> Vec<(usize, Answer)> {
    let ((tg, dg), rec, s) = (ring_graphs(), ring_recipe(), host_settings());
    let (tw, dw) = (weights(&tg, &mut Noise(7)), weights(&dg, &mut Noise(11)));
    let mut te = open_engine(&tg, &tw, RING_CTX, &rec, &s);
    if let Some(dir) = dir {
        attach_ssd(&mut te, dir);
    }
    let mut dr = open_dflash(&dg, &dw, RING_CTX, &s);
    ring_answers(&mut ring_batch(&mut te, &mut dr), asks)
}

/// Stored rings restore exactly.
pub fn ring_store_restore() {
    let (long, dir) = (ring_prompt(193, 5), Scratch::new("dflash-ring-store"));
    let [cold, warm] = [(); 2].map(|()| ring_run(Some(&dir), &[(&long, 16)]).remove(0));
    assert_eq!((cold.0, warm.0, cold.1.1.len()), (0, 192, 16));
    assert!(same(&warm.1, &cold.1));
}

/// Stored rings refuse earlier rewinds.
pub fn ring_store_fork() {
    let (short, dir) = (ring_prompt(193, 7), Scratch::new("dflash-ring-fork"));
    let fork = [&short[..130], &[61, 62, 63]].concat();
    ring_run(Some(&dir), &[(&short, 1)]);
    let got = ring_run(Some(&dir), &[(&short, 1), (&fork, 4)]);
    let plain = ring_run(None, &[(&fork, 4)]);
    assert_eq!((got[0].0, got[1].0, plain[0].0), (192, 0, 0));
    assert!(same(&got[1].1, &plain[0].1));
}

/// Two TP ranks reuse or lose their stored rings.
pub fn ring_store_ranks() {
    let ((tg, dg), rec, s) = (ring_graphs(), ring_recipe(), host_settings());
    let (dir, doomed) = (Scratch::new("dflash-ring-ranks"), Doomed::default());
    let run = |asks: &[&[u32]]| {
        let open = |rank: u32, sums: Sockets, ctl: Sockets| {
            let [ts, ds] = Drafter::share_transport(Box::new(sums));
            let (at, place, ctl) = ((&rec, &s), two_place(true), Box::new(ctl));
            let mut te = Engine::open_ranked(tg.clone(), RING_CTX, at, place, ts, ctl).unwrap();
            te.load(&float_weights(&tg, 7)).unwrap();
            attach_ssd(&mut te, &dir.join(format!("r{rank}")));
            lose_store(
                &mut te,
                if rank == 0 {
                    doomed.clone()
                } else {
                    Doomed::default()
                },
            );
            let (d_rec, place) = (Recipe::default(), two_place(false));
            let at = (&d_rec, &s);
            let mut dr =
                Drafter::open_ranked(dg.clone(), RING_CTX, 4, 0, at, place, ds, None).unwrap();
            dr.load(&float_weights(&dg, 11)).unwrap();
            (te, dr)
        };
        let lead = |(te, dr): &mut (Engine, Drafter)| {
            let mut b = ring_batch(te, dr);
            let ask = |(i, &p): (usize, &&[u32])| {
                // Rank 0 loses its store during the fourth ask.
                *doomed.lock().unwrap() = (i == 3).then(|| dir.join("r0"));
                ring_answers(&mut b, &[(p, 4)]).remove(0)
            };
            let got: Vec<_> = asks.iter().enumerate().map(ask).collect();
            drop(b);
            te.dismiss().unwrap();
            got
        };
        ranks(open, lead, |(te, dr)| ring_batch(te, dr).follow().unwrap()).0
    };
    let [x, y] = [5, 7].map(|by| ring_prompt(193, by));
    let cold = run(&[&x, &y]);
    let warm = run(&[&x[..65], &x, &y[..65], &y]);
    assert_eq!(
        [&cold[0], &cold[1], &warm[0], &warm[2]].map(|a| a.0),
        [0; 4]
    );
    assert_eq!((warm[1].0, warm[3].0 == 192), (192, false));
    assert!(same(&warm[1].1, &cold[0].1) && same(&warm[3].1, &cold[1].1));
    assert!(doomed.lock().unwrap().is_none());
}
