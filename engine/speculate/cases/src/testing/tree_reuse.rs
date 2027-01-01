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
    let mut c = ds41::Config::ds41_small();
    (c.stack.max_seqs, c.stack.max_context, c.sliding_window) = (2, RING_CTX as u64, 64);
    (c.stack.hidden, c.stack.ffn, c.shared_ffn) = (64, 64, 64);
    (c.experts, c.stack.heads, c.stack.head_dim) = (4, 4, 16);
    (c.rope, c.q_latent, c.o_groups, c.o_rank) = (4, 8, 2, 8);
    let st = &c.stack;
    // DS4.1 taps read layer inputs, so layer 4 has none.
    let spec = target_spec(st.vocab, st.hidden, st.layers - 1, false);
    let mut d = dflash::Config::toy(&spec, 4, 0, 2, RING_CTX as u64);
    d.sliding_window = Some(16);
    c.stack.taps = d.tap_layers();
    (ds41::stepper::<ds41::Moe>(&c), dflash::stepper::<Norm>(&d))
}

fn ring_recipe() -> Recipe {
    let mut rec = Recipe {
        kept: Engine::paged_layout(),
        ..Recipe::default()
    };
    for (k, v) in [("kv:ring_chunk", 24_576), ("kv:ring_slack", 64)] {
        rec.shape.set(k, v).unwrap();
    }
    rec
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

/// Stored rings restore exactly and refuse earlier rewinds.
pub fn ring_store_restore() {
    let ((tg, dg), rec, s) = (ring_graphs(), ring_recipe(), host_settings());
    let (tw, dw) = (weights(&tg, &mut Noise(7)), weights(&dg, &mut Noise(11)));
    let dir = Scratch::new("dflash-ring-store");
    let run = |kv: bool, asks: &[(&[u32], usize)]| {
        let mut te = open_engine(&tg, &tw, RING_CTX, &rec, &s);
        if kv {
            attach_ssd(&mut te, &dir);
        }
        let mut dr = open_dflash(&dg, &dw, RING_CTX, &s);
        ring_answers(&mut ring_batch(&mut te, &mut dr), asks)
    };
    let (long, short) = (ring_prompt(256, 5), ring_prompt(193, 7));
    let fork = [&short[..130], &[61, 62, 63]].concat();
    // An answer of 80 outlasts the 64 spare ring rows.
    let (cold, warm) = (run(true, &[(&long, 80)]), run(true, &[(&long, 80)]));
    run(true, &[(&short, 1)]);
    let forked = run(true, &[(&short, 1), (&fork, 8)]);
    let plain = run(false, &[(&fork, 8)]);
    let kept = [&cold[0], &warm[0], &forked[0], &forked[1]].map(|a| a.0);
    assert_eq!(kept, [0, 192, 192, 0]);
    assert!(cold[0].1.1.len() == 80 && same(&warm[0].1, &cold[0].1));
    assert!(same(&forked[1].1, &plain[0].1));
}

/// Each of 2 TP ranks restores its own stored rings.
pub fn ring_store_ranks() {
    let ((tg, dg), rec, s) = (ring_graphs(), ring_recipe(), host_settings());
    let dir = Scratch::new("dflash-ring-ranks");
    let open = |rank: u32, sums: Sockets, ctl: Sockets| {
        let [ts, ds] = Drafter::share_transport(Box::new(sums));
        let (at, place) = ((&rec, &s), two_place(true));
        let mut te =
            Engine::open_ranked(tg.clone(), RING_CTX, at, place, ts, Box::new(ctl)).unwrap();
        te.load(&float_weights(&tg, 7)).unwrap();
        attach_ssd(&mut te, &dir.join(format!("r{rank}")));
        let (d_rec, place) = (Recipe::default(), two_place(false));
        let at = (&d_rec, &s);
        let mut dr = Drafter::open_ranked(dg.clone(), RING_CTX, 4, 0, at, place, ds, None).unwrap();
        dr.load(&float_weights(&dg, 11)).unwrap();
        (te, dr)
    };
    let asked = ring_prompt(256, 5);
    let run = || {
        let lead = |(te, dr): &mut (Engine, Drafter)| {
            let got = ring_answers(&mut ring_batch(te, dr), &[(&asked, 8)]).remove(0);
            te.dismiss().unwrap();
            got
        };
        ranks(open, lead, |(te, dr)| ring_batch(te, dr).follow().unwrap()).0
    };
    let (cold, warm) = (run(), run());
    assert_eq!((cold.0, warm.0), (0, 192));
    assert!(same(&warm.1, &cold.1));
}
