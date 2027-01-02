//! End-to-end DFlash suffix bypass, tail-stitching, and TP lockstep harness.

mod dirac;

use super::ranks;
use crate::testing::{open_dflash, spec_events, toy_dflash_pair};
use tessera_engine::comm::{Sockets, Transport};
use tessera_engine::testing::{
    collect_ids, gen_ids, host_settings, open_ranked_target, open_target, req, two_place, zero_last,
};
use tessera_engine::{Engine, Recipe, Settings, Weight};
use tessera_graph::Graph;
use tessera_interp::Tensor;
use tessera_speculate::{CostModel, Drafter, SpecLen, Speculate};
use tessera_speculate_flash::BatchDFlash;
use tessera_testkit::{Noise, weights};

fn zero_weights(g: &Graph, seed: u64) -> Vec<Tensor> {
    let mut w = weights(g, &mut Noise(seed));
    zero_last(&mut w);
    w
}

fn open_tp_zero<C: Transport + 'static>(
    (tg, ts): (&Graph, u64),
    (dg, ds): (&Graph, u64),
    s: &Settings,
    (sums, ctl): (Box<dyn Transport>, C),
) -> (Engine, Drafter) {
    let [t_sum, d_sum] = Drafter::share_transport(sums);
    let p = || two_place(false);
    let tw: Vec<Weight> = zero_weights(tg, ts)
        .into_iter()
        .map(Weight::Floats)
        .collect();
    let dw: Vec<Weight> = zero_weights(dg, ds)
        .into_iter()
        .map(Weight::Floats)
        .collect();
    let te = open_ranked_target(tg.clone(), 64, s, p(), (t_sum, ctl), &tw);
    let r = (&Recipe::default(), s);
    let mut dr = Drafter::open_ranked(dg.clone(), 64, 4, 0, r, p(), d_sum, None).unwrap();
    dr.load(&dw).unwrap();
    (te, dr)
}

fn flat_policy(max_k: usize) -> SpecLen {
    SpecLen::fixed(max_k).with_cost(CostModel {
        base_ms: 40.0,
        per_row_ms: 0.5,
        draft_round_ms: 6.0,
        draft_each_ms: 0.0,
    })
}

fn metric_val(name: &str) -> u64 {
    tessera_engine::settings::metrics::text()
        .lines()
        .find_map(|l| l.strip_prefix(name)?.strip_prefix(' ')?.parse().ok())
        .unwrap_or(0)
}

/// Verifies Mode A bypass, Mode B tail-stitching, and TP=2 lockstep.
pub fn run_suffix_checks() {
    let settings = host_settings();
    let (t_graph, d_graph) = toy_dflash_pair(2, 64);
    let (tw, dw) = (zero_weights(&t_graph, 307), zero_weights(&d_graph, 311));
    // Prompt with repeated zero span matching target's deterministic output.
    let mut rep_prompt = vec![1u32, 2];
    rep_prompt.extend(std::iter::repeat_n(0u32, 18));
    let mut ref_t = open_target(&t_graph, &tw, 64, &settings);
    let want = gen_ids(&mut ref_t, req(&rep_prompt, 24));
    assert!(want.iter().all(|&t| t == 0));

    // Solo Mode A bypass skips DFlash GPU launches completely.
    let run_solo = |max_k: usize, bypass: usize| -> (Vec<u32>, u64, usize) {
        let mut te = open_target(&t_graph, &tw, 64, &settings);
        let mut dr = open_dflash(&d_graph, &dw, 64, &settings);
        let (evs, _) = spec_events(|e| {
            Speculate::new(&mut te, &mut dr)
                .unwrap()
                .with_spec_len(flat_policy(3))
                .with_knobs(|_, k| match k {
                    "suffix_max" => Some(max_k),
                    "suffix_bypass" => Some(bypass),
                    _ => None,
                })
                .generate(req(&rep_prompt, 24), e)
        });
        let peak_d = crate::testing::peak_drafted(&evs);
        (collect_ids(&evs), dr.launches(), peak_d)
    };
    let (d0, s0, b0) = (
        metric_val("tessera:spec_drafter_draft_tokens_total"),
        metric_val("tessera:spec_suffix_draft_tokens_total"),
        metric_val("tessera:spec_suffix_bypass_steps_total"),
    );
    let (got_off, launches_off, peak_off) = run_solo(0, 0);
    let d1 = metric_val("tessera:spec_drafter_draft_tokens_total");
    let (got_byp, launches_byp, peak_byp) = run_solo(12, 6);
    let (s2, b2) = (
        metric_val("tessera:spec_suffix_draft_tokens_total"),
        metric_val("tessera:spec_suffix_bypass_steps_total"),
    );
    let (got_st, launches_st, peak_st) = run_solo(12, 0);
    let (d3, s3) = (
        metric_val("tessera:spec_drafter_draft_tokens_total"),
        metric_val("tessera:spec_suffix_draft_tokens_total"),
    );
    assert_eq!(got_off, want);
    assert_eq!(got_byp, want);
    assert_eq!(got_st, want);
    assert!(launches_off >= 5 && peak_off <= 3);
    assert_eq!(launches_byp, 0, "Mode A must skip DFlash launches");
    assert!(peak_byp > 3, "Mode A bypass drafts > draft_k: {peak_byp}");
    assert!(launches_st >= 1 && launches_st < launches_off);
    assert!(peak_st > 3, "Mode B stitches past block_size: {peak_st}");
    assert!(d1 > d0, "suffix OFF must record drafter tokens");
    assert!(s2 > s0 && b2 > b0, "Mode A must record suffix bypass");
    assert!(
        d3 > d1 && s3 > s2,
        "Mode B must record both drafter & suffix"
    );

    // TP=2 BatchDFlash lockstep with mixed bypass + non-bypass slots.
    let short_prompt = [3u32, 5, 7, 9];
    let want_short = gen_ids(&mut ref_t, req(&short_prompt, 12));
    let open = |_, s: Sockets, c| {
        open_tp_zero(
            (&t_graph, 307),
            (&d_graph, 311),
            &settings,
            (Box::new(s) as _, c),
        )
    };
    let run_tp = |batched: bool| {
        let lead = |(te, dr): &mut (Engine, Drafter)| {
            if batched {
                let mut batch = BatchDFlash::new(te, dr)
                    .unwrap()
                    .with_spec_len(flat_policy(3));
                let reqs = vec![req(&rep_prompt, 24), req(&short_prompt, 12)];
                let evs = crate::testing::run_all(&mut batch, reqs);
                assert_eq!(
                    crate::testing::ids_of(&evs),
                    [want.clone(), want_short.clone()]
                );
                let peak0 = crate::testing::peak_drafted(&evs[0]);
                assert!(peak0 > 3, "TP BatchDFlash suffix peak={peak0}");
            } else {
                let (evs, _) = spec_events(|e| {
                    Speculate::new(te, dr)
                        .unwrap()
                        .with_spec_len(flat_policy(3))
                        .generate(req(&rep_prompt, 24), e)
                });
                assert_eq!(collect_ids(&evs), want);
                assert_eq!(dr.launches(), 0);
            }
            te.dismiss().unwrap();
        };
        let follow = |(te, dr): &mut (Engine, Drafter)| {
            if batched {
                let b = BatchDFlash::new(te, dr).unwrap();
                b.with_spec_len(flat_policy(3)).follow().unwrap();
            } else {
                Speculate::new(te, dr).unwrap().follow().unwrap();
            }
        };
        ranks(open, lead, follow);
    };
    let (bd0, bs0, bb0) = (
        metric_val("tessera:spec_drafter_steps_total"),
        metric_val("tessera:spec_suffix_steps_total"),
        metric_val("tessera:spec_suffix_bypass_steps_total"),
    );
    run_tp(true);
    assert!(metric_val("tessera:spec_drafter_steps_total") > bd0);
    assert!(metric_val("tessera:spec_suffix_steps_total") > bs0);
    assert!(metric_val("tessera:spec_suffix_bypass_steps_total") > bb0);
    run_tp(false);
    dirac::run_dirac_checks();
    run_skeleton_checks();
}

/// Tests skeleton SAM, identifier renaming, digit carry, and edit anchors.
fn run_skeleton_checks() {
    use tessera_speculate_core::suffix::{SuffixCfg, SuffixState};

    let flat = flat_policy(6);
    let cfg = SuffixCfg {
        min_len: 4,
        max_k: 64,
        bypass_min: 6,
        ..SuffixCfg::default()
    };
    // JSON/table rows with fresh per-row values match skeleton.
    let row = |id, name| [10, 11, 12, id, 13, 14, 12, name, 13, 15, 12, 16, 17, 18];
    let mut jh = [row(1001, 2001), row(1002, 2002)].concat();
    jh.extend_from_slice(&[10, 11, 12, 1003, 13, 14, 12, 2003]);
    let mut st = SuffixState::new(cfg, &jh);
    let out = st.peek_bypass(&jh, &[], &flat, 32).expect("json skeleton");
    assert_eq!(&out[..6], &[13, 15, 12, 16, 17, 18]);

    // Code identifier renaming `alpha -> beta` propagates through body.
    let blk = |id| {
        [
            1, 2, 3, id, 4, 5, 6, 7, 8, 9, 10, id, 11, 12, 13, id, 14, 9, 15,
        ]
    };
    let mut ch = blk(500).to_vec();
    ch.extend_from_slice(&blk(600)[..11]);
    let mut st_c = SuffixState::new(cfg, &ch);
    let r = st_c.peek_bypass(&ch, &[], &flat, 32).expect("rename body");
    assert_eq!(&r[..6], &[600, 11, 12, 13, 600, 14]);
    ch.push(600);
    let r2 = st_c.peek_bypass(&ch, &[], &flat, 32).expect("rename tip");
    assert_eq!(&r2[..6], &[11, 12, 13, 600, 14, 9]);

    // Raw IDs stay off without ProgVocab.
    let (d0, sep) = (50u32, 99u32);
    let h_raw = vec![100, sep, 110, sep, 120, sep];
    let mut st_r = SuffixState::new(cfg, &h_raw);
    assert!(st_r.peek_bypass(&h_raw, &[], &flat, 16).is_none());

    // Base-10 carry (`09->10`, `99->100`, mid-number, and `Δ²y`).
    let h_pad = vec![d0, d0 + 7, sep, d0, d0 + 8, sep, d0, d0 + 9, sep];
    let mut st_p = SuffixState::new(cfg, &h_pad);
    assert_eq!(
        &st_p.peek_bypass(&h_pad, &[], &flat, 16).expect("09->10")[..5],
        &[d0 + 1, d0, sep, d0 + 1, d0 + 1]
    );
    let mut h_grow = Vec::new();
    for n in 90u32..=99 {
        h_grow.extend_from_slice(&[d0 + n / 10, d0 + n % 10, sep]);
    }
    let mut st_g = SuffixState::new(cfg, &h_grow);
    assert_eq!(
        &st_g.peek_bypass(&h_grow, &[], &flat, 16).expect("99->100")[..4],
        &[d0 + 1, d0, d0, sep]
    );
    h_grow.push(d0 + 1);
    assert_eq!(
        &st_g.peek_bypass(&h_grow, &[], &flat, 16).expect("mid")[..4],
        &[d0, d0, sep, d0 + 1]
    );
    let h_q = vec![
        d0,
        d0 + 1,
        sep,
        d0,
        d0 + 4,
        sep,
        d0,
        d0 + 9,
        sep,
        d0 + 1,
        d0 + 6,
        sep,
    ];
    let mut st_q = SuffixState::new(cfg, &h_q);
    assert_eq!(
        &st_q.peek_bypass(&h_q, &[], &flat, 16).expect("d2y carry")[..6],
        &[d0 + 2, d0 + 5, sep, d0 + 3, d0 + 6, sep]
    );

    // Edit-copy anchor jumps 220 tokens ahead past cooldown.
    let prompt: Vec<u32> = (1000..1600u32).collect();
    let mut eh = prompt.clone();
    eh.extend(1000..1012u32);
    let mut st_e = SuffixState::new(cfg, &eh);
    let b0 = st_e.peek_bypass(&eh, &[], &flat, 64).expect("hot copy");
    st_e.set_direct(b0.len());
    st_e.observe(b0.len(), b0.len());
    eh.extend_from_slice(&b0);
    let b1 = st_e.peek_bypass(&eh, &[], &flat, 64).expect("miss");
    st_e.set_direct(b1.len());
    st_e.observe(b1.len(), 0);
    eh.extend([9001, 9002, 9003, 9004]);
    eh.extend(1240..1246u32);
    assert_eq!(
        &st_e.peek_bypass(&eh, &[], &flat, 64).expect("reanchor")[..4],
        &[1246, 1247, 1248, 1249]
    );

    // Prose stays idle and memory stays strictly under 16 MB.
    let prose: Vec<u32> = (10_000..30_000u32).collect();
    let mut st_pr = SuffixState::new(cfg, &prose);
    assert!(st_pr.peek_bypass(&prose, &[], &flat, 64).is_none());
    assert!(st_pr.table_len() > 0 && st_pr.table_len() <= 2 * prose.len());
    assert!(st_pr.memory_bytes() < 16 * 1024 * 1024);
}
