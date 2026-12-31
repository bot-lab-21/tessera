//! Exact 0-TV Dirac suffix verification and high-M scaling tests.

use crate::testing::helpers::{assert_chi2, prob};
use crate::testing::{open_dflash, spec_events};
use tessera_engine::Sampling;
use tessera_engine::comm::{Reader, Writer};
use tessera_engine::testing::{collect_ids, gen_ids, host_settings, open_target, req};
use tessera_engine_hooks::sample::{Sampler, Target, Weights, accept};
use tessera_speculate::{CostModel, SpecLen, Speculate};
use tessera_speculate_core::suffix::{ProgVocab, SuffixCfg, SuffixState};
use tessera_testkit::{Noise, weights};

/// Runs exact 0-TV Dirac, high-M scaling, and end-to-end suffix checks.
pub(super) fn run_dirac_checks() {
    check_dirac_analytical();
    for &(temp, seed) in &[(0.6f32, 6101u64), (1.0f32, 6202u64)] {
        check_single_dirac(temp, seed);
    }
    for &(temp, m, seed) in &[
        (0.6f32, 16usize, 7101u64),
        (1.0, 16, 7202),
        (0.6, 64, 8101),
        (1.0, 64, 8202),
    ] {
        check_multi_dirac(temp, m, seed);
    }
    check_legacy_parity();
    check_high_m_scaling();
    check_high_m_e2e();
    check_sam_template();
    check_suffix_prog();
}

fn check_dirac_analytical() {
    let logits = [2.2f32, 1.7, 1.2, 0.7, 0.1, -0.5, -1.2, -2.0];
    let configs = [
        ("T0.6_full", 0.6f32, 1.0f32, 0usize, 0.0f32),
        ("T1.0_full", 1.0, 1.0, 0, 0.0),
        ("T0.6_filt", 0.6, 0.92, 6, 0.02),
        ("T1.0_filt", 1.0, 0.92, 6, 0.02),
    ];
    for (name, temp, top_p, top_k, min_p) in configs {
        let cfg = Sampling {
            temperature: temp,
            top_p,
            top_k,
            min_p,
            seed: Some(11),
            ..Sampling::default()
        };
        let p = Sampler::new(cfg).weights(&mut logits.clone(), None, &[]);
        // Check every vocab token plus out-of-support zero-prob token 99.
        for c in (0..logits.len() as u32).chain([99u32]) {
            let pc = prob(&p, c);
            let drawn = p.drawn(c, 0.25);
            let held_prob = drawn.held as f64 / drawn.total as f64;
            assert!(
                (held_prob - pc).abs() < 1e-15,
                "{name} c={c}: held_prob mismatch"
            );
            assert!(
                (f64::from(p.share(c)) - pc).abs() < 1e-6,
                "{name} c={c}: share mismatch"
            );
            let p_reject = (1.0 - pc).max(0.0);
            let mut tv = 0.0f64;
            let mut cdf = 0.0f64;
            for id in 0..logits.len() as u32 {
                let pi = prob(&p, id);
                let r_x = if id == c || p_reject == 0.0 {
                    0.0
                } else {
                    let rx = pi / p_reject;
                    if rx > 1e-5 {
                        let mid = (cdf + 0.5 * rx) as f32;
                        assert_eq!(p.drawn(c, mid).id, id, "{name} c={c} id={id}: redraw");
                    }
                    cdf += rx;
                    rx
                };
                let p_emit = if id == c { pc } else { p_reject * r_x };
                let diff = (p_emit - pi).abs();
                assert!(diff < 1e-12, "{name} c={c} id={id}: diff={diff}");
                tv += 0.5 * diff;
            }
            assert!(tv < 1e-12, "{name} c={c}: tv={tv}");
            if pc == 0.0 {
                assert!(!p.holds(c, 0.0));
            }
        }
    }
    // Edge case `p_target(c) == 1.0` accepts with probability one.
    let one = Weights::one(3);
    assert!(one.holds(3, 0.0));
    assert!(one.holds(3, 1.0 - 1e-7));
    assert!(!one.holds(2, 0.0));
    assert_eq!(prob(&one, 3), 1.0);
    assert_eq!(prob(&one, 2), 0.0);
    assert_eq!(
        accept(
            &[3],
            Target::Drawn(&[one.clone(), one.clone()], &[0.999_999, 0.5])
        ),
        (1, 3)
    );
    assert_eq!(
        accept(&[2], Target::Drawn(&[one.clone(), one], &[0.0, 0.5])),
        (0, 3)
    );
}

fn markov_weights(temp: f32) -> Vec<Weights> {
    let base = [2.1f32, 1.5, 1.0, 0.5, 0.0, -0.5, -1.1, -1.8];
    let sampler = Sampler::new(Sampling {
        temperature: temp,
        seed: Some(1),
        ..Sampling::default()
    });
    (0..8usize)
        .map(|prev| {
            let mut row = [0.0f32; 8];
            for (j, slot) in row.iter_mut().enumerate() {
                *slot = base[(j + 8 - (prev % 4)) % 8];
            }
            sampler.weights(&mut row, None, &[])
        })
        .collect()
}

fn check_single_dirac(temp: f32, seed: u64) {
    let logits = [2.0f32, 1.5, 1.1, 0.6, 0.1, -0.4, -1.0, -1.8];
    let cfg = Sampling {
        temperature: temp,
        seed: Some(seed),
        ..Sampling::default()
    };
    let p = Sampler::new(cfg).weights(&mut logits.clone(), None, &[]);
    let rows = [p.clone(), p.clone()];
    let n = 100_000usize;
    for &(label, draft) in &[("top", 0u32), ("low", 7u32), ("zero", 99u32)] {
        let mut rng_d = Sampler::new(cfg);
        let mut rng_h = Sampler::new(Sampling {
            seed: Some(seed ^ 0x99),
            ..cfg
        });
        let (mut c_drawn, mut c_held, mut c_gumbel) =
            (vec![0usize; 8], vec![0usize; 8], vec![0usize; 8]);
        for i in 0..n as u64 {
            let u0 = rng_d.unit();
            let u1 = rng_d.unit();
            let (ad, bd) = accept(&[draft], Target::Drawn(&rows, &[u0, u1]));
            c_drawn[(if ad == 1 { draft } else { bd }) as usize] += 1;

            let h0 = rng_h.unit();
            let h1 = rng_h.unit();
            let drawn = [p.drawn(draft, h1), p.drawn(0, h1)];
            let (ah, bh) = accept(&[draft], Target::Held(&drawn, &[h0, h1]));
            c_held[(if ah == 1 { draft } else { bh }) as usize] += 1;

            let (ag, bg) = accept(&[draft], Target::Gumbel(&rows, seed, i));
            let emit_g = if ag == 1 { draft } else { bg };
            assert_eq!(emit_g, p.draw_gumbel(seed, i));
            c_gumbel[emit_g as usize] += 1;
        }
        assert_chi2(&format!("drawn_T{temp}_{label}"), &c_drawn, n, &p);
        assert_chi2(&format!("held_T{temp}_{label}"), &c_held, n, &p);
        assert_chi2(&format!("gumbel_T{temp}_{label}"), &c_gumbel, n, &p);
    }
}

fn check_multi_dirac(temp: f32, m: usize, seed: u64) {
    let trans = markov_weights(temp);
    let n_tokens = 100_000usize;
    let mut rng_d = Sampler::new(Sampling {
        temperature: temp,
        seed: Some(seed),
        ..Sampling::default()
    });
    let mut rng_h = Sampler::new(Sampling {
        temperature: temp,
        seed: Some(seed ^ 0x55aa),
        ..Sampling::default()
    });
    let mut counts_d = [[0usize; 8]; 4];
    let mut totals_d = [0usize; 4];
    let mut counts_h = [[0usize; 8]; 4];
    let mut totals_h = [0usize; 4];
    let (mut prev_d, mut prev_h, mut prev_g) = (0u32, 0u32, 0u32);
    let (mut made_d, mut made_h, mut pos_g) = (0usize, 0usize, 0u64);

    // Deterministic high-M suffix proposal chain verified via Dirac rules.
    let propose = |anchor: u32| -> Vec<u32> {
        let mut out = Vec::with_capacity(m);
        let mut cur = anchor;
        for _ in 0..m {
            let next = (cur + 1) % 4;
            out.push(next);
            cur = next;
        }
        out
    };

    while made_d < n_tokens {
        let drafts = propose(prev_d);
        let mut rows = Vec::with_capacity(m + 1);
        let mut cur = prev_d;
        for &d in &drafts {
            rows.push(trans[cur as usize].clone());
            cur = d;
        }
        rows.push(trans[cur as usize].clone());
        let units: Vec<f32> = (0..=m).map(|_| rng_d.unit()).collect();
        let (acc, bonus) = accept(&drafts, Target::Drawn(&rows, &units));
        for tok in drafts[..acc].iter().copied().chain([bonus]) {
            let st = (prev_d % 4) as usize;
            counts_d[st][tok as usize] += 1;
            totals_d[st] += 1;
            prev_d = tok;
            made_d += 1;
            if made_d >= n_tokens {
                break;
            }
        }
    }

    while made_h < n_tokens {
        let drafts = propose(prev_h);
        let units: Vec<f32> = (0..=m).map(|_| rng_h.unit()).collect();
        let mut drawn = Vec::with_capacity(m + 1);
        let mut cur = prev_h;
        for &d in &drafts {
            drawn.push(trans[cur as usize].drawn(d, units[m]));
            cur = d;
        }
        drawn.push(trans[cur as usize].drawn(u32::MAX, units[m]));
        let (acc, bonus) = accept(&drafts, Target::Held(&drawn, &units));
        for tok in drafts[..acc].iter().copied().chain([bonus]) {
            let st = (prev_h % 4) as usize;
            counts_h[st][tok as usize] += 1;
            totals_h[st] += 1;
            prev_h = tok;
            made_h += 1;
            if made_h >= n_tokens {
                break;
            }
        }
    }

    // Exact multi-step trajectory identity under Target::Gumbel.
    while (pos_g as usize) < 4_000 {
        let drafts = propose(prev_g);
        let mut rows = Vec::with_capacity(m + 1);
        let mut cur = prev_g;
        for &d in &drafts {
            rows.push(trans[cur as usize].clone());
            cur = d;
        }
        rows.push(trans[cur as usize].clone());
        let (acc, bonus) = accept(&drafts, Target::Gumbel(&rows, seed, pos_g));
        for tok in drafts[..acc].iter().copied().chain([bonus]) {
            let want = trans[prev_g as usize].draw_gumbel(seed, pos_g);
            assert_eq!(tok, want, "gumbel M={m} T={temp} pos={pos_g}");
            prev_g = tok;
            pos_g += 1;
        }
    }

    for st in 0..4 {
        assert!(totals_d[st] > 5_000 && totals_h[st] > 5_000);
        assert_chi2(
            &format!("multi_drawn_T{temp}_M{m}_s{st}"),
            &counts_d[st],
            totals_d[st],
            &trans[st],
        );
        assert_chi2(
            &format!("multi_held_T{temp}_M{m}_s{st}"),
            &counts_h[st],
            totals_h[st],
            &trans[st],
        );
    }
}

fn check_legacy_parity() {
    let spec = super::flat_policy(6);
    // Needle-tie: older 24-token match vs newer 18-token match.
    let shared: Vec<u32> = (100..118).collect();
    let mut prompt = Vec::new();
    prompt.extend(500..506u32);
    prompt.extend_from_slice(&shared);
    prompt.extend(901..921u32);
    prompt.extend(600..606u32);
    prompt.extend_from_slice(&shared);
    prompt.extend(801..821u32);
    let mut hist = prompt.clone();
    hist.extend(500..506u32);
    hist.extend_from_slice(&shared);

    // Default max_k=15 uses MAX_NEEDLE=16 and picks newer slot.
    let mut st = SuffixState::new(SuffixCfg::default(), &hist);
    assert_eq!(st.state_snapshot(), (3, 0.85, 0, 0));
    let r1 = st.peek_bypass(&hist, &[], &spec, 15).unwrap();
    assert_eq!(r1, vec![801, 802, 803, 804, 805, 806]);
    // High-M mode extends window to 32 and picks older slot.
    let cfg64 = SuffixCfg {
        min_len: 4,
        max_k: 64,
        bypass_min: 6,
        ..SuffixCfg::default()
    };
    let mut st64 = SuffixState::new(cfg64, &hist);
    let r1_hi = st64.peek_bypass(&hist, &[], &spec, 64).unwrap();
    assert_eq!(r1_hi, vec![901, 902, 903, 904, 905, 906]);

    // Golden d9abd0323 sequence for k_cap, acc_ema, and proposals.
    st.set_direct(r1.len());
    assert_eq!(st.observe(r1.len(), r1.len()), (0, 0));
    let ema1 = 0.75f32 * 0.85 + 0.25 * 1.0;
    assert_eq!(st.state_snapshot(), (10, ema1, 1, 0));

    let r2 = st.peek_bypass(&hist, &[], &spec, 15).unwrap();
    assert_eq!(r2.len(), 10);
    assert_eq!(&r2[..4], &[801, 802, 803, 804]);
    st.set_direct(r2.len());
    assert_eq!(st.observe(r2.len(), r2.len()), (0, 0));
    let ema2 = 0.75f32 * ema1 + 0.25 * 1.0;
    assert_eq!(st.state_snapshot(), (14, ema2, 2, 0));

    let r3 = st.peek_bypass(&hist, &[], &spec, 15).unwrap();
    assert_eq!(r3.len(), 14);
    st.set_direct(r3.len());
    assert_eq!(st.observe(r3.len(), r3.len()), (0, 0));
    let ema3 = 0.75f32 * ema2 + 0.25 * 1.0;
    assert_eq!(st.state_snapshot(), (15, ema3, 3, 0));

    // Partial hit 3/15 uses legacy rate 0.2 and alpha 0.25.
    let r4 = st.peek_bypass(&hist, &[], &spec, 15).unwrap();
    assert_eq!(r4.len(), 15);
    st.set_direct(r4.len());
    assert_eq!(st.observe(15, 3), (0, 0));
    let ema4 = 0.75f32 * ema3 + 0.25 * (3.0 / 15.0);
    assert_eq!(st.state_snapshot(), (15, ema4, 4, 0));

    // Lowered ema4 caps budget_extra at 11 instead of 15.
    let r5 = st.peek_bypass(&hist, &[], &spec, 15).unwrap();
    assert_eq!(r5.len(), 11);
    st.set_direct(r5.len());
    assert_eq!(st.observe(r5.len(), 0), (0, 0));
    let ema6 = 0.75f32 * ema4;
    assert_eq!(st.state_snapshot(), (3, ema6, 0, 1));

    // Cooldown suppresses Mode B stitch and decrements to zero.
    let mut drafts = vec![801, 802];
    assert!(!st.stitch((&hist, &[]), &mut drafts, (&spec, None, 15)));
    assert_eq!(drafts, vec![801, 802]);
    assert_eq!(st.state_snapshot(), (3, ema6, 0, 0));
}

fn check_high_m_scaling() {
    // Cached verify curve is monotonic across 1..=161 and roundtrips cleanly.
    let spec = super::flat_policy(6);
    let mut w = Writer::default();
    spec.encode(&mut w);
    let mut r = Reader(&w.0);
    let dec = SpecLen::decode(&mut r).expect("decode spec_len");
    assert_eq!(dec, spec);
    let mut prev_ms = spec.verify_ms(1);
    for rows in 2..=161 {
        let cur = spec.verify_ms(rows);
        assert!(cur >= prev_ms - 1e-12, "non-monotonic at rows={rows}");
        assert!((cur - dec.verify_ms(rows)).abs() < 1e-12);
        prev_ms = cur;
    }

    // Verbatim copy ramps into 64..160 in <= 6 rounds.
    let prompt: Vec<u32> = (10..500).collect();
    for &(max_k, want_peak) in &[(64usize, 63usize), (128, 127), (160, 159)] {
        let cfg = SuffixCfg {
            min_len: 4,
            max_k,
            bypass_min: 6,
            ..SuffixCfg::default()
        };
        let mut hist = prompt.clone();
        hist.extend_from_slice(&prompt[..10]);
        let mut st = SuffixState::new(cfg, &hist);
        let mut peak = 0usize;
        for round in 0..6 {
            let drafts = st
                .peek_bypass(&hist, &[], &spec, max_k)
                .expect("verbatim bypass");
            if round == 0 {
                assert!(
                    drafts.len() <= SuffixCfg::DEFAULT_MAX,
                    "cold probe must stay <= 15: got {}",
                    drafts.len()
                );
            }
            peak = peak.max(drafts.len());
            st.set_direct(drafts.len());
            assert_eq!(st.observe(drafts.len(), drafts.len()), (0, 0));
            hist.extend_from_slice(&drafts);
        }
        assert!(
            peak >= want_peak,
            "max_k={max_k}: peak={peak} < want={want_peak}"
        );
    }

    // Short match (len=6 < 8) at streak=1 stays capped at <= 32.
    let cfg160 = SuffixCfg {
        min_len: 4,
        max_k: 160,
        bypass_min: 6,
        ..SuffixCfg::default()
    };
    let mut h_short: Vec<u32> = (10..400).collect();
    h_short.extend_from_slice(&[9999, 10, 11, 12, 13, 14, 15]);
    let mut st_short = SuffixState::new(cfg160, &h_short);
    let r0 = st_short.peek_bypass(&h_short, &[], &spec, 160).unwrap();
    assert!(r0.len() <= SuffixCfg::DEFAULT_MAX);
    st_short.set_direct(r0.len());
    st_short.observe(r0.len(), r0.len());
    // Break followed by six matching tokens at streak one.
    h_short.extend_from_slice(&[8888, 100, 101, 102, 103, 104, 105]);
    let r1 = st_short.peek_bypass(&h_short, &[], &spec, 160).unwrap();
    assert!(r1.len() <= 32, "short streak=1 cap violated: {}", r1.len());

    // Steep MoE curve blocks suffix drafts at max_k=160.
    let steep = SpecLen::fixed(6).with_cost(CostModel {
        base_ms: 10.0,
        per_row_ms: 25.0,
        draft_round_ms: 6.0,
        draft_each_ms: 0.0,
    });
    assert!(st_short.peek_bypass(&h_short, &[], &steep, 160).is_none());
    let mut drafts = vec![106, 107, 108, 109];
    assert!(!st_short.stitch((&h_short, &[]), &mut drafts, (&steep, None, 160)));

    // Partial hit (16/96) adapts cap downward instead of blindly growing.
    let mut h_part: Vec<u32> = (10..500).collect();
    h_part.extend_from_within(..10);
    let mut st_part = SuffixState::new(cfg160, &h_part);
    for _ in 0..4 {
        let d = st_part.peek_bypass(&h_part, &[], &spec, 160).unwrap();
        st_part.set_direct(d.len());
        st_part.observe(d.len(), d.len());
        h_part.extend_from_slice(&d);
    }
    let big = st_part.peek_bypass(&h_part, &[], &spec, 160).unwrap();
    assert!(big.len() >= 48, "big={}", big.len());
    st_part.set_direct(big.len());
    st_part.observe(big.len(), 16);
    h_part.extend_from_slice(&big[..16]);
    let adapted = st_part.peek_bypass(&h_part, &[], &spec, 160).unwrap();
    assert!(
        adapted.len() <= 32,
        "partial hit must adapt down: {}",
        adapted.len()
    );

    // Cold synthesis: zero proposals on unique tokens and miss reset.
    let mut cold_hist: Vec<u32> = (1000..1120).collect();
    let mut st_cold = SuffixState::new(cfg160, &cold_hist);
    for tok in 1120..1220u32 {
        cold_hist.push(tok);
        assert!(st_cold.peek_bypass(&cold_hist, &[], &spec, 160).is_none());
        let mut d = vec![tok + 1000, tok + 1001];
        assert!(!st_cold.stitch((&cold_hist, &[]), &mut d, (&spec, None, 160)));
    }
    // False-positive match stays <= 15 and cools down on miss.
    cold_hist.extend_from_slice(&[1000, 1001, 1002, 1003, 1004, 1005]);
    let fp = st_cold
        .peek_bypass(&cold_hist, &[], &spec, 160)
        .expect("cold bypass probe");
    assert!(fp.len() <= SuffixCfg::DEFAULT_MAX);
    st_cold.set_direct(fp.len());
    assert_eq!(st_cold.observe(fp.len(), 0), (0, 0));
    assert!(!st_cold.is_hot());
    assert!(st_cold.peek_bypass(&cold_hist, &[], &spec, 160).is_none());

    // Default config remains capped at 15.
    assert_eq!(SuffixCfg::default().max_k, 15);
}

fn check_high_m_e2e() {
    let settings = host_settings();
    let ctx = 192u64;
    let (t_graph, d_graph) = crate::testing::toy_dflash_pair(1, ctx);
    let (tw, dw) = (
        super::zero_weights(&t_graph, 509),
        super::zero_weights(&d_graph, 521),
    );

    // Repeated span ramps high-M suffix past 32 tokens per pass.
    let mut prompt = vec![1u32, 2];
    prompt.extend(std::iter::repeat_n(0u32, 32));
    let mut ref_t = open_target(&t_graph, &tw, ctx as usize, &settings);
    let want_greedy = gen_ids(&mut ref_t, req(&prompt, 120));

    let mut te = open_target(&t_graph, &tw, ctx as usize, &settings);
    let mut dr = open_dflash(&d_graph, &dw, ctx as usize, &settings);
    let (evs, _) = spec_events(|e| {
        Speculate::new(&mut te, &mut dr)
            .unwrap()
            .with_spec_len(super::flat_policy(3))
            .with_knobs(|_, k| match k {
                "suffix_max" => Some(64),
                "suffix_bypass" => Some(6),
                _ => None,
            })
            .generate(req(&prompt, 120), e)
    });
    assert_eq!(collect_ids(&evs), want_greedy);
    assert_eq!(dr.launches(), 0);
    let peak = crate::testing::peak_drafted(&evs);
    assert!(peak >= 32, "expected high-M verify peak >= 32, got {peak}");

    // Non-greedy T=0.6 and T=1.0: Gumbel parity and Drawn runs.
    let tw_rand = weights(&t_graph, &mut Noise(541));
    let dw_rand = weights(&d_graph, &mut Noise(547));
    for &(temp, seed) in &[(0.6f32, 9101u64), (1.0f32, 9202u64)] {
        let make_req = || {
            let mut r = req(&prompt, 32);
            r.sampling = Sampling {
                temperature: temp,
                seed: Some(seed),
                ..Sampling::default()
            };
            r
        };
        let run_gumbel = |suffix_max: usize| -> Vec<u32> {
            let mut te = open_target(&t_graph, &tw_rand, ctx as usize, &settings);
            let mut dr = open_dflash(&d_graph, &dw_rand, ctx as usize, &settings);
            let (evs, _) = spec_events(|e| {
                Speculate::new(&mut te, &mut dr)
                    .unwrap()
                    .with_spec_len(super::flat_policy(3))
                    .with_knobs(|_, k| match k {
                        "gumbel_coupled" => Some(1),
                        "suffix_max" => Some(suffix_max),
                        "suffix_bypass" => Some(6),
                        _ => None,
                    })
                    .generate(make_req(), e)
            });
            collect_ids(&evs)
        };
        assert_eq!(
            run_gumbel(64),
            run_gumbel(0),
            "T={temp} gumbel high-M parity"
        );

        // Non-Gumbel Dirac (`Target::Drawn`) path with suffix_max=64 at T>0.
        let mut te = open_target(&t_graph, &tw_rand, ctx as usize, &settings);
        let mut dr = open_dflash(&d_graph, &dw_rand, ctx as usize, &settings);
        let (evs, _) = spec_events(|e| {
            Speculate::new(&mut te, &mut dr)
                .unwrap()
                .with_spec_len(super::flat_policy(3))
                .with_knobs(|_, k| match k {
                    "gumbel_coupled" => Some(0),
                    "suffix_max" => Some(64),
                    "suffix_bypass" => Some(6),
                    _ => None,
                })
                .generate(make_req(), e)
        });
        assert_eq!(collect_ids(&evs).len(), 32);
    }
}

fn check_sam_template() {
    // Guard variable slots and match deterministic self-generated templates.
    let mut h = vec![999u32];
    let mut st = SuffixState::new(SuffixCfg::default(), &h);
    (0..4u32).for_each(|r| h.extend([10, 11, 12, 13, 14, 15, 500 + r, 20, 21, 22, 23, 24, 25]));
    let sp = SpecLen::fixed(5).with_cost(CostModel::default());
    h.extend([10, 11]);
    assert!(!st.stitch((&h, &[]), &mut vec![12, 13, 14, 15], (&sp, None, 32)));
    h.extend([12, 13, 14, 15, 599]);
    let mut det = vec![20, 21, 22, 23];
    assert!(st.stitch((&h, &[]), &mut det, (&sp, None, 32)) && det[4..6] == [24, 25]);
    // Bounded span stops at agreement and self_gap codec round-trips.
    let cfg = SuffixCfg {
        min_len: 4,
        max_k: 64,
        bypass_min: 5,
        self_gap: 0,
        prog: true,
    };
    let mut hs = vec![999u32];
    let mut sts = SuffixState::new(cfg, &hs);
    (0..3u32).for_each(|r| hs.extend([30, 31, 32, 33, 34, 40, 41, 42, 800 + r, 90, 91]));
    hs.extend([30, 31, 32, 33, 34]);
    assert_eq!(sts.peek_bypass(&hs, &[], &sp, 32), Some(vec![40, 41, 42]));
    let (mut w, mut bad, mut bw) = (Writer(Vec::new()), Writer(Vec::new()), Writer(Vec::new()));
    cfg.encode(&mut w);
    bad.u64s(&[4, 64, 5, 9]);
    cfg.encode_batch(&mut bw, [64, 200, 200, 3, 3, 7], 1, 500, false, 32);
    assert_eq!(SuffixCfg::decode(&mut Reader(&w.0)), Some(cfg));
    assert!(SuffixCfg::decode(&mut Reader(&bad.0)).is_none());
    assert_eq!(SuffixCfg::decode_batch(&mut Reader(&bw.0)).unwrap().1, cfg);
}

fn check_suffix_prog() {
    use std::collections::HashMap;
    use std::sync::Arc;

    let single_map: HashMap<u32, String> = (0u32..10).map(|d| (100 + d, d.to_string())).collect();
    let v_single = Arc::new(ProgVocab::from_digits(&single_map).unwrap());
    let comma_sp = 502u32;

    let mut flat = CostModel::dflash();
    (flat.base_ms, flat.per_row_ms) = (40.0, 0.5);
    let spec_flat = SpecLen::fixed(6).with_cost(flat);

    // Template-gate rejection and bypass_min=0 fall through to prog.
    let delim = [901u32, 902, 903, 904, 905, 906];
    let mut h_gate = Vec::new();
    for tok in [101u32, 102, 103] {
        h_gate.push(tok);
        h_gate.extend_from_slice(&delim);
    }
    let mut st_gate =
        SuffixState::new(SuffixCfg::default(), &h_gate).with_prog_vocab(Some(v_single.clone()));
    let got_gate = st_gate
        .peek_bypass(&h_gate, &[], &spec_flat, 14)
        .expect("template_gate rejection must fall through to prog");
    assert_eq!(got_gate[0], 104);
    assert_eq!(&got_gate[1..7], &delim);
    assert_eq!(got_gate[7], 105);

    let cfg_no_sam_bypass = SuffixCfg {
        bypass_min: 0,
        prog: true,
        ..SuffixCfg::default()
    };
    let mut st_nb =
        SuffixState::new(cfg_no_sam_bypass, &h_gate).with_prog_vocab(Some(v_single.clone()));
    let got_nb = st_nb
        .peek_bypass(&h_gate, &[], &spec_flat, 8)
        .expect("bypass_min=0 still runs prog");
    assert_eq!(got_nb[0], 104);

    // Confirmed hot prog streak exceeds k=35 via p_hi=0.995.
    let mut hi_cost = CostModel::dflash();
    (hi_cost.base_ms, hi_cost.per_row_ms) = (20.0, 0.5);
    let mut spec_hi = SpecLen::fixed(6).with_cost(hi_cost);
    assert!(!spec_hi.observe_verify(1, 20.0) && spec_hi.observe_verify(1, 20.0));
    let cfg96 = SuffixCfg {
        max_k: 96,
        ..SuffixCfg::default()
    };
    let mut h_hot = vec![101, comma_sp, 102, comma_sp, 103, comma_sp];
    let mut st_hot = SuffixState::new(cfg96, &h_hot).with_prog_vocab(Some(v_single.clone()));
    let cold = st_hot
        .peek_bypass(&h_hot, &[], &spec_hi, 96)
        .expect("cold prog");
    assert!(cold.len() <= 35, "cold prog len={}", cold.len());
    st_hot.set_direct(cold.len());
    assert_eq!(st_hot.observe(cold.len(), cold.len()), (0, 0));
    assert!(st_hot.is_hot());
    h_hot.extend_from_slice(&cold);
    let hot = st_hot
        .peek_bypass(&h_hot, &[], &spec_hi, 96)
        .expect("hot prog");
    assert!(
        hot.len() > 35,
        "confirmed hot prog should exceed k=35 via p_hi=0.995, got {}",
        hot.len()
    );

    // Mode-B stitch appends prog continuation when SAM misses.
    let h_st = vec![101, comma_sp, 102, comma_sp];
    let mut st_mode_b =
        SuffixState::new(SuffixCfg::default(), &h_st).with_prog_vocab(Some(v_single));
    let mut drafts = vec![103, comma_sp];
    assert!(st_mode_b.stitch((&h_st, &[]), &mut drafts, (&spec_flat, None, 15)));
    assert!(drafts.len() >= 6, "stitched drafts={drafts:?}");
    assert_eq!(&drafts[2..6], &[104, comma_sp, 105, comma_sp]);
    assert_eq!(st_mode_b.draft_split(), (2, drafts.len() - 2));

    // Chunked BPE digit vocab avoids mid-number truncation.
    let mut chunk_map: HashMap<u32, String> = HashMap::new();
    let (t784, t841, t900, t961, t102, t4, t108, t9) = (784, 841, 900, 961, 202, 104, 208, 109);
    for (id, s) in [
        (t784, "784"),
        (t841, "841"),
        (t900, "900"),
        (t961, "961"),
        (t102, "102"),
        (t4, "4"),
        (t108, "108"),
        (t9, "9"),
    ] {
        chunk_map.insert(id, s.into());
    }
    let v_chunk = Arc::new(ProgVocab::from_digits(&chunk_map).unwrap());
    let h_sq = vec![
        t784, comma_sp, t841, comma_sp, t900, comma_sp, t961, comma_sp,
    ];
    let mut st_sq = SuffixState::new(SuffixCfg::default(), &h_sq).with_prog_vocab(Some(v_chunk));
    // Tight budget avoids truncating multi-token numbers mid-integer.
    assert_eq!(st_sq.peek_bypass(&h_sq, &[], &spec_flat, 1), None);
    assert_eq!(
        st_sq.peek_bypass(&h_sq, &[], &spec_flat, 2),
        Some(vec![t102, t4])
    );
    assert_eq!(
        st_sq.peek_bypass(&h_sq, &[], &spec_flat, 4),
        Some(vec![t102, t4, comma_sp])
    );
    assert_eq!(
        st_sq.peek_bypass(&h_sq, &[], &spec_flat, 5),
        Some(vec![t102, t4, comma_sp, t108, t9])
    );
}
