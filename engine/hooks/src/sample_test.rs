use crate::sample::{
    PromptLpPlan, Sampler, Sampling, Weights as W, argmax as am, check_top, exp_f32, filter_top,
    prompt_lp_chunk, top_logprobs,
};
use crate::{Allowed, Allowed::*, Edit, Request, ThinkLimit, ThinkPhase, TokenSeq};
use tessera_engine_comm::{Reader, Writer};

/// `exp_f32` keeps within one ulp of `e^x`.
#[test]
fn exp_f32_within_ulp() {
    assert_eq!(exp_f32(0.0), 1.0);
    let steps = 1 << 20;
    for i in 0..=steps {
        let x = -87.0 * i as f32 / steps as f32;
        let want = f64::from(x).exp();
        let near = want as f32;
        let ulp = f64::from(f32::from_bits(near.to_bits() + 1) - near);
        assert!((f64::from(exp_f32(x)) - want).abs() <= ulp, "x {x}");
    }
}

#[test]
fn top_logprobs_sorted() {
    let logits = [1.0f32, 3.0, 2.0, f32::NEG_INFINITY];
    let (chosen, top) = top_logprobs(&logits, 2, 3);
    assert_eq!(top_logprobs(&logits, 2, usize::MAX).1.len(), 3);
    let lse = 3.0f64 + ((-2.0f64).exp() + 1.0 + (-1.0f64).exp()).ln();
    assert!((chosen - (2.0 - lse) as f32).abs() < 1e-5);
    assert_eq!(top.iter().map(|t| t.0).collect::<Vec<_>>(), [1, 2, 0]);
}

/// Follower ranks decode thinking limits, phase, and logprobs.
#[test]
fn think_crosses_ranks() {
    let (o1, c1) = (TokenSeq::one(1), TokenSeq::one(2));
    let (mo, mc) = (TokenSeq::from_slice(&[10, 11, 12]).unwrap(), TokenSeq::from_slice(&[20, 11, 12]).unwrap());
    let mk_p = |open, close| Some(ThinkPhase { open, close, inside: true });
    let mk_l = |open, close, budget, inside| Some(ThinkLimit { open, close, budget, inside });
    let (lim, ph) = (mk_l(o1, c1, 3, false), mk_p(o1, c1));
    let (ml, mp) = (mk_l(mo, mc, 64, true), mk_p(mo, mc));
    let key = |r: &Request| (r.think, r.think_phase, r.sampling.think_temperature, r.logprobs, r.prompt_logprobs);
    for (think, think_phase, t, logprobs, prompt_logprobs) in [
        (lim, ph, Some(0.9), Some(0), Some(0)),
        (ml, mp, Some(0.6), Some(2), Some(3)),
        (None, None, None, None, None),
        (None, ph, Some(0.0), Some(5), Some(1)),
    ] {
        let mut w = Writer(Vec::new());
        let sampling = Sampling { think_temperature: t, ..Sampling::default() };
        let req = Request { think, think_phase, logprobs, prompt_logprobs, sampling, ..Request::default() };
        req.encode(&mut w);
        assert_eq!(Request::decode(&mut Reader(&w.0)).as_ref().map(key), Some(key(&req)));
    }
    for (v, c, b, want) in [(154_880, 8192, 192, 324), (248_320, 8192, 192, 202), (154_880, 8192, 64, 108), (64, 16, 192, 16)] {
        assert_eq!(prompt_lp_chunk(v, c, b), want);
    }
    let p = PromptLpPlan::of(0, 4, 8, 2, 2);
    assert!(!p.is_last && !p.need_gen && p.scored() == 2 && p.picks() == vec![2, 3]);
    let p2 = PromptLpPlan::of(0, 4, 4, 2, 3);
    assert!(p2.is_last && p2.need_gen && p2.scored() == 0 && p2.picks() == vec![3]);
    let p3 = PromptLpPlan::of(0, 1, 1, 0, 0);
    assert!(p3.is_last && !p3.need_gen && p3.pick_n == 0 && p3.picks().is_empty());
    let p4 = PromptLpPlan::of(0, 9, 9, 0, 8);
    assert!(p4.is_last && !p4.need_gen && p4.pick_n > 0 && p4.scored() == 0 && p4.picks().is_empty());
}

/// Device picks off a normal logit take the host argmax.
#[test]
fn device_top_falls_back() {
    let (inf, nan) = (f32::INFINITY, f32::NAN);
    let logits = [1.0, inf, 2.0, 3.0, 4.0, 1.5, nan, -inf, nan];
    let mut ids = [1, 1, 3];
    check_top(&mut ids, |_| true, 3, |r| Ok::<_, ()>(logits[r].to_vec())).unwrap();
    assert_eq!(ids, [2, 1, 0]);
}

/// Top k and top p match sorted weights.
#[test]
fn top_above_weights() {
    let all = Allowed::Except(Vec::new());
    let mut v: Vec<f32> = (0..248_320).map(|i| (i * 7919 % 512) as f32 / 16.0).collect();
    (v[0], v[1], v[9], v[248_319]) = (-0.0, 0.0, f32::NAN, f32::INFINITY);
    let (ed, mut cfg) = ([Edit { id: 2, add: -0.7, rep: 1.2 }], Sampling::default());
    (cfg.temperature, cfg.top_p, cfg.top_k, cfg.min_p) = (0.8, 0.95, 40, 0.01);
    let (sam, mut b) = (Sampler::new(cfg), v.clone());
    assert_eq!(sam.weights(&mut b, None, &ed), sam.weights(&mut v, Some(&all), &ed));
    let fix = |v: f32| (exp_f32(v - 32.0) * 2f32.powi(40)) as u64;
    let cases = [(1, 1, 0.5), (2, 1, 0.5), (33, 7, 0.99), (4096, 7919, 0.9), (4096, 3, 0.999), (50_000, 7919, 0.99), (50_000, 1, 0.01)];
    for (n, step, p) in cases {
        let mut got: Vec<_> = (0..n).map(|i| (i, (i * step % 512) as f32 / 16.0)).collect();
        let mut rank = got.clone();
        rank.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let total: u64 = rank.iter().map(|c| fix(c.1)).sum();
        let (lim, mut acc, mut k) = ((f64::from(p) * total as f64).ceil() as u64, 0, 0);
        while k < rank.len() && (k == 0 || acc < lim) {
            acc += fix(rank[k].1);
            k += 1;
        }
        rank.truncate(k);
        rank.sort_unstable_by_key(|c| c.0);
        filter_top(&mut got, 0, p, fix);
        assert_eq!(got, rank, "{n} {step} {p}");
    }
}

/// Short `Allowed::Bits` and OOV/non-finite `Allowed::One` fall back.
#[test]
fn short_bits_and_one() {
    let (mut cfg, over) = (Sampling::default(), [1 << 5, 0, u32::MAX, u32::MAX]);
    let (mut pk, mut nf) = (vec![0.0f32; 64], vec![0.0f32; 16]);
    let c = |p: &[f32], b: &[u32]| am(p, Some(&Bits(b.to_vec())));
    assert!(c(&pk, &[0]) == 32 && c(&pk, &[1 << 5]) == 5 && c(&pk, &[]) == 0);
    (pk[5], pk[41], nf[5], nf[9], cfg.seed) = (1.0, 10.0, -2.5, 4.0, Some(7));
    assert!(c(&pk, &[0, 0]) == 41 && c(&pk, &[1 << 5]) == 41 && c(&pk, &[0]) == 41);
    let (ed, w) = (|id, add, rep| Edit { id, add, rep }, W::one);
    let (bt, ov, bd) = (ed(2, 100.0, 1.0), ed(5, 0.0, 2e38), ed(5, -f32::INFINITY, 1.0));
    for s in [0.0f32, 0.8].map(|temperature| Sampler::new(Sampling { temperature, ..cfg })) {
        let f = |b: &[f32], a: &Allowed, e: &[Edit]| s.weights(&mut b.to_vec(), Some(a), e);
        for n in [31usize, 33, 60, 64, 65] {
            let v: Vec<f32> = (0..n).map(|i| i as f32 * 0.1).collect();
            for b in [&[][..], &[0], &[1 << 5], &[0, 0], &over] {
                let (a, p) = (Bits(b.to_vec()), Bits(Bits(b.to_vec()).bits(n.div_ceil(32))));
                assert!(am(&v, Some(&a)) == am(&v, Some(&p)) && f(&v, &a, &[]) == f(&v, &p, &[]));
            }
        }
        for (n, o) in [(63usize, 63u32), (31, 31), (31, 999_999)] {
            let b: Vec<f32> = (0..n).map(|i| i as f32 * 0.1).collect();
            assert!(f(&b, &One(o), &[]) == w(n as u32 - 1) && f(&b, &One(o), &[bt]) == w(2));
        }
        assert!(f(&nf, &One(5), &[ov]) == w(9) && f(&nf, &One(5), &[bd]) == w(9));
        assert_eq!(f(&nf, &One(5), &[ov, bt]), w(2));
    }
}
