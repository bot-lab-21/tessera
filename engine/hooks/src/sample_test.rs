use crate::sample::{Sampling, check_top, exp_f32};
use crate::{Request, ThinkLimit, ThinkPhase, TokenSeq};
use tessera_engine_comm::{Reader, Writer};

const LIMIT: ThinkLimit = ThinkLimit {
    open: TokenSeq::one(1),
    close: TokenSeq::one(2),
    budget: 3,
    inside: false,
};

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
        let err = (f64::from(exp_f32(x)) - want).abs();
        assert!(err <= ulp, "x {x}: off by {} ulp", err / ulp);
    }
}

#[test]
fn top_logprobs_sorted() {
    let logits = [1.0f32, 3.0, 2.0, f32::NEG_INFINITY];
    let (chosen, top) = crate::sample::top_logprobs(&logits, 2, 3);
    let max = 3.0f64;
    let lse = max + ((1.0 - max).exp() + 1.0 + (2.0 - max).exp()).ln();
    assert!((chosen - (2.0 - lse) as f32).abs() < 1e-5);
    assert_eq!(top.len(), 3);
    assert_eq!(top[0].0, 1);
    assert_eq!(top[1].0, 2);
    assert_eq!(top[2].0, 0);
}

/// Follower ranks decode thinking limits, phase, and logprobs.
#[test]
fn think_crosses_ranks() {
    let phase = Some(ThinkPhase {
        open: TokenSeq::one(1),
        close: TokenSeq::one(2),
        inside: true,
    });
    let multi_open = TokenSeq::from_slice(&[10, 11, 12]).unwrap();
    let multi_close = TokenSeq::from_slice(&[20, 11, 12]).unwrap();
    let multi_limit = Some(ThinkLimit {
        open: multi_open,
        close: multi_close,
        budget: 64,
        inside: true,
    });
    let multi_phase = Some(ThinkPhase {
        open: multi_open,
        close: multi_close,
        inside: true,
    });
    for (think, think_phase, think_temperature, logprobs) in [
        (Some(LIMIT), phase, Some(0.9), Some(0)),
        (multi_limit, multi_phase, Some(0.6), Some(2)),
        (None, None, None, None),
        (None, phase, Some(0.0), Some(5)),
    ] {
        let mut w = Writer(Vec::new());
        let request = Request {
            think,
            think_phase,
            logprobs,
            sampling: Sampling {
                think_temperature,
                ..Sampling::default()
            },
            ..Request::default()
        };
        request.encode(&mut w);
        let got = Request::decode(&mut Reader(&w.0)).map(|r| {
            (
                r.think,
                r.think_phase,
                r.sampling.think_temperature,
                r.logprobs,
            )
        });
        assert_eq!(got, Some((think, think_phase, think_temperature, logprobs)));
    }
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

#[test]
fn u64_max_tp4_exact() {
    use crate::gumbel::{
        ShardMap as SM, exchange_shard_pick as pick, noise, reduce_gumbel_id as rg,
        reduce_max_id as rm, shard_gumbel_keys as sg, shard_max_keys as sm,
    };
    use tessera_engine_comm::{Blocking, Memory, exchange_regions, maxed, unpack_max_f64};
    let (per, g_cfg, st) = (64usize, (0.7f32, 42u64, 17u64), 16usize);
    let mut ls: Vec<f32> = (0..4 * per)
        .map(|i| (((i * 29) % 101) as f32 - 50.) * 0.125)
        .collect();
    (ls[per + 7], ls[3 * per + 2]) = (9.5, 9.5);
    let rng = |r| SM::Range((r * per) as u32);
    let sl = |r| &ls[r * per..(r + 1) * per];
    let ks: Vec<_> = (0..4).map(|r| sm(sl(r), 1, rng(r)).unwrap()[0]).collect();
    assert!(rm(&ks, 0) == crate::sample::argmax(&ls, None) && rm(&ks, 0) == (per + 7) as u32);
    // +inf, -inf, and NaN match reference sample::argmax.
    let (inf, ninf, nan) = (f32::INFINITY, f32::NEG_INFINITY, f32::NAN);
    for c in [
        [1., inf, -1., 0.5],
        [inf, 1., nan, ninf],
        [inf, inf, nan, ninf],
        [nan, ninf, inf, 2.],
        [nan, ninf, -0., 0.],
    ] {
        let want = crate::sample::argmax(&c, None);
        let tp4: Vec<_> = (0..4)
            .map(|r| sm(&c[r..r + 1], 1, SM::Range(r as u32)).unwrap()[0])
            .collect();
        assert!(rm(&sm(&c, 1, SM::Range(0)).unwrap(), 0) == want && rm(&tp4, 0) == want);
    }
    // Independent 10-round Philox4x32 reference verifies noise ordering directly.
    let ref_noise = |s: u64, p: u64, id: u32| -> f64 {
        let mut c = [id, p as u32, (p >> 32) as u32, 0];
        let mut k = [s as u32, (s >> 32) as u32];
        for _ in 0..10 {
            let p0 = 0xD251_1F53u64 * u64::from(c[0]);
            let p1 = 0xCD9E_8D57u64 * u64::from(c[2]);
            c = [
                ((p1 >> 32) as u32) ^ c[1] ^ k[0],
                p1 as u32,
                ((p0 >> 32) as u32) ^ c[3] ^ k[1],
                p0 as u32,
            ];
            k[0] = k[0].wrapping_add(0x9E37_79B9);
            k[1] = k[1].wrapping_add(0xBB67_AE85);
        }
        let bits = (u64::from(c[0]) << 20) ^ (u64::from(c[1]) >> 12);
        let u = ((bits & ((1u64 << 52) - 1)) as f64 + 0.5) / ((1u64 << 52) as f64);
        -(-u.ln()).ln()
    };
    assert!(ref_noise(0, 0, 0) == noise(0, 0, 0) && ref_noise(0, 0, 1) == noise(0, 0, 1));
    assert!(ref_noise(0, 0, 1) > ref_noise(0, 0, 0));
    // Production Sampler oracle for pure-temperature Gumbel-Max.
    let draw = |row: &[f32], (t, s, p)| {
        crate::sample::Sampler::new(Sampling::default())
            .weights_with_temp(t, &mut row.to_vec(), None, &[])
            .draw_gumbel(s, p)
    };
    type Sh<'a> = (&'a [f32], SM);
    type Step<'a> = (&'a [Sh<'a>], Option<(f32, u64, u64)>);
    let run_cap = |cap: usize, rows: usize, seq: &[Step<'_>]| -> Vec<Vec<_>> {
        let rks = seq[0].0.len() as u32;
        let regs = exchange_regions(rks, cap);
        std::thread::scope(|s| {
            let mut hs = Vec::new();
            for (r, l) in Memory::ranks(rks, &regs).into_iter().enumerate() {
                hs.push(s.spawn(move || {
                    let mut tr = Blocking::new(l, cap, std::time::Duration::from_secs(2));
                    let f = |&(ps, g): &Step<'_>| pick(&mut tr, ps[r].0, rows, ps[r].1, g);
                    seq.iter().map(f).collect()
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };
    let run_ex = |ps: &[Sh<'_>], g| {
        let f = |mut v: Vec<Result<Vec<u32>, _>>| v.pop().unwrap().unwrap();
        let got: Vec<_> = run_cap(64, 1, &[(ps, g)]).into_iter().map(f).collect();
        assert!(got.iter().all(|x| x == &got[0]));
        got[0].clone()
    };
    // Exact parity at extreme offsets, non-finite inputs, and unequal shards.
    let (r0, r1) = (SM::Range(0), SM::Range(1));
    let pair = |a: &[f32], g| run_ex(&[(&a[..1], r0), (&a[1..], r1)], g);
    let (m28, m60) = ((1u32 << 28) as f32, (1u64 << 60) as f32);
    let (g0, g2) = ((1., 0, 0), (1., 2, 0));
    for v in [0., m28, m60, f32::MAX, -f32::MAX] {
        let (ce, want) = ([v, v], draw(&[v, v], g0));
        assert!(want == 1 && pair(&ce, Some(g0)) == [want]);
    }
    for (ce, t) in [
        ([1., inf], 1.),
        ([nan, ninf], 1.),
        ([1., 2.], inf),
        ([1., 2.], 0.),
    ] {
        assert_eq!(pair(&ce, Some((t, 0, 0))), [draw(&ce, (t, 0, 0))]);
    }
    assert!(draw(&[0.; 3], g2) == 2 && pair(&[0.; 3], Some(g2)) == [2]);
    // Multi-row TP4 Gumbel matches production Sampler.
    let max_ls = ls[crate::sample::argmax(&ls, None) as usize];
    let pr: Vec<_> = (0..4)
        .map(|r| {
            let d = [sl(r), sl(r)].concat();
            sg(&d, 2, rng(r), &[max_ls; 2], 4 * per, g_cfg).unwrap()
        })
        .collect();
    let red = maxed(pr.iter().map(Vec::as_slice));
    let w1 = draw(&ls, (g_cfg.0, g_cfg.1, g_cfg.2 + 1));
    assert!(red.len() == 2 && unpack_max_f64(red[0], 0) == draw(&ls, g_cfg));
    assert_eq!(unpack_max_f64(red[1], 0), w1);
    // Even and uneven block-cyclic TP4 match production Sampler.
    let cyc = |rank, ranks, stripe| SM::Cyclic {
        rank,
        ranks,
        stripe,
    };
    let cm = |r, s| cyc(r as u32, 4, s as u32);
    let csplit = |row: &[f32], s: usize| {
        let mut out = vec![Vec::new(); 4];
        for (i, c) in row.chunks(s).enumerate() {
            out[i % 4].extend_from_slice(c);
        }
        out
    };
    let csh = csplit(&ls, st);
    let (mut cg, mut cs) = (Vec::new(), Vec::new());
    for (r, sh) in csh.iter().enumerate() {
        cg.push(sm(sh, 1, cm(r, st)).unwrap()[0]);
        cs.push(sg(sh, 1, cm(r, st), &[max_ls], 4 * per, g_cfg).unwrap()[0]);
    }
    let want_g = draw(&ls, g_cfg);
    assert!(rm(&cg, 0) == crate::sample::argmax(&ls, None) && rg(&cs, 0) == want_g);
    // 20-token cyclic stripe crosses fixed_scale boundary.
    for (row, exp) in [(&[0.0f32; 20][..], Some(0u32)), (&ls[..20], None)] {
        let shs = csplit(row, 4);
        let ps: Vec<_> = (0..4).map(|r| (shs[r].as_slice(), cm(r, 4))).collect();
        let want = draw(row, (1.0, 1, 0));
        assert!(exp.is_none_or(|e| want == e) && run_ex(&ps, Some((1.0, 1, 0))) == [want]);
    }
    // Exact-capacity 1-row (20B) and 2-row (32B) malformed-map recovery.
    let fit = |r: &Result<_, _>| matches!(r, Err(tessera_engine_comm::Error::Fit(_)));
    let w2 = vec![1, draw(&[0., 0.], (1., 0, 1))];
    for (cap, rows, z, want) in [(20, 1, &[0.][..], vec![1]), (32, 2, &[0., 0.][..], w2)] {
        let (b1, b2, ok) = (
            [(z, r0), (z, cyc(1, 1, 1))],
            [(z, r0), (z, SM::Range(2))],
            [(z, r0), (z, r1)],
        );
        let steps = [
            (&b1[..], Some(g0)),
            (&b1[..], None),
            (&b2[..], Some(g0)),
            (&ok[..], Some(g0)),
        ];
        let seq = run_cap(cap, rows, &steps);
        let chk = |v: &Vec<_>| v[..3].iter().all(fit) && v[3].as_ref().ok() == Some(&want);
        assert!(seq.iter().all(chk));
    }
    // Reject invalid shapes, centering args, and id overflow.
    assert!(sm(&[1., 2., 3.], 2, r0).is_err() && sm(&[1., 2.], 0, r0).is_err());
    assert!(sm(&[1., 2.], 1, SM::Range(u32::MAX)).is_err() && sm(&[1.], 1, cm(4, st)).is_err());
    let bg = |m, mx: &[f32], tv, t| sg(&[1.], 1, m, mx, tv, (t, 0, 0)).is_err();
    assert!(bg(r0, &[], 1, 1.) && bg(r0, &[1.], 0, 1.));
    assert!(bg(r1, &[1.], 1, 1.) && bg(r0, &[1.], 1, 0.));
    // Live multi-rank transport exchange for greedy and Gumbel.
    let p4: Vec<_> = (0..4).map(|r| (sl(r), rng(r))).collect();
    assert!(run_ex(&p4, None) == [per as u32 + 7] && run_ex(&p4, Some(g_cfg)) == [want_g]);
}
