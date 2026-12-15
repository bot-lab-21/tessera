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
        .map(|i| (((i * 29) % 101) as f32 - 50.0) * 0.125)
        .collect();
    (ls[per + 7], ls[3 * per + 2]) = (9.5, 9.5);
    let rng = |r| SM::Range((r * per) as u32);
    let ks: Vec<u64> = (0..4)
        .map(|r| sm(&ls[r * per..(r + 1) * per], 1, rng(r)).unwrap()[0])
        .collect();
    assert_eq!(rm(&ks, 0), crate::sample::argmax(&ls, None));
    assert_eq!(rm(&ks, 0), (per + 7) as u32);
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
        assert_eq!(rm(&sm(&c, 1, SM::Range(0)).unwrap(), 0), want);
        let tp4: Vec<_> = (0..4)
            .map(|r| sm(&c[r..r + 1], 1, SM::Range(r as u32)).unwrap()[0])
            .collect();
        assert_eq!(rm(&tp4, 0), want);
    }
    // Independent 10-round Philox4x32 reference verifies noise ordering directly.
    let ref_noise = |seed: u64, pos: u64, id: u32| -> f64 {
        let (mut c, mut k) = (
            [id, pos as u32, (pos >> 32) as u32, 0],
            [seed as u32, (seed >> 32) as u32],
        );
        for _ in 0..10 {
            let (p0, p1) = (
                0xD251_1F53u64 * u64::from(c[0]),
                0xCD9E_8D57u64 * u64::from(c[2]),
            );
            c = [
                ((p1 >> 32) as u32) ^ c[1] ^ k[0],
                p1 as u32,
                ((p0 >> 32) as u32) ^ c[3] ^ k[1],
                p0 as u32,
            ];
            k = [
                k[0].wrapping_add(0x9E37_79B9),
                k[1].wrapping_add(0xBB67_AE85),
            ];
        }
        let bits = (u64::from(c[0]) << 20) ^ (u64::from(c[1]) >> 12);
        let u = ((bits & ((1u64 << 52) - 1)) as f64 + 0.5) / ((1u64 << 52) as f64);
        -(-u.ln()).ln()
    };
    assert!(ref_noise(0, 0, 0) == noise(0, 0, 0) && ref_noise(0, 0, 1) == noise(0, 0, 1));
    assert!(ref_noise(0, 0, 1) > ref_noise(0, 0, 0));
    // Production Sampler oracle for pure-temperature Gumbel-Max.
    let draw = |row: &[f32], t: f32, s: u64, p: u64| {
        let smp = crate::sample::Sampler::new(Sampling {
            temperature: t,
            ..Sampling::default()
        });
        smp.weights_with_temp(t, &mut row.to_vec(), None, &[])
            .draw_gumbel(s, p)
    };
    let run_ex = |row: &[f32], rks: u32, g: Option<(f32, u64, u64)>| -> Vec<u32> {
        let (w, regs) = (row.len() / rks as usize, exchange_regions(rks, 64));
        let got: Vec<_> = std::thread::scope(|s| {
            let hs: Vec<_> = Memory::ranks(rks, &regs)
                .into_iter()
                .enumerate()
                .map(|(r, l)| {
                    s.spawn(move || {
                        let mut tr = Blocking::new(l, 64, std::time::Duration::from_secs(10));
                        pick(
                            &mut tr,
                            &row[r * w..(r + 1) * w],
                            1,
                            SM::Range((r * w) as u32),
                            g,
                        )
                        .unwrap()
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert!(got.iter().all(|x| x == &got[0]));
        got[0].clone()
    };
    // Exact parity at extreme offsets and non-finite inputs.
    for v in [
        0.,
        (1u32 << 28) as f32,
        (1u64 << 60) as f32,
        f32::MAX,
        -f32::MAX,
    ] {
        let (ce, want) = ([v, v], draw(&[v, v], 1.0, 0, 0));
        assert!(want == 1 && run_ex(&ce, 2, Some((1.0, 0, 0))) == [want]);
    }
    for (ce, t) in [
        ([1., inf], 1.),
        ([nan, ninf], 1.),
        ([1., 2.], inf),
        ([1., 2.], 0.),
    ] {
        assert_eq!(run_ex(&ce, 2, Some((t, 0, 0))), [draw(&ce, t, 0, 0)]);
    }
    // Multi-row TP4 Gumbel matches production Sampler.
    let two = [ls.clone(), ls.clone()].concat();
    let max_ls = ls
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(ninf, f32::max);
    let pr: Vec<_> = (0..4)
        .map(|r| {
            let s = &ls[r * per..(r + 1) * per];
            sg(
                &[s, s].concat(),
                2,
                rng(r),
                &[max_ls, max_ls],
                4 * per,
                g_cfg,
            )
            .unwrap()
        })
        .collect();
    let red = maxed(pr.iter().map(Vec::as_slice));
    for r in 0..2 {
        let want = draw(
            &two[r * 4 * per..(r + 1) * 4 * per],
            g_cfg.0,
            g_cfg.1,
            g_cfg.2 + r as u64,
        );
        assert_eq!(unpack_max_f64(red[r], 0), want);
    }
    // Block-cyclic TP4 mapping matches full-vocab argmax and production Sampler.
    let cyc = |r: usize| SM::Cyclic {
        rank: r as u32,
        ranks: 4,
        stripe: st as u32,
    };
    let cyc_sh: Vec<Vec<f32>> = (0..4)
        .map(|r| {
            (r * st..ls.len())
                .step_by(4 * st)
                .flat_map(|b| &ls[b..(b + st).min(ls.len())])
                .copied()
                .collect()
        })
        .collect();
    let cg: Vec<_> = (0..4)
        .map(|r| sm(&cyc_sh[r], 1, cyc(r)).unwrap()[0])
        .collect();
    let cs: Vec<_> = (0..4)
        .map(|r| sg(&cyc_sh[r], 1, cyc(r), &[max_ls], 4 * per, g_cfg).unwrap()[0])
        .collect();
    let want_g = draw(&ls, g_cfg.0, g_cfg.1, g_cfg.2);
    assert_eq!(
        (rm(&cg, 0), rg(&cs, 0)),
        (crate::sample::argmax(&ls, None), want_g)
    );
    // Reject invalid shapes, centering args, and id overflow.
    assert!(sm(&[1., 2., 3.], 2, SM::Range(0)).is_err() && sm(&[1., 2.], 0, SM::Range(0)).is_err());
    assert!(sm(&[1., 2.], 1, SM::Range(u32::MAX)).is_err() && sm(&[1.], 1, cyc(4)).is_err());
    assert!(sg(&[1.], 1, SM::Range(0), &[], 1, (1., 0, 0)).is_err());
    assert!(sg(&[1.], 1, SM::Range(0), &[1.], 0, (1., 0, 0)).is_err());
    assert!(sg(&[1.], 1, SM::Range(0), &[1.], 1, (0., 0, 0)).is_err());
    // Live multi-rank transport exchange for greedy and Gumbel.
    assert_eq!(
        (run_ex(&ls, 4, None), run_ex(&ls, 4, Some(g_cfg))),
        (vec![per as u32 + 7], vec![want_g])
    );
}
