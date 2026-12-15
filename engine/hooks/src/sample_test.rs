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
        ShardMap, exchange_shard_pick, noise, reduce_gumbel_id, reduce_max_id, shard_gumbel_keys,
        shard_max_keys,
    };
    use tessera_engine_comm::{Blocking, Memory, exchange_regions, maxed};
    let (per, g_cfg) = (64usize, (0.7f32, 42u64, 17u64));
    let mut ls: Vec<f32> = (0..4 * per)
        .map(|i| (((i * 29) % 101) as f32 - 50.0) * 0.125)
        .collect();
    (ls[per + 7], ls[3 * per + 2]) = (9.5, 9.5);
    let ks: Vec<u64> = (0..4)
        .map(|r| {
            shard_max_keys(
                &ls[r * per..(r + 1) * per],
                1,
                ShardMap::Range((r * per) as u32),
            )
            .unwrap()[0]
        })
        .collect();
    assert_eq!(reduce_max_id(&ks, 0), crate::sample::argmax(&ls, None));
    assert_eq!(reduce_max_id(&ks, 0), (per + 7) as u32);
    // +inf, -inf, and NaN match reference sample::argmax.
    for case in [
        [1.0f32, f32::INFINITY, -1.0, 0.5],
        [f32::INFINITY, 1.0, f32::NAN, f32::NEG_INFINITY],
        [f32::INFINITY, f32::INFINITY, f32::NAN, f32::NEG_INFINITY],
        [f32::NAN, f32::NEG_INFINITY, f32::INFINITY, 2.0],
        [f32::NAN, f32::NEG_INFINITY, -0.0, 0.0],
    ] {
        let want = crate::sample::argmax(&case, None);
        let solo = shard_max_keys(&case, 1, ShardMap::Range(0)).unwrap();
        assert_eq!(reduce_max_id(&solo, 0), want);
        let tp4: Vec<u64> = (0..4)
            .map(|r| shard_max_keys(&case[r..r + 1], 1, ShardMap::Range(r as u32)).unwrap()[0])
            .collect();
        assert_eq!(reduce_max_id(&tp4, 0), want);
    }
    // Exact f64 Gumbel-Max reference oracle on large-offset counterexample.
    let gumbel_oracle = |row: &[f32], temp: f32, seed: u64, pos: u64| -> u32 {
        let inv = 1.0 / f64::from(temp);
        let (mut best_s, mut best_id, mut found) = (f64::NEG_INFINITY, 0u32, false);
        for (i, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                continue;
            }
            let id = i as u32;
            let s = f64::from(v) * inv + noise(seed, pos, id);
            if s.is_finite() && (!found || s > best_s || (s == best_s && id < best_id)) {
                (best_s, best_id, found) = (s, id, true);
            }
        }
        best_id
    };
    let big = (1u32 << 28) as f32;
    let ce = [big, big];
    assert_eq!(gumbel_oracle(&ce, 1.0, 0, 0), 1);
    let solo_ce = shard_gumbel_keys(&ce, 1, ShardMap::Range(0), 1.0, 0, 0).unwrap();
    assert_eq!(reduce_gumbel_id(&solo_ce, 0), 1);
    let r0 = shard_gumbel_keys(&[big], 1, ShardMap::Range(0), 1.0, 0, 0).unwrap()[0];
    let r1 = shard_gumbel_keys(&[big], 1, ShardMap::Range(1), 1.0, 0, 0).unwrap()[0];
    assert_eq!(reduce_gumbel_id(&[r0, r1], 0), 1);
    // Common offset invariance on equal logits.
    let zero_ce = shard_gumbel_keys(&[0.0, 0.0], 1, ShardMap::Range(0), 1.0, 0, 0).unwrap();
    assert_eq!(reduce_gumbel_id(&zero_ce, 0), reduce_gumbel_id(&solo_ce, 0));
    // Multi-row TP4 Gumbel matches independent f64 oracle.
    let two = [ls.clone(), ls.clone()].concat();
    let pr: Vec<Vec<u128>> = (0..4)
        .map(|r| {
            let s = &ls[r * per..(r + 1) * per];
            shard_gumbel_keys(
                &[s, s].concat(),
                2,
                ShardMap::Range((r * per) as u32),
                g_cfg.0,
                g_cfg.1,
                g_cfg.2,
            )
            .unwrap()
        })
        .collect();
    let reduced = maxed(pr.iter().map(|v| v.as_slice()));
    for row in 0..2 {
        let want = gumbel_oracle(
            &two[row * 4 * per..(row + 1) * 4 * per],
            g_cfg.0,
            g_cfg.1,
            g_cfg.2 + row as u64,
        );
        assert_eq!(tessera_engine_comm::unpack_max_f64(reduced[row], 0), want);
    }
    // Block-cyclic TP4 mapping matches full-vocab argmax and Gumbel.
    let stripe = 16usize;
    let cyc_shards: Vec<Vec<f32>> = (0..4)
        .map(|r| {
            let mut sh = Vec::new();
            let mut base = r * stripe;
            while base < ls.len() {
                sh.extend_from_slice(&ls[base..(base + stripe).min(ls.len())]);
                base += 4 * stripe;
            }
            sh
        })
        .collect();
    let cyc_g: Vec<u64> = (0..4)
        .map(|r| {
            let map = ShardMap::Cyclic {
                rank: r as u32,
                ranks: 4,
                stripe: stripe as u32,
            };
            shard_max_keys(&cyc_shards[r], 1, map).unwrap()[0]
        })
        .collect();
    assert_eq!(reduce_max_id(&cyc_g, 0), crate::sample::argmax(&ls, None));
    let cyc_s: Vec<u128> = (0..4)
        .map(|r| {
            let map = ShardMap::Cyclic {
                rank: r as u32,
                ranks: 4,
                stripe: stripe as u32,
            };
            shard_gumbel_keys(&cyc_shards[r], 1, map, g_cfg.0, g_cfg.1, g_cfg.2).unwrap()[0]
        })
        .collect();
    assert_eq!(
        reduce_gumbel_id(&cyc_s, 0),
        gumbel_oracle(&ls, g_cfg.0, g_cfg.1, g_cfg.2)
    );
    // Invalid shapes and overflowing id ranges are rejected.
    assert!(shard_max_keys(&[1.0, 2.0, 3.0], 2, ShardMap::Range(0)).is_err());
    assert!(shard_max_keys(&[1.0, 2.0], 0, ShardMap::Range(0)).is_err());
    assert!(shard_max_keys(&[1.0, 2.0], 1, ShardMap::Range(u32::MAX)).is_err());
    assert!(
        shard_max_keys(
            &[1.0],
            1,
            ShardMap::Cyclic {
                rank: 4,
                ranks: 4,
                stripe: 16,
            }
        )
        .is_err()
    );
    // Live multi-rank transport exchange for greedy and Gumbel.
    let regs = exchange_regions(4, 64);
    let got: Vec<(Vec<u32>, Vec<u32>)> = std::thread::scope(|s| {
        Memory::ranks(4, &regs)
            .into_iter()
            .enumerate()
            .map(|(r, l)| {
                let sh = &ls[r * per..(r + 1) * per];
                let map = ShardMap::Range((r * per) as u32);
                s.spawn(move || {
                    let mut tr = Blocking::new(l, 64, std::time::Duration::from_secs(10));
                    let a = exchange_shard_pick(&mut tr, sh, 1, map, None).unwrap();
                    let b = exchange_shard_pick(&mut tr, sh, 1, map, Some(g_cfg)).unwrap();
                    (a, b)
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect()
    });
    let want_g = gumbel_oracle(&ls, g_cfg.0, g_cfg.1, g_cfg.2);
    assert!(
        got.iter()
            .all(|(a, b)| a == &[per as u32 + 7] && b == &[want_g])
    );
}
