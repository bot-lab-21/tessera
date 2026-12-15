//! End-to-end `shard_topk` to `dualhead` TP4 lowering and CPU oracle.

use tessera_cuda_head::{
    SCREEN_KERNEL as SK, SEED_KERNEL as SD, merge_global_floor, rescore_needed, seed_floor_exact,
};
use tessera_graph::{
    Bf16, DType::F32, Dim, DimName::Rows, F16, Parts, PathSeg::Field, TensorType as TT,
};
use tessera_lower::{Cluster, Device, Knobs, Pins, Platform, ZoneKind, form::named, lower};
use tessera_mem::{
    form::Form,
    screen::{GROUP, HEAD, Int4Bf16, RECORD, RECORD_BYTES, dot_slack, err_step},
};
use tessera_models_core::dflash_shard::shard;
use tessera_rules as _;
use tessera_testkit::Noise;
use tessera_trace::{EntryKind::Forward, Linear, Model, Port, Role};

/// Simulates dualhead TP4 screen, seed, rescore, and fold on CPU.
fn sim_dualhead_tp(
    packed: &[u8],
    x: &[f32],
    v: usize,
    k: usize,
    rks: usize,
    gf: bool,
) -> (Vec<Vec<u32>>, Vec<u32>, Vec<usize>) {
    let (per, rows, estep, slack) = (v / rks, x.len() / k, err_step(), dot_slack(k));
    let ms = 1.0f32 / (1u32 << 22) as f32;
    let le16 = |b: &[u8], o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
    let edot = |b: &[u8], xr: &[f32], li: usize| -> f32 {
        (0..k).step_by(4).fold(0.0f32, |a, c| {
            (c..c + 4).rev().fold(a, |a, j| {
                f32::from(Bf16(le16(b, li * k * 2 + j * 2))).mul_add(xr[j], a)
            })
        })
    };
    let better = |val: f32, idx: u32, bv: &mut f32, bi: &mut u32| {
        if val > f32::NEG_INFINITY && (val > *bv || (val == *bv && idx < *bi)) {
            (*bv, *bi) = (val, idx);
        }
    };
    let mut shs = Vec::with_capacity(rks);
    let mut ups = vec![vec![0.0f32; rows * per]; rks];
    let mut sds = vec![vec![f32::NEG_INFINITY; rows]; rks];
    for rk in 0..rks {
        let sh = Int4Bf16.share(packed, [1, v, k], [rk * per, per]).unwrap();
        let parts = Int4Bf16.split(&sh).unwrap();
        let (bf, recs) = (parts[0].to_vec(), parts[1].to_vec());
        let wmax = f32::from_le_bytes(recs[8..12].try_into().unwrap());
        for r in 0..rows {
            let (xr, mut lv, mut li) = (&x[r * k..(r + 1) * k], f32::NEG_INFINITY, per as u32);
            for i in 0..per {
                let (mut dot, mut rad) = (0.0f32, 0.0f32);
                for rc in 0..k / RECORD {
                    let off = HEAD + (i * (k / RECORD) + rc) * RECORD_BYTES;
                    for g in 0..8 {
                        let sc = f32::from(F16(le16(&recs, off + 128 + g * 2)));
                        let xg = &xr[rc * RECORD + g * GROUP..][..GROUP];
                        let gd: f32 = (0..GROUP)
                            .map(|j| {
                                let b = recs[off + g * 16 + j / 2];
                                (f32::from((b >> (4 * (j % 2))) & 15) - 8.0) * xg[j]
                            })
                            .sum();
                        dot += sc * gd;
                        let e = f32::from(recs[off + 144 + g]) * sc.abs().max(ms) * estep;
                        rad += (e + wmax * slack) * xg.iter().map(|&z| z * z).sum::<f32>().sqrt();
                    }
                }
                ups[rk][r * per + i] = dot + rad;
                better(dot - rad, i as u32, &mut lv, &mut li);
            }
            let z0 = if (li as usize) < per && lv.is_finite() {
                edot(&bf, xr, li as usize)
            } else {
                f32::NEG_INFINITY
            };
            sds[rk][r] = seed_floor_exact(lv, z0);
        }
        shs.push(bf);
    }
    let mut lids = vec![vec![0u32; rows]; rks];
    let mut gids = vec![v as u32; rows];
    let mut resc = vec![0usize; rks];
    for r in 0..rows {
        let row_seeds: Vec<_> = (0..rks).map(|rk| sds[rk][r]).collect();
        let (gfl, xr) = (merge_global_floor(&row_seeds), &x[r * k..(r + 1) * k]);
        let (mut gv, mut gi) = (f32::NEG_INFINITY, v as u32);
        for rk in 0..rks {
            let fl = if gf { gfl } else { sds[rk][r] };
            let (mut bv, mut bi) = (f32::NEG_INFINITY, per as u32);
            for i in 0..per {
                if rescore_needed(ups[rk][r * per + i], fl) {
                    resc[rk] += 1;
                    better(edot(&shs[rk], xr, i), i as u32, &mut bv, &mut bi);
                }
            }
            let gid = if (bi as usize) < per {
                (rk * per) as u32 + bi
            } else {
                v as u32
            };
            lids[rk][r] = gid;
            better(bv, gid, &mut gv, &mut gi);
        }
        gids[r] = gi;
    }
    (lids, gids, resc)
}

#[test]
fn shard_topk_dualhead_tp4() {
    let (form, v, k, rks) = (named("int4_g32_bf16").unwrap(), 157_184, 4096, 4);
    let m = Model::new(vec![Dim::bounded(Rows, 64)]);
    let xty = TT::new(vec![Rows.into(), (k as u64).into()], F32);
    let wty = TT::new(vec![(v as u64).into(), (k as u64).into()], F32);
    let [x] = m.entry(
        Forward,
        [Port {
            role: Role::Logits,
            ty: xty,
        }],
    );
    let w = m.weight(&[Field("head".into())], wty);
    let g = m.finish([(Role::Tokens, &x.matmul(&Linear::of(w)).top_k(1u64))]);
    let pins = Pins::all(form);
    let sharded = shard(&g, &Parts::even(rks), &pins.shares(&g)).unwrap();
    let dev = Device::default()
        .on(Platform::preset("cuda", "sm_121").unwrap())
        .pinned(pins)
        .favoring("cuda_screened_head")
        .zoned(Cluster::mesh(rks, ZoneKind::Gpu))
        .ranked(vec![0, 1, 2, 3]);
    let (mut kn, mut dgf) = (Knobs::default(), dev.clone());
    kn.parse("dualhead:global_floor=1").unwrap();
    dgf.set_knobs(&kn);
    for r in 0..rks {
        let p_loc = lower(
            &sharded.graph,
            0,
            &[(Rows, 4)],
            &dev.clone().as_rank(r as u32),
        )
        .unwrap();
        let kl: Vec<_> = p_loc.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(kl.contains(&SK) && kl.contains(&SD));
        assert_eq!(kl.iter().filter(|&&n| n == "all_gather").count(), 1);
        let p_gf = lower(
            &sharded.graph,
            0,
            &[(Rows, 4)],
            &dgf.clone().as_rank(r as u32),
        )
        .unwrap();
        let kg: Vec<_> = p_gf.steps.iter().map(|s| s.kernel.name()).collect();
        let ags: Vec<_> = kg
            .iter()
            .enumerate()
            .filter(|&(_, &n)| n == "all_gather")
            .map(|(i, _)| i)
            .collect();
        let at = |s| kg.iter().position(|&x| x == s).unwrap();
        assert!(kg.contains(&SK) && ags.len() == 2 && at(SD) < ags[0]);
        assert!(ags[0] < at("cuda_dh_rescore") && at("cuda_dh_rescore") < ags[1]);
    }
    let (sv, sk, sper) = (8192usize, 256usize, 2048usize);
    let (mut w_ce, mut x_ce) = (vec![0.0f32; sv * sk], vec![0.0f32; sk]);
    (w_ce[0], x_ce[0]) = (8.0, 1.0);
    let p_ce = Int4Bf16.pack(&w_ce);
    let (loc_ce, glob_l, _) = sim_dualhead_tp(&p_ce, &x_ce, sv, sk, rks, false);
    let (loc_g, glob_g, res_g) = sim_dualhead_tp(&p_ce, &x_ce, sv, sk, rks, true);
    let expect_loc: Vec<_> = (0..rks).map(|r| vec![(r * sper) as u32]).collect();
    assert_eq!(loc_ce, expect_loc);
    assert_eq!(
        loc_g,
        vec![vec![0], vec![sv as u32], vec![sv as u32], vec![sv as u32]]
    );
    assert_eq!(
        (glob_l, glob_g, &res_g[1..]),
        (vec![0], vec![0], &[0, 0, 0][..])
    );
    let mut rng = Noise(19);
    let mut w_mr: Vec<f32> = (0..sv * sk)
        .map(|_| (rng.draw() * 64.0).round() / 256.0)
        .collect();
    for r in [0, sper + 17, 3 * sper + 5, 2 * sper + 9] {
        w_mr[r * sk..(r + 1) * sk].fill(0.0);
    }
    w_mr[0] = 6.0;
    w_mr[(sper + 17) * sk + 1] = 6.25;
    w_mr[(3 * sper + 5) * sk + 1] = 6.25;
    w_mr[(2 * sper + 9) * sk + 2] = 5.5;
    let mut x_mr = vec![0.0f32; 4 * sk];
    (x_mr[0], x_mr[sk + 1], x_mr[2 * sk + 2]) = (1.0, 1.0, 1.0);
    for c in 0..sk {
        x_mr[3 * sk + c] = (rng.draw() * 4.0).round() / 16.0;
    }
    let p_mr = Int4Bf16.pack(&w_mr);
    let (loc_mr, gl_mr, _) = sim_dualhead_tp(&p_mr, &x_mr, sv, sk, rks, false);
    let (_, gg_mr, _) = sim_dualhead_tp(&p_mr, &x_mr, sv, sk, rks, true);
    let odot = |row: usize, vi: usize| -> f32 {
        (0..sk).step_by(4).fold(0.0f32, |a, c| {
            (c..c + 4).rev().fold(a, |a, j| {
                f32::from(Bf16::from(w_mr[vi * sk + j])).mul_add(x_mr[row * sk + j], a)
            })
        })
    };
    for row in 0..4 {
        let (mut gv, mut gi) = (f32::NEG_INFINITY, sv as u32);
        for (rk, loc_rk) in loc_mr.iter().enumerate() {
            let (mut lv, mut li) = (f32::NEG_INFINITY, sv as u32);
            for i in 0..sper {
                let (gid, d) = ((rk * sper + i) as u32, odot(row, rk * sper + i));
                if d > lv || (d == lv && gid < li) {
                    (lv, li) = (d, gid);
                }
            }
            assert_eq!(loc_rk[row], li);
            if lv > gv || (lv == gv && li < gi) {
                (gv, gi) = (lv, li);
            }
        }
        assert_eq!((gl_mr[row], gg_mr[row]), (gi, gi));
    }
    assert_eq!(
        (gl_mr[1], gg_mr[1]),
        ((sper + 17) as u32, (sper + 17) as u32)
    );
    let mut x_nf = vec![0.0f32; sk];
    x_nf[0] = f32::NAN;
    let (_, gg_nf, res_nf) = sim_dualhead_tp(&p_ce, &x_nf, sv, sk, rks, true);
    assert!(gg_nf == [sv as u32] && res_nf.iter().all(|&c| c == sper));
}
