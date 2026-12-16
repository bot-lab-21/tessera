//! Pick, guard, knob, and CUDA parity tests for `cuda_dspark_shortlist`.

mod common;

use common::{de, pt, rs, wt};
use tessera_cuda_dflash::{SHORTLIST_ENTRIES as ALL, SHORTLIST_RULE as RULE};
use tessera_gpukit::{backend::Backend, platform::Platform};
use tessera_graph::{Act, DType, Dim, DimName::*, Graph};
use tessera_interp::{Tensor as IT, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::module::bare_bounds;
use tessera_lower::{Compute, Device, Pins, Plan, Settings, knob_faults, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Linear, Model, Role, Tensor, Vector};

fn case_graph(idx: usize) -> Graph {
    let (ef, u, f) = (EntryKind::Forward, DType::U32, DType::F32);
    if !(2..5).contains(&idx) {
        let (p, b, st, k, r, v) =
            [(2, 4, 4, 32, 32, 128), (1, 7, 7, 64, 64, 512)][usize::from(idx == 1)];
        let m = Model::new(vec![Dim::fixed(Vocab, v)]);
        let (w1, pb, pf, pu) = (
            wt(&m, "w1", &[v, r]),
            pt(&[p * b], u),
            pt(&[p * st, k], f),
            pt(&[p * st, k], u),
        );
        let gath = |cs: &Tensor| {
            let w2 = wt(&m, "w2", &[v, r]);
            rs(&w2.gather(&rs(cs, &[p * st * k])), &[p, st, k, r])
        };
        let (bt, w2s, bi, cands, g_in) = match idx {
            5 => {
                let [bt, bi, cs] = m.entry(ef, [pb, pf, pu]);
                let w2s = gath(&cs);
                (bt, w2s, bi, cs, None)
            }
            6 => {
                let [bt, bi, cs, g] = m.entry(ef, [pb, pf, pu, pt(&[p, 8], u)]);
                let w2s = gath(&cs);
                (bt, w2s, bi, cs, Some(g))
            }
            _ => {
                let [bt, w2i, bi, cs] = m.entry(ef, [pb, pt(&[p * st * k, r], f), pf, pu]);
                (bt, rs(&w2i, &[p, st, k, r]), bi, cs, None)
            }
        };
        let (b3, cf3) = (rs(&bi, &[p, st, k]), rs(&cands.cast(f), &[p, st, k]));
        let pm = cands.cast(f).shift(-((v - 1) as f32)).max(0.0).min(1.0);
        let pad3 = rs(&pm.scale(-1e30).scale(1e10), &[p, st, k]);
        let anc = rs(
            &rs(&w1.gather(&bt), &[p, b, r]).slice(1, 0u64, 1u64),
            &[p, r],
        );
        let (mut prev, mut toks) = (None::<Tensor>, Vec::new());
        for s in 0..st {
            let bs = rs(&b3.slice(1, s, 1u64), &[p, k]);
            let cs = rs(&cf3.slice(1, s, 1u64), &[p, k]);
            let ws = rs(&w2s.slice(1, s, 1u64), &[p, k, r]);
            let emb = prev
                .as_ref()
                .map_or_else(|| anc.clone(), |t| rs(&w1.gather(t), &[p, r]));
            let mut cur = bs.add(&rs(&rs(&emb, &[p, 1, r]).matmul_rows(&ws), &[p, k]));
            if idx == 1 {
                cur = cur.scale(0.9).scale(1.0 / 15.0).act(Act::Tanh).scale(15.0);
                cur = cur.add(&rs(&pad3.slice(1, s, 1u64), &[p, k]));
            }
            let tf = cs.take(&cur.top_k(1u64));
            prev = Some(tf.cast(u));
            toks.push(tf);
        }
        let cat = toks.into_iter().reduce(|a, b| a.concat(&b)).unwrap();
        let mut ids_f = cat.reshape(de(&[p * st]));
        if let Some(g) = g_in {
            let z0 = g.cast(f).slice(1, 0u64, 1u64).scale(0.0).expand(1, st);
            ids_f = ids_f.add(&z0.reshape(de(&[p * st])));
        }
        return m.finish([(Role::Tokens, &ids_f.cast(u))]);
    }
    if idx == 2 {
        let m = Model::new(vec![Dim::fixed(Vocab, 128), Dim::fixed(Hidden, 64)]);
        let [dr, bt, ids] = m.entry(ef, [pt(&[8, 64], f), pt(&[8], u), pt(&[8], u)]);
        let w1 = wt(&m, "w1", &[128, 32]);
        let proj = Linear::of(wt(&m, "proj", &[1, 96]));
        let bias = Vector::of(wt(&m, "bias", &[1]));
        let anc = rs(&bt.cast(f), &[2, 4]).slice(1, 0u64, 1u64);
        let tail = rs(&ids.cast(f), &[2, 4]).slice(1, 0u64, 3u64);
        let prev = rs(&anc.concat(&tail), &[8]).cast(u);
        let y = dr.concat(&w1.gather(&prev)).matmul(&proj).add_vector(&bias);
        return m.finish([(Role::Taps, &y.act(Act::Sigmoid).reshape(de(&[8])))]);
    }
    let sh = idx == 3;
    let (b, k, r, v, rows) = [(3, 32, 32, 128, 3), (4, 64, 64, 256, 1)][usize::from(sh)];
    let m = Model::new(vec![Dim::fixed(Vocab, v)]);
    let [par, bi, w2i] = m.entry(ef, [pt(&[b], u), pt(&[rows, k], f), pt(&[rows, k, r], f)]);
    let w1 = wt(&m, "w1", &[v, r]);
    let (base, w2) = if sh {
        (bi.expand(0, b), w2i.expand(0, b))
    } else {
        (bi, w2i)
    };
    let dot = rs(&w1.gather(&par), &[b, 1, r]).matmul_rows(&w2);
    let mut y = base.add(&rs(&dot, &[b, k]));
    if !sh {
        y = y.scale(0.85).scale(1.0 / 12.0).act(Act::Tanh).scale(12.0);
    }
    m.finish([(Role::Logits, &y)])
}

fn fv(s: &[usize], n: &mut Noise) -> IT {
    let len = s.iter().product::<usize>();
    IT::f32(s.to_vec(), (0..len).map(|_| n.draw() * 0.4).collect())
}
fn iv(s: &[usize], m: usize) -> IT {
    let len = s.iter().product::<usize>();
    IT::u32(
        s.to_vec(),
        (0..len).map(|i| ((i * 7 + 3) % m) as u32).collect(),
    )
}
fn exec(p: Plan, ws: &[IT], xs: &[IT], s: &Settings) -> IT {
    let mut r = open(p, s).unwrap();
    for (i, w) in ws.iter().enumerate() {
        r.load(i as u32, w.view()).unwrap();
    }
    let vs: Vec<_> = xs.iter().map(IT::view).collect();
    r.run(&vs).unwrap().pop().unwrap()
}

#[test]
fn dflash_shortlist_suite() {
    assert!(knob_faults().is_empty());
    assert_eq!(
        bare_bounds(include_str!("../src/dflash_shortlist.cu"), Backend::Cuda),
        0
    );
    let dev = |f| {
        let p = Platform::preset("cuda", "sm_121").unwrap();
        Device::default()
            .on(p)
            .pinned(Pins::default().activations(f))
            .with_compute(Compute::Bf16)
    };
    let lo = |g: &Graph, d: &Device| lower(g, 0, &[], d).unwrap();
    let has = |p: &Plan, e: &str| {
        p.steps
            .iter()
            .any(|s| s.rule == RULE && s.kernel.name() == e)
    };
    let no_r = |p: &Plan| p.steps.iter().all(|s| s.rule != RULE);
    let mut n = Noise(73);
    let mut f = |s: &[usize]| fv(s, &mut n);
    let mut b0 = f(&[8, 32]).floats().unwrap().to_vec();
    b0[32..64].fill(f32::NEG_INFINITY);
    b0[0] = f32::NAN;
    let mut b1: Vec<f32> = f(&[7, 64])
        .floats()
        .unwrap()
        .iter()
        .map(|&v| v - 5.0)
        .collect();
    let mut c1: Vec<u32> = (0..448).map(|i| ((i * 7 + 3) % 512) as u32).collect();
    (b1[0], c1[1], b1[1]) = (f32::NAN, 512, 9.0);
    b1[64..128].fill(f32::NEG_INFINITY);
    let x0 = vec![
        iv(&[8], 128),
        f(&[256, 32]),
        IT::f32(vec![8, 32], b0),
        iv(&[8, 32], 128),
    ];
    let x1 = vec![
        iv(&[7], 512),
        f(&[448, 64]),
        IT::f32(vec![7, 64], b1),
        IT::u32(vec![7, 64], c1),
    ];
    let x2 = vec![f(&[8, 64]), iv(&[8], 128), iv(&[8], 128)];
    let x3 = vec![iv(&[4], 256), f(&[1, 64]), f(&[1, 64, 64])];
    let x4 = vec![iv(&[3], 128), f(&[3, 32]), f(&[3, 32, 32])];
    let w2 = vec![f(&[128, 32]), f(&[1, 96]), IT::f32(vec![1], vec![0.15])];
    let data = [
        (0, ALL[0], true, vec![f(&[128, 32])], x0),
        (1, ALL[0], true, vec![f(&[512, 64])], x1),
        (2, ALL[1], false, w2, x2),
        (3, ALL[2], false, vec![f(&[256, 64])], x3),
        (4, ALL[2], false, vec![f(&[128, 32])], x4),
    ];
    let cudas: Vec<_> = runs()
        .into_iter()
        .filter(|s| s.gpu() == Some(Backend::Cuda))
        .collect();
    for (is_bf16, act) in [(true, BF16_FORM), (false, F32_FORM)] {
        let dev0 = dev(act);
        for (i, entry, is_u32, ws, xs) in &data {
            let g = case_graph(*i);
            assert!(has(&lo(&g, &dev0), entry), "case {i} (bf16={is_bf16})");
            let want = run(&g, ws, 0, xs).unwrap();
            for cfg in &cudas {
                let d = Device::guess(cfg)
                    .pinned(Pins::default().activations(act))
                    .with_compute(Compute::Bf16);
                let u = ALL.iter().fold(d.clone(), |acc, &e| acc.without(e));
                let (got, base) = (exec(lo(&g, &d), ws, xs, cfg), exec(lo(&g, &u), ws, xs, cfg));
                if *is_u32 {
                    assert_eq!(got.indices().unwrap(), base.indices().unwrap());
                    assert!(is_bf16 || got.indices().unwrap() == want[0].indices().unwrap());
                } else {
                    let tol = if is_bf16 { 3e-2 } else { 1e-4 };
                    let (gv, bv) = (got.view().to_f32().unwrap(), base.view().to_f32().unwrap());
                    assert!(max_abs_diff(&gv, &bv) <= tol);
                }
            }
        }
    }
    let (mut off, mut blk) = (dev(BF16_FORM), dev(BF16_FORM));
    off.knobs.parse("dspark_shortlist:enabled=0").unwrap();
    for s in [
        "walk_min_blocks=1",
        "conf_min_blocks=2",
        "branch_min_blocks=2",
        "walk_warps=32",
        "branch_warps=8",
        "branch_k_tile=32",
    ] {
        blk.knobs.parse(&format!("dspark_shortlist:{s}")).unwrap();
    }
    let ex = dev(BF16_FORM).with_compute(Compute::Exact);
    let (g0, g2, g3, gf, gg) = (
        case_graph(0),
        case_graph(2),
        case_graph(3),
        case_graph(5),
        case_graph(6),
    );
    assert!(no_r(&lo(&g0, &off)) && no_r(&lo(&g0, &ex)) && no_r(&lo(&g3, &ex)));
    assert!(
        has(&lo(&g0, &blk), ALL[0]) && has(&lo(&g2, &blk), ALL[1]) && has(&lo(&g3, &blk), ALL[2])
    );
    for (b, a) in [("metal", "applegpu_g15s"), ("rocm", "gfx942")] {
        let p = Platform::preset(b, a).unwrap();
        assert!(no_r(&lo(&g0, &Device::default().on(p))));
    }
    for act in [BF16_FORM, F32_FORM] {
        for ctas in [1, 4] {
            let mut d = dev(act);
            d.knobs
                .parse(&format!("dspark_shortlist:walk_ctas={ctas}"))
                .unwrap();
            let (pf, pg) = (lo(&gf, &d), lo(&gg, &d));
            assert!(pf.steps.len() == 1 && pf.steps[0].kernel.name() == ALL[0]);
            assert!(pg.steps.len() == 1 && pg.steps[0].kernel.name() == ALL[0]);
        }
    }
    if cudas.is_empty() {
        return;
    }
    let (w1, w2, bt, bi) = (f(&[128, 32]), f(&[128, 32]), iv(&[8], 128), f(&[8, 32]));
    let cv: Vec<u32> = (0..256)
        .map(|i| (((i / 32) * 13 + (i % 32) * 3) % 128) as u32)
        .collect();
    let (sd, mut gp) = (0x1234_5678_9abc_def0u64, vec![0u32; 16]);
    let (tb, ob, nb) = (
        0.6f32.to_bits(),
        1.0f32.to_bits(),
        f32::NEG_INFINITY.to_bits(),
    );
    gp[..8].copy_from_slice(&[sd as u32, (sd >> 32) as u32, 42, 0, tb, 0, ob, nb]);
    let (ws, xf) = (
        vec![w1.clone(), w2.clone()],
        vec![bt.clone(), bi.clone(), IT::u32(vec![8, 32], cv.clone())],
    );
    let w0 = run(&gf, &ws, 0, &xf).unwrap()[0].indices().unwrap();
    let (bti, w1f, w2f, bif) = (
        &bt.indices().unwrap(),
        w1.floats().unwrap(),
        w2.floats().unwrap(),
        bi.floats().unwrap(),
    );
    let mut wm = ref_gumbel_p0(bti, (w1f, w2f, bif), &cv, sd);
    wm.extend_from_slice(&w0[4..]);
    for cfg in &cudas {
        for ctas in [1, 4] {
            let mut d = Device::guess(cfg)
                .pinned(Pins::default().activations(F32_FORM))
                .with_compute(Compute::Bf16);
            d.knobs
                .parse(&format!("dspark_shortlist:walk_ctas={ctas}"))
                .unwrap();
            let pg = lo(&gg, &d);
            assert_eq!(exec(lo(&gf, &d), &ws, &xf, cfg).indices().unwrap(), w0);
            let mut xg = xf.clone();
            xg.push(IT::u32(vec![2, 8], vec![0; 16]));
            assert_eq!(exec(pg.clone(), &ws, &xg, cfg).indices().unwrap(), w0);
            xg[3] = IT::u32(vec![2, 8], gp.clone());
            assert_eq!(exec(pg, &ws, &xg, cfg).indices().unwrap(), wm);
        }
    }
}

#[allow(clippy::approx_constant)]
fn ref_gumbel_p0(bt: &[usize], w: (&[f32], &[f32], &[f32]), cs: &[u32], sd: u64) -> Vec<usize> {
    let ((w1, w2, b), mut prev, mut out, t) = (w, bt[0] as u32, Vec::with_capacity(4), 0.6f32);
    for s in 0..4 {
        let mut sc = [0.0f32; 32];
        for (j, slot) in sc.iter_mut().enumerate() {
            let (c, pr) = (cs[s * 32 + j] as usize * 32, prev as usize * 32);
            *slot = b[s * 32 + j] + (0..32).map(|x| w2[c + x] * w1[pr + x]).sum::<f32>();
        }
        let mv = sc.into_iter().fold(f32::NEG_INFINITY, f32::max);
        let kept: Vec<_> = (0..32).filter(|&j| sc[j] >= mv - 20.0 * t).collect();
        let lz = 32 - (kept.len().max(1) as u32).leading_zeros();
        let fsc = f32::from_bits((127 + (63 - lz)) << 23);
        let (mut bg, mut bi) = (f64::NEG_INFINITY, cs[s * 32 + kept[0]]);
        for j in kept {
            let (cid, v) = (cs[s * 32 + j], sc[j]);
            let x = ((v - mv) / t).max(-87.0);
            let n = (x * 1.442695 + 0.5).floor();
            let r = (x - n * 0.6933594) - n * -2.1219444e-4;
            let mut p = 1.9875691e-4 * r + 1.3981999e-3;
            for c in [8.333452e-3, 4.1665796e-2, 0.16666666, 0.5] {
                p = p * r + c;
            }
            let e = (p * (r * r) + r + 1.0) * f32::from_bits(((n as i32 + 127) as u32) << 23);
            let q = ((if v == mv { 1.0 } else { e }) * fsc) as u64;
            let (mut c, mut k) = ([cid, (42 + s) as u32, 0, 0], [sd as u32, (sd >> 32) as u32]);
            for _ in 0..10 {
                let p0 = u64::from(0xD251_1F53u32) * u64::from(c[0]);
                let p1 = u64::from(0xCD9E_8D57u32) * u64::from(c[2]);
                let (h0, h1) = (
                    (p1 >> 32) as u32 ^ c[1] ^ k[0],
                    (p0 >> 32) as u32 ^ c[3] ^ k[1],
                );
                c = [h0, p1 as u32, h1, p0 as u32];
                (k[0], k[1]) = (
                    k[0].wrapping_add(0x9E37_79B9),
                    k[1].wrapping_add(0xBB67_AE85),
                );
            }
            let bits = ((u64::from(c[0]) << 20) ^ (u64::from(c[1]) >> 12)) & ((1u64 << 52) - 1);
            let g = (q as f64).ln() - (-((bits as f64 + 0.5) / ((1u64 << 52) as f64)).ln()).ln();
            if q > 0 && (g > bg || (g == bg && cid < bi)) {
                (bg, bi) = (g, cid);
            }
        }
        out.push(bi as usize);
        prev = bi;
    }
    out
}
