//! End-to-end MLA tree-mask verification and snapshot KV compaction parity.

use tessera_engine::testing::{argmax_rows, open_engine, row};
use tessera_engine::{Engine, Error, Row};
use tessera_engine_hooks::sample::{Sampler, Sampling};
use tessera_engine_hooks::{Hooks, Pick, VerifyOut};
use tessera_graph::Graph;
use tessera_interp::Tensor;
use tessera_lower::form::F32_FORM;
use tessera_lower::{Pins, Recipe, Settings, kept};
use tessera_models::mla::{self, Config, RotatedMoe};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, weights};

fn make_meta(base: u32, parents: &[i32]) -> Vec<u32> {
    let mut masks = vec![0u64; parents.len()];
    for (i, &p) in parents.iter().enumerate() {
        let anc = if p < 0 { 0u64 } else { masks[p as usize] };
        masks[i] = anc | (1u64 << i);
    }
    let mut out = Vec::with_capacity(parents.len() * 3);
    for m in masks {
        out.extend_from_slice(&[base, m as u32, (m >> 32) as u32]);
    }
    out
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0f32, |acc, (&x, &y)| {
        assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
        acc.max((x - y).abs())
    })
}

fn check_sampled(tree_row: &[f32], ref_row: &[f32], tag: &str) {
    let diff = max_diff(ref_row, tree_row);
    let sm = |xs: &[f32]| -> Vec<f64> {
        let m = f64::from(xs.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        let ex: Vec<f64> = xs.iter().map(|&v| (f64::from(v) - m).exp()).collect();
        let z: f64 = ex.iter().sum();
        ex.into_iter().map(|v| v / z).collect()
    };
    let (p, q) = (sm(ref_row), sm(tree_row));
    let tvd = 0.5 * p.iter().zip(&q).map(|(x, y)| (x - y).abs()).sum::<f64>();
    let kl = p
        .iter()
        .zip(&q)
        .filter(|(x, _)| **x > 0.0)
        .map(|(&x, &y)| x * (x / y.max(f64::MIN_POSITIVE)).ln())
        .sum::<f64>()
        .max(0.0);
    assert!(
        diff <= 1e-4 && tvd <= 1e-5 && kl <= 1e-9,
        "{tag}: d={diff} tvd={tvd} kl={kl}"
    );
    for seed in 0u64..16 {
        let cfg = Sampling {
            temperature: 0.8,
            top_p: 0.95,
            seed: Some(seed),
            ..Default::default()
        };
        for g in [false, true] {
            let (mut st, mut sr) = (
                Sampler::new(cfg).with_gumbel(g),
                Sampler::new(cfg).with_gumbel(g),
            );
            assert_eq!(
                st.draw_row(&mut tree_row.to_vec(), None, &[]),
                sr.draw_row(&mut ref_row.to_vec(), None, &[]),
                "{tag}: s={seed} g={g}"
            );
        }
    }
}

fn rows_at(toks: &[u32], base: u32) -> Vec<Row> {
    toks.iter()
        .enumerate()
        .map(|(i, &t)| row(0, t, base + i as u32))
        .collect()
}

fn run_linear(
    (g, w, ctx): (&Graph, &[Tensor], usize),
    (recipe, settings): (&Recipe, &Settings),
    (prompt, branch): (&[u32], &[u32]),
) -> (Engine, Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut eng = open_engine(g, w, ctx, recipe, settings);
    eng.fill(&rows_at(prompt, 0)).unwrap();
    let base = prompt.len() as u32;
    let tw = eng.tap_width().unwrap();
    let (mut ls, mut ts) = (Vec::new(), Vec::new());
    for (d, &tok) in branch.iter().enumerate() {
        let r = [row(0, tok, base + d as u32)];
        let (l, _, t) = Hooks::logits_local(&mut eng, &r, &[0], true, false).unwrap();
        ls.push(l);
        ts.push(t.unwrap().into_host(eng.runner(), tw).unwrap());
    }
    (eng, ls, ts)
}

fn entry_of(g: &Graph, role: tessera_graph::Role) -> usize {
    g.entries
        .iter()
        .position(|e| {
            e.kind == tessera_graph::EntryKind::Step && e.inputs.iter().any(|p| p.role == role)
        })
        .unwrap()
}

fn run_tree_case(
    (g, w, ctx, tw): (&Graph, &[Tensor], usize, usize),
    (recipe, settings): (&Recipe, &Settings),
    (prompt, parents, depths, tokens): (&[u32], &[i32], &[u32], &[u32]),
    branches: &[&[usize]],
    check_top: bool,
) -> (Engine, Option<Engine>) {
    let base = prompt.len() as u32;
    let tr = rows_at(tokens, base);
    let rp: Vec<u32> = depths.iter().map(|&d| base + d).collect();
    let meta = make_meta(base, parents);
    let mut eng = open_engine(g, w, ctx, recipe, settings);
    assert!(Hooks::has_tree_verify(&eng));
    eng.fill(&rows_at(prompt, 0)).unwrap();
    let hp = vec![Pick::Host; tokens.len()];
    let (VerifyOut::Logits(tl, vocab), taps) =
        Hooks::step_tree_verify(&mut eng, &tr, &rp, &meta, &hp).unwrap()
    else {
        panic!("expected host logits");
    };
    let tt = taps.into_host(eng.runner(), tw).unwrap();
    assert_eq!(
        (tl.len(), tt.len()),
        (tokens.len() * vocab, tokens.len() * tw)
    );
    let mut ref0 = None;
    for (bi, &path) in branches.iter().enumerate() {
        let bt: Vec<u32> = path.iter().map(|&i| tokens[i]).collect();
        let (re, rl, rt) = run_linear((g, w, ctx), (recipe, settings), (prompt, &bt));
        for (d, &node) in path.iter().enumerate() {
            let tag = format!("n{}:{node}", tokens.len());
            check_sampled(&tl[node * vocab..(node + 1) * vocab], &rl[d], &tag);
            let te = max_diff(&tt[node * tw..(node + 1) * tw], &rt[d]);
            assert!(te <= 5e-4, "{tag} te={te}");
        }
        if bi == 0 {
            ref0 = Some(re);
        }
    }
    let path0 = branches[0];
    let mut keep = vec![false; tokens.len()];
    path0.iter().for_each(|&i| keep[i] = true);
    let src: Vec<u32> = path0.iter().map(|&i| base + i as u32).collect();
    let dst: Vec<u32> = (0..path0.len()).map(|i| base + i as u32).collect();
    let zeros = vec![0u32; path0.len()];
    if eng.stateful() {
        Hooks::commit_rows(&mut eng, &keep).unwrap();
    }
    Hooks::compact_kv(&mut eng, &zeros, &src, &dst).unwrap();
    let mut ref0 = ref0.unwrap();
    for (k, &tok) in [10u32, 15, 4].iter().enumerate() {
        let r = [row(0, tok, base + (path0.len() + k) as u32)];
        let ((gl, _), (wl, _)) = (eng.last_logits(&r).unwrap(), ref0.last_logits(&r).unwrap());
        check_sampled(&gl, &wl, &format!("f{}:{k}", tokens.len()));
    }
    let top_eng = check_top.then(|| {
        let mut top = open_engine(g, w, ctx, recipe, settings);
        top.fill(&rows_at(prompt, 0)).unwrap();
        let tp = vec![Pick::Top; tokens.len()];
        let (VerifyOut::Ids(tids), _) = top.step_tree_verify(&tr, &rp, &meta, &tp, false).unwrap()
        else {
            panic!("expected greedy ids");
        };
        assert_eq!(tids, argmax_rows(&tl, vocab));
        if top.stateful() {
            Hooks::commit_rows(&mut top, &keep).unwrap();
        }
        top.compact_kv(&zeros, &src, &dst).unwrap();
        top
    });
    (eng, top_eng)
}

fn check_tree_layout(settings: &Settings, layout: &'static dyn tessera_lower::kept::Layout) {
    let mut cfg = Config::glm53_small();
    cfg.stack.max_seqs = 1;
    cfg.stack.max_context = 32;
    cfg.stack.taps = vec![2];
    cfg.tree_verify = true;
    let g = mla::stepper::<RotatedMoe>(&cfg);
    let (w, ctx, tw) = (weights(&g, &mut Noise(19)), 32, cfg.stack.hidden as usize);
    let recipe = Recipe {
        pins: Pins::all(F32_FORM),
        kept: layout,
        ..Recipe::default()
    };
    let prompt = [3u32, 9, 4, 11, 2, 7];
    let (_, top) = run_tree_case(
        (&g, &w, ctx, tw),
        (&recipe, settings),
        (
            &prompt,
            &[-1, 0, 0, 1, 1, 2, 4],
            &[0, 1, 1, 2, 2, 2, 3],
            &[5, 12, 14, 1, 8, 6, 13],
        ),
        &[&[0, 1, 4, 6], &[0, 1, 3], &[0, 2, 5]],
        true,
    );
    let mut top = top.unwrap();
    assert!(top.compact_kv(&[], &[1], &[2]).is_err() && top.compact_kv(&[], &[], &[]).is_ok());
    cfg.tree_verify = false;
    let pg = mla::stepper::<RotatedMoe>(&cfg);
    let mut plain = open_engine(&pg, &weights(&pg, &mut Noise(23)), ctx, &recipe, settings);
    assert!(!plain.has_tree_verify() && plain.compact_kv(&[], &[], &[]).is_err());
}

#[test]
fn mla_tree_shards() {
    use tessera_graph::{
        MoeShard, Parts, Role, own_rows, own_rows_attn, shard_mode, split_batch, trim, verify,
    };
    let (parts, all) = (Parts::even(2), |_: u32, _: &[usize], _: usize, _: usize| {
        true
    });
    let diff = |b: &Graph, a: &Graph| {
        a.weights
            .iter()
            .zip(&b.weights)
            .filter(|(x, y)| x.ty.placement != y.ty.placement)
            .count()
    };
    let build = |c: &Config, host: bool| {
        if host {
            mla::stepper_host_embed::<RotatedMoe>(c)
        } else {
            mla::stepper::<RotatedMoe>(c)
        }
    };
    for (taps, host) in [(vec![], false), (vec![2], false), (vec![2], true)] {
        let mut cfg = Config::glm53_small();
        cfg.stack.taps = taps;
        let sh_base = shard_mode(&build(&cfg, host), &parts, &all, MoeShard::Ep).unwrap();
        let want = diff(&sh_base.graph, &own_rows_attn(&sh_base.graph).unwrap());
        assert!(want > 0);
        cfg.tree_verify = true;
        let g = build(&cfg, host);
        verify(&g).unwrap();
        let (tree_at, comp_at) = (entry_of(&g, Role::TreeMeta), entry_of(&g, Role::CompactSrc));
        assert!(tree_at > 0 && comp_at > tree_at);
        let tr = trim(&trim(&g, 0).unwrap(), tree_at).unwrap();
        for mode in [MoeShard::Tp, MoeShard::Ep] {
            let sh = shard_mode(&tr, &parts, &all, mode).unwrap();
            verify(&sh.graph).unwrap();
            if mode == MoeShard::Ep {
                verify(&own_rows(&sh.graph).unwrap()).unwrap();
                let oa = own_rows_attn(&sh.graph).unwrap();
                verify(&oa).unwrap();
                assert_eq!(diff(&sh.graph, &oa), want);
                let sp = split_batch(&sh.graph, 0).unwrap();
                let sp_oa = own_rows_attn(&sp).unwrap();
                verify(&sp_oa).unwrap();
                assert_eq!(diff(&sp, &sp_oa), want);
            }
        }
    }
}

#[test]
fn mla_tree_parity() {
    for settings in runs() {
        check_tree_layout(&settings, kept::DENSE);
        check_tree_layout(&settings, &kept::PAGED16);
    }
}

fn check_bailing_tree(settings: &Settings, layout: &'static dyn tessera_lower::kept::Layout) {
    use tessera_models::bailing::{self, Config as BConfig, RotatedMoe as BMoe};
    let mut cfg = BConfig::small();
    (cfg.base.stack.max_seqs, cfg.base.stack.max_context) = (1, 32);
    (cfg.base.stack.taps, cfg.base.tree_verify) = (vec![2], true);
    let g = bailing::stepper::<BMoe>(&cfg);
    let (w, ctx, tw) = (
        weights(&g, &mut Noise(37)),
        32,
        cfg.base.stack.hidden as usize,
    );
    let recipe = Recipe {
        pins: Pins::all(F32_FORM),
        kept: layout,
        ..Recipe::default()
    };
    let prompt = [3u32, 9, 4, 11, 2, 7];
    run_tree_case(
        (&g, &w, ctx, tw),
        (&recipe, settings),
        (
            &prompt,
            &[-1, 0, 0, 1, 1, 2, 4],
            &[0, 1, 1, 2, 2, 2, 3],
            &[5, 12, 14, 1, 8, 6, 13],
        ),
        &[&[0, 1, 4, 6], &[0, 1, 3], &[0, 2, 5]],
        false,
    );
    // True 10-node tree ending at deep child node 9.
    run_tree_case(
        (&g, &w, ctx, tw),
        (&recipe, settings),
        (
            &prompt,
            &[-1, 0, 0, 1, 1, 2, 4, 6, 3, 7],
            &[0, 1, 1, 2, 2, 2, 3, 4, 3, 5],
            &[5, 12, 14, 1, 8, 6, 13, 2, 9, 11],
        ),
        &[&[0, 1, 4, 6, 7, 9]],
        true,
    );
}

#[test]
fn bailing_tree_parity() {
    for settings in runs() {
        check_bailing_tree(&settings, kept::DENSE);
        check_bailing_tree(&settings, &kept::PAGED16);
    }
}

#[test]
fn bailing_tree_shards() {
    use tessera_graph::{MoeShard, Parts, Role, shard_mode, trim, verify};
    use tessera_models::bailing::{self, Config as BConfig, RotatedMoe as BMoe};
    let (parts, all) = (Parts::even(2), |_: u32, _: &[usize], _: usize, _: usize| {
        true
    });
    let mut cfg = BConfig::small();
    (cfg.base.stack.taps, cfg.base.tree_verify) = (vec![2], true);
    let g = bailing::stepper::<BMoe>(&cfg);
    verify(&g).unwrap();
    let (tree_at, comp_at) = (entry_of(&g, Role::TreeMeta), entry_of(&g, Role::CompactSrc));
    assert!(tree_at > 0 && comp_at > tree_at);
    let tr = trim(&trim(&g, 0).unwrap(), tree_at).unwrap();
    for mode in [MoeShard::Tp, MoeShard::Ep] {
        let sh = shard_mode(&tr, &parts, &all, mode).unwrap();
        verify(&sh.graph).unwrap();
    }
}

fn chain_args(base: u32, n: usize) -> (Vec<Row>, Vec<u32>, Vec<u32>, Vec<Pick>) {
    let toks: Vec<u32> = (0..n).map(|i| ((i % 13) + 1) as u32).collect();
    let parents: Vec<i32> = (0..n).map(|i| i as i32 - 1).collect();
    let rp: Vec<u32> = (0..n).map(|i| base + i as u32).collect();
    let meta = if n <= 64 {
        make_meta(base, &parents)
    } else {
        vec![0u32; n * 3]
    };
    (rows_at(&toks, base), rp, meta, vec![Pick::Top; n])
}

#[test]
fn tree_node_limits() {
    use tessera_models::bailing::{self, Config as BConfig, RotatedMoe as BMoe};
    let settings = runs().into_iter().next().unwrap();
    let recipe = Recipe {
        pins: Pins::all(F32_FORM),
        ..Recipe::default()
    };
    let (prompt, base) = ([3u32, 9, 4], 3u32);
    let check = |g: &Graph, ctx: usize, seed: u64, cap: usize| {
        let w = weights(g, &mut Noise(seed));
        let mut eng = open_engine(g, &w, ctx, &recipe, &settings);
        eng.fill(&rows_at(&prompt, 0)).unwrap();
        let (r_bad, rp_bad, m_bad, p_bad) = chain_args(base, cap + 1);
        assert!(matches!(
            eng.step_tree_verify(&r_bad, &rp_bad, &m_bad, &p_bad, false),
            Err(Error::Rows)
        ));
        let (r_ok, rp_ok, m_ok, p_ok) = chain_args(base, cap);
        assert!(
            eng.step_tree_verify(&r_ok, &rp_ok, &m_ok, &p_ok, false)
                .is_ok()
        );
    };
    let mut bcfg = BConfig::small();
    (
        bcfg.base.stack.max_seqs,
        bcfg.base.stack.max_context,
        bcfg.base.tree_verify,
    ) = (2, 48, true);
    let bg = bailing::stepper::<BMoe>(&bcfg);
    check(&bg, 48, 41, 32);
    // Reject cross-slot, DAG, bad-bit, and mismatched-base tree masks.
    let mut beng = open_engine(&bg, &weights(&bg, &mut Noise(41)), 48, &recipe, &settings);
    let bad_cases: [(&[Row], &[u32], &[u32]); 5] = [
        (&[row(0, 5, 0), row(1, 6, 1)], &[0, 1], &[0, 1, 0, 0, 3, 0]),
        (
            &[row(0, 5, 0), row(0, 6, 1), row(0, 7, 2), row(0, 8, 3)],
            &[0, 1, 1, 2],
            &[0, 1, 0, 0, 3, 0, 0, 5, 0, 0, 15, 0],
        ),
        (&[row(0, 5, 0)], &[0], &[0, 2, 0]),
        (
            &[row(0, 5, 0), row(0, 6, 1), row(0, 7, 2)],
            &[0, 1, 1],
            &[0, 1, 0, 0, 3, 0, 3, 5, 0],
        ),
        (
            &[row(0, 5, 0), row(0, 6, 1), row(0, 7, 5)],
            &[0, 1, 1],
            &[0, 1, 0, 0, 3, 0, 3, 5, 0],
        ),
    ];
    for (rs, rp, m) in bad_cases {
        let pk = vec![Pick::Top; rs.len()];
        assert!(matches!(
            beng.step_tree_verify(rs, rp, m, &pk, false),
            Err(Error::Rows)
        ));
    }
    let mut mcfg = Config::glm53_small();
    (
        mcfg.stack.max_seqs,
        mcfg.stack.max_context,
        mcfg.tree_verify,
    ) = (1, 80, true);
    check(&mla::stepper::<RotatedMoe>(&mcfg), 80, 43, 64);
}
