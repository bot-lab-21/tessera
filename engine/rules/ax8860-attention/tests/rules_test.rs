//! Runs the rules on the simulated chip.
use tessera_ax8860_attention as _;
use tessera_ax8860_axk::testutil::{Board, Parity, bf16_pins, device};
use tessera_ax8860_rows as _;
use tessera_graph::{DimName::*, Mask::*, *};
use tessera_interp::{Store, Tensor, run_kept as rk};
use tessera_lower::{Backend::Ax8860, Device, PEEK, Pins, Source::Fixed as F, Wants, kept, lower};
use tessera_rule_cases::testing::{qsa_spec, rope_tail as rt, sparse_index::*};
use tessera_testkit::{Noise, graphs::*, group_index::*, max_abs_diff as diff};
use tessera_trace::{EntryKind::*, Model, Norm, Role, Role::Logits, Weights};

const NS: [DimName; 6] = [Seqs, Heads, KvHeads, HeadDim, Hidden, Picks];
const TL: [f32; 4] = [1e7, f32::NAN, f32::INFINITY, -f32::INFINITY];
type Steps<'a> = &'a [(&'a [u32], &'a [u32], usize, usize)];
type Run = (Board, Store);

fn steps(mut p: Parity, first: Vec<[u32; 2]>, st: [u32; 3], at: [usize; 2], r: &[&str]) {
    let row = |i: usize| [i as u32 % 3, st[i % 3] + i as u32 / 3];
    let dups = [0, 1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 8];
    let tail = (st[0] < at[1] as u32)
        .then(|| [&dups[..], &[9]].map(|s| s.iter().map(|&i| row(i)).collect()));
    for ids in std::iter::once(first).chain(tail.into_iter().flatten()) {
        let sz = [(Rows, ids.len() as u64), (Context, at[1] as u64)];
        let (mut x, col) = (p.inputs(&sz), |i| u32t(ids.iter().map(|d| d[i]).collect()));
        (x[at[0] - 1], x[at[0]]) = (col(0), col(1));
        assert!(p.step(&sz, &x, r) < 0.005);
    }
}

#[test]
fn attends_whole_sequences() {
    let f = |(n, v)| Dim::fixed(n, v);
    let bs = [(Seqs, 2), (Rows, 64), (Context, 256)].map(|(n, v)| Dim::bounded(n, v));
    let ds = [&bs[..], &[(Heads, 4), (KvHeads, 2), (HeadDim, 64)].map(f)].concat();
    let r = "ax8860_forward_attention";
    let kv = floats([Seqs, Context, KvHeads, HeadDim]);
    let pts = [floats([Seqs, Rows, Heads, HeadDim]), kv.clone(), kv];
    let sz = |rows, keys| [(Seqs, 2), (Rows, rows), (Context, keys)];
    for (mk, bf, shapes) in [
        (Causal, false, &[(40, 40), (9, 200)][..]),
        (Bidirectional, false, &[(40, 40), (9, 200)][..]),
        (Within(4), false, &[(16, 16), (12, 12), (16, 136)][..]),
        (Back(4), true, &[(16, 16), (9, 136)][..]),
    ] {
        let m = Model::new(ds.clone());
        let [q, k, v] = m.entry(Forward, pts.clone());
        let g = m.finish([(Logits, &m.attend(mk, 0.125, [&q, &k, &v], None))]);
        let mut p = Parity::new(&g, if bf { bf16_pins() } else { Pins::default() });
        p.device.knobs.parse(&format!("{r}:products=1")).unwrap();
        assert!(mk != Within(4) || lower(&g, 0, &sz(20, 12), &p.device).is_err());
        for &(rows, keys) in shapes {
            let _ = (rows == 9).then(|| p.device.knobs.parse(&format!("{r}:max_rows=5")).unwrap());
            let (s, x) = (sz(rows, keys), p.inputs(&sz(rows, keys)));
            assert!(p.step(&s, &x, &[r]) < 0.005);
        }
    }
}

#[test]
fn attends_kept_rows() {
    let d = Dim::fixed;
    let m = Model::new(vec![Dim::bounded(Rows, 64), d(Heads, 5), d(HeadDim, 80)]);
    let pts = [floats([Rows, Heads, HeadDim]), ids([Rows]), ids([Rows])];
    let [x, _, at] = m.entry(Step, pts);
    let y = x.rms_norm(&Norm::declare(&m, &mut Vec::new(), &[HeadDim.into()]), 1e-6);
    let g = m.finish([(Logits, &y.rope(&at, 1e6, Pairs::Halves))]);
    let mut p = Parity::new(&g, Pins::default());
    p.device.knobs.parse("ax8860_rope:row_tile=1").unwrap();
    steps(p, vec![[0, 7]], [200_000; 3], [2, 256], &["ax8860_rope"]);
    let rules = ["ax8860_append", "ax8860_append", "ax8860_attention"];
    for (st, dims, ctx, pins, mask) in [
        ([1, 127, 1], [4, 1, 16], 144usize, bf16_pins(), Causal),
        ([1; 3], [2, 1, 400], 16, Pins::default(), Back(4)),
        ([8; 3], [2, 1, 32], 8, Pins::default(), Within(3)),
    ] {
        let mut g = gqa_attend_rows(&[Dim::bounded(Rows, 144)], dims, ctx as u64, 3);
        if let Op::Attend(a) = &mut g.nodes.last_mut().unwrap().op {
            a.mask = mask;
        }
        let (mut p, mut c) = (Parity::new(&g, pins), device(Pins::default()));
        p.device.knobs.parse("ax8860_attention:products=1").unwrap();
        p.device.knobs.parse("ax8860_append:check_rows=8").unwrap();
        let first = (0..3).flat_map(|i| (0..st[i]).map(move |t| [i as u32, t]));
        steps(p, first.collect(), st, [4, ctx], &rules);
        c.kept = kept::named("paged").unwrap();
        assert!(lower(&g, 0, &[(Rows, 4), (Context, 16)], &c).is_err());
    }
    let m = Model::new(vec![
        d(Seqs, 3),
        Dim::bounded(Context, 4096),
        d(Rows, 1),
        d(Hidden, 512),
    ]);
    let [x, s, p] = m.entry(Step, [floats([Rows, Hidden]), ids([Rows]), ids([Rows])]);
    let k = m.kept(TensorType::new(
        vec![Seqs.into(), Context.into(), Hidden.into()],
        DType::F32,
    ));
    let g = m.finish([(Logits, &x.append(&k, [&s, &p]))]);
    let bf = bf16_pins().weights;
    let dev = device(bf16_pins().kept(bf).outputs(bf));
    let pl = lower(&g, 0, &[(Rows, 1), (Context, 4096)], &dev).unwrap();
    let xv = Tensor::f32(
        vec![1, 512],
        (0..512).map(|i| ((i % 16) + 1) as f32 * 0.25).collect(),
    );
    let (s2, p64) = (
        Tensor::u32(vec![1], vec![2]),
        Tensor::u32(vec![1], vec![64]),
    );
    let raw = Board::default().run(&pl, &[], &[xv.clone(), s2, p64]);
    let got = pl.outputs[0].slot.form.unpack_all(&raw[0]);
    let at = (2 * 4096 + 64) * 512;
    assert_eq!(diff(&got[at..at + 512], xv.floats().unwrap()), 0.0);
}

fn same_ring(g: &Graph, d: &Device, hi: u64) {
    let lo = |n| lower(g, 0, &[(Rows, 1), (Context, n)], d).unwrap();
    let [a, b] = [lo(1024), lo(hi)].map(|mut r| r.steps.pop().unwrap().kernel);
    let s = (a.source(), b.source());
    assert!(matches!(s, (F { text: x, .. }, F { text: y, .. }) if x[Ax8860] == y[Ax8860]));
}

fn bf_inf(g: &Graph, ix: [usize; 2], on: bool, x: &mut [Tensor], rw: usize) -> Graph {
    let (mut p, t) = (g.clone(), if on { DType::Bf16 } else { DType::F32 });
    let _ = ix.map(|i| (p.entries[0].inputs[i].ty.dtype, p.nodes[i].ty.dtype) = (t, t));
    let w = |s: &mut [u8], i, f: f32| s[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    if !x.is_empty() {
        for (i, c) in x[ix[0]].bytes_mut().chunks_mut(rw * 4).enumerate() {
            let _ = (rw == 10 && i < 2).then(|| (0..6).for_each(|j| w(c, j, -2_097_152.0)));
            w(c, 1, f32::NEG_INFINITY);
            let _ = (rw == 10).then(|| (0..4).for_each(|j| w(c, 6 + j, TL[j])));
        }
        let _ = (rw == 10).then(|| (0..2).for_each(|j| w(x[ix[1]].bytes_mut(), j, -1e7)));
    }
    p
}

fn mla(dm: [u64; 6], mk: Mask, o: [u64; 4], bad: &str, sq: &[(&[u32], &[u32], &[u32])]) {
    let ([sv, bf0, sk0, r0], long) = (o, mk == Back(128));
    let (plain, rel, picked) = (bad == "raw", r0 > 0, r0 == 0 && dm[5] > 1);
    let (bf, sk) = (bf0 > 0 || long, sk0 > 0 || rel || long);
    let [mr, cx, rx] = [[4 + 8 * u64::from(picked), 24, 24], [16, 131_072, 200]][long as usize];
    let f = |a, b| floats([Rows, a, b]);
    let k4 = |x| floats([Seqs, Context, KvHeads, x]);
    let ds = [Dim::bounded(Rows, mr), Dim::bounded(Context, cx)].into_iter();
    let m = Model::new(ds.chain((0..6).map(|i| Dim::fixed(NS[i], dm[i]))).collect());
    let [a, b, v0] = [f(Heads, HeadDim), f(KvHeads, HeadDim), f(KvHeads, Hidden)];
    let (c, t) = (if plain { k4(Hidden) } else { v0 }, |x| m.kept(k4(x).ty));
    let [p0, p1, p2] = [ids([Rows]), ids([Rows]), ids([Rows, Picks])];
    let ps = [floats([Heads]), floats([Rows, Heads])][rel as usize].clone();
    let [q, k, v, s0, s1, pk, rb, s] = m.entry(Step, [a, b, c, p0, p1, p2, f(Heads, Picks), ps]);
    let (at, ks, lim) = ([&s0, &s1], picked.then_some(&pk), 7 + rel as usize);
    let va = if plain { v } else { v.append(&t(Hidden), at) };
    let ex = [sk.then_some(&s), rel.then_some(&rb)];
    let y = m.attend_rows_biased(mk, 0.125, [&q, &k.append(&t(HeadDim), at), &va], at, ks, ex);
    let g = m.finish([(Logits, &if sv > 0 { y.slice(2, 0u64, sv) } else { y })]);
    let (rw, gp) = (dm[5] as usize, bf_inf(&g, [6, 7], bf, &mut [], 1));
    let mut p = Parity::new(&g, if bf { bf16_pins() } else { Pins::default() });
    let knob = if long { "products=1" } else { "by_row=2" };
    p.device.knobs.parse(&format!("ax8860_mla:{knob}")).unwrap();
    let (mut b, mut pls) = (Run::default(), std::collections::HashMap::new());
    let ok = |a: &[f32], b: &[Tensor]| diff(&a[..b[0].len()], b[0].floats().unwrap()) < 0.02;
    let rg = |k: _| matches!(k, F { text, .. } if text[Ax8860].contains("context=7,"));
    for &(sl, ps, pk) in sq {
        let sz = [(Rows, sl.len() as u64), (Context, rx), (PEEK, 1)];
        let (mut x, pk9) = (p.inputs(&sz[..2]), pk == [9]);
        let lo = || lower(&gp, 0, &sz[..2 + usize::from(pk9)], &p.device).unwrap();
        let pl = pls.entry((sl.len(), pk9)).or_insert_with(lo);
        assert!(!(rel && mk != Causal) || pl.steps.iter().any(|s| rg(s.kernel.source())));
        pl.steps.truncate(pl.commit().start);
        (x[3], x[4]) = (u32t(sl.to_vec()), u32t(ps.to_vec()));
        let _ = (pk.len() > 1).then(|| x[5] = u32t(pk.to_vec()).reshaped(x[5].shape.clone()));
        let _ = rel.then(|| bf_inf(&g, [6, 7], false, &mut x, rw));
        let y = pl.outputs[0].slot.form.unpack_all(&b.0.run(pl, &[], &x)[0]);
        let k = sl.iter().position(|&s| s == u32::MAX).unwrap_or(sl.len());
        let cut = |t: &Tensor| t.pick([&[k], &t.shape[1..]].concat(), 0..t.len() * k / sl.len());
        x[..lim].iter_mut().for_each(|t| *t = cut(t));
        assert!(pk9 || ok(&y, &rk(&g, &[], &mut b.1, 0, &x).unwrap()));
    }
    let _ = long.then(|| same_ring(&g, &p.device, 131_072));
    let _ = (bad == "paged").then(|| p.device.kept = kept::named("paged").unwrap());
    assert!(bad.is_empty() || lower(&gp, 0, &[(Rows, 2), (Context, 24)], &p.device).is_err());
}

#[test]
fn attends_mla_rows() {
    let ps: Vec<Vec<u32>> = (0..11).map(|i| (i * 16..i * 16 + 16).collect()).collect();
    let (z, w, e, m) = (&[0u32; 4][..], &ps[0][..12], &[][..], u32::MAX);
    let (q, r, u) = (&w[4..8], &[2, 0, m, m][..], &[0, 4, 2, 3][..]);
    let b = [(z, &w[..4], e), (z, q, &[9]), (r, u, e), (z, &w[5..9], e)];
    let p12 = [&[1, m, m][..], &[0; 33]].concat();
    let c = [(&[0; 12][..], w, &p12[..]), (&[0], &[12], &[m, m, 2])];
    let mp = &[0, m, 0, 1, m, 2, 1, m][..];
    let cs = [(z, &w[..4], mp), (&[0], &[4], &[0, m])];
    let r2: Vec<_> = ps.iter().map(|v| (&[0u32; 16][..], &v[..], e)).collect();
    let w3 = [b[0], (z, q, e), (z, &w[8..12], e)];
    mla([4, 4, 1, 80, 80, 1], Causal, [64, 0, 0, 0], "", &b[..2]);
    mla([4, 4, 2, 48, 32, 1], Back(3), [16, 1, 1, 0], "", &b);
    mla([2, 4, 1, 48, 32, 3], Back(6), [0; 4], "paged", &c);
    mla([2, 4, 1, 48, 32, 2], Back(6), [0, 0, 1, 0], "", &cs);
    mla([4, 4, 2, 48, 32, 1], Back(3), [0; 4], "raw", &[]);
    mla([1, 4, 1, 32, 32, 1], Back(128), [0; 4], "", &r2);
    mla([2, 4, 2, 32, 32, 10], Causal, [0, 0, 0, 1], "", &b[..1]);
    mla([1, 2, 1, 32, 32, 160], Back(2), [0, 1, 0, 1], "", &w3);
    let fwd = |hd, cx, rw, mk| {
        let mut ds = vec![Dim::bounded(Rows, cx), Dim::bounded(Context, cx)];
        ds.extend((0..6).map(|i| Dim::fixed(NS[i], [1, hd, 1, 32, 32, rw][i])));
        let (m, kv) = (Model::new(ds), floats([Seqs, Context, KvHeads, HeadDim]));
        let r = |x| floats([Seqs, Rows, Heads, x]);
        let ps = floats([Seqs, Rows, Heads]);
        let [q, k, v, s, b] = m.entry(Forward, [r(HeadDim), kv.clone(), kv, ps, r(Picks)]);
        let y = m.attend_biased(mk, 0.125, [&q, &k, &v], None, [Some(&s), Some(&b)]);
        m.finish([(Logits, &y)])
    };
    let up = |g: &_, s: &_, u: &_, d: &_| tessera_lower::lower_upto(g, 0, Wants::ALL, s, u, d);
    let (d0, d1) = (device(Pins::default()), device(bf16_pins()));
    for (bf, mk, rw, qn, cx) in [(1, Back(5), 10, 4, 16), (0, Causal, 160, 2, 160)] {
        let (g, sz) = (fwd(2, cx, rw, mk), [(Rows, qn), (Context, cx)]);
        let mut p = Parity::new(&g, [&d0, &d1][bf].pins.clone());
        let mut x = p.inputs(&sz);
        let gp = bf_inf(&g, [4, 3], bf == 1, &mut x, rw as usize);
        p.planned = &gp;
        assert!(p.step(&sz, &x, &["ax8860_mla"]) < 0.005 && up(&gp, &sz, &[Context], &d1).is_err());
    }
    let gs = slot_bias_step([2, 1, 32], 16, 0.125, true);
    let sb = |sq, c| [(Seqs, sq), (Rows, sq * 3), (Context, c)];
    for (sq, cx, kv) in [(2, 3, 0), (1, 16, 0), (1, 3, 1), (1, 3, 2), (1, 3, 4)] {
        let [h, k, mc] = if kv > 0 { [8, kv, 3] } else { [2, 1, 16] };
        let mut g = slot_bias_step([h, k, 32], mc, 0.125, true);
        let u = &[Context][..usize::from(cx == 16)];
        let d = [&d0, &d1][usize::from(sq == 2)];
        if kv > 0 {
            let pt = ids([Rows, Picks]);
            g.dims.push(Dim::fixed(Picks, 3));
            g.entries[0].inputs.push(pt.clone());
            let id = push_node(&mut g, Op::Input { entry: 0, port: 6 }, vec![], pt.ty);
            let at = id.0 as usize;
            g.nodes.swap(at - 1, at);
            g.entries[0].outputs[0].node = id;
            g.nodes[at].args.insert(5, NodeId(at as u32 - 1));
            if let Op::Attend(a) = &mut g.nodes[at].op {
                a.picked = true;
            }
        }
        let (pl, mut b) = (up(&g, &sb(sq, cx), u, d).unwrap(), Board::default());
        let mut x = Parity::new(&g, d.pins.clone()).inputs(&sb(sq, 3));
        let (n, sl, pos) = (sq as usize * 3, [0, 0, 0, 1, 1, 1], [0, 1, 2, 0, 1, 2]);
        (x[3], x[4]) = (u32t(sl[..n].into()), u32t(pos[..n].into()));
        let _ = (kv > 0).then(|| x[6] = u32t(vec![0, m, m, 0, 1, m, 0, 2, 1]).reshaped(vec![3, 3]));
        let (mut xb, mut v) = (x.clone(), x[5].floats().unwrap().to_vec());
        v.extend(TL.iter().cycle().take(13));
        let _ = (!u.is_empty()).then(|| xb[5] = Tensor::f32(vec![1, 16, 1], v));
        let y = pl.outputs[0].slot.form.unpack_all(&b.run(&pl, &[], &xb)[0]);
        let w = rk(&g, &[], &mut Store::default(), 0, &x).unwrap();
        assert!(diff(&y, w[0].floats().unwrap()) < 0.005);
    }
    let (g5, s5) = (fwd(8, 2048, 160, Causal), [(Rows, 2048), (Context, 2048)]);
    assert!(up(&gs, &sb(2, 16), &[Context], &d1).is_err() && up(&g5, &s5, &[], &d1).is_err());
    let many = slot_bias_step([16, 1, 512], 512, 0.125, true);
    assert!(up(&many, &[(Seqs, 1), (Rows, 512), (Context, 512)], &[], &d1).is_ok());
}

fn run_rows(g: &Graph, pins: Pins, knob: &str, at: usize, steps: Steps) {
    let (mut p, mut b) = (Parity::new(g, pins), Run::default());
    p.device.knobs.parse(knob).unwrap();
    let w = vec![Tensor::f32(vec![32], vec![0.25; 32]); g.weights.len()];
    for &(sl, ps, acc, pk) in steps {
        let c = ps.iter().max().map_or(16, |&v| (v as u64 + 16) & !15);
        let sz = [(Seqs, 4), (Rows, sl.len() as u64), (Context, c), (PEEK, 1)];
        let mut x = p.inputs(&sz[..3]);
        (x[at], x[at + 1]) = (u32t(sl.to_vec()), u32t(ps.to_vec()));
        let (mut cl, mut xr) = (x.clone(), x.clone());
        for i in (0..at.min(4)).chain([at, at + 1]) {
            let cut = x[i].len() * acc / sl.len();
            cl[i] = x[i].pick([&[acc], &x[i].shape[1..]].concat(), 0..cut);
            let f = [f32::INFINITY, f32::NAN][i % 2].to_le_bytes();
            let bs = &mut xr[i].bytes_mut()[cut * 4..];
            let _ = (i < at).then(|| bs.chunks_mut(4).for_each(|c| c.copy_from_slice(&f)));
        }
        let mut pl = lower(g, 0, &sz[..3 + pk], &p.device).unwrap();
        let cm = pl.commit();
        let tail: Vec<_> = pl.steps.drain(cm.start..).take(cm.len()).collect();
        let raw = b.0.run(&pl, &w, [&xr, &x][pk]);
        if pk > 0 {
            pl.steps = tail;
            xr[at].bytes_mut()[acc * 4..].fill(0xff);
            b.0.run(&pl, &w, &xr);
        }
        let want = &rk(g, &w, &mut b.1, 0, &cl).unwrap()[0];
        let u = pl.outputs[0].slot.form.unpack_all(&raw[0]);
        assert!(match want.floats() {
            Ok(f) => diff(&u[..f.len()], f) < 1e-4,
            Err(_) => raw[0][..want.bytes().len()] == *want.bytes(),
        });
    }
}

fn dual_graph(seqs: u64, ctx: u64, d: u64, mode: u8) -> Graph {
    let rows = [4, ctx][usize::from(mode == 3)];
    let mut ds = vec![Dim::bounded(Rows, rows), Dim::bounded(Context, ctx)];
    ds.extend([(Seqs, seqs), (Heads, 4), (HeadDim, d), (Picks, 2)].map(|(n, v)| Dim::fixed(n, v)));
    let m = Model::new(ds);
    let pk = PoolKv {
        ratio: 2,
        eps: 1e-6,
        state: None,
    };
    let da = DualAttend {
        window: 4,
        ratio: 2,
        scale: 0.125,
        topk: 2,
        ragged: mode > 0,
        no_sinks: mode == 2,
    };
    let (pn, ph) = (floats([HeadDim]), floats([Heads]));
    let s4 = vec![Seqs.into(), Context.into(), 1u64.into(), HeadDim.into()];
    if mode == 0 {
        let pq = floats([Seqs, Context, Heads, HeadDim]);
        let pi = ids([Seqs, Context, Picks]);
        let c2 = floats([Seqs, Context, HeadDim]);
        let [q, kv, gt, nm, p, sk] = m.entry(Forward, [pq, c2.clone(), c2, pn, pi, ph]);
        let (swa, pl) = (kv.reshape(s4), m.pool_kv(pk, [&kv, &gt, &nm]));
        return m.finish([(Logits, &m.dual_attend(da, [&q, &swa, &pl, &p, &sk], None))]);
    }
    let (f2, r) = (|| floats([Rows, HeadDim]), || ids([Rows]));
    let mk = |v: Vec<DimExpr>| m.kept(TensorType::new(v, DType::F32));
    let k1 = mk(vec![Seqs.into(), 4u64.into(), HeadDim.into()]);
    if mode == 3 {
        let norm = Norm::declare(&m, &mut Vec::new(), &[HeadDim.into()]);
        let [kv, gt, sl, ps] = m.entry(Step, [f2(), f2(), r(), r()]);
        let y = m.pool_kv_rows(pk, [&kv, &gt, norm.stored()], [&sl, &ps], &k1);
        return m.finish([(Logits, &y)]);
    }
    let k2 = mk(vec![Seqs.into(), Context.into(), (d / 2).into()]);
    let pi = [ids([Rows, Picks]), floats([Rows, Heads])][usize::from(mode == 4)].clone();
    let pq = floats([Rows, Heads, HeadDim]);
    let [q, kv, gt, nm, p, sk, sl, ps] = m.entry(Step, [pq, f2(), f2(), pn, pi, ph, r(), r()]);
    let at = [&sl, &ps];
    let swa = kv.reshape(vec![Rows.into(), 1u64.into(), HeadDim.into()]);
    let swa = swa.append(&mk(s4), at);
    let cc = m.cache_comp(&k2, 2, &m.pool_kv_rows(pk, [&kv, &gt, &nm], at, &k1), at);
    let index = SparseIndex {
        ratio: 2,
        topk: 2,
        cand_topk: 0,
        block_size: 0,
        cand_off: 0,
        has_cand: false,
        ragged: true,
    };
    let picks = || m.sparse_index(index, [&q, &p, &cc], None, Some(at));
    let y = match mode {
        2 => m.dual_attend_plain(da, [&q, &swa, &cc, &p], Some(at)),
        4 => m.dual_attend(da, [&q, &swa, &cc, &picks(), &sk], Some(at)),
        _ => m.dual_attend(da, [&q, &swa, &cc, &p, &sk], Some(at)),
    };
    m.finish([(Logits, &y)])
}

#[test]
fn runs_dual_pool_comp() {
    let (r2, m) = (["ax8860_pool_kv", "ax8860_dual_attend"], u32::MAX);
    let r4 = ["ax8860_append", r2[0], "ax8860_cache_comp", r2[1]];
    let r5 = [r4[0], r4[1], r4[2], "ax8860_sparse_index", r4[3]];
    let cases = [
        (1, 4, 8, "by_key=0"),
        (2, 4, 16, "by_row=0 by_key=0"),
        (1, 1, 16, "max_cores=1 unit_work=1"),
        (4, 4, 16, "whole_bank=2 by_key=0"),
        (1, 4, 8, "by_key=2"),
        (2, 4, 16, "by_key=2 q_tile=1"),
    ];
    let s0: (&[u32], &[u32], &[u32]) = (&[0; 4], &[0, 1, 2, 3], &[0, m, 0, 1, 0, 1, 0, 1]);
    let s1: (&[u32], &[u32], &[u32]) = (&[2, 0, 1, 0], &[0, 4, 0, 5], &[0, m, 0, 1, 0, m, 0, 2]);
    let s3: (&[u32], &[u32], &[u32]) = (&[0; 4], &[6, 7, 8, 9], &[0, 1, 0, 2, 0, 2, 1, 3]);
    for (mode, sq, ctx, ks) in cases {
        let g = dual_graph(sq, ctx, 32, mode);
        let pins = [Pins::default(), bf16_pins()][usize::from(mode != 2)].clone();
        let mut p = Parity::new(&g, pins);
        for k in ks.split(' ') {
            p.device.knobs.parse(&format!("{}:{k}", r2[1])).unwrap();
        }
        p.device.knobs.parse("ax8860_pool_kv:row_tile=2").unwrap();
        let b = [s1, (&[0; 4], &[4, 5, 6, 7], s3.2)][usize::from(sq == 1)];
        let c = [(&[0][..], &[6][..], &[0, 2][..]), s3][usize::from(mode > 1 || sq == 1)];
        for &(sl, ps, pk) in &[s0, b, c] {
            let sz = [(Rows, sl.len() as u64), (Context, ctx)];
            let mut x = p.inputs(&sz);
            (x[6], x[7]) = (u32t(sl.to_vec()), u32t(ps.to_vec()));
            let _ = (mode != 4).then(|| x[4] = u32t(pk.to_vec()).reshaped(vec![sl.len(), 2]));
            assert!(p.step(&sz, &x, [&r4[..], &r5][usize::from(mode == 4)]) < 0.005);
        }
    }
    let (gf, gp) = (dual_graph(2, 5, 32, 0), dual_graph(4, 16, 32, 3));
    let mut pf = Parity::new(&gf, bf16_pins());
    let mut xf = pf.inputs(&[(Context, 5)]);
    xf[4] = u32t([0, m].repeat(10)).reshaped(vec![2, 5, 2]);
    assert!(pf.step(&[(Context, 5)], &xf, &r2) < 0.005);
    let rows: Steps = &[
        (&[0, m, 1, 3], &[0; 4], 2, 0),
        (&[0, 1, 0, 1], &[1, 0, 2, 1], 2, 1),
        (&[0, 1, 3, 3], &[2, 1, 0, 1], 4, 0),
        (&[0, 0, 1, 1], &[3, 0, 4, 5], 4, 0),
        (&[1, 1, 1, 1], &[2, 3, 0, 1], 4, 0),
        (&[0], &[0], 1, 0),
    ];
    run_rows(&gp, Pins::default(), "ax8860_pool_kv:max_cores=3", 2, rows);
    let fast: Steps = &[
        (&[2; 3], &[0, 1, 2], 3, 0),
        (&[2], &[3], 1, 0),
        (&[m], &[0], 1, 0),
        (&[1; 4], &[0, 1, 2, 3], 4, 1),
        (&[1; 4], &[4, 5, 0, 1], 4, 0),
        (&[1; 4], &[4, 0, 1, 2], 4, 0),
        (&[0, 0, 2, 2], &[4, 5, 0, 1], 4, 1),
        (&[2, 2, 0, 0], &[2, 3, 6, 7], 4, 0),
        (&[0; 4], &[1, 2, 3, 4], 4, 0),
        (&[0; 4], &[0, 1, 3, 4], 4, 0),
        (&[0, 1, 2, 3], &[2, 0, 0, 0], 4, 0),
        (&[3; 4], &[14, 15, 0, 1], 4, 0),
        (&[3; 4], &[8_388_606, 8_388_607, 8_388_608, 8_388_609], 4, 0),
        (&[2, 0, 1, 2], &[4, 0, 4, 5], 2, 1),
        (&[m; 4], &[0; 4], 4, 0),
        (&[2, 1, 2, 1], &[5, 4, 6, 5], 4, 0),
    ];
    run_rows(&gp, Pins::default(), "ax8860_pool_kv:fast_batch=3", 2, fast);
    let mut pb = Parity::new(&gp, bf16_pins());
    for k in ["fast_batch=4", "group_batch=1", "max_cores=1"] {
        pb.device
            .knobs
            .parse(&format!("ax8860_pool_kv:{k}"))
            .unwrap();
    }
    let (mut dev, sz) = (device(Pins::default()), [(Rows, 4), (Context, 16)]);
    let mut xb = pb.inputs(&sz);
    (xb[2], xb[3]) = (u32t(vec![1; 4]), u32t(vec![0, 1, 2, 3]));
    assert!(pb.step(&sz, &xb, &[r2[0]]) < 0.005);
    type NfStep<'a> = (&'a [u32], &'a [u32], Option<(usize, f32)>, u32);
    let w32 = [Tensor::f32(vec![32], vec![0.25; 32])];
    let check_nf = |g: &Graph, sz: &[(DimName, u64)], kb: &str, steps: &[NfStep<'_>]| {
        let mut p = Parity::new(g, Pins::default());
        let (mut st, mut bd) = (Store::default(), Board::default());
        let _ = (!kb.is_empty()).then(|| p.device.knobs.parse(kb).unwrap());
        let pl = lower(g, 0, sz, &p.device).unwrap();
        for &(sl, ps, bad, ok) in steps {
            let mut x = p.inputs(sz);
            (x[2], x[3]) = (u32t(sl.to_vec()), u32t(ps.to_vec()));
            if let Some((at, val)) = bad {
                for t in x.iter_mut().take(2) {
                    let mut v = t.floats().unwrap().to_vec();
                    v[at * 32..(at + 1) * 32].fill(val);
                    *t = Tensor::f32(vec![sl.len(), 32], v);
                }
            }
            let (raw, rw) = (bd.run(&pl, &w32, &x), rk(g, &w32, &mut st, 0, &x).unwrap());
            let (got, want) = (
                pl.outputs[0].slot.form.unpack_all(&raw[0]),
                rw[0].floats().unwrap(),
            );
            for (i, &s) in sl.iter().enumerate() {
                if s == ok && bad.is_none_or(|(a, _)| sl[a] != ok) {
                    let (a, b) = (&got[i * 32..(i + 1) * 32], &want[i * 32..(i + 1) * 32]);
                    assert!(a.iter().all(|v| v.is_finite()) && diff(a, b) < 1e-4);
                }
            }
        }
    };
    // Non-finite rows must not pollute other slots or state.
    let fb4 = "ax8860_pool_kv:fast_batch=4";
    for (sl, ps) in [([0, 0, 1, 1], [0, 1, 0, 1]), ([0, 1, 0, 1], [0, 0, 1, 1])] {
        check_nf(&gp, &sz, fb4, &[(&sl, &ps, Some((0, f32::INFINITY)), 1)]);
    }
    let (gs, sz2) = (dual_graph(1, 20, 32, 3), [(Rows, 2), (Context, 20)]);
    for bad in [f32::NEG_INFINITY, f32::NAN] {
        let a: NfStep = (&[0, 1], &[1000, 2], Some((1, bad)), 0);
        let b: NfStep = (&[0, 1], &[2000, 0], None, 0);
        check_nf(&gs, &sz2, "", &[a, b]);
    }
    let p16: Vec<u32> = (1..17).collect();
    let s19 = [0, m, 0, 0, 0, 0, m, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let p19 = [5, 0, 4, 3, 2, 1, 0, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7];
    let solo: Steps = &[
        (&[0; 3], &[0, 1, 2], 3, 0),
        (&[0; 8], &[3, 4, 5, 6, 7, 8, 9, 10], 8, 0),
        (&[0; 16], &p16, 16, 0),
        (&[0], &[17], 1, 0),
        (&s19, &p19, 19, 0),
    ];
    run_rows(&gs, Pins::default(), "ax8860_pool_kv:row_tile=8", 2, solo);
    let s17 = [0, 1, 2, 2, 1, 3, 3, 3, 1, 2, 4, 3, 3, 4, 3, 3, 2];
    let p17 = [
        2000, 2, 0, 0, 0, 1, 0, 0, 1001, 2002, 0, 1, 2000, 1, 0, 2, 0,
    ];
    let (gm, k1) = (dual_graph(4, 20, 32, 3), "ax8860_pool_kv:max_cores=1");
    run_rows(&gm, Pins::default(), k1, 2, &[(&s17, &p17, 17, 0)]);
    same_ring(&dual_graph(1, 1_048_576, 32, 1), &dev, 1_048_576);
    assert!(lower(&dual_graph(2, 16, 24, 3), 0, &sz, &dev).is_err());
    dev.kept = kept::named("paged").unwrap();
    assert!(lower(&dual_graph(2, 16, 32, 1), 0, &sz, &dev).is_err());
}

#[test]
fn loops_over_many_rows() {
    let ds = [(Rows, 36), (Context, 256)].map(|(n, v)| Dim::bounded(n, v));
    let fixed = [(Seqs, 3), (Heads, 4), (KvHeads, 2), (HeadDim, 32)];
    let m = Model::new([&ds[..], &fixed.map(|(n, v)| Dim::fixed(n, v))].concat());
    let f = |a: DimName| floats([Rows, a, HeadDim]);
    let (kv, r) = (floats([Seqs, Context, KvHeads, HeadDim]).ty, ids([Rows]));
    let ports = [
        f(Heads),
        f(KvHeads),
        f(KvHeads),
        r.clone(),
        r,
        floats([Heads]),
    ];
    let [q, k, v, sl, ps, sk] = m.entry(Step, ports);
    let at = [&sl, &ps];
    let [k, v] = [&k, &v].map(|x| x.append(&m.kept(kv.clone()), at));
    let y = m.attend_rows_biased(Back(5), 0.125, [&q, &k, &v], at, None, [Some(&sk), None]);
    let plain = m.finish([(Logits, &y)]);
    let mut picked = dual_graph(3, 256, 32, 4);
    picked.dims[0] = ds[0];
    let (a, b) = ("ax8860_append", "ax8860_mla");
    let dual = [
        a,
        "ax8860_pool_kv",
        "ax8860_cache_comp",
        "ax8860_sparse_index",
    ];
    let dual = [&dual[..], &["ax8860_dual_attend"]].concat();
    for (g, port, rules) in [(&plain, 3, &[a, a, b][..]), (&picked, 6, &dual)] {
        for (pins, knobs) in [
            (Pins::default(), ["looped=2", "max_cores=1"]),
            (bf16_pins(), ["looped=2", "rows=4"]),
        ] {
            let mut p = Parity::new(g, pins);
            for knob in knobs {
                let knob = format!("ax8860_attend_chunk:{knob}");
                p.device.knobs.parse(&knob).unwrap();
            }
            for first in [0, 12] {
                let sz = [(Rows, 36), (Context, 256)];
                let mut x = p.inputs(&sz);
                x[port] = u32t((0..36).map(|i| i % 3).collect());
                x[port + 1] = u32t((0..36).map(|i| first + i / 3).collect());
                assert!(p.step(&sz, &x, rules) < 0.005);
            }
        }
    }
}

fn pre(mut g: Graph, q: u32, p: u32) -> Graph {
    let (n, ty) = (g.nodes.len() - 1, g.nodes[q as usize].ty.clone());
    let mut gr = partial_rope(&[Dim::bounded(Seqs, 1), Dim::bounded(Rows, 4)], 64);
    let op = gr.nodes.pop().unwrap().op;
    let r = push_node(&mut g, op, vec![NodeId(q), NodeId(p)], ty);
    g.nodes.swap(n, r.0 as usize);
    (g.entries[0].outputs[0].node, g.nodes[r.0 as usize].args[0]) = (r, NodeId(n as u32));
    g
}

#[test]
fn runs_rope_qsa_group() {
    let (mut dev, d) = (device(Pins::default()), Dim::fixed);
    let s3 = |a, b, c| [(Seqs, a), (Rows, b), (Context, c)];
    let pq = floats([Seqs, Context, Heads, HeadDim]);
    let lo = |g: &Graph, s: &[(DimName, u64)], d: &Device| lower(g, 0, s, d).is_ok();
    for (w, pins, most) in [
        (16, Pins::default(), 2e-6),
        (32, bf16_pins(), 5e-3),
        (24, bf16_pins(), 5e-3),
    ] {
        let md = Model::new(vec![d(Seqs, 1), d(Rows, 4), d(Heads, 2), d(HeadDim, w)]);
        let pts = [floats([Seqs, Rows, Heads, HeadDim]), ids([Seqs, Rows])];
        let [x, at] = md.entry(Forward, pts);
        let g = md.finish([(Logits, &x.rope_part(&at, 1e4, Pairs::Adjacent, 8))]);
        let mut pa = Parity::new(&g, pins);
        if w == 32 {
            pa.device
                .knobs
                .parse("ax8860_rope_adj:max_cores=1")
                .unwrap();
            pa.device.knobs.parse("ax8860_rope_adj:row_tile=2").unwrap();
        }
        let mut x = pa.inputs(&[]);
        x[1] = Tensor::u32(vec![1, 4], vec![0, 300, 131_071, (1 << 24) - 1]);
        assert_eq!(lo(&g, &[], &pa.device), w != 24);
        assert!(w == 24 || pa.step(&[], &x, &["ax8860_rope_adj"]) < most);
    }
    let mut q = qsa_spec(4, 32, Some(16), [4, 4, 8]);
    (q.heads, q.dim, q.block_cache) = (2, 32, true);
    let (gq, mut bp) = (pre(qsa_index(&q), 1, 4), bf16_pins());
    bp.kept = bp.activations;
    let qs: Steps = &[
        (&[0, 0, 0, 0, 1, 1, 1, 1], &[0, 1, 2, 3, 0, 1, 2, 3], 8, 0),
        (&[0; 4], &[4, 5, 6, 7], 2, 1),
        (&[0, 0, 1, 1, 1, 1], &[6, 7, 4, 5, 6, 7], 6, 0),
    ];
    run_rows(&gq, Pins::default(), "ax8860_qsa:max_cores=2", 2, qs);
    run_rows(&gq, bp, "ax8860_qsa:max_cores=3", 2, qs);
    (q.context, q.max_rows, q.budget, q.block_cache) = (12, None, 4, false);
    let (gqf, szf) = (qsa_index(&q), [(Seqs, 2), (Context, 12)]);
    let mut pf = Parity::new(&gqf, bf16_pins());
    let xf = pf.inputs(&szf);
    assert_eq!(pf.step(&szf, &xf, &["ax8860_qsa"]), 0.0);
    (q.seqs, q.context, q.max_rows) = (1, 256, Some(256));
    (q.dim, q.compress, q.budget, q.block_cache) = (64, 8, 200, true);
    let gl = qsa_index(&q);
    let mut pl = Parity::new(&gl, Pins::default());
    for at in [0..200, 200..233, 233..234] {
        let sz = s3(1, at.len() as u64, 256);
        let mut x = pl.inputs(&sz);
        (x[2], x[3]) = (u32t(vec![0; at.len()]), u32t(at.collect()));
        assert_eq!(pl.step(&sz, &x, &["ax8860_append", "ax8860_qsa"]), 0.0);
    }
    let mut gs = GroupStep {
        heads: 2,
        dim: 32,
        seqs: 4,
        max_rows: 128,
        context: 128,
        ratio: 4,
        rope: 16,
        group_topk: 4,
        cand_topk: 16,
    };
    let ggi = pre(group_step(&gs), 0, 7);
    let (p0, p1): (Vec<u32>, Vec<u32>) = ((0..16).collect(), (16..32).collect());
    let rows: Steps = &[
        (&[0, 0, 0, 0, 0, 1, 1, 1], &[0, 1, 2, 3, 4, 0, 1, 2], 5, 0),
        (&[0; 4], &[5, 6, 7, 8], 1, 1),
        (&[0, 0, 0, 1], &[6, 7, 8, 0], 3, 0),
        (&[1; 16], &p0, 16, 0),
        (&[1; 16], &p1, 16, 0),
    ];
    let k = "ax8860_group_index:max_cores=4";
    run_rows(&ggi, Pins::default(), k, 6, rows);
    let ds = [d(Seqs, 2), d(Context, 16), d(Heads, 2), d(HeadDim, 32)];
    let mf = Model::new([&ds[..], &[d(KvHeads, 4), d(Picks, 2)]].concat());
    let (mut c, pk) = (csa_config(), || floats([Seqs, Context, HeadDim]));
    (c.rope, c.group_topk, c.candidate_topk) = (16, 2, 8);
    c.include_complete_cur = false;
    let ph = floats([Seqs, Context, Heads]);
    let (pa, pn) = (floats([KvHeads, HeadDim]), floats([Picks, HeadDim]));
    let ps = mf.entry(Forward, [pq, ph, pk(), pk(), pa, pn, ids([Seqs, Context])]);
    let ggif = mf.finish([(Role::Tokens, &mf.group_index(c, ps.each_ref()))]);
    let mut pf = Parity::new(&ggif, bf16_pins());
    let mut xgf = pf.inputs(&[]);
    xgf[6] = Tensor::u32(vec![2, 16], (0..16u32).chain(0..16u32).collect());
    assert_eq!(pf.step(&[], &xgf, &["ax8860_group_index"]), 0.0);
    (gs.group_topk, gs.cand_topk) = (32, 128);
    let (gf, p32): (_, Vec<u32>) = (group_step(&gs), (0..32).collect());
    run_rows(&gf, Pins::default(), k, 6, &[(&[0; 32], &p32, 32, 0)]);
    (gs.heads, gs.dim, gs.seqs, gs.context) = (16, 128, 1, 4096);
    (gs.rope, gs.group_topk, gs.cand_topk) = (64, 513, 2052);
    let (glg, ms) = (group_step(&gs), [1, 16, 32, 64, 128]);
    for c in [1024, 2048, 4096] {
        assert!(ms.iter().all(|&m| lo(&glg, &s3(1, m, c), &dev)));
    }
    dev.kept = kept::named("paged").unwrap();
    assert!(!lo(&ggi, &s3(2, 2, 32), &dev) && !lo(&gq, &s3(2, 2, 16), &dev));
    // Fused leading partial RoPE with slice, norm, and append.
    type T = tessera_trace::Tensor;
    let nr = |x: &T, w: &T, ps: &T, rot: u64, dim: u64| {
        let (r, g) = (
            x.rms(1e-6),
            w.reshape(vec![1u64.into(), 1u64.into(), HeadDim.into()]),
        );
        let n = if rot > 128 {
            x.clone()
        } else {
            r.add(&r.mul(&g.expand(0, Rows).expand(1, Heads)))
        };
        n.slice(2, 0u64, rot)
            .rope(ps, 1e6, Pairs::Halves)
            .concat(&n.slice(2, rot, dim - rot))
    };
    for (m1, rows, dim, hid, rot, pos) in [
        (true, 8u64, 128u64, 256u64, 64u64, (0..8).collect()),
        (false, 4, 128, 640, 64, vec![0, 7, 128, 300]),
        (true, 4, 256, 320, 192, vec![1, 5, 19, 42]),
    ] {
        let m = Model::new(vec![
            d(Rows, rows),
            d(Heads, 4),
            d(Hidden, hid),
            d(HeadDim, dim),
        ]);
        let ty = if m1 {
            floats([Rows, Heads, Hidden])
        } else {
            floats([Rows, Hidden])
        };
        let [x, w, ps] = m.entry(Forward, [ty, floats([HeadDim]), ids([Rows])]);
        let s = if m1 {
            x.slice(2, 0u64, dim)
        } else {
            x.slice(1, 0u64, 512u64)
                .reshape(vec![Rows.into(), Heads.into(), HeadDim.into()])
        };
        let g = m.finish([(Logits, &nr(&s, &w, &ps, rot, dim))]);
        let mut p = Parity::new(&g, bf16_pins());
        let pl = lower(&g, 0, &[], &p.device).unwrap();
        assert!(rot <= 128 || pl.steps[0].kernel.name() == "ax8860_slice_rope_part");
        let mut ins = p.inputs(&[]);
        ins[2] = u32t(pos);
        assert!(p.step(&[], &ins, &["ax8860_rope_part"]) < 5e-2);
    }
    let mk = |app: bool| {
        let ds = vec![
            d(Seqs, 2),
            Dim::bounded(Rows, 36),
            Dim::bounded(Context, 16),
            d(Heads, 2),
            d(HeadDim, 128),
        ];
        let m = Model::new(ds);
        let [x, w, sl, ps] = m.entry(
            Forward,
            [
                floats([Rows, Heads, HeadDim]),
                floats([HeadDim]),
                ids([Rows]),
                ids([Rows]),
            ],
        );
        let r = nr(&x, &w, &ps, 64, 128);
        let out = if app {
            r.append(
                &m.kept(floats([Seqs, Context, Heads, HeadDim]).ty),
                [&sl, &ps],
            )
        } else {
            r
        };
        m.finish([(Logits, &out)])
    };
    let (g_app, g_ref) = (mk(true), mk(false));
    let mut p_ref = Parity::new(&g_ref, bf16_pins());
    for (ring, sl, ps) in [
        (true, 1u32, 21u32),
        (true, u32::MAX, 5),
        (false, 0, 3),
        (false, u32::MAX, 3),
    ] {
        let sz = [(Rows, 1), (Context, 16)];
        let mut dev = device(bf16_pins().kept(bf16_pins().weights));
        let _ = ring.then(|| dev.kept = kept::named("ring").unwrap());
        let pl = lower(&g_app, 0, &sz, &dev).unwrap();
        assert_eq!(
            pl.steps.iter().map(|s| s.rule).collect::<Vec<_>>(),
            vec!["ax8860_rope_part"]
        );
        let mut ins = p_ref.inputs(&sz);
        (ins[2], ins[3]) = (u32t(vec![sl]), u32t(vec![ps]));
        let got = pl.outputs[0]
            .slot
            .form
            .unpack_all(&Board::default().run(&pl, &[], &ins)[0]);
        let want = tessera_interp::run(&g_ref, &[], 0, &ins).unwrap()[0]
            .floats()
            .unwrap()
            .to_vec();
        let mut expect = vec![0.0f32; 2 * 16 * 256];
        if sl < 2 && (ring || ps < 16) {
            let dst = (sl as usize * 16 + if ring { ps % 16 } else { ps } as usize) * 256;
            expect[dst..dst + 256].copy_from_slice(&want[..256]);
        }
        assert!(diff(&got, &expect) < 5e-2, "ring={ring} sl={sl}");
    }
}

#[test]
fn runs_sparse_index() {
    let one = Case::dense(6).dims(2, 16).ratio(2).ctopk(2).bs(1);
    let many = Case::ragged(600, 16).seqs(2).dims(4, 32).ctopk(8);
    let few = Case::cand(64, &[u32::MAX, 3, 1, 7]).ratio(2).dims(2, 16);
    let (many, few) = (
        many.bad(true, true).bf16(false),
        few.rows(16).kind(Kind::Negative),
    );
    // All cores share the spans of the long row.
    let long = Case::ragged(3600, 1).dims(2, 16).ctopk(20).bf16(false);
    for (case, cores) in [(one, 4), (many, 2), (few, 3), (long, 4)] {
        let ((mut g, mut x, sz), mut r) = (build(&case), vec!["ax8860_sparse_index"]);
        if cores == 2 {
            for (t, a, b, c) in [(0, 0, 1920, 1), (1, 0, 60, 1), (2, 19_168, 38_368, 37_728)] {
                let mut v = x[t].floats().unwrap().to_vec();
                (v[a], v[b], v[c]) = (f32::NAN, f32::INFINITY, 9e9);
                x[t] = Tensor::f32(x[t].shape.clone(), v);
            }
            // A second index reads the blocks of the first.
            let src = g.entries[0].outputs[0].node;
            let mut n = g.nodes[src.0 as usize].clone();
            if let Op::SparseIndex(c) = &mut n.op {
                (c.cand_off, c.cand_topk, c.has_cand) = (512, 0, true);
            }
            n.args.insert(3, src);
            let ty = TensorType::new(vec![DimExpr::from(Rows), 512u64.into()], DType::U32);
            let (role, node) = (Role::Tokens, push_node(&mut g, n.op, n.args, ty));
            g.entries[0].outputs.push(Output { role, node });
            r = vec!["ax8860_append", r[0], r[0]];
        } else if cores == 3 {
            let at = g.nodes.iter().position(|n| n.op == Op::Append(0)).unwrap();
            g.nodes[at].op = Op::CacheComp(CacheComp { kept: 0, ratio: 2 });
            let port = g.nodes[at].args[0].0 as usize;
            let ty = TensorType::new(vec![64u64.into(), 16u64.into()], DType::F32);
            (g.nodes[port].ty, g.entries[0].inputs[2].ty) = (ty.clone(), ty);
            x[2] = Tensor::f32(vec![64, 16], x[2].floats().unwrap().repeat(2));
            r.insert(0, "ax8860_cache_comp");
        } else if case.ragged {
            r.insert(0, "ax8860_append");
        }
        let pins = [Pins::default(), bf16_pins()][usize::from(cores != 3)].clone();
        let mut p = Parity::new(&g, pins.clone().kept(pins.weights));
        for knob in [format!("max_cores={cores}"), "span_keys=512".into()] {
            let knob = format!("ax8860_sparse_index:{knob}");
            p.device.knobs.parse(&knob).unwrap();
        }
        p.step(&sz, &x, &r);
        p.device.kept = kept::named("paged").unwrap();
        assert_eq!(lower(&g, 0, &sz, &p.device).is_err(), case.ragged);
    }
    let (g, _) = graph(&Case::dense(16).dims(2, 24));
    assert!(lower(&g, 0, &[], &device(Pins::default())).is_err());
    // Cooperative 4-core, shared-slot batched, and odd-tile fold paths.
    for (ctx, seqs, rows, kind, by) in [
        (2048, 2, 1, Kind::Negative, 0.3),
        (2048, 1, 16, Kind::Negative, 0.3),
        (4224, 2, 3, Kind::Random, 0.5),
    ] {
        let coop = Case::ragged(ctx, rows).seqs(seqs).dims(4, 16).ctopk(16);
        let (mut gc, mut xc, szc) = build(&coop.kind(kind).bf16(true));
        if matches!(kind, Kind::Random) {
            for x in &mut xc[..3] {
                let whole = x.floats().unwrap().iter().map(|v| (v * 4.0).round());
                *x = Tensor::f32(x.shape.clone(), whole.collect());
            }
        }
        let si = gc.nodes.len() - 1;
        let w_in = gc.nodes[si].args[1];
        gc.nodes[w_in.0 as usize].op = Op::Row(Row(vec![Stage::Scale(by)]));
        let bfo = bf16_pins().outputs(bf16_pins().weights);
        let mut pc = Parity::new(&gc, bfo.clone().kept(bfo.weights));
        pc.step(
            &szc,
            &xc,
            &["ax8860_append", "ax8860_map", "ax8860_sparse_index"],
        );
    }
}

#[test]
fn runs_rope_tail() {
    let (bf, f3, rk) = (bf16_pins(), Pins::default(), "ax8860_rope_tail");
    let (mut rng, bfo) = (Noise(19), bf.clone().outputs(bf.weights));
    for (h, n, r, inv, sl, rows, pins, tol) in [
        (Some(16), 448, 64, false, None, 1, &bfo, 2e-2),
        (Some(32), 64, 64, false, Some(3), 8, &bf, 2e-2),
        (Some(8), 32, 32, false, None, 64, &bfo, 2e-2),
        (None, 448, 32, true, Some(2), 8, &f3, 1e-4),
    ] {
        let g = rt::rope_graph(h, n, r, inv, false, sl);
        let x = rt::build_inputs(&mut rng, h, (n, r, sl), rows, tol > 1e-3);
        let mut p = Parity::new(&g, pins.clone());
        let ks = match (rows, h.is_some()) {
            (64, _) => &["row_tile=8", "sub_rows=4"][..],
            (8, true) => &["head_tile=4"],
            (8, false) => &["row_tile=2"],
            _ => &[],
        };
        for k in ks {
            p.device.knobs.parse(&format!("{rk}:{k}")).unwrap();
        }
        assert!(p.step(&[(Rows, rows as u64)], &x, &["ax8860_map", rk]) < tol);
    }
    let bad = rt::rope_graph(None, 40, 64, false, false, None);
    let bpl = lower(&bad, 0, &[(Rows, 1)], &device(bf.clone())).unwrap();
    assert!(bpl.steps.iter().all(|s| s.rule != rk));
    let mut bi = |h, r| rt::build_inputs(&mut rng, h, (32, 32, None), r, false);
    let pn = |g: &mut Graph, op, a, s| push_node(g, op, a, TensorType::new(s, DType::F32));
    let rs = |g: &mut Graph, s: Vec<DimExpr>| {
        let o = g.entries[0].outputs[0].node;
        pn(g, Op::View(View::Reshape(s.clone().into())), vec![o], s)
    };
    let (r0, hd) = (DimExpr::from(Rows), DimExpr::from(HeadDim));
    let wks = "norm_rope_tail;norm_rope_tail_append;rope_tail_append";
    for (m, wk) in wks.split(';').enumerate() {
        let mut g = rt::rope_graph(None, if m == 1 { 448 } else { 32 }, 32, false, false, None);
        g.nodes[3].op = Op::Row(Row(vec![Stage::Rms { eps: 1e-6 }]));
        if m > 0 {
            g.dims
                .extend([Dim::fixed(Seqs, 4), Dim::bounded(Context, 16)]);
            let u1 = TensorType::new(vec![r0.clone()], DType::U32);
            let [sl, ps] = [3, 4].map(|port| {
                let (role, ty) = (Role::Tokens, u1.clone());
                g.entries[0].inputs.push(Port { role, ty });
                push_node(&mut g, Op::Input { entry: 0, port }, vec![], u1.clone())
            });
            let ks = vec![Seqs.into(), Context.into(), 1.into(), hd.clone()];
            g.kept.push(TensorType::new(ks.clone(), DType::F32));
            let r3 = rs(&mut g, vec![r0.clone(), 1.into(), hd.clone()]);
            g.entries[0].outputs[0].node = pn(&mut g, Op::Append(0), vec![r3, sl, ps], ks);
            let (role, node) = (Role::Taps, NodeId(3));
            let _ = (m == 2).then(|| g.entries[0].outputs.push(Output { role, node }));
        }
        let pins = [&f3, &bfo.clone().kept(bf.weights)][usize::from(m == 1)].clone();
        let mut p = Parity::new(&g, pins);
        let _ = (m == 1).then(|| p.device.kept = kept::named("ring").unwrap());
        let (sz, want) = ([(Rows, 1), (Context, 16)], format!("ax8860_{wk}"));
        // The separate kernels can be faster.
        for part in ["rms_norm", "norm_rope_tail", "append"] {
            if part != wk {
                p.device = p.device.without(format!("ax8860_{part}"));
            }
        }
        let pl = lower(&g, 0, &sz[..1 + usize::from(m > 0)], &p.device).unwrap();
        assert!(pl.steps.iter().any(|s| s.kernel.name() == want));
        let (p0, p1) = ([0, 1, 2, 3, 4, 5, 6, 0], [0, 1, 2, 3, 4, 5, 6, 7]);
        if m == 1 {
            let sz4 = [(Seqs, 4), (Rows, 8), (Context, 16)];
            let mut x = p.inputs(&sz4);
            (x[3], x[4]) = (u32t(vec![0; 8]), u32t(p0.to_vec()));
            assert!(p.step(&sz4, &x, &[rk]) < 2e-2);
        } else if m > 0 {
            let st: Steps = &[(&[0; 8], &p0, 8, 0), (&[0; 8], &p1, 8, 0)];
            run_rows(&g, f3.clone(), "ax8860_rope_tail:append_core_rows=2", 3, st);
        } else {
            assert!(p.step(&[(Rows, 4)], &bi(None, 4), &[rk]) < 1e-4);
        }
    }
    let mut gp = rt::rope_graph(Some(6), 32, 32, true, false, None);
    let r1 = rs(&mut gp, vec![r0.clone(), 2.into(), 192.into()]);
    let pm = Op::View(View::Permute(vec![1, 0, 2]));
    gp.entries[0].outputs[0].node = pn(&mut gp, pm, vec![r1], vec![2.into(), r0, 192.into()]);
    let mut pg = Parity::new(&gp, f3);
    pg.device.knobs.parse(&format!("{rk}:max_cores=3")).unwrap();
    assert!(pg.step(&[(Rows, 5)], &bi(Some(6), 5), &["ax8860_map", rk]) < 1e-4);
}
