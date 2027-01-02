//! Runs the rules on the simulated chip.
use tessera_ax8860_attention as _;
use tessera_ax8860_axk::testutil::{Board, Parity, bf16_pins, device};
use tessera_ax8860_rows as _;
use tessera_graph::{DimName::*, *};
use tessera_interp::{Store, Tensor, run_kept as rk};
use tessera_lower::{Backend::Ax8860, Device, PEEK, Pins, Source::Fixed as F, kept, lower};
use tessera_rule_cases::testing::{rope_tail as rt, sparse_index::*};
use tessera_testkit::{Noise, graphs::*, group_index::*, max_abs_diff as diff};
use tessera_trace::{EntryKind::*, Model, Norm, Role, Role::Logits, Weights};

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
    let ds = [(Heads, 4), (KvHeads, 2), (HeadDim, 64)].map(|(n, v)| Dim::fixed(n, v));
    let bs = [(Seqs, 2), (Rows, 64), (Context, 256)].map(|(n, v)| Dim::bounded(n, v));
    let r = "ax8860_forward_attention";
    let kv = floats([Seqs, Context, KvHeads, HeadDim]);
    let pts = [floats([Seqs, Rows, Heads, HeadDim]), kv.clone(), kv];
    let sz = |rows, keys| [(Seqs, 2), (Rows, rows), (Context, keys)];
    for (mk, bf, shapes) in [
        (Mask::Causal, false, &[(40, 40), (9, 200)][..]),
        (Mask::Bidirectional, false, &[(40, 40), (9, 200)][..]),
        (Mask::Within(4), false, &[(16, 16), (12, 12), (16, 136)][..]),
        (Mask::Within(4), true, &[(16, 16), (12, 12), (14, 12)][..]),
        (Mask::Back(4), true, &[(16, 16), (9, 136)][..]),
    ] {
        let m = Model::new([&bs[..], &ds].concat());
        let [q, k, v] = m.entry(Forward, pts.clone());
        let g = m.finish([(Logits, &m.attend(mk, 0.125, [&q, &k, &v], None))]);
        let mut p = Parity::new(&g, if bf { bf16_pins() } else { Pins::default() });
        p.device.knobs.parse(&format!("{r}:products=1")).unwrap();
        assert!(mk != Mask::Within(4) || lower(&g, 0, &sz(20, 12), &p.device).is_err());
        for &(rows, keys) in shapes {
            let _ = (rows == 9).then(|| p.device.knobs.parse(&format!("{r}:max_rows=5")).unwrap());
            let (s, x) = (sz(rows, keys), p.inputs(&sz(rows, keys)));
            assert!(p.step(&s, &x, &[r]) < 0.005);
        }
    }
}

#[test]
fn attends_kept_rows() {
    let ds = [(Heads, 5), (HeadDim, 80)].map(|(n, v)| Dim::fixed(n, v));
    let m = Model::new([&[Dim::bounded(Rows, 64)][..], &ds].concat());
    let pts = [floats([Rows, Heads, HeadDim]), ids([Rows]), ids([Rows])];
    let [x, _, at] = m.entry(Step, pts);
    let y = x.rms_norm(&Norm::declare(&m, &mut Vec::new(), &[HeadDim.into()]), 1e-6);
    let g = m.finish([(Logits, &y.rope(&at, 1e6, Pairs::Halves))]);
    let p = Parity::new(&g, Pins::default());
    steps(p, vec![[0, 7]], [200_000; 3], [2, 256], &["ax8860_rope"]);
    let rules = ["ax8860_append", "ax8860_append", "ax8860_attention"];
    for (starts, dims, ctx, pins, mask) in [
        ([1, 127, 1], [4, 1, 16], 144usize, bf16_pins(), Mask::Causal),
        ([1; 3], [2, 1, 400], 16, Pins::default(), Mask::Back(4)),
        ([8; 3], [2, 1, 32], 8, Pins::default(), Mask::Within(3)),
    ] {
        let mut g = gqa_attend_rows(&[Dim::bounded(Rows, 144)], dims, ctx as u64, 3);
        if let Op::Attend(a) = &mut g.nodes.last_mut().unwrap().op {
            a.mask = mask;
        }
        let (mut p, mut c) = (Parity::new(&g, pins), device(Pins::default()));
        p.device.knobs.parse("ax8860_attention:products=1").unwrap();
        p.device.knobs.parse("ax8860_append:check_rows=8").unwrap();
        let r = |i: usize| (0..starts[i]).map(move |at| [i as u32, at]);
        steps(p, (0..3).flat_map(r).collect(), starts, [4, ctx], &rules);
        c.kept = kept::named("paged").unwrap();
        assert!(lower(&g, 0, &[(Rows, 4), (Context, 16)], &c).is_err());
    }
}

fn same_ring(g: &Graph, d: &Device, hi: u64) {
    let lo = |n| lower(g, 0, &[(Rows, 1), (Context, n)], d).unwrap();
    let [a, b] = [lo(1024), lo(hi)].map(|mut r| r.steps.pop().unwrap().kernel);
    let s = (a.source(), b.source());
    assert!(matches!(s, (F { text: x, .. }, F { text: y, .. }) if x[Ax8860] == y[Ax8860]));
}

#[derive(Default)]
struct MlaOpts {
    sv: u64,
    bf16: bool,
    sinks: bool,
    long: bool,
    bad: &'static str,
}

fn mla(dm: [u64; 6], mk: Mask, cfg: fn(&mut MlaOpts), sq: &[(&[u32], &[u32], &[u32])]) {
    let mut o = MlaOpts::default();
    cfg(&mut o);
    let (sv, long, plain, picked) = (o.sv, o.long, o.bad == "raw", dm[5] > 1);
    let [mr, cx, rx] = [[4 + 8 * u64::from(picked), 24, 24], [16, 131_072, 200]][long as usize];
    let f = |a, b| floats([Rows, a, b]);
    let k4 = |x| floats([Seqs, Context, KvHeads, x]);
    let ds = [Dim::bounded(Rows, mr), Dim::bounded(Context, cx)].into_iter();
    let ns = [Seqs, Heads, KvHeads, HeadDim, Hidden, Picks];
    let m = Model::new(ds.chain((0..6).map(|i| Dim::fixed(ns[i], dm[i]))).collect());
    let [a, b, v0] = [f(Heads, HeadDim), f(KvHeads, HeadDim), f(KvHeads, Hidden)];
    let (c, t) = (if plain { k4(Hidden) } else { v0 }, |x| m.kept(k4(x).ty));
    let [p0, p1, p2] = [ids([Rows]), ids([Rows]), ids([Rows, Picks])];
    let [q, k, v, s0, s1, pk, s] = m.entry(Step, [a, b, c, p0, p1, p2, floats([Heads])]);
    let at = [&s0, &s1];
    let va = if plain { v } else { v.append(&t(Hidden), at) };
    let (ks, ex) = (picked.then_some(&pk), [o.sinks.then_some(&s), None]);
    let y = m.attend_rows_biased(mk, 0.125, [&q, &k.append(&t(HeadDim), at), &va], at, ks, ex);
    let g = m.finish([(Logits, &if sv > 0 { y.slice(2, 0u64, sv) } else { y })]);
    let mut p = Parity::new(&g, if o.bf16 { bf16_pins() } else { Pins::default() });
    let _ = long.then(|| p.device.knobs.parse("ax8860_mla:products=1").unwrap());
    let (mut bd, mut st) = (Board::default(), Store::default());
    let ok = |a: &[f32], b: &[Tensor]| diff(&a[..b[0].len()], b[0].floats().unwrap()) < 0.02;
    for &(sl, ps, pk) in sq {
        let sz = [(Rows, sl.len() as u64), (Context, rx), (PEEK, 1)];
        let (mut x, pk9) = (p.inputs(&sz[..2]), pk == [9]);
        let mut pl = lower(&g, 0, &sz[..2 + usize::from(pk9)], &p.device).unwrap();
        pl.steps.truncate(pl.commit().start);
        (x[3], x[4]) = (u32t(sl.to_vec()), u32t(ps.to_vec()));
        let _ = (pk.len() > 1).then(|| x[5] = u32t(pk.to_vec()).reshaped(x[5].shape.clone()));
        let o = pl.outputs[0].slot.form.unpack_all(&bd.run(&pl, &[], &x)[0]);
        let k = sl.iter().position(|&s| s == u32::MAX).unwrap_or(sl.len());
        let cut = |t: &Tensor| t.pick([&[k], &t.shape[1..]].concat(), 0..t.len() * k / sl.len());
        x[..6].iter_mut().for_each(|t| *t = cut(t));
        assert!(pk9 || ok(&o, &rk(&g, &[], &mut st, 0, &x).unwrap()));
    }
    let _ = long.then(|| same_ring(&g, &p.device, 131_072));
    let _ = (o.bad == "paged").then(|| p.device.kept = kept::named("paged").unwrap());
    assert!(o.bad.is_empty() || lower(&g, 0, &[(Rows, 2), (Context, 24)], &p.device).is_err());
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
    let f0 = |o: &mut MlaOpts| (o.sv, o.bf16, o.sinks) = (16, true, true);
    let f3 = |o: &mut MlaOpts| (o.bf16, o.sinks, o.long) = (true, true, true);
    mla([4, 4, 1, 80, 80, 1], Mask::Causal, |o| o.sv = 64, &b[..2]);
    mla([4, 4, 2, 48, 32, 1], Mask::Back(3), f0, &b);
    mla([2, 4, 1, 48, 32, 3], Mask::Back(6), |o| o.bad = "paged", &c);
    mla([2, 4, 1, 48, 32, 2], Mask::Back(6), |o| o.sinks = true, &cs);
    mla([4, 4, 2, 48, 32, 1], Mask::Back(3), |o| o.bad = "raw", &[]);
    mla([1, 4, 1, 32, 32, 1], Mask::Back(128), f3, &r2);
}

/// Slots, positions, accepted rows and peek.
type Steps<'a> = &'a [(&'a [u32], &'a [u32], usize, usize)];

/// Rows that are not accepted have infinities and NaN.
fn run_rows(g: &Graph, pins: Pins, knob: &str, at: usize, steps: Steps) {
    let (mut p, mut b, mut st) = (Parity::new(g, pins), Board::default(), Store::default());
    p.device.knobs.parse(knob).unwrap();
    let w = vec![Tensor::f32(vec![32], vec![0.25; 32]); g.weights.len()];
    for &(sl, ps, acc, peek) in steps {
        let c = ps.iter().max().map_or(16, |&v| (v as u64 + 16) & !15);
        let sz = [(Seqs, 4), (Rows, sl.len() as u64), (Context, c), (PEEK, 1)];
        let mut x = p.inputs(&sz[..3]);
        (x[at], x[at + 1]) = (u32t(sl.to_vec()), u32t(ps.to_vec()));
        let (mut clean, mut bad) = (x.clone(), x.clone());
        for i in (0..at.min(4)).chain([at, at + 1]) {
            let cut = x[i].len() * acc / sl.len();
            clean[i] = x[i].pick([&[acc], &x[i].shape[1..]].concat(), 0..cut);
            if i < at {
                let mut v = x[i].floats().unwrap().to_vec();
                v[cut..].fill([f32::INFINITY, f32::NAN][i % 2]);
                bad[i] = Tensor::f32(x[i].shape.clone(), v);
            }
        }
        let mut pl = lower(g, 0, &sz[..3 + peek], &p.device).unwrap();
        let cm = pl.commit();
        let tail: Vec<_> = pl.steps.drain(cm.start..).take(cm.len()).collect();
        let raw = b.run(&pl, &w, [&bad, &x][peek]);
        if peek > 0 {
            pl.steps = tail;
            bad[at].bytes_mut()[acc * 4..].fill(0xff);
            b.run(&pl, &w, &bad);
        }
        let want = &rk(g, &w, &mut st, 0, &clean).unwrap()[0];
        let form = pl.outputs[0].slot.form;
        match want.floats() {
            Ok(w) => assert!(diff(&form.unpack_all(&raw[0])[..w.len()], w) < 1e-4),
            Err(_) => assert_eq!(&raw[0][..want.bytes().len()], want.bytes()),
        }
    }
}

fn dual_graph(seqs: u64, ctx: u64, d: u64, mode: u8) -> Graph {
    let mut ds = vec![Dim::bounded(Rows, 4), Dim::bounded(Context, ctx)];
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
    let (pq, pi) = (floats([Rows, Heads, HeadDim]), ids([Rows, Picks]));
    let [q, kv, gt, nm, p, sk, sl, ps] = m.entry(Step, [pq, f2(), f2(), pn, pi, ph, r(), r()]);
    let at = [&sl, &ps];
    let swa = kv.reshape(vec![Rows.into(), 1u64.into(), HeadDim.into()]);
    let swa = swa.append(&mk(s4), at);
    let cc = m.cache_comp(&k2, 2, &m.pool_kv_rows(pk, [&kv, &gt, &nm], at, &k1), at);
    let y = match mode {
        2 => m.dual_attend_plain(da, [&q, &swa, &cc, &p], Some(at)),
        _ => m.dual_attend(da, [&q, &swa, &cc, &p, &sk], Some(at)),
    };
    m.finish([(Logits, &y)])
}

#[test]
fn runs_dual_pool_comp() {
    let (r2, m) = (["ax8860_pool_kv", "ax8860_dual_attend"], u32::MAX);
    let r4 = ["ax8860_append", r2[0], "ax8860_cache_comp", r2[1]];
    let ks = ["ax8860_dual_attend:by_row=0", "ax8860_pool_kv:row_tile=2"];
    let s0: (&[u32], &[u32], &[u32]) = (&[0; 4], &[0, 1, 2, 3], &[0, m, 0, 1, 0, 1, 0, 1]);
    let s1: (&[u32], &[u32], &[u32]) = (&[2, 0, 1, 0], &[0, 4, 0, 5], &[0, m, 0, 1, 0, m, 0, 2]);
    let s2: (&[u32], &[u32], &[u32]) = (&[0], &[6], &[0, 2]);
    let s3: (&[u32], &[u32], &[u32]) = (&[0; 4], &[6, 7, 8, 9], &[0, 1, 0, 2, 0, 2, 1, 3]);
    for (bf, mode, sq, ctx) in [(true, 1, 4, 8), (false, 2, 4, 16), (true, 1, 1, 16)] {
        let g = dual_graph(sq, ctx, 32, mode);
        let mut p = Parity::new(&g, if bf { bf16_pins() } else { Pins::default() });
        p.device.knobs.parse(ks[(ctx == 8) as usize]).unwrap();
        let b = [s1, (&[0; 4], &[4, 5, 6, 7], s3.2)][usize::from(sq == 1)];
        for &(sl, ps, pk) in &[s0, b, [s2, s3][usize::from(mode > 1 || sq == 1)]] {
            let sz = [(Rows, sl.len() as u64), (Context, ctx)];
            let mut x = p.inputs(&sz);
            (x[6], x[7]) = (u32t(sl.to_vec()), u32t(ps.to_vec()));
            x[4] = u32t(pk.to_vec()).reshaped(vec![sl.len(), 2]);
            assert!(p.step(&sz, &x, &r4) < 0.005);
        }
    }
    let (gf, gp) = (dual_graph(2, 5, 32, 0), dual_graph(4, 16, 32, 3));
    let mut pf = Parity::new(&gf, bf16_pins());
    let mut xf = pf.inputs(&[(Context, 5)]);
    xf[4] = u32t([0, m].repeat(10)).reshaped(vec![2, 5, 2]);
    assert!(pf.step(&[(Context, 5)], &xf, &r2) < 0.005);
    let rows: Steps = &[
        (&[0, 0, 0, 1], &[0, 1, 2, 0], 3, 0),
        (&[0, m, 1, 3], &[3, 0, 1, 0], 2, 0),
        (&[0, 1, 0, 1], &[4, 0, 5, 1], 2, 1),
        (&[0, 1, 3, 3], &[5, 1, 0, 1], 4, 0),
    ];
    run_rows(&gp, Pins::default(), "ax8860_pool_kv:max_cores=3", 2, rows);
    let fast: Steps = &[
        (&[2; 3], &[0, 1, 2], 3, 0),
        (&[2], &[3], 1, 0),
        (&[m], &[0], 1, 0),
        (&[1; 4], &[0, 1, 2, 3], 4, 1),
        (&[2, 0, 1, 2], &[4, 0, 4, 5], 2, 1),
        (&[m; 4], &[0; 4], 4, 0),
        (&[2, 1, 2, 1], &[5, 4, 6, 5], 4, 0),
    ];
    run_rows(&gp, Pins::default(), "ax8860_pool_kv:fast_batch=3", 2, fast);
    let mut pb = Parity::new(&gp, bf16_pins());
    for k in [
        "ax8860_pool_kv:fast_batch=4",
        "ax8860_pool_kv:group_batch=1",
        "ax8860_pool_kv:max_cores=1",
    ] {
        pb.device.knobs.parse(k).unwrap();
    }
    let (mut dev, sz) = (device(Pins::default()), [(Rows, 4), (Context, 16)]);
    let mut xb = pb.inputs(&sz);
    (xb[2], xb[3]) = (u32t(vec![1; 4]), u32t(vec![0, 1, 2, 3]));
    assert!(pb.step(&sz, &xb, &[r2[0]]) < 0.005);
    same_ring(&dual_graph(1, 1_048_576, 32, 1), &dev, 1_048_576);
    assert!(lower(&dual_graph(2, 16, 24, 3), 0, &sz, &dev).is_err());
    dev.kept = kept::named("paged").unwrap();
    assert!(lower(&dual_graph(2, 16, 32, 1), 0, &sz, &dev).is_err());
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
    for (w, pins) in [(16, Pins::default()), (32, bf16_pins()), (24, bf16_pins())] {
        let md = Model::new(vec![d(Seqs, 1), d(Rows, 4), d(Heads, 2), d(HeadDim, w)]);
        let pts = [floats([Seqs, Rows, Heads, HeadDim]), ids([Seqs, Rows])];
        let [x, at] = md.entry(Forward, pts);
        let g = md.finish([(Logits, &x.rope_part(&at, 1e4, Pairs::Adjacent, 8))]);
        let mut pa = Parity::new(&g, pins);
        let mut x = pa.inputs(&[]);
        x[1] = Tensor::u32(vec![1, 4], vec![0, 7, 128, 300]);
        assert_eq!(lo(&g, &[], &pa.device), w != 24);
        assert!(w == 24 || pa.step(&[], &x, &["ax8860_rope_adj"]) < 5e-3);
    }
    let mut q = QsaIndex {
        seqs: 4,
        context: 32,
        max_rows: Some(16),
        row_scale: 1,
        heads: 2,
        dim: 32,
        compress: 4,
        budget: 4,
        rotary: 8,
        theta: 1e4,
        eps: 1e-6,
        mrope: None,
        block_cache: true,
    };
    let (gq, mut bp) = (pre(qsa_index(&q), 1, 4), bf16_pins());
    bp.kept = bp.activations;
    let qs: Steps = &[
        (&[0, 0, 0, 0, 1, 1, 1, 1], &[0, 1, 2, 3, 0, 1, 2, 3], 8, 0),
        (&[0; 4], &[4, 5, 6, 7], 2, 1),
        (&[0, 0, 1, 1, 1, 1], &[6, 7, 4, 5, 6, 7], 6, 0),
        (&[1, 0, 1, 0], &[8, 8, 9, 9], 2, 1),
    ];
    run_rows(&gq, Pins::default(), "ax8860_qsa:max_cores=2", 2, qs);
    run_rows(&gq, bp, "ax8860_qsa:max_cores=3", 2, qs);
    (q.context, q.max_rows, q.budget, q.block_cache) = (12, None, 4, false);
    let (gqf, szf) = (qsa_index(&q), [(Seqs, 2), (Context, 12)]);
    let mut pf = Parity::new(&gqf, bf16_pins());
    let xf = pf.inputs(&szf);
    pf.step(&szf, &xf, &["ax8860_qsa"]);
    (q.seqs, q.context, q.max_rows, q.heads) = (1, 256, Some(16), 8);
    (q.dim, q.compress, q.budget, q.block_cache) = (64, 8, 200, true);
    assert!(lo(&qsa_index(&q), &s3(1, 16, 256), &dev));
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
    pf.step(&[], &xgf, &["ax8860_group_index"]);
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
            // The cache compresses full keys.
            let at = g.nodes.iter().position(|n| n.op == Op::Append(0)).unwrap();
            g.nodes[at].op = Op::CacheComp(CacheComp { kept: 0, ratio: 2 });
            let port = g.nodes[at].args[0].0 as usize;
            g.nodes[port].ty = TensorType::new(vec![64u64.into(), 16u64.into()], DType::F32);
            g.entries[0].inputs[2].ty = g.nodes[port].ty.clone();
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
}

#[test]
fn runs_rope_tail() {
    let (mut rng, bf, f3) = (Noise(19), bf16_pins(), Pins::default());
    let (bfo, rk) = (bf.clone().outputs(bf.weights), "ax8860_rope_tail");
    for (h, n, r, inv, sl, rows, pins, tol) in [
        (Some(16), 448, 64, false, None, 1, &bfo, 2e-2),
        (Some(32), 64, 64, false, Some(3), 8, &bf, 2e-2),
        (None, 448, 64, true, None, 8, &f3, 1e-4),
        (None, 64, 32, false, Some(2), 1, &bfo, 2e-2),
    ] {
        let g = rt::rope_graph(h, n, r, inv, false, sl);
        let x = rt::build_inputs(&mut rng, h, (n, r, sl), rows, tol > 1e-3);
        let mut p = Parity::new(&g, pins.clone());
        let ks = &["row_tile=2", "head_tile=4"][..usize::from(rows == 8) * 2];
        ks.iter()
            .for_each(|k| p.device.knobs.parse(&format!("{rk}:{k}")).unwrap());
        assert!(p.step(&[(Rows, rows as u64)], &x, &["ax8860_map", rk]) < tol);
    }
    let bad = rt::rope_graph(None, 40, 64, false, false, None);
    let pl = lower(&bad, 0, &[(Rows, 1)], &device(bf)).unwrap();
    assert!(pl.steps.iter().all(|s| s.rule != rk));
}
