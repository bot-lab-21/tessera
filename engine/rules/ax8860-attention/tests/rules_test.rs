//! Runs the rules on the simulated chip.
use tessera_ax8860_attention as _;
use tessera_ax8860_axk::testutil::{Board, Parity, bf16_pins, device};
use tessera_graph::{DimName::*, *};
use tessera_interp::{Store, Tensor, run_kept as rk};
use tessera_lower::{Backend::Ax8860, Device, PEEK, Pins, Source::Fixed as F, kept, lower};
use tessera_testkit::{graphs::*, group_index::*, max_abs_diff as diff};
use tessera_trace::{EntryKind::*, Model, Norm, Role, Role::Logits, Weights};

fn steps(mut p: Parity, first: Vec<[u32; 2]>, st: [u32; 3], at: [usize; 2], r: &[&str]) {
    let row = |i: usize| [i as u32 % 3, st[i % 3] + i as u32 / 3];
    let tail = (st[0] < at[1] as u32).then(|| [0..9, 9..10].map(|rs| rs.map(row).collect()));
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
        let r = |i: usize| (0..starts[i]).map(move |at| [i as u32, at]);
        steps(p, (0..3).flat_map(r).collect(), starts, [4, ctx], &rules);
        c.kept = kept::named("paged").unwrap();
        assert!(lower(&g, 0, &[(Rows, 4), (Context, 16)], &c).is_err());
    }
}

fn same_ring(g: &Graph, d: &Device, hi: u64) {
    let lo = |n| lower(g, 0, &[(Rows, 1), (Context, n)], d).unwrap();
    let [a, b] = [lo(1024), lo(hi)].map(|mut r| r.steps.pop().unwrap().kernel);
    assert_eq!(a.load(1).unwrap().reads, b.load(1).unwrap().reads);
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
    let (gf, gp) = (dual_graph(2, 5, 32, 0), dual_graph(2, 16, 32, 3));
    let mut pf = Parity::new(&gf, bf16_pins());
    let mut xf = pf.inputs(&[(Context, 5)]);
    xf[4] = u32t([0, m].repeat(10)).reshaped(vec![2, 5, 2]);
    assert!(pf.step(&[(Context, 5)], &xf, &r2) < 0.005);
    let mut pk = Parity::new(&gp, Pins::default());
    let (b4, b2, sz) = ([(Rows, 4)], [(Rows, 2)], [(Rows, 2), (Context, 16)]);
    let (kp, mut x4, mut x2) = ([true, false, true, false], pk.inputs(&b4), pk.inputs(&b2));
    (x4[2], x4[3]) = (u32t(vec![0, 0, 1, 1]), u32t(vec![0, 1, 0, 1]));
    (x2[2], x2[3]) = (u32t(vec![0, 1]), u32t(vec![1, 1]));
    assert!(pk.peek_commit([&b4, &b2], [&x4, &x2], 2, &kp, r2[0]) < 1e-4);
    let (f, c, mut v) = (f32::INFINITY, &x4[0], x4[0].floats().unwrap().to_vec());
    (0..3).for_each(|i| v[i * 32 + 32..i * 32 + 64].fill([f, f32::NAN, -f][i]));
    let (g4, t) = (dual_graph(4, 16, 32, 3), Tensor::f32(vec![4, 32], v));
    let w = [Tensor::f32(vec![32], vec![1.0; 32])];
    for k in ["ax8860_pool_kv:max_cores=2", "ax8860_pool_kv:max_cores=3"] {
        pk.device.knobs.parse(k).unwrap();
        let pl = lower(&g4, 0, &b4, &pk.device).unwrap();
        let mut b = <[Board; 2]>::default();
        for (sl, ps) in [([0, 1, 2, m], [0; 4]), ([0, 3, 1, m], [1, 0, 1, 1])] {
            let (s, p) = (u32t(sl.into()), u32t(ps.into()));
            let o0 = b[0].run(&pl, &w, &[c.clone(), c.clone(), s.clone(), p.clone()]);
            let o1 = b[1].run(&pl, &w, &[t.clone(), t.clone(), s, p]);
            assert!(o0[0][..128] == o1[0][..128] && o1[0][384..512] == [0; 128]);
        }
        assert!(b[0].run(&pl, &w, &x4)[0] == b[1].run(&pl, &w, &x4)[0]);
    }
    same_ring(&dual_graph(1, 1_048_576, 32, 1), &pk.device, 1_048_576);
    assert!(lower(&dual_graph(2, 16, 24, 3), 0, &sz[..1], &pk.device).is_err());
    pk.device.kept = kept::named("paged").unwrap();
    assert!(lower(&dual_graph(2, 16, 32, 1), 0, &sz, &pk.device).is_err());
}

type Sz = [(DimName, u64)];
type Run = (Board, Store);

fn pre(mut g: Graph, q: u32, p: u32) -> Graph {
    let (n, ty) = (g.nodes.len() - 1, g.nodes[q as usize].ty.clone());
    let mut gr = partial_rope(&[Dim::bounded(Seqs, 1), Dim::bounded(Rows, 4)], 64);
    let op = gr.nodes.pop().unwrap().op;
    let r = push_node(&mut g, op, vec![NodeId(q), NodeId(p)], ty);
    g.nodes.swap(n, r.0 as usize);
    (g.entries[0].outputs[0].node, g.nodes[r.0 as usize].args[0]) = (r, NodeId(n as u32));
    g
}

fn run_chk(g: &Graph, s: &Sz, d: &Device, w: &[Tensor], b: &mut Run, x: &[Tensor], k: [usize; 4]) {
    let ([acc, si, kp, pk], mut cl, mut xr) = (k, x.to_vec(), x.to_vec());
    let mut pl = lower(g, 0, &[s, &[(PEEK, 1)][..pk]].concat(), d).unwrap();
    let cm = pl.commit();
    let tail: Vec<_> = pl.steps.drain(cm.start..).take(cm.len()).collect();
    for i in (0..kp).chain([si, si + 1]).filter(|_| acc > 0) {
        let cut = cl[i].len() * acc / xr[si].shape[0];
        cl[i] = cl[i].pick([&[acc], &cl[i].shape[1..]].concat(), 0..cut);
        if i < kp {
            let mut v = xr[i].floats().unwrap().to_vec();
            v[cut..].fill([f32::INFINITY, f32::NAN][i % 2]);
            xr[i] = Tensor::f32(xr[i].shape.clone(), v);
        }
    }
    let raw = b.0.run(&pl, w, if pk > 0 { x } else { &xr });
    if pk > 0 {
        (assert!(!tail.is_empty()), pl.steps = tail);
        xr[si].bytes_mut()[acc * 4..].fill(0xff);
        b.0.run(&pl, w, &xr);
    }
    let want = &rk(g, w, &mut b.1, 0, &cl).unwrap()[0];
    assert_eq!(&raw[0][..want.bytes().len()], want.bytes());
}

#[test]
fn runs_rope_qsa_group() {
    let (mut dev, mut dbf, d) = (device(Pins::default()), device(bf16_pins()), Dim::fixed);
    let s3 = |a, b, c| [(Seqs, a), (Rows, b), (Context, c)];
    let pq = floats([Seqs, Context, Heads, HeadDim]);
    let lo = |g: &Graph, s: &Sz, d: &Device| lower(g, 0, s, d).is_ok();
    for (fwd, w) in [(false, 32), (true, 16), (false, 24)] {
        let r0 = [d(Rows, 4), d(Seqs, 1), d(Context, 4)];
        let md = Model::new([&r0[..], &[d(Heads, 2), d(HeadDim, w)]].concat());
        let g = if fwd {
            let [x, p] = md.entry(Forward, [pq.clone(), ids([Seqs, Context])]);
            md.finish([(Logits, &x.rope(&p, 1e4, Pairs::Adjacent))])
        } else {
            let [x, p] = md.entry(Step, [floats([Rows, Heads, HeadDim]), ids([Rows])]);
            md.finish([(Logits, &x.rope_part(&p, 1e4, Pairs::Adjacent, 8))])
        };
        if w == 24 {
            assert!(!lo(&g, &[], &dev));
        } else {
            let mut pa = Parity::new(&g, if fwd { Pins::default() } else { bf16_pins() });
            let mut x = pa.inputs(&[]);
            x[1] = Tensor::u32(if fwd { vec![1, 4] } else { vec![4] }, vec![0, 7, 128, 300]);
            assert!(pa.step(&[], &x, &["ax8860_rope_adj"]) < 5e-3);
        }
    }
    let mut q = QsaIndex {
        seqs: 2,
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
    let (mut pb, mut sq) = (Parity::new(&gq, bp), Parity::new(&gq, Pins::default()));
    let (wq, mut bq) = ([Tensor::f32(vec![32], vec![0.25; 32])], Run::default());
    let qr = ["ax8860_append", "ax8860_rope", "ax8860_qsa"];
    let qs: &[(&[u32], &[u32], usize)] = &[
        (&[0, 0, 0, 0, 1, 1, 1, 1], &[0, 1, 2, 3, 0, 1, 2, 3], 0),
        (&[0; 4], &[4, 5, 6, 7], 2),
        (&[0, 0, 1, 1, 1, 1], &[6, 7, 4, 5, 6, 7], 0),
        (&[1, 0, 1, 0], &[8, 8, 9, 9], 2),
    ];
    dev.knobs.parse("ax8860_qsa:max_cores=2").unwrap();
    pb.device.knobs.parse("ax8860_qsa:max_cores=3").unwrap();
    for &(sl, ps, acc) in qs {
        let (s, pk) = (s3(2, sl.len() as u64, 16), usize::from(acc > 0));
        let mut x = sq.inputs(&s);
        (x[2], x[3]) = (u32t(sl.to_vec()), u32t(ps.to_vec()));
        run_chk(&gq, &s, &dev, &wq, &mut bq, &x, [acc, 2, 2, pk]);
        assert_eq!(pb.step(&s, &x, &qr), 0.0);
    }
    (q.context, q.max_rows, q.budget, q.block_cache) = (12, None, 4, false);
    let (gqf, szf) = (qsa_index(&q), [(Seqs, 2), (Context, 12)]);
    let xf = Parity::new(&gqf, bf16_pins()).inputs(&szf);
    run_chk(&gqf, &szf, &dbf, &wq, &mut Run::default(), &xf, [0; 4]);
    (q.seqs, q.context, q.max_rows, q.heads) = (1, 256, Some(16), 8);
    (q.dim, q.compress, q.budget, q.block_cache) = (64, 8, 200, true);
    assert!(lo(&qsa_index(&q), &s3(1, 16, 256), &dev));
    let mut gs = GroupStep {
        heads: 2,
        dim: 32,
        seqs: 2,
        max_rows: 16,
        context: 128,
        ratio: 4,
        rope: 16,
        group_topk: 2,
        cand_topk: 8,
    };
    let ggi = pre(group_step(&gs), 0, 7);
    let (mut sgi, mut bg) = (Parity::new(&ggi, Pins::default()), Run::default());
    dev.knobs.parse("ax8860_group_index:max_cores=3").unwrap();
    for [a, b, acc, b1] in [[0, 6, 6, 4], [6, 10, 1, 0], [7, 9, 2, 1], [0, 9, 0, 0]] {
        let (s, pk) = (s3(2, (b - a + b1) as u64, 32), usize::from(acc == 1));
        let mut x = sgi.inputs(&s);
        x[6] = u32t([vec![u32::from(acc == 0); b - a], vec![1; b1]].concat());
        x[7] = u32t((a as u32..b as u32).chain(0..b1 as u32).collect());
        run_chk(&ggi, &s, &dev, &[], &mut bg, &x, [acc, 6, 4, pk]);
    }
    dbf.knobs.parse("ax8860_group_index:max_cores=2").unwrap();
    let ds = [d(Seqs, 2), d(Context, 16), d(Heads, 2), d(HeadDim, 32)];
    let mf = Model::new([&ds[..], &[d(KvHeads, 4), d(Picks, 2)]].concat());
    let (mut c, pk) = (csa_config(), || floats([Seqs, Context, HeadDim]));
    (c.rope, c.group_topk, c.candidate_topk) = (16, 2, 8);
    c.include_complete_cur = false;
    let ph = floats([Seqs, Context, Heads]);
    let (pa, pn) = (floats([KvHeads, HeadDim]), floats([Picks, HeadDim]));
    let ps = mf.entry(Forward, [pq, ph, pk(), pk(), pa, pn, ids([Seqs, Context])]);
    let ggif = mf.finish([(Role::Tokens, &mf.group_index(c, ps.each_ref()))]);
    let mut xgf = Parity::new(&ggif, bf16_pins()).inputs(&[]);
    xgf[6] = Tensor::u32(vec![2, 16], (0..16u32).chain(0..16u32).collect());
    run_chk(&ggif, &[], &dbf, &[], &mut Run::default(), &xgf, [0; 4]);
    (gs.heads, gs.dim, gs.seqs, gs.context) = (16, 64, 1, 1024);
    (gs.ratio, gs.group_topk, gs.cand_topk) = (8, 8, 64);
    assert!(lo(&group_step(&gs), &s3(1, 1, 256), &dev));
    dev.kept = kept::named("paged").unwrap();
    assert!(!lo(&ggi, &s3(2, 2, 32), &dev) && !lo(&gq, &s3(2, 2, 16), &dev));
}

fn si_graph(dm: [u64; 4], p: [u32; 5], cs: u64, mode: u8) -> Graph {
    let ([s, cx, ih, id], f, (hc, ragged)) = (dm, Dim::fixed, (cs > 0, mode > 0));
    let mut cfg = SparseIndex {
        ratio: p[0],
        topk: p[1],
        cand_topk: p[2],
        block_size: p[3],
        cand_off: p[4],
        has_cand: hc,
        ragged,
    };
    let (kd, b) = (id / u64::from(p[0]), 3 + usize::from(hc));
    let mut ds = vec![f(Seqs, s), f(Heads, ih), f(HeadDim, id)];
    if !ragged {
        let m = Model::new([&ds[..], &[f(Context, cx)]].concat());
        let p0 = floats([Seqs, Context, Heads, HeadDim]);
        let p1 = floats([Seqs, Context, Heads]);
        let [q, w, k] = m.entry(Forward, [p0, p1, floats([Seqs, Context, HeadDim])]);
        return m.finish([(Role::Tokens, &m.sparse_index(cfg, [&q, &w, &k], None, None))]);
    }
    ds.extend([Dim::bounded(Rows, 16), Dim::bounded(Context, cx)]);
    ds.extend([f(Hidden, kd), f(KvHeads, s * cx), f(Picks, cs.max(1))]);
    let m = Model::new(ds);
    let pk = m.kept(TensorType::new([Seqs, Context, Hidden], DType::F32));
    let k0 = floats([KvHeads, if mode == 2 { HeadDim } else { Hidden }]);
    let mut pts = vec![floats([Rows, Heads, HeadDim]), floats([Rows, Heads]), k0];
    let _ = hc.then(|| pts.push(ids([Rows, Picks])));
    pts.extend([ids([KvHeads]), ids([KvHeads]), ids([Rows]), ids([Rows])]);
    let n = m.entry_many(Step, &pts);
    let (a, at) = ([&n[b], &n[b + 1]], Some([&n[b + 2], &n[b + 3]]));
    let k = (mode == 2).then(|| m.cache_comp(&pk, p[0], &n[2], a));
    let k = k.unwrap_or_else(|| n[2].append(&pk, a));
    let mut y = m.sparse_index(cfg, [&n[0], &n[1], &k], hc.then(|| &n[3]), at);
    (cfg.cand_topk, cfg.cand_off, cfg.has_cand) = (0, p[1], true);
    let _ = (mode == 3).then(|| y = m.sparse_index(cfg, [&n[0], &n[1], &k], Some(&y), at));
    m.finish([(Role::Tokens, &y)])
}

#[test]
fn runs_sparse_index() {
    let (mut dev, mut dbf, m) = (device(Pins::default()), device(bf16_pins()), u32::MAX);
    let chk = |g: &_, s: &_, d: &_, x: &_| run_chk(g, s, d, &[], &mut Run::default(), x, [0; 4]);
    let d2 = |s, c, r, d| si_graph([s, c, 2, d], [r, 4, 2, 2, 0], 0, 0);
    let f2 = |g, d| chk(&g, &[], d, &Parity::new(&g, bf16_pins()).inputs(&[]));
    let _ = [d2(2, 16, 2, 16), d2(1, 5, 1, 16)].map(|g| f2(g, &dbf));
    let (sz0, sz1) = ([(Rows, 8), (Context, 136)], [(Rows, 5), (Context, 64)]);
    let g0 = si_graph([2, 136, 4, 32], [1, 8, 4, 8, 0], 0, 1);
    let mut x0 = Parity::new(&g0, bf16_pins()).inputs(&sz0);
    let (a0, b0): (Vec<_>, Vec<_>) = (0..272).map(|i| (i / 136, i % 136)).unzip();
    (x0[3], x0[4], x0[5]) = (u32t(a0), u32t(b0), u32t(vec![0, 0, 1, m, 0, 1, 0, 1]));
    x0[6] = u32t(vec![0, 4, 135, 10, 136, 80, 3, 135]);
    for (t, a, b) in [(0, 384, 512), (1, 16, 12), (2, 160, 192)] {
        let mut v = x0[t].floats().unwrap().to_vec();
        (v[a], v[b]) = (f32::NAN, f32::INFINITY);
        x0[t] = Tensor::f32(x0[t].shape.clone(), v);
    }
    dbf.knobs.parse("ax8860_sparse_index:max_cores=2").unwrap();
    chk(&g0, &sz0, &dbf, &x0);
    let g1 = si_graph([1, 64, 2, 16], [2, 8, 0, 4, 2], 6, 2);
    let mut x1 = Parity::new(&g1, Pins::default()).inputs(&sz1);
    (x1[4], x1[5], x1[6]) = (u32t(vec![0; 64]), u32t((0..64).collect()), u32t(vec![0; 5]));
    x1[3] = u32t([m, m, 3, m, 1, 7].repeat(5)).reshaped(vec![5, 6]);
    x1[7] = u32t(vec![63, 15, 0, 40, 23]);
    dev.knobs.parse("ax8860_sparse_index:max_cores=3").unwrap();
    chk(&g1, &sz1, &dev, &x1);
    let fill = |t: &Tensor, v| Tensor::f32(t.shape.clone(), vec![v; t.len()]);
    (x1[0], x1[1], x1[2]) = (fill(&x1[0], 1.0), fill(&x1[1], -1.0), fill(&x1[2], 1.0));
    chk(&g1, &sz1, &dev, &x1);
    let g2 = si_graph([2, 136, 4, 32], [1, 8, 2048, 8, 0], 0, 3);
    chk(&g2, &sz0, &dbf, &x0);
    dev.kept = kept::named("paged").unwrap();
    assert!(lower(&g0, 0, &sz0, &dev).is_err() && lower(&d2(1, 16, 2, 24), 0, &[], &dbf).is_err());
}
