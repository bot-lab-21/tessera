use DimName::{Candidates, EditWords, Heads, Hidden, Rows, Vocab, VocabWords};
use tessera_ax8860_attention as _;
use tessera_ax8860_axk::testutil::{Board, Parity, bf16_pins, device};
use tessera_ax8860_rows as _;
use tessera_graph::Role::{self, Logits, Tokens};
use tessera_graph::{Act::*, DType, Dim, DimExpr, DimName, EntryKind, Graph, Port, TensorType};
use tessera_interp::Tensor as Values;
use tessera_lower::{Pins, form::named, lower};
use tessera_testkit::{graphs::*, group_index::u32t};
use tessera_trace::{Embed, Model, Norm, Tensor, Vector, Weights, declare, mask_port};

fn binary(width: u64, role: Role, f: impl Fn(&Tensor, &Tensor) -> Tensor) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 64), Dim::fixed(Hidden, width)]);
    let p = || floats([Rows, Hidden]);
    let [x, y] = m.entry(EntryKind::Forward, [p(), p()]);
    m.finish([(role, &f(&x, &y))])
}

fn check(g: &Graph, knobs: &[&str], rows: &[u64], rules: &[&str]) {
    let bf = bf16_pins();
    let all = bf.clone().outputs(bf.weights);
    for (pins, most) in [(Pins::default(), 2e-5), (bf, 6e-3), (all, 8e-3)] {
        let mut p = Parity::new(g, pins);
        let set = |k: &&str| p.device.knobs.parse(k).unwrap();
        knobs.iter().for_each(set);
        for &m in rows {
            let x = p.inputs(&[(Rows, m)]);
            assert!(p.step(&[(Rows, m)], &x, rules) < most, "{m} rows");
        }
    }
}

#[test]
fn norms_follow_sums() {
    let r = ["ax8860_rms_norm", "ax8860_norm_post"];
    for w in [1024, 4112] {
        let g = residual_norm(&[Dim::bounded(Rows, 64)], w);
        check(&g, &[], &[1, 9, 64], &r);
    }
    let lc = ["ax8860_l2_clip"];
    for w in [10u64, 37, 64, 4096] {
        let m = Model::new(vec![Dim::bounded(Rows, 16), Dim::fixed(Hidden, w)]);
        let [x] = m.entry(EntryKind::Forward, [floats([Rows, Hidden])]);
        let g = m.finish([(Logits, &x.l2_clip(2.0, 1e-6))]);
        check(&g, &[], &[1], &lc);
        for (p, l) in [(Pins::default(), 2e-5), (bf16_pins(), 6e-3)] {
            check_mut(&g, (p, 9, l), &lc, |v, _| {
                let u = w as usize;
                for (i, c) in [0.0, 0.01, 3.0].into_iter().enumerate() {
                    v[i * u..(i + 1) * u].fill(c);
                }
            });
        }
        if w == 37 || w == 64 {
            let gf = binary(w, Logits, |x, y| x.add(y).l2_clip(2.0, 1e-6).scale(0.5));
            check(&gf, &[], &[1, 9], &["ax8860_norm_post"]);
        }
    }
}

#[test]
fn norms_fuse_post() {
    let (np, rn) = (["ax8860_norm_post"], ["ax8860_rms_norm"]);
    let two = |ds: &[(DimName, u64)], ax: &[DimName]| {
        let m = model(ds);
        let p = || Port {
            role: Logits,
            ty: TensorType::new(
                ax.iter().map(|&d| DimExpr::Dim(d)).collect::<Vec<_>>(),
                DType::F32,
            ),
        };
        let [a, b] = m.entry(EntryKind::Forward, [p(), p()]);
        (m, a, b)
    };
    let shape_flat = || vec![Rows.into(), Heads * Hidden];
    let m2 = model(&[(Heads, 4), (Hidden, 32)]);
    let fp = Port {
        role: Logits,
        ty: TensorType::new(shape_flat(), DType::F32),
    };
    let [a] = m2.entry(EntryKind::Forward, [fp]);
    let k = a
        .act(Silu)
        .reshape([Rows, Heads, Hidden])
        .rms(1e-6)
        .scale(0.25);
    check(&m2.finish([(Logits, &k)]), &[], &[1, 5], &np);
    for act in [Sigmoid, Silu] {
        let (mg, u, v) = two(&[(Hidden, 64)], &[Rows, Hidden]);
        let w = Norm::declare(&mg, &mut Vec::new(), &[Hidden.into()]);
        let out = u.rms_norm(&w, 1e-6).mul(&v.act(act));
        let k = ["ax8860_rows:max_cores=1"];
        check(&mg.finish([(Logits, &out)]), &k, &[1, 5], &np);
    }
    let (ma, u, v) = two(&[(Hidden, 64)], &[Rows, Hidden]);
    let w = Norm::declare(&ma, &mut Vec::new(), &[Hidden.into()]);
    let out = v.add(&u.rms_norm(&w, 1e-6));
    let kw = ["ax8860_rows:split_w_min=64"];
    check(&ma.finish([(Logits, &out)]), &kw, &[1, 2, 5], &np);
    let g_sm = binary(64, Logits, |u, v| u.mul(v).softmax().shift(0.5));
    check(&g_sm, &[], &[1, 5], &np);
    let g_ord = binary(64, Logits, |u, v| v.add(&u.rms(1e-6)).act(Tanh));
    check(&g_ord, &[], &[1, 5], &["ax8860_rms_norm", "ax8860_map"]);
    for n in [2, 3] {
        let mut d = device(Pins::default());
        d.knobs
            .parse(&format!("ax8860_rows:max_cores={n}"))
            .unwrap();
        assert!(lower(&g_sm, 0, &[(Rows, 1)], &d).is_err());
    }
    // Absorbed expands: hc_post + grouped norm, hc_post + flat RMS, col scale.
    let hc = |p1: bool| {
        let mh = model(&[(Heads, 4), (Hidden, 64)]);
        let [hx, hy, hw] = mh.entry(
            EntryKind::Forward,
            [
                floats([Rows, Heads, Hidden]),
                floats([Rows, Hidden]),
                floats([Rows, Heads]),
            ],
        );
        let one: DimExpr = 1u64.into();
        let ye = hy
            .reshape(vec![Rows.into(), one.clone(), Hidden.into()])
            .expand(1, Heads);
        let we = hw
            .scale(0.25)
            .act(Sigmoid)
            .scale(2.0)
            .reshape(vec![Rows.into(), Heads.into(), one])
            .expand(2, Hidden);
        let st = hx.add(&ye.mul(&we));
        let out = if p1 {
            let gain = Vector::declare(&mh, &mut Vec::new(), &[Heads * Hidden]);
            let r = st.rms(1e-6).reshape(shape_flat());
            r.add(&r.mul_vector(&gain))
        } else {
            st.reshape(shape_flat()).rms(1e-6)
        };
        mh.finish([(Logits, &out), (Logits, &st)])
    };
    let g_hc = hc(true);
    let (kc, kp) = (["ax8860_rows:core_cycles=0"], ["ax8860_rows:fuse_post=0"]);
    check(&g_hc, &kc, &[1, 5, 8], &np);
    check(&g_hc, &kp, &[1, 5], &["ax8860_rms_norm", "ax8860_map"]);
    let kg = [
        "ax8860_rows:core_cycles=0",
        "ax8860_rows:split_group_min=64",
    ];
    check(&hc(false), &kg, &[1, 5, 8], &rn);
    let ms = model(&[(Hidden, 64)]);
    let f2 = floats([Rows, Hidden]);
    let [sa, sb, sc] = ms.entry(EntryKind::Forward, [f2.clone(), f2, floats([Rows])]);
    let se = sc
        .act(Sigmoid)
        .reshape(vec![Rows.into(), 1u64.into()])
        .expand(1, Hidden);
    let g_col = ms.finish([(Logits, &sa.add(&sb.mul(&se)))]);
    check(&g_col, &[], &[1, 5], &["ax8860_map"]);
    let ke = ["ax8860_rows:fuse_expand=0"];
    check(
        &g_col,
        &ke,
        &[5],
        &["ax8860_map", "ax8860_view", "ax8860_map"],
    );
}

#[test]
fn maps_match_reference() {
    let mp = &["ax8860_map"];
    let gate = |x: &Tensor, y: &Tensor| x.rms(1e-6).act(Silu).mul(&y.rms(1e-6));
    let rules = ["ax8860_rms_norm", "ax8860_norm_post"];
    check(&binary(5632, Logits, gate), &[], &[1, 64], &rules);
    for act in [
        Gelu, GeluTanh, Silu, Sigmoid, Exp, Tanh, Softplus, SignedSqrt,
    ] {
        let f = |x: &Tensor, y: &Tensor| x.scale(3.0).add(y).act(act).max(0.1).shift(0.5);
        check(&binary(100, Logits, f), &[], &[3], mp);
    }
    let m1 = model(&[(Heads, 2), (Hidden, 32)]);
    let [a, db, al] = m1.entry(
        EntryKind::Forward,
        [
            floats([Rows, Heads, Hidden]),
            floats([Heads, Hidden]),
            floats([Hidden]),
        ],
    );
    let g1 = m1.finish([(
        Logits,
        &a.add(&db).act(Softplus).mul(&al.act(Exp)).scale(-1.0),
    )]);
    check(&g1, &[], &[1, 5], mp);
    let k = ["ax8860_rows:fuse_branch=0"];
    check(&g1, &k, &[1], &["ax8860_map"; 2]);
    let m3 = model(&[(Heads, 64), (Hidden, 1)]);
    let [x] = m3.entry(EntryKind::Forward, [floats([Rows, Heads, Hidden])]);
    check(
        &m3.finish([(Logits, &x.scale(0.5).shift(1.0))]),
        &[],
        &[1, 8],
        mp,
    );
}

#[derive(Weights)]
struct Table {
    #[shape(Vocab, Hidden)]
    embed: Embed,
}

#[test]
fn gathers_select_rows() {
    for width in [48, 4112] {
        let g = table(&[Dim::bounded(Rows, 64)], 1003, width);
        check(&g, &[], &[1, 9, 64], &["ax8860_gather"]);
    }
}

#[test]
fn scores_candidates() {
    for width in [64, 4112] {
        let ds = [(Vocab, 1003), (Hidden, width)].map(|(n, v)| Dim::fixed(n, v));
        let bs = [(Rows, 64), (Candidates, 4096)].map(|(n, v)| Dim::bounded(n, v));
        let m = Model::new([bs.to_vec(), ds.to_vec()].concat());
        let w: Table = declare(&m);
        let ps = [floats([Rows, Hidden]), ids([Rows, Candidates])];
        let [h, listed] = m.entry(EntryKind::Step, ps);
        let h = h.reshape(vec![Rows.into(), DimExpr::Const(1), Hidden.into()]);
        let picked = m.embed(&listed, &w.embed);
        let g = m.finish([(
            Role::Logits,
            &h.matmul_rows(&picked).reshape([Rows, Candidates]),
        )]);
        for pins in [Pins::default(), bf16_pins()] {
            let mut p = Parity::new(&g, pins);
            for (r, c) in [(1, 7), (9, 300), (1, 600)] {
                let sz = [(Rows, r), (Candidates, c)];
                let xs = p.inputs(&sz);
                assert!(p.step(&sz, &xs, &["ax8860_scores"]) < 1e-2);
            }
        }
    }
}

#[test]
fn argmax_finds_first() {
    let (mut pt, ni, pi) = (floats([Rows, Hidden]), f32::NEG_INFINITY, f32::INFINITY);
    let devs = [Pins::default(), bf16_pins()].map(|p| device(p).ranked(vec![0; 4]).as_rank(2));
    let (e1, f): (&[u32], _) = (&[131_136, 65_569, 65_570], u32::from_le_bytes);
    let e2: &[u32] = &[148, 148, 148, 148, 75, 110, 74, 76, 76, 75, 74, 77];
    let e3: &[u32] = &[16, 16, 16, 16, 9, 11, 8, 10, 10, 11, 16, 16];
    for (n, k, b, e) in [(131_136, 1, 1, e1), (148, 4, 0, e2), (16, 4, 1, e3)] {
        let (m, w, z) = (model(&[(Hidden, n)]), (n / 4) as usize, (n / 2) as usize);
        pt.ty.dtype = [DType::F32, DType::Bf16][b];
        let ([x], q) = (m.entry(EntryKind::Forward, [pt.clone()]), [3.395e38, ni][b]);
        let (mut g, fm) = (m.finish([(Tokens, &x.top_k(k))]), ["f32", "bf16"][b]);
        g.nodes[0].ty.placement = tessera_graph::Placement::Split { axis: 1, groups: 0 };
        let p = lower(&g, 0, &[(Rows, 3)], &devs[b]).unwrap();
        let mut v = [vec![ni; w], vec![[f32::MIN, -3.38e38][b]; w], vec![0.0; w]].concat();
        (v[z], v[z + 1], v[z + 2], v[w + 1], v[z - 1]) = (q, q + 5e35, pi, -2e38, -2e38);
        let o = &Board::default().run(&p, &[], &[Values::f32(vec![3, w], v)])[0];
        let g0: Vec<_> = o.as_chunks::<4>().0.iter().copied().map(f).collect();
        assert!(p.steps[0].rule == "ax8860_argmax" && p.inputs[0].form.name() == fm && g0 == e);
    }
}

#[test]
fn masks_allow_logits() {
    for w in [112u64, 131_136] {
        let d = [(Hidden, w), (VocabWords, w.div_ceil(32)), (EditWords, 0)];
        let d = d.map(|(n, v)| Dim::fixed(n, v));
        let m = Model::new([vec![Dim::bounded(Rows, 64)], d.to_vec()].concat());
        let [x, bits] = m.entry(EntryKind::Forward, [floats([Rows, Hidden]), mask_port()]);
        let l = x.allow(&bits);
        let g = m.finish([(Role::Tokens, &l.top_k(1)), (Role::Logits, &l.shift(0.5))]);
        let r = ["ax8860_allow", "ax8860_argmax", "ax8860_map"];
        check(&g, &[], &[1, 9], &r);
    }
}

#[test]
fn softmax_weighs_rows() {
    for (width, rows) in [(40, &[1, 9, 64][..]), (32_768, &[1, 9])] {
        let g = binary(width, Role::Logits, |x, y| {
            let l = x.add(y);
            l.softmax().mul(&l).scale(width as f32 / 8.0).softmax()
        });
        check(&g, &[], rows, &["ax8860_softmax", "ax8860_softmax"]);
    }
}

fn model(dims: &[(DimName, u64)]) -> Model {
    let mut v = vec![Dim::bounded(Rows, 512)];
    v.extend(dims.iter().map(|&(d, n)| Dim::fixed(d, n)));
    Model::new(v)
}

#[test]
fn reduces_axes() {
    let r2 = ["ax8860_map", "ax8860_reduce"];
    let r3 = ["ax8860_map", "ax8860_map", "ax8860_reduce"];
    let bad = Pins::default().outputs(named("f16").unwrap());
    for count in [1u64, 4] {
        for mode in 0..3 {
            let m = model(&[(Heads, count), (Hidden, if count == 4 { 73 } else { 37 })]);
            let (y, rules): (_, &[&str]) = if mode == 0 {
                let ps = [floats([Rows, Heads, Hidden]), floats([Rows, Heads])];
                let [x, w] = m.entry(EntryKind::Forward, ps);
                (x.shift(0.5).mix(1, &w.shift(0.5)), &r3)
            } else {
                let [x] = m.entry(EntryKind::Forward, [floats([Rows, Heads, Hidden])]);
                let xs = x.shift(0.5);
                ([xs.mean(1), xs.max_axis(1)][mode - 1].clone(), &r2)
            };
            let g = m.finish([(Role::Logits, &y)]);
            let ks: &[&str] = if count == 4 {
                &[
                    "ax8860_reduce:tile_i=16",
                    "ax8860_reduce:inner_core_bytes=0",
                ]
            } else {
                &["ax8860_reduce:tile_i=16"]
            };
            check(&g, ks, &[1, 5], rules);
            if count == 4 && mode == 1 {
                assert!(lower(&g, 0, &[(Rows, 1)], &device(bad.clone())).is_err());
            }
        }
    }
    for width in [1u64, 5, 16, 37, 2048] {
        let m = model(&[(Heads, 3), (Hidden, width)]);
        let [x] = m.entry(EntryKind::Forward, [floats([Rows, Heads, Hidden])]);
        let g = m.finish([(Role::Logits, &x.mean(2))]);
        for knob in ["ax8860_reduce:row_group=1", "ax8860_reduce:row_bytes=0"] {
            check(&g, &[knob], &[1, 5], &["ax8860_reduce"]);
        }
    }
}

#[test]
fn copies_views() {
    let (v1, v2) = (["ax8860_view"], ["ax8860_map", "ax8860_view"]);
    let (d3, de): (&[_], &[_]) = (&[(Heads, 3), (Hidden, 12)], &[(Heads, 1), (Hidden, 19)]);
    let d4: &[_] = &[(Heads, 3), (Vocab, 5), (Hidden, 37)];
    let (a3, a4): (&[_], &[_]) = (&[Rows, Heads, Hidden], &[Rows, Heads, Vocab, Hidden]);
    for u in [false, true] {
        let role = [Role::Logits, Role::Tokens][u as usize];
        let dt = [DType::F32, DType::U32][u as usize];
        let ks = ["tile_w=16", "tile_r=2", "bufs=1"].map(|k| format!("ax8860_view:{k}"));
        let ks = [&*ks[0], &*ks[1], &*ks[2]];
        let rv = |g: Graph, rs: &[&str]| check(&g, &ks, &[1, 5, 29], rs);
        let pt = |s: &[DimName]| Port {
            role,
            ty: TensorType::new(s.iter().map(|&d| DimExpr::Dim(d)).collect::<Vec<_>>(), dt),
        };
        let one = |ds, ax, f: fn(Tensor) -> Tensor| {
            let m = model(ds);
            let [x] = m.entry(EntryKind::Forward, [pt(ax)]);
            m.finish([(role, &f(x))])
        };
        let (sl, rs): (fn(Tensor) -> Tensor, &[&str]) = match u {
            true => (|x| x.slice(2, 3u64, 5u64), &v1),
            false => (|x| x.shift(0.5).slice(2, 3u64, 5u64), &v2),
        };
        rv(one(d3, a3, sl), rs);
        if !u {
            let m = model(&[(Heads, 5), (Hidden, 7)]);
            let ps = [pt(&[Rows, Heads]), pt(&[Rows, Hidden])];
            let [a, b] = m.entry(EntryKind::Forward, ps);
            rv(m.finish([(role, &a.concat(&b))]), &v1);
            let bad = one(d3, a3, |x| x.permute(&[2, 1, 0]));
            assert!(lower(&bad, 0, &[(Rows, 2)], &device(Pins::default())).is_err());
            let wide = &[(Heads, 3), (Hidden, 514)];
            rv(one(wide, a3, |x| x.slice(2, Rows, 2u64)), &v1);
        }
        rv(one(de, a3, |x| x.expand(1, 3u64)), &v1);
        // Permute splits d1 below 4, outer at 4+.
        rv(one(d4, a4, |x| x.permute(&[0, 2, 1, 3])), &v1);
    }
    // Turned tiles, packed columns, then row copies.
    for (heads, width) in [(4, 130), (3, 1000), (40, 70), (300, 3)] {
        let m = model(&[(Heads, heads), (Hidden, width)]);
        let [x] = m.entry(EntryKind::Forward, [floats([Rows, Heads, Hidden])]);
        let g = m.finish([(Logits, &x.shift(0.5).permute(&[0, 2, 1]))]);
        let (knobs, rows): (&[_], &[_]) = match heads {
            3 => (&["ax8860_permute:max_cores=1"], &[1, 5, 17]),
            4 => (&[], &[36, 512]),
            _ => (&[], &[1, 5]),
        };
        check(&g, knobs, rows, &v2);
    }
    let m = model(&[(Heads, 4), (Hidden, 37)]);
    let [x] = m.entry(EntryKind::Forward, [floats([Rows, Heads, Hidden])]);
    let g = m.finish([(Logits, &x.shift(0.5).permute(&[1, 0, 2]))]);
    check(&g, &["ax8860_permute:tile_r=8"], &[5, 17, 36, 512], &v2);
}

type Mut = (Pins, u64, f64);
fn check_mut(g: &Graph, (p, r, l): Mut, k: &[&str], f: impl FnOnce(&mut [f32], &mut [Values])) {
    let mut pa = Parity::new(g, p);
    let kb = &mut pa.device.knobs;
    kb.parse("ax8860_extra_row:tile_w=16").unwrap();
    kb.parse("ax8860_extra_row:row_tile=16").unwrap();
    let mut xs = pa.inputs(&[(Rows, r)]);
    let (sh, mut v) = (xs[0].shape.clone(), xs[0].floats().unwrap().to_vec());
    f(&mut v, &mut xs);
    xs[0] = Values::f32(sh, v);
    assert!(pa.step(&[(Rows, r)], &xs, k) < l);
}

#[test]
fn runs_extra_rows() {
    let (er, ni, d) = ("ax8860_extra_row", f32::NEG_INFINITY, Pins::default());
    let m = model(&[(Hidden, 10)]);
    let norm = Norm::declare(&m, &mut Vec::new(), &[Hidden.into()]);
    let [x] = m.entry(EntryKind::Forward, [floats([Rows, Hidden])]);
    let y = x.center().rms(1e-6).rms_norm(&norm, 1e-6);
    let g = m.finish([(Logits, &y.max(0.0).unit_sum())]);
    let r = [er, er, er, "ax8860_map", er];
    check_mut(&g, (d.clone(), 205, 1e-4), &r, |v, _| v[..10].fill(0.0));
    for heads in [1, 4] {
        let mc = model(&[(Heads, heads), (Hidden, 20)]);
        let pc = [floats([Rows, Heads, Hidden]), ids([Rows])];
        let [xc, pc] = mc.entry(EntryKind::Forward, pc);
        let gc = mc.finish([(Logits, &xc.causal(&pc).softmax())]);
        let rc = [er, "ax8860_softmax"];
        check_mut(&gc, (bf16_pins(), 205, 6e-3), &rc, |v, xs| {
            v.chunks_mut(20).for_each(|r| (r[1], r[5]) = (ni, ni));
            xs[1] = Values::u32(vec![205], (0..205).map(|i| (i * 7) % 20).collect());
        });
    }
    let p_t = [floats([Rows, Hidden]), ids([Rows, DimName::Picks])];
    let mt = model(&[(Hidden, 20), (DimName::Picks, 6)]);
    let [xt, it] = mt.entry(EntryKind::Forward, p_t.clone());
    let gt = mt.finish([(Logits, &xt.take(&it))]);
    for (p, nr) in [(d.clone(), 8u64), (bf16_pins(), 67u64)] {
        check_mut(&gt, (p, nr, 6e-3), &[er], |v, xs| {
            (v[1], v[5], v[23]) = (ni, f32::INFINITY, ni);
            let iv = (0..(nr * 6) as u32).map(|i| if i % 7 == 0 { u32::MAX } else { (i * 5) % 22 });
            xs[1] = Values::u32(vec![nr as usize, 6], iv.collect());
        });
    }
    let ms = Model::new(vec![
        Dim::bounded(Rows, 4096),
        Dim::fixed(Hidden, 129_280),
        Dim::fixed(DimName::Picks, 4),
    ]);
    let [x0, i0] = ms.entry(EntryKind::Forward, p_t);
    let mut gs = ms.finish([(Logits, &x0.take(&i0))]);
    gs.nodes[0].ty.placement = tessera_graph::Placement::Split { axis: 1, groups: 0 };
    let dv = device(bf16_pins()).ranked(vec![0, 1, 2, 3]).as_rank(1);
    let ps = lower(&gs, 0, &[(Rows, 1)], &dv).unwrap();
    let p2k = lower(&gs, 0, &[(Rows, 2048)], &dv).unwrap();
    let mut xv = vec![0.0f32; 32_320];
    (xv[0], xv[32_319]) = (3.5, ni);
    let ix = Values::u32(vec![1, 4], vec![32_319, 32_320, 64_639, 64_640]);
    let o = Board::default().run(&ps, &[], &[Values::f32(vec![1, 32_320], xv), ix]);
    let w: Vec<u8> = [0.0f32, 3.5, ni, 0.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    assert!(ps.steps[0].rule == er && p2k.steps[0].rule == er && o[0] == w);
    let p8 = &[15u32, 16, 5, 0, u32::MAX, 2, 4, 1][..];
    let p101: Vec<u32> = (0..101u32)
        .map(|i| if i % 13 == 0 { u32::MAX } else { (i * 7) % 18 })
        .collect();
    for (tr, w, pk) in [
        (768, 1, &[513][..]),
        (768, 3, &p8[..5]),
        (16, 516, p8),
        (16, 3, &p101[..]),
    ] {
        let m = model(&[(Vocab, tr), (Hidden, w)]);
        let pt = [floats([Vocab, Hidden]), ids([Vocab, Hidden]), ids([Rows])];
        let [tf, tu, ig] = m.entry(EntryKind::Forward, pt);
        let gg = m.finish([(Logits, &tf.gather(&ig)), (Tokens, &tu.gather(&ig))]);
        let tv = (0..(tr * w) as u32).map(|i| u32::MAX - i * 97).collect();
        let ut = Values::u32(vec![tr as usize, w as usize], tv);
        for pins in [d.clone(), bf16_pins()] {
            check_mut(&gg, (pins, pk.len() as u64, 6e-3), &[er, er], |v, xs| {
                (v[0], xs[1], xs[2]) = (ni, ut.clone(), u32t(pk.to_vec()));
            });
        }
    }
    let mcast = model(&[(Hidden, 10)]);
    let ps = [ids([Rows, Hidden]), floats([Rows, Hidden])];
    let [iu, xf] = mcast.entry(EntryKind::Forward, ps);
    let (c0, c1) = (iu.cast(DType::F32).cast(DType::U32), xf.cast(DType::U32));
    let gcast = mcast.finish([(Tokens, &c0), (Tokens, &c1), (Logits, &xf.cast(DType::F32))]);
    let u0 = Values::u32(vec![68, 10], (0..680).collect());
    for (pins, big) in [(bf16_pins(), 0.0), (d.clone(), 16_777_216.0)] {
        let fv = (0..680).map(|i| i as f32 * 0.25 + big).collect();
        let xs = [u0.clone(), Values::f32(vec![68, 10], fv)];
        let mut pa = Parity::new(&gcast, pins);
        pa.device.knobs.parse("ax8860_extra_row:tile_w=16").unwrap();
        pa.device
            .knobs
            .parse("ax8860_extra_row:row_tile=2")
            .unwrap();
        assert!(pa.step(&[(Rows, 68)], &xs, &[er; 4]) < 6e-3);
    }
    let mw = model(&[(Hidden, 2060)]);
    let [xw] = mw.entry(EntryKind::Forward, [floats([Rows, Hidden])]);
    let gw = mw.finish([(Logits, &xw.cast(DType::F32))]);
    let xwv = [Values::f32(
        vec![1, 2060],
        (0..2060).map(|i| i as f32 * 0.1).collect(),
    )];
    assert!(Parity::new(&gw, bf16_pins()).step(&[(Rows, 1)], &xwv, &[er]) < 6e-3);
    let p16 = Pins::all(named("f16").unwrap());
    assert!(lower(&g, 0, &[(Rows, 2)], &device(p16)).is_err());
}

#[test]
fn gathers_kept_sequences() {
    use DimName::{Context, Picks, Seqs};
    let (bf, f3) = (named("bf16").unwrap(), named("f32").unwrap());
    let kg = "ax8860_kept_gather";
    let mx = |a, b| (Pins::default().kept(a).outputs(b), 6e-3);
    let (m1, m2) = (mx(bf, f3), mx(f3, bf));
    // The append needs kept rows of whole 32-byte beats.
    let cs = [(Pins::default(), 0.0), m2, (bf16_pins(), 6e-3), m1];
    let (k0, k1) = (["core_bytes=0", "tile_k=4"], ["tile_f=16", "tile_k=4"]);
    for (feat, np, k, knobs, most) in [(64, 6, 12, k0, 4), (40, 6, 12, k1, 2), (64, 1, 16, k0, 4)] {
        let b = [(Seqs, 4), (Rows, 64), (Picks, 8), (Context, 16)];
        let mut ds = vec![Dim::fixed(Hidden, feat)];
        ds.extend(b.map(|(n, v)| Dim::bounded(n, v)));
        let m = Model::new(ds);
        let (fl, id) = (floats([Rows, Hidden]), ids([Rows]));
        let [v, s, pos, pk_p] = m.entry(EntryKind::Step, [fl, id.clone(), id, ids([Picks])]);
        let c = m.kept(TensorType::new([Seqs, Context, Hidden], DType::F32));
        let g = m.finish([(Role::Logits, &v.append(&c, [&s, &pos]).gather(&pk_p))]);
        let sz = [(Seqs, 4), (Rows, 4 * k), (Picks, np), (Context, k)];
        let pk = &[2, 0, u32::MAX, 4, 1, 0][..np as usize];
        for (pins, lim) in cs.iter().take(most).cloned() {
            let mut p = Parity::new(&g, pins);
            let _ = knobs.map(|x| p.device.knobs.parse(&format!("{kg}:{x}")).unwrap());
            let mut x = p.inputs(&sz);
            let mut rows = x[0].floats().unwrap().to_vec();
            rows[..3].copy_from_slice(&[f32::NEG_INFINITY, f32::INFINITY, f32::NAN]);
            x[0] = Values::f32(x[0].shape.clone(), rows);
            let n = k as u32;
            let (sl, ps) = (0..4 * n).map(|r| (r / n, r % n)).unzip();
            (x[1], x[2], x[3]) = (u32t(sl), u32t(ps), u32t(pk.to_vec()));
            assert!(p.step(&sz, &x, &["ax8860_append", kg]) <= lim);
        }
        for (name, ok) in [("ring", true), ("paged", false)] {
            let mut r = device(Pins::default());
            r.kept = tessera_lower::kept::named(name).unwrap();
            assert_eq!(lower(&g, 0, &sz, &r).is_ok(), ok);
        }
    }
}

#[test]
fn scales_rows() {
    let (ls, d, f) = ("ax8860_log_scale", Pins::default(), |s| named(s).unwrap());
    let mx = |a, b| d.clone().activations(f(a)).outputs(f(b));
    let pt = [floats([Rows, DimName::Heads, Hidden]), ids([Rows])];
    for (h, w, pins, lim, ks) in [
        (4, 16, d.clone(), 2e-5, "core_rows=2,max_cores=3"),
        (4, 16, bf16_pins(), 6e-3, "tile_w=16,row_tile=2"),
        (4, 16, mx("bf16", "f32"), 6e-3, "max_cores=1"),
        (4, 16, mx("f32", "bf16"), 6e-3, "core_rows=4"),
        (1, 10, d, 2e-5, "tile_w=16"),
        (1, 37, bf16_pins(), 6e-3, "tile_w=16"),
    ] {
        let m = model(&[(DimName::Heads, h), (Hidden, w)]);
        let [x, pos] = m.entry(EntryKind::Forward, pt.clone());
        let g = m.finish([(Logits, &x.log_scale(&pos, 4.0, 0.1))]);
        let mut pa = Parity::new(&g, pins);
        ks.split(',')
            .for_each(|k| pa.device.knobs.parse(&format!("{ls}:{k}")).unwrap());
        let mut xs = pa.inputs(&[(Rows, 6)]);
        xs[1] = Values::u32(vec![6], vec![0, 3, 4, 15, 255, 8192]);
        assert!(pa.step(&[(Rows, 6)], &xs, &[ls]) < lim);
    }
}

#[test]
fn balances_matrices() {
    for (eps, pad) in [(0.25, true), (1e-6, false)] {
        let m = model(&[(Hidden, 24), (Heads, 4)]);
        let [x] = m.entry(EntryKind::Forward, [floats([Rows, Hidden])]);
        let cells = x.slice(1, 8u64, 16u64);
        let mut c = cells.reshape(vec![Rows.into(), Heads.into(), Heads.into()]);
        c = c.softmax().shift(eps);
        for _ in 0..5 {
            c = c.permute(&[0, 2, 1]);
            let e = c.slice(2, 0u64, 1u64).scale(0.0).shift(eps);
            let wide = pad.then(|| c.concat(&e).unit_sum().slice(2, 0u64, Heads));
            c = wide.unwrap_or_else(|| c.unit_sum());
        }
        let g = m.finish([(Logits, &c)]);
        let blocks = ["tile=3", "core_rows=8", "lines=0", "matrix_loop=2"]
            .map(|k| format!("ax8860_sinkhorn:{k}"));
        let blocks: Vec<&str> = blocks.iter().map(String::as_str).collect();
        check(&g, &blocks, &[1, 8], &["ax8860_sinkhorn"]);
        check(
            &g,
            &["ax8860_sinkhorn:lines_loop=2"],
            &[1, 5],
            &["ax8860_sinkhorn"],
        );
    }
}
