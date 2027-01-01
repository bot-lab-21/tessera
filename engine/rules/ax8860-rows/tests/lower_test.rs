use DimName::{Candidates, EditWords, Heads, Hidden, Rows, Vocab, VocabWords};
use tessera_ax8860_axk::testutil::{Board, Parity, bf16_pins, device};
use tessera_ax8860_rows as _;
use tessera_graph::Role::{self, Logits, Tokens};
use tessera_graph::{Act::*, DType, Dim, DimExpr, DimName, EntryKind, Graph, Port, TensorType};
use tessera_interp::{Store, Tensor as Values, run_kept};
use tessera_lower::{Pins, form::named, lower};
use tessera_testkit::graphs::{floats, ids, residual_norm};
use tessera_trace::{Embed, Model, Norm, Tensor, Weights, declare, mask_port};

fn binary(width: u64, role: Role, f: impl Fn(&Tensor, &Tensor) -> Tensor) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 64), Dim::fixed(Hidden, width)]);
    let p = || floats([Rows, Hidden]);
    let [x, y] = m.entry(EntryKind::Forward, [p(), p()]);
    m.finish([(role, &f(&x, &y))])
}

fn check(g: &Graph, rows: &[u64], rules: &[&str]) {
    for (pins, most) in [(Pins::default(), 2e-5), (bf16_pins(), 6e-3)] {
        let mut p = Parity::new(g, pins);
        for &m in rows {
            let x = p.inputs(&[(Rows, m)]);
            assert!(p.step(&[(Rows, m)], &x, rules) < most, "{m} rows");
        }
    }
}

#[test]
fn norms_follow_sums() {
    let r = ["ax8860_rms_norm", "ax8860_rms_norm", "ax8860_map"];
    for w in [1024, 4112] {
        let g = residual_norm(&[Dim::bounded(Rows, 64)], w);
        check(&g, &[1, 9, 64], &r);
    }
    let lc = ["ax8860_l2_clip"];
    for w in [10u64, 37, 64, 4096] {
        let m = Model::new(vec![Dim::bounded(Rows, 16), Dim::fixed(Hidden, w)]);
        let [x] = m.entry(EntryKind::Forward, [floats([Rows, Hidden])]);
        let g = m.finish([(Logits, &x.l2_clip(2.0, 1e-6))]);
        check(&g, &[1], &lc);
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
            check(&gf, &[1, 9], &["ax8860_l2_clip", "ax8860_map"]);
        }
    }
}

#[test]
fn maps_match_reference() {
    let gate = |x: &Tensor, y: &Tensor| x.rms(1e-6).act(Silu).mul(&y.rms(1e-6));
    let rules = ["ax8860_rms_norm", "ax8860_rms_norm", "ax8860_map"];
    check(&binary(5632, Logits, gate), &[1, 64], &rules);
    for act in [
        Gelu, GeluTanh, Silu, Sigmoid, Exp, Tanh, Softplus, SignedSqrt,
    ] {
        let f = |x: &Tensor, y: &Tensor| x.scale(3.0).add(y).act(act).max(0.1).shift(0.5);
        check(&binary(100, Logits, f), &[3], &["ax8860_map"]);
    }
}

#[derive(Weights)]
struct Table {
    #[shape(Vocab, Hidden)]
    embed: Embed,
}

#[test]
fn gathers_select_rows() {
    for (width, normed) in [(48, false), (4112, true)] {
        let ds = [(Vocab, 1003), (Hidden, width)].map(|(n, v)| Dim::fixed(n, v));
        let m = Model::new([vec![Dim::bounded(Rows, 64)], ds.to_vec()].concat());
        let w: Table = declare(&m);
        let [ids] = m.entry(EntryKind::Forward, [ids([Rows])]);
        let picked = m.embed(&ids, &w.embed);
        let (out, rules): (_, &[&str]) = match normed {
            true => (picked.rms(1e-6), &["ax8860_gather", "ax8860_rms_norm"]),
            false => (picked, &["ax8860_gather"]),
        };
        check(&m.finish([(Role::Logits, &out)]), &[1, 9, 64], rules);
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
    // Sums of small integers are exact in bf16.
    let coarse = |x: Values| {
        let vs = x.floats().unwrap().iter().map(|v| (v * 4.0).round());
        Values::f32(x.shape.clone(), vs.collect())
    };
    for width in [100, 151_936] {
        let g = binary(width, Role::Tokens, |x, y| x.add(y).top_k(1));
        for pins in [Pins::default(), bf16_pins()] {
            let mut p = Parity::new(&g, pins);
            for rows in [1, 9] {
                let xs: Vec<_> = p.inputs(&[(Rows, rows)]).into_iter().map(coarse).collect();
                p.step(&[(Rows, rows)], &xs, &["ax8860_map", "ax8860_argmax"]);
            }
        }
    }
}

#[test]
fn masks_allow_logits() {
    for w in [112u64, 151_936] {
        let d = [(Hidden, w), (VocabWords, w.div_ceil(32)), (EditWords, 0)];
        let d = d.map(|(n, v)| Dim::fixed(n, v));
        let m = Model::new([vec![Dim::bounded(Rows, 64)], d.to_vec()].concat());
        let [x, bits] = m.entry(EntryKind::Forward, [floats([Rows, Hidden]), mask_port()]);
        let l = x.allow(&bits);
        let g = m.finish([(Role::Tokens, &l.top_k(1)), (Role::Logits, &l)]);
        check(&g, &[1, 9], &["ax8860_allow", "ax8860_argmax"]);
    }
}

#[test]
fn softmax_weighs_rows() {
    for (width, rows) in [(40, &[1, 9, 64][..]), (32_768, &[1, 9])] {
        let g = binary(width, Role::Logits, |x, y| {
            let l = x.add(y);
            l.softmax().mul(&l).scale(width as f32 / 8.0).softmax()
        });
        check(&g, rows, &["ax8860_softmax", "ax8860_softmax"]);
    }
}

fn run_tiled(g: &Graph, knob: &str, u: bool, rules: &[&str]) {
    let bfo = bf16_pins().outputs(named("bf16").unwrap());
    let sets: &[(Pins, f64)] = match u {
        true => &[(Pins::default(), 0.0)],
        false => &[(Pins::default(), 2e-5), (bf16_pins(), 8e-3), (bfo, 8e-3)],
    };
    for (pins, lim) in sets {
        let mut p = Parity::new(g, pins.clone());
        p.device.knobs.parse(knob).unwrap();
        for r in [1u64, 5] {
            let inp = p.inputs(&[(Rows, r)]);
            assert!(p.step(&[(Rows, r)], &inp, rules) <= *lim);
        }
    }
}

fn model(dims: &[(DimName, u64)]) -> Model {
    let mut v = vec![Dim::bounded(Rows, 8)];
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
            let m = model(&[(Heads, count), (Hidden, 37)]);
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
            run_tiled(&g, "ax8860_reduce:tile_i=16", false, rules);
            if count == 4 && mode == 1 {
                assert!(lower(&g, 0, &[(Rows, 1)], &device(bad.clone())).is_err());
            }
        }
    }
}

#[test]
fn means_of_rows() {
    for width in [1u64, 5, 16, 37, 2048] {
        let m = model(&[(Heads, 3), (Hidden, width)]);
        let [x] = m.entry(EntryKind::Forward, [floats([Rows, Heads, Hidden])]);
        let g = m.finish([(Role::Logits, &x.mean(2))]);
        for knob in ["ax8860_reduce:row_group=1", "ax8860_reduce:row_bytes=0"] {
            run_tiled(&g, knob, false, &["ax8860_reduce"]);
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
        let rv = |g: Graph, rs: &[&str]| run_tiled(&g, "ax8860_view:tile_w=16", u, rs);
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
            rv(one(d3, a3, |x| x.slice(2, Rows, 2u64)), &v1);
        }
        rv(one(de, a3, |x| x.expand(1, 3u64)), &v1);
        // Permute splits d1 below 4, outer at 4+.
        rv(one(d4, a4, |x| x.permute(&[0, 2, 1, 3])), &v1);
    }
}

type Mut = (Pins, u64, f64);
fn check_mut(g: &Graph, (p, r, l): Mut, k: &[&str], f: impl FnOnce(&mut [f32], &mut [Values])) {
    let mut pa = Parity::new(g, p);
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
    check_mut(&g, (d.clone(), 4, 1e-4), &r, |v, _| v[..10].fill(0.0));
    let mc = model(&[(Hidden, 12)]);
    let [xc, pc] = mc.entry(EntryKind::Forward, [floats([Rows, Hidden]), ids([Rows])]);
    let gc = mc.finish([(Logits, &xc.causal(&pc).softmax())]);
    let rc = [er, "ax8860_softmax"];
    check_mut(&gc, (bf16_pins(), 4, 6e-3), &rc, |v, xs| {
        (0..4).for_each(|r| (v[r * 12 + 1], v[r * 12 + 5]) = (ni, ni));
        xs[1] = Values::u32(vec![4], vec![0, 5, 11, 3]);
    });
    let mt = model(&[(Hidden, 20), (DimName::Picks, 3)]);
    let pt = [floats([Rows, Hidden]), ids([Rows, DimName::Picks])];
    let [xt, it] = mt.entry(EntryKind::Forward, pt);
    let gt = mt.finish([(Role::Logits, &xt.take(&it))]);
    let tk = vec![0, 19, u32::MAX, 5, 2, 18, 1, 0, 10, 19, 15, 7];
    check_mut(&gt, (d.clone(), 4, 1e-5), &[er], |v, xs| {
        (v[1], v[5], v[23]) = (ni, ni, ni);
        xs[1] = Values::u32(vec![4, 3], tk);
    });
    let pt = lower(&gt, 0, &[(Rows, 4)], &device(d.clone())).unwrap();
    assert_eq!(pt.steps[0].kernel.load(0).unwrap().reads[0], 320.0);
    let mg = model(&[(Vocab, 6), (Hidden, 6)]);
    let [tbl, ig] = mg.entry(EntryKind::Forward, [floats([Vocab, Hidden]), ids([Rows])]);
    let gg = mg.finish([(Role::Logits, &tbl.gather(&ig))]);
    for pins in [d.clone(), bf16_pins()] {
        check_mut(&gg, (pins, 4, 6e-3), &[er], |v, xs| {
            v[6..12].fill(ni);
            xs[1] = Values::u32(vec![4], vec![5, 0, 3, u32::MAX]);
        });
    }
    let (mcast, dt) = (model(&[(Hidden, 10)]), (DType::F32, DType::U32));
    let ps = [ids([Rows, Hidden]), floats([Rows, Hidden])];
    let [iu, xf] = mcast.entry(EntryKind::Forward, ps);
    let (c0, c1) = (iu.cast(dt.0).cast(dt.1), xf.cast(dt.1));
    let gcast = mcast.finish([(Tokens, &c0), (Tokens, &c1)]);
    let mut fv = [0.5, 0.7, 1.5, 1.7, 2.5, 2.99, 100.6, 0.0, 1.0, 12.7].repeat(2);
    let u0 = Values::u32(vec![2, 10], (0..20).collect());
    for (pins, big) in [(bf16_pins(), false), (d, true)] {
        let _ = big.then(|| (fv[8], fv[9]) = (8_388_609.0, 16_777_216.0));
        let plan = lower(&gcast, 0, &[(Rows, 2)], &device(pins)).unwrap();
        let x_u = [u0.clone(), Values::f32(vec![2, 10], fv.clone())];
        let got = Board::default().run(&plan, &[], &x_u);
        let want = run_kept(&gcast, &[], &mut Store::default(), 0, &x_u).unwrap();
        let to_u = |&b: &[u8; 4]| u32::from_le_bytes(b) as usize;
        for i in 0..2 {
            let gu: Vec<_> = got[i].as_chunks::<4>().0.iter().map(to_u).collect();
            assert_eq!(gu, want[i].indices().unwrap());
        }
    }
    let p16 = Pins::all(named("f16").unwrap());
    assert!(lower(&g, 0, &[(Rows, 2)], &device(p16)).is_err());
}

#[test]
fn gathers_kept_sequences() {
    use DimName::{Context, Picks, Seqs};
    let (bf, f3) = (named("bf16").unwrap(), named("f32").unwrap());
    let (kg, d, ni) = ("ax8860_kept_gather", Pins::default(), f32::NEG_INFINITY);
    let mx = |a, b| (d.clone().kept(a).outputs(b), 6e-3f32);
    let (m1, m2) = (mx(bf, f3), mx(f3, bf));
    let cs = [(d.clone(), 0.0), (bf16_pins(), 6e-3), m1, m2];
    let (k0, k1) = (["core_bytes=0", "tile_k=4"], ["tile_f=16", "tile_k=4"]);
    for (feat, np, k, knobs) in [(64, 6, 12, k0), (37, 6, 12, k1), (64, 1, 16, k0)] {
        let b = [(Seqs, 4), (Rows, 64), (Picks, 8), (Context, 16)];
        let mut ds = vec![Dim::fixed(Hidden, feat)];
        ds.extend(b.map(|(n, v)| Dim::bounded(n, v)));
        let m = Model::new(ds);
        let (fl, id) = (floats([Rows, Hidden]), ids([Rows]));
        let [v, s, pos, pk_p] = m.entry(EntryKind::Step, [fl, id.clone(), id, ids([Picks])]);
        let c = m.kept(TensorType::new([Seqs, Context, Hidden], DType::F32));
        let g = m.finish([(Role::Logits, &v.append(&c, [&s, &pos]).gather(&pk_p))]);
        let (f, ku) = (feat as usize, k as usize);
        let sz = [(Seqs, 4), (Rows, 4 * k), (Picks, np), (Context, k)];
        let pk = &[2, 0, u32::MAX, 4, 1, 0][..np as usize];
        let pkv = Values::u32(vec![pk.len()], pk.to_vec());
        let val = |i| ((i % 29) as f32 - 14.0) * 0.25;
        let mut tbl: Vec<f32> = (0..64 * f).map(val).collect();
        (tbl[0], tbl[1], tbl[2], tbl[48 * f]) = (ni, f32::INFINITY, f32::NAN, ni);
        let zeros = vec![0.0f32; 16 * f];
        for (pins, lim) in cs.clone() {
            let mut dev = device(pins);
            let _ = knobs.map(|x| dev.knobs.parse(&format!("{kg}:{x}")).unwrap());
            let mut plan = lower(&g, 0, &sz, &dev).unwrap();
            assert_eq!(plan.steps.last().unwrap().rule, kg);
            let (kf, of) = (plan.kept[0].1.form, plan.outputs[0].slot.form);
            let rv = kf.unpack_all(&kf.pack(&tbl));
            plan.steps.drain(..plan.steps.len() - 1);
            plan.inputs = vec![plan.kept.pop().unwrap().1, plan.inputs[3]];
            let inp = [Values::f32(vec![4, 16, f], rv.clone()), pkv.clone()];
            let out = of.unpack_all(&Board::default().run(&plan, &[], &inp)[0]);
            for (ri, &id) in pk.iter().enumerate() {
                let s = id as usize * 16 * f;
                let want = if id < 4 { &rv[s..] } else { &zeros };
                for j in 0..ku * f {
                    let (a, w) = (out[ri * ku * f + j], want[j]);
                    let nan =
                        w.is_nan() && (a.is_nan() || (kf.name() != of.name() && a.is_infinite()));
                    assert!(nan || (a.is_infinite() && a == w) || (a - w).abs() <= lim);
                }
            }
        }
        for (name, ok) in [("ring", true), ("paged", false)] {
            let mut r = device(d.clone());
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
