use tessera_graph::{DType, Dim, DimExpr, EntryKind, Graph, Hca, Port, Role, Size, TensorType};
use tessera_hca as _;
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load};
use tessera_lower::{Device, Pins, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_trace::DimName::{self, Context, HeadDim, Heads, Rows, Seqs};
use tessera_trace::{Model, PathSeg};

const CR: DimName = DimName::named("CompRatio");
const HS: DimName = DimName::named("HcaState");
const RP: DimName = DimName::named("RopePos");
const RH: DimName = DimName::named("RopeHalf");
macro_rules! sh {
    ($($x:expr),*) => { vec![$(DimExpr::from($x)),*] };
}
type Form = (&'static str, Pins, &'static dyn Load);

fn fill(n: usize, m: usize, o: f32) -> Vec<f32> {
    let v = |i: usize| ((i * m + 13) % 29) as f32 - 14.0;
    (0..n).map(|i| v(i) * 0.08 + o).collect()
}

fn p(d: impl Into<tessera_graph::Shape>, dt: DType) -> Port {
    let (role, ty) = (Role::Tokens, TensorType::new(d, dt));
    Port { role, ty }
}

fn dim(name: DimName, n: usize, bounded: bool) -> Dim {
    let mk: fn(u64) -> Size = if bounded { Size::Bounded } else { Size::Fixed };
    let size = mk(n as u64);
    Dim { name, size }
}

fn build(d: [usize; 7], ragged: bool) -> (Graph, Vec<Tensor>) {
    let [seqs, ctx, heads, hd, ratio, win, rope] = d;
    let half = rope / 2;
    let ang = |j: usize| (j / half) as f64 / 1e4f64.powf((2 * (j % half)) as f64 / rope as f64);
    let tab = |f: fn(f64) -> f64| (0..ctx * half).map(|j| f(ang(j)) as f32).collect();
    let ws = vec![
        Tensor::f32(vec![ratio, hd], fill(ratio * hd, 17, 0.02)),
        Tensor::f32(vec![hd], fill(hd, 19, 1.0)),
        Tensor::f32(vec![ctx, half], tab(f64::cos)),
        Tensor::f32(vec![ctx, half], tab(f64::sin)),
        Tensor::f32(vec![heads], fill(heads, 7, 0.0)),
    ];
    let mut fixed = vec![(Seqs, seqs), (Heads, heads), (HeadDim, hd)];
    fixed.extend([(CR, ratio), (RP, ctx), (RH, half)]);
    let mut dims: Vec<Dim> = fixed.into_iter().map(|(n, v)| dim(n, v, false)).collect();
    dims.push(dim(Context, ctx, ragged));
    let st = ctx / ratio + 2 * ratio;
    let hs = [dim(HS, st, false), dim(Rows, seqs * ctx, true)];
    dims.extend(hs.into_iter().filter(|_| ragged));
    let m = Model::new(dims);
    let wt = |n: &str, s: &[DimName]| {
        let s: Vec<DimExpr> = s.iter().map(|&x| x.into()).collect();
        m.weight(&[PathSeg::Field(n.into())], TensorType::new(s, DType::F32))
    };
    let ape = wt("ape", &[CR, HeadDim]);
    let norm = wt("norm", &[HeadDim]);
    let (cos, sin) = (wt("cos", &[RP, RH]), wt("sin", &[RP, RH]));
    let sinks = wt("sinks", &[Heads]);
    let scale = (hd as f32).sqrt().recip();
    let (ratio, window, rope) = (ratio as u32, win as u32, rope as u32);
    let cfg = Hca {
        ratio,
        window,
        rope,
        scale,
        eps: 1e-5,
        state: None,
    };
    let s4 = sh![Seqs, Context, 1u64, HeadDim];
    let f = |s: Vec<DimExpr>| p(s, DType::F32);
    let out = if !ragged {
        let s3 = || sh![Seqs, Context, HeadDim];
        let q4 = sh![Seqs, Context, Heads, HeadDim];
        let ins = [f(q4), f(s4), f(s3()), f(s3())];
        let [q, swa, kv, sc] = m.entry(EntryKind::Forward, ins);
        m.hca(cfg, [&q, &swa, &kv, &sc, &ape, &norm, &cos, &sin, &sinks])
    } else {
        let kv_k = m.kept(TensorType::new(s4, DType::F32));
        let st_k = m.kept(TensorType::new([Seqs, HS, HeadDim], DType::F32));
        let r2 = || sh![Rows, HeadDim];
        let q3 = sh![Rows, Heads, HeadDim];
        let s3 = sh![Rows, 1u64, HeadDim];
        let ids = || p([Rows], DType::U32);
        let ins = [f(q3), f(s3), f(r2()), f(r2()), ids(), ids()];
        let [q, swa, kv, sc, sl, ps] = m.entry(EntryKind::Step, ins);
        let swa = swa.append(&kv_k, [&sl, &ps]);
        let args = [&q, &swa, &kv, &sc, &ape, &norm, &cos, &sin, &sinks];
        m.hca_rows(cfg, args, [&sl, &ps], &st_k)
    };
    (m.finish([(Role::Tokens, &out)]), ws)
}

fn err(a: &[f32], b: &[f32]) -> f32 {
    let d = a.iter().zip(b).map(|(x, y)| (x - y).abs());
    d.fold(0.0f32, f32::max)
}

fn check(d: [usize; 7], chunks_list: &[Vec<usize>], forms: &[Form]) {
    let [seqs, ctx, heads, hd, _, _, _] = d;
    let ((gw, ws), (gs, _)) = (build(d, false), build(d, true));
    let n = seqs * ctx * hd;
    let (qd, sd) = (fill(n * heads, 37, 0.0), fill(n, 23, 0.05));
    let (kd, cd) = (fill(n, 29, -0.04), fill(n, 31, 0.03));
    let win = [
        Tensor::f32(vec![seqs, ctx, heads, hd], qd.clone()),
        Tensor::f32(vec![seqs, ctx, 1, hd], sd.clone()),
        Tensor::f32(vec![seqs, ctx, hd], kd.clone()),
        Tensor::f32(vec![seqs, ctx, hd], cd.clone()),
    ];
    let wv: Vec<_> = win.iter().map(Tensor::view).collect();
    for s in runs() {
        for (tag, pins, form) in forms {
            let rt = |t: &Tensor| Tensor::f32(t.shape.clone(), form.roundtrip(t.floats().unwrap()));
            let rtw: Vec<_> = ws.iter().map(rt).collect();
            let want = tessera_interp::run(&gw, &rtw, 0, &win).unwrap();
            let wf = want[0].floats().unwrap();
            let dev = Device::guess(&s).pinned(pins.clone());
            let loaded = |mut r: Box<dyn Run>| {
                rtw.iter()
                    .enumerate()
                    .for_each(|(i, t)| r.load(i as u32, t.view()).unwrap());
                r
            };
            let mut r = loaded(open(lower(&gw, 0, &[], &dev).unwrap(), &s).unwrap());
            assert!(
                err(r.run(&wv).unwrap()[0].floats().unwrap(), wf) < 1e-4,
                "whole {tag}"
            );
            for chunks in chunks_list {
                let (mut sr, mut cur): (Option<Box<dyn Run>>, usize) = (None, 0);
                for &len in chunks {
                    let rows = seqs * len;
                    let sizes = [(Context, ctx as u64), (Rows, rows as u64)];
                    let sp = lower(&gs, 0, &sizes, &dev).unwrap();
                    let r = match sr.as_mut() {
                        Some(r) => r.replan(&sp).map(|_| r).unwrap(),
                        None => sr.insert(loaded(open(sp, &s).unwrap())),
                    };
                    let ids: Vec<(usize, usize)> = (0..seqs)
                        .flat_map(|sq| (cur..cur + len).map(move |po| (sq, po)))
                        .collect();
                    let pick = |src: &[f32], w: usize| -> Vec<f32> {
                        let at = |&(sq, po): &(usize, usize)| &src[(sq * ctx + po) * w..][..w];
                        ids.iter().flat_map(at).copied().collect()
                    };
                    let ids_of = |f: fn(&(usize, usize)) -> usize| {
                        Tensor::u32(vec![rows], ids.iter().map(|x| f(x) as u32).collect())
                    };
                    let sin = [
                        Tensor::f32(vec![rows, heads, hd], pick(&qd, heads * hd)),
                        Tensor::f32(vec![rows, 1, hd], pick(&sd, hd)),
                        Tensor::f32(vec![rows, hd], pick(&kd, hd)),
                        Tensor::f32(vec![rows, hd], pick(&cd, hd)),
                        ids_of(|x| x.0),
                        ids_of(|x| x.1),
                    ];
                    let sv: Vec<_> = sin.iter().map(Tensor::view).collect();
                    let got = r.run(&sv).unwrap().remove(0).floats().unwrap().to_vec();
                    assert!(err(&got, &pick(wf, heads * hd)) < 1e-4, "ragged {tag}");
                    cur += len;
                }
            }
        }
    }
}

#[test]
fn hca_parity() {
    let bf16_wa = Pins::all(BF16_FORM).activations(BF16_FORM);
    let forms: [Form; 3] = [
        ("f32", Pins::all(F32_FORM), F32_FORM),
        ("bf16_w", Pins::all(BF16_FORM), BF16_FORM),
        ("bf16_wa", bf16_wa, BF16_FORM),
    ];
    check(
        [2, 10, 4, 32, 4, 4, 16],
        &[vec![3, 2, 5], vec![1; 10]],
        &forms,
    );
    // MQA hg=8 unaligned parallel prefill and hg=4 decode.
    check(
        [1, 16, 8, 16, 4, 4, 8],
        &[vec![2, 10, 4], vec![1; 16]],
        &forms[..1],
    );
    // Masked tail of 10 heads, keys over 256 lanes.
    check([1, 8, 10, 288, 4, 4, 8], &[vec![5, 3]], &forms[..1]);
    // Parallel block pooling, zero-copy output, and split paging.
    let (gs, _) = build([2, 16, 8, 16, 4, 4, 8], true);
    for s in runs() {
        let mut dev = Device::guess(&s).pinned(Pins::all(F32_FORM));
        for (rows, want) in [(10u64, true), (1u64, false)] {
            let plan = lower(&gs, 0, &[(Context, 16), (Rows, rows)], &dev).unwrap();
            let has = |k: &str| plan.steps.iter().find(|x| x.kernel.name().contains(k));
            assert_eq!(has("hca_pool_blocks").is_some(), want);
            assert_eq!(has("hca_pool_rows").unwrap().write.len, 1);
        }
        dev.kept = tessera_lower::kept::named("paged").unwrap();
        let mut plan = lower(&gs, 0, &[(Rows, 2), (Context, 16)], &dev).unwrap();
        let mut got = Vec::new();
        for st in &mut plan.steps {
            let n = st.kernel.name();
            let idx = if n.contains("scatter") { 4 } else { 7 };
            if n.contains("scatter") || n.contains("hca_attend") {
                let mut sec = st.table.unwrap();
                sec.offset += 64;
                st.index_table = Some(sec);
                assert_eq!(st.launches()[0].args[idx], tessera_lower::Arg::at(sec, 0));
                got.push(st.launches()[0].args[idx].clone());
            }
        }
        assert!(got.len() == 2 && got[0] == got[1]);
    }
}
