use crate::repack::{self, MatrixDims, repack_bundle, repack_on, repack_weights};
use crate::testing::bundle_of;
use crate::{Bundle, Stream, Weights};
use std::sync::Barrier;
use tessera_engine::decoder::{Config, stepper};
use tessera_engine::form::{BF16_FORM, Load, named};
use tessera_engine::shared::Swiglu;
use tessera_engine::{
    Bf16, MoeShard, Norm, Parts, PathSeg, Pins, Placement, Stack, Tensor, Weight, WeightShare,
    shard_mode,
};
use tessera_testkit::{Noise, cosine_f32, weights};

fn pack_bytes(w: Weight, d: MatrixDims, s: Option<WeightShare>, to: &'static dyn Load) -> Vec<u8> {
    let Weight::Packed(_, b) = repack::repack_weight(w, Some(d), s, to).unwrap() else {
        panic!("expected packed weight");
    };
    b
}

fn col_slice(src: &[f32], rows: usize, cols: usize, start: usize, len: usize) -> Vec<f32> {
    (0..rows)
        .flat_map(|r| &src[r * cols + start..][..len])
        .copied()
        .collect()
}

fn check_slices(wf: impl Fn() -> Weight, [r, c]: [usize; 2], v: &[f32]) -> (Vec<u8>, Vec<u8>) {
    let [mx, i4] = ["mxfp8", "int4_g32"].map(|n| named(n).unwrap());
    let (sh, r0, rn, c0, cn) = ((None, [r, c]), r / 4, r / 2, c / 4, c / 2);
    let rows = &v[r0 * c..(r0 + rn) * c];
    let ax = |a, f, n| Some(WeightShare::axis(a, f, n));
    let pb = |w, s, f| pack_bytes(w, sh, s, f);
    let (full, r_mx) = (pb(wf(), None, mx), pb(wf(), ax(0, r0, rn), mx));
    assert_eq!((&full, &r_mx), (&mx.pack(v), &mx.pack(rows)));
    assert_eq!(
        pb(wf(), ax(1, c0, cn), mx),
        mx.pack(&col_slice(v, r, c, c0, cn))
    );
    assert_eq!(
        (pb(wf(), None, i4), pb(wf(), ax(0, r0, rn), i4)),
        (i4.pack(v), i4.pack(rows))
    );
    if c.is_multiple_of(512) {
        let ec = named("ec_mxfp8").unwrap();
        let (efull, pmx) = (pb(wf(), None, ec), || Weight::Packed(mx, full.clone()));
        assert_eq!(ec.unpack_all(&efull), mx.unpack_all(&full));
        assert_eq!(pb(pmx(), None, ec), efull);
        assert_eq!(pb(pmx(), ax(0, r0, rn), ec), pb(wf(), ax(0, r0, rn), ec));
    }
    (full, r_mx)
}

fn toy_sized(vocab: u64, hidden: u64, heads: u64, ffn: u64) -> Bundle {
    let mut cfg = Config::toy(1, 32);
    cfg.stack = Stack::sized([vocab, hidden, 1, heads, hidden / heads, ffn], 1, 32);
    (cfg.kv_heads, cfg.tied) = (heads, false);
    let graph = stepper::<Norm, Swiglu>(&cfg);
    let pack = |t: Tensor| Weight::Packed(BF16_FORM, BF16_FORM.pack(t.floats().unwrap()));
    let held: Vec<_> = weights(&graph, &mut Noise(1))
        .into_iter()
        .map(pack)
        .collect();
    bundle_of(graph, Weights::Held(held))
}

fn forms<'a, const N: usize>(b: &'a Bundle, paths: [&[PathSeg]; N]) -> [&'a str; N] {
    paths.map(|p| b.pins.as_ref().unwrap().form(p).name())
}

fn assert_sharded(b: &Bundle, parts: &Parts, moe: MoeShard, paths: &[&[PathSeg]]) {
    let sh_of = |p: &Pins| shard_mode(&b.graph, parts, &p.shares(&b.graph), moe).unwrap();
    let (base, sh) = (
        sh_of(&Pins::all(BF16_FORM)),
        sh_of(b.pins.as_ref().unwrap()),
    );
    let kind = |p: Placement| match p {
        Placement::Split { axis, .. } => (1, axis, 0),
        Placement::Group { axis, tp, .. } => (2, axis, tp),
        Placement::Overlap { extra } => (3, extra, 0),
        _ => (0, 0, 0),
    };
    for path in paths {
        let bw = base.graph.weights.iter().find(|w| w.path == *path).unwrap();
        let w = sh.graph.weights.iter().find(|w| w.path == *path).unwrap();
        assert_ne!(w.ty.placement, Placement::Replicated, "path={path:?}");
        if let MoeShard::EpBal(extra) = moe {
            let ov = Placement::Overlap { extra };
            assert_eq!((bw.ty.placement, w.ty.placement), (ov, ov), "{path:?}");
        }
        assert_eq!(kind(w.ty.placement), kind(bw.ty.placement), "path={path:?}");
    }
}

#[test]
fn repacks_forms() {
    let (mxfp8, dims @ [rows, cols]) = (named("mxfp8").unwrap(), [32, 512]);
    let val = |i| {
        f32::from(Bf16::from(
            (1.0 - 2.0 * (i % 2) as f32) * ((i * 37) % 1000) as f32 / 250.0,
        ))
    };
    let f32s: Vec<f32> = (0..rows * cols).map(val).collect();
    let bytes = BF16_FORM.pack(&f32s);
    let wb = || Weight::Packed(BF16_FORM, bytes.clone());
    let (full, r_slice) = check_slices(wb, dims, &f32s);
    let round = mxfp8.unpack_all(&full);
    let max_rel = f32s
        .iter()
        .zip(&round)
        .filter(|(x, _)| x.abs() > 1e-3)
        .map(|(x, y)| (x - y).abs() / x.abs())
        .fold(0.0f32, f32::max);
    assert!(cosine_f32(&f32s, &round) > 0.999 && max_rel < 0.08);
    let rs = Some(WeightShare::axis(0, 8, 16));
    let wf = Weight::Floats(Tensor::f32(vec![rows, cols], f32s.clone()));
    assert_eq!(pack_bytes(wf, (None, dims), rs, mxfp8), r_slice);
    // 3D `[experts, rows, cols]` MXFP8 repacking across EP/TP shares.
    let e3 = (Some(4), [8, cols]);
    let s3 = |a, f, c| {
        Some(WeightShare {
            axis: a,
            first: f,
            count: c,
            outer: Some((1, 2)),
        })
    };
    let tp1: Vec<f32> = (1..3)
        .flat_map(|e| &f32s[(e * 8 + 2) * cols..(e * 8 + 6) * cols])
        .copied()
        .collect();
    assert_eq!(pack_bytes(wb(), e3, None, mxfp8), full);
    assert_eq!(
        pack_bytes(wb(), e3, Some(WeightShare::axis(0, 1, 2)), mxfp8),
        r_slice
    );
    assert_eq!(pack_bytes(wb(), e3, s3(1, 2, 4), mxfp8), mxfp8.pack(&tp1));
    let sub = col_slice(&f32s[8 * cols..24 * cols], 16, cols, 256, 256);
    assert_eq!(
        pack_bytes(wb(), e3, s3(2, 256, 256), mxfp8),
        mxfp8.pack(&sub)
    );
}

#[test]
fn repacks_mxfp8_edges() {
    let (mxfp8, f16) = (named("mxfp8").unwrap(), named("f16").unwrap());
    let dims @ [rows, cols] = [16, 256];
    let vals: Vec<f32> = (0..rows * cols)
        .map(|i| (if i % 2 == 0 { 1.0 } else { -1.0 }) * (((i * 29) % 1000) as f32 / 128.0))
        .collect();
    for src in [f16, named("fp8_g128").unwrap()] {
        let bytes = src.pack(&vals);
        let unpacked = src.unpack_all(&bytes);
        check_slices(|| Weight::Packed(src, bytes.clone()), dims, &unpacked);
        if src.name() == "fp8_g128" {
            let cross = Some(WeightShare::axis(1, 64, 128));
            assert_eq!(
                pack_bytes(Weight::Packed(src, bytes), (None, dims), cross, mxfp8),
                mxfp8.pack(&col_slice(&unpacked, rows, cols, 64, 128))
            );
        }
    }
    // Edge values through the whole `Floats` path.
    let mut edge = [448.0, -0.0, f32::NAN, 1.5 / 512.0].repeat(8);
    for v in [-3.0e38, 0.0, f32::INFINITY, f32::NAN, f32::MAX] {
        edge.extend(std::iter::repeat_n(v, 32));
    }
    let wf = Weight::Floats(Tensor::f32(vec![6, 32], edge.clone()));
    assert_eq!(
        pack_bytes(wf, (None, [6, 32]), None, mxfp8),
        mxfp8.pack(&edge)
    );
}

#[test]
fn repacks_head_and_body() {
    let f = |s: &str| PathSeg::Field(s.into());
    let (head, ep, p1) = ([f("head")], MoeShard::Ep, Parts::even(1));
    let toy = || toy_sized(32, 512, 4, 512);
    for want in ["int4_g32", "bf16", "f16", "ec_mxfp8", "mxfp8p"] {
        let out = repack_weights(toy(), Some("mxfp8"), Some(want), &p1, ep).unwrap();
        let pins = out.pins.as_ref().unwrap();
        assert_eq!(pins.form(&head).name(), want);
        let Weights::Held(ws) = &out.weights else {
            panic!()
        };
        let (mut sh, mut sm) = (false, false);
        for (d, w) in out.graph.weights.iter().zip(ws) {
            let Weight::Packed(form, _) = w else { continue };
            sh |= d.path == head && form.name() == want;
            sm |= d.path != head && pins.form(&d.path).name() == "mxfp8" && form.name() == "mxfp8";
        }
        assert!(sh && sm, "want={want}");
    }
    let body = repack_weights(toy(), Some("mxfp8"), None, &p1, ep).unwrap();
    assert_eq!(forms(&body, [&head]), ["mxfp8"]);
    let planar = repack_weights(toy_sized(32, 512, 4, 640), Some("mxfp8p"), None, &p1, ep).unwrap();
    let [q, o] = ["q", "o"].map(|s| [f("layers"), PathSeg::Index(0), f(s)]);
    let [up, dn] = ["up", "down"].map(|s| [f("layers"), PathSeg::Index(0), f("mlp"), f(s)]);
    assert_eq!(forms(&planar, [&q, &dn]), ["mxfp8p", "mxfp8"]);
    let p3 = Parts::even(3);
    let r3 = repack_weights(toy_sized(32, 1280, 10, 2560), Some("mxfp8p"), None, &p3, ep).unwrap();
    assert_eq!(forms(&r3, [&q, &dn]), ["mxfp8p", "mxfp8p"]);
    assert_sharded(&r3, &p3, ep, &[&dn]);
    let (db, s) = (toy_sized(64, 256, 4, 256), Some("mxfp8p"));
    let (g, p0) = (&db.graph, db.pins.unwrap_or_else(|| Pins::all(BF16_FORM)));
    let (dw, d1) = repack::repack_draft(g, db.weights, p0, s, &|_| true, &p1, ep).unwrap();
    let (_, d2) = repack::repack_draft(g, dw, d1.clone(), s, &|_| false, &p1, ep).unwrap();
    assert_eq!([d1.form(&q).name(), d2.form(&q).name()], ["bf16", "mxfp8p"]);
    assert_eq!(d2.form(&head).name(), "bf16");
    for (h, heads, ffn, r, wq, wo, wd) in [
        (320, 4, 640, 1, "mxfp8", "mxfp8", "mxfp8"),
        (320, 4, 640, 2, "mxfp8", "mxfp8", "mxfp8"),
        (320, 4, 640, 4, "mxfp8", "bf16", "mxfp8"),
        (320, 4, 640, 8, "mxfp8", "mxfp8", "bf16"),
        (320, 8, 640, 8, "bf16", "bf16", "bf16"),
        (128, 4, 128, 1, "bf16", "bf16", "bf16"),
    ] {
        let b = toy_sized(32, h, heads, ffn);
        let out = repack_weights(b, Some("mxfp8"), None, &Parts::even(r), ep).unwrap();
        assert_eq!(forms(&out, [&q, &o, &dn]), [wq, wo, wd], "h={h} r={r}");
    }
    let p6 = Parts::even(6);
    for (h, heads, wh) in [(192, 6, "bf16"), (384, 6, "mxfp8"), (512, 4, "mxfp8")] {
        let b = toy_sized(1600, h, heads, 384);
        let out = repack_weights(b, Some("mxfp8"), Some("mxfp8"), &p6, ep).unwrap();
        let wu = if h >= 256 { "mxfp8" } else { "bf16" };
        assert_eq!(forms(&out, [&head, &up, &dn]), [wh, wu, "mxfp8"]);
        assert_sharded(&out, &p6, ep, &[&head, &up, &dn]);
    }
    let uneven = Parts(vec![1, 2]);
    for (form, want) in [("mxfp8", "mxfp8"), ("int4_g32", "bf16")] {
        let b = toy_sized(32, 512, 4, 384);
        let out = repack_weights(b, Some(form), None, &uneven, ep).unwrap();
        assert_eq!(out.pins.as_ref().unwrap().form(&dn).name(), want);
    }
    let fp8 = named("fp8_g128").unwrap();
    for want in ["mxfp8", "int4_g32"] {
        let mut b = toy();
        let hi = b.graph.weights.iter().position(|w| w.path == head).unwrap();
        if let Weights::Held(ws) = &mut b.weights
            && let Weight::Packed(_, r) = &ws[hi]
        {
            ws[hi] = Weight::Packed(fp8, fp8.pack(&BF16_FORM.unpack_all(r)));
        }
        b.pins.as_mut().unwrap().named.push(("head".into(), fp8));
        let out = repack_weights(b, None, Some(want), &p1, ep).unwrap();
        assert_eq!(forms(&out, [&head]), [want]);
    }
    let nat = repack_weights(toy(), Some("mxfp8"), Some("native"), &p1, ep).unwrap();
    assert_eq!(forms(&nat, [&head, &q, &dn]), ["bf16", "mxfp8", "mxfp8"]);
    for wf in "rocmfp4 rocmfp4_fast rocmfp2 q8_0 int4_g32 nvfp4p w4a8p".split_whitespace() {
        // The last form repacks the q8_0 weights.
        let from = if wf == "int4_g32" { "q8_0" } else { wf };
        let mut r = repack_weights(toy(), Some(from), Some("native"), &p1, ep).unwrap();
        if from != wf {
            r = repack_weights(r, Some(wf), None, &p1, ep).unwrap();
        }
        assert_eq!(forms(&r, [&head, &q, &dn]), ["bf16", wf, wf]);
    }
    let g = toy().graph;
    let tags = g.weights.iter().map(|w| w.path == dn).collect();
    let fp8 = bundle_of(g, Weights::Streamed(Box::new(NoStream(tags))));
    let out = repack_weights(fp8, Some("mxfp8"), None, &p1, ep).unwrap();
    assert_eq!(forms(&out, [&head, &q, &dn]), ["bf16", "bf16", "mxfp8"]);
}

fn ax_dev() -> tessera_engine::Device {
    let mut lim = tessera_engine::Limits::assumed();
    (lim.lanes, lim.group_threads) = (16, 1);
    let mut p = tessera_engine::LowerPlatform::assumed(lim);
    p.backend = tessera_engine::Backend::Ax8860.name().into();
    tessera_engine::Device::default().on(p)
}

fn check_2d_mxfp4p(ax: &tessera_engine::Device, ns: impl Fn() -> Weights) {
    use tessera_engine::{Backend::*, Device, DimName::*, Pick::*, Settings, lower_select};
    let (mx4, ep) = (named("mxfp4").unwrap(), MoeShard::Ep);
    let (p1, p3) = (Parts::even(1), Parts::even(3));
    let f = |s: &str| PathSeg::Field(s.into());
    let ro = |b, w, p: &Parts, d: &Device| repack_on(b, (Some(w), None, None), p, ep, d).unwrap();
    let mk = |g, path: &str| {
        let (mut p, mut b) = (Pins::all(BF16_FORM), bundle_of(g, ns()));
        p.named.push((path.into(), mx4));
        b.pins = Some(p);
        b
    };
    let q0 = [f("layers"), PathSeg::Index(0), f("q")];
    let dn = [f("layers"), PathSeg::Index(0), f("mlp"), f("down")];
    let g0 = toy_sized(32, 512, 4, 512).graph;
    let sz = [(Seqs, 1), (Context, 16), (Rows, 1)];
    let mut devs = vec![ax.clone()];
    for backend in [Cpu, Gpu(Cuda), Gpu(Rocm), Gpu(Metal)] {
        devs.push(Device::guess(&Settings {
            backend,
            ..Default::default()
        }));
    }
    for (i, dev) in devs.into_iter().enumerate() {
        let out = ro(mk(g0.clone(), "layers.0.q"), "mxfp4p", &p1, &dev);
        assert_eq!(
            forms(&out, [&q0]),
            [if i == 0 { "mxfp4p" } else { "mxfp4" }]
        );
        assert!(lower_select(&out.graph, 0, &sz, &dev.pinned(out.pins.unwrap())).is_ok());
    }
    let sb = bundle_of(repack::matmul_graph(1024, 512, Some(512)), ns());
    let sbo = ro(sb, "mxfp4p,mxfp8", &p1, ax);
    assert_eq!(forms(&sbo, [&[f("w")]]), ["mxfp8"]);
    let g3 = toy_sized(32, 1280, 10, 2560).graph;
    let o3 = ro(mk(g3, "layers.0.mlp.down"), "mxfp4p", &p3, ax);
    let can = named("mxfp4p").unwrap().shares(&[1280, 2560], 1, 64);
    assert_eq!(forms(&o3, [&dn]), [if can { "mxfp4p" } else { "mxfp4" }]);
    if can {
        let p = o3.pins.as_ref().unwrap();
        assert_eq!(p.share_align.get("layers.0.mlp.down"), Some(&[1, 64]));
        assert_sharded(&o3, &p3, ep, &[&dn]);
    }
}

struct NoStream(Vec<bool>);
impl Stream for NoStream {
    fn stream(
        &self,
        _: &dyn Fn(u32) -> Option<WeightShare>,
        _: &mut dyn FnMut(u32, Weight) -> Result<(), crate::Failure>,
    ) -> Result<(), crate::Failure> {
        Ok(())
    }
    fn decoded_float(&self) -> Vec<bool> {
        self.0.clone()
    }
}

#[test]
fn repacks_moe_modes() {
    use tessera_engine::kimi_k31::{Config as KCfg, Mixing, Moe, stepper as kstep};
    let f = |s: &str| PathSeg::Field(s.into());
    let mp = |s: &str| [f("layers"), PathSeg::Index(1), f("moe"), f(s)];
    let [gate, up, down, dp, rtr] = ["gate", "up", "down", "down_proj", "router"].map(mp);
    let ns = || Weights::Streamed(Box::new(NoStream(vec![])));
    let kcfg = |h, d, ffn, exp| {
        let mut c = KCfg::kimi_k31_small();
        c.stack = Stack::sized([64, h, 2, 4, d, ffn], 1, 16);
        (c.routed_hidden, c.experts, c.layers) = (h, exp, vec![Mixing::Kda; 2]);
        kstep::<Moe>(&c)
    };
    for (wf, ffn, exp, r, moe, wg, wd) in [
        ("mxfp8", 512, 4, 4, MoeShard::Ep, "mxfp8", "mxfp8"),
        ("rocmfp4", 512, 4, 4, MoeShard::Ep, "rocmfp4", "rocmfp4"),
        ("rocmfp2", 512, 4, 4, MoeShard::Ep, "rocmfp2", "rocmfp2"),
        ("mxfp8", 512, 14, 6, MoeShard::EpBal(1), "mxfp8", "mxfp8"),
        ("mxfp8", 512, 4, 4, MoeShard::Grid(2), "mxfp8", "mxfp8"),
        ("mxfp8", 1088, 4, 4, MoeShard::Tp, "mxfp8", "bf16"),
        ("mxfp8", 1600, 4, 6, MoeShard::Tp, "mxfp8", "mxfp8"),
        ("mxfp8", 1632, 12, 6, MoeShard::Tp, "mxfp8", "bf16"),
    ] {
        let (b, parts) = (bundle_of(kcfg(512, 128, ffn, exp), ns()), Parts::even(r));
        let out = repack_weights(b, Some(wf), None, &parts, moe).unwrap();
        assert_eq!(forms(&out, [&gate, &down, &dp]), [wg, wd, wf]);
        assert_sharded(&out, &parts, moe, &[&gate, &down]);
    }
    let (p1, ep, mk) = (Parts::even(1), MoeShard::Ep, || {
        bundle_of(kcfg(512, 128, 512, 4), ns())
    });
    let res = [f("layers"), PathSeg::Index(1), f("attn_res")];
    let o = [f("layers"), PathSeg::Index(1), f("kda"), f("o")];
    // Dual repack handles N%96 and N%128 mxfp4p experts.
    let (mx4, mx8) = (named("mxfp4").unwrap(), named("mxfp8").unwrap());
    let (wf, hf) = (Some("mxfp4p,mxfp8p"), Some("native"));
    let mut p2 = Pins::all(mx8);
    p2.named
        .extend(["gate", "up", "down", "down_proj"].map(|s| (format!("layers.1.moe.{s}"), mx4)));
    let ax_dev = ax_dev();
    for (ffn, r) in [(576, 1), (2048, 4)] {
        let mut b = bundle_of(kcfg(1024, 192, ffn, 4), ns());
        b.pins = Some(p2.clone());
        let d = repack_on(b, (wf, hf, None), &Parts::even(r), MoeShard::Tp, &ax_dev).unwrap();
        let got = forms(&d, [&gate, &up, &down, &o, &dp]);
        assert_eq!(got, ["mxfp4p", "mxfp4p", "mxfp4p", "mxfp8p", "mxfp4p"]);
        let p = d.pins.as_ref().unwrap();
        assert_eq!(
            p.share_align.get("layers.1.moe.down_proj"),
            (r > 1).then_some(&[1, 64])
        );
    }
    // Dual repack keeps native bf16 and upgrades stacked wo_a.
    let mut dcfg = tessera_engine::ds41::Config::ds41_small();
    dcfg.stack = Stack::sized([64, 512, 2, 8, 64, 512], 1, 16);
    (dcfg.shared_ffn, dcfg.q_latent, dcfg.o_groups, dcfg.o_rank) = (512, 256, 2, 128);
    (dcfg.compress_ratios, dcfg.kv_sources, dcfg.index_sources) = (vec![0, 1], vec![1], vec![1]);
    dcfg.index.candidate_source = None;
    let dg = tessera_engine::ds41::stepper::<tessera_engine::ds41::Moe>(&dcfg);
    let mut db = bundle_of(dg, ns());
    let mut dp = Pins::all(mx8);
    let [w_bf16, w_wo_a, w_wo_b] =
        ["wq_a", "wo_a", "wo_b"].map(|s| [f("layers"), PathSeg::Index(1), f("attn"), f(s)]);
    dp.named.push((PathSeg::dotted(&w_bf16), BF16_FORM));
    db.pins = Some(dp);
    let dout = repack_weights(db, wf, hf, &p1, MoeShard::Tp).unwrap();
    let df = forms(&dout, [&w_bf16, &w_wo_a, &w_wo_b]);
    assert_eq!(df, ["bf16", "mxfp8p", "mxfp8p"]);
    let ec = repack_weights(mk(), Some("ec_mxfp8"), None, &p1, ep).unwrap();
    assert_eq!(forms(&ec, [&res, &o, &rtr]), ["bf16", "ec_mxfp8", "bf16"]);
    for rf in ["", "mxint8", "mxfp8", "mxint8_soa", "q8_0"] {
        let opt = (!rf.is_empty()).then_some(rf);
        let out = repack_bundle(mk(), (Some("mxint8_soa"), None, opt), &p1, ep).unwrap();
        let want = ["bf16", "mxint8_soa", opt.unwrap_or("bf16")];
        assert_eq!(forms(&out, [&res, &o, &rtr]), want);
    }
    let nv = repack_weights(mk(), Some("nvfp4p,mxfp8p"), hf, &p1, ep).unwrap();
    let nvf = forms(&nv, [&gate, &down, &o]);
    assert_eq!(nvf, ["nvfp4p", "nvfp4p", "mxfp8p"]);
    let (nf, d) = (|s| named(s).unwrap(), [16, 256]);
    let pb = |w, f| pack_bytes(w, (None, d), None, f);
    let data: Vec<f32> = (0..4096).map(|i| (i as f32 - 2000.0) / 512.0).collect();
    let (mx, soa) = (nf("mxint8"), nf("mxint8_soa"));
    let (raw, t) = (mx.pack(&data), Tensor::f32(d.into(), data.clone()));
    let a = pb(Weight::Floats(t), soa);
    let b = pb(Weight::Packed(mx, raw.clone()), soa);
    assert_eq!((&a, soa.unpack_all(&b)), (&b, mx.unpack_all(&raw)));
    let (nv16, nv4, nvp, w4p) = (nf("nvfp4_g16"), nf("nvfp4"), nf("nvfp4p"), nf("w4a8p"));
    let (nr, t2) = (nv16.pack(&data), Tensor::f32(d.into(), data.clone()));
    let ng = pb(Weight::Packed(nv16, nr.clone()), nvp);
    let wg = pb(Weight::Floats(t2), w4p);
    assert!(nvp.unpack_all(&ng) == nv16.unpack_all(&nr) && w4p.fits_shape(&d, &wg));
    // Lossless nvfp4 -> nvfp4p copy with arbitrary f32 tensor scales.
    let (blk, d1) = ([0x38u8, 0x15, 0x06, 0, 0, 0, 0, 0, 0], (None, [1, 16]));
    let g16 = pack_bytes(Weight::Packed(nv16, blk.into()), d1, None, nvp);
    assert_eq!((&g16[128..136], g16[136]), (&blk[1..], 0x38));
    assert_eq!(tessera_engine::nvfp4p::tensor_scale(&g16), Some(1.0));
    let sc = [
        (0x38, 0.00317),
        (0x3a, 1.25),
        (0x7e, 2.0),
        (0x3c, 0.333333f32),
    ];
    for (sb, ts) in sc {
        let b = [sb, 0x15, 0x06, 0, 0, 0, 0, 0, 0];
        let src = [ts.to_le_bytes().as_slice(), &b].concat();
        let got = pack_bytes(Weight::Packed(nv4, src.clone()), d1, None, nvp);
        assert_eq!((&got[128..136], got[136]), (&b[1..], sb));
        assert_eq!(tessera_engine::nvfp4p::tensor_scale(&got), Some(ts));
        assert_eq!(nvp.unpack_all(&got), nv4.unpack_all(&src));
    }
    let bad = [f32::NAN.to_le_bytes().as_slice(), &blk].concat();
    assert!(repack::repack_weight(Weight::Packed(nv4, bad), Some(d1), None, nvp).is_err());
    let (mx4p, r4) = (nf("mxfp4p"), mx4.pack(&data));
    let w4 = || Weight::Packed(mx4, r4.clone());
    let col4 = pack_bytes(w4(), (None, d), Some(WeightShare::axis(1, 64, 128)), mx4p);
    let sub4 = col_slice(&data, d[0], d[1], 64, 128);
    assert_eq!(pb(w4(), mx4p), mx4p.pack_shape(&d, &data));
    assert_eq!(col4, mx4p.pack_shape(&[d[0], 128], &sub4));
    let bf0 = Weight::Packed(BF16_FORM, vec![0; 8192]);
    assert!(repack::repack_weight(bf0, Some((None, d)), None, mx4p).is_err());
    check_2d_mxfp4p(&ax_dev, ns);
}

#[test]
fn repacks_in_parallel() {
    let (gate, mut out) = (Barrier::new(2), vec![0u8; 8]);
    let work = |hit: &mut bool, ci: usize, dst: &mut [u8]| {
        if !std::mem::replace(hit, true) {
            gate.wait();
        }
        dst[0] = ci as u8 + 1;
    };
    repack::run_chunks(&mut out, 1, 2, || false, work);
    assert_eq!(out, (1..=8u8).collect::<Vec<_>>());
}
