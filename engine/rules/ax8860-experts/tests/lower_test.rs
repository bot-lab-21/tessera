use tessera_ax8860_axk::testutil::Parity;
use tessera_graph::{Act::*, Dim, DimName::Rows, Graph, NodeId, Op, Row, Stage};
use tessera_interp::Tensor;
use tessera_lower::{Compute, Pins, form::BF16_FORM, form::named};
use tessera_testkit::graphs::*;
use {tessera_ax8860_experts as _, tessera_ax8860_linear as _, tessera_ax8860_rows as _};

const R: [&str; 3] = ["ax8860_matmul", "ax8860_experts", "ax8860_matmul"];
const E: [&str; 1] = ["ax8860_experts"];
const NV: (&str, f32) = ("nvfp4p", 0.3318336);
const M4: (&str, f32) = ("mxfp4p", 1.0);

fn check(g: &Graph, f: (&str, f32), r: &[&str], o: (bool, &str), ms: &[u64], ids: &[&[u32]]) {
    let pins = Pins::all(named(f.0).unwrap()).activations(BF16_FORM);
    let mut p = Parity::new(g, pins.pin("before*", BF16_FORM).pin("after*", BF16_FORM));
    p.scale_weights(f.1);
    p.device = p.device.ranked(vec![0; 4]).as_rank(1);
    // The experts kernel calculates the sums.
    p.device = p.device.without("ax8860_mix");
    for k in o.1.split(',').filter(|s| !s.is_empty()) {
        p.device.knobs.parse(k).unwrap();
    }
    let cases: &[&[u32]] = if ids.is_empty() { &[&[]] } else { ids };
    for &m in ms {
        let mut x = p.inputs(&[(Rows, m)]);
        if o.0 && m > 1 {
            let mut v = x[0].floats().unwrap().to_vec();
            let w = v.len() / m as usize;
            v[w..2 * w].fill(f32::INFINITY);
            x[0] = Tensor::f32(x[0].shape.clone(), v);
        }
        for &case in cases {
            if !case.is_empty() {
                x[1] = Tensor::u32(vec![m as usize, case.len() / m as usize], case.to_vec());
            }
            assert!(p.step(&[(Rows, m)], &x, r) < 1e-2, "{}, {m}", f.0);
        }
    }
}

fn picked(kind: PickKind, [experts, top_k, k, n, max_rows]: [u64; 5]) -> Graph {
    let mut g = picked_rows(&PickedRows {
        kind,
        experts,
        top_k,
        k,
        n,
        max_rows,
    });
    let nodes = g.nodes.clone();
    for a in g.nodes.iter_mut().flat_map(|n| &mut n.args) {
        if nodes[a.0 as usize].op == Op::Row(Row(vec![Stage::Scale(1.0)])) {
            *a = nodes[a.0 as usize].args[0];
        }
    }
    g
}

#[test]
fn experts_match() {
    let (bf, d64) = (("bf16", 1.0), [Dim::bounded(Rows, 64)]);
    for (f, sz, k, ms) in [
        (bf, [12, 8, 400, 272], "", &[1, 33][..]),
        (M4, [9, 1, 576, 512], "", &[1, 33]),
        (M4, [9, 1, 1024, 1024], "", &[1]),
        (("mxfp8p", 1.0), [9, 2, 768, 512], "", &[1, 33]),
    ] {
        check(&moe_layer(&d64, sz), f, &R, (false, k), ms, &[]);
    }
}

#[test]
fn experts_nvfp4_match() {
    let d64 = [Dim::bounded(Rows, 64)];
    for (f, sz, k, ms) in [
        (NV, [9, 2, 576, 512], "", &[1, 33][..]),
        (("nvfp4p", 85.2), [9, 2, 2048, 512], "", &[1]),
        (NV, [9, 2, 576, 512], "ax8860_experts:share=1024", &[1]),
    ] {
        check(&moe_layer(&d64, sz), f, &R, (false, k), ms, &[]);
    }
}

#[test]
fn experts_limited_match() {
    let g = limited_moe_layer(&[Dim::bounded(Rows, 8)], [8, 3, 512, 512], Some(16.0));
    let (split, one) = (with_split_picks(g.clone()), "ax8860_experts:rows=1");
    check(
        &g,
        M4,
        &R,
        (false, "ax8860_experts:buffers=1"),
        &[1, 3],
        &[],
    );
    check(&g, NV, &R, (false, "ax8860_experts:group=1"), &[3], &[]);
    check(&split, NV, &R, (false, one), &[3], &[]);
}

#[test]
fn experts_picked_match() {
    for kind in [PickKind::Plain, PickKind::Mix, PickKind::Gated] {
        let g = picked(kind, [9, 6, 576, 80, 64]);
        for f in [M4, NV] {
            check(&g, f, &E, (true, ""), &[1, 33], &[]);
        }
    }
}

#[test]
fn experts_bitonic_match() {
    // Uneven, reverse, and ranged picks on non-power-of-two slots.
    let base = picked(PickKind::Plain, [128, 6, 576, 64, 32]);
    let (sp, r5) = (with_split_picks(base.clone()), "ax8860_experts:rows=5");
    let run = |g, k, m: u64, h: fn(u32) -> u32| {
        let ids: Vec<u32> = (0..m as u32 * 6).map(h).collect();
        check(g, M4, &E, (false, k), &[m], &[&ids]);
    };
    let c1 = picked(PickKind::Plain, [128, 6, 576, 32, 32]);
    run(&c1, "ax8860_experts:share=1", 19, |_| 3);
    run(&base, "", 19, |i| 113 - i);
    run(&base, "", 19, |i| if i % 3 == 0 { 5 } else { 127 - i % 41 });
    run(&sp, r5, 11, |i| if i == 60 { 40 } else { 7 + i % 2 * 92 });
    run(&sp, r5, 11, |i| [40, 3, 63 - i % 32, 99][i as usize % 4]);
}

#[test]
fn experts_tail_match() {
    let gtail = moe_layer(&[Dim::bounded(Rows, 64)], [12, 2, 576, 576]);
    check(&gtail, NV, &R, (false, ""), &[33], &[]);
    let r1 = "ax8860_experts:rows=1,ax8860_experts:shared_tail=1";
    let g2 = "ax8860_experts:rows=1,ax8860_experts:group=2,ax8860_experts:shared_tail=1";
    check(
        &gtail,
        NV,
        &R,
        (false, r1),
        &[4],
        &[
            &[0, 0, 0, 0, 0, 0, 0, 0],
            &[0, 1, 0, 1, 0, 1, 0, 1],
            &[0, 1, 2, 0, 1, 2, 0, 1],
            &[0, 1, 2, 3, 4, 0, 1, 2],
            &[0, 1, 2, 3, 4, 5, 0, 1],
        ],
    );
    check(
        &gtail,
        NV,
        &R,
        (false, g2),
        &[4],
        &[&[0, 1, 2, 3, 4, 0, 1, 2]],
    );
    // Odd last expert with sort keys above 1<<23.
    for (top_k, m) in [(8, 128), (6, 86)] {
        let g = picked(PickKind::Plain, [8194, top_k, 32, 16, m]);
        let mut ids: Vec<u32> = (0..(m * top_k) as u32).map(|i| i % 4).collect();
        (ids[0], *ids.last_mut().unwrap()) = (8193, 8193);
        check(&g, ("bf16", 1.0), &E, (false, ""), &[m], &[&ids]);
    }
}

#[test]
fn routers_match() {
    let (a, s) = (Stage::Act, Stage::Scale);
    let sq = [s(2.0), a(Softplus), s(1e32), a(SignedSqrt), s(1e-16)];
    for (w, top_k, bias, gates, scale, pre) in [
        (100, 7, Bias::None, Gates::None, 1.0, &[][..]),
        (61, 4, Bias::Input, Gates::Sum, 2.5, &[][..]),
        (61, 4, Bias::Input, Gates::Sum, 2.5, &[a(Sigmoid)][..]),
        (264, 6, Bias::Input, Gates::Picked, 1.0, &[][..]),
        (48, 4, Bias::None, Gates::Sum, 1.5, &sq[..]),
        (65_600, 2, Bias::None, Gates::Sum, 1.0, &[][..]),
        (40, 4, Bias::None, Gates::Softmax, 1.0, &[][..]),
    ] {
        let hi = w > 999;
        let hard = |(i, v): (_, &f32)| match (
            i / w + usize::from(hi),
            if hi { w - 1 - i % w } else { i % w },
        ) {
            (1, c) => [200.0, 100.0, -100.0, -200.0].get(c).map_or(-900.0, |v| *v),
            _ if w == 48 => (v * 8.0).round() / 16.0 - 2.0,
            (2, c) if c != 5 && c != w - 1 => f32::NEG_INFINITY,
            _ => (v * 4.0).round(),
        };
        let [wide, narrow] = [false, true].map(|bf16| {
            let mut g = route(&Route {
                width: w as u64,
                top_k,
                max_rows: 64,
                bf16,
                bias,
                gates,
                scale,
            });
            if !pre.is_empty() {
                g.nodes
                    .iter_mut()
                    .for_each(|n| n.args.iter_mut().for_each(|a| a.0 += 1));
                g.entries[0].outputs.iter_mut().for_each(|o| o.node.0 += 1);
                g.nodes.insert(1, g.nodes[0].clone());
                (g.nodes[1].op, g.nodes[1].args) = (Op::Row(Row(pre.to_vec())), vec![NodeId(0)]);
            }
            g
        });
        let ms = [(1, &narrow), (9, &wide), (64, &narrow)];
        for &(m, planned) in &ms[..if hi { 1 } else { 3 }] {
            let mut p = Parity::new(&wide, Pins::all(BF16_FORM));
            (p.planned, p.device.compute) = (planned, Compute::Bf16);
            if hi {
                p.device = p.device.without("ax8860_argmax");
            }
            let _ = (w == 40).then(|| p.device.knobs.parse("ax8860_route:max_cores=1").unwrap());
            let mut x = p.inputs(&[(Rows, m)]);
            let s = x[0].floats().unwrap().iter().enumerate().map(hard);
            x[0] = Tensor::f32(x[0].shape.clone(), s.collect());
            assert!(p.step(&[(Rows, m)], &x, &["ax8860_route"]) < 1e-5);
        }
    }
}
