use tessera_ax8860_axk::testutil::Parity;
use tessera_graph::{Dim, DimName::Rows, Graph, Op, Row, Stage};
use tessera_interp::Tensor;
use tessera_lower::{Compute, Pins, form::BF16_FORM, form::named};
use tessera_testkit::graphs::*;
use {tessera_ax8860_experts as _, tessera_ax8860_linear as _, tessera_ax8860_rows as _};

const R: [&str; 3] = ["ax8860_matmul", "ax8860_experts", "ax8860_matmul"];
const E: [&str; 1] = ["ax8860_experts"];
const NV: (&str, f32) = ("nvfp4p", 0.3318336);
const M4: (&str, f32) = ("mxfp4p", 1.0);

fn check(g: &Graph, f: (&str, f32), r: &[&str], o: (bool, &str), ms: &[u64], ids: &[u32]) {
    let pins = Pins::all(named(f.0).unwrap()).activations(BF16_FORM);
    let mut p = Parity::new(g, pins.pin("before*", BF16_FORM).pin("after*", BF16_FORM));
    p.scale_weights(f.1);
    p.device = p.device.ranked(vec![0; 4]).as_rank(1);
    if !o.1.is_empty() {
        p.device.knobs.parse(o.1).unwrap();
    }
    for &m in ms {
        let mut x = p.inputs(&[(Rows, m)]);
        if o.0 && m > 1 {
            let mut v = x[0].floats().unwrap().to_vec();
            let w = v.len() / m as usize;
            v[w..2 * w].fill(f32::INFINITY);
            x[0] = Tensor::f32(x[0].shape.clone(), v);
        }
        if !ids.is_empty() {
            x[1] = Tensor::u32(vec![m as usize, ids.len() / m as usize], ids.to_vec());
        }
        assert!(p.step(&[(Rows, m)], &x, r) < 1e-2, "{}, {m}", f.0);
    }
}

fn picked(kind: PickKind, [experts, k, n, max_rows]: [u64; 4]) -> Graph {
    let mut g = picked_rows(&PickedRows {
        kind,
        experts,
        top_k: 6,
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
        (NV, [9, 2, 576, 512], "", &[1, 33]),
        (("nvfp4p", 85.2), [9, 2, 2048, 512], "", &[1]),
        (NV, [9, 2, 576, 512], "ax8860_experts:share=1024", &[1]),
    ] {
        check(&moe_layer(&d64, sz), f, &R, (false, k), ms, &[]);
    }
}

#[test]
fn experts_limited_match() {
    let g = limited_moe_layer(&[Dim::bounded(Rows, 64)], [8, 3, 576, 512], Some(16.0));
    let (split, one) = (with_split_picks(g.clone()), "ax8860_experts:rows=1");
    for f in [M4, NV] {
        for k in ["ax8860_experts:buffers=1", "ax8860_experts:group=1"] {
            check(&g, f, &R, (false, k), &[1, 5, 33], &[]);
        }
        check(&split, f, &R, (false, one), &[5], &[]);
    }
}

#[test]
fn experts_picked_match() {
    for kind in [PickKind::Plain, PickKind::Mix, PickKind::Gated] {
        let g = picked(kind, [9, 576, 80, 64]);
        for f in [M4, NV] {
            check(&g, f, &E, (true, ""), &[1, 33], &[]);
        }
    }
}

#[test]
fn experts_bitonic_match() {
    // Uneven, reverse, and ranged picks on non-power-of-two slots.
    let base = picked(PickKind::Plain, [128, 576, 64, 32]);
    let (sp, r5) = (with_split_picks(base.clone()), "ax8860_experts:rows=5");
    let run = |g, k, m: u64, h: fn(u32) -> u32| {
        let ids: Vec<u32> = (0..m as u32 * 6).map(h).collect();
        check(g, M4, &E, (false, k), &[m], &ids);
    };
    let c1 = picked(PickKind::Plain, [128, 576, 32, 32]);
    run(&c1, "ax8860_experts:share=1", 19, |_| 3);
    run(&base, "", 19, |i| 113 - i);
    run(&base, "", 19, |i| if i % 3 == 0 { 5 } else { 127 - i % 41 });
    run(&sp, r5, 11, |i| if i == 60 { 40 } else { 7 + i % 2 * 92 });
    run(&sp, r5, 11, |i| [40, 3, 63 - i % 32, 99][i as usize % 4]);
}

#[test]
fn routers_match() {
    for (w, top_k, bias, gates, scale) in [
        (100, 7, Bias::None, Gates::None, 1.0),
        (61, 4, Bias::Input, Gates::Sum, 2.5),
        (264, 6, Bias::Input, Gates::Picked, 1.0),
        (40, 4, Bias::None, Gates::Softmax, 1.0),
    ] {
        let hard = |(i, v): (usize, &f32)| match (i / w, i % w) {
            (1, c) => [200.0, 100.0, -100.0, -200.0].get(c).map_or(-900.0, |v| *v),
            (2, c) if c != 5 && c != w - 1 => f32::NEG_INFINITY,
            _ => (v * 4.0).round(),
        };
        let [wide, narrow] = [false, true].map(|bf16| {
            route(&Route {
                width: w as u64,
                top_k,
                max_rows: 64,
                bf16,
                bias,
                gates,
                scale,
            })
        });
        for (m, planned) in [(1, &narrow), (9, &wide), (64, &narrow)] {
            let mut p = Parity::new(&wide, Pins::all(BF16_FORM));
            (p.planned, p.device.compute) = (planned, Compute::Bf16);
            let mut x = p.inputs(&[(Rows, m)]);
            let sc = x[0].floats().unwrap().iter().enumerate().map(hard);
            x[0] = Tensor::f32(x[0].shape.clone(), sc.collect());
            assert!(p.step(&[(Rows, m)], &x, &["ax8860_route"]) < 1e-6);
        }
    }
}
