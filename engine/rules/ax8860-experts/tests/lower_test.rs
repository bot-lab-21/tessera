use tessera_ax8860_axk::testutil::Parity;
use tessera_ax8860_experts as _;
use tessera_ax8860_linear as _;
use tessera_ax8860_rows as _;
use tessera_graph::{Dim, DimName::Rows, Graph, Op, Row, Stage};
use tessera_interp::Tensor;
use tessera_lower::{Compute, Pins, form::BF16_FORM, form::named};
use tessera_testkit::graphs::*;

/// If `hot`, one row has only infinities.
fn check(g: &Graph, form: &str, rules: &[&str], hot: bool, scale: f32, knobs: &str, ms: &[u64]) {
    let pins = Pins::all(named(form).unwrap()).activations(BF16_FORM);
    let mut parity = Parity::new(g, pins.pin("before*", BF16_FORM).pin("after*", BF16_FORM));
    parity.scale_weights(scale);
    parity.device = parity.device.ranked(vec![0; 4]).as_rank(1);
    if !knobs.is_empty() {
        parity.device.knobs.parse(knobs).unwrap();
    }
    for &m in ms {
        let mut x = parity.inputs(&[(Rows, m)]);
        if hot && m > 1 {
            let mut v = x[0].floats().unwrap().to_vec();
            let width = v.len() / m as usize;
            v[width..2 * width].fill(f32::INFINITY);
            x[0] = Tensor::f32(x[0].shape.clone(), v);
        }
        assert!(parity.step(&[(Rows, m)], &x, rules) < 1e-2, "{form}, {m}");
    }
}

fn routed(form: &str, sizes: [u64; 4], scale: f32, knobs: &str, ms: &[u64]) {
    let rules = ["ax8860_matmul", "ax8860_experts", "ax8860_matmul"];
    let g = moe_layer(&[Dim::bounded(Rows, 64)], sizes);
    check(&g, form, &rules, false, scale, knobs, ms);
}

#[test]
fn routed_planar_match() {
    routed("bf16", [12, 8, 400, 272], 1.0, "", &[1, 33]);
    routed("mxfp4p", [9, 1, 576, 512], 1.0, "", &[1, 33]);
    routed("mxfp4p", [9, 1, 1024, 1024], 1.0, "", &[1]);
    routed("mxfp8p", [9, 2, 768, 512], 1.0, "", &[1, 33]);
}

#[test]
fn routed_nvfp4p_match() {
    routed("nvfp4p", [9, 2, 576, 512], 0.3318336, "", &[1, 33]);
    routed("nvfp4p", [9, 2, 2048, 512], 85.2, "", &[1]);
    let picks = "ax8860_experts:share=1024";
    routed("nvfp4p", [9, 2, 576, 512], 0.3318336, picks, &[1]);
}

#[test]
fn clamped_and_ranged_match() {
    let rules = ["ax8860_matmul", "ax8860_experts", "ax8860_matmul"];
    let g = limited_moe_layer(&[Dim::bounded(Rows, 64)], [8, 3, 576, 512], Some(16.0));
    // Some parts have no own picks.
    let (split, one_row) = (with_split_picks(g.clone()), "ax8860_experts:rows=1");
    for (form, scale) in [("mxfp4p", 1.0), ("nvfp4p", 0.3318336)] {
        for knobs in ["ax8860_experts:buffers=1", "ax8860_experts:buffers=2"] {
            check(&g, form, &rules, false, scale, knobs, &[1, 5, 33]);
        }
        check(&split, form, &rules, false, scale, one_row, &[5]);
    }
}

#[test]
fn single_products_match() {
    for kind in [PickKind::Plain, PickKind::Mix, PickKind::Gated] {
        let mut g = picked_rows(&PickedRows {
            kind,
            experts: 9,
            top_k: 6,
            k: 576,
            n: 80,
            max_rows: 64,
        });
        let nodes = g.nodes.clone();
        for a in g.nodes.iter_mut().flat_map(|n| &mut n.args) {
            let n = &nodes[a.0 as usize];
            let one = n.op == Op::Row(Row(vec![Stage::Scale(1.0)]));
            *a = if one { n.args[0] } else { *a };
        }
        for (f, s) in [("mxfp4p", 1.0), ("nvfp4p", 0.3318336)] {
            check(&g, f, &["ax8860_experts"], true, s, "", &[1, 33]);
        }
    }
}

#[test]
fn routers_match() {
    for (width, top_k, bias, gates, scale) in [
        (100, 7, Bias::None, Gates::None, 1.0),
        (61, 4, Bias::Input, Gates::Sum, 2.5),
        (264, 6, Bias::Input, Gates::Picked, 1.0),
        (40, 4, Bias::None, Gates::Softmax, 1.0),
    ] {
        let hard = |(i, v): (usize, &f32)| match (i / width, i % width) {
            (1, c) => [200.0, 100.0, -100.0, -200.0].get(c).map_or(-900.0, |v| *v),
            (2, c) if c != 5 && c != width - 1 => f32::NEG_INFINITY,
            _ => (v * 4.0).round(),
        };
        let [wide, narrow] = [false, true].map(|bf16| {
            route(&Route {
                width: width as u64,
                top_k,
                max_rows: 64,
                bf16,
                bias,
                gates,
                scale,
            })
        });
        for (m, planned) in [(1, &narrow), (9, &wide), (64, &narrow)] {
            let mut parity = Parity::new(&wide, Pins::all(BF16_FORM));
            (parity.planned, parity.device.compute) = (planned, Compute::Bf16);
            let mut x = parity.inputs(&[(Rows, m)]);
            let scores = x[0].floats().unwrap().iter().enumerate().map(hard);
            x[0] = Tensor::f32(x[0].shape.clone(), scores.collect());
            assert!(parity.step(&[(Rows, m)], &x, &["ax8860_route"]) < 1e-6);
        }
    }
}
