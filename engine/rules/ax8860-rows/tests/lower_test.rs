use DimName::{Hidden, Rows, Vocab};
use tessera_ax8860_axk::testutil::{Parity, bf16_pins};
use tessera_ax8860_rows as _;
use tessera_graph::{Act, DType, Dim, DimName, EntryKind, Graph, Port, Role, TensorType};
use tessera_interp::Tensor as Values;
use tessera_lower::Pins;
use tessera_testkit::graphs::{floats, residual_norm};
use tessera_trace::{Embed, Model, Tensor, Weights, declare};

/// `f` of two inputs with rows of `width`.
fn binary(width: u64, f: impl Fn(&Tensor, &Tensor) -> Tensor) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 64), Dim::fixed(Hidden, width)]);
    let port = || floats([Rows, Hidden]);
    let [x, y] = m.entry(EntryKind::Forward, [port(), port()]);
    m.finish([(Role::Logits, &f(&x, &y))])
}

/// Runs the graph with f32 and bf16 rows.
fn check(g: &Graph, rows: &[u64], rules: &[&str]) {
    for (pins, most) in [(Pins::default(), 2e-5), (bf16_pins(), 6e-3)] {
        let mut parity = Parity::new(g, pins);
        for &m in rows {
            let x = parity.inputs(&[(Rows, m)]);
            let error = parity.step(&[(Rows, m)], &x, rules);
            assert!(error < most, "{m} rows: {error}");
        }
    }
}

#[test]
fn norms_follow_sums() {
    let rules = ["ax8860_rms_norm", "ax8860_rms_norm", "ax8860_map"];
    for width in [1024, 4112] {
        check(
            &residual_norm(&[Dim::bounded(Rows, 64)], width),
            &[1, 9, 64],
            &rules,
        );
    }
}

#[test]
fn maps_match_reference() {
    let gate = |x: &Tensor, y: &Tensor| x.rms(1e-6).act(Act::Silu).mul(&y.rms(1e-6));
    let rules = ["ax8860_rms_norm", "ax8860_rms_norm", "ax8860_map"];
    check(&binary(5632, gate), &[1, 64], &rules);
    let acts = [
        Act::Gelu,
        Act::GeluTanh,
        Act::Silu,
        Act::Sigmoid,
        Act::Exp,
        Act::Tanh,
    ];
    for act in acts {
        let g = binary(100, |x, y| x.scale(3.0).add(y).act(act).max(0.1).shift(0.5));
        check(&g, &[3], &["ax8860_map"]);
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
        let dims = [(Vocab, 1003), (Hidden, width)].map(|(name, n)| Dim::fixed(name, n));
        let m = Model::new([vec![Dim::bounded(Rows, 64)], dims.to_vec()].concat());
        let w: Table = declare(&m);
        let tokens = Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows], DType::U32),
        };
        let [ids] = m.entry(EntryKind::Forward, [tokens]);
        let picked = m.embed(&ids, &w.embed);
        let (out, rules): (_, &[&str]) = match normed {
            true => (picked.rms(1e-6), &["ax8860_gather", "ax8860_rms_norm"]),
            false => (picked, &["ax8860_gather"]),
        };
        let g = m.finish([(Role::Logits, &out)]);
        check(&g, &[1, 9, 64], rules);
    }
}

#[test]
fn argmax_finds_first() {
    // Sums of small integers are exact in bf16.
    let coarse = |x: Values| {
        let values = x.floats().unwrap().iter().map(|v| (v * 4.0).round());
        Values::f32(x.shape.clone(), values.collect())
    };
    let rules = ["ax8860_map", "ax8860_argmax"];
    for width in [100, 151_936] {
        let m = Model::new(vec![Dim::bounded(Rows, 64), Dim::fixed(Hidden, width)]);
        let port = || floats([Rows, Hidden]);
        let [x, y] = m.entry(EntryKind::Forward, [port(), port()]);
        let g = m.finish([(Role::Tokens, &x.add(&y).top_k(1))]);
        for pins in [Pins::default(), bf16_pins()] {
            let mut parity = Parity::new(&g, pins);
            for rows in [1, 9] {
                let sizes = [(Rows, rows)];
                let inputs = parity.inputs(&sizes);
                let inputs: Vec<_> = inputs.into_iter().map(coarse).collect();
                parity.step(&sizes, &inputs, &rules);
            }
        }
    }
}

#[test]
fn softmax_weighs_rows() {
    let rules = ["ax8860_softmax", "ax8860_softmax"];
    for (width, rows) in [(40, &[1, 9, 64][..]), (32_768, &[1, 9])] {
        let g = binary(width, |x, y| {
            let logits = x.add(y);
            let mixed = logits.softmax().mul(&logits);
            mixed.scale(width as f32 / 8.0).softmax()
        });
        check(&g, rows, &rules);
    }
}
