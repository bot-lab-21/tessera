use DimName::{Heads, Hidden, Rows, Vocab};
use tessera_ax8860_axk::testutil::{Parity, bf16_pins};
use tessera_ax8860_rows as _;
use tessera_graph::{DType, Dim, DimExpr, DimName, EntryKind, Port, Role, TensorType};
use tessera_lower::Pins;
use tessera_trace::Model;

/// Swaps axes `a` and `b`, or joins two parts.
fn copies(dt: DType, join: bool, [rows, a, b, c]: [u64; 4]) {
    let dims = [(Heads, a), (Vocab, b), (Hidden, c)].map(|(name, n)| Dim::fixed(name, n));
    let m = Model::new([vec![Dim::bounded(Rows, 512)], dims.to_vec()].concat());
    let role = if dt == DType::U32 {
        Role::Tokens
    } else {
        Role::Logits
    };
    let port = |names: &[DimName]| Port {
        role,
        ty: TensorType::new(
            names.iter().map(|&d| DimExpr::Dim(d)).collect::<Vec<_>>(),
            dt,
        ),
    };
    let out = if join {
        let ports = [port(&[Rows, Heads, Vocab]), port(&[Rows, Heads, Hidden])];
        let [x, y] = m.entry(EntryKind::Forward, ports);
        x.concat(&y)
    } else {
        let [x] = m.entry(EntryKind::Forward, [port(&[Rows, Heads, Vocab, Hidden])]);
        x.permute(&[0, 2, 1, 3])
    };
    let g = m.finish([(role, &out)]);
    let narrow = bf16_pins();
    for pins in [Pins::default(), narrow.clone().outputs(narrow.weights)] {
        let mut p = Parity::new(&g, pins);
        let x = p.inputs(&[(Rows, rows)]);
        assert!(
            p.step(&[(Rows, rows)], &x, &["ax8860_view"]) < 8e-3,
            "{rows} rows"
        );
    }
}

#[test]
fn swaps_narrow_axes() {
    for shape in [
        [1, 12, 1000, 1],
        [5, 5, 700, 1],
        [3, 200, 7, 3],
        [200, 3, 33, 2],
    ] {
        copies(DType::F32, false, shape);
        copies(DType::U32, false, shape);
    }
}

#[test]
fn joins_narrow_parts() {
    for shape in [[3, 1001, 4, 1], [1, 70, 3, 5], [7, 129, 9, 32]] {
        copies(DType::F32, true, shape);
    }
}

#[test]
fn folds_chained_concats() {
    let narrow = bf16_pins();
    let both = [Pins::default(), narrow.clone().outputs(narrow.weights)];
    let port = |names: &[DimName]| Port {
        role: Role::Logits,
        ty: TensorType::new(
            names.iter().map(|&d| DimExpr::Dim(d)).collect::<Vec<_>>(),
            DType::F32,
        ),
    };
    let check = |g: &tessera_graph::Graph, rows: &[u64], steps: usize| {
        let rules = vec!["ax8860_view"; steps];
        for pins in both.clone() {
            let mut p = Parity::new(g, pins);
            for &r in rows {
                let x = p.inputs(&[(Rows, r)]);
                assert!(p.step(&[(Rows, r)], &x, &rules) < 8e-3, "{r} rows");
            }
        }
    };
    // Non-last-axis 5-way join with odd wide width.
    let m = Model::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(Heads, 1),
        Dim::fixed(Hidden, 4103),
    ]);
    let xs = m.entry(
        EntryKind::Forward,
        [0; 5].map(|_| port(&[Rows, Heads, Hidden])),
    );
    let j = |a: &tessera_trace::Tensor, b: &tessera_trace::Tensor| {
        a.permute(&[0, 2, 1])
            .concat(&b.permute(&[0, 2, 1]))
            .permute(&[0, 2, 1])
    };
    let out = xs.into_iter().reduce(|a, b| j(&a, &b)).unwrap();
    check(&m.finish([(Role::Logits, &out)]), &[1, 5], 1);
    // Shared intermediate root stays separate.
    let ms = Model::new(vec![
        Dim::bounded(Rows, 8),
        Dim::fixed(Heads, 1),
        Dim::fixed(Hidden, 128),
    ]);
    let [a, b, c, d] = ms.entry(
        EntryKind::Forward,
        [0; 4].map(|_| port(&[Rows, Heads, Hidden])),
    );
    let ab = j(&a, &b);
    let abcd = j(&j(&ab, &c), &d);
    check(
        &ms.finish([(Role::Taps, &ab), (Role::Logits, &abcd)]),
        &[3],
        2,
    );
    // Two kernels join ten parts.
    let mc = Model::new(vec![Dim::bounded(Rows, 160), Dim::fixed(Hidden, 19)]);
    let ys = mc.entry(EntryKind::Forward, [0; 10].map(|_| port(&[Rows, Hidden])));
    let cat = ys.into_iter().reduce(|a, b| a.concat(&b)).unwrap();
    check(&mc.finish([(Role::Logits, &cat)]), &[1, 129], 2);
    let me = Model::new(vec![
        Dim::bounded(Rows, 65),
        Dim::fixed(Heads, 1),
        Dim::fixed(Hidden, 5120),
    ]);
    let [ex] = me.entry(EntryKind::Forward, [port(&[Rows, Heads, Hidden])]);
    check(
        &me.finish([(Role::Logits, &ex.expand(1, 4u64))]),
        &[1, 65],
        1,
    );
}
