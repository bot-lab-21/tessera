use crate::resolve_engine;
use tessera_graph::DimName::{Context, Rows};
use tessera_graph::{
    DType, Dim, Entry, EntryKind, Graph, Op, Output, Port, Role, Row, Stage, TensorType,
};
use tessera_lower::form::BF16_FORM;
use tessera_lower::kernels::{Map, MapStage};
use tessera_lower::rule::ProposeFn;
use tessera_lower::{Cluster, Compute, Device, Draft, Pins, Platform, Rule, T, Term, Tree};
use tessera_testkit::graphs::push_node;
fn propose_bf16_prefill(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let n = tree.node(at);
    if !matches!(n.term, Term::Stage(Stage::Softmax)) {
        return None;
    }
    let rows = tree.size(Rows).unwrap_or(0);
    // Prefill requires Compute::Bf16, matching planar mxfp4p kernels.
    if rows > 1 && tree.compute_at(at) != Compute::Bf16 {
        return None;
    }
    Some(vec![Draft::new(
        Map::plain(vec![MapStage::Scale(1.0)]),
        [n.args[0]],
        tree.elements(at),
    )])
}
fn bf16_gpu() -> Platform {
    Platform::preset("cuda", "sm_121").expect("sm_121 preset")
}
fn softmax_graph(with_kept: bool) -> Graph {
    let mut g = Graph::new(vec![Dim::bounded(Rows, 256), Dim::bounded(Context, 256)]);
    let ty = TensorType::new(vec![Rows.into(), 16u64.into()], DType::F32);
    if with_kept {
        g.kept.push(TensorType::new(
            vec![Context.into(), 16u64.into()],
            DType::F32,
        ));
    }
    let x = push_node(&mut g, Op::Input { entry: 0, port: 0 }, vec![], ty.clone());
    let y = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Softmax])),
        vec![x],
        ty.clone(),
    );
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Tokens,
            ty,
        }],
        outputs: vec![Output {
            role: Role::Logits,
            node: y,
        }],
    });
    g
}
#[test]
fn resolve_engine_bf16_fallback() {
    let propose = propose_bf16_prefill as ProposeFn;
    let rule = Rule::made("bf16_prefill", module_path!(), propose);
    let probe = [(Rows, 1), (Context, 256)];
    // Exact covers decode only, while Bf16 covers prefill too.
    let g = softmax_graph(false);
    let dev = Device::default()
        .on(bf16_gpu())
        .zoned(Cluster::one("gpu"))
        .adding(rule)
        .pinned(Pins::default().native_activations());
    let got = resolve_engine(&dev, &g, 0, &probe).expect("bf16 candidate should rescue prefill");
    assert_eq!(got.compute, Compute::Bf16);
    assert_eq!(got.pins.activations.name(), BF16_FORM.name());
    // Native KV defers until activations resolve to Bf16.
    let g_kv = softmax_graph(true);
    let dev_kv = dev
        .clone()
        .pinned(Pins::default().native_activations().native_kept());
    let got_kv = resolve_engine(&dev_kv, &g_kv, 0, &probe)
        .expect("deferred KV resolution should succeed after bf16 activations");
    assert_eq!(got_kv.compute, Compute::Bf16);
    assert_eq!(got_kv.pins.activations.name(), BF16_FORM.name());
    assert!(!got_kv.pins.needs_resolve());
    // When both candidates fail prefill, resolution still errors.
    let fail = Device::default()
        .on(bf16_gpu())
        .zoned(Cluster::one("gpu"))
        .pinned(Pins::default().native_activations());
    assert!(resolve_engine(&fail, &g, 0, &probe).is_err());
}

pub(crate) fn matmul_graph(n: u64, k: u64) -> Graph {
    use tessera_graph::{DimExpr, DimName::Hidden, Node, NodeId, Numerics, PathSeg, Weight};
    let mut g = Graph::new(vec![Dim::fixed(Rows, 1), Dim::fixed(Hidden, k)]);
    let x_ty = TensorType::new([Rows, Hidden], DType::Bf16);
    let w_ty = TensorType::new(vec![DimExpr::Const(n), DimExpr::Const(k)], DType::Bf16);
    g.weights.push(Weight {
        path: vec![PathSeg::Field("p".into())],
        ty: w_ty.clone(),
    });
    let x = push_node(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        vec![],
        x_ty.clone(),
    );
    let w = push_node(&mut g, Op::Weight(0), vec![], w_ty);
    let y_ty = TensorType::new(vec![Rows.into(), DimExpr::Const(n)], DType::Bf16);
    let mm = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op: Op::Matmul,
        args: vec![x, w],
        ty: y_ty.clone(),
        numerics: Some(Numerics::default()),
    });
    let out = push_node(&mut g, Op::Row(Row(vec![Stage::Add])), vec![mm, mm], y_ty);
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Logits,
            ty: x_ty,
        }],
        outputs: vec![Output {
            role: Role::Logits,
            node: out,
        }],
    });
    g
}

#[test]
fn place_gather_cost() {
    use crate::Place;
    use crate::rank_wire::placement_fingerprint;
    use tessera_lower::{Knobs, Tag, Wires};

    let (g, pins, wires, def) = (
        matmul_graph(1280, 5120),
        Pins::all(BF16_FORM),
        Wires::default(),
        Knobs::default(),
    );
    let cuda = Device::default().on(bf16_gpu());
    let place = Place::mesh(4, vec![], true).with_link(2e-6, 25e9, Tag::Measured);
    assert!(place.gather_cost(&cuda, &pins, &def).is_none());
    let legacy = place.split(&g, (&pins, &wires, &def)).unwrap();
    let cuda_g = place.split_for(&g, &cuda, (&pins, &wires, &def)).unwrap();
    assert_eq!(
        placement_fingerprint(&legacy),
        placement_fingerprint(&cuda_g)
    );
    let mut npu = Device::default();
    (npu.platform.backend, npu.platform.arch, npu.platform.name) =
        ("ax8860".into(), "neutron-v7".into(), "AX8860P".into());
    npu.platform.bandwidth = 240e9;
    assert!((place.gather_cost(&npu, &pins, &def).unwrap().stop_s - 29e-6).abs() < 1e-12);
    let mut manual = Knobs::default();
    manual.parse("shard:min_gather_elems=10000000").unwrap();
    assert!(place.gather_cost(&npu, &pins, &manual).is_none());
}
