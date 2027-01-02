use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::testing::push;
use tessera_graph::{
    Act, DType, Dim, DimExpr, Entry, EntryKind, Graph, Node, NodeId, Numerics, Op, Output, Parts,
    PathSeg, Port, Role, Row, Stage, TensorType, Weight,
};

/// An entry of `kind` with token ports of these types.
fn entry(g: &mut Graph, kind: EntryKind, ins: Vec<TensorType>) {
    let port = |ty| Port {
        role: Role::Tokens,
        ty,
    };
    let inputs = ins.into_iter().map(port).collect();
    g.entries.push(Entry {
        kind,
        inputs,
        outputs: vec![],
    });
}

/// Makes `node` the first entry's logits.
fn finish(g: &mut Graph, node: NodeId) {
    g.entries[0].outputs.push(Output {
        role: Role::Logits,
        node,
    });
}

#[test]
fn overlap_balance_after_route() {
    use tessera_graph::DimName::{Experts, Ffn, TopK};
    use tessera_graph::Select;
    use tessera_graph_passes::{MoeShard, shard_mode};

    let mut g = Graph::new(vec![
        Dim::bounded(Rows, 8),
        Dim::fixed(Hidden, 16),
        Dim::fixed(Experts, 16),
        Dim::fixed(TopK, 2),
        Dim::fixed(Ffn, 8),
    ]);
    g.weights.push(Weight {
        path: vec![PathSeg::Field("down".into())],
        ty: TensorType::new([Experts, Hidden, Ffn], DType::F32),
    });
    let ins = vec![
        TensorType::new([Rows, TopK, Ffn], DType::F32),
        TensorType::new([Rows, Experts], DType::F32),
    ];
    entry(&mut g, EntryKind::Step, ins);
    let [h, scores] = [0, 1].map(|port| push(&mut g, Op::Input { entry: 0, port }, &[]));
    let w_down = push(&mut g, Op::Weight(0), &[]);
    let k = TopK.into();
    let ids = push(&mut g, Op::Select(Select::TopK { k }), &[scores]);
    let picked = push(&mut g, Op::Select(Select::Take), &[scores, ids]);
    let unit = push(&mut g, Op::Row(Row(vec![Stage::UnitSum])), &[picked]);
    let scaled = push(&mut g, Op::Row(Row(vec![Stage::Scale(2.5)])), &[unit]);
    let w_pick = push(&mut g, Op::Select(Select::Gather), &[w_down, ids]);
    let out_exp = push(&mut g, Op::Matmul, &[h, w_pick]);
    let mixed = push(&mut g, Op::Mix(1), &[out_exp, scaled]);
    finish(&mut g, mixed);

    let sharded = shard_mode(&g, &Parts::even(4), &|_, _, _, _| true, MoeShard::EpBal(2)).unwrap();
    let at = |f: &dyn Fn(&Op) -> bool| sharded.graph.nodes.iter().position(|n| f(&n.op));
    let scale_pos = at(&|op| *op == Op::Row(Row(vec![Stage::Scale(2.5)]))).expect("scale node");
    let bal_pos = at(&|op| matches!(op, Op::Select(Select::Balance { .. }))).expect("balance node");
    let gather_pos = at(&|op| *op == Op::Select(Select::Gather)).expect("gather node");
    assert!(
        scale_pos < bal_pos && bal_pos < gather_pos,
        "expected scale ({scale_pos}) < balance ({bal_pos}) < gather ({gather_pos})"
    );
}

#[test]
fn own_ple_unshards() {
    use tessera_graph::Placement;
    use tessera_graph_passes::{MoeShard, own_rows, own_rows_attn, shard_with};
    let ty = TensorType::new([Rows, Hidden], DType::F32);
    let wt = TensorType::new([Hidden, Hidden], DType::F32);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 8), Dim::fixed(Hidden, 1024)]);
    entry(&mut g, EntryKind::Forward, vec![ty.clone(), ty]);
    g.entries[0].inputs[1].role = Role::Ple;
    let w = |i| Weight {
        path: vec![PathSeg::Index(i)],
        ty: wt.clone(),
    };
    g.weights = (0..3).map(w).collect();
    let rw = |s| Op::Row(Row(vec![s]));
    let [x, ple] = [0, 1].map(|port| push(&mut g, Op::Input { entry: 0, port }, &[]));
    let [w0, w1, w2] = [0, 1, 2].map(|i| push(&mut g, Op::Weight(i), &[]));
    let up = push(&mut g, Op::Matmul, &[x, w0]);
    let act = push(&mut g, rw(Stage::Act(Act::Silu)), &[up]);
    let dn = push(&mut g, Op::Matmul, &[act, w1]);
    let res = push(&mut g, rw(Stage::Add), &[x, dn]);
    let pm = push(&mut g, Op::Matmul, &[ple, w2]);
    let out = push(&mut g, rw(Stage::Add), &[res, pm]);
    finish(&mut g, out);
    let s = shard_with(&g, &Parts::even(2), &|_, _, _, _| true, MoeShard::Tp, 0).unwrap();
    let (s, ag, ow) = (s.graph, rw(Stage::AllGather), rw(Stage::OwnRows));
    let (sp, oa) = (Placement::split(0), own_rows_attn(&s).unwrap());
    let has = |x: &Graph, o: &Op| x.nodes.iter().any(|k| k.op == *o);
    let pw = |x: &Graph| x.weights[2].ty.placement;
    assert!(pw(&s) == sp && pw(&own_rows(&s).unwrap()) == sp && pw(&oa) == Placement::Replicated);
    assert!(has(&s, &ag) && !has(&oa, &ag) && has(&oa, &ow));
}

#[test]
fn own_moe_router_local() {
    use tessera_graph::DimName::{Experts, Ffn, TopK};
    use tessera_graph::{Composite, Placement, Region, Select, View};
    use tessera_graph_passes::{
        OwnOpts, has_owned_router, own_rows, own_rows_opts, set_own_sketch,
    };
    let mut g = Graph::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(Hidden, 64),
        Dim::fixed(Experts, 8),
        Dim::fixed(TopK, 2),
        Dim::fixed(Ffn, 32),
    ]);
    let t_x = TensorType::new([Rows, Hidden], DType::F32);
    let t_m = TensorType::new(vec![DimExpr::Dim(Rows), DimExpr::Const(1)], DType::F32);
    let t_hh = TensorType::new([Hidden, Hidden], DType::F32);
    let t_rw = TensorType::new([Experts, Hidden], DType::F32);
    let t_e = TensorType::new([Experts, Ffn, Hidden], DType::F32);
    let t_d = TensorType::new([Experts, Hidden, Ffn], DType::F32);
    g.weights = [t_rw, t_e, t_d, t_hh.clone(), t_hh]
        .into_iter()
        .enumerate()
        .map(|(i, ty)| Weight {
            path: vec![PathSeg::Index(i as u32)],
            ty,
        })
        .collect();
    for (w, axis) in [(1, 1), (2, 2), (3, 0), (4, 1)] {
        g.weights[w].ty.placement = Placement::split(axis);
    }
    entry(&mut g, EntryKind::Step, vec![t_x, t_m]);
    let [x0, mk] = [0, 1].map(|port| push(&mut g, Op::Input { entry: 0, port }, &[]));
    let [rw, ew, dw, w0, w1] = [0, 1, 2, 3, 4].map(|w| push(&mut g, Op::Weight(w), &[]));
    let h = push(&mut g, Op::Matmul, &[x0, w0]);
    let p = push(&mut g, Op::Matmul, &[h, w1]);
    let x_ar = push(&mut g, Op::Row(Row(vec![Stage::AllReduce])), &[p]);
    g.nodes[x_ar.0 as usize].numerics = Some(Numerics {
        wire: Some(DType::Fp8),
        ..Numerics::default()
    });
    let moe_start = NodeId(g.nodes.len() as u32);
    let raw = push(&mut g, Op::Matmul, &[x_ar, rw]);
    let (e, k): (DimExpr, DimExpr) = (Experts.into(), TopK.into());
    let me = push(&mut g, Op::View(View::Expand { axis: 1, to: e }), &[mk]);
    let sc = push(&mut g, Op::Row(Row(vec![Stage::Add])), &[raw, me]);
    let ids = push(&mut g, Op::Select(Select::TopK { k: TopK.into() }), &[sc]);
    let pk = push(&mut g, Op::Select(Select::Take), &[sc, ids]);
    let gt = push(&mut g, Op::Row(Row(vec![Stage::UnitSum])), &[pk]);
    let shape = vec![DimExpr::Dim(Rows), DimExpr::Const(1), DimExpr::Dim(Hidden)];
    let xr = push(&mut g, Op::View(View::Reshape(shape.into())), &[x_ar]);
    let x_ex = push(&mut g, Op::View(View::Expand { axis: 1, to: k }), &[xr]);
    let [wu, wd] = [ew, dw].map(|w| push(&mut g, Op::Select(Select::Gather), &[w, ids]));
    let up = push(&mut g, Op::Matmul, &[x_ex, wu]);
    let dn = push(&mut g, Op::Matmul, &[up, wd]);
    let mix_start = NodeId(g.nodes.len() as u32);
    let out = push(&mut g, Op::Mix(1), &[dn, gt]);
    let moe_end = NodeId(g.nodes.len() as u32);
    let mut mix_r = Region::new(
        Composite::Named,
        [mix_start, moe_end],
        g.reads(mix_start, moe_end),
        vec![out],
    );
    let ports = [("x", dn), ("gates", gt)];
    tessera_graph::name_region(&g, &mut mix_r, "mix_test", &ports, &["mix"], &[], &[]).unwrap();
    let want_body = mix_r.named.as_ref().unwrap().body;
    g.regions.push(mix_r);
    let moe_reads = g.reads(moe_start, moe_end);
    g.regions.push(Region::new(
        Composite::Moe,
        [moe_start, moe_end],
        moe_reads,
        vec![out],
    ));
    finish(&mut g, out);
    let ow = own_rows(&g).unwrap();
    let owned = Placement::Owned { axis: 0 };
    let gr = Op::Row(Row(vec![Stage::GatherRows]));
    let top_own =
        |n: &Node| matches!(n.op, Op::Select(Select::TopK { .. })) && n.ty.placement == owned;
    let take_own = |n: &Node| n.op == Op::Select(Select::Take) && n.ty.placement == owned;
    let own_op = Op::Row(Row(vec![Stage::OwnRows]));
    let routed = |x: &Graph| {
        let any = |f: &dyn Fn(&Node) -> bool| x.nodes.iter().any(f);
        [any(&top_own), any(&take_own), any(&|n| n.op == own_op)]
    };
    let mix_hash = |x: &Graph| {
        let r = x.regions.iter().find(|r| r.named.is_some()).unwrap();
        tessera_graph::body_hash(x, r)
    };
    let gr_count = |x: &Graph| x.nodes.iter().filter(|n| n.op == gr).count();
    let r = ow
        .regions
        .iter()
        .find(|r| r.kind == Composite::Moe)
        .unwrap();
    assert_eq!((routed(&ow), mix_hash(&ow)), ([true; 3], want_body));
    assert!(ow.nodes[..r.start.0 as usize].iter().any(|n| n.op == gr));
    assert!(ow.nodes.iter().filter(|n| n.op == gr).all(|n| {
        let exact = n.ty.dtype == DType::U32 || n.ty.shape.0.last() == Some(&DimExpr::Dim(TopK));
        !exact || n.numerics.and_then(|u| u.wire) == Some(DType::F32)
    }));
    // Replicated router: runs on already-gathered x_ar, drops ids/gates GatherRows.
    let opts = OwnOpts {
        own_router: false,
        ..OwnOpts::PLAIN
    };
    let rep = own_rows_opts(&g, opts).unwrap();
    assert!(has_owned_router(&ow) && !has_owned_router(&rep));
    assert_eq!((routed(&rep), mix_hash(&rep)), ([false; 3], want_body));
    assert_eq!(gr_count(&ow), gr_count(&rep) + 2);
    let places = |x: &Graph| x.weights.iter().map(|w| w.ty.placement).collect::<Vec<_>>();
    assert_eq!(places(&rep), places(&ow));
    // Sketch on: the router runs on gathered rows.
    set_own_sketch(8, false);
    let sk = own_rows(&g).unwrap();
    set_own_sketch(0, false);
    assert!(!sk.nodes.iter().any(top_own));
}

#[test]
fn weight_align_beyond_256() {
    use std::sync::Mutex;
    use tessera_graph::DimName::Ffn;
    use tessera_graph::Placement;
    use tessera_graph_passes::shard_aligned;
    let ty = |shape: [tessera_graph::DimName; 2]| TensorType::new(shape, DType::F32);
    for (ffn, align) in [(2560usize, 512usize), (5120, 1024)] {
        let mut g = Graph::new(vec![
            Dim::bounded(Rows, 8),
            Dim::fixed(Hidden, 512),
            Dim::fixed(Ffn, ffn as u64),
        ]);
        for (i, sh) in [[Ffn, Hidden], [Hidden, Ffn]].into_iter().enumerate() {
            g.weights.push(Weight {
                path: vec![PathSeg::Index(i as u32)],
                ty: ty(sh),
            });
        }
        entry(&mut g, EntryKind::Forward, vec![ty([Rows, Hidden])]);
        let x = push(&mut g, Op::Input { entry: 0, port: 0 }, &[]);
        let [w1, w2] = [0, 1].map(|w| push(&mut g, Op::Weight(w), &[]));
        let up = push(&mut g, Op::Matmul, &[x, w1]);
        let inner = push(&mut g, Op::Row(Row(vec![Stage::Act(Act::Silu)])), &[up]);
        let down = push(&mut g, Op::Matmul, &[inner, w2]);
        let out = push(&mut g, Op::Row(Row(vec![Stage::Add])), &[x, down]);
        finish(&mut g, out);
        let seen = Mutex::new(Vec::new());
        let shares = |_: u32, _: &[usize], _: usize, c: usize| {
            seen.lock().unwrap().push(c);
            c.is_multiple_of(align)
        };
        let parts = Parts::even(2);
        let s = shard_aligned(&g, &parts, &shares).unwrap();
        let want = [
            Placement::Split { axis: 0, groups: 5 },
            Placement::Split { axis: 1, groups: 5 },
        ];
        let got: Vec<_> = s.graph.weights.iter().map(|w| w.ty.placement).collect();
        assert_eq!(got, want, "ffn {ffn}");
        let seen = seen.into_inner().unwrap();
        assert!(seen.contains(&align), "ffn {ffn} probes {seen:?}");
        for bad in [5, 10, 20, 40, 80, 160, 320, 640] {
            assert!(!seen.contains(&bad), "fallback count {bad} seen");
        }
        let mut per_rank: Vec<usize> = (0..2)
            .map(|r| parts.split_part(ffn, 5, r).unwrap().1)
            .collect();
        per_rank.sort_unstable_by(|a, b| b.cmp(a));
        assert_eq!(per_rank, [3 * align, 2 * align], "ffn {ffn}");
    }
}

#[test]
fn gather_heavy_threshold() {
    use tessera_graph::DimName::Ffn;
    use tessera_graph::Placement::{Replicated, Split};
    use tessera_graph_passes::{
        DEFAULT_MIN_GATHER_ELEMS, GatherCost, MoeShard, shard_mode, shard_with, shard_with_cost,
    };

    let mut g = Graph::new(vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(Hidden, 6144),
        Dim::fixed(Ffn, 576),
    ]);
    g.weights.push(Weight {
        path: vec![PathSeg::Field("kv_a".into())],
        ty: TensorType::new([Ffn, Hidden], DType::F32),
    });
    let x_ty = TensorType::new([Rows, Hidden], DType::F32);
    entry(&mut g, EntryKind::Forward, vec![x_ty]);
    let [x, w] = [Op::Input { entry: 0, port: 0 }, Op::Weight(0)].map(|op| push(&mut g, op, &[]));
    let m = push(&mut g, Op::Matmul, &[x, w]);
    let node = push(&mut g, Op::Row(Row(vec![Stage::Rms { eps: 1e-6 }])), &[m]);
    finish(&mut g, node);
    let parts = Parts::even(4);
    let all = |_: u32, _: &[usize], _: usize, _: usize| true;
    let ag = Op::Row(Row(vec![Stage::AllGather]));
    let base = shard_mode(&g, &parts, &all, MoeShard::Tp).unwrap();
    let def = shard_with(&g, &parts, &all, MoeShard::Tp, DEFAULT_MIN_GATHER_ELEMS).unwrap();
    assert_eq!(
        (DEFAULT_MIN_GATHER_ELEMS, &def.graph, &def.whole),
        (3_500_000, &base.graph, &base.whole)
    );
    let split = Split {
        axis: 0,
        groups: 18,
    };
    assert_eq!(base.graph.weights[0].ty.placement, split);
    assert_eq!(base.graph.nodes.iter().filter(|n| n.op == ag).count(), 1);
    for cut in [1_000_000, 3_500_000, 3_538_944] {
        let s = shard_with(&g, &parts, &all, MoeShard::Tp, cut).unwrap();
        assert_eq!((&s.graph, &s.whole), (&base.graph, &base.whole));
    }
    let rep = shard_with(&g, &parts, &all, MoeShard::Tp, 4_000_000).unwrap();
    assert_eq!(rep.graph.weights[0].ty.placement, Replicated);
    assert_eq!(rep.graph.nodes.iter().filter(|n| n.op == ag).count(), 0);
    let c = GatherCost {
        dram_bw: 240e9,
        stop_s: 29e-6,
        byte_s: 1.25 / 3.2e9,
        wire_bytes: 2,
        rows: 1,
    };
    let run = |mul: usize| {
        let wb = move |_: u32, sh: &[usize]| sh[0] * sh[1] * mul;
        shard_with_cost(&g, &parts, &all, MoeShard::Tp, 0, Some((c, &wb)))
            .unwrap()
            .graph
            .weights[0]
            .ty
            .placement
    };
    assert_eq!((run(1), run(4)), (Replicated, split));
}

/// Sharding leaves an inserted sum outside a named composite.
#[test]
fn named_leaves_sum() {
    use tessera_graph::{Composite, Region, body_hash, name_region};
    use tessera_graph_passes::shard;

    let mut g = tessera_graph::testing::mlp();
    let (start, end) = (NodeId(7), NodeId(10));
    let mut r = Region {
        kind: Composite::Mlp,
        start,
        end,
        inputs: g.reads(start, end),
        outputs: vec![NodeId(9)],
        named: None,
    };
    let ports = [("h", 6), ("up", 3), ("down", 4)].map(|(p, n)| (p, NodeId(n)));
    name_region(&g, &mut r, "probe", &ports, &["y"], &[], &[]).expect("a named region");
    let want = r.named.as_ref().unwrap().body;
    g.regions.push(r);
    let s = shard(&g, &Parts::even(2)).unwrap().graph;
    assert_eq!(body_hash(&s, &s.regions[0]), want);
    assert_eq!(
        s.node(s.regions[0].end).op,
        Op::Row(Row(vec![Stage::AllReduce]))
    );
}

fn moe_step_graph(dims: [u64; 5], weights: &[(&str, &[tessera_graph::DimName])]) -> Graph {
    use tessera_graph::DimName::{Experts, Ffn, Hidden, Rows, TopK};
    use tessera_graph::Shape;
    let mut g = Graph::new(vec![
        Dim::bounded(Rows, dims[0]),
        Dim::fixed(Hidden, dims[1]),
        Dim::fixed(Ffn, dims[2]),
        Dim::fixed(Experts, dims[3]),
        Dim::fixed(TopK, dims[4]),
    ]);
    let ft = |sh: Shape| TensorType::new(sh, DType::F32);
    let ins = vec![
        ft([Rows, TopK, Hidden].into()),
        TensorType::new([Rows, TopK], DType::U32),
        ft([Rows, TopK].into()),
    ];
    entry(&mut g, EntryKind::Step, ins);
    for &(name, sh) in weights {
        g.weights.push(Weight {
            path: vec![PathSeg::Field(name.into())],
            ty: ft(Shape(sh.iter().copied().map(DimExpr::Dim).collect())),
        });
    }
    g
}

#[test]
fn grid_bal() {
    use tessera_graph::DimName::{Experts, Ffn, Hidden};
    use tessera_graph::{EpPart, ErrorKind, Outer, Placement, Select, verify};
    use tessera_graph_passes::{MoeShard, shard_mode};
    let p4 = Parts::even(4);
    let mut g = moe_step_graph(
        [16, 4096, 1280, 512, 8],
        &[
            ("gate", &[Experts, Ffn, Hidden]),
            ("down", &[Experts, Hidden, Ffn]),
            ("gate_su", &[Experts, Hidden]),
            ("gate_sv", &[Experts, Ffn]),
        ],
    );
    let [x, ids, rw] = [0, 1, 2].map(|port| push(&mut g, Op::Input { entry: 0, port }, &[]));
    let [wg, wd, su, sv] = [0, 1, 2, 3].map(|w| push(&mut g, Op::Weight(w), &[]));
    let [su_g, wg_g, sv_g, wd_g] =
        [su, wg, sv, wd].map(|w| push(&mut g, Op::Select(Select::Gather), &[w, ids]));
    let xs = push(&mut g, Op::Row(Row(vec![Stage::Mul])), &[x, su_g]);
    let h0 = push(&mut g, Op::Matmul, &[xs, wg_g]);
    let h = push(&mut g, Op::Row(Row(vec![Stage::Mul])), &[h0, sv_g]);
    let y = push(&mut g, Op::Matmul, &[h, wd_g]);
    let mixed = push(&mut g, Op::Mix(1), &[y, rw]);
    finish(&mut g, mixed);

    let tr = |_: u32, _: &[usize], ax: usize, n: usize| ax == 0 || n.is_multiple_of(128);
    let gb = shard_mode(&g, &p4, &tr, MoeShard::GridBal(2, 64))
        .unwrap()
        .graph;
    verify(&gb).unwrap();
    let gp = |axis, extra| Placement::Group {
        axis,
        tp: 2,
        outer: Outer::Overlap { extra },
        groups: 0,
    };
    let ep = |extra| Placement::GroupEp {
        tp: 2,
        kind: EpPart::Overlap { extra },
    };
    assert_eq!(
        [0, 1, 2, 3].map(|i| gb.weights[i].ty.placement),
        [gp(1, 64), gp(2, 64), ep(64), gp(1, 64)]
    );
    let bal = Select::Balance {
        experts: 512,
        extra: 64,
        tp: 2,
    };
    assert!(gb.nodes.iter().any(|n| n.op == Op::Select(bal.clone())));
    for (w, pl) in [
        (None, gp(1, 32)),
        (Some(0usize), gp(1, 32)),
        (Some(2), ep(32)),
    ] {
        let mut bad = gb.clone();
        if let Some(w) = w {
            bad.weights[w].ty.placement = pl;
        }
        for n in &mut bad.nodes {
            match (w, &mut n.op) {
                (Some(w), Op::Weight(id)) if *id == w as u32 => n.ty.placement = pl,
                (None, Op::Select(Select::Balance { extra, .. })) => *extra = 32,
                _ => {}
            }
        }
        assert_eq!(verify(&bad).unwrap_err().error.kind, ErrorKind::Placement);
    }
}

#[test]
fn looped_moe_tp_shards() {
    use tessera_graph::DimName::{Experts, Ffn, Hidden};
    use tessera_graph::{Placement, Select, verify};
    use tessera_graph_passes::{MoeShard, shard_mode};

    let mut g = moe_step_graph(
        [8, 256, 1024, 4, 2],
        &[
            ("up", &[Experts, Ffn, Hidden]),
            ("dn", &[Experts, Hidden, Ffn]),
        ],
    );
    let [x0, ids, rw] = [0, 1, 2].map(|port| push(&mut g, Op::Input { entry: 0, port }, &[]));
    let [up, dn] = [0, 1].map(|w| push(&mut g, Op::Weight(w), &[]));
    let mut mixed = Vec::new();
    for _ in 0..2 {
        let [wu, wd] = [up, dn].map(|w| push(&mut g, Op::Select(Select::Gather), &[w, ids]));
        let h = push(&mut g, Op::Matmul, &[x0, wu]);
        let h = push(&mut g, Op::Row(Row(vec![Stage::Act(Act::Silu)])), &[h]);
        let y = push(&mut g, Op::Matmul, &[h, wd]);
        let m = push(&mut g, Op::Mix(1), &[y, rw]);
        let normed = push(&mut g, Op::Row(Row(vec![Stage::Rms { eps: 1e-6 }])), &[m]);
        mixed.push(normed);
    }
    let out = push(&mut g, Op::Row(Row(vec![Stage::Add])), &mixed);
    finish(&mut g, out);
    let s = shard_mode(&g, &Parts::even(4), &|_, _, _, _| true, MoeShard::Tp)
        .unwrap()
        .graph;
    verify(&s).unwrap();
    assert_eq!(
        [0, 1].map(|i| s.weights[i].ty.placement),
        [Placement::split(1), Placement::split(2)]
    );
    let ar = Op::Row(Row(vec![Stage::AllReduce]));
    assert_eq!(s.nodes.iter().filter(|n| n.op == ar).count(), 2);
}

#[test]
fn sliced_k_wire() {
    use tessera_graph::{DimName::Vocab, Placement, Select, View, verify};
    use tessera_graph_passes::{MoeShard, own_rows, shard_with};

    let (r, h, v, role) = (Rows, Hidden, Vocab, Role::Logits);
    let mut g = Graph::new(vec![Dim::fixed(r, 4), Dim::fixed(h, 8), Dim::fixed(v, 16)]);
    let ty = |s: [tessera_graph::DimName; 2]| TensorType::new(s, DType::F32);
    let wt = |s| Weight {
        path: vec![],
        ty: ty(s),
    };
    g.weights = vec![wt([h, h]), wt([h, h]), wt([v, h])];
    entry(&mut g, EntryKind::Forward, vec![ty([r, h])]);
    let x = push(&mut g, Op::Input { entry: 0, port: 0 }, &[]);
    let [w0, w1, wh] = [0, 1, 2].map(|i| push(&mut g, Op::Weight(i), &[]));
    let h0 = push(&mut g, Op::Matmul, &[x, w0]);
    let act = push(&mut g, Op::Row(Row(vec![Stage::Act(Act::Silu)])), &[h0]);
    let dn = push(&mut g, Op::Matmul, &[act, w1]);
    let h1 = push(&mut g, Op::Row(Row(vec![Stage::Add])), &[x, dn]);
    let full = push(&mut g, Op::Matmul, &[h1, wh]);
    let (start, len) = (0u64.into(), 8u64.into());
    let sl = Op::View(View::Slice {
        axis: 0,
        start,
        len,
    });
    let sw = push(&mut g, sl, &[wh]);
    let sub = push(&mut g, Op::Matmul, &[h1, sw]);
    let top = push(&mut g, Op::Select(Select::TopK { k: 1u64.into() }), &[sub]);
    let pick = push(&mut g, Op::Select(Select::Take), &[sub, top]);
    g.entries[0].outputs = [full, top, pick].map(|node| Output { role, node }).into();
    let sh = shard_with(&g, &Parts::even(2), &|_, _, _, _| true, MoeShard::Ep, 1)
        .unwrap()
        .graph;
    assert_eq!(sh.weights[2].ty.placement, Placement::split(1));
    let wired = sh.wired(DType::Fp8);
    let nw = |n: &Node| n.numerics.and_then(|u| u.wire);
    let wire = |gr: &Graph, st| -> Vec<_> {
        let op = Op::Row(Row(vec![st]));
        gr.nodes.iter().filter(|n| n.op == op).map(nw).collect()
    };
    let want = vec![Some(DType::Fp8), Some(DType::Bf16), Some(DType::Bf16)];
    assert_eq!(wire(&wired, Stage::AllReduce), want);
    let ow = own_rows(&wired).unwrap();
    verify(&ow).unwrap();
    assert_eq!(wire(&ow, Stage::ReduceScatter), want);
    let out_w = |i: usize| nw(ow.node(ow.entries[0].outputs[i].node));
    assert_eq!(
        [0, 1, 2].map(out_w),
        [DType::Bf16, DType::F32, DType::F32].map(Some)
    );
}
