//! Verifies `Coded` expand peeling and clamped SwiGLU posts.

use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, EntryKind, Graph, NodeId, Op, Parts, Port, Role, Select, Stage, TensorType,
};
use tessera_lower::form::{Pins, named};
use tessera_lower::testing::{
    add_w, by_name, expand, f32t, inp, made as r, mock_fallback, mock_view, push_entry,
    reshape_one, stage,
};
use tessera_lower::{ByBackend, Device, Draft, Kernel, Needs, Source, T, Tree, Wants, lower};
use tessera_sites::{Coded, conv_halo_words};
use tessera_testkit::graphs::push_node;

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "mock_coded", sizes = [self.0.rows, self.0.n, self.0.k, self.0.repeat],
    source = Source::Fixed { text: ByBackend::default(), entry: "mock_coded" },
    launches = Vec::new(), needs = Needs::text(), guess = 1e-9,
    accepts = self.0.accepts(input, form), emits = self.0.emits(form),
    load = Some(self.0.load(128, 128)),
)]
struct MockCoded(Coded);
fn gather(g: &mut Graph, w: NodeId, ids: NodeId, ty: TensorType) -> NodeId {
    push_node(g, Op::Select(Select::Gather), vec![w, ids], ty)
}
fn mm(g: &mut Graph, a: NodeId, b: NodeId, ty: TensorType) -> NodeId {
    push_node(g, Op::Matmul, vec![a, b], ty)
}
fn propose_mock_coded(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find(tree, at, 128)?;
    Some(vec![Draft::new(MockCoded(site), reads, site.rows * site.n)])
}
fn propose_mock_capped(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find_capped(tree, at, 128)?;
    Some(vec![Draft::new(MockCoded(site), reads, site.rows * site.n)])
}
/// `Coded` must reject one id per row (`narrow_ids`).
fn build_graph(extra_reader: bool, output_expand: bool, narrow_ids: bool) -> Graph {
    let (experts, top_k, k, n) = (8u64, 4u64, 128u64, 128u64);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 64)]);
    let picks = if narrow_ids { 1 } else { top_k };
    let ids_dims = [Rows.into(), top_k.into()][..2 - usize::from(narrow_ids)].to_vec();
    let w_ty = f32t(vec![experts.into(), n.into(), k.into()]);
    let x_ty = f32t(vec![Rows.into(), k.into()]);
    let ids_ty = TensorType::new(ids_dims, DType::U32);
    let (x, ids) = (inp(&mut g, 0, x_ty.clone()), inp(&mut g, 1, ids_ty.clone()));
    let (w0, w1) = (add_w(&mut g, "w0", w_ty.clone()), add_w(&mut g, "w1", w_ty));
    let rsh = reshape_one(&mut g, x, k);
    let e_ty = f32t(vec![Rows.into(), top_k.into(), k.into()]);
    let exp = expand(&mut g, rsh, top_k, e_ty.clone());
    let p_ty = f32t(vec![Rows.into(), picks.into(), n.into(), k.into()]);
    let pick0 = gather(&mut g, w0, ids, p_ty.clone());
    let pick1 = gather(&mut g, w1, ids, p_ty);
    let o_ty = f32t(vec![Rows.into(), top_k.into(), n.into()]);
    let mut outs = vec![
        mm(&mut g, exp, pick0, o_ty.clone()),
        mm(&mut g, exp, pick1, o_ty),
    ];
    if extra_reader {
        outs.push(stage(&mut g, Stage::Scale(2.0), &[exp], e_ty));
    }
    if output_expand {
        outs.push(exp);
    }
    let ins = [(Role::Tokens, &x_ty), (Role::Positions, &ids_ty)];
    push_entry(&mut g, EntryKind::Forward, &ins, &outs);
    g
}
fn mock_device(capped: bool) -> Device {
    let f = named("trellis_k4_pmcgx").unwrap();
    let rule = if capped {
        propose_mock_capped
    } else {
        propose_mock_coded
    };
    Device::default()
        .adding(r("mock_coded", rule))
        .adding(r("mock_view", mock_view))
        .pinned(Pins::default().pin("w0", f).pin("w1", f))
}

#[test]
fn peels_shared_expand() {
    let dev = mock_device(false);
    let cases = [
        (false, false, 0, 4),
        (true, false, 1, 4),
        (false, true, 1, 1),
    ];
    for (extra, out_exp, views, repeat) in cases {
        let plan = lower(&build_graph(extra, out_exp, false), 0, &[(Rows, 8)], &dev).unwrap();
        assert_eq!(by_name(&plan, "mock_strided").count(), views);
        let sizes: Vec<_> = by_name(&plan, "mock_coded")
            .map(|s| s.kernel.sizes())
            .collect();
        assert_eq!(sizes, vec![vec![32, 128, 128, repeat]; 2]);
    }
}

#[test]
fn rejects_narrow_ids() {
    let dev = mock_device(false).adding(r("mock_fallback", mock_fallback));
    let plan = lower(&build_graph(false, false, true), 0, &[(Rows, 8)], &dev).unwrap();
    assert_eq!(by_name(&plan, "mock_coded").count(), 0);
}

fn coded_leg(g: &mut Graph, tag: &str, w: NodeId) -> NodeId {
    let (x, ids, h) = (NodeId(5), NodeId(1), Stage::Hadamard { block: 128 });
    let [kt, ot, pt] = [5, 8, 6].map(|i| g.nodes[i].ty.clone());
    let w1d = f32t(vec![8u64.into(), 128u64.into()]);
    let su = add_w(g, &format!("su{tag}"), w1d.clone());
    let sv = add_w(g, &format!("sv{tag}"), w1d);
    let sp = gather(g, su, ids, kt.clone());
    let wp = gather(g, w, ids, pt);
    let vp = gather(g, sv, ids, ot.clone());
    let xs = stage(g, Stage::Mul, &[x, sp], kt.clone());
    let xr = stage(g, h.clone(), &[xs], kt);
    let m = mm(g, xr, wp, ot.clone());
    let yr = stage(g, h, &[m], ot.clone());
    stage(g, Stage::Mul, &[yr, vp], ot)
}
fn chain(g: &mut Graph, mut x: NodeId, stages: &[Stage], ty: &TensorType) -> NodeId {
    for s in stages {
        x = stage(g, s.clone(), &[x], ty.clone());
    }
    x
}

#[test]
fn clamp_swiglu_posts() {
    use Stage::{Act as SAct, Max, Min, Mul, Scale};
    let dev = mock_device(true);
    for post_want in [6u32, 7, 8, 9] {
        let mut g = build_graph(false, false, false);
        let ot = g.nodes[8].ty.clone();
        let c = coded_leg(&mut g, "_g", NodeId(2));
        let out = match post_want {
            8 => {
                let s = [
                    Scale(1.0 / 16.0),
                    SAct(Act::Tanh),
                    Scale(16.0),
                    SAct(Act::Relu),
                ];
                let r = chain(&mut g, c, &s, &ot);
                stage(&mut g, Mul, &[r, r], ot)
            }
            9 => {
                let u = coded_leg(&mut g, "_u", NodeId(3));
                let gm = chain(&mut g, c, &[SAct(Act::Silu), Min(10.0)], &ot);
                let um = chain(&mut g, u, &[Min(10.0), Max(-10.0)], &ot);
                stage(&mut g, Mul, &[gm, um], ot)
            }
            6 => chain(&mut g, c, &[Min(7.0), Max(-7.0)], &ot),
            _ => {
                let (role, ty) = (Role::Logits, ot.clone());
                g.entries[0].inputs.push(Port { role, ty });
                let ext = inp(&mut g, 2, ot.clone());
                let hs = chain(&mut g, c, &[Min(7.0), SAct(Act::Silu)], &ot);
                stage(&mut g, Mul, &[hs, ext], ot)
            }
        };
        g.entries[0].outputs.truncate(1);
        g.entries[0].outputs[0].node = out;
        if post_want == 9 {
            let (pt, rs) = (Parts::even(1), [(Rows, 8)]);
            let tr = Tree::upto(&g, 0, Wants::ALL, &rs, &[], &dev.pins, dev.kept, &pt, 0).unwrap();
            let (gate, reads) = Coded::find_capped(&tr, tr.outputs[0].0, 128).expect("post==9");
            assert_eq!((gate.post, gate.cap, gate.has_extra()), (9, 10.0, true));
            let (up, _) = Coded::find_capped(&tr, reads[5], 128).expect("post==6");
            assert_eq!((up.post, up.cap), (6, 10.0));
        } else {
            assert_eq!(lower(&g, 0, &[(Rows, 8)], &dev).unwrap().steps.len(), 1);
        }
    }
}

#[test]
fn conv_halo_15480() {
    let (m, n, tile_m) = (15_480usize, 7_680usize, 256usize);
    let mb = m.div_ceil(tile_m);
    for seqs in [1usize, 4, 64] {
        let got = conv_halo_words(m, n, seqs, tile_m).unwrap();
        assert!(got >= mb * 2 * n + seqs * 3 * n);
        assert!(got >= seqs * 4 * n + (n / 128) * 2 * seqs);
    }
}
