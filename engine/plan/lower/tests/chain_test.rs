use common::{f32t, push_entry};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{Act, Dim, EntryKind, Graph, NodeId, Op, Role, Row, Stage};
use tessera_lower::kernels::{Map, MapStage};
use tessera_lower::sites::Chain;
use tessera_lower::{
    ByBackend, Device, Kernel, KernelRef, Launch, Plan, Slot, Source, Step, Tree, Wants,
    kernel_identity,
};
use tessera_testkit::graphs::push_node as push;

mod common;

fn row(stage: Stage) -> Op {
    Op::Row(Row(vec![stage]))
}
/// The chain site at `g`'s first output, and its tree.
fn chain_at(g: &Graph) -> (Chain, Tree<'_>) {
    let dev = Device::default();
    let parts = dev.division();
    let r = [(Rows, 1)];
    let tree = Tree::upto(g, 0, Wants::ALL, &r, &[], &dev.pins, dev.kept, &parts, 0).unwrap();
    (tree.site(tree.outputs[0].0).expect("chain matches"), tree)
}

#[test]
fn chain_stops_turn() {
    use tessera_testkit::graphs::{turned, with_stage};
    let g = turned(&[Dim::bounded(Rows, 8)]);
    let gate = g.entries[0].outputs[0].node;
    let up = Some(g.nodes[gate.0 as usize].ty.clone());
    let g = with_stage(with_stage(g, Stage::Act(Act::Silu), None), Stage::Mul, up);
    let (chain, tree) = chain_at(&g);
    // Chain stops at gate rather than svh.
    assert_eq!(chain.stages.len(), 2);
    assert_eq!(chain.reads[0], tree.of(gate).unwrap());
}

/// Equal name and Debug text. Entry and source differ.
#[derive(Clone, Copy, Kernel)]
#[launch(name = "same_op", sizes = [8, 640], source = same_source, launches = Vec::new())]
struct Same(&'static str, Body);
#[derive(Clone, Copy)]
enum Body {
    Text(&'static str),
    Made(MapStage),
}
impl std::fmt::Debug for Same {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("same")
    }
}
fn same_source(k: &Same) -> Source {
    let stage = match k.1 {
        Body::Text(text) => {
            let (text, entry) = (ByBackend::from_fn(|_| text), k.0);
            return Source::Fixed { text, entry };
        }
        Body::Made(stage) => stage,
    };
    let Source::Made(mut body) = Map::plain(vec![stage]).source() else {
        unreachable!();
    };
    body.entry = k.0.into();
    Source::Made(body)
}
fn step_of<K: Kernel + 'static>(k: K, len: usize) -> Step {
    Step::new(KernelRef::new(k), "r", Vec::new(), Slot::floats(0, len))
}

#[test]
fn source_identity() {
    use Body::{Made, Text};
    let (add, mul) = (Made(MapStage::Add), Made(MapStage::Mul));
    for [a, b, c] in [
        [
            ("entry_a", Text("v1")),
            ("entry_b", Text("v1")),
            ("entry_a", Text("v2")),
        ],
        [("made_a", add), ("made_b", add), ("made_a", mul)],
    ] {
        let [a, b, c] = [a, b, c].map(|(n, body)| Same(n, body));
        let [ia, ib, ic] = [a, b, c].map(|k| kernel_identity(&k));
        assert_eq!((ia.0.as_ref(), ib.0.as_ref()), (a.0, b.0));
        assert!(ia != ib && ia != ic);
    }
}

#[test]
fn timings_prefer_source() {
    let mut dev = Device::default();
    let a = Same("made_a", Body::Made(MapStage::Add));
    let b = Same("made_b", Body::Made(MapStage::Mul));
    let c = Same("made_c", Body::Made(MapStage::Act(Act::Silu)));
    let (sa, sb) = (step_of(a, 16), step_of(b, 16));
    dev.fit([(&sa, 1e-3), (&sb, 10e-3)]);
    assert_eq!(dev.samples(), 2);
    assert!((dev.seconds(&a, 16) - 1e-3).abs() < 1e-9);
    assert!((dev.seconds(&b, 16) - 10e-3).abs() < 1e-9);
    let fallback = dev.seconds(&c, 16);
    assert!((fallback - 5.5e-3).abs() < 1e-6, "fallback {fallback}");
    dev.fit_cold([(&sa, 2e-3), (&sb, 40e-3)]);
    assert!((dev.seconds_in(0, &a, 16, true) - 2e-3).abs() < 1e-9);
    assert!((dev.seconds_in(0, &b, 16, true) - 40e-3).abs() < 1e-9);
}

type Count = Arc<AtomicUsize>;
/// Source calls, load calls, load key and scale.
struct CountingMade(Count, Option<Count>, Option<u64>, bool);
fn counting(calls: &Count, loads: Option<&Count>, key: Option<u64>, scale: bool) -> CountingMade {
    CountingMade(Arc::clone(calls), loads.map(Arc::clone), key, scale)
}
impl std::fmt::Debug for CountingMade {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "counting_made {} {}", self.3, self.1.is_some())
    }
}
impl Kernel for CountingMade {
    fn name(&self) -> &'static str {
        "counting_made"
    }
    fn source(&self) -> Source {
        self.0.fetch_add(1, Ordering::Relaxed);
        scaled_map(self.3).source()
    }
    fn load(&self, len: usize) -> Option<tessera_lower::Load> {
        self.1.as_ref()?.fetch_add(1, Ordering::Relaxed);
        scaled_map(self.3).load(len)
    }
    fn load_key(&self) -> Option<u64> {
        self.2
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }
}

#[test]
fn unmeasured_skips_source() {
    let mut dev = Device::default();
    let calls = Arc::new(AtomicUsize::new(0));
    let k = counting(&calls, None, None, false);
    let step = step_of(counting(&calls, None, None, false), 16);
    let plan = Plan::default();
    assert!(dev.seconds(&k, 16) > 0.0);
    assert!(dev.step_seconds(&plan, &step).unwrap().0 > 0.0);
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    dev.fit([(&step, 2e-3)]);
    assert!((dev.seconds(&k, 16) - 2e-3).abs() < 1e-9 && calls.load(Ordering::Relaxed) > 0);
    // KernelRef caches entry and identity without re-rendering source.
    let id = step.kernel.identity();
    let seen = calls.load(Ordering::Relaxed);
    for _ in 0..100 {
        let ids = (step.kernel.identity(), step.kernel.entry());
        assert_eq!(ids, (id.clone(), id.0.clone()));
        assert!(dev.step_seconds(&plan, &step).unwrap().0 > 0.0);
    }
    assert_eq!(calls.load(Ordering::Relaxed), seen);
}

fn gb10_device() -> Device {
    Device::default().on(tessera_lower::Platform {
        name: "NVIDIA GB10".into(),
        backend: "cuda".into(),
        units: 48,
        bandwidth: 273e9,
        limits: tessera_lower::Limits::assumed(),
        ..tessera_lower::Platform::default()
    })
}

#[test]
fn unmeasured_caches_chip_model() {
    let dev = gb10_device();
    let (calls, loads) = (Arc::default(), Arc::default());
    let k = counting(&calls, Some(&loads), Some(1), false);
    let first = dev.seconds(&k, 256);
    assert!(first > 0.0);
    for _ in 0..100 {
        assert_eq!(dev.seconds(&k, 256), first);
    }
    let got = [&calls, &loads].map(|c| c.load(Ordering::Relaxed));
    assert_eq!(got, [0, 1]);
    // Distinct load keys never alias on the same device.
    let other_loads = Arc::default();
    let other = counting(&calls, Some(&other_loads), Some(2), true);
    let fresh = gb10_device().seconds(&other, 16_777_216);
    assert_eq!(dev.seconds(&other, 16_777_216), fresh);
    assert_eq!(other_loads.load(Ordering::Relaxed), 2);
}

/// Debug builds catch a load_key missing a read field.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "load_key misses a field")]
fn unmeasured_key_misses_field() {
    let (dev, c, l) = (gb10_device(), Arc::default(), Arc::default());
    // Without the check, the scaled kernel gets the plain estimate.
    dev.seconds(&counting(&c, Some(&l), Some(3), false), 16_777_216);
    dev.seconds(&counting(&c, Some(&l), Some(3), true), 16_777_216);
}

#[test]
fn unmeasured_map_order_independent() {
    let len = 16_777_216;
    let add = Map::plain(vec![MapStage::Add]);
    let scale = Map::plain(vec![MapStage::Scale(1.5)]);
    assert_eq!(add.sizes(), scale.sizes());
    assert_eq!(add.work(len), scale.work(len));
    order_free(&add, &scale, len);
}

/// Fresh estimates differ and hold in either evaluation order.
fn order_free(a: &dyn Kernel, b: &dyn Kernel, len: usize) -> (f64, f64) {
    let (fa, fb) = (gb10_device().seconds(a, len), gb10_device().seconds(b, len));
    assert_ne!(fa, fb);
    let ab = gb10_device();
    assert_eq!((ab.seconds(a, len), ab.seconds(b, len)), (fa, fb));
    let ba = gb10_device();
    assert_eq!((ba.seconds(b, len), ba.seconds(a, len)), (fb, fa));
    (fa, fb)
}
#[derive(Debug, Kernel)]
#[launch(
    name = "derived_keyed", sizes = [16], source = Map::plain(vec![MapStage::Add]).source(),
    launches = Vec::new(), load = scaled_map(self.scale).load(len),
    load_key = tessera_lower::load_key(self.scale),
)]
struct DerivedKeyed {
    scale: bool,
}
fn scaled_map(scale: bool) -> Map {
    Map::plain(vec![if scale {
        MapStage::Scale(1.5)
    } else {
        MapStage::Add
    }])
}
struct LoadPolicy(bool);
impl std::fmt::Debug for LoadPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LoadPolicy")
    }
}
#[derive(Debug, Kernel)]
#[launch(
    name = "derived_policy", sizes = [16], source = self.map().source(),
    launches = Vec::new(), load = self.map().load(len),
)]
struct PolicyKernel(LoadPolicy);
impl PolicyKernel {
    fn map(&self) -> Map {
        scaled_map(!self.0.0)
    }
}

#[test]
fn derived_load_keys() {
    let len = 16_777_216;
    let [a, b] = [false, true].map(|scale| DerivedKeyed { scale });
    assert!(a.load_key().is_some() && b.load_key().is_some() && a.load_key() != b.load_key());
    order_free(&a, &b, len);
    // Missing load_key stays uncached even with equal Debug text.
    let [pa, pb] = [true, false].map(|p| PolicyKernel(LoadPolicy(p)));
    assert_eq!(
        (format!("{pa:?}"), pa.load_key(), pb.load_key()),
        (format!("{pb:?}"), None, None)
    );
    order_free(&pa, &pb, len);
}

#[test]
fn gpu_skips_lacked_rules() {
    use tessera_lower::{Backend, Draft, Propose, Rule, T, select};
    static PROBES: AtomicUsize = AtomicUsize::new(0);
    struct MetalOnly;
    impl Propose for MetalOnly {
        fn at(&self, _: &Tree, _: T) -> Option<Vec<Draft>> {
            PROBES.fetch_add(1, Ordering::Relaxed);
            None
        }
        fn lacks(&self) -> &'static [Backend] {
            &[Backend::Cuda]
        }
    }
    static RULE: Rule = Rule {
        name: "test_metal_only_lacks_cuda",
        propose: &MetalOnly,
        module: module_path!(),
    };
    let g = tessera_testkit::graphs::scale_add_chain(1);
    PROBES.store(0, Ordering::Relaxed);
    assert!(select(&g, 0, &[(Rows, 8)], &gb10_device().adding(&RULE)).is_ok());
    assert_eq!(PROBES.load(Ordering::Relaxed), 0);
    let metal = Device::default()
        .on(tessera_lower::Platform {
            name: "Apple M4".into(),
            backend: "metal".into(),
            limits: tessera_lower::Limits::assumed(),
            ..tessera_lower::Platform::default()
        })
        .adding(&RULE);
    let _ = select(&g, 0, &[(Rows, 8)], &metal);
    assert!(PROBES.load(Ordering::Relaxed) > 0);
    // CPU zones skip GPU-backend-restricted rules.
    PROBES.store(0, Ordering::Relaxed);
    let cpu = Device::default()
        .zoned(tessera_sim::Cluster::cpu("cpu"))
        .adding(&RULE);
    assert!(select(&g, 0, &[(Rows, 8)], &cpu).is_ok());
    assert_eq!(PROBES.load(Ordering::Relaxed), 0);
}

#[test]
fn qsa_screen_replicated() {
    use tessera_lower::{Draft, Read, T, Term, lower, qsa_screen_kept};
    fn any(tree: &Tree, at: T) -> Option<Vec<Draft>> {
        let n = tree.node(at);
        let mut reads: Vec<Read> = n.args.iter().map(|&a| a.into()).collect();
        match n.term {
            Term::Leaf(_) => return None,
            Term::Op(Op::Qsa(q)) => reads.push(Read::Kept(qsa_screen_kept(q.block_cache?))),
            _ => {}
        }
        let op = common::MockOp("mock_any", 1.0);
        Some(vec![Draft::new(op, reads, tree.elements(at))])
    }
    let mut g = tessera_testkit::graphs::qsa_index(&tessera_testkit::graphs::QsaIndex {
        seqs: 1,
        context: 64,
        max_rows: Some(1),
        row_scale: 1,
        heads: 6,
        dim: 66,
        compress: 2,
        budget: 8,
        rotary: 64,
        theta: 1e4,
        eps: 1e-6,
        mrope: None,
        block_cache: true,
    });
    let bk = g.kept.len() - 1;
    g.kept[bk].placement = tessera_graph::Placement::Replicated;
    let dev = Device::default().adding(common::made("any", any));
    let plan = lower(&g, 0, &[(Seqs, 1), (Context, 64), (Rows, 1)], &dev).unwrap();
    let scr = qsa_screen_kept(bk as u32);
    let i = plan.kept.iter().position(|&(k, _)| k == scr).unwrap();
    assert!(plan.kept_info[i].replicated);
}

/// `silu(min(x, 7)) * clamp(up, lo, 7)`. `shared` also outputs the clamp.
fn clamp_graph(min_first: bool, lo: f32, shared: bool) -> (Graph, [NodeId; 2]) {
    let mut graph = Graph::new(vec![Dim::bounded(Rows, 8)]);
    let x_ty = f32t(vec![Rows.into(), 128u64.into()]);
    let g = &mut graph;
    let x = push(g, Op::Input { entry: 0, port: 0 }, vec![], x_ty.clone());
    let up = push(g, Op::Input { entry: 0, port: 1 }, vec![], x_ty.clone());
    let capped = push(g, row(Stage::Min(7.0)), vec![x], x_ty.clone());
    let act = push(g, row(Stage::Act(Act::Silu)), vec![capped], x_ty.clone());
    let (a, b) = (Stage::Min(7.0), Stage::Max(lo));
    let (first, second) = if min_first { (a, b) } else { (b, a) };
    let hi = push(g, row(first), vec![up], x_ty.clone());
    let held = push(g, row(second), vec![hi], x_ty.clone());
    let out = push(g, row(Stage::Mul), vec![act, held], x_ty.clone());
    let ins = [(Role::Tokens, &x_ty), (Role::Tokens, &x_ty)];
    let outs = &[out, held][..1 + usize::from(shared)];
    push_entry(g, EntryKind::Step, &ins, outs);
    (graph, [x, up])
}
fn clamp_chain(min_first: bool, lo: f32, shared: bool) -> (Chain, Vec<tessera_lower::T>) {
    let (g, ins) = clamp_graph(min_first, lo, shared);
    let (chain, tree) = chain_at(&g);
    (chain, ins.iter().map(|n| tree.of(*n).unwrap()).collect())
}

#[test]
fn chain_folds_clamp() {
    // Max-first, near-bound and shared clamps must not fold.
    let near = (-7.0f32).next_down();
    for (min_first, lo, shared, folds) in [
        (true, -7.0, false, true),
        (false, -7.0, false, false),
        (true, near, false, false),
        (true, -7.0, true, false),
    ] {
        let (chain, ins) = clamp_chain(min_first, lo, shared);
        assert_eq!(chain.stages.contains(&MapStage::MulClamp(7.0)), folds);
        if folds {
            let want = [
                MapStage::Min(7.0),
                MapStage::Act(Act::Silu),
                MapStage::MulClamp(7.0),
            ];
            assert_eq!((&chain.stages[..], chain.reads), (&want[..], ins));
        }
    }
}

#[test]
fn timed_fast_skips_sizes() {
    #[derive(Debug, Kernel)]
    #[launch(
        name = "cnt_sz", sizes = { self.0.fetch_add(1, Ordering::Relaxed); vec![16] },
        source = Map::plain(vec![]).source(), launches = vec![], load_key = 42,
    )]
    struct CntSz(Arc<AtomicUsize>);
    let (calls, mut dev) = (Arc::new(AtomicUsize::new(0)), Device::default());
    let (k, st) = (CntSz(Arc::clone(&calls)), step_of(CntSz(calls.clone()), 16));
    dev.fit([(&st, 1e-3)]);
    calls.store(0, Ordering::Relaxed);
    (0..8).for_each(|_| assert!((dev.seconds(&k, 16) - 1e-3).abs() < 1e-9));
    assert_eq!(calls.load(Ordering::Relaxed), 1);
}
