use super::{Error, copy_pad_rows};
use std::ops::Range;
use tessera_codegen::Precision;
use tessera_lower::form::{BF16_FORM, F16_FORM, F32_FORM, U32_FORM};
use tessera_lower::{Plan, Platform, Slot};
use tessera_run::{Base, Error as RunError, Run};
fn sharded_branch(seg: tessera_graph::PathSeg) -> tessera_graph::Graph {
    use tessera_graph::{
        Act, DType, Dim, DimName, Entry, EntryKind, Graph, Node, NodeId, Numerics, Op, Output,
        Parts, PathSeg, Port, Role, Row, Stage, TensorType, Weight,
    };
    use tessera_graph_passes::{MoeShard, shard_with};
    let act = TensorType::new([DimName::Rows, DimName::Hidden], DType::F32);
    let wt = TensorType::new([DimName::Hidden, DimName::Hidden], DType::F32);
    let mut g = Graph::new(vec![
        Dim::bounded(DimName::Rows, 8),
        Dim::fixed(DimName::Hidden, 1024),
    ]);
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Tokens,
            ty: act.clone(),
        }],
        outputs: vec![Output {
            role: Role::Logits,
            node: NodeId(9),
        }],
    });
    g.weights = [PathSeg::Index(0), PathSeg::Index(1), seg]
        .into_iter()
        .map(|p| Weight {
            path: vec![p],
            ty: wt.clone(),
        })
        .collect();
    let row = |s| Op::Row(Row(vec![s]));
    let mut push = |op: Op, a: &[u32]| {
        let id = g.nodes.len() as u32;
        let ty = if matches!(op, Op::Weight(_)) {
            wt.clone()
        } else {
            act.clone()
        };
        g.nodes.push(Node {
            numerics: op.reduces().then(Numerics::default),
            ty,
            args: a.iter().copied().map(NodeId).collect(),
            op,
        });
        id
    };
    let x = push(Op::Input { entry: 0, port: 0 }, &[]);
    let [w0, w1, w2] = [0, 1, 2].map(|i| push(Op::Weight(i), &[]));
    let h = push(Op::Matmul, &[x, w0]);
    let a = push(row(Stage::Act(Act::Silu)), &[h]);
    let d = push(Op::Matmul, &[a, w1]);
    let r = push(row(Stage::Add), &[x, d]);
    let q = push(Op::Matmul, &[x, w2]);
    let _ = push(row(Stage::Add), &[r, q]);
    shard_with(&g, &Parts::even(2), &|_, _, _, _| true, MoeShard::Tp, 0)
        .unwrap()
        .graph
}
#[test]
fn own_unshard_opt_in() {
    use tessera_graph::{Op, PathSeg, Placement, Row, Stage};
    use tessera_graph_passes::{own_rows_attn, own_rows_attn_with};
    let mut knobs = tessera_lower::Knobs::default();
    assert_eq!(super::own_unshard_elems(&knobs), 0);
    knobs.parse("shard:own_unshard_elems=1048576").unwrap();
    let cap = super::own_unshard_elems(&knobs);
    assert_eq!(cap, 1_048_576);
    let ag = Op::Row(Row(vec![Stage::AllGather]));
    let body = sharded_branch(PathSeg::Index(2));
    assert_eq!(body.weights[2].ty.placement, Placement::split(0));
    assert!(body.nodes.iter().any(|n| n.op == ag));
    let off = own_rows_attn(&body).unwrap();
    assert_eq!(off.weights[2].ty.placement, Placement::split(0));
    assert!(off.nodes.iter().any(|n| n.op == ag));
    let below = own_rows_attn_with(&body, cap - 1, false).unwrap();
    assert_eq!(below.weights[2].ty.placement, Placement::split(0));
    let ok = own_rows_attn_with(&body, cap, false).unwrap();
    assert_eq!(ok.weights[2].ty.placement, Placement::Replicated);
    assert!(ok.nodes.iter().all(|n| n.op != ag));
    let mut head = body;
    head.weights[2].path = vec![PathSeg::Field("head".into())];
    assert_eq!(head.weights[2].ty.placement, Placement::split(0));
    let hd = own_rows_attn_with(&head, usize::MAX, false).unwrap();
    assert_eq!(hd.weights[2].ty.placement, Placement::split(0));
}
#[test]
#[rustfmt::skip]
fn yoco_split_buckets() {
    let f = |n, p, c| super::yoco_tail_split(n, 0, p, c);
    let c = (16384, 2413, 64);
    for (n, p, w) in [(1420,0,64),(4972,0,2413),(4972,2048,64),(7997,0,2413),(7997,5584,64),(8700,0,2556),(8700,6144,64),(16384,0,4096),(16384,12288,64),(33129,16384,2413),(43238,32768,2413),(43238,40825,64),(48700,32768,3644),(48700,45056,2413),(48700,46287,64)] { assert_eq!(f(n, p, c), w); }
    // DS4.1 YOCO tail=2414: 8K uses 2560, 131K uses 3584.
    let ds41 = (16384, 2414, 0);
    assert_eq!((f(8128, 0, ds41), super::row_bucket(f(8128, 0, ds41))), (2414, 2560));
    assert_eq!((f(32598, 16384, ds41), super::row_bucket(f(32598, 16384, ds41))), (3926, 4096));
    assert_eq!((f(130402, 114688, ds41), super::row_bucket(f(130402, 114688, ds41))), (3426, 3584));
    assert_eq!((f(260825, 245760, ds41), super::row_bucket(f(260825, 245760, ds41))), (2777, 3072));
    // Exact tie-breaks prefer exact tail over padded floor.
    let c24 = (24576, 2546, 64);
    for (n, p, w) in [(7691,0,2546),(8192,0,2546),(32768,24576,2546),(128179,122880,2546),(966000,958464,2546)] { assert_eq!(f(n, p, c24), w); }
    // Multi-chunk `rem > chunk` splits without charging extra launch.
    let c4 = (4096, 2546, 64);
    for (n, p, w) in [(4972,0,2546),(14000,8192,2546),(128179,122880,2546),(267821,262144,2546)] { assert_eq!(f(n, p, c4), w); }
    // `chunk < yoco` splits only when launch count stays flat.
    let c2 = (2048, 2541, 64);
    assert_eq!((f(8192, 4096, c2), f(8500, 4096, c2)), (64, 2541));
    assert_eq!(f(14000, 0, (16384, 2546, 64)), 2546);
    assert_eq!(f(43238, 32768, (16384, 0, 64)), 64);
}
struct CopyRun {
    base: Base,
    src_base: u64,
    dst_base: u64,
    src: Vec<u8>,
    dst: Vec<u8>,
    ops: Vec<(usize, u64, usize)>,
}
impl Run for CopyRun {
    fn base(&self) -> &Base {
        &self.base
    }
    fn base_mut(&mut self) -> &mut Base {
        &mut self.base
    }
    fn replan(&mut self, _: &Plan) -> Result<(), RunError> {
        Ok(())
    }
    fn submit(&mut self, _: Range<usize>) -> Result<(), RunError> {
        Ok(())
    }
    fn repeat(&mut self, _: usize, _: usize) -> Result<f64, RunError> {
        Ok(0.0)
    }
    fn address(&self, _: Slot) -> Option<u64> {
        Some(self.dst_base)
    }
    fn copy_from(&mut self, _: Slot, off: usize, src: u64, bytes: usize) -> Result<(), RunError> {
        self.ops.push((off, src, bytes));
        let data = if src >= self.dst_base && src < self.dst_base + self.dst.len() as u64 {
            let i = (src - self.dst_base) as usize;
            self.dst[i..i + bytes].to_vec()
        } else {
            let i = (src - self.src_base) as usize;
            self.src[i..i + bytes].to_vec()
        };
        self.dst[off..off + bytes].copy_from_slice(&data);
        Ok(())
    }
    fn device(&self) -> String {
        "mock".into()
    }
    fn platform(&self) -> Platform {
        Platform::host(Default::default())
    }
    fn precision(&self) -> Precision {
        Precision::EXACT
    }
}
fn copy_run(src: Vec<u8>, dst_len: usize) -> CopyRun {
    CopyRun {
        base: Base::default(),
        src_base: 0x5000,
        dst_base: 0x8000,
        src,
        dst: vec![0u8; dst_len],
        ops: Vec::new(),
    }
}
#[test]
fn copy_pad_bf16() {
    let mk_slot = |form| Slot {
        buffer: 0,
        offset: 0,
        len: 48,
        form,
        dims: 2,
        shape: [6, 8, 0, 0],
    };
    for (form, elem) in [(BF16_FORM, 2usize), (F32_FORM, 4usize), (U32_FORM, 4usize)] {
        let row_bytes = 8 * elem;
        let src: Vec<u8> = (0..2 * row_bytes)
            .map(|i| (i as u8).wrapping_add(1))
            .collect();
        let mut r = copy_run(src.clone(), 6 * row_bytes);
        copy_pad_rows(&mut r, mk_slot(form), 0x5000, (1, 2, 6, 8)).unwrap();
        let tail = 0x8000 + (2 * row_bytes) as u64;
        assert_eq!(
            r.ops,
            vec![
                (row_bytes, 0x5000, 2 * row_bytes),
                (3 * row_bytes, tail, row_bytes),
                (4 * row_bytes, tail, 2 * row_bytes),
            ]
        );
        assert_eq!(&r.dst[..row_bytes], &vec![0u8; row_bytes]);
        assert_eq!(&r.dst[row_bytes..3 * row_bytes], &src[..]);
        for row in 3..6 {
            assert_eq!(
                &r.dst[row * row_bytes..(row + 1) * row_bytes],
                &src[row_bytes..2 * row_bytes]
            );
        }
    }
    let mut r = copy_run(vec![0u8; 64], 64);
    assert!(matches!(
        copy_pad_rows(&mut r, mk_slot(F16_FORM), 0x5000, (0, 1, 2, 8)),
        Err(Error::Run(RunError::InputShape(0)))
    ));
}
