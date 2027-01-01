//! Plan fingerprint tests.

use crate::{Kernel, KernelRef, Launch, Needs, Plan, Shape, Slot, Source, Step};
use crate::{define_prefix, prefixed};

#[derive(Debug)]
struct Stub {
    prefix: &'static str,
    threads: usize,
    shared: usize,
}

impl Kernel for Stub {
    fn name(&self) -> &'static str {
        "stub"
    }
    fn source(&self) -> Source {
        Source::cuda(
            prefixed(self.prefix, "extern \"C\" __global__ void k() {}\n"),
            "k",
        )
    }
    fn launches(&self, step: &Step) -> Vec<Launch> {
        vec![Launch::plain(step, &[1], Shape::grid((4, 1), self.threads))]
    }
    fn needs(&self) -> Needs {
        Needs {
            dynamic_shared: self.shared,
            ..Needs::default()
        }
    }
}

#[test]
fn fingerprint_tracks_changes() {
    let fp = |id, prefix, threads, shared| {
        let stub = Stub {
            prefix,
            threads,
            shared,
        };
        let step = Step {
            kernel: KernelRef::new(stub),
            rule: "r",
            site: None,
            reads: Vec::new(),
            write: Slot::floats(0, 16),
            also: Vec::new(),
            covers: Vec::new(),
            zone: 0,
            lane: 0,
            table: None,
            index_table: None,
        };
        let plan = Plan {
            id,
            buffers: vec![64],
            steps: vec![step],
            ..Plan::default()
        };
        plan.fingerprint()
    };
    let base = fp(1, "", 128, 0);
    assert_eq!(fp(99, "", 128, 0), base);
    let mb = define_prefix([("MIN_BLOCKS", "4")]).unwrap();
    assert_ne!(fp(2, Box::leak(mb.into_boxed_str()), 128, 0), base);
    assert_ne!(fp(3, "", 256, 0), base);
    assert_ne!(fp(4, "", 128, 4096), base);
}

#[test]
fn schedule_declumps_comms() {
    use crate::schedule::OpMeta;
    let ops: [(&[u32], &[u32]); 6] = [
        (&[0], &[1]),
        (&[0], &[2, 3]),
        (&[2], &[4]),
        (&[3], &[5]),
        (&[1], &[6]),
        (&[4, 5, 6], &[7]),
    ];
    let fill = |i: usize, r: &mut Vec<u32>, w: &mut Vec<u32>, cw: &mut Vec<u32>| {
        r.extend(ops[i].0);
        w.extend(ops[i].1);
        cw.extend(ops[i].1);
    };
    let meta = OpMeta::build(vec![10, 20, 4, 4, 8, 8, 10, 10], 6, fill, [7]);
    let after = [vec![2, 4], vec![2, 3], vec![3, 5], vec![5], vec![5], vec![]];
    let (w, f, ns) = ([0, 0, 2, 2, 1, 3], [false; 6], [usize::MAX; 6]);
    let c = [true, false, true, true, false, false];
    assert_eq!(
        meta.greedy_order(false, &after, &w, &c, &f, &f, &ns, None),
        [0, 1, 2, 4, 3, 5]
    );
}

#[test]
fn slice_slot_mxfp4p() {
    use crate::Share;
    use tessera_mem::{form::Form, mxfp4p::MXFP4P};
    let v: Vec<f32> = (0..1536).map(|i| (i % 19) as f32 * 0.25).collect();
    let p2 = MXFP4P.pack_shape(&[6, 64], &v[..384]);
    let p3 = MXFP4P.pack_shape(&[4, 6, 64], &v);
    let slot = |sh: &[usize]| {
        let mut s = Slot::floats(0, sh.iter().product());
        (s.dims, s.shape) = crate::pack_shape(sh, s.len);
        s
    };
    let s = |a, f, c, w, i, o| Share {
        axis: a,
        first: f,
        count: c,
        whole: w,
        inner: i,
        outer_axis: o,
    };
    let mid = MXFP4P.share_shape(&p3, &[4, 6, 64], 0, [1, 2]).unwrap();
    let a = s(0, 2, 3, 6, 64, None).slice_slot(&MXFP4P, &p2, slot(&[3, 64]));
    let b = s(1, 32, 32, 64, 1, None).slice_slot(&MXFP4P, &p2, slot(&[6, 32]));
    let c = s(2, 32, 32, 64, 1, Some([1, 2, 4])).slice_slot(&MXFP4P, &p3, slot(&[2, 6, 32]));
    assert_eq!(a, MXFP4P.share_shape(&p2, &[6, 64], 0, [2, 3]));
    assert_eq!(b, MXFP4P.share_shape(&p2, &[6, 64], 1, [32, 32]));
    assert_eq!(c, MXFP4P.share_shape(&mid, &[2, 6, 64], 2, [32, 32]));
}
