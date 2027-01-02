use crate::fuse::{MHC_OP_ONE, MHC_OP_RS, MhcKind, check_mhc, mhc_bit};
use crate::fuse_mhc::{MHC_OP_WAIT, mhc_plan_mask, rs_mhc_scratch};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::kernels::{AllReduce, GatherRows, ReduceScatter};
use tessera_lower::{
    Arg, ByBackend, DType, Extent, Kernel, KernelRef, Launch, Plan, Shape, Slot, Source, Step,
};

#[derive(Clone, Debug, PartialEq)]
struct FakeMhc(&'static str, Vec<Arg>, usize);
impl Kernel for FakeMhc {
    fn name(&self) -> &'static str {
        self.0
    }
    fn source(&self) -> Source {
        let text = ByBackend::default();
        Source::Fixed {
            entry: self.0,
            text,
        }
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        let (args, shape) = (self.1.clone(), Shape::Line(1));
        vec![Launch { args, shape }; self.2]
    }
}

fn sl(b: u32, len: usize, bf16: bool) -> Slot {
    let form = if bf16 { BF16_FORM } else { F32_FORM };
    Slot {
        form,
        ..Slot::floats(b, len)
    }
}
fn mk_args(bs: &[Slot], sk: &[usize], vs: &[u32]) -> Vec<Arg> {
    let b = bs
        .iter()
        .zip(sk)
        .map(|(&s, &k)| Arg::Buffer(s, Extent::Fixed(k)));
    b.chain(vs.iter().map(Arg::value)).collect()
}
fn stp(n: &'static str, r: &[Slot], w: Slot, a: &[Slot], args: Vec<Arg>, nl: usize) -> Step {
    let k = KernelRef::new(FakeMhc(n, args, nl));
    Step {
        also: a.to_vec(),
        ..Step::new(k, "t", r.to_vec(), w)
    }
}

#[test]
fn fuse_mhc_checks() {
    let (r, d, eps, t2) = (16usize, 128usize, 1e-6f32.to_bits(), 2.0f32.to_bits());
    let (rd, r4d, r24) = (r * d, r * 4 * d, r * 24);
    let (s0, y, hy) = (sl(0, rd, true), sl(1, rd, true), sl(2, r4d, true));
    let (po, cb, oh0) = (sl(3, r24, true), sl(4, r24, true), sl(0, r4d, true));
    let pa = mk_args(
        &[hy, y, po, cb, oh0],
        &[0; 5],
        &[16, 128, t2, 1, 4, eps, 24, 8, 31],
    );
    let pm = stp(
        "cuda_mhc_post_mix",
        &[hy, y, po, cb],
        oh0,
        &[],
        pa.clone(),
        1,
    );
    let ar = |wire, lane| {
        let k = KernelRef::new(AllReduce {
            len: y.len,
            wire,
            bf16: true,
        });
        Step {
            lane,
            ..Step::new(k, "t", vec![s0], y)
        }
    };
    let ptr = |s: Slot, sk: usize| (s.buffer as u64 + 1) * 10_000 + sk as u64;
    let pl = |steps| Plan {
        ranks: 4,
        steps,
        ..Default::default()
    };
    let plan = pl(vec![ar(DType::Fp8, 0), pm.clone()]);
    let m = check_mhc(&plan, &plan.steps[0], 1, &pa, None, ptr).unwrap();
    assert_eq!(
        (m.kind, m.rows, m.dim, m.fused),
        (MhcKind::PostMix, r, d, true)
    );
    let b1 = mhc_bit(MHC_OP_ONE, MhcKind::PostMix, DType::Fp8, false);
    assert_eq!(mhc_plan_mask(&plan, 0..2, |_, _, _| true), b1);

    let ids = [5, 6, 7, 8, 9, 0, 10, 11, 0, 12];
    let lens = [24 * 4 * d, 3, 24, r24, d, rd, r24, r4d, 448, 1];
    let bf16s = [
        false, false, false, true, false, true, true, true, false, false,
    ];
    let ex: Vec<Slot> = (0..10).map(|i| sl(ids[i], lens[i], bf16s[i])).collect();
    let pr_s = [
        hy, y, po, cb, ex[0], ex[1], ex[2], ex[3], ex[4], ex[5], ex[6], ex[7], ex[8], ex[9],
    ];
    let pr_k = [64, 0, 24, 24, 0, 0, 0, 24, 0, 0, 0, 0, 0, 0];
    let pr_a = mk_args(
        &pr_s,
        &pr_k,
        &[16, 128, 8, t2, 1, 4, eps, 24, 8, eps, eps, eps, 24, 207],
    );
    let op = ex[5];
    let pr = stp(
        "cuda_mhc_post_rms_pre",
        &pr_s[..9],
        op,
        &ex[6..],
        pr_a.clone(),
        2,
    );
    let (rs0, gr_o) = (sl(0, 4 * rd, true), sl(13, 4 * rd, true));
    let rsk = ReduceScatter {
        start: 0,
        total: rs0.len,
        wire: DType::Fp8,
        bf16: true,
    };
    let grk = GatherRows {
        start: 0,
        len: op.len,
        wire: DType::Fp8,
        bf16: true,
    };
    let rpl = pl(vec![
        Step::new(KernelRef::new(rsk), "t", vec![rs0], y),
        pr,
        Step::new(KernelRef::new(grk), "t", vec![op], gr_o),
    ]);
    assert!(check_mhc(&rpl, &rpl.steps[0], 1, &pr_a, None, ptr).is_none());
    let h = check_mhc(&rpl, &rpl.steps[0], 1, &pr_a, Some(0xDEAD), ptr).unwrap();
    assert_eq!(
        (h.kind, h.out_pre, h.w_bf16, h.hyper),
        (MhcKind::PostRmsPre, 0xDEAD, false, 30_064)
    );
    assert_eq!(rs_mhc_scratch(&rpl, 0..3, |_, _, _| true), op.bytes());
    let brs = mhc_bit(MHC_OP_RS, MhcKind::PostRmsPre, DType::Fp8, true);
    assert_eq!(mhc_plan_mask(&rpl, 0..3, |_, _, _| true), brs);
    let wpl = pl(vec![
        ar(DType::Bf16, 1),
        stp("noop", &[], sl(14, 4, true), &[], vec![], 1),
        pm,
    ]);
    let bw = mhc_bit(MHC_OP_WAIT, MhcKind::PostMix, DType::Bf16, false);
    assert_eq!(mhc_plan_mask(&wpl, 0..3, |_, _, _| true), bw);
}
