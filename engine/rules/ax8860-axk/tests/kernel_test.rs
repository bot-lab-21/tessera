//! Unit tests for NPU kept-output kernel bindings and shared helpers.

use npu_sim::exec::{Chip, Kernel as SimKernel, Memory};
use npu_sim::timing::{Costs, simulate};
use npu_tinyc::compile::flatten;
use tessera_ax8860_axk::testutil::{Board, model};
use tessera_ax8860_axk::{
    AxKernel, CaseKernel, IDS_AXK, INT_MATH_AXK, KeptKernel, KeptOut, Passes, fp32_flag, pick_cores,
};
use tessera_lower::form::{BF16_FORM, F32_FORM, U32_FORM};
use tessera_lower::kernels::CopyBytes;
use tessera_lower::{Arg, Extent, Keeping, Kernel, KernelRef, Output, Plan, Slot, Step, Tensor};

fn buf(id: u32) -> Arg {
    Arg::Buffer(Slot::floats(id, 4), Extent::Fixed(0))
}

fn kept(
    text: &'static str,
    writes: usize,
    kept_out: KeptOut,
    passes: impl Into<Passes>,
) -> KeptKernel {
    KeptKernel {
        base: AxKernel {
            name: "test_k",
            text,
            sizes: vec![4],
            work: 4,
            reads: vec![F32_FORM; 3],
            writes: vec![F32_FORM; writes],
        },
        kept_out,
        skip_tail: 0,
        passes: passes.into(),
        commit_text: Some("commit"),
    }
}

#[test]
fn kept_kernel_bindings() {
    assert_eq!(fp32_flag(F32_FORM), Some(1));
    assert_eq!(fp32_flag(BF16_FORM), Some(0));
    assert_eq!(fp32_flag(U32_FORM), None);
    assert_eq!(
        (
            pick_cores(4, 4, 4),
            pick_cores(3, 4, 4),
            pick_cores(8, 4, 1)
        ),
        (4, 1, 1)
    );

    let reads = vec![Slot::floats(1, 4), Slot::floats(2, 4), Slot::floats(3, 4)];
    let step = |k: KernelRef| {
        let mut s = Step::new(k, "test_k", reads.clone(), Slot::floats(10, 4));
        s.also.push(Slot::floats(11, 4));
        s
    };

    let none = KeptKernel {
        skip_tail: 1,
        ..kept("peek", 2, KeptOut::None, 1)
    };
    assert!(none.accepts(0, F32_FORM) && none.emits(F32_FORM) && none.emits_at(1, F32_FORM));
    assert!(none.commit().is_none());
    let args = step(KernelRef::new(none)).launches()[0].args.clone();
    assert_eq!(args, vec![buf(1), buf(2), buf(10), buf(11)]);

    let single = kept("peek", 2, KeptOut::Single(Keeping::Peeks), 1);
    let twin = single.commit().unwrap();
    let p_args = step(KernelRef::new(single)).launches()[0].args.clone();
    let c_args = step(twin).launches()[0].args.clone();
    assert_eq!(p_args, vec![buf(1), buf(2), buf(3), buf(10), buf(11)]);
    assert_eq!(c_args, vec![buf(1), buf(2), buf(3), buf(10), buf(3)]);

    let pair = kept("peek", 3, KeptOut::Pair(Keeping::Peeks), 1);
    let pair_twin = pair.commit().unwrap();
    let pp_args = step(KernelRef::new(pair)).launches()[0].args.clone();
    let pc_args = step(pair_twin).launches()[0].args.clone();
    assert_eq!(
        pp_args,
        vec![buf(1), buf(2), buf(3), buf(10), buf(11), buf(2)]
    );
    assert_eq!(
        pc_args,
        vec![buf(1), buf(2), buf(3), buf(10), buf(3), buf(2)]
    );

    let (s, d) = (Slot::floats(0, 4), Slot::floats(1, 4));
    let copy = Step::new(KernelRef::new(CopyBytes { bytes: 16 }), "c", vec![s], d);
    let plan = Plan {
        steps: vec![copy],
        buffers: vec![16, 16],
        inputs: vec![s],
        outputs: vec![Output {
            slot: d,
            shape: vec![4],
        }],
        ..Plan::default()
    };
    let t = Tensor::f32(vec![4], vec![1.5, -2.0, 3.25, 4.0]);
    let out = Board::default().run(&plan, &[], std::slice::from_ref(&t));
    assert_eq!(out[0], t.bytes());
}

#[test]
fn uneven_core_loops() {
    // The other cores are slower for the first passes.
    let text = "kernel uneven\ncores 4\ninput x s32[8]\noutput y s32[4, 8]\nif core == 0 {\n    segment {\n        keep buffer pass s32[8]\n        pass[:] = load x[:] on sdma[0]\n    }\n    segment until pass[0] {\n        y[0, :] = store pass[:] on sdma[1]\n        pass[:] = load x[:] on sdma[0]\n    }\n} else {\n    for i in 0..9 {\n        segment {\n            buffer v s32[8]\n            v[:] = load x[:] on sdma[0]\n            y[core, :] = store v[:] on sdma[1]\n        }\n    }\n}";
    let costs = Costs {
        until_passes: 200.0,
        ..Costs::MAIX2027
    };
    let full = simulate(&model(text), &costs).unwrap();
    let time = |passes: Passes| {
        let load = kept(text, 1, KeptOut::None, passes).load(1);
        load.unwrap().trip.float
    };
    let long = time(200.into());
    assert!((long / (full.total - full.launch) - 1.0).abs() < 1e-2);
    // Each core has its passes, and cases give a mean.
    assert!(time(vec![1, 200].into()) < long / 10.0);
    let mean = time(Passes(vec![vec![200.0], vec![100.0]]));
    assert!((mean * 2.0 / (long + time(100.into())) - 1.0).abs() < 1e-6);
}

#[test]
fn case_times() {
    let copies = |n: usize| -> &'static str {
        let text = format!(
            "kernel copies\ninput x s32[8]\noutput y s32[8]\nfor i in 0..{n} {{\n    segment {{\n        buffer v s32[8]\n        v[:] = load x[:] on sdma[0]\n        y[:] = store v[:] on sdma[1]\n    }}\n}}"
        );
        Box::leak(text.into_boxed_str())
    };
    let time = |cases: Vec<&'static str>| {
        let base = kept("both", 1, KeptOut::None, 1).base;
        CaseKernel { base, cases }.load(1).unwrap().trip.float
    };
    let (short, long) = (time(vec![copies(1)]), time(vec![copies(9)]));
    assert!(long > short * 2.0);
    let mean = time(vec![copies(1), copies(9)]);
    assert!((mean * 2.0 / (short + long) - 1.0).abs() < 1e-9);
}

#[test]
fn wide_s32_offsets() {
    let src = "kernel wide_s32\ninput x fp32[8, 1]\noutput y s32[8]\nconst zero32 = teng.fp32(0.0)\ninclude \"ids.axk\"\ninclude \"int_math.axk\"\nsegment {\n    buffer xv fp32[8, 1]\n    buffer yv s32[8]\n    xv[:] = load x[:] on sdma[0]\n    to_s32_wide(yv, xv, 8)\n    y[:] = store yv[:] on sdma[1]\n}";
    let read = |n: &str| match n {
        "ids.axk" => Ok(IDS_AXK.to_string()),
        "int_math.axk" => Ok(INT_MATH_AXK.to_string()),
        _ => Err(n.to_string()),
    };
    let kernel = SimKernel::from_axmodel(&model(&flatten(src, &read, &[]).unwrap())).unwrap();
    let values = [
        0.0f32,
        65_535.0,
        8_454_143.0,
        8_454_144.0,
        8_519_679.0,
        16_777_215.0,
        16_777_216.0,
        ((1u32 << 31) - 65_536) as f32,
    ];
    let mut mem = Memory::new();
    let alloc = |m: &Memory, n| m.alloc(n, 4096, false).unwrap().0;
    let (in_a, out_a, off_a) = (alloc(&mem, 32), alloc(&mem, 32), alloc(&mem, 32));
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    mem.write(in_a, &raw).unwrap();
    let mut ptrs = [in_a, out_a].into_iter();
    let mut args = Vec::new();
    for r in kernel.inputs().iter().chain(kernel.outputs()) {
        let p = if r.name.ends_with("_offset") {
            off_a
        } else {
            ptrs.next().unwrap()
        };
        args.push(p);
    }
    Chip::default().run(&kernel, &args, &mut mem).unwrap();
    let mut out = [0u8; 32];
    mem.read(out_a, &mut out).unwrap();
    let got: Vec<i32> = out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| i32::from_le_bytes(b))
        .collect();
    assert_eq!(got, values.map(|v| v as i32));
}
