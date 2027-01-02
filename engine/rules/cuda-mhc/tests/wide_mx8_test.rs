//! Lowering and CUDA parity for fused wide-residual MXFP8 prep.

use tessera_cuda_linear as _;
use tessera_cuda_mhc as _;
use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{Act, DType, Dim, DimExpr, DimName, Graph, Op, PathSeg, TensorType};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::module::bare_bounds;
use tessera_lower::{Backend, Compute, Device, Pins, lower};
use tessera_rule_cases::testing::{
    cuda::{assert_close, cuda_gb10, cuda_settings, step_text, with_knobs},
    linear::rand_tensor,
    live::exec,
    logits, names,
    picked::act_in,
    to_f32,
};
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Linear, Model, Norm, Role, Tensor as TrTensor};

const STREAMS: DimName = DimName::named("Streams");

fn wide_mx8_graph(rows: u64, dim: u64, n: u64, mode: u8) -> Graph {
    let dims = [(Rows, rows), (STREAMS, 3), (Hidden, dim)];
    let m = Model::new(dims.map(|(k, v)| Dim::fixed(k, v)).into());
    let ty = |s: Vec<DimExpr>| TensorType::new(s, DType::F32);
    let wf = |nm: &str, t| m.weight(&[PathSeg::Field(nm.into())], t);
    let [ra, rb, wl, rl] = ["ra", "rb", "wl", "rl"].map(|s| wf(s, ty(vec![STREAMS.into()])));
    let [ga, gb] = ["ga", "gb"].map(|s| Norm::of(wf(s, ty(vec![Hidden.into()]))));
    let w = Linear::of(wf("w", ty(vec![n.into(), Hidden.into()])));
    let rd = |st: &TrTensor, lg: &TrTensor| {
        let g = lg
            .act(Act::Sigmoid)
            .reshape(vec![1u64.into(), STREAMS.into()]);
        st.mix(1, &g.expand(0, Rows))
    };
    let bc = |x: TrTensor| {
        let sh = vec![1u64.into(), STREAMS.into(), 1u64.into()];
        x.reshape(sh).expand(0, Rows).expand(2, Hidden)
    };
    let p_s = logits(ty(vec![Rows.into(), STREAMS.into(), Hidden.into()]));
    let p_u = logits(ty(vec![Rows.into(), Hidden.into()]));
    let mut g = if mode == 0 {
        let [s] = m.entry(EntryKind::Forward, [p_s]);
        let y = rd(&s.scale(1.0), &ra).rms_norm(&ga, 1e-5).matmul(&w);
        m.finish([(Role::Logits, &y)])
    } else {
        let [s, u] = m.entry(EntryKind::Forward, [p_s, p_u]);
        let gw = bc(wl.act(Act::Sigmoid).scale(2.0));
        let gr = bc(rl.scale(-1.0).act(Act::Sigmoid).scale(-0.1).shift(1.0));
        let sh_u = vec![Rows.into(), 1u64.into(), Hidden.into()];
        let next = s
            .scale(1.0)
            .mul(&gr)
            .add(&u.scale(1.0).reshape(sh_u).expand(1, STREAMS).mul(&gw));
        let na = rd(&next, &ra).rms_norm(&ga, 1e-5);
        if mode == 1 {
            let y = na.matmul(&w);
            m.finish([(Role::Logits, &y), (Role::Taps, &next.scale(1.0))])
        } else if mode == 3 {
            let w2 = Linear::of(wf("w2", ty(vec![n.into(), Hidden.into()])));
            let sh = vec![Rows.into(), 1u64.into(), n.into()];
            let (m0, m1) = (na.matmul(&w), na.matmul(&w2));
            let (y0, y1) = (m0.reshape(sh.clone()), m1.reshape(sh));
            m.finish([
                (Role::Logits, &y0),
                (Role::Taps, &y1),
                (Role::Taps, &next.scale(1.0)),
            ])
        } else {
            let y = rd(&next, &rb).rms_norm(&gb, 2e-5).matmul(&w);
            m.finish([
                (Role::Logits, &y),
                (Role::Taps, &na),
                (Role::Taps, &next.scale(1.0)),
            ])
        }
    };
    g.entries[0]
        .inputs
        .iter_mut()
        .for_each(|i| i.ty.dtype = DType::Bf16);
    g.nodes
        .iter_mut()
        .filter(|n| matches!(n.op, Op::Input { .. }))
        .for_each(|n| n.ty.dtype = DType::Bf16);
    g
}

#[test]
fn wide_mx8_parity() {
    assert_eq!(
        bare_bounds(include_str!("../src/wide_mx8.cu"), Backend::Cuda),
        0
    );
    let mx8 = named("mxfp8p").unwrap();
    let live = cuda_settings().filter(|s| Device::guess(s).platform.mxfp8_tile().is_some());
    let mut rng = Noise(0x77A8);
    let cases = [
        (0u8, 256u64, "cuda_wide_read_norm_mx8", "cuda_mm_mxfp8_128"),
        (1, 256, "cuda_wide_wr_norm_mx8", "cuda_mm_mxfp8_128"),
        (2, 3072, "cuda_wide_wr2_norm_mx8", "cuda_mm_mxfp8_128"),
        (3, 256, "cuda_wide_wr_norm_mx8", "cuda_mm_mxfp8_128_multi"),
        (0, 8192, "cuda_wide_read_norm_mx8", "cuda_mm_mxfp8_128"),
        (2, 8448, "cuda_wide_wr2_norm_mx8", "cuda_mm_mxfp8_128"),
    ];
    for (mode, dim, want, favor) in cases {
        let (m, n, d) = (513usize, 2048usize, dim as usize);
        let g = wide_mx8_graph(m as u64, dim, n as u64, mode);
        let mut pins = Pins::all(BF16_FORM).pin("w", mx8);
        if mode == 3 {
            pins = pins.pin("w2", mx8);
        }
        (pins.activations, pins.outputs) = (BF16_FORM, BF16_FORM);
        let d_on = Device::default()
            .on(cuda_gb10("sm_121"))
            .pinned(pins)
            .favoring(favor)
            .with_compute(Compute::Bf16);
        let d_off = with_knobs(d_on.clone(), "wide_mx8", &["enabled=0"]);
        let p_on = lower(&g, 0, &[], &d_on).unwrap();
        let p_off = lower(&g, 0, &[], &d_off).unwrap();
        let (ns_on, ns_off) = (names(&p_on), names(&p_off));
        assert!(
            ns_on.contains(&want) && !ns_on.contains(&"cuda_mm_mxfp8_prep"),
            "m{mode}: {ns_on:?}"
        );
        assert!(
            !ns_off.contains(&want) && ns_off.contains(&"cuda_mm_mxfp8_prep"),
            "m{mode}: {ns_off:?}"
        );
        assert!(
            mode != 3 || ns_on.contains(&"cuda_mm_mxfp8_128_multi"),
            "m3: {ns_on:?}"
        );
        let st = p_on.steps.iter().find(|s| s.kernel.name() == want).unwrap();
        let want_slots = usize::from(dim <= 6144);
        assert!(
            step_text(st).contains(&format!("#define WMX_SLOTS {want_slots}\n")),
            "m{mode} d={dim} expected WMX_SLOTS={want_slots}"
        );
        let Some(s) = &live else { continue };
        let mut ws: Vec<_> = [(3, 0.8), (3, 0.8), (3, 0.8), (3, 0.8), (d, 0.5), (d, 0.5)]
            .map(|(l, sc)| rng.scaled(&[l], false, sc))
            .into();
        ws.extend(
            (0..1 + usize::from(mode == 3)).map(|_| rand_tensor(&mut rng, vec![n, d], 0.125, mx8)),
        );
        let mut draw =
            |sh: Vec<usize>, k| act_in(sh, &(0..k).map(|_| rng.draw()).collect::<Vec<_>>(), true);
        let mut ins = vec![draw(vec![m, 3, d], m * 3 * d)];
        if mode != 0 {
            ins.push(draw(vec![m, d], m * d));
        }
        let (got, base) = (exec(p_on, &ws, &ins, s), exec(p_off, &ws, &ins, s));
        for (i, (a, b)) in got.iter().zip(&base).enumerate() {
            assert_close(
                &to_f32(b),
                &to_f32(a),
                0.9999,
                2e-2,
                &format!("wmx_m{mode}_{i}"),
            );
        }
    }
}
