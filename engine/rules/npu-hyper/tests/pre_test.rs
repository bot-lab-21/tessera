//! Fused hyper-connection pre-block kernel parity tests.

use tessera_ax8860_axk::testutil::{Parity, bf16_pins};
use tessera_ax8860_rows as _;
use tessera_graph::{
    Act, DType, DimExpr, DimName::Rows, EntryKind, Graph, PathSeg, Port, Role, TensorType,
};
use tessera_lower::{Pins, form::named, lower};
use tessera_npu_hyper as _;
use tessera_trace::{Linear, Model, Norm, Tensor, Vector};

// [rows, c, d, iters, flags, mode]
type Spec = [u64; 6];

fn sink_step(x: &Tensor, c: u64, eps: f32, padded: bool) -> Tensor {
    let last = x.ty().rank() as u32 - 1;
    if !padded {
        return x.unit_sum();
    }
    let pad = x.slice(last, 0u64, 1u64).scale(0.0).shift(eps);
    x.concat(&pad).unit_sum().slice(last, 0u64, c)
}

fn pre_graph([r, c, d, iters, flags, mode]: Spec, cast_act: bool) -> Graph {
    let (padded, rms, sb, norm) = (
        flags & 1 != 0,
        flags & 2 != 0,
        flags & 4 != 0,
        flags & 8 != 0,
    );
    let (upd, umix, emit_h) = (flags & 16 != 0, flags & 32 != 0, flags & 64 != 0);
    let m = Model::new(vec![]);
    let dims = |s: &[u64]| s.iter().map(|&n| n.into()).collect::<Vec<DimExpr>>();
    let (role, all, k) = (Role::Logits, c * d, 2 * c + c * c);
    let ty = |s: &[u64]| TensorType::new(dims(s), DType::F32);
    let (h, prev) = if upd {
        let [h_prev, prev, y_in, cb_in] = m.entry(
            EntryKind::Forward,
            [&[r, c, d][..], &[r, k], &[r, d], &[r, c, c]].map(|s| Port { role, ty: ty(s) }),
        );
        let base = if umix {
            cb_in.matmul_rows(&h_prev.permute(&[0, 2, 1]))
        } else {
            h_prev
        };
        let post_p = prev.slice(1, c, c).act(Act::Sigmoid).scale(2.0);
        let y_e = y_in.reshape(dims(&[r, 1, d])).expand(1, c);
        let p_e = post_p.reshape(dims(&[r, c, 1])).expand(2, d);
        (base.add(&y_e.mul(&p_e)), prev)
    } else {
        let [h_in, prev] = m.entry(
            EntryKind::Forward,
            [&[r, c, d][..], &[r, k]].map(|s| Port { role, ty: ty(s) }),
        );
        (if cast_act { h_in.shift(0.0) } else { h_in }, prev)
    };
    let wt = |name: &str, s: &[u64]| m.weight(&[PathSeg::Field(name.into())], ty(s));
    let (w, sc, base, gain) = (
        wt("w", &[k, all]),
        wt("sc", &[3]),
        wt("b", &[k]),
        wt("g", &[d]),
    );
    let flat = h.reshape(dims(&[r, all]));
    let mut proj = if rms { flat.rms(1e-6) } else { flat }.matmul(&Linear::of(w));
    if sb {
        let part = |i: u64, len: u64| sc.slice(0, i, 1u64).expand(0, len);
        let scales = part(0, c).concat(&part(1, c)).concat(&part(2, c * c));
        proj = proj.mul(&scales).add_vector(&Vector::of(base));
    }
    let mk_mix = |src: &Tensor| {
        let g = src.slice(1, 0u64, c).act(Act::Sigmoid).shift(1e-4);
        let y = h.mix(1, &g);
        if norm {
            y.rms_norm(&Norm::of(gain.clone()), 1e-5)
        } else {
            y
        }
    };
    let mut mix_out = (mode == 0).then(|| mk_mix(&prev));
    let pre = proj.slice(1, 0u64, c).act(Act::Sigmoid).shift(1e-4);
    let post = proj.slice(1, c, c).act(Act::Sigmoid).scale(2.0);
    let eps = 1e-4;
    let mut comb = proj
        .slice(1, 2 * c, c * c)
        .reshape(dims(&[r, c, c]))
        .softmax()
        .shift(eps);
    comb = sink_step(&comb.permute(&[0, 2, 1]), c, eps, padded);
    for _ in 1..iters {
        comb = sink_step(&comb.permute(&[0, 2, 1]), c, eps, padded);
        comb = sink_step(&comb.permute(&[0, 2, 1]), c, eps, padded);
    }
    if mode == 1 {
        mix_out = Some(mk_mix(&prev));
    } else if mode == 2 {
        let y = h.mix(1, &pre);
        mix_out = Some(if norm {
            y.rms_norm(&Norm::of(gain), 1e-5)
        } else {
            y
        });
    }
    match (mode, mix_out.as_ref(), upd && emit_h) {
        (0 | 1, Some(y), true) => m.finish([
            (role, &comb),
            (role, y),
            (role, &proj),
            (role, &pre),
            (role, &post),
            (role, &h),
        ]),
        (0 | 1, Some(y), false) => m.finish([
            (role, &comb),
            (role, y),
            (role, &proj),
            (role, &pre),
            (role, &post),
        ]),
        (2, Some(y), true) => m.finish([
            (role, &comb),
            (role, y),
            (role, &proj),
            (role, &post),
            (role, &h),
        ]),
        (2, Some(y), false) => m.finish([(role, &comb), (role, y), (role, &proj), (role, &post)]),
        (_, _, true) => m.finish([
            (role, &comb),
            (role, &proj),
            (role, &pre),
            (role, &post),
            (role, &h),
        ]),
        _ => m.finish([(role, &comb), (role, &proj), (role, &pre), (role, &post)]),
    }
}

fn verify(spec: Spec, bf16: bool, knobs: &[&str]) {
    let g = pre_graph(spec, bf16);
    let pins = if bf16 {
        bf16_pins().outputs(named("bf16").unwrap())
    } else {
        Pins::default()
    };
    let mut p = Parity::new(&g, pins);
    p.device.knobs.parse("npu_hc_project:bf16_m=1024").unwrap();
    for &k in knobs {
        p.device.knobs.parse(k).unwrap();
    }
    let inputs = p.inputs(&[(Rows, 1)]);
    let upd = spec[4] & 16 != 0;
    let f32_no_emit = upd && !bf16 && (spec[4] & 64 == 0) && spec[5] != 3;
    let rules: &[&str] = if f32_no_emit {
        &["npu_hc_update", "npu_hc_pre"]
    } else if bf16 && !upd {
        &["ax8860_map", "npu_hc_pre"]
    } else {
        &["npu_hc_pre"]
    };
    let err = p.step(&[(Rows, 1)], &inputs, rules);
    assert!(
        err < if bf16 { 3e-2 } else { 5e-5 },
        "spec={spec:?} bf16={bf16} err={err}"
    );
}

#[test]
fn pre_decode_bf16() {
    verify([4, 4, 64, 20, 15 | 16 | 32 | 64, 0], true, &[]);
    for rows in [1, 5, 16] {
        verify([rows, 4, 64, 4, 15, 0], true, &[]);
        verify([rows, 4, 64, 4, 15 | 16 | 32 | 64, 0], true, &[]);
    }
}

#[test]
fn pre_decode_fp32() {
    for rows in [1, 5] {
        verify([rows, 4, 64, 4, 15, 0], false, &[]);
        verify([rows, 4, 64, 4, 15 | 16 | 32 | 64, 0], false, &[]);
    }
    // Non-multiple tile_n and acc_n across streams in k-split fp32.
    let tile_knobs = ["npu_hc_pre:tile_n=96", "npu_hc_pre:acc_n=64"];
    verify([4, 4, 192, 2, 15 | 16 | 32 | 64, 0], false, &tile_knobs);
    verify([4, 4, 184, 2, 7, 0], false, &tile_knobs);
}

#[test]
fn pre_shapes_and_knobs() {
    for (spec, also_fp32) in [
        ([4, 4, 64, 4, 15, 1], false),
        ([4, 4, 64, 4, 15 | 16 | 64, 2], true),
        ([4, 4, 64, 4, 15 | 16 | 32, 0], false),
        ([4, 4, 64, 4, 7 | 16 | 32, 0], false),
        ([4, 4, 64, 2, 0, 3], true),
        ([4, 2, 64, 2, 15 | 16 | 32 | 64, 0], false),
        ([4, 3, 64, 2, 7 | 16 | 32, 0], true),
        ([4, 6, 32, 2, 14, 2], false),
        ([4, 4, 20, 2, 5, 1], true),
    ] {
        verify(spec, true, &[]);
        if also_fp32 {
            verify(spec, false, &[]);
        }
    }
    for (rows, c, d, flags, knob, want_pre, want_upd) in [
        (
            4,
            4,
            64,
            15,
            Some("npu_hc_pre:enable=0"),
            Some(false),
            false,
        ),
        (
            16,
            4,
            64,
            15 | 16 | 32 | 64,
            Some("npu_hc_pre:core_rows=2"),
            Some(false),
            true,
        ),
        (
            4,
            4,
            64,
            15 | 16 | 32 | 64,
            Some("npu_hc_pre:update_enable=0"),
            Some(true),
            true,
        ),
        (64, 4, 16384, 15 | 16 | 32, None, None, true),
        (64, 8, 8192, 15 | 16 | 32, None, None, true),
    ] {
        let g = pre_graph([rows, c, d, 2, flags, 0], true);
        let mut dev =
            tessera_ax8860_axk::testutil::device(bf16_pins().outputs(named("bf16").unwrap()));
        if let Some(k) = knob {
            dev.knobs.parse(k).unwrap();
        }
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        let has_pre = plan.steps.iter().any(|s| s.kernel.name() == "npu_hc_pre");
        let has_upd = plan
            .steps
            .iter()
            .any(|s| s.kernel.name() == "npu_hc_update");
        assert_eq!(has_upd, want_upd, "knob={knob:?} rows={rows} c={c} d={d}");
        if let Some(wp) = want_pre {
            assert_eq!(has_pre, wp, "knob={knob:?}");
        }
    }
}
