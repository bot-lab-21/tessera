//! Hyper-connection kernels against the reference.

use tessera_ax8860_axk::testutil::{Parity, bf16_pins, device};
use tessera_graph::{Act, DType, DimExpr, DimName::Rows, EntryKind, Graph, Port, Role, TensorType};
use tessera_interp::Tensor as Data;
use tessera_lower::{Pins, form::named, lower};
use tessera_npu_hyper as _;
use tessera_trace::{Linear, Model, Norm, Vector};

/// A block with `c` streams. `full` adds optional parts.
fn block([r, c, d]: [u64; 3], full: bool, dtype: DType) -> Graph {
    let m = Model::new(vec![]);
    let dims = |s: &[u64]| s.iter().map(|&n| n.into()).collect::<Vec<DimExpr>>();
    let (role, all, k) = (Role::Logits, c * d, 2 * c);
    let sizes = [&[r, c, d][..], &[r, c, c], &[k, all], &[2], &[k], &[d]];
    let ty = |s| TensorType::new(dims(s), dtype);
    let ports = sizes.map(|s| Port { role, ty: ty(s) });
    let [h, comb, w, scale, base, gain] = m.entry(EntryKind::Forward, ports);
    let (x, w) = (h.reshape(dims(&[r, all])), Linear::of(w));
    let part = |i: u64| scale.slice(0, i, 1u64).expand(0, c);
    let scales = part(0).concat(&part(1));
    let mut x = if full { x.rms(1e-6) } else { x }.matmul(&w);
    if full {
        x = x.mul(&scales).add_vector(&Vector::of(base));
    }
    let gates = x.slice(1, 0u64, c).act(Act::Sigmoid).shift(1e-3);
    let (mut y, mut streams) = (h.mix(1, &gates), h.clone());
    if full {
        y = y.rms_norm(&Norm::of(gain), 1e-5);
        streams = comb.matmul_rows(&h.permute(&[0, 2, 1]));
    }
    let post = x.slice(1, c, c).act(Act::Sigmoid).scale(2.0);
    let y = y.reshape(dims(&[r, 1, d])).expand(1, c);
    let next = streams.add(&y.mul(&post.reshape(dims(&[r, c, 1])).expand(2, d)));
    m.finish([(role, &next.mul(&next.act(Act::Sigmoid)).mean(1))])
}

/// Checks both row formats. `bad` values start the first inputs.
fn check(sizes: [u64; 3], full: bool, bad: &[f32]) {
    let g = block(sizes, full, DType::F32);
    let narrow = block(sizes, full, DType::Bf16);
    let rules = [
        "npu_hc_project",
        "npu_hc_mix",
        "npu_hc_update",
        "npu_hc_mix",
    ];
    let short = bf16_pins().outputs(named("bf16").unwrap());
    for (planned, pins, limit) in [(&g, Pins::default(), 5e-6), (&narrow, short, 1e-2)] {
        let mut p = Parity::new(&g, pins);
        p.planned = planned;
        p.device.knobs.parse("npu_hc_project:bf16_m=64").unwrap();
        let mut inputs = p.inputs(&[(Rows, 1)]);
        for (t, &bad) in inputs.iter_mut().zip(bad) {
            let mut x = t.floats().unwrap().to_vec();
            x[0] = bad;
            *t = Data::f32(t.shape.clone(), x);
        }
        assert!(p.step(&[(Rows, 1)], &inputs, &rules) < limit);
    }
}

#[test]
fn blocks_match() {
    for rows in [1, 2, 5, 33] {
        for (c, d, full) in [(4, 1040, true), (9, 130, false), (1, 21, false)] {
            check([rows, c, d], full, &[]);
        }
    }
    // One core has fewer equal blocks than the others.
    check([255, 4, 64], true, &[]);
    // A bad row does not change the other rows.
    check([5, 4, 64], true, &[f32::NAN, f32::INFINITY, -0.0]);
    let pins = Pins::default().outputs(named("f16").unwrap());
    assert!(lower(&block([2, 4, 64], true, DType::F32), 0, &[], &device(pins)).is_err());
}
