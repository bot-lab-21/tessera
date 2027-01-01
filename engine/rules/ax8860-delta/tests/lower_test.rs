//! Simulator parity and refusal tests for conv, delta, and ssm.

use tessera_ax8860_axk::testutil::{Board, Parity, bf16_pins, check_ragged_kept as check, device};
use tessera_ax8860_delta as _;
use tessera_graph::{Dim, DimName::Context, DimName::Rows, DimName::Seqs};
use tessera_interp::Tensor;
use tessera_lower::{Pins, Plan, form, lower};
use tessera_testkit::graphs::*;

#[test]
fn conv_rules() {
    for (width, dynamic, dilation, weight, pins, tol) in [
        (24, false, 1, true, Pins::default(), 1e-4),
        (32, true, 2, false, bf16_pins(), 0.02),
    ] {
        let s = ConvRows {
            max_rows: 8,
            width,
            taps: 3,
            dilation,
            dynamic,
            weight,
            post: ConvPost::Plain,
        };
        let (g, port) = (conv_rows(&s), 1 + usize::from(!weight));
        check(&g, port, "ax8860_conv", pins, tol, !dynamic);
    }
}

#[test]
fn delta_ragged_rules() {
    for (decay, heads, kv_heads, pins, tol, peek) in [
        (Decay::Scalar, 2, 1, Pins::default(), 1e-4, true),
        (Decay::Vector, 4, 2, bf16_pins(), 0.03, false),
    ] {
        let s = DeltaRule {
            seqs: 4,
            context: 8,
            max_rows: Some(8),
            heads,
            kv_heads,
            dk: 16,
            dv: 20,
            decay,
            taps: 0,
        };
        check(&delta_rule(&s), 5, "ax8860_delta", pins, tol, peek);
    }
    let gh = delta_hh(4, [2, 1, 16, 20], 2, false);
    check(&gh, 5, "ax8860_delta", bf16_pins(), 0.03, false);
    let gt = delta_hh(4, [2, 1, 16, 20], 2, true);
    assert!(lower(&gt, 0, &[(Rows, 2)], &device(Pins::default())).is_err());
}

#[test]
fn delta_forward_rules() {
    let lead = [Dim::fixed(Seqs, 1), Dim::bounded(Context, 32)];
    let gf = delta(&lead, [4, 2, 128]);
    let mut pf = Parity::new(&gf, bf16_pins());
    for n in [16u64, 4] {
        let mut ins = pf.inputs(&[(Context, n)]);
        for (i, f) in [(1, 0.1f32), (3, -0.2), (4, 0.2)] {
            let v = ins[i].floats().unwrap().iter().map(|x| x.abs() * f);
            ins[i] = Tensor::f32(ins[i].shape.clone(), v.collect());
        }
        assert!(pf.step(&[(Context, n)], &ins, &["ax8860_conv", "ax8860_delta"]) < 0.03);
    }
    let f16 = device(Pins::all(form::named("f16").unwrap()));
    assert!(lower(&gf, 0, &[(Context, 4)], &f16).is_err());
}

#[test]
fn ssm_rules() {
    let mk = |max_rows, context, heads, state_dim| {
        let s = SsmScan {
            seqs: 4,
            context,
            max_rows,
            heads,
            groups: 2,
            state_dim,
            head_dim: 20,
        };
        ssm_scan(&s)
    };
    let (rag, d) = (mk(Some(8), 0, 4, 12), device(Pins::default()));
    check(&rag, 5, "ax8860_ssm", Pins::default(), 1e-4, true);
    check(&rag, 5, "ax8860_ssm", bf16_pins(), 0.03, false);
    let u = |s: &[u32]| Tensor::u32(vec![s.len()], s.to_vec());
    let mut dec = Parity::new(&rag, bf16_pins());
    let mut ins = dec.inputs(&[(Seqs, 4), (Rows, 1)]);
    for ps in [0u32, 1] {
        (ins[5], ins[6]) = (u(&[0]), u(&[ps]));
        assert!(dec.step(&[(Seqs, 4), (Rows, 1)], &ins, &["ax8860_ssm"]) < 0.03);
    }
    let pl = |r| lower(&rag, 0, &[(Seqs, 4), (Rows, r)], &d).unwrap();
    let (p1, p2, p4) = (pl(1), pl(2), pl(4));
    let iso = |poison: f32| {
        let (mut bd, mut par) = (Board::default(), Parity::new(&rag, Pins::default()));
        let mut go = |p: &Plan, sl: &[u32], ps: &[u32], bad: usize| {
            let mut v = par.inputs(&[(Seqs, 4), (Rows, sl.len() as u64)]);
            if bad < sl.len() {
                let mut x = v[0].floats().unwrap().to_vec();
                let w = x.len() / sl.len();
                x[bad * w..(bad + 1) * w].fill(poison);
                v[0] = Tensor::f32(v[0].shape.clone(), x);
            }
            (v[5], v[6]) = (u(sl), u(ps));
            p.outputs[0].slot.form.unpack_all(&bd.run(p, &[], &v)[0])
        };
        let _ = go(&p2, &[0, 0], &[0, 1], 9);
        let (o2, mut o1) = (go(&p2, &[1, u32::MAX], &[0, 0], 1), go(&p1, &[0], &[2], 9));
        let o4 = go(&p4, &[0, 1, 0, 0], &[0, 0, 1, 1], 1);
        let w = o4.len() / 4;
        assert!(o2[o2.len() / 2..].iter().all(|&v| v == 0.0) && o4[2 * w..3 * w] == o4[3 * w..]);
        o1.extend([&o4[2 * w..3 * w], &go(&p2, &[1, 0], &[0, 3], 9)].concat());
        assert!(o1.iter().all(|v| v.is_finite()));
        o1.into_iter().map(f32::to_bits).collect::<Vec<_>>()
    };
    let clean = iso(0.25);
    assert_eq!((iso(f32::INFINITY), iso(f32::NAN)), (clean.clone(), clean));
    let fwd = mk(None, 128, 8, 16);
    for (pins, ctx, tol) in [(Pins::default(), 13u64, 1e-4), (bf16_pins(), 16, 0.03)] {
        let mut pf = Parity::new(&fwd, pins);
        let mut fi = pf.inputs(&[(Seqs, 2), (Context, ctx)]);
        let decs = fi[3].floats().unwrap().iter().map(|v| -v.abs() * 0.3);
        fi[3] = Tensor::f32(fi[3].shape.clone(), decs.collect());
        assert!(pf.step(&[(Seqs, 2), (Context, ctx)], &fi, &["ax8860_ssm"]) < tol);
    }
    let f16 = Pins::default().outputs(form::named("f16").unwrap());
    assert!(lower(&fwd, 0, &[(Seqs, 1), (Context, 128)], &device(bf16_pins())).is_ok());
    assert!(lower(&fwd, 0, &[(Seqs, 1), (Context, 4)], &device(f16)).is_err());
}
