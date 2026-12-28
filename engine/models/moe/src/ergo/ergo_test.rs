//! Coded Ergo experts match their Hadamard-folded plain weights.

use super::{
    Config, program, program_rotated, stepper_host_embed, stepper_rotated,
    stepper_rotated_host_embed,
};
use std::collections::BTreeMap;
use tessera_interp::{Tensor, run};
use tessera_testkit::{Noise, cosine_f32, weights_with};
use tessera_trace::{PathSeg, Role};

fn fwht128(v: &mut [f32]) {
    let mut step = 1;
    while step < 128 {
        for base in (0..128).step_by(step * 2) {
            for i in 0..step {
                let (a, b) = (v[base + i], v[base + i + step]);
                (v[base + i], v[base + i + step]) = (a + b, a - b);
            }
        }
        step *= 2;
    }
    let scale = 128.0_f32.sqrt().recip();
    for x in v {
        *x *= scale;
    }
}

fn fold_set(w: &[f32], su: &[f32], sv: &[f32], signs: [Option<&[f32]>; 2], rot: bool) -> Vec<f32> {
    let mut out = Vec::with_capacity(w.len());
    for e in 0..su.len() / 128 {
        let mut m = w[e * 128 * 128..(e + 1) * 128 * 128].to_vec();
        let (a, b) = (&su[e * 128..(e + 1) * 128], &sv[e * 128..(e + 1) * 128]);
        for row in m.as_chunks_mut::<128>().0 {
            if rot {
                fwht128(row);
            }
            for i in 0..128 {
                row[i] *= a[i] * signs[0].map_or(1.0, |s| s[i]);
            }
        }
        for c in 0..128 {
            let mut col: [f32; 128] = std::array::from_fn(|r| m[r * 128 + c]);
            fwht128(&mut col);
            for r in 0..128 {
                m[r * 128 + c] = col[r] * b[r] * signs[1].map_or(1.0, |s| s[r]);
            }
        }
        out.extend_from_slice(&m);
    }
    out
}

#[test]
fn rotated_matches_plain() {
    let mut c = Config::ergo_small();
    (c.stack.hidden, c.stack.head_dim, c.stack.ffn) = (128, 32, 128);
    (c.dense_ffn, c.shared_ffn, c.experts) = (128, 128, 4);
    let (turned, plain) = (program_rotated(&c), program(&c));
    assert_eq!(stepper_rotated(&c).weights.len(), turned.weights.len());
    for (g, w) in [
        (stepper_host_embed(&c), &plain),
        (stepper_rotated_host_embed(&c), &turned),
    ] {
        assert!(
            g.entries
                .iter()
                .all(|e| e.inputs.iter().any(|p| p.role == Role::Ple))
        );
        assert_eq!(g.weights.len() + 1, w.weights.len());
    }
    let mut noise = Noise(7);
    let tensors = weights_with(&turned, &mut noise, |w| match PathSeg::dotted(&w.path) {
        p if p.ends_with("_su") || p.ends_with("_sv") => (1.0, 0.1),
        p if p.contains("signs_") => (0.0, 1.0),
        _ => (0.0, 0.2),
    });
    let sides: BTreeMap<_, _> = turned
        .weights
        .iter()
        .map(|w| PathSeg::dotted(&w.path))
        .zip(tensors)
        .collect();
    let f = |k: &str| sides[k].floats().unwrap();
    let mut folded = Vec::with_capacity(plain.weights.len());
    for w in &plain.weights {
        let p = PathSeg::dotted(&w.path);
        let spec = match p.rsplit_once('.') {
            Some((m, "up")) if m.starts_with("moe.") => Some((m, "up", "in", 0)),
            Some((m, "down")) if m.starts_with("moe.") => Some((m, "down", "out", 1)),
            _ => None,
        };
        let t = match spec {
            Some((m, k, s, i)) => {
                let mut signs = [None, None];
                signs[i] = Some(f(&format!("{m}.signs_{s}")));
                let su = f(&format!("{m}.{k}_su"));
                let sv = f(&format!("{m}.{k}_sv"));
                Tensor::f32(vec![4, 128, 128], fold_set(f(&p), su, sv, signs, true))
            }
            None => sides[&p].clone(),
        };
        folded.push(t);
    }
    let tw: Vec<_> = turned
        .weights
        .iter()
        .map(|w| sides[&PathSeg::dotted(&w.path)].clone())
        .collect();
    let inputs = [
        Tensor::u32(vec![1, 6], vec![3, 9, 27, 1, 14, 60]),
        Tensor::u32(vec![1, 6], (0..6).collect()),
    ];
    let a = run(&turned, &tw, 0, &inputs).unwrap();
    let b = run(&plain, &folded, 0, &inputs).unwrap();
    let cos = cosine_f32(a[0].floats().unwrap(), b[0].floats().unwrap());
    assert!(cos > 0.99999, "rotated Ergo differs from plain: cos {cos}");
}

#[test]
fn rowdown_matches_plain() {
    let mut c = Config::ergo_small();
    (c.stack.hidden, c.stack.head_dim, c.stack.ffn) = (128, 32, 128);
    (c.dense_ffn, c.shared_ffn, c.experts) = (128, 128, 4);
    c.row_layers = vec![false, false, true, true];
    let (rowdown, plain) = (program_rotated(&c), program(&c));
    let mut noise = Noise(7);
    let tensors = weights_with(&rowdown, &mut noise, |w| match PathSeg::dotted(&w.path) {
        p if p.ends_with("_su") || p.ends_with("_sv") => (1.0, 0.1),
        p if p.contains("signs_") => (0.0, 1.0),
        _ => (0.0, 0.2),
    });
    let tw = tensors.clone();
    let sides: BTreeMap<_, _> = rowdown
        .weights
        .iter()
        .map(|w| PathSeg::dotted(&w.path))
        .zip(tensors)
        .collect();
    let f = |k: &str| sides[k].floats().unwrap();
    let fold = |rows: [bool; 3]| {
        let mut folded = Vec::with_capacity(plain.weights.len());
        for w in &plain.weights {
            let p = PathSeg::dotted(&w.path);
            let spec = match p.rsplit_once('.') {
                Some((m, "up")) if m.starts_with("moe.") => Some((m, "up", "in", 0)),
                Some((m, "down")) if m.starts_with("moe.") => Some((m, "down", "out", 1)),
                _ => None,
            };
            let t = match spec {
                Some((m, k, s, i)) => {
                    let rot = k == "up" || !rows[m[4..].parse::<usize>().unwrap()];
                    let mut signs = [None, None];
                    signs[i] = Some(f(&format!("{m}.signs_{s}")));
                    let su = f(&format!("{m}.{k}_su"));
                    let sv = f(&format!("{m}.{k}_sv"));
                    Tensor::f32(vec![4, 128, 128], fold_set(f(&p), su, sv, signs, rot))
                }
                None => sides[&p].clone(),
            };
            folded.push(t);
        }
        folded
    };
    let inputs = [
        Tensor::u32(vec![1, 6], vec![3, 9, 27, 1, 14, 60]),
        Tensor::u32(vec![1, 6], (0..6).collect()),
    ];
    let a = run(&rowdown, &tw, 0, &inputs).unwrap();
    let b = run(&plain, &fold([false, true, true]), 0, &inputs).unwrap();
    let cos = cosine_f32(a[0].floats().unwrap(), b[0].floats().unwrap());
    assert!(cos > 0.99999, "row-down Ergo differs from plain: cos {cos}");
    for wrong in [[false; 3], [true; 3], [true, true, false]] {
        let control = run(&plain, &fold(wrong), 0, &inputs).unwrap();
        let neg = cosine_f32(a[0].floats().unwrap(), control[0].floats().unwrap());
        assert!(neg < 0.999, "{wrong:?} does not separate: cos {neg}");
    }
}
