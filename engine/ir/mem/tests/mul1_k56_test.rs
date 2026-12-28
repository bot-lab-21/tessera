//! MUL1 at K5 and K6: forms and row decode.

use tessera_mem::trellis::{Codebook, form_for, row_bytes, rows};

const WIDTH: usize = 512;

/// Bytes from a seed.
fn noise(n: usize, seed: u32) -> Vec<u8> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        })
        .collect()
}

/// Scaled Walsh-Hadamard of one 128-value block.
fn fwht128(x: &mut [f32]) {
    let mut len = 1;
    while len < 128 {
        for i in (0..128).step_by(2 * len) {
            for j in i..i + len {
                let (a, b) = (x[j], x[j + len]);
                x[j] = a + b;
                x[j + len] = a - b;
            }
        }
        len *= 2;
    }
    let scale = 1.0 / 128f32.sqrt();
    for v in x {
        *v *= scale;
    }
}

/// Independent reference: the `start`/`window` bit reader, then H128.
fn reference(k: u32, codes: &[u8]) -> Vec<f32> {
    let k4 = (4 * k) as usize;
    let mut out = vec![0.0f32; WIDTH];
    for t in 0..WIDTH / 256 {
        let tile = &codes[t * 8 * k4..(t + 1) * 8 * k4];
        let word = |w: usize| {
            let w = w % (2 * k4);
            u32::from_le_bytes(tile[4 * w..4 * w + 4].try_into().unwrap())
        };
        for j in 0..256u32 {
            let start = (k * (j + 1) + 64 * k4 as u32 - 16) % (64 * k4 as u32);
            let (q, sh) = ((start >> 5) as usize, start & 31);
            let window = (((u64::from(word(q)) << 32) | u64::from(word(q + 1))) << sh) >> 32;
            let state = (window >> 16) as u32;
            out[t * 256 + j as usize] = Codebook::Mul1.weight_at(state, 0);
        }
    }
    for block in out.chunks_mut(128) {
        fwht128(block);
    }
    out
}

#[test]
fn k56_forms_rows() {
    assert!(form_for(5, Codebook::Mul1).is_some());
    assert!(form_for(6, Codebook::Mul1).is_some());
    assert_eq!(row_bytes(5, Codebook::Mul1, 8192), Some(32 * 160));
    assert_eq!(row_bytes(6, Codebook::Mul1, 8192), Some(32 * 192));

    let suh = vec![1.0f32; WIDTH];
    let svh = [1.0f32];
    for (k, seed) in [(5u32, 0x5eed_1234), (6u32, 0x5eed_5678)] {
        let codes = noise(row_bytes(k, Codebook::Mul1, WIDTH).unwrap(), seed);
        let got = rows(k, Codebook::Mul1, &codes, [&suh, &svh], |&v| v).unwrap();
        assert_eq!(got, reference(k, &codes), "K{k} row decode");
    }
}

#[test]
fn k56_not_k4() {
    let suh = vec![1.0f32; WIDTH];
    let svh = [1.0f32];
    let codes = noise(row_bytes(5, Codebook::Mul1, WIDTH).unwrap(), 0x0bad_f00d);
    let got = rows(5, Codebook::Mul1, &codes, [&suh, &svh], |&v| v).unwrap();
    let k4 = row_bytes(4, Codebook::Mul1, WIDTH).unwrap();
    let other = rows(4, Codebook::Mul1, &codes[..k4], [&suh, &svh], |&v| v).unwrap();
    assert_ne!(got, other);
}
