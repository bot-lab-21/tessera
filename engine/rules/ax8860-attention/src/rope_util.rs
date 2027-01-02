//! Shared RoPE tables.

/// Active cores in `1..=4` and launch core count.
pub(crate) fn core_split(rows: usize, core_rows: usize, max_cores: usize) -> (usize, usize) {
    let active = if rows >= core_rows {
        rows.min(max_cores).clamp(1, 4)
    } else {
        1
    };
    let n_cores = if active > 1 { 4 } else { 1 };
    (active, n_cores)
}

/// Checks if byte offsets fit exact fp32 integers.
pub(crate) fn exact_offset(rows: usize, stride: usize) -> bool {
    let Some(bytes) = rows.checked_mul(stride) else {
        return false;
    };
    let odd = stride >> stride.trailing_zeros();
    bytes <= i32::MAX as usize && rows.saturating_mul(odd) < (1 << 23)
}

/// Shared `.axk` RoPE trig and swap helpers (`include "rope_common.axk"`).
pub(crate) const ROPE_COMMON_AXK: &str = include_str!("rope_common.axk");

/// Base-256 RoPE turn constants for adjacent or halves pairs.
pub(crate) fn turn_words(
    rope: usize,
    pad: usize,
    turned: usize,
    theta: f32,
    halves: bool,
) -> Vec<i32> {
    if rope == 0 {
        return vec![0; 8];
    }
    let half = rope / 2;
    let mut words = vec![0i32; 6 * pad];
    for p in 0..half.min(turned) {
        let freq = f64::from(1.0f32 / theta.powf((2 * p) as f32 / rope as f32));
        let half_turn = freq / std::f64::consts::TAU;
        let (c0, c1) = if halves {
            (p, p + half)
        } else {
            (2 * p, 2 * p + 1)
        };
        for d in 0..3 {
            let scaled = half_turn * f64::from(1u32 << (8 * d));
            let hi = (scaled.fract() as f32) as f64;
            let lo = (scaled.fract() - hi) as f32;
            let (b_hi, b_lo) = ((hi as f32).to_bits() as i32, lo.to_bits() as i32);
            words[d * pad + c0] = b_hi;
            words[d * pad + c1] = b_hi;
            words[(3 + d) * pad + c0] = b_lo;
            words[(3 + d) * pad + c1] = b_lo;
        }
    }
    words
}

/// Packs a 128-row bf16 swap matrix for RoPE pairs.
pub(crate) fn swap_words(rope: usize, pad: usize, halves: bool) -> Vec<i32> {
    if rope == 0 {
        return vec![0; 8];
    }
    let half = rope / 2;
    let mut bf16s = vec![0u16; 128 * pad];
    let pos_one = (1.0f32.to_bits() >> 16) as u16;
    let neg_one = ((-1.0f32).to_bits() >> 16) as u16;
    for p in 0..half {
        let (c0, c1) = if halves {
            (p, p + half)
        } else {
            (2 * p, 2 * p + 1)
        };
        bf16s[c0 * pad + c1] = neg_one;
        bf16s[c1 * pad + c0] = pos_one;
    }
    pack_bf16_words(&bf16s)
}

/// Packs a 128-row bf16 matrix that duplicates each column twice.
pub(crate) fn dup_words(half: usize) -> Vec<i32> {
    let mut bf16s = vec![0u16; 128 * half];
    let one = (1.0f32.to_bits() >> 16) as u16;
    for p in 0..half {
        bf16s[(2 * p) * half + p] = one;
        bf16s[(2 * p + 1) * half + p] = one;
    }
    pack_bf16_words(&bf16s)
}

fn pack_bf16_words(bf16s: &[u16]) -> Vec<i32> {
    let mut words = Vec::with_capacity(bf16s.len() / 2);
    for &[a, b] in bf16s.as_chunks::<2>().0 {
        words.push((u32::from(a) | (u32::from(b) << 16)) as i32);
    }
    words
}
