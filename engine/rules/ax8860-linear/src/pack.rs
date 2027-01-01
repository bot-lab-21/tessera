//! Weight packing for AX8860P W4A8 and Code2 kernels.

use npu_tinyc::compile::CodeTable;

/// Packed `W4A8` weight tensor `[outputs, inputs / 2]` and scale.
#[derive(Clone, Debug)]
pub struct PackedW4 {
    pub bytes: Vec<u8>,
    pub scale: f32,
    pub rows: usize,
    pub cols: usize,
}

fn check_matrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    align: usize,
    label: &str,
) -> Result<usize, String> {
    if !cols.is_multiple_of(align) {
        return Err(format!("{label} cols {cols} must be divisible by {align}"));
    }
    let expect = rows
        .checked_mul(cols)
        .ok_or_else(|| format!("{label} matrix size overflow"))?;
    if weights.len() != expect {
        return Err(format!(
            "{label} weight length mismatch: got {}, expected {expect}",
            weights.len()
        ));
    }
    Ok(expect)
}

/// Quantize `f32` matrix `[rows, cols]` into signed 4-bit nibbles.
pub fn pack_w4_s4(weights: &[f32], rows: usize, cols: usize) -> Result<PackedW4, String> {
    let expect = check_matrix(weights, rows, cols, 2, "W4A8")?;
    let mut amax = 0.0f32;
    for &w in weights {
        if !w.is_finite() {
            return Err("non-finite weight in W4A8 matrix".to_string());
        }
        amax = amax.max(w.abs());
    }
    let scale = if amax > 0.0 { amax / 7.0 } else { 1.0 };
    let inv = 1.0 / scale;
    let mut bytes = vec![0u8; expect / 2];
    for idx in 0..expect {
        let q = (weights[idx] * inv).round().clamp(-8.0, 7.0) as i8;
        let nib = (q as u8) & 0x0f;
        if idx.is_multiple_of(2) {
            bytes[idx / 2] |= nib;
        } else {
            bytes[idx / 2] |= nib << 4;
        }
    }
    Ok(PackedW4 {
        bytes,
        scale,
        rows,
        cols,
    })
}

/// Unpack signed 4-bit nibbles back to `f32`.
pub fn unpack_w4_s4(packed: &PackedW4) -> Vec<f32> {
    let total = packed.rows * packed.cols;
    let mut out = Vec::with_capacity(total);
    for idx in 0..total {
        let byte = packed.bytes[idx / 2];
        let raw = if idx.is_multiple_of(2) {
            byte & 0x0f
        } else {
            byte >> 4
        };
        let signed = if (raw & 0x08) != 0 {
            (raw | 0xf0) as i8
        } else {
            raw as i8
        };
        out.push(f32::from(signed) * packed.scale);
    }
    out
}

/// Build a 256-entry `CodeTable` for 2-bit codes.
fn build_code2_table(levels: [i8; 4]) -> CodeTable {
    let mut table = [0u16; 256];
    for (byte, slot) in table.iter_mut().enumerate() {
        let mut word = 0u16;
        for lane in 0..4 {
            let idx = (byte >> (2 * lane)) & 0x03;
            let nib = (levels[idx] as u8) & 0x0f;
            word |= u16::from(nib) << (4 * lane);
        }
        *slot = word;
    }
    CodeTable(table)
}

/// Pack `f32` weights into 2-bit code bytes.
pub fn pack_code2(
    weights: &[f32],
    rows: usize,
    cols: usize,
    levels: [i8; 4],
) -> Result<(Vec<u8>, CodeTable, f32), String> {
    let expect = check_matrix(weights, rows, cols, 4, "Code2")?;
    let mut amax = 0.0f32;
    for &w in weights {
        amax = amax.max(w.abs());
    }
    let max_lv = levels.iter().map(|&v| v.abs()).max().unwrap_or(1).max(1) as f32;
    let scale = if amax > 0.0 { amax / max_lv } else { 1.0 };
    let inv = 1.0 / scale;
    let mut bytes = vec![0u8; expect / 4];
    for idx in 0..expect {
        let v = weights[idx] * inv;
        let mut best_i = 0u8;
        let mut best_d = f32::INFINITY;
        for (i, &lv) in levels.iter().enumerate() {
            let d = (v - f32::from(lv)).abs();
            if d < best_d {
                best_d = d;
                best_i = i as u8;
            }
        }
        bytes[idx / 4] |= best_i << (2 * (idx % 4));
    }
    Ok((bytes, build_code2_table(levels), scale))
}
