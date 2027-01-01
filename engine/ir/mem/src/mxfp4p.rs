//! Per-expert planar OCP MXFP4 weights (`[E, N*K/2 + N*K/32]`).

use crate::block::MXFP4;
use crate::form::{Form, Read, form};
use tessera_graph::DType;

/// Elements sharing one E8M0 scale.
pub const BLOCK: usize = 32;
/// Code bytes per 32-element block (E2M1 nibble pairs).
const CODE_BYTES: usize = 16;
/// Total bytes per 32-element block (1 scale + 16 code bytes).
const BLOCK_BYTES: usize = 17;

/// Per-expert planar MXFP4 storage form: `[codes, scales]` per expert.
pub struct Mxfp4p;

/// Registered `mxfp4p` storage form.
pub const MXFP4P: Mxfp4p = Mxfp4p;

form!("mxfp4p" => Mxfp4p);

/// Byte length of one expert in `mxfp4` or `mxfp4p`.
#[inline]
pub const fn expert_bytes(rows: usize, cols: usize) -> usize {
    rows * (cols / BLOCK) * BLOCK_BYTES
}

/// Losslessly repacks one interleaved `mxfp4` expert into planar `mxfp4p`.
pub fn repack_expert(src: &[u8], dst: &mut [u8], rows: usize, cols: usize) {
    assert!(cols.is_multiple_of(BLOCK), "mxfp4p cols must align to 32");
    let blks = rows * (cols / BLOCK);
    let q_bytes = blks * CODE_BYTES;
    let total = q_bytes + blks;
    assert_eq!(src.len(), total, "mxfp4p source size mismatch");
    assert_eq!(dst.len(), total, "mxfp4p dest size mismatch");
    let (dst_q, dst_s) = dst.split_at_mut(q_bytes);
    let (src_blks, _) = src.as_chunks::<BLOCK_BYTES>();
    let (q_out, _) = dst_q.as_chunks_mut::<CODE_BYTES>();
    for ((blk, q), s) in src_blks.iter().zip(q_out).zip(dst_s) {
        *s = blk[0];
        q.copy_from_slice(&blk[1..]);
    }
}

/// Repacks a full `[experts, rows, cols]` `mxfp4` tensor to `mxfp4p`.
pub(crate) fn repack_tensor(src: &[u8], [experts, rows, cols]: [usize; 3]) -> Vec<u8> {
    let eb = expert_bytes(rows, cols);
    assert_eq!(src.len(), experts * eb, "mxfp4p tensor size mismatch");
    let mut out = vec![0u8; experts * eb];
    for e in 0..experts {
        repack_expert(
            &src[e * eb..(e + 1) * eb],
            &mut out[e * eb..(e + 1) * eb],
            rows,
            cols,
        );
    }
    out
}

impl Form for Mxfp4p {
    fn name(&self) -> &'static str {
        "mxfp4p"
    }
    fn shares(&self, shape: &[usize], axis: usize, count: usize) -> bool {
        if !matches!(shape.len(), 2 | 3) || axis >= shape.len() {
            return false;
        }
        let cols = shape[shape.len() - 1];
        let inner: usize = shape[axis + 1..].iter().product();
        cols.is_multiple_of(BLOCK) && (count * inner).is_multiple_of(BLOCK)
    }
    fn packs(&self) -> bool {
        false
    }
    fn dtype(&self) -> DType {
        DType::F32
    }
    fn bytes(&self, elements: usize) -> usize {
        elements.div_ceil(BLOCK) * BLOCK_BYTES
    }
    fn read(&self) -> Read {
        Read::Decode
    }
    fn offset(&self, index: usize) -> usize {
        assert_eq!(
            index, 0,
            "mxfp4p has no flat byte offset without expert shape"
        );
        0
    }
    fn narrow(&self) -> bool {
        true
    }
    fn elements(&self, offset: usize) -> usize {
        (offset / BLOCK_BYTES) * BLOCK
    }
    fn block(&self) -> usize {
        BLOCK
    }
    fn element_bytes(&self) -> f64 {
        BLOCK_BYTES as f64 / BLOCK as f64
    }
    fn share(
        &self,
        bytes: &[u8],
        [outer, whole, inner]: [usize; 3],
        slice: [usize; 2],
    ) -> Option<Vec<u8>> {
        // outer == 1 is ambiguous between axis-0 and 1-expert axis-1.
        if outer <= 1 {
            return None;
        }
        self.share_shape(bytes, &[outer, whole, inner], 1, slice)
    }
    fn share_shape(
        &self,
        bytes: &[u8],
        shape: &[usize],
        axis: usize,
        [first, count]: [usize; 2],
    ) -> Option<Vec<u8>> {
        let (experts, rows, cols, ax) = match *shape {
            [r, c] if axis < 2 => (1, r, c, axis + 1),
            [e, r, c] if axis < 3 => (e, r, c, axis),
            _ => return None,
        };
        let &whole = shape.get(axis)?;
        if !cols.is_multiple_of(BLOCK) || first.checked_add(count).is_none_or(|e| e > whole) {
            return None;
        }
        let eb = expert_bytes(rows, cols);
        if bytes.len() != experts.checked_mul(eb)? {
            return None;
        }
        match ax {
            0 => Some(bytes[first * eb..(first + count) * eb].to_vec()),
            1 => {
                let kb = cols / BLOCK;
                let (q_rb, s_rb) = (kb * CODE_BYTES, kb);
                let mut out = Vec::with_capacity(experts * count * (q_rb + s_rb));
                for e in 0..experts {
                    let (sq, ss) = bytes[e * eb..(e + 1) * eb].split_at(rows * q_rb);
                    out.extend_from_slice(&sq[first * q_rb..(first + count) * q_rb]);
                    out.extend_from_slice(&ss[first * s_rb..(first + count) * s_rb]);
                }
                Some(out)
            }
            2 => {
                if !first.is_multiple_of(BLOCK) || !count.is_multiple_of(BLOCK) {
                    return None;
                }
                let (kb, fb, cb) = (cols / BLOCK, first / BLOCK, count / BLOCK);
                let (q_rb, fq, cq) = (kb * CODE_BYTES, fb * CODE_BYTES, cb * CODE_BYTES);
                let mut out = Vec::with_capacity(experts * expert_bytes(rows, count));
                for e in 0..experts {
                    let (sq, ss) = bytes[e * eb..(e + 1) * eb].split_at(rows * q_rb);
                    for r in 0..rows {
                        out.extend_from_slice(&sq[r * q_rb + fq..r * q_rb + fq + cq]);
                    }
                    for r in 0..rows {
                        out.extend_from_slice(&ss[r * kb + fb..r * kb + fb + cb]);
                    }
                }
                Some(out)
            }
            _ => None,
        }
    }
    fn unpack(&self, _: &[u8], _: usize) -> f32 {
        panic!("mxfp4p requires per-expert shape; use unpack_expert")
    }
    fn unpack_all(&self, _: &[u8]) -> Vec<f32> {
        panic!("mxfp4p requires per-expert shape; use unpack_expert")
    }
    fn pack(&self, _: &[f32]) -> Vec<u8> {
        panic!("mxfp4p requires 3D shape; use pack_shape or repack_tensor")
    }
    fn pack_shape(&self, shape: &[usize], data: &[f32]) -> Vec<u8> {
        match *shape {
            [e, n, k] if k.is_multiple_of(BLOCK) => {
                let raw = MXFP4.pack(data);
                repack_tensor(&raw, [e, n, k])
            }
            [n, k] if k.is_multiple_of(BLOCK) => {
                let raw = MXFP4.pack(data);
                repack_tensor(&raw, [1, n, k])
            }
            _ => panic!("mxfp4p requires [rows, cols] or [experts, rows, cols], got {shape:?}"),
        }
    }
}
