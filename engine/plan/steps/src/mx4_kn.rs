//! Repack metadata and CUDA kernels for MXFP4 weights.

use crate::abi::Arg;
use crate::plan::{Plan, Slot};
use std::collections::HashSet;

pub const REPACK_SRC: &str = include_str!("mx4_kn.cu");
pub const REPACK_ENTRY: &str = "ds41_pmx4_repack_kn";
pub const REPACK_THREADS: u32 = 128;

pub const CS_SRC: &str = include_str!("mx4_cs.cu");
pub const CS_COUNT_ENTRY: &str = "ds41_pmx4_cs_count";
pub const CS_PACK_ENTRY: &str = "ds41_pmx4_cs_pack";
pub const CS_THREADS: u32 = 128;
pub const CS_TILE_ROWS: u32 = 128;
const INLINE_MAX_KBLKS: usize = 22;
const MAX_OVF_ROWS: u32 = (1 << 22) - 1;

/// Derived GPU buffer kind for an MXFP4 weight slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mx4Kind {
    /// Transposed `mxfp4_kn` weights for zero-skipping kernels.
    Kn,
    /// Lossless compact 1-bit/2-bit UE8M0 scale tables for `mxfp4p`.
    Cs,
}

/// Repack geometry for one MXFP4 weight slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mx4KnReq {
    pub kind: Mx4Kind,
    pub slot: Slot,
    pub count: u32,
    pub n: u32,
    pub k: u32,
    pub bytes: usize,
}

fn validate_mx4(slot: Slot, kind: Mx4Kind) -> Option<Mx4KnReq> {
    let want = match kind {
        Mx4Kind::Kn => "mxfp4",
        Mx4Kind::Cs => "mxfp4p",
    };
    if slot.form.name() != want {
        return None;
    }
    let (axes, dims) = slot.axes();
    if dims != 3 {
        return None;
    }
    let [count, n, k, _] = axes;
    let n_ok = match kind {
        Mx4Kind::Kn => n.is_multiple_of(8),
        Mx4Kind::Cs => n > 0,
    };
    if count == 0 || n == 0 || k == 0 || !n_ok || !k.is_multiple_of(32) {
        return None;
    }
    let elems = count.checked_mul(n)?.checked_mul(k)?;
    let bytes = count.checked_mul(n)?.checked_mul(k / 32)?.checked_mul(17)?;
    if slot.len != elems || slot.bytes() != bytes {
        return None;
    }
    let count_u = match kind {
        Mx4Kind::Kn => u32::from(u16::try_from(count).ok()?),
        Mx4Kind::Cs => u32::try_from(count).ok()?,
    };
    if kind == Mx4Kind::Cs {
        u32::try_from(count.checked_mul(n)?).ok()?;
    }
    Some(Mx4KnReq {
        kind,
        slot,
        count: count_u,
        n: u32::try_from(n).ok()?,
        k: u32::try_from(k).ok()?,
        bytes,
    })
}

/// Extracts validated `mxfp4_kn` transpose dimensions from `slot`.
pub fn req_of(slot: Slot) -> Option<Mx4KnReq> {
    validate_mx4(slot, Mx4Kind::Kn)
}

/// Extracts validated compact-scale dimensions from planar `slot`.
pub fn cs_req(slot: Slot) -> Option<Mx4KnReq> {
    validate_mx4(slot, Mx4Kind::Cs)
}

/// Exact compact scale allocation size and overflow cap when beneficial.
pub fn cs_plan(count: u32, n: u32, k: u32, counts: [u32; 4]) -> Option<(usize, u32)> {
    let total_rows = u64::from(count).checked_mul(u64::from(n))?;
    let sum: u64 = counts.iter().map(|&c| u64::from(c)).sum();
    if total_rows == 0 || sum != total_rows {
        return None;
    }
    let kb = (k / 32) as usize;
    if kb == 0 {
        return None;
    }
    let inline = kb <= INLINE_MAX_KBLKS;
    let w1 = kb.div_ceil(32);
    let row_w = if inline { 1 } else { 1 + w1 };
    let ovf_cap = counts[2].min(MAX_OVF_ROWS);
    let ovf_fb = u64::from(counts[2] - ovf_cap);
    let raw_read = total_rows.checked_mul(kb as u64)?;
    let hdr_read = total_rows.checked_mul((row_w * 4) as u64)?;
    let ovf_stride = if inline { 2 } else { w1 };
    let ovf_read = u64::from(ovf_cap).checked_mul((ovf_stride * 4) as u64)?;
    let fb_read = (u64::from(counts[3]) + ovf_fb).checked_mul(kb as u64)?;
    let compact_read = hdr_read.checked_add(ovf_read)?.checked_add(fb_read)?;
    if compact_read >= raw_read {
        return None;
    }
    let hdr_u32 = total_rows.checked_mul(row_w as u64)?.checked_add(3)? & !3;
    let ovf_u32 = u64::from(ovf_cap)
        .checked_mul(ovf_stride as u64)?
        .checked_add(3)?
        & !3;
    let total_u32 = hdr_u32.checked_add(ovf_u32)?;
    let alloc = usize::try_from(total_u32.checked_mul(4)?).ok()?;
    Some((alloc, ovf_cap))
}

/// Deduplicated `Arg::Mx4Kn` and `Arg::Mx4Cs` slots referenced by `plan`.
pub fn plan_reqs(plan: &Plan) -> Vec<Mx4KnReq> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for step in &plan.steps {
        if !step
            .reads
            .iter()
            .any(|r| matches!(r.form.name(), "mxfp4" | "mxfp4p") && r.dims == 3)
        {
            continue;
        }
        for launch in step.launches() {
            for arg in &launch.args {
                let target = match *arg {
                    Arg::Mx4Kn(slot) => Some((Mx4Kind::Kn, slot)),
                    Arg::Mx4Cs(slot) => Some((Mx4Kind::Cs, slot)),
                    _ => None,
                };
                if let Some((kind, slot)) = target
                    && seen.insert((
                        kind,
                        slot.buffer,
                        slot.offset,
                        slot.len,
                        slot.dims,
                        slot.shape,
                    ))
                    && let Some(req) = validate_mx4(slot, kind)
                {
                    out.push(req);
                }
            }
        }
    }
    out
}

/// True when two device byte spans overlap.
pub fn spans_overlap(a_lo: u64, a_len: usize, b_lo: u64, b_len: usize) -> bool {
    a_len > 0
        && b_len > 0
        && a_lo < b_lo.saturating_add(b_len as u64)
        && b_lo < a_lo.saturating_add(a_len as u64)
}
