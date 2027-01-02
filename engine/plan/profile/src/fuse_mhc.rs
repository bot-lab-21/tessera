//! Plan checks folding `AllReduce` and `ReduceScatter` into 4-stream mHC.

use crate::fuse::{
    io_bf16, rs_aligned, rs_scratch_bytes, slot_dead_after, slot_overlaps, slot_same, wire,
};
use std::ops::Range;
use tessera_lower::kernels::{AllReduce, GatherRows, ReduceScatter};
use tessera_lower::{Arg, DType, Extent, Launch, Plan, Slot, Step};

/// Consumer kind fused into an ARX collective epilogue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MhcKind {
    PostMix,
    PostRms,
    PostRmsPre,
}

/// Parameters for a fused ARX collective and 4-stream mHC epilogue.
#[derive(Clone, Copy, Debug)]
pub struct MhcSum {
    pub kind: MhcKind,
    pub wire: DType,
    pub from: u64,
    pub hyper: u64,
    pub post: u64,
    pub comb_t: u64,
    pub w: u64,
    pub scale: u64,
    pub base: u64,
    pub pre_sc: u64,
    pub pre_gain: u64,
    pub out_pre: u64,
    pub out_proj: u64,
    pub out_hyper: u64,
    pub rows: usize,
    pub dim: usize,
    pub scale_post: f32,
    pub fused: bool,
    pub sh_iters: u32,
    pub sh_eps: f32,
    pub sh_stride: u32,
    pub sh_off: u32,
    pub rms_eps: f32,
    pub pre_hc_eps: f32,
    pub pre_norm_eps: f32,
    pub pre_stride: u32,
    pub mask: u32,
    pub w_bf16: bool,
}

/// Collective dispatch class bit-packed into `prep_mhc` masks.
pub const MHC_OP_ONE: u8 = 0;
pub(crate) const MHC_OP_WAIT: u8 = 1;
pub const MHC_OP_RS: u8 = 2;

/// Bit index for lazy compile of `(op, kind, wire, w_f32)`.
pub fn mhc_bit(op: u8, kind: MhcKind, w: DType, w_f32: bool) -> u64 {
    let w_slot = match w {
        DType::Bf16 => 0u32,
        DType::F32 => 1u32,
        DType::Fp8 => 2u32,
        _ => return 0,
    };
    let k_slot = match (kind, w_f32) {
        (MhcKind::PostMix, _) => 0u32,
        (MhcKind::PostRms, false) => 1u32,
        (MhcKind::PostRms, true) => 2u32,
        (MhcKind::PostRmsPre, false) => 3u32,
        (MhcKind::PostRmsPre, true) => 4u32,
    };
    let idx = u32::from(op) * 15 + k_slot * 3 + w_slot;
    if idx < 64 { 1u64 << idx } else { 0 }
}

fn is_bf16(s: Slot) -> Option<bool> {
    match s.form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

type SplitArgs = (Vec<(Slot, usize)>, Vec<u32>);

fn split_args(args: &[Arg]) -> Option<SplitArgs> {
    let mut bufs = Vec::with_capacity(14);
    let mut vals = Vec::with_capacity(14);
    let mut saw_val = false;
    for a in args {
        match a {
            Arg::Buffer(slot, Extent::Fixed(skip)) if !saw_val => bufs.push((*slot, *skip)),
            Arg::Value(b) if b.len() == 4 => {
                saw_val = true;
                vals.push(u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            }
            _ => return None,
        }
    }
    Some((bufs, vals))
}

fn hyper_alias_ok(out_hyper: Slot, hyper: Slot, hyper_skip: usize) -> bool {
    !slot_overlaps(out_hyper, hyper) || (slot_same(out_hyper, hyper) && hyper_skip == 0)
}

fn disjoint_all(target: Slot, others: &[Slot]) -> bool {
    others.iter().all(|&o| !slot_overlaps(target, o))
}

/// Checks if crossing `step` fuses with mHC consumer `next_i`.
pub fn check_mhc(
    plan: &Plan,
    step: &Step,
    next_i: usize,
    l0_args: &[Arg],
    out_pre_ov: Option<u64>,
    ptr: impl Fn(Slot, usize) -> u64,
) -> Option<MhcSum> {
    let kn = step.kernel.name();
    let is_rs = kn == ReduceScatter::NAME;
    if (!is_rs && kn != AllReduce::NAME) || step.reads.len() != 1 {
        return None;
    }
    let (src, ar_out) = (step.reads[0], step.write);
    if io_bf16(src, ar_out) != Some(true) || !slot_dead_after(plan, next_i, ar_out) {
        return None;
    }
    let wire_dt = wire(step);
    if !matches!(wire_dt, DType::F32 | DType::Bf16 | DType::Fp8) {
        return None;
    }
    let next = &plan.steps[next_i];
    let (bufs, vals) = split_args(l0_args)?;
    let addr = |(s, sk): (Slot, usize)| ptr(s, sk);
    match next.kernel.name() {
        "cuda_mhc_post_mix" => {
            if out_pre_ov.is_some()
                || next.reads.len() != 4
                || !next.also.is_empty()
                || bufs.len() != 5
                || vals.len() != 9
            {
                return None;
            }
            let [
                (hyper, h_sk),
                (y, y_sk),
                (post, _),
                (comb, _),
                (out_h, o_sk),
            ] = bufs[..5].try_into().ok()?;
            if !slot_same(y, ar_out) || y_sk != 0 || !slot_same(out_h, next.write) || o_sk != 0 {
                return None;
            }
            let (rows, dim, fused, mask) = (vals[0] as usize, vals[1] as usize, vals[3], vals[8]);
            if rows == 0
                || dim == 0
                || !dim.is_multiple_of(16)
                || rows.checked_mul(dim) != Some(ar_out.len)
                || (mask & 19) != 19
                || fused > 1
                || !hyper_alias_ok(out_h, hyper, h_sk)
                || !disjoint_all(out_h, &[post, comb])
                || (is_rs && slot_overlaps(out_h, src))
            {
                return None;
            }
            Some(MhcSum {
                kind: MhcKind::PostMix,
                wire: wire_dt,
                from: ptr(src, 0),
                hyper: addr(bufs[0]),
                post: addr(bufs[2]),
                comb_t: addr(bufs[3]),
                w: 0,
                scale: 0,
                base: 0,
                pre_sc: 0,
                pre_gain: 0,
                out_pre: 0,
                out_proj: 0,
                out_hyper: addr(bufs[4]),
                rows,
                dim,
                scale_post: f32::from_bits(vals[2]),
                fused: fused != 0,
                sh_iters: vals[4],
                sh_eps: f32::from_bits(vals[5]),
                sh_stride: vals[6],
                sh_off: vals[7],
                rms_eps: 0.0,
                pre_hc_eps: 0.0,
                pre_norm_eps: 0.0,
                pre_stride: 0,
                mask,
                w_bf16: true,
            })
        }
        "cuda_mhc_post_rms" | "cuda_mhc_post_rms_pre" => {
            let pre = next.kernel.name() == "cuda_mhc_post_rms_pre";
            let (n_rd, base_also) = if pre { (9, 2) } else { (7, 1) };
            if (!pre && out_pre_ov.is_some())
                || next.reads.len() != n_rd
                || (next.also.len() != base_also && next.also.len() != base_also + 2)
            {
                return None;
            }
            let sk = next.also.len() == base_also + 2;
            let o = usize::from(sk);
            let nb = n_rd + if pre { 3 } else { 2 } + if sk { 2 } else { 0 };
            let nv = if pre { 13 } else { 10 } + o;
            if bufs.len() != nb || vals.len() != nv {
                return None;
            }
            if sk
                && (!slot_dead_after(plan, next_i, next.also[base_also])
                    || !slot_dead_after(plan, next_i, next.also[base_also + 1]))
            {
                return None;
            }
            let ((hyper, h_sk), (y, y_sk)) = (bufs[0], bufs[1]);
            let rds: Vec<Slot> = bufs[2..n_rd].iter().map(|&(s, _)| s).collect();
            let ((out_p, op_sk), (out_h, oh_sk)) = if pre {
                (bufs[10], bufs[11])
            } else {
                (bufs[7], bufs[8])
            };
            let (want_p, want_h) = if pre {
                (next.also[0], next.also[1])
            } else {
                (next.write, next.also[0])
            };
            if !slot_same(y, ar_out)
                || y_sk != 0
                || !slot_same(out_p, want_p)
                || op_sk != 0
                || !slot_same(out_h, want_h)
                || oh_sk != 0
            {
                return None;
            }
            let (rows, dim, fused) = (vals[0] as usize, vals[1] as usize, vals[3 + o]);
            let w_bf16 = is_bf16(rds[2])?;
            if rows == 0
                || dim == 0
                || !dim.is_multiple_of(128)
                || rows.checked_mul(dim) != Some(ar_out.len)
                || is_bf16(hyper) != Some(true)
                || is_bf16(out_h) != Some(true)
                || is_bf16(out_p).is_none()
                || fused > 1
                || !disjoint_all(out_p, &rds)
                || slot_overlaps(out_p, hyper)
                || slot_overlaps(out_p, out_h)
                || !hyper_alias_ok(out_h, hyper, h_sk)
                || !disjoint_all(out_h, &rds)
                || (is_rs && (slot_overlaps(out_p, src) || slot_overlaps(out_h, src)))
            {
                return None;
            }
            let (pre_sc, pre_gain, out_pre) = if pre {
                let (op, op_s) = bufs[9];
                if !slot_same(op, next.write) || op_s != 0 || is_bf16(op) != Some(true) {
                    return None;
                }
                if out_pre_ov.is_none()
                    && (!disjoint_all(op, &rds)
                        || slot_overlaps(op, hyper)
                        || slot_overlaps(op, out_p)
                        || slot_overlaps(op, out_h)
                        || (is_rs && slot_overlaps(op, src)))
                {
                    return None;
                }
                (
                    addr(bufs[7]),
                    addr(bufs[8]),
                    out_pre_ov.unwrap_or_else(|| addr(bufs[9])),
                )
            } else {
                (0, 0, 0)
            };
            Some(MhcSum {
                kind: if pre {
                    MhcKind::PostRmsPre
                } else {
                    MhcKind::PostRms
                },
                wire: wire_dt,
                from: ptr(src, 0),
                hyper: addr(bufs[0]),
                post: addr(bufs[2]),
                comb_t: addr(bufs[3]),
                w: addr(bufs[4]),
                scale: addr(bufs[5]),
                base: addr(bufs[6]),
                pre_sc,
                pre_gain,
                out_pre,
                out_proj: addr(if pre { bufs[10] } else { bufs[7] }),
                out_hyper: addr(if pre { bufs[11] } else { bufs[8] }),
                rows,
                dim,
                scale_post: f32::from_bits(vals[2 + o]),
                fused: fused != 0,
                sh_iters: vals[4 + o],
                sh_eps: f32::from_bits(vals[5 + o]),
                sh_stride: vals[6 + o],
                sh_off: vals[7 + o],
                rms_eps: f32::from_bits(vals[8 + o]),
                pre_hc_eps: if pre {
                    f32::from_bits(vals[9 + o])
                } else {
                    0.0
                },
                pre_norm_eps: if pre {
                    f32::from_bits(vals[10 + o])
                } else {
                    0.0
                },
                pre_stride: if pre { vals[11 + o] } else { 0 },
                mask: vals[if pre { 12 } else { 9 } + o],
                w_bf16,
            })
        }
        _ => None,
    }
}

/// Scratch bytes needed to redirect aliased `ReduceScatter` mHC outputs.
pub(crate) fn rs_mhc_scratch(
    plan: &Plan,
    steps: Range<usize>,
    supports: impl Fn(usize, usize, DType) -> bool,
) -> usize {
    let mut need = 0usize;
    let end = steps.end.min(plan.steps.len());
    for i in steps.start..end {
        let (mhc_i, gr_i) = (i + 1, i + 2);
        if gr_i >= end {
            continue;
        }
        let (rs, mhc, gr) = (&plan.steps[i], &plan.steps[mhc_i], &plan.steps[gr_i]);
        if !rs_aligned(plan, rs)
            || mhc.lane != rs.lane
            || gr.lane != rs.lane
            || mhc.kernel.name() != "cuda_mhc_post_rms_pre"
            || gr.kernel.name() != GatherRows::NAME
            || gr.reads.len() != 1
            || !slot_same(gr.reads[0], mhc.write)
            || !slot_dead_after(plan, gr_i, mhc.write)
        {
            continue;
        }
        let ls = mhc.launches();
        if !matches!(ls.len(), 1 | 2) {
            continue;
        }
        let none = check_mhc(plan, rs, mhc_i, &ls[0].args, None, |_, _| 0);
        let some = check_mhc(plan, rs, mhc_i, &ls[0].args, Some(1), |_, _| 0);
        if none.is_none()
            && let Some(m) = some
            && supports(m.rows, m.dim, m.wire)
        {
            need = need.max(mhc.write.bytes());
        }
    }
    need
}

/// Lazy-compile kernel bitmask of fusable ARX+mHC sites in `steps`.
pub(crate) fn mhc_plan_mask(
    plan: &Plan,
    steps: Range<usize>,
    supports_rs: impl Fn(usize, usize, DType) -> bool,
) -> u64 {
    let mut bits = 0u64;
    let end = steps.end.min(plan.steps.len());
    for i in steps.start..end {
        let s = &plan.steps[i];
        let kn = s.kernel.name();
        if kn == ReduceScatter::NAME && rs_aligned(plan, s) && i + 1 < end {
            let mhc = &plan.steps[i + 1];
            if mhc.lane == s.lane && is_mhc_consumer(mhc.kernel.name()) {
                let ls = mhc.launches();
                if matches!(ls.len(), 1 | 2)
                    && (mhc.kernel.name() == "cuda_mhc_post_rms_pre" || ls.len() == 1)
                {
                    let ov = (mhc.kernel.name() == "cuda_mhc_post_rms_pre" && i + 2 < end)
                        .then_some(1u64);
                    if let Some(m) = check_mhc(plan, s, i + 1, &ls[0].args, ov, |_, _| 0)
                        && supports_rs(m.rows, m.dim, m.wire)
                    {
                        bits |= mhc_bit(MHC_OP_RS, m.kind, m.wire, !m.w_bf16);
                    }
                }
            }
        } else if kn == AllReduce::NAME && s.reads.len() == 1 {
            let mut j = i + 1;
            while j < end {
                let cand = &plan.steps[j];
                if cand.reads.iter().any(|&r| slot_overlaps(r, s.write)) {
                    if is_mhc_consumer(cand.kernel.name()) {
                        let ls = cand.launches();
                        if matches!(ls.len(), 1 | 2)
                            && (cand.kernel.name() == "cuda_mhc_post_rms_pre" || ls.len() == 1)
                            && let Some(m) = check_mhc(plan, s, j, &ls[0].args, None, |_, _| 0)
                        {
                            let op = if j == i + 1 && s.lane == cand.lane {
                                Some(MHC_OP_ONE)
                            } else if j > i + 1 && cand.lane == 0 {
                                Some(MHC_OP_WAIT)
                            } else {
                                None
                            };
                            if let Some(op) = op {
                                bits |= mhc_bit(op, m.kind, m.wire, !m.w_bf16);
                            }
                        }
                    }
                    break;
                }
                if slot_overlaps(cand.write, s.write)
                    || cand.also.iter().any(|&w| slot_overlaps(w, s.write))
                {
                    break;
                }
                j += 1;
            }
        }
    }
    bits
}

fn is_mhc_consumer(name: &str) -> bool {
    matches!(
        name,
        "cuda_mhc_post_mix" | "cuda_mhc_post_rms" | "cuda_mhc_post_rms_pre"
    )
}

/// Whether `name` with `launches` launches matches a fusable mHC consumer.
pub fn mhc_l0_ok(name: &str, launches: usize) -> bool {
    match name {
        "cuda_mhc_post_mix" | "cuda_mhc_post_rms" => launches == 1,
        "cuda_mhc_post_rms_pre" => matches!(launches, 1 | 2),
        _ => false,
    }
}

/// Computes `(rs_scratch_bytes, mhc_compile_mask)` for `steps`.
pub fn prep_cross_need(
    plan: &Plan,
    steps: Range<usize>,
    sup_norm: impl Fn(usize, usize, DType) -> bool,
    sup_mhc: impl Fn(usize, usize, DType) -> bool,
) -> (usize, u64) {
    let need = rs_scratch_bytes(plan, steps.clone(), sup_norm).max(rs_mhc_scratch(
        plan,
        steps.clone(),
        &sup_mhc,
    ));
    (need, mhc_plan_mask(plan, steps, sup_mhc))
}

/// Whether `gr` is a fusable `GatherRows` consuming dead `out_slot`.
pub fn rs_gather_ok(plan: &Plan, gr: &Step, gr_i: usize, out_slot: Slot) -> bool {
    gr.kernel.name() == GatherRows::NAME
        && gr.reads.len() == 1
        && slot_same(gr.reads[0], out_slot)
        && slot_dead_after(plan, gr_i, out_slot)
}

/// Whether `(prev, ar)` satisfies pure plan checks for direct staging.
pub fn direct_pair_ok(plan: &Plan, prev: &Step, ar: &Step, ar_i: usize) -> bool {
    ar.kernel.name() == AllReduce::NAME
        && ar.reads.len() == 1
        && prev.lane == 0
        && !prev.kernel.crosses()
        && prev.kernel.staged().is_none()
        && prev.also.is_empty()
        && slot_same(prev.write, ar.reads[0])
        && !prev.reads.iter().any(|&r| slot_overlaps(r, prev.write))
        && slot_dead_after(plan, ar_i, prev.write)
}

/// Whether `launches` can safely redirect fixed writes to `write`.
pub fn direct_launches_ok(launches: &[Launch], write: Slot) -> bool {
    let mut saw = false;
    for call in launches {
        for arg in &call.args {
            if let Arg::Buffer(s, ext) = arg
                && slot_overlaps(*s, write)
            {
                if slot_same(*s, write) && matches!(ext, Extent::Fixed(_)) {
                    saw = true;
                } else {
                    return false;
                }
            }
        }
    }
    saw && !launches.is_empty()
}
