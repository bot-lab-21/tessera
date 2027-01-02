//! Plan checks that fold an all-reduce into its next step.

pub use crate::fuse_mhc::{
    MHC_OP_ONE, MHC_OP_RS, MhcKind, MhcSum, check_mhc, direct_launches_ok, direct_pair_ok, mhc_bit,
    mhc_l0_ok, prep_cross_need, rs_gather_ok,
};
use std::ops::Range;
use tessera_lower::kernels::{GatherRows, Map, MapStage, ReduceScatter};
use tessera_lower::{Arg, DType, Kernel, Plan, Slot, Step};

/// Parameters for a fused all-reduce, residual add, and RMS norm.
#[derive(Clone, Copy, Debug)]
pub struct AddNorm {
    pub from: u64,
    pub resid: u64,
    pub weight: u64,
    pub out: u64,
    pub save: Option<u64>,
    pub rows: usize,
    pub width: usize,
    pub eps: f32,
    pub wire: DType,
    pub w_bf16: bool,
    pub io_bf16: bool,
    pub resid_bf16: bool,
    pub out_bf16: bool,
    pub save_bf16: bool,
    pub ar_round_bf16: bool,
    pub plus_one: bool,
}
/// Parameters for a fused all-reduce and hyper-connection post-mix.
#[derive(Clone, Copy, Debug)]
pub struct HcPostSum {
    pub from: u64,
    pub hyper: u64,
    pub inj: u64,
    pub out: u64,
    pub rows: usize,
    pub hc: usize,
    pub hidden: usize,
    /// Bits 0..3 mark `hyper`, `y`, `inj`, `out` as BF16.
    pub flags: u8,
    pub wire: DType,
    pub io_bf16: bool,
}

/// The wire dtype of all-reduce `step`.
pub fn wire(step: &Step) -> DType {
    step.kernel
        .wire()
        .expect("an all-reduce step has a wire dtype")
}

pub fn slot_overlaps(a: Slot, b: Slot) -> bool {
    a.buffer == b.buffer && a.start() < b.start() + b.bytes() && b.start() < a.start() + a.bytes()
}

pub fn slot_same(a: Slot, b: Slot) -> bool {
    a.buffer == b.buffer && a.offset == b.offset && a.len == b.len && a.form.name() == b.form.name()
}

/// Whether `s` holds BF16, or `None` past F32 and BF16.
fn form_bf16(s: Slot) -> Option<bool> {
    match s.form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

/// The other read when `a` or `b` is `ar_out`.
fn other_read(a: Slot, b: Slot, ar_out: Slot) -> Option<Slot> {
    if slot_same(a, ar_out) && !slot_overlaps(b, ar_out) {
        Some(b)
    } else if slot_same(b, ar_out) && !slot_overlaps(a, ar_out) {
        Some(a)
    } else {
        None
    }
}

/// Whether `src` and `out` hold BF16, if their forms match.
pub fn io_bf16(src: Slot, out: Slot) -> Option<bool> {
    form_bf16(src).filter(|&b| form_bf16(out) == Some(b))
}

/// Non-F32 `ReduceScatter` changes self-read mode when outputs alias `src`.
fn rs_src_safe(step: &Step, out: Option<Slot>, save: Option<Slot>) -> bool {
    if step.kernel.name() != ReduceScatter::NAME || wire(step) == DType::F32 {
        return true;
    }
    let src = step.reads[0];
    !slot_overlaps(step.write, src)
        && out.is_none_or(|o| !slot_overlaps(o, src))
        && save.is_none_or(|s| !slot_overlaps(s, src))
}

/// Scratch bytes needed to redirect aliased `ReduceScatter` norm outputs.
pub(crate) fn rs_scratch_bytes(
    plan: &Plan,
    steps: Range<usize>,
    supports: impl Fn(usize, usize, DType) -> bool,
) -> usize {
    let mut need = 0usize;
    let end = steps.end.min(plan.steps.len());
    for i in steps.start..end {
        let rs = &plan.steps[i];
        if !rs_aligned(plan, rs) {
            continue;
        }
        for skip in [2usize, 3] {
            let (norm_i, gr_i) = (i + skip, i + skip + 1);
            if gr_i >= end {
                continue;
            }
            let ar_val = if skip == 2 {
                (rs.write, false)
            } else {
                let Some(nar) = check_narrow_step(plan, rs, i + 1) else {
                    continue;
                };
                if plan.steps[i + 1].lane != rs.lane {
                    continue;
                }
                (nar, true)
            };
            let (add_i, norm, gr) = (norm_i - 1, &plan.steps[norm_i], &plan.steps[gr_i]);
            if plan.steps[add_i].lane != rs.lane
                || norm.lane != rs.lane
                || gr.lane != rs.lane
                || gr.kernel.name() != GatherRows::NAME
                || gr.reads.len() != 1
                || !slot_same(gr.reads[0], norm.write)
                || !slot_dead_after(plan, gr_i, norm.write)
            {
                continue;
            }
            let launches = norm.launches();
            if launches.len() != 1 {
                continue;
            }
            let vals: Vec<u32> = launches[0].args.iter().filter_map(Arg::u32).collect();
            let none = check_map_norm_with(plan, rs, ar_val, add_i, norm_i, &vals, None, |_| 0);
            let some = check_map_norm_with(plan, rs, ar_val, add_i, norm_i, &vals, Some(1), |_| 0);
            if none.is_none()
                && let Some(a) = some
                && supports(a.rows, a.width, a.wire)
            {
                need = need.max(norm.write.bytes());
            }
        }
    }
    need
}

fn range_overlaps(live: &[(usize, usize)], slot: Slot, buf: u32) -> bool {
    if slot.buffer != buf {
        return false;
    }
    let (lo, hi) = (slot.start(), slot.start() + slot.bytes());
    live.iter().any(|&(a, b)| a < hi && lo < b)
}

fn subtract_slot(live: &mut Vec<(usize, usize)>, slot: Slot, buf: u32) {
    if slot.buffer != buf {
        return;
    }
    let (lo, hi) = (slot.start(), slot.start() + slot.bytes());
    let mut next = Vec::with_capacity(live.len() + 1);
    for &(a, b) in live.iter() {
        if hi <= a || lo >= b {
            next.push((a, b));
        } else {
            if a < lo {
                next.push((a, lo));
            }
            if hi < b {
                next.push((hi, b));
            }
        }
    }
    *live = next;
}

pub(crate) fn slot_dead_after(plan: &Plan, after: usize, target: Slot) -> bool {
    let buf = target.buffer;
    let mut live = vec![(target.start(), target.start() + target.bytes())];
    let cur = &plan.steps[after];
    subtract_slot(&mut live, cur.write, buf);
    for &w in &cur.also {
        subtract_slot(&mut live, w, buf);
    }
    if live.is_empty() {
        return true;
    }
    for (off, s) in plan.steps[after + 1..].iter().enumerate() {
        let idx = after + 1 + off;
        for &(before, ref copy) in &plan.staged {
            if before == idx && copy.reads.iter().any(|&r| range_overlaps(&live, r, buf)) {
                return false;
            }
        }
        if s.reads.iter().any(|&r| range_overlaps(&live, r, buf)) {
            return false;
        }
        subtract_slot(&mut live, s.write, buf);
        for &w in &s.also {
            subtract_slot(&mut live, w, buf);
        }
        if live.is_empty() {
            return true;
        }
    }
    !plan
        .outputs
        .iter()
        .any(|o| range_overlaps(&live, o.slot, buf))
        && !plan
            .kept
            .iter()
            .any(|&(_, k)| range_overlaps(&live, k, buf))
}

pub fn rs_aligned(plan: &Plan, step: &Step) -> bool {
    if step.kernel.name() != ReduceScatter::NAME || step.reads.len() != 1 {
        return false;
    }
    let sizes = step.kernel.sizes();
    let ranks = plan.ranks as usize;
    let len = step.write.len;
    sizes.len() >= 2
        && ranks > 0
        && len > 0
        && sizes[0] == plan.rank as usize * len
        && sizes[1] == len * ranks
        && step.reads[0].len == sizes[1]
}

pub fn check_narrow_step(plan: &Plan, step: &Step, nar_i: usize) -> Option<Slot> {
    let nar = &plan.steps[nar_i];
    (nar.kernel.name() == "narrow"
        && nar.reads.len() == 1
        && nar.also.is_empty()
        && slot_same(nar.reads[0], step.write)
        && nar.write.len == step.write.len
        && step.reads[0].form.name() == "f32"
        && step.write.form.name() == "f32"
        && nar.write.form.name() == "bf16"
        && slot_dead_after(plan, nar_i, step.write))
    .then_some(nar.write)
}

#[allow(clippy::too_many_arguments)]
pub fn check_map_norm_with(
    plan: &Plan,
    step: &Step,
    (ar_out, ar_round_bf16): (Slot, bool),
    add_i: usize,
    norm_i: usize,
    vals: &[u32],
    out_override: Option<u64>,
    ptr: impl Fn(Slot) -> u64,
) -> Option<AddNorm> {
    let (add_s, norm_s) = (&plan.steps[add_i], &plan.steps[norm_i]);
    if !is_plain_add(add_s)
        || add_s.write.len != ar_out.len
        || add_s.write.form.name() != "f32"
        || !slot_dead_after(plan, add_i, ar_out)
        || !matches!(
            norm_s.kernel.name(),
            "block_norm" | "lane_norm" | "block_norm1" | "lane_norm1"
        )
        || norm_s.reads.len() != 2
        || !norm_s.also.is_empty()
        || !slot_same(norm_s.reads[0], add_s.write)
        || slot_overlaps(norm_s.reads[1], add_s.write)
        || vals.len() != 3
    {
        return None;
    }
    let src = step.reads[0];
    let io_bf16 = io_bf16(src, step.write)?;
    let resid = other_read(add_s.reads[0], add_s.reads[1], ar_out)?;
    let (weight, out) = (norm_s.reads[1], norm_s.write);
    let save = (!slot_dead_after(plan, norm_i, add_s.write)).then_some(add_s.write);
    let (resid_bf16, w_bf16, out_bf16) = (form_bf16(resid)?, form_bf16(weight)?, form_bf16(out)?);
    if (out_override.is_none() && (slot_overlaps(out, resid) || slot_overlaps(out, weight)))
        || save.is_some_and(|s| {
            slot_overlaps(s, weight)
                || (out_override.is_none() && slot_overlaps(s, out))
                || (slot_overlaps(s, resid) && !slot_same(s, resid))
        })
        || !rs_src_safe(step, out_override.is_none().then_some(out), save)
    {
        return None;
    }
    let (rows, width, eps) = (vals[0] as usize, vals[1] as usize, f32::from_bits(vals[2]));
    if rows.checked_mul(width) != Some(ar_out.len) || weight.len != width {
        return None;
    }
    Some(AddNorm {
        from: ptr(src),
        resid: ptr(resid),
        weight: ptr(weight),
        out: out_override.unwrap_or_else(|| ptr(out)),
        save: save.map(ptr),
        rows,
        width,
        eps,
        wire: wire(step),
        w_bf16,
        io_bf16,
        resid_bf16,
        out_bf16,
        save_bf16: false,
        ar_round_bf16,
        plus_one: matches!(norm_s.kernel.name(), "block_norm1" | "lane_norm1"),
    })
}

pub fn check_narrow_add_norm(
    plan: &Plan,
    step: &Step,
    nar_i: usize,
    next_i: usize,
    vals: &[u32],
    ptr: impl Fn(Slot) -> u64,
) -> Option<AddNorm> {
    let narrowed = check_narrow_step(plan, step, nar_i)?;
    check_add_norm_with(
        plan,
        step,
        (narrowed, true),
        next_i,
        &plan.steps[next_i],
        vals,
        ptr,
    )
}

pub fn check_add_norm(
    plan: &Plan,
    step: &Step,
    next_i: usize,
    next: &Step,
    vals: &[u32],
    ptr: impl Fn(Slot) -> u64,
) -> Option<AddNorm> {
    check_add_norm_with(plan, step, (step.write, false), next_i, next, vals, ptr)
}

fn check_add_norm_with(
    plan: &Plan,
    step: &Step,
    (ar_out, ar_round_bf16): (Slot, bool),
    next_i: usize,
    next: &Step,
    vals: &[u32],
    ptr: impl Fn(Slot) -> u64,
) -> Option<AddNorm> {
    let (save_sum, need_resid, plus_one) = match next.kernel.name() {
        "block_add_norm_save" | "lane_add_norm_save" => (true, true, false),
        "block_add_norm1_save" | "lane_add_norm1_save" => (true, true, true),
        "block_add_norm" | "lane_add_norm" => (false, true, false),
        "block_add_norm1" | "lane_add_norm1" => (false, true, true),
        "block_norm" | "lane_norm" => (false, false, false),
        "block_norm1" | "lane_norm1" => (false, false, true),
        _ => return None,
    };
    let want_reads = 2 + usize::from(need_resid);
    if next.reads.len() != want_reads || next.also.len() != usize::from(save_sum) {
        return None;
    }
    let src = step.reads[0];
    let io_bf16 = io_bf16(src, step.write)?;
    let (resid, resid_bf16, weight) = if need_resid {
        let r = other_read(next.reads[0], next.reads[1], ar_out)?;
        if slot_overlaps(next.reads[2], ar_out) {
            return None;
        }
        (Some(r), form_bf16(r)?, next.reads[2])
    } else if slot_same(next.reads[0], ar_out) && !slot_overlaps(next.reads[1], ar_out) {
        (None, io_bf16, next.reads[1])
    } else {
        return None;
    };
    let out = next.write;
    let out_bf16 = form_bf16(out)?;
    let save = save_sum.then(|| next.also[0]);
    let save_bf16 = match save {
        Some(s) => form_bf16(s)?,
        None => io_bf16,
    };
    let w_bf16 = form_bf16(weight)?;
    if resid.is_some_and(|r| slot_overlaps(out, r))
        || slot_overlaps(out, weight)
        || save.is_some_and(|s| slot_overlaps(s, weight) || slot_overlaps(s, out))
        || !rs_src_safe(step, Some(out), save)
        || !slot_dead_after(plan, next_i, ar_out)
        || vals.len() != 3
    {
        return None;
    }
    let (rows, width, eps) = (vals[0] as usize, vals[1] as usize, f32::from_bits(vals[2]));
    if rows.checked_mul(width) != Some(ar_out.len) || weight.len != width {
        return None;
    }
    // Uncached BF16 re-reads residual, so overlapping save corrupts it.
    if save.zip(resid).is_some_and(|(s, r)| {
        slot_overlaps(s, r) && (!slot_same(s, r) || (width > 8192 && (save_bf16 || resid_bf16)))
    }) {
        return None;
    }
    Some(AddNorm {
        from: ptr(src),
        resid: resid.map_or(0, &ptr),
        weight: ptr(weight),
        out: ptr(out),
        save: save.map(ptr),
        rows,
        width,
        eps,
        wire: wire(step),
        w_bf16,
        io_bf16,
        resid_bf16,
        out_bf16,
        save_bf16,
        ar_round_bf16,
        plus_one,
    })
}

// The real all-reduce consumer on Flash-Next recipes.

/// The Intel hyper-connection post-mix kernel name.
pub const HC_POST: &str = "intel_hc_post";

pub fn check_hc_post(
    plan: &Plan,
    step: &Step,
    next_i: usize,
    next: &Step,
    vals: &[u32],
    ptr: impl Fn(Slot) -> u64,
) -> Option<HcPostSum> {
    if next.kernel.name() != HC_POST || next.reads.len() != 3 || !next.also.is_empty() {
        return None;
    }
    let (src, ar_out) = (step.reads[0], step.write);
    let io_bf16 = io_bf16(src, ar_out)?;
    let io_name = if io_bf16 { "bf16" } else { "f32" };
    // `intel_hc_post` launches `(hyper, y, inj)`.

    // `y` is the all-reduce output slot.

    let (hyper, y, inj) = (next.reads[0], next.reads[1], next.reads[2]);
    if !slot_same(y, ar_out) || y.form.name() != io_name {
        return None;
    }
    let out = next.write;
    let (hyper_b, inj_b, out_b) = (form_bf16(hyper)?, form_bf16(inj)?, form_bf16(out)?);
    let flags = u8::from(hyper_b)
        | (u8::from(io_bf16) << 1)
        | (u8::from(inj_b) << 2)
        | (u8::from(out_b) << 3);
    // Three counts mean a uniform entry with baked flags.

    // Four counts carry the flags too.

    if !matches!(vals.len(), 3 | 4) || (vals.len() == 4 && vals[3] as u8 != flags) {
        return None;
    }
    if vals.len() == 3 && flags != 0 && flags != 0xF {
        return None;
    }
    let (rows, hc, hidden) = (vals[0] as usize, vals[1] as usize, vals[2] as usize);
    if rows == 0 || hc == 0 || hidden == 0 {
        return None;
    }
    // The fused consumer reads peers vec4-wise.

    // A hidden width with a partial vec4 column declines.

    // `P2p::launch_hc_post` gates on the same condition.

    // The unfused consumer still runs either way.
    if !hidden.is_multiple_of(4) {
        return None;
    }
    let hyper_len = rows.checked_mul(hc)?.checked_mul(hidden)?;
    if rows.checked_mul(hidden) != Some(ar_out.len)
        || hyper_len != hyper.len
        || rows.checked_mul(hc) != Some(inj.len)
    {
        return None;
    }
    // `inj` is read once per row.

    // Writing over `inj` corrupts later lanes.

    // The fused kernel re-reads `src` while writing `out`.

    // An overlapping `out` corrupts the r == me summand.
    if slot_overlaps(out, hyper)
        || slot_overlaps(out, inj)
        || slot_overlaps(out, src)
        || !slot_dead_after(plan, next_i, ar_out)
    {
        return None;
    }
    Some(HcPostSum {
        from: ptr(src),
        hyper: ptr(hyper),
        inj: ptr(inj),
        out: ptr(out),
        rows,
        hc,
        hidden,
        flags,
        wire: wire(step),
        io_bf16,
    })
}

/// Returns whether `s` is a plain elementwise `Add` map step.
fn is_plain_add(s: &Step) -> bool {
    if s.kernel.name() != "map" || s.reads.len() != 2 || !s.also.is_empty() {
        return false;
    }
    let fs = vec![s.reads[0].form, s.reads[1].form];
    [false, true].into_iter().any(|w| {
        s.kernel.source_key()
            == Map(vec![MapStage::Add], vec![None], fs.clone(), s.write.form, w).source_key()
    })
}

fn plain_add_dims(
    len: usize,
    wire_dt: tessera_graph::DType,
    ranks: usize,
    is_rs: bool,
) -> Option<(usize, usize)> {
    if len == 0 || !len.is_multiple_of(16) || u32::try_from(len).is_err() {
        return None;
    }
    let fp8 = wire_dt == tessera_graph::DType::Fp8;
    let wb = |n: usize| match wire_dt {
        tessera_graph::DType::Bf16 => n * 2,
        tessera_graph::DType::Fp8 => (n / 1024) * 1056,
        _ => n * 4,
    };
    let fits = |rows: usize, w: usize| {
        if w > 8192 || !w.is_multiple_of(16) || (fp8 && !w.is_multiple_of(1024)) {
            return false;
        }
        if is_rs {
            let s = wb(len) <= (256 << 10);
            (s || rows.is_multiple_of(16))
                && (!fp8 || (if s { rows } else { rows / 16 } * w).is_multiple_of(1024))
        } else {
            ranks > 0
                && rows.is_multiple_of(ranks)
                && (wb((rows / ranks) * w) <= (256 << 10) || (rows / ranks).is_multiple_of(16))
        }
    };
    const W: [usize; 17] = [
        7168, 4096, 8192, 2048, 1024, 6144, 5120, 3584, 3072, 2560, 1536, 512, 256, 128, 64, 32, 16,
    ];
    for w in W {
        if len.is_multiple_of(w) && fits(len / w, w) {
            return Some((len / w, w));
        }
    }
    let mut w = len.min(8192) & !15;
    while w >= 16 {
        if len.is_multiple_of(w) && (!is_rs || fits(len / w, w)) {
            return Some((len / w, w));
        }
        w -= 16;
    }
    None
}

/// Checks if a crossing step and plain `Add` step fuse.
pub fn check_plain_add_with(
    plan: &Plan,
    step: &Step,
    (ar_out, ar_round_bf16): (Slot, bool),
    add_i: usize,
    is_rs: bool,
    ptr: impl Fn(Slot) -> u64,
) -> Option<AddNorm> {
    let add_s = &plan.steps[add_i];
    if !is_plain_add(add_s)
        || add_s.write.len != ar_out.len
        || !slot_dead_after(plan, add_i, ar_out)
    {
        return None;
    }
    let (src, out) = (step.reads[0], add_s.write);
    let io_bf16 = io_bf16(src, step.write)?;
    let resid = other_read(add_s.reads[0], add_s.reads[1], ar_out)?;
    let (resid_bf16, out_bf16) = (form_bf16(resid)?, form_bf16(out)?);
    if slot_overlaps(out, src) || (slot_overlaps(out, resid) && !slot_same(out, resid)) {
        return None;
    }
    let wire_dt = wire(step);
    let (rows, width) = plain_add_dims(ar_out.len, wire_dt, plan.ranks as usize, is_rs)?;
    Some(AddNorm {
        from: ptr(src),
        resid: ptr(resid),
        weight: 0,
        out: ptr(out),
        save: None,
        rows,
        width,
        eps: 0.0,
        wire: wire_dt,
        w_bf16: false,
        io_bf16,
        resid_bf16,
        out_bf16,
        save_bf16: false,
        ar_round_bf16,
        plus_one: false,
    })
}
