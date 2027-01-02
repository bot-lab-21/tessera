//! Stateless P2P area, scheduling, wire, and reporting helpers.

use tessera_gpukit::device::Device;
use tessera_mem::DType;
use tessera_run::HcPostSum;

/// Fused consumer report kinds, after the five sum schedules.
pub const FUSED_ADD_NORM: u64 = 5;
pub const FUSED_HC_POST: u64 = 6;

const PATH_NAMES: [&str; 7] = [
    "fanout",
    "rounds",
    "butterfly",
    "scatter",
    "one_shot",
    "one_shot+sum_add_norm",
    "one_shot+hc_post",
];

const WIRE_NAMES: [&str; 4] = ["f32", "bf16", "f16", "fp8"];

/// Selects effective wire dtype for uneven `gather_parts`.
pub fn pick_gather_wire(
    mode: u8,
    req: DType,
    bf16: bool,
    widths: &[usize],
    has_bf16: bool,
    has_fp8: bool,
) -> DType {
    if mode >= 2 && req == DType::Fp8 && has_fp8 && widths.iter().all(|&w| w.is_multiple_of(16)) {
        DType::Fp8
    } else if bf16
        || (mode >= 1
            && matches!(req, DType::Bf16 | DType::Fp8)
            && has_bf16
            && widths.iter().all(|&w| w.is_multiple_of(4)))
    {
        DType::Bf16
    } else {
        DType::F32
    }
}

/// Bytes in one rank's IPC area for custom `slot_bytes`.
pub const fn area_bytes_for(ranks: u32, slot_bytes: usize) -> usize {
    ack_offset_for(ranks, slot_bytes) + 4096
}

/// Ack offset in one rank's IPC area for `slot_bytes`.
pub const fn ack_offset_for(ranks: u32, slot_bytes: usize) -> usize {
    2 * ranks as usize * slot_bytes
}

/// Touched byte ranges in one peer area, with lengths.
pub(crate) fn touched_ranges_for(nr: u32, bytes: usize, max_bytes: usize) -> Vec<(usize, usize)> {
    let slot_bytes = max_bytes + 4096;
    let payload = bytes.min(max_bytes);
    // Each entry is an (offset, bytes) span.
    let mut out = Vec::with_capacity(2 * nr as usize * 2 + 1);
    for par in 0..2usize {
        for src in 0..nr as usize {
            let base = (par * nr as usize + src) * slot_bytes;
            out.push((base, payload));
            // Tail flag, size/ag words and the <=3 float remainder.
            out.push((base + max_bytes, 4096));
        }
    }
    out.push((ack_offset_for(nr, slot_bytes), 4096));
    out
}

/// `touched_ranges_for` widened to `page` multiples, then coalesced.
pub fn resident_ranges_for(
    nr: u32,
    bytes: usize,
    page: usize,
    max_bytes: usize,
) -> Vec<(usize, usize)> {
    let page = page.max(1);
    let slot_bytes = max_bytes + 4096;
    // Allocation pads the area to this page, bounding all ranges.
    let limit = area_bytes_for(nr, slot_bytes).next_multiple_of(page);
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for (off, len) in touched_ranges_for(nr, bytes, max_bytes) {
        // A zero one-shot cap skips its payload prefix.
        if len == 0 {
            continue;
        }
        let start = off - off % page;
        let end = (off + len).next_multiple_of(page).min(limit);
        match spans.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => spans.push((start, end)),
        }
    }
    spans
        .into_iter()
        .map(|(start, end)| (start, end - start))
        .collect()
}

/// Intel Auto picks one-shot for small sums, butterfly for large.
pub const fn intel_sched(
    auto: bool,
    sched: u32,
    grid: u32,
    ranks: u32,
    bytes: usize,
    cap: usize,
) -> (u32, u32) {
    if !auto || ranks < 4 || !ranks.is_power_of_two() {
        return (sched, grid);
    }
    if ranks == 4 && cap != 0 && bytes <= cap {
        return (4, 1);
    }
    if sched == 0 { (2, grid) } else { (sched, grid) }
}

/// Peer IPC mappings, closed on drop.
pub struct Peers<D: Device> {
    pub ctx: D,
    pub opened: Vec<u64>,
    /// `(ptr, len)` ranges made resident, evicted before closing.
    pub resident: Vec<(u64, usize)>,
}

impl<D: Device> Drop for Peers<D> {
    fn drop(&mut self) {
        if let Some(residency) = self.ctx.residency() {
            self.resident
                .drain(..)
                .for_each(|(ptr, len)| residency.evict(ptr, len));
        }
        if let Some(ipc) = self.ctx.ipc() {
            self.opened.drain(..).for_each(|ptr| ipc.unmap(ptr));
        }
    }
}

/// Wire id: 0 f32, 1 bf16, 2 f16, 3 fp8.
pub fn wire_code(wire: DType) -> usize {
    match wire {
        DType::Bf16 => 1,
        DType::F16 => 2,
        DType::Fp8 => 3,
        _ => 0,
    }
}

/// Report kind of the sum schedule in `sched`.
pub fn sched_kind(sched: u32) -> u64 {
    match sched & 7 {
        kind @ 1..=4 => u64::from(kind),
        _ => 0,
    }
}

/// Marks report code `code`, true when new to this rank.
pub fn seen_once(seen: &mut u64, code: u64) -> bool {
    debug_assert!(code < 64, "report code {code} overflows seen_paths");
    let bit = 1u64 << code;
    if *seen & bit != 0 {
        return false;
    }
    *seen |= bit;
    true
}

/// Reports each sum path of report `kind` once per rank.
pub fn report_path(
    seen: &mut u64,
    rank: u32,
    kind: u64,
    io_bf16: bool,
    wire: DType,
    grid: u32,
    n: u32,
) -> bool {
    let code = (kind << 3) | (u64::from(io_bf16) << 2) | (wire_code(wire) as u64);
    if !seen_once(seen, code) {
        return false;
    }
    let io = if io_bf16 { "bf16" } else { "f32" };
    let (path, wire) = (PATH_NAMES[kind as usize], WIRE_NAMES[wire_code(wire)]);
    eprintln!("rank {rank}: all_reduce p2p_{io} {path} (wire {wire}, grid {grid}, elems {n})");
    true
}

/// The fused consumer kernel compiled for `wire`, when present.
pub fn fused_by_wire<'a, T>(
    f32_kernel: &'a Option<T>,
    bf16_kernel: &'a Option<T>,
    wire: DType,
) -> Option<&'a T> {
    match wire {
        DType::F32 => f32_kernel.as_ref(),
        DType::Bf16 => bf16_kernel.as_ref(),
        _ => None,
    }
}

/// Whether the fused `hc_post` consumer can execute `a`.
pub fn hc_post_fusable(a: &HcPostSum) -> bool {
    let Some(len) = a.rows.checked_mul(a.hidden) else {
        return false;
    };
    let Some(hyper_len) = a
        .rows
        .checked_mul(a.hc)
        .and_then(|v| v.checked_mul(a.hidden))
    else {
        return false;
    };
    a.rows != 0
        && a.hc != 0
        && a.hidden != 0
        && a.hidden.is_multiple_of(4)
        && matches!(a.wire, DType::F32 | DType::Bf16)
        && len <= u32::MAX as usize
        && hyper_len <= u32::MAX as usize
}

/// Norm launch flags: bit 0 `w_bf16`, bit 1 `plus_one`.
pub fn norm_flags(w_bf16: bool, plus_one: bool) -> u32 {
    u32::from(w_bf16) | (u32::from(plus_one) << 1)
}
