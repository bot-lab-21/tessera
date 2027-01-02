//! Stateless P2P scheduling, peer residency, and consumer helpers.

use tessera_gpukit::device::Device;
use tessera_mem::DType;
use tessera_run::HcPostSum;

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

/// Wire id: 0 f32, 1 bf16, 2 f16, 3 fp8.
pub fn wire_code(wire: DType) -> usize {
    match wire {
        DType::Bf16 => 1,
        DType::F16 => 2,
        DType::Fp8 => 3,
        _ => 0,
    }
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

/// Norm launch flags: bit 0 `w_bf16`, bit 1 `plus_one`.
pub fn norm_flags(w_bf16: bool, plus_one: bool) -> u32 {
    u32::from(w_bf16) | (u32::from(plus_one) << 1)
}
