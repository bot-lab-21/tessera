//! Device argument layout and sizing for fused P2P+mHC.

use tessera_run::MhcSum;
use tessera_run::fuse::MhcKind;

/// Shared cooperative 4-stream mHC epilogue CUDA header.
pub(crate) const MHC_EPILOGUE: &str = include_str!("arx_mhc_epilogue.cuh");

/// Device-side argument block matching `arx::MhcArgs` in `p2p_mhc.cu`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct MhcDevArgs {
    pub(crate) ptrs: [u64; 20],
    pub(crate) cfg: [u32; 18],
}

impl MhcDevArgs {
    /// Builds `MhcDevArgs` from transport headers and `MhcSum`.
    pub(crate) fn from_sum(
        head: [u64; 6],
        a: &MhcSum,
        (sc_p, timeout): (u64, u64),
        (step_r, sc_tiles): (u32, u32),
        rank_cfg: [u32; 3],
    ) -> Self {
        Self {
            ptrs: [
                head[0],
                head[1],
                head[2],
                head[3],
                head[4],
                head[5],
                a.from,
                a.hyper,
                a.post,
                a.comb_t,
                a.w,
                a.scale,
                a.base,
                a.pre_sc,
                a.pre_gain,
                a.out_pre,
                a.out_proj,
                a.out_hyper,
                sc_p,
                timeout,
            ],
            cfg: [
                a.rows as u32,
                a.dim as u32,
                step_r,
                sc_tiles,
                a.scale_post.to_bits(),
                u32::from(a.fused),
                a.sh_iters,
                a.sh_eps.to_bits(),
                a.sh_stride,
                a.sh_off,
                a.rms_eps.to_bits(),
                a.pre_hc_eps.to_bits(),
                a.pre_norm_eps.to_bits(),
                a.pre_stride,
                a.mask,
                rank_cfg[0],
                rank_cfg[1],
                rank_cfg[2],
            ],
        }
    }
}

/// Raw byte view of `MhcDevArgs` for kernel launch submission.
pub(crate) fn mhc_dev_bytes(a: &MhcDevArgs) -> &[u8] {
    let sz = size_of::<MhcDevArgs>();
    unsafe { std::slice::from_raw_parts(std::ptr::from_ref(a).cast(), sz) }
}

/// Whether two half-open byte intervals do not overlap.
pub(crate) fn ranges_disjoint(a: u64, al: u64, b: u64, bl: u64) -> bool {
    (a <= b && al <= b - a) || (b <= a && bl <= a - b)
}

/// Internal split-K scratch bytes needed for `cap` cooperative CTAs.
pub(crate) fn mhc_scratch_bytes(cap: u32) -> usize {
    let c = cap as usize;
    let off_cnt = c * 2 * 448 * 4 + c * 2 * 16 * 4;
    ((off_cnt + c * 2 * 4 + 15) & !15) + c * 2 * 8 + 16
}

/// Cooperative CTA count for a fused P2P+mHC launch.
pub(crate) fn mhc_grid(kind: MhcKind, rows: usize, dim: usize, units: u32, max_cap: u32) -> u32 {
    if kind == MhcKind::PostMix {
        let bpr = (dim >> 3).div_ceil(256).max(1);
        return ((rows * bpr) as u32).clamp(1, max_cap.min(units));
    }
    let n_tiles = (rows as u32).div_ceil(16).max(1);
    let active = n_tiles.min(units);
    let ks = if n_tiles < units {
        (units / active).min((dim / 128) as u32).max(1)
    } else {
        1
    };
    (active * ks).clamp(1, units)
}
