//! CUDA MoE kernels: fused ReLU^2 trellis and picked MXFP4.

pub(crate) use tessera_cuda_trellis_moe::{scale_accepts, scale_elem_bytes};
pub(crate) use tessera_lower::plan_target;
use tessera_lower::{T, Tree};

tessera_automod::dir!("src", private, skip = ["picked_group"]);
pub mod picked_group;

/// Included text of the shared ReLU^2 helpers.
pub const RELU2_COMMON: (&str, &str) = ("relu2/common.cuh", include_str!("relu2/common.cuh"));
/// Included headers of the prefill kernel file.
pub(crate) const PREFILL_UTIL: &[(&str, &str)] =
    &[("a8.cuh", tessera_cuda_trellis_a8::A8_CUH), RELU2_COMMON];

/// Shifts of the 2-bit scale modes in kernel flags.
pub(crate) const R2_USU: u32 = 16;
pub(crate) const R2_USV: u32 = 18;
pub(crate) const R2_DSU: u32 = 20;
pub(crate) const R2_DSV: u32 = 16;

/// Flag bits of the stored form of scale leaf `t`.
pub(crate) fn scale_bits(tree: &Tree, t: T, shift: u32) -> u32 {
    tessera_cuda_trellis_moe::scale_mode(tree.node(t).form.name()) << shift
}

pub(crate) fn whole_experts(tree: &Tree, table: T, count: usize) -> usize {
    tree.share(table).map_or(count, |s| {
        if s.axis == 0 {
            s.whole
        } else {
            s.outer_axis.map_or(count, |[_, _, w]| w)
        }
    })
}
