//! CUDA multi-stream mHC and wide-residual lowering rules.

#[cfg(test)]
mod bounds_test;
mod gdp_gates;
mod mhc;
mod mhc_post_rms;
mod mm_bf16_narrow;
mod norm_gate;
mod wide_mx8;
mod wide_residual;

pub use wide_mx8::wide_norm_fold;

tessera_lower::kernel_header!("cuda-mhc", "mhc_common.cuh");
tessera_lower::kernel_header!("cuda-mhc", "wide_common.cuh");

/// Shared 4-stream mHC CUDA device helpers header.
pub const MHC_COMMON: &str = include_str!("mhc_common.cuh");

pub(crate) use tessera_device::{
    bf16_mask, flag_bf16, flag_bytes, form_bf16, kernel_file, module_text as kernel_text,
    with_cuda_define,
};
pub(crate) use tessera_lower::plan_target;
