//! Builds AX8860P kernels from `.axk` files for lowering rules.

mod kernel;
mod source;
#[cfg(any(test, feature = "testutil"))]
pub mod testutil;
mod time;

pub use kernel::{AxKernel, KeptKernel, KeptOut, LACKS, fp32_flag, is_bf16, pick_cores};
pub use source::{Axk, Const};

/// Shared `.axk` integer id helpers (`include "ids.axk"`).
pub const IDS_AXK: &str = include_str!("ids.axk");

/// Shared `.axk` u32/s32 conversion, flag, and floor-division helpers (`include "int_math.axk"`).
pub const INT_MATH_AXK: &str = include_str!("int_math.axk");
