//! Builds AX8860P kernels from `.axk` files for lowering rules.

mod kernel;
mod source;
mod steps;
#[cfg(any(test, feature = "testutil"))]
pub mod testutil;
mod time;

pub use kernel::{
    AxKernel, CaseKernel, KeptKernel, KeptOut, LACKS, LANES, fp32_flag, is_bf16, pick_cores,
};
pub use source::{Axk, Const};
pub use steps::{OCM_BYTES, Range, Steps, core_part, largest_tiles};
pub use time::{Part, Passes, case_cycles, load_cases, mean_cycles};

/// Shared `.axk` integer id helpers (`include "ids.axk"`).
pub const IDS_AXK: &str = include_str!("ids.axk");

/// Shared `.axk` u32/s32 conversion, flag, and floor-division helpers (`include "int_math.axk"`).
pub const INT_MATH_AXK: &str = include_str!("int_math.axk");

/// Loop over passes for [`Steps`] (`include "steps.axk"`).
pub const STEPS_AXK: &str = include_str!("steps.axk");
