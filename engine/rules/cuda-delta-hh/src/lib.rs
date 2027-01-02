//! CUDA and ROCm multi-Householder delta kernels and rules.

mod delta_hh;
mod delta_hh_co;
mod delta_hh_wy;

tessera_lower::kernel_header!("cuda-delta-hh", "delta_hh_co_common.cuh");

pub(crate) const CO_LOCAL: &[(&str, &str)] = &[(
    "delta_hh_co_common.cuh",
    include_str!("delta_hh_co_common.cuh"),
)];

use tessera_device::module_text as kernel_text;
use tessera_lower::form::Load as Stored;
use tessera_lower::{T, Tree};

/// Kept-state format code: 0=f32, 1=bf16, 2=f16.
pub(crate) fn state_fmt(_tree: &Tree, _state: Option<(u32, [T; 2])>) -> u8 {
    0
}

/// Checks whether a kept-state input form matches `state_fmt`.
pub(crate) fn accepts_state(fmt: u8, form: &dyn Stored) -> bool {
    match fmt {
        1 => form.name() == "bf16",
        2 => form.name() == "f16",
        _ => form.name() == "f32",
    }
}
