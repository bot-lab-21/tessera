//! CUDA LM head picks, screened by an INT4 copy.

mod dualhead;
mod ec_mxfp8;
mod fp8_g128_mma;
mod gated_add_norm;
mod situ_act;
mod trellis_multi;

pub use dualhead::{
    SCREEN_KERNEL, SEED_KERNEL, merge_global_floor, rescore_needed, seed_floor_exact,
};

use tessera_device::module_text as kernel_text;
