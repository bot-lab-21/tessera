//! Builds AX8860P kernels from `.axk` files for lowering rules.

mod kernel;
mod source;
#[cfg(any(test, feature = "testutil"))]
pub mod testutil;

pub use kernel::{AxKernel, LACKS, is_bf16};
pub use source::Axk;
