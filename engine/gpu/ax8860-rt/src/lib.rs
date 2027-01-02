//! Shared AX8860P NPU driver and CMM allocator.

#[cfg(feature = "ax8860")]
pub(crate) mod axcl;
#[cfg(feature = "ax8860")]
pub mod ccl;
#[cfg(feature = "ax8860")]
pub mod driver;
#[cfg(feature = "ax8860")]
pub mod graph;
#[cfg(feature = "ax8860")]
pub mod program;
#[cfg(feature = "ax8860")]
mod queue;
#[cfg(feature = "ax8860")]
pub mod session;

#[cfg(all(test, feature = "ax8860"))]
mod axcl_test;
#[cfg(all(test, feature = "ax8860"))]
mod ccl_test;
#[cfg(all(test, feature = "ax8860"))]
mod driver_test;
#[cfg(all(test, feature = "ax8860"))]
mod program_test;
#[cfg(all(test, feature = "ax8860"))]
mod session_test;
