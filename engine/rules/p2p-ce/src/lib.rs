//! Copy-Engine DMA collectives, pluggable wire codecs and grid sums.

mod arx_mhc;
#[cfg(test)]
mod arx_mhc_test;
mod ce;
mod ce_pipe;
#[cfg(test)]
mod ce_test;
pub mod grid;
mod p2p_mhc;
#[cfg(test)]
mod p2p_mhc_test;
pub mod p2p_util;
#[cfg(test)]
mod p2p_util_test;
mod sm_i8;
pub mod sums;
#[cfg(test)]
mod sums_test;
mod wire;

/// Shared FP4 E2M1 and FWHT-16 wire codec source.
pub const FP4_CODEC: &str = include_str!("fp4_codec.kernel");

pub use ce::{CeConfig, DEFAULT_MIN_BYTES, DEFAULT_RING_MIN_BYTES, P2pCe};
pub use p2p_mhc::{DEFAULT_MHC_ONE_MAX, P2pDev, P2pMhc, P2pMhcCfg};
pub use sm_i8::P2pSmI8;
