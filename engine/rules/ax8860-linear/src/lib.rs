//! AX8860P Neutron v7 linear matmul lowering rules and packing.

mod cost;
mod gemm;
mod matmul;
mod mix_rows;
pub mod monokernel;
#[cfg(test)]
mod ocm_test;
pub mod pack;
pub mod tiling;
