//! AX8860P Neutron v7 linear matmul lowering rules and packing.

mod cost;
mod fold_time;
mod folds;
mod gemm;
mod matmul;
mod mix_rows;
pub mod monokernel;
#[cfg(test)]
mod ocm_test;
pub mod pack;
mod tiles;
pub mod tiling;
