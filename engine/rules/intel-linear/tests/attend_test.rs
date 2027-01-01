//! Intel Xe2 attention decode: `kpf` lowering and CPU numerics.

use tessera_intel_linear as _;
use tessera_intel_linear::testutil::repro::{
    check_dynamic_rows, check_invalid_dims, check_reduce_barrier,
};
use tessera_intel_linear::testutil::{check_attn_cpu, check_attn_kpf};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_run_device as _;

#[test]
fn kpf_lowers_entries() {
    check_attn_kpf();
}

#[test]
fn decode_cpu_reference() {
    check_attn_cpu(env!("CARGO_TARGET_TMPDIR").as_ref());
}

#[test]
fn reduce_barrier_reproducer() {
    check_reduce_barrier(env!("CARGO_TARGET_TMPDIR").as_ref());
}

#[test]
fn dynamic_rows_bound() {
    check_dynamic_rows();
}

#[test]
fn invalid_dims_decline() {
    check_invalid_dims();
}
