//! The JSON lowering cases in `tests/cases`.

use tessera_attention as _;
use tessera_cuda_delta as _;
use tessera_cuda_delta_hh as _;
use tessera_kernels as _;

use tessera_lower::Backend;
use tessera_rule_cases::testing::{cases_dir, check_dir, gpu_runs, visible};

#[test]
fn cases_match() {
    // check_dir runs live parity whenever CUDA is picked.
    if gpu_runs(Backend::Cuda).is_some_and(|s| !visible(&s)) {
        return;
    }
    check_dir(
        &cases_dir(env!("CARGO_MANIFEST_DIR")),
        &["cuda_delta", "cuda_delta_wy", "cuda_ssm"],
    );
}
