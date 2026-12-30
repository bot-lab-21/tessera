//! Sampling, spec-length drift, guided head and plan order checks.

use tessera_engine_cases::testing::{drift, guided_head, ranks_state, sampling};

/// One `#[test]` per list of shared check bodies.
macro_rules! checks {
    ($($name:ident => $($body:path),+;)*) => {$(
        #[test]
        fn $name() {
            $($body();)+
        }
    )*};
}

checks! {
    sampling_think_phase => sampling::run_sampling_checks;
    ds41_yoco_dspark_parity => guided_head::yoco_dspark_parity;
    dflash_adaptive_no_drift => drift::kimi_prose_calibration, drift::kimi_concave_no_drift;
    guided_head_ranks => guided_head::guided_head_ranks, guided_head::guided_head_cuda;
    glm54_split_phased => ranks_state::glm54_split_phased;
}
