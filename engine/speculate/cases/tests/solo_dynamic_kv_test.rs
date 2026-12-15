//! Regression tests for solo speculative dynamic KV pool growth.

use tessera_speculate_cases::testing::dfly_dynamic_kv as dfly_checks;
use tessera_speculate_cases::testing::solo_dynamic_kv as checks;

macro_rules! check {
    ($mod:ident : $($name:ident),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                $mod::$name();
            }
        )*
    };
}

check!(
    checks:
    solo_dflash_grows,
    solo_mtp_dual_grow,
    solo_dfly_grows,
    solo_guided_grows,
    solo_fixed_oom_cap,
    solo_resets_slot0,
    solo_tp_grows,
    solo_tp_paged_drafter,
);

check!(
    dfly_checks:
    tp_warm_mismatch,
    dfly_verify_reserves,
    dfly_unequal_peer,
    tp_rollback_slot_order,
    tp_reuse_rollback,
    dfly_prefill_no_leak,
);
