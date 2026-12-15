//! Distributed tree-verify fallback and multi-slot transition tests.

#[test]
fn tp_tree_fallback_sync() {
    tessera_speculate_cases::testing::dflash_tree::tp_tree_fallback_sync();
}

#[test]
fn slot_transition_nonzero_tree() {
    tessera_speculate_cases::testing::dflash_tree::slot_transition_nonzero_tree();
}
