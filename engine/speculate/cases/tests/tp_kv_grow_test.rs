//! 2-rank collective speculative KV growth tests.

use tessera_speculate_cases::testing::{
    ranks_core, tp_dfly_edge, tp_kv_grow, tp_kv_proto, tp_rank_abort, tp_solo_edge,
};

macro_rules! kv_cases {
    ($($mod:ident :: $name:ident),* $(,)?) => {
        $(#[test] fn $name() { $mod::$name(); })*
    };
}

kv_cases! {
    tp_kv_grow::tp_dflash_collective_grow,
    tp_kv_grow::tp_busy_cap_active,
    tp_kv_grow::tp_short_then_long,
    tp_kv_grow::tp_mtp_collective_grow,
    tp_kv_grow::tp_mtp_target_oom,
    tp_kv_grow::tp_dfly_collective_grow,
    tp_kv_proto::tp_mixed_layout,
    tp_kv_proto::tp_peer_rollback,
    tp_kv_proto::tp_rollback_inconsistent,
    tp_kv_proto::tp_peer_min_shrink,
    tp_kv_proto::tp_open_pool_mismatch,
    tp_kv_proto::tp_open_tier_mismatch,
    tp_kv_proto::tp_unranked_required_cap,
    tp_kv_grow::dfly_capped_target_open,
    tp_kv_grow::dual_open_rejects_tiered,
    tp_kv_grow::tp_open_asym_err,
    tp_solo_edge::dfly_dense_target_peer,
    tp_solo_edge::unranked_defer_mid_grow,
    tp_kv_proto::tp_dflash_spec_boundary,
    tp_kv_proto::tp_dual_selector_slots,
    tp_kv_proto::tp_dfly_reuse_mismatch,
    tp_kv_proto::tp_dfly_visual_replay,
    tp_kv_proto::tp_mtp_paused_headroom,
    tp_dfly_edge::dfly_capped_fits_final,
    tp_dfly_edge::dfly_peer_larger_context,
    tp_dfly_edge::dfly_batch_chunks_ctx,
    tp_dfly_edge::dfly_chunk_feed_tail,
    tp_dfly_edge::dflash_rejects_shared,
    tp_dfly_edge::tp_prep_vote_paths,
    tp_dfly_edge::solo_rejects_shared,
    tp_dfly_edge::tp_overlap_and_layout,
    tp_dfly_edge::tp_open_early_err,
    tp_dfly_edge::solo_mtp_prompt_cap,
    tp_dfly_edge::tp_submit_fail_sync,
    tp_dfly_edge::tp_dfly_solo_visual,
    tp_dfly_edge::solo_target_tiered,
    tp_dfly_edge::tp_solo_cfg_agree,
    tp_dfly_edge::tp_solo_preflight,
    tp_solo_edge::tp_local_drafter_mismatch,
    tp_solo_edge::tp_solo_asym_tiered,
    tp_solo_edge::tp_dual_mode_tokens,
    tp_solo_edge::tp_solo_large_chunk,
    tp_solo_edge::tp_local_ttt_mismatch,
    tp_solo_edge::tp_local_mtp_mismatch,
    tp_solo_edge::tp_solo_bad_taps,
    tp_solo_edge::tp_solo_bad_markers,
    tp_solo_edge::tp_local_dflash_overbudget,
    tp_solo_edge::tp_solo_vocab_mismatch,
    tp_solo_edge::tp_local_proposal_diverge,
    tp_solo_edge::tp_solo_oob_knobs,
    tp_solo_edge::tp_solo_anchor_diverge,
    tp_solo_edge::tp_batch_vocab_mismatch,
    tp_solo_edge::tp_tree_missing_role,
    tp_solo_edge::tp_tree_unsynced_lead,
    tp_solo_edge::tp_tree_width_mismatch,
    tp_solo_edge::tp_dflash_anchor_diverge,
    tp_solo_edge::tp_tree_ple_port,
    tp_solo_edge::tp_slot_split_diverge,
    tp_solo_edge::tp_sliced_ple_port,
    tp_rank_abort::tp_rank_fit_u32,
    tp_rank_abort::tp_drafter_sums_first,
    tp_rank_abort::tp_agree_bytes_fit,
    tp_rank_abort::tp_dfly_short_ids,
    tp_rank_abort::tp_batch_d2t_cap,
    tp_rank_abort::tp_ctrl_abort_edges,
    tp_rank_abort::stage_owned_budget,
    tp_rank_abort::bounded_taps_and_err,
    tp_rank_abort::ready_waits_for_ranks,
    ranks_core::ranks_match_one,
    ranks_core::ranks_share_pages,
    ranks_core::split_batch_matches_one,
    ranks_core::zigzag_matches_one,
    ranks_core::own_rows_matches_one,
    ranks_core::tapped_own_rows,
}

#[test]
fn edited_launch_tp() {
    tp_rank_abort::edited_launch_tp();
    // Disk codec rejects trailing bytes and Head::Edited prefixes.
    let keys = tessera_kv::page_keys([7, 9], &[1, 2, 3, 4], 4);
    let mut frame = tessera_kv::DiskMsg::Prefix(keys.clone()).encode();
    assert!(
        matches!(tessera_kv::decode_msg(&frame), Some(tessera_kv::DiskMsg::Prefix(k)) if k == keys)
    );
    frame.push(0);
    assert!(tessera_kv::decode_msg(&frame).is_none());
    let edited: Vec<u8> = [3u32, 1, 1, 0, 0, 0, 3, 0, 1, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    assert!(tessera_kv::decode_msg(&edited).is_none());
}
