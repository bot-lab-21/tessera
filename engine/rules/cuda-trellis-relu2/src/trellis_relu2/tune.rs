//! Tuning knobs for CUDA decode ReLU^2 rotated trellis MoE.

tessera_lower::knob_table! {
    kernel "picked_trellis_relu2_decode" as DecodeRelu2Tune;
    max_rows = 72, knob 1..=256;
    gen_max_rows = 72, knob 1..=256;
    gen_max_rows = 47, chip "sm_120";
    k2_max_rows_per_expert = 0, knob 0..=64;
    group_min_rows = 2, knob 2..=257;
    dual_ob_min_rows = 48, knob 1..=257;
    up_split_k = 0, knob 0..=8;
    dn_split_n_log2 = 0, knob 0..=3;
    dual_up, knob 0..=1, unset;
    evict, knob 0..=1, unset;
    bm, knob 4..=8, unset;
    k2_min_blocks, knob 1..=4, unset;
    k3_min_blocks, knob 1..=4, unset;
    gen_min_blocks, knob 1..=3, unset;
    group_min_blocks, knob 1..=8, unset;
    group_warps = 8, knob 1..=32;
    live_max_rows = 0, knob 0..=256;
    row_max_rows = 16, knob 0..=65536;
    row_group = 1, knob 0..=1;
    row_parts = 2, knob 1..=4;
    k2_gen_min_blocks, knob 1..=3, unset;
    fuse_mix = 1, knob 0..=1;
    k2_max_rows_per_expert = 9, chip "sm_121";
    evict = 1, rows 1..=4, chip "sm_121";
    k2_min_blocks = 2, rows 1..=4, chip "sm_121";
    evict = 1, rows 1..=4, chip "sm_120";
    gen_min_blocks = 3, chip "sm_120";
}
