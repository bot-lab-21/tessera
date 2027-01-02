//! AX8860P lowering rules for kept rows, rotary positions and attention.

use tessera_ax8860_axk::{IDS_AXK, INT_MATH_AXK};

mod append;
mod attention;
mod cache_comp;
mod chunk;
mod dual_attend;
mod group_index;
mod mla;
mod passes;
mod pool_kv;
mod qsa;
mod rope;
mod rope_adj;
mod rope_part;
mod rope_tail;
mod rope_util;
mod sparse_index;
mod tiles;

/// Keys of one attention product.
pub(crate) const PRODUCT_KEYS: usize = 128;
/// Bytes of one OCM beat.
pub(crate) const BEAT_BYTES: usize = 32;
/// Common `.axk` includes shared by attention kernels.
pub(crate) const ATTEND_INCLUDES: &[(&str, &str)] = &[
    ("ids.axk", IDS_AXK),
    ("byte_ids.axk", include_str!("byte_ids.axk")),
    ("tiles.axk", include_str!("tiles.axk")),
    ("attend_common.axk", include_str!("attend_common.axk")),
    ("int_math.axk", INT_MATH_AXK),
];
