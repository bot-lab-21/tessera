//! AX8860P lowering rules for kept rows, rotary positions and attention.

use tessera_ax8860_axk::{IDS_AXK, INT_MATH_AXK};
use tessera_lower::{Load, Ops};

mod append;
mod attention;
mod cache_comp;
mod dual_attend;
mod group_index;
mod mla;
mod pool_kv;
mod qsa;
mod rope;
mod rope_adj;
mod rope_util;
mod sparse_index;

/// Keys of one attention product.
pub(crate) const PRODUCT_KEYS: usize = 128;
/// Bytes of one OCM beat.
pub(crate) const BEAT_BYTES: usize = 32;
/// Common `.axk` includes shared by attention kernels.
pub(crate) const ATTEND_INCLUDES: &[(&str, &str)] = &[
    ("ids.axk", IDS_AXK),
    ("attend_common.axk", include_str!("attend_common.axk")),
    ("int_math.axk", INT_MATH_AXK),
];

/// Cost model for one ragged attention launch.
pub(crate) fn attend_load(reads: Vec<f64>, trips: usize, cores: usize, written: usize) -> Load {
    Load {
        flight: BEAT_BYTES as f64,
        reads,
        trip: Ops {
            float: (4 * PRODUCT_KEYS) as f64,
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: trips as f64,
        group: 1,
        threads: cores,
        written: written as f64,
        ..Load::default()
    }
}
