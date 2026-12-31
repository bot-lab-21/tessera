//! Metal 4 picked-group trellis rules. Linking registers them.

mod pg_group;
mod pg_meta;
mod pg_rule;
mod pg_split;

use std::sync::OnceLock;
use tessera_lower::Source;
use tessera_metal_trellis::{DECODE_SRC, METAL_SRC, PICKED_SRC, TENSOR_SRC};

const PG_BASE_METAL: &str = include_str!("trellis_pg_base.metal");
const PG_TX_METAL: &str = include_str!("trellis_pg_tx.metal");
const PG_SG_METAL: &str = include_str!("trellis_pg_sg.metal");
const PG_EXT_METAL: &str = include_str!("trellis_pg_ext.metal");
const PG_GU_METAL: &str = include_str!("trellis_pg_gu.metal");
const PG_SPLIT_METAL: &str = include_str!("trellis_pg_split.metal");

/// Plain Metal source for compact grouped pre-turn.
pub(crate) fn turn_source(entry: &'static str) -> Source {
    static TEXT: OnceLock<String> = OnceLock::new();
    let src = TEXT.get_or_init(|| [DECODE_SRC, METAL_SRC, PICKED_SRC].join("\n"));
    Source::metal(src, entry)
}

/// Metal 4 source for picked-group tensor-op decode.
pub(crate) fn tx_source(entry: &'static str) -> Source {
    static TEXT: OnceLock<String> = OnceLock::new();
    let src = TEXT.get_or_init(|| {
        [
            DECODE_SRC,
            METAL_SRC,
            PICKED_SRC,
            TENSOR_SRC,
            PG_BASE_METAL,
            PG_TX_METAL,
            PG_SG_METAL,
            PG_EXT_METAL,
            PG_GU_METAL,
        ]
        .join("\n")
    });
    Source::metal(src, entry)
}

/// Metal 4 source with split-NR pure-NAX and scalar PSOs.
pub(crate) fn split_source(entry: &'static str) -> Source {
    static TEXT: OnceLock<String> = OnceLock::new();
    let src = TEXT.get_or_init(|| {
        [
            DECODE_SRC,
            METAL_SRC,
            PICKED_SRC,
            TENSOR_SRC,
            PG_BASE_METAL,
            PG_TX_METAL,
            PG_SG_METAL,
            PG_EXT_METAL,
            PG_GU_METAL,
            PG_SPLIT_METAL,
        ]
        .join("\n")
    });
    Source::metal(src, entry)
}
