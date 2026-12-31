//! Entry names and layouts for grouped Metal 4 decode.

use crate::pg_rule::PgTune;
use tessera_linear::io::{BLOCK, THREADS};
use tessera_lower::Tree;

/// Group memory for double-buffered `KC=32, WS=32` decode.
const DB32_SMEM: usize = 2 * 128 * 32 * 2;
/// Group memory for single-buffered `KC=32, WS=40` decode.
const DENSE_FAST_SMEM: usize = 128 * 40 * 2;
/// Group memory for double-buffered `KC=16, WS=24` decode.
const KC16_SMEM: usize = 2 * 128 * 24 * 2;
/// Group memory for hybrid grouped tensor-op decode (`BM=16`).
const PG16_TX_SMEM: usize = (16 * 128 + 128 * 32) * 2;
/// Group memory for hybrid grouped tensor-op decode (`BM=32`).
const PG32_TX_SMEM: usize = (32 * 128 + 128 * 32) * 2;
/// Group memory for 10 KB hybrid grouped decode (`BM=8`).
const PG8_S10_SMEM: usize = (8 * 32 + 128 * 32) * 2;
/// Group memory for 10 KB hybrid grouped decode (`BM=16`).
const PG16_S10_SMEM: usize = (16 * 32 + 128 * 32) * 2;
/// Group memory for 10 KB hybrid grouped decode (`BM=32`).
const PG32_S10_SMEM: usize = (32 * 32 + 128 * 32) * 2;
/// Group memory for double-buffered hybrid grouped decode (`BM=32`).
const PG32_DB_SMEM: usize = 2 * PG32_S10_SMEM;
/// Output staging bytes for scalar `nr <= 3` non-split decode.
pub(crate) const PG_SWIZ_TX_SMEM: usize = 3 * BLOCK * 4;

/// Row-aware `pg_ws32` default on `g17d` (`w40` below `pg_ws32_max_rows`).
pub(crate) fn pg_ws32_for(tune: PgTune<'_>, tree: &Tree, rows: usize) -> u8 {
    let lim = tune.pg_ws32_max_rows();
    tune.pg_ws32(|| {
        if tree.chip == "applegpu_g17d" && rows < lim {
            4
        } else {
            tune.pg_ws32_hi().unwrap_or(1)
        }
    }) as u8
}

/// Active `pg_tx_bm` with optional high-row `BM = 64` promotion.
pub(crate) fn pg_bm_for(tune: PgTune<'_>, rows: usize, bits: u32) -> Option<usize> {
    let raw = tune.pg_tx_bm();
    let bm = if raw == 32
        && tune.pg_bm64_min_rows() > 0
        && rows >= tune.pg_bm64_min_rows()
        && bits == 6
        && tune.pg_tx_s10() == 5
    {
        64
    } else {
        raw
    };
    match bm {
        8 => Some(8),
        16 => Some(16),
        32 => Some(32),
        64 if bits == 6 && tune.pg_tx_s10() == 5 => Some(64),
        64 => Some(32),
        _ => None,
    }
}

/// Whether split-nr dual-PSO decode applies for `(bm, s10, swiz4)`.
pub(crate) fn pg_split_on(bm: usize, s10: u8, swiz4: bool, on: bool) -> bool {
    on && matches!(bm, 16 | 32 | 64) && s10 == 5 && !swiz4
}

/// Grouping order for split-nr (`5` lpt4, `6` adaptive lpts).
pub(crate) fn pg_split_order(lpt: usize) -> u8 {
    if lpt == 3 { 6 } else { 5 }
}

/// Normalized `pg_tx_s10` mode for tile height `bm` and width `bits`.
pub(crate) fn pg_tx_mode(bm: usize, bits: u32, s10: u8) -> u8 {
    match (bm, bits, s10) {
        (32, 6, 4..=5) => s10,
        (16 | 64, 6, 5) => 5,
        (_, _, 4..) => 1,
        (8, ..) => s10.clamp(1, 3),
        _ => s10.min(1),
    }
}

/// Whether `nr == 4` scalar swiz applies for `(bm, s10, ws32)`.
pub(crate) fn pg_swiz4_on(bm: usize, s10: u8, ws32: u8, on: bool) -> bool {
    on && bm == 32 && s10 == 5 && matches!(ws32, 5 | 6)
}

/// Threadgroup width for `s10 = 5` grouped k3 decode.
pub(crate) fn pg_sg_threads(bm: usize, split: bool, ws32: u8) -> usize {
    if (split && matches!(ws32, 3 | 7 | 9 | 11)) || (!split && ws32 == 7 && bm <= 32) {
        128
    } else {
        THREADS
    }
}

/// Output columns per threadgroup for `s10 = 5` grouped k3 decode.
pub(crate) fn pg_sg_nblk(split: bool, ws32: u8) -> usize {
    if split && matches!(ws32, 3 | 7 | 9 | 11) {
        64
    } else {
        BLOCK
    }
}

fn pg_ws_row(ws32: u8, swiz4: bool) -> usize {
    match (ws32, swiz4) {
        (5, true) => 12,
        (6, true) => 13,
        (w, _) if w <= 11 => w as usize,
        _ => 4,
    }
}

/// Kernel name base for `s10 = 5` `ws32` variants.
pub(crate) fn pg_ws_name(ws32: u8, swiz4: bool, kind: u8) -> &'static str {
    #[rustfmt::skip]
    const TABLE: [[&str; 2]; 14] = [
        ["picked_metal_pgtx_sk_t", "picked_metal_pgtx_t"],
        ["picked_metal_pgtx_sk_s16_t", "picked_metal_pgtx_s16_t"],
        ["picked_metal_pgtx_sk_s10_t", "picked_metal_pgtx_s10_t"],
        ["picked_metal_pgtx_sk_bn64_t", "picked_metal_pgtx_s10_t"],
        ["picked_metal_pgtx_sk_w40_t", "picked_metal_pgtx_w40_t"],
        ["picked_metal_pgtx_sk_s16p_t", "picked_metal_pgtx_s16p_t"],
        ["picked_metal_pgtx_sk_w40p_t", "picked_metal_pgtx_w40p_t"],
        ["picked_metal_pgtx_sk_bn64p_t", "picked_metal_pgtx_sg4w40_t"],
        ["picked_metal_pgtx_sk_kc16_t", "picked_metal_pgtx_kc16_t"],
        ["picked_metal_pgtx_sk_bn64p_t", "picked_metal_pgtx_w40p_t"],
        ["picked_metal_pgtx_sk_s10p_t", "picked_metal_pgtx_s10p_t"],
        ["picked_metal_pgtx_sk_bn64r_t", "picked_metal_pgtx_s10p_t"],
        ["picked_metal_pgtx_sk_s16p4_t", "picked_metal_pgtx_s16p4_t"],
        ["picked_metal_pgtx_sk_w40p4_t", "picked_metal_pgtx_w40p4_t"],
    ];
    TABLE[pg_ws_row(ws32, swiz4)][kind as usize]
}

/// Group memory for a normalized `pg_tx_mode`.
pub(crate) fn pg_tx_smem(bm: usize, s10: u8, ws32: u8, split: bool) -> usize {
    match (bm, s10) {
        (8, _) => PG8_S10_SMEM,
        (16, 0) => PG16_TX_SMEM,
        (32, 0) => PG32_TX_SMEM,
        (64, 5) => match ws32 {
            1 | 2 | 5 | 8 => DB32_SMEM,
            10 | 11 => DENSE_FAST_SMEM,
            3 | 7 | 9 if split => DENSE_FAST_SMEM,
            3 | 7 => DB32_SMEM,
            _ => PG32_DB_SMEM,
        },
        (16 | 32, 5) => match ws32 {
            1 | 5 => DB32_SMEM,
            2 | 3 | 7 | 10 | 11 => DENSE_FAST_SMEM,
            9 if split => DENSE_FAST_SMEM,
            8 => KC16_SMEM,
            _ => PG32_DB_SMEM,
        },
        (32, 4) => PG32_DB_SMEM,
        (16, _) => PG16_S10_SMEM,
        _ => PG32_S10_SMEM,
    }
}

// Per-variant `s10 = 5` entries: `[sksg, txsg]`.
#[rustfmt::skip]
const PG16_K3: [[&str; 2]; 12] = [
    ["tm_pg16sksg_k3_t", "tm_pg16txsg_k3_t"],
    ["tm_pg16sksg_s16_k3_t", "tm_pg16txsg_s16_k3_t"],
    ["tm_pg16sksg_s10_k3_t", "tm_pg16txsg_s10_k3_t"],
    ["tm_pg16sksg_bn64_k3_t", "tm_pg16txsg_s10_k3_t"],
    ["tm_pg16sksg_w40_k3_t", "tm_pg16txsg_w40_k3_t"],
    ["tm_pg16sksg_s16p_k3_t", "tm_pg16txsg_s16p_k3_t"],
    ["tm_pg16sksg_w40p_k3_t", "tm_pg16txsg_w40p_k3_t"],
    ["tm_pg16sksg_bn64p_k3_t", "tm_pg16txsg_sg4w40_k3_t"],
    ["tm_pg16sksg_kc16_k3_t", "tm_pg16txsg_kc16_k3_t"],
    ["tm_pg16sksg_bn64p_k3_t", "tm_pg16txsg_w40p_k3_t"],
    ["tm_pg16sksg_s10p_k3_t", "tm_pg16txsg_s10p_k3_t"],
    ["tm_pg16sksg_bn64r_k3_t", "tm_pg16txsg_s10p_k3_t"],
];

#[rustfmt::skip]
const PG32_K3: [[&str; 2]; 14] = [
    ["tm_pg32sksg_k3_t", "tm_pg32txsg_k3_t"],
    ["tm_pg32sksg_s16_k3_t", "tm_pg32txsg_s16_k3_t"],
    ["tm_pg32sksg_s10_k3_t", "tm_pg32txsg_s10_k3_t"],
    ["tm_pg32sksg_bn64_k3_t", "tm_pg32txsg_s10_k3_t"],
    ["tm_pg32sksg_w40_k3_t", "tm_pg32txsg_w40_k3_t"],
    ["tm_pg32sksg_s16p_k3_t", "tm_pg32txsg_s16p_k3_t"],
    ["tm_pg32sksg_w40p_k3_t", "tm_pg32txsg_w40p_k3_t"],
    ["tm_pg32sksg_bn64p_k3_t", "tm_pg32txsg_sg4w40_k3_t"],
    ["tm_pg32sksg_kc16_k3_t", "tm_pg32txsg_kc16_k3_t"],
    ["tm_pg32sksg_bn64p_k3_t", "tm_pg32txsg_w40p_k3_t"],
    ["tm_pg32sksg_s10p_k3_t", "tm_pg32txsg_s10p_k3_t"],
    ["tm_pg32sksg_bn64r_k3_t", "tm_pg32txsg_s10p_k3_t"],
    ["tm_pg32sksg_s16p4_k3_t", "tm_pg32txsg_s16p4_k3_t"],
    ["tm_pg32sksg_w40p4_k3_t", "tm_pg32txsg_w40p4_k3_t"],
];

fn pg_s10_k3(bm: usize, ws32: u8, swiz4: bool, kind: usize) -> &'static str {
    match bm {
        16 => PG16_K3[pg_ws_row(ws32, false)][kind],
        64 => {
            #[rustfmt::skip]
            const PG64: [[&str; 2]; 6] = [
                ["tm_pg64sksg_s16p_k3_t", "tm_pg64txsg_s16p_k3_t"],
                ["tm_pg64sksg_bn64p_k3_t", "tm_pg64txsg_s16p_k3_t"],
                ["tm_pg64sksg_w40p_k3_t", "tm_pg64txsg_w40p_k3_t"],
                ["tm_pg64sksg_bn64p_k3_t", "tm_pg64txsg_w40p_k3_t"],
                ["tm_pg64sksg_s10p_k3_t", "tm_pg64txsg_s10p_k3_t"],
                ["tm_pg64sksg_bn64r_k3_t", "tm_pg64txsg_s10p_k3_t"],
            ];
            let r = match ws32 {
                1 | 2 | 5 | 8 => 0,
                3 | 7 => 1,
                9 => 3,
                10 => 4,
                11 => 5,
                _ => 2,
            };
            PG64[r][kind]
        }
        _ => PG32_K3[pg_ws_row(ws32, swiz4)][kind],
    }
}

/// Kernel name base for pure-NAX `nr >= 4` `ws32` variants.
pub(crate) fn pg_nax_name(ws32: u8, kind: u8) -> &'static str {
    #[rustfmt::skip]
    const TABLE: [[&str; 2]; 12] = [
        ["picked_metal_pgtx_sk_nax_t", "picked_metal_pgtx_nax_t"],
        ["picked_metal_pgtx_sk_s16_nax_t", "picked_metal_pgtx_s16_nax_t"],
        ["picked_metal_pgtx_sk_s10_nax_t", "picked_metal_pgtx_s10_nax_t"],
        ["picked_metal_pgtx_sk_bn64_nax_t", "picked_metal_pgtx_s10_nax_t"],
        ["picked_metal_pgtx_sk_w40_nax_t", "picked_metal_pgtx_w40_nax_t"],
        ["picked_metal_pgtx_sk_s16p_nax_t", "picked_metal_pgtx_s16p_nax_t"],
        ["picked_metal_pgtx_sk_w40p_nax_t", "picked_metal_pgtx_w40p_nax_t"],
        ["picked_metal_pgtx_sk_bn64p_nax_t", "picked_metal_pgtx_sg4w40_nax_t"],
        ["picked_metal_pgtx_sk_kc16_nax_t", "picked_metal_pgtx_kc16_nax_t"],
        ["picked_metal_pgtx_sk_bn64p_nax_t", "picked_metal_pgtx_w40p_nax_t"],
        ["picked_metal_pgtx_sk_s10p_nax_t", "picked_metal_pgtx_s10p_nax_t"],
        ["picked_metal_pgtx_sk_bn64p_nax_t", "picked_metal_pgtx_s10p_nax_t"],
    ];
    TABLE[pg_ws_row(ws32, false)][kind as usize]
}

/// Kernel name base for scalar `nr <= 3` split-nr variants.
pub(crate) fn pg_swiz_name(bm: usize, ws32: u8, split: bool) -> &'static str {
    if split {
        if matches!(ws32, 3 | 7 | 9 | 11) {
            "picked_metal_pgtx_sk_swiz_bn64_t"
        } else {
            "picked_metal_pgtx_sk_swiz_t"
        }
    } else if ws32 == 7 && bm <= 32 {
        "picked_metal_pgtx_swiz_sg4_t"
    } else {
        "picked_metal_pgtx_swiz_t"
    }
}

/// Entry name for pure-NAX `nr >= 4` grouped k3 decode.
pub(crate) fn pg_nax_entry(bm: usize, ws32: u8, kind: usize) -> &'static str {
    #[rustfmt::skip]
    const PG16_NAX: [[&str; 2]; 12] = [
        ["tm_pg16sksg_nax_k3_t", "tm_pg16txsg_nax_k3_t"],
        ["tm_pg16sksg_s16_nax_k3_t", "tm_pg16txsg_s16_nax_k3_t"],
        ["tm_pg16sksg_s10_nax_k3_t", "tm_pg16txsg_s10_nax_k3_t"],
        ["tm_pg16sksg_bn64_nax_k3_t", "tm_pg16txsg_s10_nax_k3_t"],
        ["tm_pg16sksg_w40_nax_k3_t", "tm_pg16txsg_w40_nax_k3_t"],
        ["tm_pg16sksg_s16p_nax_k3_t", "tm_pg16txsg_s16p_nax_k3_t"],
        ["tm_pg16sksg_w40p_nax_k3_t", "tm_pg16txsg_w40p_nax_k3_t"],
        ["tm_pg16sksg_bn64p_nax_k3_t", "tm_pg16txsg_sg4w40_nax_k3_t"],
        ["tm_pg16sksg_kc16_nax_k3_t", "tm_pg16txsg_kc16_nax_k3_t"],
        ["tm_pg16sksg_bn64p_nax_k3_t", "tm_pg16txsg_w40p_nax_k3_t"],
        ["tm_pg16sksg_s10p_nax_k3_t", "tm_pg16txsg_s10p_nax_k3_t"],
        ["tm_pg16sksg_bn64p_nax_k3_t", "tm_pg16txsg_s10p_nax_k3_t"],
    ];
    #[rustfmt::skip]
    const PG32_NAX: [[&str; 2]; 12] = [
        ["tm_pg32sksg_nax_k3_t", "tm_pg32txsg_nax_k3_t"],
        ["tm_pg32sksg_s16_nax_k3_t", "tm_pg32txsg_s16_nax_k3_t"],
        ["tm_pg32sksg_s10_nax_k3_t", "tm_pg32txsg_s10_nax_k3_t"],
        ["tm_pg32sksg_bn64_nax_k3_t", "tm_pg32txsg_s10_nax_k3_t"],
        ["tm_pg32sksg_w40_nax_k3_t", "tm_pg32txsg_w40_nax_k3_t"],
        ["tm_pg32sksg_s16p_nax_k3_t", "tm_pg32txsg_s16p_nax_k3_t"],
        ["tm_pg32sksg_w40p_nax_k3_t", "tm_pg32txsg_w40p_nax_k3_t"],
        ["tm_pg32sksg_bn64p_nax_k3_t", "tm_pg32txsg_sg4w40_nax_k3_t"],
        ["tm_pg32sksg_kc16_nax_k3_t", "tm_pg32txsg_kc16_nax_k3_t"],
        ["tm_pg32sksg_bn64p_nax_k3_t", "tm_pg32txsg_w40p_nax_k3_t"],
        ["tm_pg32sksg_s10p_nax_k3_t", "tm_pg32txsg_s10p_nax_k3_t"],
        ["tm_pg32sksg_bn64p_nax_k3_t", "tm_pg32txsg_s10p_nax_k3_t"],
    ];
    #[rustfmt::skip]
    const PG64_NAX: [[&str; 2]; 6] = [
        ["tm_pg64sksg_s16p_nax_k3_t", "tm_pg64txsg_s16p_nax_k3_t"],
        ["tm_pg64sksg_bn64p_nax_k3_t", "tm_pg64txsg_s16p_nax_k3_t"],
        ["tm_pg64sksg_w40p_nax_k3_t", "tm_pg64txsg_w40p_nax_k3_t"],
        ["tm_pg64sksg_bn64p_nax_k3_t", "tm_pg64txsg_w40p_nax_k3_t"],
        ["tm_pg64sksg_s10p_nax_k3_t", "tm_pg64txsg_s10p_nax_k3_t"],
        ["tm_pg64sksg_bn64p_nax_k3_t", "tm_pg64txsg_s10p_nax_k3_t"],
    ];
    match bm {
        16 => PG16_NAX[pg_ws_row(ws32, false)][kind],
        64 => {
            let r = match ws32 {
                1 | 2 | 5 | 8 => 0,
                3 | 7 => 1,
                9 => 3,
                10 => 4,
                11 => 5,
                _ => 2,
            };
            PG64_NAX[r][kind]
        }
        _ => PG32_NAX[pg_ws_row(ws32, false)][kind],
    }
}

/// Entry name for scalar `nr <= 3` grouped k3 decode.
pub(crate) fn pg_swiz_entry(bm: usize, ws32: u8, split: bool) -> &'static str {
    let narrow = if split {
        matches!(ws32, 3 | 7 | 9 | 11)
    } else {
        ws32 == 7 && bm <= 32
    };
    #[rustfmt::skip]
    const PG16: [[&str; 2]; 2] = [
        ["tm_pg16sksg_swiz_k3_t", "tm_pg16txsg_swiz_k3_t"],
        ["tm_pg16sksg_swiz_bn64_k3_t", "tm_pg16txsg_swiz_sg4_k3_t"],
    ];
    #[rustfmt::skip]
    const PG32: [[&str; 2]; 2] = [
        ["tm_pg32sksg_swiz_k3_t", "tm_pg32txsg_swiz_k3_t"],
        ["tm_pg32sksg_swiz_bn64_k3_t", "tm_pg32txsg_swiz_sg4_k3_t"],
    ];
    #[rustfmt::skip]
    const PG64: [[&str; 2]; 2] = [
        ["tm_pg64sksg_swiz_k3_t", "tm_pg64txsg_swiz_k3_t"],
        ["tm_pg64sksg_swiz_bn64_k3_t", "tm_pg64txsg_swiz_k3_t"],
    ];
    let (row, col) = (usize::from(narrow), usize::from(!split));
    match bm {
        16 => PG16[row][col],
        64 => PG64[row][col],
        _ => PG32[row][col],
    }
}

/// Entry name for hybrid grouped tensor-op decode.
pub(crate) fn pg_tx_entry(
    bm: usize,
    bits: u32,
    split: bool,
    s10: u8,
    ws32: u8,
    swiz4: bool,
) -> &'static str {
    match (bm, bits, split, pg_tx_mode(bm, bits, s10)) {
        (16, 6, false, 0) => "tm_pg16tx_k3_t",
        (32, 6, false, 0) => "tm_pg32tx_k3_t",
        (16, 6, true, 0) => "tm_pg16sk_k3_t",
        (32, 6, true, 0) => "tm_pg32sk_k3_t",
        (16, 8, false, 0) => "tm_pg16tx_k4_t",
        (32, 8, false, 0) => "tm_pg32tx_k4_t",
        (16, 8, true, 0) => "tm_pg16sk_k4_t",
        (32, 8, true, 0) => "tm_pg32sk_k4_t",
        (8, 6, false, 1) => "tm_pg8tx10_k3_t",
        (16, 6, false, 1) => "tm_pg16tx10_k3_t",
        (32, 6, false, 1) => "tm_pg32tx10_k3_t",
        (8, 6, true, 1) => "tm_pg8sk10_k3_t",
        (16, 6, true, 1) => "tm_pg16sk10_k3_t",
        (32, 6, true, 1) => "tm_pg32sk10_k3_t",
        (8, 8, false, 1) => "tm_pg8tx10_k4_t",
        (16, 8, false, 1) => "tm_pg16tx10_k4_t",
        (32, 8, false, 1) => "tm_pg32tx10_k4_t",
        (8, 8, true, 1) => "tm_pg8sk10_k4_t",
        (16, 8, true, 1) => "tm_pg16sk10_k4_t",
        (32, 8, true, 1) => "tm_pg32sk10_k4_t",
        (8, 6, false, 2) => "tm_pg8tx10_m2_k3_t",
        (8, 6, true, 2) => "tm_pg8sk10_m2_k3_t",
        (8, 8, false, 2 | 3) => "tm_pg8tx10_m2_k4_t",
        (8, 8, true, 2 | 3) => "tm_pg8sk10_m2_k4_t",
        (8, 6, false, 3) => "tm_pg8tx10_m2p4_k3_t",
        (8, 6, true, 3) => "tm_pg8sk10_m2p4_k3_t",
        (32, 6, false, 4) => "tm_pg32tx_db_k3_t",
        (32, 6, true, 4) => "tm_pg32sk_db_k3_t",
        (16 | 32 | 64, 6, sp, 5) => pg_s10_k3(bm, ws32, swiz4, usize::from(!sp)),
        _ => panic!("unsupported pg_tx bm={bm} bits={bits} split={split} s10={s10}"),
    }
}
