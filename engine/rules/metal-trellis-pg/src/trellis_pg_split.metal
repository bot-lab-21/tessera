// Split-nr grouped k3 decode: pure-NAX and scalar PSOs.

// Zero-SMEM scalar `nr <= 3` fused gate+up split-K body.
template <uint BM, bool BN64>
static inline void tm_pg_gusk_swiz_body(
    device const uchar *up_w, device const uchar *gate_w, device const uint *ids,
    device const half *xh, device float *partial, uint rows, uint n, uint k,
    uint count, uint ks, uint3 tg, uint tid) {
    TmPgGuskTile t = tm_pg_gusk_prep<BM, true, BN64, 2u>(
        up_w, gate_w, ids, xh, partial, rows, n, k, count, ks, tg);
    if (!t.active) return;
    tm_pg_swiz_disp<true, false, false>(
        t.xt, t.w_sel, t.mat, nullptr, nullptr, t.out_sel, n, k, 0u, 0.0f, 0u, t.b, t.ob, t.nr,
        tid, nullptr, t.row_ptr, rows, ks, t.p, nullptr, 0u, 0u, t.sg_off);
}

// Zero-SMEM scalar `nr <= 3` split-K body.
template <uint BM, bool BN64>
static inline void tm_pg_sksg_swiz_body(
    device const uchar *w, device const uint *ids, device const half *xh, device float *partial,
    uint rows, uint n, uint k, uint count, uint ks, uint3 tg, uint tid) {
    uint nblk = BN64 ? (n >> 6u) : (n >> 7u);
    uint ob_raw = tg.x % nblk, p = tg.x / nblk;
    uint max_tiles = min(rows, (rows / BM) + count + 1u);
    uint t = tm_pg_t_nax(ids, rows, count, max_tiles) + tg.y;
    if (ob_raw >= nblk || p >= ks || t >= ids[0]) return;
    device const uint *meta = ids + 1u + 3u * t;
    uint b = meta[0], start = meta[1], nr = meta[2];
    if (b == count) return;
    uint ob = BN64 ? (ob_raw >> 1u) : ob_raw;
    uint sg_off = BN64 ? ((ob_raw & 1u) << 2u) : 0u;
    device const uint *row_ptr = ids + 1u + 3u * max_tiles + start;
    uint ek;
    device const uchar *mat = tm_picked_mat(w, n, k, 6u, TM_BOOK_PMUL1X_F16, b, ek);
    device const half *xt = xh + ulong(start) * 2ull * ulong(k);
    tm_pg_swiz_disp<true, false, false>(
        xt, w, mat, nullptr, nullptr, partial, n, k, 0u, 0.0f, 0u, b, ob, nr,
        tid, nullptr, row_ptr, rows, ks, p, nullptr, 0u, 0u, sg_off);
}

// Scalar `nr <= 3` non-split body (1,536 B SMEM).
template <uint BM, bool ROT_OUT, bool SG4>
static inline void tm_pg_tx_swiz_body(
    device const uchar *w, device const uint *ids, device const float *sv,
    device const float *extra, device float *out, device const half *xh,
    device const float *down_su, uint down_su_mode, uint rows, uint n, uint k,
    uint count, uint post, float cap, uint svm, uint3 tg, uint tid, threadgroup float *os) {
    TmPgTile tile = tm_pg_tile<6u, BM, false, ROT_OUT, false, 2u>(
        w, ids, out, rows, n, k, count, 1u, tg, tid);
    if (!tile.active) return;
    device const half *xt = xh + ulong(tile.start) * 2ull * ulong(k);
    uint t_start = ROT_OUT ? tile.start : 0u;
    if constexpr (SG4) {
        if (tile.nr == 1u) {
            tm_pg_swiz_sg4<1u, ROT_OUT>(xt, w, tile.mat, sv, extra, out, n, k, post, cap,
                svm, tile.e, tile.ob, tid, os, tile.row_ids_dev, down_su, down_su_mode, t_start);
        } else if (tile.nr == 2u) {
            tm_pg_swiz_sg4<2u, ROT_OUT>(xt, w, tile.mat, sv, extra, out, n, k, post, cap,
                svm, tile.e, tile.ob, tid, os, tile.row_ids_dev, down_su, down_su_mode, t_start);
        } else {
            tm_pg_swiz_sg4<3u, ROT_OUT>(xt, w, tile.mat, sv, extra, out, n, k, post, cap,
                svm, tile.e, tile.ob, tid, os, tile.row_ids_dev, down_su, down_su_mode, t_start);
        }
    } else {
        tm_pg_swiz_disp<false, ROT_OUT, false>(xt, w, tile.mat, sv, extra, out, n, k, post, cap,
            svm, tile.e, tile.ob, tile.nr, tid, os, tile.row_ids_dev,
            0u, 1u, 0u, down_su, down_su_mode, t_start, 0u);
    }
}

#define TM_PG_GUSK_SWIZ(NAME, BM_VAL, BN64)                                                      \
    kernel void NAME(TM_PG_GUSK_ARGS) {                                                          \
        tm_pg_gusk_swiz_body<BM_VAL, BN64>(                                                      \
            up_w, gate_w, ids, xh, partial, rows, n, k, count, ks, tg, tid);                     \
    }

#define TM_PG_SKSG_SWIZ(NAME, BM_VAL, BN64)                                                      \
    kernel void NAME(TM_PICK_SK_ARGS, device const half *xh [[buffer(14)]]) {                    \
        (void)x; (void)su; (void)repeat; (void)bits; (void)first; (void)su_mode;                 \
        tm_pg_sksg_swiz_body<BM_VAL, BN64>(w, ids, xh, partial, rows, n, k, count, ks, tg, tid); \
    }

#define TM_PG_TX_SWIZ_SET(BM_VAL, TX_NAME, ROT_NAME, SG4)                                        \
    kernel void TX_NAME(TM_PICKED_PF_ARGS, device const half *xh [[buffer(18)]]) {               \
        (void)x; (void)su; (void)repeat; (void)book; (void)bits; (void)first;                    \
        threadgroup float os[3u * 128u];                                                         \
        tm_pg_tx_swiz_body<BM_VAL, false, SG4>(w, ids, sv, extra, out, xh, nullptr, 0u,          \
            rows, n, k, count, post, cap, (turned >> 3u) & 3u, tg, tid, os);                     \
    }                                                                                            \
    kernel void ROT_NAME(                                                                        \
        TM_PICKED_PF_ARGS, device const half *xh [[buffer(18)]],                                 \
        device const float *down_su [[buffer(19)]], constant uint &down_su_mode [[buffer(20)]]) {\
        (void)x; (void)su; (void)repeat; (void)book; (void)bits; (void)first;                    \
        threadgroup float os[3u * 128u];                                                         \
        tm_pg_tx_swiz_body<BM_VAL, true, SG4>(w, ids, sv, extra, out, xh, down_su,               \
            down_su_mode, rows, n, k, count, post, cap, (turned >> 3u) & 3u, tg, tid, os);       \
    }

#define TM_PG_GUSK_NAX(NAME, BM_VAL, WS_VAL, BMAJ, S10_1BUF, BN64, EXT_V)                        \
    kernel void NAME(TM_PG_GUSK_ARGS) {                                                          \
        constexpr uint W_COLS = BN64 ? 64u : 128u;                                               \
        constexpr uint W_BUF = S10_1BUF ? 1u : 2u;                                               \
        constexpr uint O_ROWS = (S10_1BUF || EXT_V == 3u) ? 16u                                  \
            : ((BM_VAL > 32u) ? 32u : BM_VAL);                                                   \
        threadgroup union { half ws[W_BUF * W_COLS * WS_VAL]; float os[O_ROWS * W_COLS]; } s;    \
        tm_pg_gusk_body<BM_VAL, WS_VAL, true, BMAJ, S10_1BUF, BN64, EXT_V, true>(                \
            up_w, gate_w, ids, xh, partial, rows, n, k, count, ks, tg, tid, s.ws, s.os);         \
    }

#define TM_PGSK_BN64_NAX(NAME, BM_VAL, PF4)                                                      \
    kernel void NAME(TM_PICK_SK_ARGS, device const half *xh [[buffer(14)]]) {                    \
        (void)x; (void)su; (void)repeat; (void)bits; (void)first; (void)su_mode;                 \
        threadgroup union { half ws[2u * 64u * 40u]; float os[16u * 64u]; } scratch;             \
        if constexpr (PF4) {                                                                     \
            tm_pg_bn64_body<BM_VAL, true>(                                                       \
                w, ids, xh, partial, rows, n, k, count, ks, tg, tid, scratch.ws, scratch.os);    \
        } else {                                                                                 \
            tm_pg_sksg_bn64_body<BM_VAL, true>(                                                  \
                w, ids, xh, partial, rows, n, k, count, ks, tg, tid, scratch.ws, scratch.os);    \
        }                                                                                        \
    }

// Zero-SMEM scalar `nr <= 3` split-K kernels.
TM_PG_GUSK_SWIZ(tm_pg32gusk_swiz_k3_t, 32u, false)
TM_PG_GUSK_SWIZ(tm_pg32gusk_swiz_bn64_k3_t, 32u, true)
TM_PG_GUSK_SWIZ(tm_pg16gusk_swiz_k3_t, 16u, false)
TM_PG_GUSK_SWIZ(tm_pg16gusk_swiz_bn64_k3_t, 16u, true)
TM_PG_GUSK_SWIZ(tm_pg64gusk_swiz_k3_t, 64u, false)
TM_PG_GUSK_SWIZ(tm_pg64gusk_swiz_bn64_k3_t, 64u, true)

TM_PG_SKSG_SWIZ(tm_pg32sksg_swiz_k3_t, 32u, false)
TM_PG_SKSG_SWIZ(tm_pg32sksg_swiz_bn64_k3_t, 32u, true)
TM_PG_SKSG_SWIZ(tm_pg16sksg_swiz_k3_t, 16u, false)
TM_PG_SKSG_SWIZ(tm_pg16sksg_swiz_bn64_k3_t, 16u, true)
TM_PG_SKSG_SWIZ(tm_pg64sksg_swiz_k3_t, 64u, false)
TM_PG_SKSG_SWIZ(tm_pg64sksg_swiz_bn64_k3_t, 64u, true)

// Scalar `nr <= 3` non-split kernels (1,536 B SMEM).
TM_PG_TX_SWIZ_SET(32u, tm_pg32txsg_swiz_k3_t, tm_pg32txrot_swiz_k3_t, false)
TM_PG_TX_SWIZ_SET(32u, tm_pg32txsg_swiz_sg4_k3_t, tm_pg32txrot_swiz_sg4_k3_t, true)
TM_PG_TX_SWIZ_SET(16u, tm_pg16txsg_swiz_k3_t, tm_pg16txrot_swiz_k3_t, false)
TM_PG_TX_SWIZ_SET(16u, tm_pg16txsg_swiz_sg4_k3_t, tm_pg16txrot_swiz_sg4_k3_t, true)
TM_PG_TX_SWIZ_SET(64u, tm_pg64txsg_swiz_k3_t, tm_pg64txrot_swiz_k3_t, false)

#define TM_PG_NAX_ALL(TAG, BM_VAL, O_ROWS)                                                       \
    TM_PG_GUSK_NAX(tm_pg##TAG##gusk_nax_k3_t, BM_VAL, 40u, false, false, false, 0u)              \
    TM_PG_GUSK_NAX(tm_pg##TAG##gusk_s16_nax_k3_t, BM_VAL, 32u, true, false, false, 0u)           \
    TM_PG_GUSK_NAX(tm_pg##TAG##gusk_s10_nax_k3_t, BM_VAL, 40u, true, true, false, 0u)            \
    TM_PG_GUSK_NAX(tm_pg##TAG##gusk_bn64_nax_k3_t, BM_VAL, 40u, true, false, true, 0u)           \
    TM_PG_GUSK_NAX(tm_pg##TAG##gusk_w40_nax_k3_t, BM_VAL, 40u, true, false, false, 0u)           \
    TM_PG_GUSK_NAX(tm_pg##TAG##gusk_s16p_nax_k3_t, BM_VAL, 32u, true, false, false, 1u)          \
    TM_PG_GUSK_NAX(tm_pg##TAG##gusk_w40p_nax_k3_t, BM_VAL, 40u, true, false, false, 1u)          \
    TM_PG_GUSK_NAX(tm_pg##TAG##gusk_bn64p_nax_k3_t, BM_VAL, 40u, true, false, true, 1u)          \
    TM_PG_GUSK_NAX(tm_pg##TAG##gusk_kc16_nax_k3_t, BM_VAL, 24u, true, false, false, 3u)          \
    TM_PG_GUSK_NAX(tm_pg##TAG##gusk_s10p_nax_k3_t, BM_VAL, 40u, true, true, false, 4u)           \
    TM_PGTX_SG_SET_EX(BM_VAL, tm_pg##TAG##txsg_nax_k3_t, tm_pg##TAG##txrot_nax_k3_t, tm_pg##TAG##sksg_nax_k3_t, 40u, false, true, false, 1u, true) \
    TM_PGTX_SG_SET_EX(BM_VAL, tm_pg##TAG##txsg_s16_nax_k3_t, tm_pg##TAG##txrot_s16_nax_k3_t, tm_pg##TAG##sksg_s16_nax_k3_t, 32u, false, true, true, 1u, true) \
    TM_PGTX_SG_SET_EX(BM_VAL, tm_pg##TAG##txsg_s10_nax_k3_t, tm_pg##TAG##txrot_s10_nax_k3_t, tm_pg##TAG##sksg_s10_nax_k3_t, 40u, true, true, true, 1u, true) \
    TM_PGSK_BN64_NAX(tm_pg##TAG##sksg_bn64_nax_k3_t, BM_VAL, false)                              \
    TM_PGTX_SG_SET_EX(BM_VAL, tm_pg##TAG##txsg_w40_nax_k3_t, tm_pg##TAG##txrot_w40_nax_k3_t, tm_pg##TAG##sksg_w40_nax_k3_t, 40u, false, true, true, 1u, true) \
    TM_PG_EXT_SET_EX(BM_VAL, tm_pg##TAG##txsg_s16p_nax_k3_t, tm_pg##TAG##txrot_s16p_nax_k3_t, tm_pg##TAG##sksg_s16p_nax_k3_t, 32u, 32u, O_ROWS, false, 1u, true) \
    TM_PG_EXT_SET_EX(BM_VAL, tm_pg##TAG##txsg_w40p_nax_k3_t, tm_pg##TAG##txrot_w40p_nax_k3_t, tm_pg##TAG##sksg_w40p_nax_k3_t, 32u, 40u, O_ROWS, false, 1u, true) \
    TM_PG_SG4_SET_EX(BM_VAL, tm_pg##TAG##txsg_sg4w40_nax_k3_t, tm_pg##TAG##txrot_sg4w40_nax_k3_t, 1u, true) \
    TM_PGSK_BN64_NAX(tm_pg##TAG##sksg_bn64p_nax_k3_t, BM_VAL, true)                              \
    TM_PG_EXT_SET_EX(BM_VAL, tm_pg##TAG##txsg_kc16_nax_k3_t, tm_pg##TAG##txrot_kc16_nax_k3_t, tm_pg##TAG##sksg_kc16_nax_k3_t, 16u, 24u, 16u, false, 1u, true) \
    TM_PG_S10P_SET_EX(BM_VAL, tm_pg##TAG##txsg_s10p_nax_k3_t, tm_pg##TAG##txrot_s10p_nax_k3_t, tm_pg##TAG##sksg_s10p_nax_k3_t, 1u, true)

// Pure-NAX `nr >= 4` kernels for BM=32 and BM=16.
TM_PG_NAX_ALL(32, 32u, 32u)
TM_PG_NAX_ALL(16, 16u, 16u)

// Pure-NAX `nr >= 4` kernels for BM=64.
TM_PG_GUSK_NAX(tm_pg64gusk_s16p_nax_k3_t, 64u, 32u, true, false, false, 1u)
TM_PG_GUSK_NAX(tm_pg64gusk_w40p_nax_k3_t, 64u, 40u, true, false, false, 1u)
TM_PG_GUSK_NAX(tm_pg64gusk_bn64p_nax_k3_t, 64u, 40u, true, false, true, 1u)
TM_PG_GUSK_NAX(tm_pg64gusk_s10p_nax_k3_t, 64u, 40u, true, true, false, 4u)

TM_PG_EXT_SET_EX(64u, tm_pg64txsg_s16p_nax_k3_t, tm_pg64txrot_s16p_nax_k3_t, tm_pg64sksg_s16p_nax_k3_t, 32u, 32u, 32u, false, 1u, true)
TM_PG_EXT_SET_EX(64u, tm_pg64txsg_w40p_nax_k3_t, tm_pg64txrot_w40p_nax_k3_t, tm_pg64sksg_w40p_nax_k3_t, 32u, 40u, 32u, false, 1u, true)
TM_PGSK_BN64_NAX(tm_pg64sksg_bn64p_nax_k3_t, 64u, true)
TM_PG_S10P_SET_EX(64u, tm_pg64txsg_s10p_nax_k3_t, tm_pg64txrot_s10p_nax_k3_t, tm_pg64sksg_s10p_nax_k3_t, 1u, true)
