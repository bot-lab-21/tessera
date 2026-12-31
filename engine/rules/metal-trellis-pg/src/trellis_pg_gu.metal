// Fused up + gate grouped split-K k3 decode bodies (`s10 = 5`).

// Resolved tile pointers for fused gate+up split-K kernels.
struct TmPgGuskTile {
    bool active;
    uint b;
    uint nr;
    uint ob;
    uint p;
    uint sg_off;
    device const uint *row_ptr;
    device const uchar *w_sel;
    device const uchar *mat;
    device const half *xt;
    device float *out_sel;
};

template <uint BM, bool BLOCK_MAJOR, bool BN64, uint MODE>
static inline TmPgGuskTile tm_pg_gusk_prep(
    device const uchar *up_w, device const uchar *gate_w, device const uint *ids,
    device const half *xh, device float *partial, uint rows, uint n, uint k,
    uint count, uint ks, uint3 tg) {
    TmPgGuskTile r = {false, 0u, 0u, 0u, 0u, 0u, nullptr, nullptr, nullptr, nullptr, nullptr};
    uint nblk = BN64 ? (n >> 6u) : (n >> 7u);
    uint half_x = nblk * ks;
    uint max_tiles = min(rows, (rows / BM) + count + 1u);
    uint t = (MODE == 2u) ? (tm_pg_t_nax(ids, rows, count, max_tiles) + tg.y) : tg.y;
    uint t_lim = (MODE == 1u) ? tm_pg_t_nax(ids, rows, count, max_tiles) : ids[0];
    if (tg.x >= 2u * half_x || t >= t_lim) return r;
    device const uint *meta = ids + 1u + 3u * t;
    uint b = meta[0], start = meta[1], nr = meta[2];
    if (b == count) return r;
    uint proj = uint(tg.x >= half_x);
    uint lx = tg.x - proj * half_x;
    uint ob_raw = BLOCK_MAJOR ? (lx % nblk) : (lx / ks);
    uint p = BLOCK_MAJOR ? (lx / nblk) : (lx % ks);
    uint ob = BN64 ? (ob_raw >> 1u) : ob_raw;
    uint sg_off = BN64 ? ((ob_raw & 1u) << 2u) : 0u;
    device const uchar *w_sel = proj ? gate_w : up_w;
    uint ek;
    device const uchar *mat = tm_picked_mat(w_sel, n, k, 6u, TM_BOOK_PMUL1X_F16, b, ek);
    r.active = true;
    r.b = b;
    r.nr = nr;
    r.ob = ob;
    r.p = p;
    r.sg_off = sg_off;
    r.row_ptr = ids + 1u + 3u * max_tiles + start;
    r.w_sel = w_sel;
    r.mat = mat;
    r.xt = xh + (proj ? ulong(rows) * 2ull * ulong(k) : 0ull) + ulong(start) * 2ull * ulong(k);
    r.out_sel = partial + (proj ? ulong(ks) * ulong(rows) * ulong(n) : 0ull);
    return r;
}

template <uint BM, uint WS, bool PIPE4, bool BLOCK_MAJOR, bool S10_1BUF, bool BN64, uint EXT = 0u, bool NAX_ONLY = false>
static inline void tm_pg_gusk_body(
    device const uchar *up_w, device const uchar *gate_w, device const uint *ids,
    device const half *xh, device float *partial, uint rows, uint n, uint k,
    uint count, uint ks, uint3 tg, uint tid, threadgroup half *ws, threadgroup float *os) {
    TmPgGuskTile t = tm_pg_gusk_prep<BM, BLOCK_MAJOR, BN64, NAX_ONLY ? 1u : 0u>(
        up_w, gate_w, ids, xh, partial, rows, n, k, count, ks, tg);
    if (!t.active) return;
    if constexpr (EXT == 1u) {
        tm_pg_ext_run<BM, 32u, WS, true, false, false, NAX_ONLY>(
            t.xt, t.w_sel, t.mat, nullptr, nullptr, t.out_sel, n, k, 0u, 0.0f, 0u, t.b, t.ob, t.nr,
            tid, ws, os, t.row_ptr, rows, ks, t.p, nullptr, 0u, 0u, t.sg_off);
    } else if constexpr (EXT == 2u) {
        tm_pg_ext_run<BM, 32u, WS, true, false, true, NAX_ONLY>(
            t.xt, t.w_sel, t.mat, nullptr, nullptr, t.out_sel, n, k, 0u, 0.0f, 0u, t.b, t.ob, t.nr,
            tid, ws, os, t.row_ptr, rows, ks, t.p, nullptr, 0u, 0u, t.sg_off);
    } else if constexpr (EXT == 3u) {
        tm_pg_ext_run<BM, 16u, 24u, true, false, false, NAX_ONLY>(
            t.xt, t.w_sel, t.mat, nullptr, nullptr, t.out_sel, n, k, 0u, 0.0f, 0u, t.b, t.ob, t.nr,
            tid, ws, os, t.row_ptr, rows, ks, t.p, nullptr, 0u, 0u);
    } else if constexpr (EXT == 4u) {
        tm_pg_s10p_run<BM, true, false, NAX_ONLY>(
            t.xt, t.w_sel, t.mat, nullptr, nullptr, t.out_sel, n, k, 0u, 0.0f, 0u, t.b, t.ob, t.nr,
            tid, ws, os, t.row_ptr, rows, ks, t.p, nullptr, 0u, 0u, t.sg_off);
    } else if constexpr (EXT == 5u) {
        tm_pg_ext_run<BM, 32u, WS, true, false, false, NAX_ONLY, 2u>(
            t.xt, t.w_sel, t.mat, nullptr, nullptr, t.out_sel, n, k, 0u, 0.0f, 0u, t.b, t.ob, t.nr,
            tid, ws, os, t.row_ptr, rows, ks, t.p, nullptr, 0u, 0u, t.sg_off);
    } else {
        tm_pgtx_sg_run<BM, WS, S10_1BUF, PIPE4, true, false, NAX_ONLY>(
            t.xt, t.w_sel, t.mat, nullptr, nullptr, t.out_sel, n, k, 0u, 0.0f, 0u, t.b, t.ob, t.nr,
            tid, ws, os, t.row_ptr, rows, ks, t.p, nullptr, 0u, 0u, t.sg_off);
    }
}

#define TM_PG_GUSK_ARGS                                                                          \
    device const uchar *up_w [[buffer(0)]], device const uchar *gate_w [[buffer(1)]],            \
    device const uint *ids [[buffer(2)]], device const half *xh [[buffer(3)]],                   \
    device float *partial [[buffer(4)]], constant uint &rows [[buffer(5)]],                      \
    constant uint &n [[buffer(6)]], constant uint &k [[buffer(7)]],                              \
    constant uint &count [[buffer(8)]], constant uint &ks [[buffer(9)]],                         \
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

#define TM_PG_GUSK_DEF(NAME, BM_VAL, WS_VAL, W_N, O_N, PIPE4, BMAJ, S10_1BUF, BN64, EXT_V)       \
    kernel void NAME(TM_PG_GUSK_ARGS) {                                                          \
        threadgroup union { half ws[W_N]; float os[O_N]; } scratch;                              \
        tm_pg_gusk_body<BM_VAL, WS_VAL, PIPE4, BMAJ, S10_1BUF, BN64, EXT_V>(                     \
            up_w, gate_w, ids, xh, partial, rows, n, k, count, ks, tg, tid,                      \
            scratch.ws, scratch.os);                                                             \
    }

#define TM_PG_GUSK_KERNEL(NAME, BM_VAL, WS_VAL, PIPE4, BMAJ)                                     \
    TM_PG_GUSK_DEF(NAME, BM_VAL, WS_VAL, 2u * 128u * (WS_VAL), (BM_VAL) * 128u, PIPE4, BMAJ, false, false, 0u)
#define TM_PG_GUSK_S10_KERNEL(NAME, BM_VAL)                                                      \
    TM_PG_GUSK_DEF(NAME, BM_VAL, 40u, 128u * 40u, 16u * 128u, true, true, true, false, 0u)
#define TM_PG_GUSK_BN64_KERNEL(NAME, BM_VAL)                                                     \
    TM_PG_GUSK_DEF(NAME, BM_VAL, 40u, 2u * 64u * 40u, (BM_VAL) * 64u, true, true, false, true, 0u)
#define TM_PG_GUSK_PF4(NAME, BM_VAL, WS_VAL, EXT_V)                                              \
    TM_PG_GUSK_DEF(NAME, BM_VAL, WS_VAL, 2u * 128u * (WS_VAL), ((BM_VAL) > 32u ? 32u : (BM_VAL)) * 128u, true, true, false, false, EXT_V)
#define TM_PG_GUSK_BN64P(NAME, BM_VAL)                                                           \
    TM_PG_GUSK_DEF(NAME, BM_VAL, 40u, 2u * 64u * 40u, 16u * 64u, true, true, false, true, 1u)
#define TM_PG_GUSK_KC16(NAME, BM_VAL)                                                            \
    TM_PG_GUSK_DEF(NAME, BM_VAL, 24u, 2u * 128u * 24u, 16u * 128u, true, true, false, false, 3u)
#define TM_PG_GUSK_S10P(NAME, BM_VAL)                                                            \
    TM_PG_GUSK_DEF(NAME, BM_VAL, 40u, 128u * 40u, 16u * 128u, true, true, true, false, 4u)
#define TM_PG_GUSK_BN64R(NAME, BM_VAL)                                                           \
    TM_PG_GUSK_DEF(NAME, BM_VAL, 40u, 2u * 64u * 40u, 16u * 64u, true, true, false, true, 5u)

// Fused gate+up k3 kernels for BM=32, BM=16, and BM=64.
TM_PG_GUSK_KERNEL(tm_pg32gusk_k3_t, 32u, 40u, false, false)
TM_PG_GUSK_KERNEL(tm_pg32gusk_s16_k3_t, 32u, 32u, true, true)
TM_PG_GUSK_S10_KERNEL(tm_pg32gusk_s10_k3_t, 32u)
TM_PG_GUSK_BN64_KERNEL(tm_pg32gusk_bn64_k3_t, 32u)
TM_PG_GUSK_KERNEL(tm_pg32gusk_w40_k3_t, 32u, 40u, true, true)
TM_PG_GUSK_PF4(tm_pg32gusk_s16p_k3_t, 32u, 32u, 1u)
TM_PG_GUSK_PF4(tm_pg32gusk_w40p_k3_t, 32u, 40u, 1u)
TM_PG_GUSK_PF4(tm_pg32gusk_s16p4_k3_t, 32u, 32u, 2u)
TM_PG_GUSK_PF4(tm_pg32gusk_w40p4_k3_t, 32u, 40u, 2u)
TM_PG_GUSK_BN64P(tm_pg32gusk_bn64p_k3_t, 32u)
TM_PG_GUSK_KC16(tm_pg32gusk_kc16_k3_t, 32u)
TM_PG_GUSK_S10P(tm_pg32gusk_s10p_k3_t, 32u)
TM_PG_GUSK_BN64R(tm_pg32gusk_bn64r_k3_t, 32u)

TM_PG_GUSK_KERNEL(tm_pg16gusk_k3_t, 16u, 40u, false, false)
TM_PG_GUSK_KERNEL(tm_pg16gusk_s16_k3_t, 16u, 32u, true, true)
TM_PG_GUSK_S10_KERNEL(tm_pg16gusk_s10_k3_t, 16u)
TM_PG_GUSK_BN64_KERNEL(tm_pg16gusk_bn64_k3_t, 16u)
TM_PG_GUSK_KERNEL(tm_pg16gusk_w40_k3_t, 16u, 40u, true, true)
TM_PG_GUSK_PF4(tm_pg16gusk_s16p_k3_t, 16u, 32u, 1u)
TM_PG_GUSK_PF4(tm_pg16gusk_w40p_k3_t, 16u, 40u, 1u)
TM_PG_GUSK_BN64P(tm_pg16gusk_bn64p_k3_t, 16u)
TM_PG_GUSK_KC16(tm_pg16gusk_kc16_k3_t, 16u)
TM_PG_GUSK_S10P(tm_pg16gusk_s10p_k3_t, 16u)
TM_PG_GUSK_BN64R(tm_pg16gusk_bn64r_k3_t, 16u)

TM_PG_GUSK_PF4(tm_pg64gusk_s16p_k3_t, 64u, 32u, 1u)
TM_PG_GUSK_PF4(tm_pg64gusk_w40p_k3_t, 64u, 40u, 1u)
TM_PG_GUSK_BN64P(tm_pg64gusk_bn64p_k3_t, 64u)
TM_PG_GUSK_S10P(tm_pg64gusk_s10p_k3_t, 64u)
TM_PG_GUSK_BN64R(tm_pg64gusk_bn64r_k3_t, 64u)
