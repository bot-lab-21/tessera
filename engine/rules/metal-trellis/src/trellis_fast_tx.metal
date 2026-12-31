// Sub-16KB static-extents dense tensor-op kernels.

constant constexpr uint TM_TX32_KC = 32u;
constant constexpr uint TM_TX32_WS = 40u;

template <bool B, typename T, typename F> struct TmCond { using type = T; };
template <typename T, typename F> struct TmCond<false, T, F> { using type = F; };

template <uint K2, uint BOOK, uint KC, uint WS, uint BM, uint MODE, typename E, typename AccT>
static inline auto tm_tx_fast_accum(
    device const E *xrow, uint x_first, TmWalk walk, uint k, uint tid, threadgroup E *ws) {
    constexpr uint M_SG = (MODE == 3u) ? (BM >> 1u) : BM;
    constexpr uint BN_SG = (MODE == 4u) ? 128u : ((MODE == 2u) ? 16u : 32u);
    constexpr bool TWO_T = (MODE == 1u || MODE == 4u);
    constexpr bool SG_BAR = (MODE == 1u || MODE == 2u);
    uint simd = tid >> 5u, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u;
    TmWordMap wm = tm_word_map<K2, BOOK>(lane);
    uint sh = (K2 == 8u) ? 20u : wm.sh;
    uint rsh = 32u - sh, rsh3 = 26u - sh;
    uint row_off = (MODE == 3u) ? ((simd >> 2u) * M_SG) : 0u;
    uint col_off = (MODE == 4u) ? 0u : ((MODE == 3u) ? ((simd & 3u) * 32u) : (simd * BN_SG));
    threadgroup E *dst = SG_BAR ? (ws + col_off * WS) : ws;
    uint dec_col = SG_BAR ? 0u : (TWO_T ? (simd * 32u) : (simd * 16u));
    uint wrt0 = (dec_col + cc) * WS + (rr << 1u);
    uint wrt1 = (dec_col + 16u + cc) * WS + (rr << 1u);
    using StatDev = tensor<device E, extents<int32_t, int(KC), int(M_SG)>, tensor_inline>;
    using StatGrp = tensor<threadgroup E, extents<int32_t, int(KC), int(BN_SG)>, tensor_inline>;
    using Exec = typename TmCond<MODE == 4u, execution_simdgroups<4>, execution_simdgroup>::type;
    constexpr auto desc = matmul2d_descriptor(
        M_SG, BN_SG, KC, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, Exec> op;
    auto acc = op.template get_destination_cooperative_tensor<StatDev, StatGrp, AccT>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = AccT(0);
    StatGrp tb(ws + col_off * WS, extents<int32_t, int(KC), int(BN_SG)>(),
               array<int32_t, 2>({1, int(WS)}));
    device const E *xsub = xrow + ulong(row_off) * k;
    device const uchar *gb = walk.at;
    for (uint b = 0u; b < walk.blocks; b++) {
        #pragma unroll
        for (uint c = 0u; c < 128u / KC; c++) {
            if constexpr (!SG_BAR) {
                if (b > 0u || c > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            tm_tx_decode_ex<K2, BOOK, KC, WS, E>(
                (device const uint *)gb, c, TWO_T ? (simd * 2u) : simd, lane, dst, wrt0, wm, sh, rsh, rsh3);
            if constexpr (TWO_T) {
                tm_tx_decode_ex<K2, BOOK, KC, WS, E>(
                    (device const uint *)gb, c, simd * 2u + 1u, lane, dst, wrt1, wm, sh, rsh, rsh3);
            }
            if constexpr (SG_BAR) simdgroup_barrier(mem_flags::mem_threadgroup);
            else threadgroup_barrier(mem_flags::mem_threadgroup);
            StatDev ta((device E *)(xsub + ((x_first + b) << 7u) + c * KC),
                       extents<int32_t, int(KC), int(M_SG)>(),
                       array<int32_t, 2>({1, int(k)}));
            op.run(ta, tb, acc);
            if constexpr (SG_BAR) simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        gb += walk.stride;
    }
    return acc;
}

// Pipelined sub-16KB static-extents matmul2d K-loop (single-simdgroup).
template <uint K2, uint BOOK, uint KC, uint WS, uint BM, bool TWO_T, bool DBUF, typename E, typename AccT>
static inline auto tm_tx_fast_accum_pipe(
    device const E *xrow, uint x_first, TmWalk walk, uint k, uint tid, threadgroup E *ws) {
    constexpr uint BN_SG = TWO_T ? 32u : 16u;
    constexpr uint CHUNKS = 128u / KC;
    constexpr uint LOG_CH = (CHUNKS == 8u) ? 3u : ((CHUNKS == 4u) ? 2u : 1u);
    constexpr uint STEPS = KC / 16u;
    constexpr uint NT = TWO_T ? (2u * STEPS) : STEPS;
    constexpr uint tw = tm_tile_words<K2, BOOK>();
    uint simd = tid >> 5u, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u;
    TmWordMap wm = tm_word_map<K2, BOOK>(lane);
    uint sh = (K2 == 8u) ? 20u : wm.sh;
    uint rsh = 32u - sh, rsh3 = 26u - sh;
    uint col_off = simd * BN_SG;
    uint cg0 = TWO_T ? (simd * 2u) : simd;
    uint wrt0 = cc * WS + (rr << 1u);
    uint wrt1 = (16u + cc) * WS + (rr << 1u);
    using StatDev = tensor<device E, extents<int32_t, int(KC), int(BM)>, tensor_inline>;
    using StatGrp = tensor<threadgroup E, extents<int32_t, int(KC), int(BN_SG)>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN_SG, KC, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<StatDev, StatGrp, AccT>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = AccT(0);
    uint total = walk.blocks * CHUNKS;
    if (total == 0u) return acc;

    uint ra[NT], rb[NT];
    uint rc[K2 > 8u ? NT : 1u];
    device const uint *tp0 = (device const uint *)walk.at;
    #pragma unroll
    for (uint s = 0u; s < STEPS; ++s) {
        tm_fetch_tile<K2>(tp0, (s * 8u + cg0) * tw, lane, wm, ra[s], rb[s], rc[K2 > 8u ? s : 0u]);
        if constexpr (TWO_T) {
            tm_fetch_tile<K2>(
                tp0, (s * 8u + cg0 + 1u) * tw, lane, wm,
                ra[STEPS + s], rb[STEPS + s], rc[K2 > 8u ? (STEPS + s) : 0u]);
        }
    }

    for (uint idx = 0u; idx < total; ++idx) {
        uint b = idx >> LOG_CH;
        uint c = idx & (CHUNKS - 1u);
        uint buf_i = DBUF ? (idx & 1u) : 0u;
        threadgroup E *cur_ws = ws + (DBUF ? (buf_i * 128u * WS) : 0u);
        threadgroup E *dst = cur_ws + col_off * WS;
        #pragma unroll
        for (uint s = 0u; s < STEPS; ++s) {
            vec<E, 4> wa, wb;
            tm_decode_fetched<K2, BOOK>(
                ra[s], rb[s], rc[K2 > 8u ? s : 0u], wm, sh, rsh, rsh3, wa, wb);
            tm_tx_put_s<WS>(dst + s * 16u + wrt0, wa, wb);
            if constexpr (TWO_T) {
                tm_decode_fetched<K2, BOOK>(
                    ra[STEPS + s], rb[STEPS + s], rc[K2 > 8u ? (STEPS + s) : 0u],
                    wm, sh, rsh, rsh3, wa, wb);
                tm_tx_put_s<WS>(dst + s * 16u + wrt1, wa, wb);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (idx + 1u < total) {
            uint nb = (idx + 1u) >> LOG_CH;
            uint nc = (idx + 1u) & (CHUNKS - 1u);
            device const uint *tp = (device const uint *)(walk.at + ulong(nb) * walk.stride);
            #pragma unroll
            for (uint s = 0u; s < STEPS; ++s) {
                uint at0 = ((nc * STEPS + s) * 8u + cg0) * tw;
                tm_fetch_tile<K2>(tp, at0, lane, wm, ra[s], rb[s], rc[K2 > 8u ? s : 0u]);
                if constexpr (TWO_T) {
                    uint at1 = ((nc * STEPS + s) * 8u + cg0 + 1u) * tw;
                    tm_fetch_tile<K2>(
                        tp, at1, lane, wm,
                        ra[STEPS + s], rb[STEPS + s], rc[K2 > 8u ? (STEPS + s) : 0u]);
                }
            }
        }

        StatGrp tb(dst, extents<int32_t, int(KC), int(BN_SG)>(),
                   array<int32_t, 2>({1, int(WS)}));
        StatDev ta((device E *)(xrow + ((x_first + b) << 7u) + c * KC),
                   extents<int32_t, int(KC), int(BM)>(),
                   array<int32_t, 2>({1, int(k)}));
        op.run(ta, tb, acc);
        if constexpr (!DBUF) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    return acc;
}

template <uint K2, uint BOOK, uint BM, uint MODE>
static inline void tm_tx_dense_fast(
    device const half *xt, TmWalk walk, device const float *sv, device float *out,
    uint n, uint k, uint turned, uint ob, uint r0, uint nr, uint tid,
    threadgroup half *ws, threadgroup float *os, uint m, uint ks, uint p) {
    if constexpr (MODE == 3u && BM < 32u) {
        tm_tx_dense_fast<K2, BOOK, BM, 2u>(
            xt, walk, sv, out, n, k, turned, ob, r0, nr, tid, ws, os, m, ks, p);
        return;
    } else if constexpr (MODE >= 4u) {
        constexpr bool TWO_T = (MODE == 4u || MODE == 5u);
        constexpr bool DBUF = (MODE == 5u || MODE == 6u);
        constexpr uint KC = (MODE == 6u) ? 16u : TM_TX32_KC;
        constexpr uint WS = (MODE == 6u) ? 24u : ((MODE == 5u) ? 32u : TM_TX32_WS);
        constexpr uint NSG = TWO_T ? 4u : 8u;
        uint simd = tid >> 5u;
        uint col_off = simd * (TWO_T ? 32u : 16u);
        auto acc = tm_tx_fast_accum_pipe<K2, BOOK, KC, WS, BM, TWO_T, DBUF, half, float>(
            xt, walk.first, walk, k, tid, ws);
        tm_tx_store_ex<false, 16u, NSG>(
            acc, acc, tm_book_scale<BOOK>(), sv, 0ull, nullptr, out, n, 0u, 0.0f,
            turned, ob, r0, nr, tid, 0u, col_off, os, nullptr, m, ks, p);
    } else {
        constexpr uint NSG = (MODE == 1u || MODE == 4u) ? 4u : 8u;
        uint simd = tid >> 5u;
        uint row_off = (MODE == 3u) ? ((simd >> 2u) * (BM >> 1u)) : 0u;
        uint col_off = (MODE == 4u) ? 0u : ((MODE == 3u) ? ((simd & 3u) * 32u) : (simd * ((MODE == 1u) ? 32u : 16u)));
        auto acc = tm_tx_fast_accum<K2, BOOK, TM_TX32_KC, TM_TX32_WS, BM, MODE, half, float>(
            xt, walk.first, walk, k, tid, ws);
        tm_tx_store_ex<false, 16u, NSG>(
            acc, acc, tm_book_scale<BOOK>(), sv, 0ull, nullptr, out, n, 0u, 0.0f,
            turned, ob, r0, nr, tid, row_off, col_off, os, nullptr, m, ks, p);
    }
}

#define TM_DENSETX_FAST_WS(NAME, K2, BOOK, BM, MODE, WS_ELEMS)                                   \
    kernel void NAME(TM_ARGS) {                                                                  \
        (void)suh; (void)book; (void)bias; (void)bits;                                           \
        uint nblk = n >> 7u, ob = tg.x % nblk, p = tg.x / nblk, r0 = tg.y * uint(BM);            \
        if (ob >= nblk || p >= ks || r0 >= m) return;                                            \
        threadgroup union { half ws[WS_ELEMS]; float os[16u * 128u]; } scratch;                  \
        tm_tx_dense_fast<K2, BOOK, BM, MODE>(                                                    \
            (device const half *)x + ulong(r0) * k, tm_walk<K2, BOOK>(w, n, k, ks, ob, p),       \
            svh, out, n, k, turned, ob, r0, min(uint(BM), m - r0), tid,                          \
            scratch.ws, scratch.os, m, ks, p);                                                   \
    }

#define TM_DENSETX_FAST_MODE(TAG, KN, K2, BOOK, MTAG, MODE, WS_ELEMS)                            \
    TM_DENSETX_FAST_WS(tm_densetx16_##MTAG##_##TAG##_##KN, K2, BOOK, 16u, MODE, WS_ELEMS)        \
    TM_DENSETX_FAST_WS(tm_densetx32_##MTAG##_##TAG##_##KN, K2, BOOK, 32u, MODE, WS_ELEMS)        \
    TM_DENSETX_FAST_WS(tm_densetx_##MTAG##_##TAG##_##KN, K2, BOOK, 64u, MODE, WS_ELEMS)

#define TM_DENSETX_FAST_SET(TAG, KN, K2, BOOK)                                                   \
    TM_DENSETX_FAST_MODE(TAG, KN, K2, BOOK, m1, 1u, 128u * TM_TX32_WS)                           \
    TM_DENSETX_FAST_MODE(TAG, KN, K2, BOOK, m2, 2u, 128u * TM_TX32_WS)                           \
    TM_DENSETX_FAST_MODE(TAG, KN, K2, BOOK, m3, 3u, 128u * TM_TX32_WS)                           \
    TM_DENSETX_FAST_MODE(TAG, KN, K2, BOOK, m4, 4u, 128u * TM_TX32_WS)                           \
    TM_DENSETX_FAST_MODE(TAG, KN, K2, BOOK, m5, 5u, 2u * 128u * 32u)                             \
    TM_DENSETX_FAST_MODE(TAG, KN, K2, BOOK, m6, 6u, 2u * 128u * 24u)

TM_DENSETX_FAST_SET(mul1f16, k6, 12u, TM_BOOK_MUL1_F16)

// Pipelined sub-16KB 1x8 single-simdgroup dense tensor-op prefill.
template <uint K2, uint BOOK, uint BM>
static inline void tm_tx_dense_pipe(
    device const half *xt, TmWalk walk, device const float *sv, device float *out,
    uint n, uint k, uint turned, uint ob, uint r0, uint nr, uint tid,
    threadgroup half *ws, threadgroup float *os, uint m, uint ks, uint p) {
    uint simd = tid >> 5u;
    auto acc = tm_tx_fast_accum_pipe<K2, BOOK, TM_TX32_KC, TM_TX32_WS, BM, false, false, half, float>(
        xt, walk.first, walk, k, tid, ws);
    tm_tx_store_ex<false, 16u, 8u>(
        acc, acc, tm_book_scale<BOOK>(), sv, 0ull, nullptr, out, n, 0u, 0.0f,
        turned, ob, r0, nr, tid, 0u, simd * 16u, os, nullptr, m, ks, p);
}

#define TM_DENSETX_PIPE(NAME, K2, BOOK, BM)                                                      \
    kernel void NAME(TM_ARGS) {                                                                  \
        (void)suh; (void)book; (void)bias; (void)bits;                                           \
        uint nblk = n >> 7u, ob = tg.x % nblk, p = tg.x / nblk, r0 = tg.y * uint(BM);            \
        if (ob >= nblk || p >= ks || r0 >= m) return;                                            \
        threadgroup union { half ws[128u * TM_TX32_WS]; float os[16u * 128u]; } scratch;         \
        tm_tx_dense_pipe<K2, BOOK, BM>(                                                          \
            (device const half *)x + ulong(r0) * k, tm_walk<K2, BOOK>(w, n, k, ks, ob, p),       \
            svh, out, n, k, turned, ob, r0, min(uint(BM), m - r0), tid,                          \
            scratch.ws, scratch.os, m, ks, p);                                                   \
    }

#define TM_DENSETX_PIPE_SET(TAG, KN, K2, BOOK)                                                   \
    TM_DENSETX_PIPE(tm_densetx16_##TAG##_##KN, K2, BOOK, 16u)                                    \
    TM_DENSETX_PIPE(tm_densetx32_##TAG##_##KN, K2, BOOK, 32u)                                    \
    TM_DENSETX_PIPE(tm_densetx_##TAG##_##KN, K2, BOOK, 64u)                                      \
    TM_DENSETX_PIPE(tm_densetx128_##TAG##_##KN, K2, BOOK, 128u)

TM_DENSETX_PIPE_SET(mul1f16, k5, 10u, TM_BOOK_MUL1_F16)
TM_DENSETX_PIPE_SET(mul1f16, k6, 12u, TM_BOOK_MUL1_F16)
TM_DENSETX_PIPE_SET(pmcgx, k4, 8u, TM_BOOK_PMCGX)
TM_DENSETX_PIPE_SET(pmul1xf16, k2, 4u, TM_BOOK_PMUL1X_F16)
TM_DENSETX_PIPE_SET(pmul1xf16, k2p5, 5u, TM_BOOK_PMUL1X_F16)
TM_DENSETX_PIPE_SET(pmul1xf16, k3, 6u, TM_BOOK_PMUL1X_F16)
TM_DENSETX_PIPE_SET(pmul1xf16, k4, 8u, TM_BOOK_PMUL1X_F16)
TM_DENSETX_PIPE_SET(pmul1xf16, k4p5, 9u, TM_BOOK_PMUL1X_F16)

// Pipelined sub-16KB 1x8 single-simdgroup picked tensor-op prefill.
template <uint K2, uint BOOK, uint BM>
static inline void tm_tx_pick_pipe(
    device const half *xt, TmWalk walk, device const float *sv, ulong sv_off,
    device const float *extra, device float *out, uint n, uint k, uint post, float cap,
    uint turned, uint ob, uint nr, uint tid, threadgroup half *ws, threadgroup float *os,
    threadgroup const uint *row_ids) {
    uint simd = tid >> 5u;
    auto acc = tm_tx_fast_accum_pipe<K2, BOOK, TM_TX32_KC, TM_TX32_WS, BM, false, false, half, float>(
        xt, 0u, walk, k, tid, ws);
    tm_tx_store_ex<true, 16u, 8u>(
        acc, acc, tm_book_scale<BOOK>(), sv, sv_off, extra, out, n, post, cap,
        turned, ob, 0u, nr, tid, 0u, simd * 16u, os, row_ids);
}

#define TM_PICKTX_PIPE_CALL(K2, BOOK, BM, H, UNUSED)                                             \
    tm_tx_pick_pipe<K2, BOOK, H>(                                                                \
        xh + ulong(t) * uint(BM) * k, tm_picked_walk<K2, BOOK>(w, mat, n, k, ob),                \
        sv, ulong(e) * n, extra, out, n, k, post, cap, turned, ob, nr, tid,                      \
        scratch.ws, scratch.os, row_ids)

#define TM_PICKTX_PIPE(NAME, K2, BOOK, BM)                                                       \
    kernel void NAME(TM_PICKED_PF_ARGS, device const half *xh [[buffer(18)]]) {                  \
        (void)x; (void)su; (void)repeat; (void)book;                                             \
        threadgroup union { half ws[128u * TM_TX32_WS]; float os[16u * 128u]; } scratch;         \
        TM_PICK_TILE_START(BM)                                                                   \
        TM_PICKTX_LADDER(TM_PICKTX_PIPE_CALL, K2, BOOK, BM, nullptr)                             \
    }

#define TM_PICKTX_PIPE_SET(TAG, KN, K2, BOOK)                                                    \
    TM_PICKTX_PIPE(tm_picktx16_##TAG##_##KN##_t, K2, BOOK, 16u)                                  \
    TM_PICKTX_PIPE(tm_picktx32_##TAG##_##KN##_t, K2, BOOK, 32u)                                  \
    TM_PICKTX_PIPE(tm_picktx_##TAG##_##KN##_t, K2, BOOK, 64u)

TM_PICKTX_PIPE_SET(pmul1xf16, k2, 4u, TM_BOOK_PMUL1X_F16)
TM_PICKTX_PIPE_SET(pmul1xf16, k2p5, 5u, TM_BOOK_PMUL1X_F16)
TM_PICKTX_PIPE_SET(pmul1xf16, k3, 6u, TM_BOOK_PMUL1X_F16)
TM_PICKTX_PIPE_SET(pmul1xf16, k4, 8u, TM_BOOK_PMUL1X_F16)
TM_PICKTX_PIPE_SET(mul1f16, k6, 12u, TM_BOOK_MUL1_F16)
TM_PICKTX_PIPE_SET(q7x, k1, 4u, TM_BOOK_Q7X)
TM_PICKTX_PIPE_SET(q7x, k1p25, 5u, TM_BOOK_Q7X)

// Decodes one or two pmul1x-f16 tiles into stride-WS scratch.
template <uint K2, uint WS = 32u, bool COOP = false>
static inline void tm_sg_dec(
    uint2 raw0, uint2 raw1, TmWordMap wm, uint sh, uint rsh, uint rsh3,
    threadgroup half *dst, uint wrt) {
    half4 wa, wb;
    tm_decode_fetched<K2, TM_BOOK_PMUL1X_F16>(raw0.x, raw0.y, 0u, wm, sh, rsh, rsh3, wa, wb);
    tm_tx_put<half, WS>(dst + wrt, wa, wb);
    if constexpr (!COOP) {
        tm_decode_fetched<K2, TM_BOOK_PMUL1X_F16>(raw1.x, raw1.y, 0u, wm, sh, rsh, rsh3, wa, wb);
        tm_tx_put<half, WS>(dst + 16u + wrt, wa, wb);
    } else {
        (void)raw1;
    }
}

// Synchronizes threadgroup or simdgroup scratch between decode chunks.
template <bool COOP>
static inline void tm_sg_sync() {
    if constexpr (COOP) threadgroup_barrier(mem_flags::mem_threadgroup);
    else simdgroup_barrier(mem_flags::mem_threadgroup);
}

// Loads packed tile words for one lane.
template <uint K2>
static inline uint2 tm_sg_load(device const uint *tp, uint off, uint lane, TmWordMap wm) {
    if constexpr (K2 == 8u) return uint2(tp[off + lane], 0u);
    else return uint2(tp[off + wm.i0], tp[off + wm.i1]);
}

// Emits split-K partials or rotated full output from scratch.
template <uint H, bool SPLIT, typename Acc>
static inline void tm_densetx_sg_emit(
    thread Acc &acc, device const float *svh, device float *out, uint m, uint n, uint turned,
    uint ob, uint p, uint ks, uint r0, uint nr, uint r_base, uint simd, uint lane,
    threadgroup float *os) {
    using TgF = tensor<threadgroup float, extents<int32_t, 16, int32_t(H)>, tensor_inline>;
    constexpr int32_t STRIDE = SPLIT ? 16 : 128;
    threadgroup float *dst = SPLIT ? (os + simd * (32u * 16u)) : (os + simd * 16u);
    if constexpr (SPLIT) simdgroup_barrier(mem_flags::mem_threadgroup);
    else threadgroup_barrier(mem_flags::mem_threadgroup);
    TgF to(dst, extents<int32_t, 16, int32_t(H)>(), array<int32_t, 2>({1, STRIDE}));
    acc.store(to);
    if constexpr (SPLIT) simdgroup_barrier(mem_flags::mem_threadgroup);
    else threadgroup_barrier(mem_flags::mem_threadgroup);
    float bscale = tm_book_scale<TM_BOOK_PMUL1X_F16>();
    if constexpr (SPLIT) {
        uint lr = lane >> 2u, lc4 = (lane & 3u) << 2u;
        device float *pbase =
            out + (ulong(ob) * ks + p) * ulong(m) * 128ull + (simd << 4u) + lc4;
        #pragma unroll
        for (uint r = 0u; r < H; r += 8u) {
            uint row = r + lr;
            if (r_base + row < nr) {
                float4 y = *(threadgroup const float4 *)(dst + row * 16u + lc4) * bscale;
                *(device float4 *)(pbase + ulong(r0 + r_base + row) * 128ull) = y;
            }
        }
    } else {
        uint base = (ob << 7u) + (lane << 2u);
        bool turn_out = (turned & 2u) != 0u, scale_out = (turned & 4u) != 0u;
        float4 sc = scale_out ? *(device const float4 *)(svh + base) : float4(1.0f);
        #pragma unroll
        for (uint ri = 0u; ri < H / 8u; ri++) {
            uint row = simd + ri * 8u;
            if (r_base + row < nr) {
                float4 y =
                    float4(*(threadgroup const packed_float4 *)(os + row * 128u + (lane << 2u)))
                    * bscale;
                if (turn_out) y = tm_turn_out(y, sc, lane);
                *(device float4 *)(out + ulong(r0 + r_base + row) * n + base) = y;
            }
        }
    }
}

// Runs one chunk across one or two row halves.
template <uint H1, uint H2, typename Tb, typename Op1, typename Acc1, typename Op2, typename Acc2>
static inline void tm_sg_chunk(
    device const half *xp, uint k, thread Tb &tb,
    thread Op1 &op1, thread Acc1 &acc1, thread Op2 &op2, thread Acc2 &acc2) {
    using Ta1 = tensor<device half, extents<int32_t, 32, int32_t(H1)>, tensor_inline>;
    Ta1 ta1((device half *)(xp), extents<int32_t, 32, int32_t(H1)>(), array<int32_t, 2>({1, int(k)}));
    op1.run(ta1, tb, acc1);
    if constexpr (H2 > 0u) {
        using Ta2 = tensor<device half, extents<int32_t, 32, int32_t(H2)>, tensor_inline>;
        Ta2 ta2((device half *)(xp + ulong(H1) * k), extents<int32_t, 32, int32_t(H2)>(),
                array<int32_t, 2>({1, int(k)}));
        op2.run(ta2, tb, acc2);
    }
}

// Double-buffered single-SG or cooperative K-loop with stride WS.
template <uint K2, uint H1, uint H2, uint WS, bool COOP,
          typename Op1, typename Acc1, typename Op2, typename Acc2>
static inline void tm_sg_loop_ex(
    device const half *xt, TmWalk walk, uint k, uint ws_idx, uint cg, uint lane,
    threadgroup half *ws, thread Op1 &op1, thread Acc1 &acc1, thread Op2 &op2, thread Acc2 &acc2,
    uint sg_p = 0u) {
    if (walk.blocks == 0u) return;
    constexpr uint TW = tm_tile_words<K2, TM_BOOK_PMUL1X_F16>();
    constexpr uint STEP = 8u * TW;
    using TbS = tensor<threadgroup half, extents<int32_t, 32, 16>, tensor_inline>;
    TmWordMap wm = tm_word_map<K2, TM_BOOK_PMUL1X_F16>(lane);
    uint sh = (K2 == 8u) ? 20u : wm.sh;
    uint rsh = 32u - sh, rsh3 = 26u - sh;
    uint wrt = (lane >> 2u) * WS + ((lane & 3u) << 1u) + (COOP ? (sg_p << 4u) : 0u);
    threadgroup half *ws0 = ws + ws_idx * (2u * 16u * WS);
    threadgroup half *ws1 = ws0 + (16u * WS);
    auto tb_e = extents<int32_t, 32, 16>();
    TbS tb0(ws0, tb_e, array<int32_t, 2>({1, int(WS)}));
    TbS tb1(ws1, tb_e, array<int32_t, 2>({1, int(WS)}));
    device const uint *tp =
        (device const uint *)walk.at + cg * TW + (COOP ? (sg_p * STEP) : 0u);
    ulong wstride = walk.stride >> 2u;
    device const half *xp = xt + (ulong(walk.first) << 7u);
    uint2 r0w = tm_sg_load<K2>(tp, 0u, lane, wm), r1w = uint2(0u);
    uint2 r2w = tm_sg_load<K2>(tp, 2u * STEP, lane, wm), r3w = uint2(0u);
    if constexpr (!COOP) {
        r1w = tm_sg_load<K2>(tp, STEP, lane, wm);
        r3w = tm_sg_load<K2>(tp, 3u * STEP, lane, wm);
    }
    tm_sg_dec<K2, WS, COOP>(r0w, r1w, wm, sh, rsh, rsh3, ws0, wrt);
    r0w = tm_sg_load<K2>(tp, 4u * STEP, lane, wm);
    if constexpr (!COOP) r1w = tm_sg_load<K2>(tp, 5u * STEP, lane, wm);
    tm_sg_sync<COOP>();
    for (uint b = 0u; b < walk.blocks; b++) {
        bool has_nxt = (b + 1u) < walk.blocks;
        tm_sg_chunk<H1, H2>(xp, k, tb0, op1, acc1, op2, acc2);
        tm_sg_dec<K2, WS, COOP>(r2w, r3w, wm, sh, rsh, rsh3, ws1, wrt);
        r2w = tm_sg_load<K2>(tp, 6u * STEP, lane, wm);
        if constexpr (!COOP) r3w = tm_sg_load<K2>(tp, 7u * STEP, lane, wm);
        tm_sg_sync<COOP>();

        tm_sg_chunk<H1, H2>(xp + 32u, k, tb1, op1, acc1, op2, acc2);
        tm_sg_dec<K2, WS, COOP>(r0w, r1w, wm, sh, rsh, rsh3, ws0, wrt);
        if (has_nxt) {
            tp += wstride;
            r0w = tm_sg_load<K2>(tp, 0u, lane, wm);
            if constexpr (!COOP) r1w = tm_sg_load<K2>(tp, STEP, lane, wm);
        }
        tm_sg_sync<COOP>();

        tm_sg_chunk<H1, H2>(xp + 64u, k, tb0, op1, acc1, op2, acc2);
        tm_sg_dec<K2, WS, COOP>(r2w, r3w, wm, sh, rsh, rsh3, ws1, wrt);
        if (has_nxt) {
            r2w = tm_sg_load<K2>(tp, 2u * STEP, lane, wm);
            if constexpr (!COOP) r3w = tm_sg_load<K2>(tp, 3u * STEP, lane, wm);
        }
        tm_sg_sync<COOP>();

        tm_sg_chunk<H1, H2>(xp + 96u, k, tb1, op1, acc1, op2, acc2);
        if (has_nxt) {
            tm_sg_dec<K2, WS, COOP>(r0w, r1w, wm, sh, rsh, rsh3, ws0, wrt);
            r0w = tm_sg_load<K2>(tp, 4u * STEP, lane, wm);
            if constexpr (!COOP) r1w = tm_sg_load<K2>(tp, 5u * STEP, lane, wm);
            tm_sg_sync<COOP>();
        }
        xp += 128u;
    }
}

// Emits sub-128 BN k4 accumulators to partial or direct output.
template <uint H, bool FORCE_SK, typename Acc>
static inline void tm_densetx_sg_emit_sub(
    thread Acc &acc, device float *out, uint m, uint n, uint turned,
    uint ob, uint p, uint ks, uint r0, uint nr, uint r_base,
    uint cg, uint lane, threadgroup float *dst) {
    using TgF = tensor<threadgroup float, extents<int32_t, 16, int32_t(H)>, tensor_inline>;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    TgF to(dst, extents<int32_t, 16, int32_t(H)>(), array<int32_t, 2>({1, 16}));
    acc.store(to);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float bscale = tm_book_scale<TM_BOOK_PMUL1X_F16>();
    uint lr = lane >> 2u, lc4 = (lane & 3u) << 2u;
    bool part_out = FORCE_SK || ks > 1u || ((turned & 4096u) != 0u);
    ulong row_stride = part_out ? 128ull : ulong(n);
    device float *pbase = part_out
        ? (out + (ulong(ob) * ks + p) * ulong(m) * 128ull + (cg << 4u) + lc4)
        : (out + (ulong(ob) << 7u) + (cg << 4u) + lc4);
    #pragma unroll
    for (uint r = 0u; r < H; r += 8u) {
        uint row = r + lr;
        if (r_base + row < nr) {
            float4 y = *(threadgroup const float4 *)(dst + row * 16u + lc4) * bscale;
            *(device float4 *)(pbase + ulong(r0 + r_base + row) * row_stride) = y;
        }
    }
}

// Zero-initialized single-simdgroup Hx16x32 cooperative accumulator.
template <uint H, typename Op>
static inline auto tm_sg_zero_acc(thread Op &op) {
    using Ta = tensor<device half, extents<int32_t, 32, int32_t(H)>, tensor_inline>;
    using Tb = tensor<threadgroup half, extents<int32_t, 32, 16>, tensor_inline>;
    auto acc = op.template get_destination_cooperative_tensor<Ta, Tb, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    return acc;
}

#define TM_SG_ACC(H, OP, ACC)                                                                    \
    constexpr auto OP##_desc = matmul2d_descriptor(                                              \
        (H), 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);        \
    matmul2d<OP##_desc, execution_simdgroup> OP;                                                 \
    auto ACC = tm_sg_zero_acc<(H)>(OP)

// Single-simdgroup double-buffered dense matmul body.
template <uint K2, uint BM, bool FORCE_SK = false, bool SUB_BN = false>
static inline void tm_densetx_sg_body(
    device const half *xt, device const uchar *w, device const float *svh,
    device float *out, uint m, uint n, uint k, uint ks, uint turned,
    uint ob, uint p, uint r0, uint nr, uint tid,
    threadgroup half *ws, threadgroup float *os, uint sg_off = 0u) {
    constexpr uint H1 = (BM > 32u) ? 32u : BM;
    constexpr uint H2 = (BM > 32u) ? (BM - 32u) : 0u;
    constexpr uint WS = SUB_BN ? 40u : 32u;
    uint simd = tid >> 5u, cg = SUB_BN ? (sg_off + simd) : simd, lane = tid & 31u;
    threadgroup float *priv = (threadgroup float *)(ws + simd * (2u * 16u * 40u));
    TmWalk walk = tm_walk<K2, TM_BOOK_PMUL1X_F16>(w, n, k, ks, ob, p);
    TM_SG_ACC(H1, op1, acc1);
    if constexpr (H2 > 0u) {
        TM_SG_ACC(H2, op2, acc2);
        tm_sg_loop_ex<K2, H1, H2, WS, false>(xt, walk, k, simd, cg, lane, ws, op1, acc1, op2, acc2);
        if constexpr (SUB_BN) {
            tm_densetx_sg_emit_sub<H1, FORCE_SK>(
                acc1, out, m, n, turned, ob, p, ks, r0, nr, 0u, cg, lane, priv);
            if (nr > 32u) {
                tm_densetx_sg_emit_sub<H2, FORCE_SK>(
                    acc2, out, m, n, turned, ob, p, ks, r0, nr, 32u, cg, lane, priv);
            }
        } else if (FORCE_SK || ks > 1u) {
            tm_densetx_sg_emit<H1, true>(
                acc1, svh, out, m, n, turned, ob, p, ks, r0, nr, 0u, simd, lane, os);
            if (nr > 32u) {
                tm_densetx_sg_emit<H2, true>(
                    acc2, svh, out, m, n, turned, ob, p, ks, r0, nr, 32u, simd, lane, os);
            }
        } else {
            tm_densetx_sg_emit<H1, false>(
                acc1, svh, out, m, n, turned, ob, p, ks, r0, nr, 0u, simd, lane, os);
            if (nr > 32u) {
                tm_densetx_sg_emit<H2, false>(
                    acc2, svh, out, m, n, turned, ob, p, ks, r0, nr, 32u, simd, lane, os);
            }
        }
    } else {
        tm_sg_loop_ex<K2, H1, 0u, WS, false>(xt, walk, k, simd, cg, lane, ws, op1, acc1, op1, acc1);
        if constexpr (SUB_BN) {
            tm_densetx_sg_emit_sub<H1, FORCE_SK>(
                acc1, out, m, n, turned, ob, p, ks, r0, nr, 0u, cg, lane, priv);
        } else if (FORCE_SK || ks > 1u) {
            tm_densetx_sg_emit<H1, true>(
                acc1, svh, out, m, n, turned, ob, p, ks, r0, nr, 0u, simd, lane, os);
        } else {
            tm_densetx_sg_emit<H1, false>(
                acc1, svh, out, m, n, turned, ob, p, ks, r0, nr, 0u, simd, lane, os);
        }
    }
}

// Dispatches tile to tightest row height for nr.
template <uint K2, uint BM, bool FORCE_SK>
static inline void tm_densetx_sg_dispatch(
    device const half *xt, device const uchar *w, device const float *svh,
    device float *out, uint m, uint n, uint k, uint ks, uint turned,
    uint ob, uint p, uint r0, uint nr, uint tid,
    threadgroup half *ws, threadgroup float *os) {
    if constexpr (BM <= 32u) {
        tm_densetx_sg_body<K2, BM, FORCE_SK>(
            xt, w, svh, out, m, n, k, ks, turned, ob, p, r0, nr, tid, ws, os);
    } else if constexpr (BM == 48u) {
        if (nr > 32u) {
            tm_densetx_sg_body<K2, 48u, FORCE_SK>(
                xt, w, svh, out, m, n, k, ks, turned, ob, p, r0, nr, tid, ws, os);
        } else if (nr > 16u) {
            tm_densetx_sg_body<K2, 32u, FORCE_SK>(
                xt, w, svh, out, m, n, k, ks, turned, ob, p, r0, nr, tid, ws, os);
        } else if (nr > 8u) {
            tm_densetx_sg_body<K2, 16u, FORCE_SK>(
                xt, w, svh, out, m, n, k, ks, turned, ob, p, r0, nr, tid, ws, os);
        } else {
            tm_densetx_sg_body<K2, 8u, FORCE_SK>(
                xt, w, svh, out, m, n, k, ks, turned, ob, p, r0, nr, tid, ws, os);
        }
    } else {
        if (nr > 48u) {
            tm_densetx_sg_body<K2, 64u, FORCE_SK>(
                xt, w, svh, out, m, n, k, ks, turned, ob, p, r0, nr, tid, ws, os);
        } else if (nr > 32u) {
            tm_densetx_sg_body<K2, 48u, FORCE_SK>(
                xt, w, svh, out, m, n, k, ks, turned, ob, p, r0, nr, tid, ws, os);
        } else if (nr > 16u) {
            tm_densetx_sg_body<K2, 32u, FORCE_SK>(
                xt, w, svh, out, m, n, k, ks, turned, ob, p, r0, nr, tid, ws, os);
        } else if (nr > 8u) {
            tm_densetx_sg_body<K2, 16u, FORCE_SK>(
                xt, w, svh, out, m, n, k, ks, turned, ob, p, r0, nr, tid, ws, os);
        } else {
            tm_densetx_sg_body<K2, 8u, FORCE_SK>(
                xt, w, svh, out, m, n, k, ks, turned, ob, p, r0, nr, tid, ws, os);
        }
    }
}

#define TM_DENSETX_SG(NAME, K2, BM)                                                              \
    kernel void NAME(TM_ARGS) {                                                                  \
        (void)suh; (void)book; (void)bias; (void)bits;                                           \
        uint nblk = n >> 7u, ob = tg.x % nblk, p = tg.x / nblk, r0 = tg.y * uint(BM);            \
        if (ob >= nblk || p >= ks || r0 >= m) return;                                            \
        threadgroup union {                                                                      \
            half ws[2u * 128u * 32u];                                                            \
            float os[32u * 128u];                                                                \
        } scratch;                                                                               \
        tm_densetx_sg_dispatch<K2, BM, false>(                                                   \
            (device const half *)x + ulong(r0) * k, w, svh, out, m, n, k, ks, turned,            \
            ob, p, r0, min(uint(BM), m - r0), tid, scratch.ws, scratch.os);                      \
    }

#define TM_DENSETX_SG_SET(KN, K2)                                                                \
    TM_DENSETX_SG(tm_densetx8_sg_pmul1xf16_##KN, K2, 8u)                                         \
    TM_DENSETX_SG(tm_densetx16_sg_pmul1xf16_##KN, K2, 16u)                                       \
    TM_DENSETX_SG(tm_densetx32_sg_pmul1xf16_##KN, K2, 32u)                                       \
    TM_DENSETX_SG(tm_densetx48_sg_pmul1xf16_##KN, K2, 48u)                                       \
    TM_DENSETX_SG(tm_densetx64_sg_pmul1xf16_##KN, K2, 64u)

TM_DENSETX_SG_SET(k3, 6u)
TM_DENSETX_SG_SET(k4, 8u)

#define TM_DENSETX_GU_ARGS                                                                       \
    device const half *xh [[buffer(0)]], device const uchar *g_w [[buffer(1)]],                  \
    device const uchar *u_w [[buffer(2)]], device float *out [[buffer(3)]],                      \
    constant uint &m [[buffer(4)]], constant uint &n [[buffer(5)]],                              \
    constant uint &k [[buffer(6)]], constant uint &ks [[buffer(7)]],                             \
    constant uint &u_xh_off [[buffer(8)]],                                                       \
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

// Unpacked dual gate+up grid coordinates and projection pointers.
struct TmGuGrid {
    device const half *xs;
    device const uchar *w;
    device float *out;
    uint ob, p, r0, sg_off;
    bool ok;
};

template <uint BM, uint BN>
static inline TmGuGrid tm_gu_grid(
    device const half *xh, device const uchar *g_w, device const uchar *u_w, device float *out,
    uint m, uint n, uint k, uint ks, uint u_xh_off, uint3 tg) {
    constexpr uint NSG = BN >> 4u, SUB = 128u / BN;
    uint nblk = n / BN, half_x = nblk * ks, r0 = tg.y * BM;
    if (tg.x >= 2u * half_x || r0 >= m) return {nullptr, nullptr, nullptr, 0u, 0u, 0u, 0u, false};
    uint proj = uint(tg.x >= half_x), lx = tg.x - proj * half_x;
    uint ob_raw = lx % nblk, p = lx / nblk;
    return {
        xh + (proj ? ulong(u_xh_off) : 0ull) + ulong(r0) * k,
        proj ? u_w : g_w,
        out + (proj ? (ulong(ks) * ulong(m) * ulong(n)) : 0ull),
        ob_raw / SUB, p, r0, (ob_raw % SUB) * NSG, true,
    };
}

// Fused dual gate+up single-simdgroup 16KB dense partial matmul.
#define TM_DENSETX_GU_SG(NAME, K2, BM)                                                           \
    kernel void NAME(TM_DENSETX_GU_ARGS) {                                                       \
        TmGuGrid g = tm_gu_grid<BM, 128u>(xh, g_w, u_w, out, m, n, k, ks, u_xh_off, tg);         \
        if (!g.ok) return;                                                                       \
        threadgroup union {                                                                      \
            half ws[2u * 128u * 32u];                                                            \
            float os[32u * 128u];                                                                \
        } scratch;                                                                               \
        tm_densetx_sg_dispatch<K2, BM, true>(                                                    \
            g.xs, g.w, nullptr, g.out, m, n, k, ks, 0u,                                          \
            g.ob, g.p, g.r0, min(uint(BM), m - g.r0), tid, scratch.ws, scratch.os);              \
    }

#define TM_DENSETX_GU_SG_SET(KN, K2)                                                             \
    TM_DENSETX_GU_SG(tm_densetx8_gu_sg_pmul1xf16_##KN, K2, 8u)                                   \
    TM_DENSETX_GU_SG(tm_densetx16_gu_sg_pmul1xf16_##KN, K2, 16u)                                 \
    TM_DENSETX_GU_SG(tm_densetx32_gu_sg_pmul1xf16_##KN, K2, 32u)                                 \
    TM_DENSETX_GU_SG(tm_densetx48_gu_sg_pmul1xf16_##KN, K2, 48u)                                 \
    TM_DENSETX_GU_SG(tm_densetx64_gu_sg_pmul1xf16_##KN, K2, 64u)

TM_DENSETX_GU_SG_SET(k3, 6u)
TM_DENSETX_GU_SG_SET(k4, 8u)

// Cooperative two-SG dense k4 matmul (split-K or row-half).
template <uint BM, uint BN, bool FORCE_SK>
static inline void tm_densetx_sg_k4_coop(
    device const half *xt, device const uchar *w, device float *out,
    uint m, uint n, uint k, uint ks, uint turned,
    uint ob, uint p, uint r0, uint nr, uint sg_off, uint tid,
    threadgroup half *ws) {
    constexpr uint H = (BM <= 8u) ? 8u : (BM >> 1u), NSG_N = BN >> 4u;
    uint simd = tid >> 5u, lane = tid & 31u;
    uint sg_p = (NSG_N == 2u) ? (simd >> 1u) : simd;
    uint sg_n = (NSG_N == 2u) ? (simd & 1u) : 0u;
    uint cg = sg_off + sg_n;
    TmWalk walk = tm_walk<8u, TM_BOOK_PMUL1X_F16>(w, n, k, ks, ob, p);
    TM_SG_ACC(H, op, acc);
    if constexpr (BM <= 8u) {
        using TgF = tensor<threadgroup float, extents<int32_t, 16, 8>, tensor_inline>;
        uint mid = (walk.blocks + 1u) >> 1u;
        uint b0 = (sg_p == 0u) ? 0u : mid, b1 = (sg_p == 0u) ? mid : walk.blocks;
        TmWalk sub = {b1 - b0, walk.first + b0, walk.stride, walk.at + ulong(b0) * walk.stride};
        tm_sg_loop_ex<8u, 8u, 0u, 40u, false>(xt, sub, k, simd, cg, lane, ws, op, acc, op, acc);
        threadgroup float *priv = (threadgroup float *)(ws + simd * (2u * 16u * 40u));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        TgF to(priv, extents<int32_t, 16, 8>(), array<int32_t, 2>({1, 16}));
        acc.store(to);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_p == 0u) {
            threadgroup const float *p0 = (threadgroup const float *)(ws + sg_n * (2u * 16u * 40u));
            threadgroup const float *p1 =
                (threadgroup const float *)(ws + (NSG_N + sg_n) * (2u * 16u * 40u));
            uint row = lane >> 2u, lc4 = (lane & 3u) << 2u;
            if (row < nr) {
                bool part_out = FORCE_SK || ks > 1u || ((turned & 4096u) != 0u);
                ulong row_stride = part_out ? 128ull : ulong(n);
                device float *pbase = part_out
                    ? (out + (ulong(ob) * ks + p) * ulong(m) * 128ull + (cg << 4u) + lc4)
                    : (out + (ulong(ob) << 7u) + (cg << 4u) + lc4);
                float4 y = (*(threadgroup const float4 *)(p0 + row * 16u + lc4)
                            + *(threadgroup const float4 *)(p1 + row * 16u + lc4))
                    * tm_book_scale<TM_BOOK_PMUL1X_F16>();
                *(device float4 *)(pbase + ulong(r0 + row) * row_stride) = y;
            }
        }
        return;
    }
    tm_sg_loop_ex<8u, H, 0u, 40u, true>(
        xt + (sg_p ? ulong(H) * k : 0ull), walk, k, sg_n, cg, lane, ws, op, acc, op, acc, sg_p);
    threadgroup float *priv = (threadgroup float *)(ws + sg_n * (2u * 16u * 40u));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_p == 0u) {
        tm_densetx_sg_emit_sub<H, FORCE_SK>(
            acc, out, m, n, turned, ob, p, ks, r0, nr, 0u, cg, lane, priv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_p == 1u) {
        tm_densetx_sg_emit_sub<H, FORCE_SK>(
            acc, out, m, n, turned, ob, p, ks, r0, nr, H, cg, lane, priv);
    }
}

// Dispatches sub-128 BN dense k4 single-SG or cooperative body.
template <uint BM, uint BN, bool COOP, bool FORCE_SK>
static inline void tm_densetx_sg_k4_run(
    device const half *xt, device const uchar *w, device float *out,
    uint m, uint n, uint k, uint ks, uint turned,
    uint ob, uint p, uint r0, uint nr, uint sg_off, uint tid,
    threadgroup half *ws) {
    if constexpr (!COOP) {
        tm_densetx_sg_body<8u, BM, FORCE_SK, true>(
            xt, w, nullptr, out, m, n, k, ks, turned, ob, p, r0, nr, tid, ws, nullptr, sg_off);
    } else {
        tm_densetx_sg_k4_coop<BM, BN, FORCE_SK>(
            xt, w, out, m, n, k, ks, turned, ob, p, r0, nr, sg_off, tid, ws);
    }
}

#define TM_DENSETX_SG_SUB(NAME, BM, BN, COOP)                                                    \
    kernel void NAME(TM_ARGS) {                                                                  \
        (void)suh; (void)svh; (void)book; (void)bias; (void)bits;                                \
        constexpr uint NSG = (BN) >> 4u, SUB = 128u / (BN);                                      \
        constexpr uint SM_MULT = ((COOP) && (BM) <= 8u) ? 2u : 1u;                               \
        uint nblk = n / (BN), ob_raw = tg.x % nblk, p = tg.x / nblk, r0 = tg.y * uint(BM);       \
        if (ob_raw >= nblk || p >= ks || r0 >= m) return;                                        \
        uint ob = ob_raw / SUB, sg_off = (ob_raw % SUB) * NSG;                                   \
        threadgroup union {                                                                      \
            half ws[2u * SM_MULT * (BN) * 40u];                                                  \
            float4 align;                                                                        \
        } scratch;                                                                               \
        tm_densetx_sg_k4_run<BM, BN, COOP, false>(                                               \
            (device const half *)x + ulong(r0) * k, w, out, m, n, k, ks, turned,                 \
            ob, p, r0, min(uint(BM), m - r0), sg_off, tid, scratch.ws);                          \
    }

#define TM_DENSETX_GU_SG_SUB(NAME, BM, BN, COOP)                                                 \
    kernel void NAME(TM_DENSETX_GU_ARGS) {                                                       \
        constexpr uint SM_MULT = ((COOP) && (BM) <= 8u) ? 2u : 1u;                               \
        TmGuGrid g = tm_gu_grid<BM, BN>(xh, g_w, u_w, out, m, n, k, ks, u_xh_off, tg);           \
        if (!g.ok) return;                                                                       \
        threadgroup union {                                                                      \
            half ws[2u * SM_MULT * (BN) * 40u];                                                  \
            float4 align;                                                                        \
        } scratch;                                                                               \
        tm_densetx_sg_k4_run<BM, BN, COOP, true>(                                                \
            g.xs, g.w, g.out, m, n, k, ks, 0u,                                                   \
            g.ob, g.p, g.r0, min(uint(BM), m - g.r0), g.sg_off, tid, scratch.ws);                \
    }

#define TM_DENSETX_SUB_SET(TAG, BN)                                                              \
    TM_DENSETX_SG_SUB(tm_densetx8_sg##TAG##_pmul1xf16_k4, 8u, BN, false)                         \
    TM_DENSETX_SG_SUB(tm_densetx16_sg##TAG##_pmul1xf16_k4, 16u, BN, false)                       \
    TM_DENSETX_SG_SUB(tm_densetx24_sg##TAG##_pmul1xf16_k4, 24u, BN, false)                       \
    TM_DENSETX_SG_SUB(tm_densetx32_sg##TAG##_pmul1xf16_k4, 32u, BN, false)                       \
    TM_DENSETX_SG_SUB(tm_densetx40_sg##TAG##_pmul1xf16_k4, 40u, BN, false)                       \
    TM_DENSETX_SG_SUB(tm_densetx48_sg##TAG##_pmul1xf16_k4, 48u, BN, false)                       \
    TM_DENSETX_SG_SUB(tm_densetx64_sg##TAG##_pmul1xf16_k4, 64u, BN, false)                       \
    TM_DENSETX_GU_SG_SUB(tm_densetx8_gu_sg##TAG##_pmul1xf16_k4, 8u, BN, false)                   \
    TM_DENSETX_GU_SG_SUB(tm_densetx16_gu_sg##TAG##_pmul1xf16_k4, 16u, BN, false)                 \
    TM_DENSETX_GU_SG_SUB(tm_densetx24_gu_sg##TAG##_pmul1xf16_k4, 24u, BN, false)                 \
    TM_DENSETX_GU_SG_SUB(tm_densetx32_gu_sg##TAG##_pmul1xf16_k4, 32u, BN, false)                 \
    TM_DENSETX_GU_SG_SUB(tm_densetx40_gu_sg##TAG##_pmul1xf16_k4, 40u, BN, false)                 \
    TM_DENSETX_GU_SG_SUB(tm_densetx48_gu_sg##TAG##_pmul1xf16_k4, 48u, BN, false)                 \
    TM_DENSETX_GU_SG_SUB(tm_densetx64_gu_sg##TAG##_pmul1xf16_k4, 64u, BN, false)

#define TM_DENSETX_COOP_SET(TAG, BN)                                                             \
    TM_DENSETX_SG_SUB(tm_densetx8_sg##TAG##c_pmul1xf16_k4, 8u, BN, true)                         \
    TM_DENSETX_SG_SUB(tm_densetx16_sg##TAG##c_pmul1xf16_k4, 16u, BN, true)                       \
    TM_DENSETX_SG_SUB(tm_densetx32_sg##TAG##c_pmul1xf16_k4, 32u, BN, true)                       \
    TM_DENSETX_SG_SUB(tm_densetx48_sg##TAG##c_pmul1xf16_k4, 48u, BN, true)                       \
    TM_DENSETX_SG_SUB(tm_densetx64_sg##TAG##c_pmul1xf16_k4, 64u, BN, true)                       \
    TM_DENSETX_GU_SG_SUB(tm_densetx8_gu_sg##TAG##c_pmul1xf16_k4, 8u, BN, true)                   \
    TM_DENSETX_GU_SG_SUB(tm_densetx16_gu_sg##TAG##c_pmul1xf16_k4, 16u, BN, true)                 \
    TM_DENSETX_GU_SG_SUB(tm_densetx32_gu_sg##TAG##c_pmul1xf16_k4, 32u, BN, true)                 \
    TM_DENSETX_GU_SG_SUB(tm_densetx48_gu_sg##TAG##c_pmul1xf16_k4, 48u, BN, true)                 \
    TM_DENSETX_GU_SG_SUB(tm_densetx64_gu_sg##TAG##c_pmul1xf16_k4, 64u, BN, true)

TM_DENSETX_SUB_SET(64, 64u)
TM_DENSETX_SUB_SET(32, 32u)
TM_DENSETX_SUB_SET(16, 16u)
TM_DENSETX_COOP_SET(32, 32u)
TM_DENSETX_COOP_SET(16, 16u)
