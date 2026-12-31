// Rotates and writes `H1` staged rows across `STRIDE` simdgroups.
template <uint H1, uint STRIDE, bool ROT_OUT>
static inline void tm_pg_sg_write_rows(
    threadgroup const float *os, device const float *sv, device const float *extra,
    device float *out, uint n, uint post, float cap, uint sv_mode, uint e, uint ob, uint nr,
    uint r_base, uint simd, uint lane, device const uint *row_ids_dev,
    device const float *down_su, uint down_su_mode, uint tile_start) {
    float bscale = tm_book_scale<TM_BOOK_PMUL1X_F16>();
    uint base = (ob << 7u) + (lane << 2u);
    float4 sv_sc = tm_load_scale4(sv, ulong(e) * n + base, sv_mode);
    float4 dsu = float4(1.0f);
    if constexpr (ROT_OUT) {
        dsu = tm_load_scale4(down_su, ulong(e) * n + base, down_su_mode);
    }
    #pragma unroll
    for (uint ri = 0u; ri < H1 / STRIDE; ri++) {
        uint r = simd + ri * STRIDE, gr = r_base + r;
        if constexpr (ROT_OUT) {
            float4 v = float4(0.0f);
            if (gr < nr) {
                float4 y = float4(*(threadgroup const packed_float4 *)(os + r * 128u + (lane << 2u))) * bscale;
                ulong off = ulong(row_ids_dev[gr]) * n + base;
                y = tm_pick_post_cap(tm_turn_out(y, sv_sc, lane), post, cap, extra, base, off);
                v = tm_turn_in(y, dsu, lane);
            }
            device half *xt = (device half *)out + ulong(tile_start) * 2ull * ulong(n);
            *(device half4 *)(xt + ulong(gr) * n + base) = half4(v);
        } else {
            if (gr >= nr) continue;
            float4 y = float4(*(threadgroup const packed_float4 *)(os + r * 128u + (lane << 2u))) * bscale;
            ulong off = ulong(row_ids_dev[gr]) * n + base;
            y = tm_pick_post_cap(tm_turn_out(y, sv_sc, lane), post, cap, extra, base, off);
            *(device float4 *)(out + off) = y;
        }
    }
}

// Emits one `H1`-row slice (`H1 <= 32`) of a single-simdgroup accumulator.
template <uint H1, bool SPLIT, bool ROT_OUT, typename Acc>
static inline void tm_pg_sg_emit_slice(
    thread Acc &acc, device const float *sv, device const float *extra, device float *out,
    uint n, uint post, float cap, uint sv_mode, uint e, uint ob, uint nr, uint r_base,
    uint simd, uint cg, uint lane, threadgroup float *priv_dst, threadgroup float *os,
    device const uint *row_ids_dev, uint rows, uint p,
    device const float *down_su, uint down_su_mode, uint tile_start) {
    constexpr uint BOOK = TM_BOOK_PMUL1X_F16;
    using TgF = tensor<threadgroup float, extents<int32_t, 16, int32_t(H1)>, tensor_inline>;
    if constexpr (SPLIT) {
        float bscale = tm_book_scale<BOOK>();
        simdgroup_barrier(mem_flags::mem_threadgroup);
        TgF to(priv_dst, extents<int32_t, 16, int32_t(H1)>(), array<int32_t, 2>({1, 16}));
        acc.store(to);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint lr = lane >> 2u, lc4 = (lane & 3u) << 2u;
        uint col_base = (ob << 7u) + (cg << 4u) + lc4;
        ulong p_off = ulong(p) * rows;
        #pragma unroll
        for (uint r0 = 0u; r0 < H1; r0 += 8u) {
            uint r = r0 + lr, gr = r_base + r;
            if (gr < nr) {
                float4 y = float4(*(threadgroup const packed_float4 *)(priv_dst + r * 16u + lc4)) * bscale;
                *(device float4 *)(out + (p_off + ulong(row_ids_dev[gr])) * n + col_base) = y;
            }
        }
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TgF to(os + simd * 16u, extents<int32_t, 16, int32_t(H1)>(), array<int32_t, 2>({1, 128}));
    acc.store(to);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tm_pg_sg_write_rows<H1, 8u, ROT_OUT>(
        os, sv, extra, out, n, post, cap, sv_mode, e, ob, nr, r_base, simd, lane,
        row_ids_dev, down_su, down_su_mode, tile_start);
}

// Shared K-loop decode context for single-simdgroup k3 kernels.
struct TmPgK3Ctx {
    TmWordMap wm;
    uint wrt0;
    uint sh;
    uint rsh;
    uint rsh3;
    device const uint *p0;
    device const uint *p1;
    ulong wstride;
};

template <uint WS>
static inline TmPgK3Ctx tm_pg_k3_ctx(TmWalk walk, uint cg, uint lane) {
    TmWordMap wm = tm_word_map<6u, TM_BOOK_PMUL1X_F16>(lane);
    TmPgK3Ptrs kp = tm_pg_k3_ptrs(walk, cg, wm);
    uint sh = wm.sh;
    return {
        wm, (lane >> 2u) * WS + ((lane & 3u) << 1u), sh, 32u - sh, 26u - sh,
        kp.p0, kp.p1, kp.stride,
    };
}

// Single-simdgroup KC=32 K-loop: 1-buffer (`S10`) or 2-buffer (`!S10`).
template <uint H1, uint WS, bool S10, bool TWO_H, typename Op, typename Acc>
static inline void tm_pgtx_sg_kloop(
    device const half *xt, TmWalk walk, uint k, uint cg, uint lane,
    threadgroup half *ws_sg, thread Op &op, thread Acc &acc1, thread Acc &acc2) {
    if (walk.blocks == 0u) return;
    constexpr uint K2 = 6u, BOOK = TM_BOOK_PMUL1X_F16, KC = 32u;
    using Ta1 = tensor<device half, extents<int32_t, 32, int32_t(H1)>, tensor_inline>;
    using TbS = tensor<threadgroup half, extents<int32_t, 32, 16>, tensor_inline>;
    TmPgK3Ctx ctx = tm_pg_k3_ctx<WS>(walk, cg, lane);
    TmWordMap wm = ctx.wm;
    uint wrt0 = ctx.wrt0, sh = ctx.sh, rsh = ctx.rsh, rsh3 = ctx.rsh3;
    auto ta_e = extents<int32_t, 32, int32_t(H1)>();
    auto tb_e = extents<int32_t, 32, 16>();
    uint ra[2], rb[2];
    device const uint *p0 = ctx.p0, *p1 = ctx.p1;
    ulong wstride = ctx.wstride;
    device const half *xp = xt + (ulong(walk.first) << 7u);
    tm_tx_k3_fetch(p0, p1, 0u, ra, rb);
    if constexpr (S10) {
        TbS tb(ws_sg, tb_e, array<int32_t, 2>({1, int(WS)}));
        for (uint b = 0u; b < walk.blocks; b++) {
            bool has_nxt = (b + 1u) < walk.blocks;
            #pragma unroll
            for (uint c = 0u; c < 4u; c++) {
                tm_tx_decode_chunk<K2, BOOK, half, KC, WS, false>(
                    ra, rb, ra, wm, sh, rsh, rsh3, ws_sg, wrt0);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (c < 3u) {
                    uint foff = (c == 0u) ? 384u : ((c == 1u) ? 768u : 1152u);
                    tm_tx_k3_fetch(p0, p1, foff, ra, rb);
                } else if (has_nxt) {
                    p0 += wstride;
                    p1 += wstride;
                    tm_tx_k3_fetch(p0, p1, 0u, ra, rb);
                }
                Ta1 ta1((device half *)(xp + c * 32u), ta_e, array<int32_t, 2>({1, int(k)}));
                op.run(ta1, tb, acc1);
                if constexpr (TWO_H) {
                    Ta1 ta2(
                        (device half *)(xp + 16ull * k + c * 32u), ta_e,
                        array<int32_t, 2>({1, int(k)}));
                    op.run(ta2, tb, acc2);
                }
                if (c < 3u || has_nxt) simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            xp += 128u;
        }
    } else {
        (void)acc2;
        threadgroup half *ws1 = ws_sg + (16u * WS);
        tm_tx_decode_chunk<K2, BOOK, half, KC, WS, false>(
            ra, rb, ra, wm, sh, rsh, rsh3, ws_sg, wrt0);
        tm_tx_k3_fetch(p0, p1, 384u, ra, rb);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = 0u; b < walk.blocks; b++) {
            bool has_nxt = (b + 1u) < walk.blocks;
            #pragma unroll
            for (uint c = 0u; c < 4u; c++) {
                Ta1 ta((device half *)(xp + c * 32u), ta_e, array<int32_t, 2>({1, int(k)}));
                TbS tb((c & 1u) ? ws1 : ws_sg, tb_e, array<int32_t, 2>({1, int(WS)}));
                op.run(ta, tb, acc1);
                if (c < 3u || has_nxt) {
                    threadgroup half *dst_ws = (c & 1u) ? ws_sg : ws1;
                    tm_tx_decode_chunk<K2, BOOK, half, KC, WS, false>(
                        ra, rb, ra, wm, sh, rsh, rsh3, dst_ws, wrt0);
                    if (c == 0u) {
                        tm_tx_k3_fetch(p0, p1, 768u, ra, rb);
                    } else if (c == 1u) {
                        tm_tx_k3_fetch(p0, p1, 1152u, ra, rb);
                    } else if (c == 2u) {
                        if (has_nxt) {
                            p0 += wstride;
                            p1 += wstride;
                            tm_tx_k3_fetch(p0, p1, 0u, ra, rb);
                        }
                    } else {
                        tm_tx_k3_fetch(p0, p1, 384u, ra, rb);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            xp += 128u;
        }
    }
}

#define TM_PG_COMMON_PARAMS                                                                      \
    device const half *xt, device const uchar *w, device const uchar *mat,                       \
    device const float *sv, device const float *extra, device float *out,                        \
    uint n, uint k, uint post, float cap, uint sv_mode,                                          \
    uint e, uint ob, uint nr, uint tid,                                                          \
    threadgroup half *ws, threadgroup float *os, device const uint *row_ids_dev

// Runs the 1-buffer (`S10`) or 2-buffer single-simdgroup KC=32 body.
template <uint H, uint WS, bool S10, bool SPLIT, bool ROT_OUT>
static inline void tm_pgtx_sg_core(
    TM_PG_COMMON_PARAMS, uint rows, uint ks, uint p,
    device const float *down_su, uint down_su_mode, uint tile_start,
    uint sg_off) {
    constexpr uint K2 = 6u, BOOK = TM_BOOK_PMUL1X_F16, KC = 32u;
    constexpr uint H1 = (S10 && H > 16u) ? 16u : H;
    constexpr bool TWO_H = (S10 && H > 16u);
    using Ta1 = tensor<device half, extents<int32_t, 32, int32_t(H1)>, tensor_inline>;
    using TbS = tensor<threadgroup half, extents<int32_t, 32, 16>, tensor_inline>;
    uint simd = tid >> 5u, cg = S10 ? simd : (sg_off + simd), lane = tid & 31u;
    TmWalk walk = tm_walk_at<K2, BOOK>(w, mat, n, k, ks, ob, p);
    threadgroup half *ws_sg = ws + simd * ((S10 ? 1u : 2u) * 16u * WS);
    constexpr auto desc = matmul2d_descriptor(
        H1, 16, KC, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc1 = tm_pg_acc<Ta1, TbS>(op);
    if constexpr (TWO_H) {
        auto acc2 = tm_pg_acc<Ta1, TbS>(op);
        tm_pgtx_sg_kloop<H1, WS, true, true>(xt, walk, k, cg, lane, ws_sg, op, acc1, acc2);
        tm_pg_sg_emit_slice<H1, SPLIT, ROT_OUT>(
            acc1, sv, extra, out, n, post, cap, sv_mode, e, ob, nr, 0u,
            simd, cg, lane, (threadgroup float *)ws_sg, os, row_ids_dev, rows, p,
            down_su, down_su_mode, tile_start);
        tm_pg_sg_emit_slice<H1, SPLIT, ROT_OUT>(
            acc2, sv, extra, out, n, post, cap, sv_mode, e, ob, nr, 16u,
            simd, cg, lane, (threadgroup float *)ws_sg, os, row_ids_dev, rows, p,
            down_su, down_su_mode, tile_start);
    } else {
        tm_pgtx_sg_kloop<H1, WS, S10, false>(xt, walk, k, cg, lane, ws_sg, op, acc1, acc1);
        tm_pg_sg_emit_slice<H1, SPLIT, ROT_OUT>(
            acc1, sv, extra, out, n, post, cap, sv_mode, e, ob, nr, 0u,
            simd, cg, lane, (threadgroup float *)ws_sg, os, row_ids_dev, rows, p,
            down_su, down_su_mode, tile_start);
    }
}

// Dispatches scalar (`nr < 4`) or single-simdgroup matmul2d (`nr >= 4`).
template <uint BM, uint WS, bool S10, bool PIPE4, bool SPLIT, bool ROT_OUT, bool NAX_ONLY = false>
static inline void tm_pgtx_sg_run(
    device const half *xt, device const uchar *w, device const uchar *mat,
    device const float *sv, device const float *extra, device float *out,
    uint n, uint k, uint post, float cap, uint sv_mode,
    uint e, uint ob, uint nr, uint tid,
    threadgroup half *ws, threadgroup float *os,
    device const uint *row_ids_dev, uint rows, uint ks, uint p,
    device const float *down_su, uint down_su_mode, uint tile_start,
    uint sg_off = 0u) {
    if constexpr (!NAX_ONLY) {
        if (nr < 4u) {
            if constexpr (PIPE4) {
                if (nr == 1u) {
                    tm_pg_swiz_pipe<1u, SPLIT, ROT_OUT, 4u>(xt, w, mat, sv, extra, out, n, k,
                        post, cap, sv_mode, e, ob, tid, os, row_ids_dev,
                        rows, ks, p, down_su, down_su_mode, tile_start, sg_off);
                } else if (nr == 2u) {
                    tm_pg_swiz_pipe<2u, SPLIT, ROT_OUT, 4u>(xt, w, mat, sv, extra, out, n, k,
                        post, cap, sv_mode, e, ob, tid, os, row_ids_dev,
                        rows, ks, p, down_su, down_su_mode, tile_start, sg_off);
                } else {
                    tm_pg_swiz_pipe<3u, SPLIT, ROT_OUT, 4u>(xt, w, mat, sv, extra, out, n, k,
                        post, cap, sv_mode, e, ob, tid, os, row_ids_dev,
                        rows, ks, p, down_su, down_su_mode, tile_start, sg_off);
                }
            } else {
                (void)sg_off;
                if (nr == 1u) {
                    tm_pg_swiz<1u, SPLIT, ROT_OUT>(xt, w, mat, sv, extra, out, n, k,
                        post, cap, sv_mode, e, ob, tid, os, row_ids_dev,
                        rows, ks, p, down_su, down_su_mode, tile_start);
                } else if (nr == 2u) {
                    tm_pg_swiz<2u, SPLIT, ROT_OUT>(xt, w, mat, sv, extra, out, n, k,
                        post, cap, sv_mode, e, ob, tid, os, row_ids_dev,
                        rows, ks, p, down_su, down_su_mode, tile_start);
                } else {
                    tm_pg_swiz<3u, SPLIT, ROT_OUT>(xt, w, mat, sv, extra, out, n, k,
                        post, cap, sv_mode, e, ob, tid, os, row_ids_dev,
                        rows, ks, p, down_su, down_su_mode, tile_start);
                }
            }
            return;
        }
    }
    if (nr <= 8u) {
        tm_pgtx_sg_core<8u, WS, S10, SPLIT, ROT_OUT>(xt, w, mat, sv, extra, out, n, k, post, cap,
            sv_mode, e, ob, nr, tid, ws, os, row_ids_dev, rows, ks, p,
            down_su, down_su_mode, tile_start, sg_off);
    } else if constexpr (BM <= 16u) {
        tm_pgtx_sg_core<16u, WS, S10, SPLIT, ROT_OUT>(xt, w, mat, sv, extra, out, n, k, post, cap,
            sv_mode, e, ob, nr, tid, ws, os, row_ids_dev, rows, ks, p,
            down_su, down_su_mode, tile_start, sg_off);
    } else if (nr <= 16u) {
        tm_pgtx_sg_core<16u, WS, S10, SPLIT, ROT_OUT>(xt, w, mat, sv, extra, out, n, k, post, cap,
            sv_mode, e, ob, nr, tid, ws, os, row_ids_dev, rows, ks, p,
            down_su, down_su_mode, tile_start, sg_off);
    } else {
        tm_pgtx_sg_core<32u, WS, S10, SPLIT, ROT_OUT>(xt, w, mat, sv, extra, out, n, k, post, cap,
            sv_mode, e, ob, nr, tid, ws, os, row_ids_dev, rows, ks, p,
            down_su, down_su_mode, tile_start, sg_off);
    }
}

#define TM_PG_TX_ROT_KERNELS(BM_VAL, TX_NAME, ROT_NAME, W_N, OS_R, TM_M, CALL_TX, CALL_ROT)      \
    kernel void TX_NAME(TM_PICKED_PF_ARGS, device const half *xh [[buffer(18)]]) {               \
        (void)x; (void)su; (void)repeat; (void)book; (void)bits; (void)first;                    \
        threadgroup union { half ws[W_N]; float os[(OS_R) * 128u]; } scratch;                    \
        TmPgTile tile = tm_pg_tile<6u, BM_VAL, false, false, false, TM_M>(                       \
            w, ids, out, rows, n, k, count, 1u, tg, tid);                                        \
        if (!tile.active) return;                                                                \
        device const half *xt = xh + ulong(tile.start) * 2ull * ulong(k);                        \
        CALL_TX(                                                                                 \
            xt, w, tile.mat, sv, extra, out, n, k, post, cap, (turned >> 3u) & 3u, tile.e,       \
            tile.ob, tile.nr, tid, scratch.ws, scratch.os, tile.row_ids_dev, 0u, 1u, 0u,         \
            nullptr, 0u, 0u);                                                                    \
    }                                                                                            \
    kernel void ROT_NAME(                                                                        \
        TM_PICKED_PF_ARGS, device const half *xh [[buffer(18)]],                                 \
        device const float *down_su [[buffer(19)]], constant uint &down_su_mode [[buffer(20)]]) {\
        (void)x; (void)su; (void)repeat; (void)book; (void)bits; (void)first;                    \
        threadgroup union { half ws[W_N]; float os[(OS_R) * 128u]; } scratch;                    \
        TmPgTile tile = tm_pg_tile<6u, BM_VAL, false, true, false, TM_M>(                        \
            w, ids, out, rows, n, k, count, 1u, tg, tid);                                        \
        if (!tile.active) return;                                                                \
        device const half *xt = xh + ulong(tile.start) * 2ull * ulong(k);                        \
        CALL_ROT(                                                                                \
            xt, w, tile.mat, sv, extra, out, n, k, post, cap, (turned >> 3u) & 3u, tile.e,       \
            tile.ob, tile.nr, tid, scratch.ws, scratch.os, tile.row_ids_dev, 0u, 1u, 0u,         \
            down_su, down_su_mode, tile.start);                                                  \
    }

#define TM_PG_SK_KERNEL(BM_VAL, SK_NAME, W_N, OS_R, BMAJ, TM_M, CALL_SK)                         \
    kernel void SK_NAME(TM_PICK_SK_ARGS, device const half *xh [[buffer(14)]]) {                 \
        (void)x; (void)su; (void)repeat; (void)bits; (void)first; (void)su_mode;                 \
        threadgroup union { half ws[W_N]; float os[(OS_R) * 128u]; } scratch;                    \
        TmPgTile tile = tm_pg_tile<6u, BM_VAL, true, false, BMAJ, TM_M>(                         \
            w, ids, partial, rows, n, k, count, ks, tg, tid);                                    \
        if (!tile.active) return;                                                                \
        device const half *xt = xh + ulong(tile.start) * 2ull * ulong(k);                        \
        CALL_SK(                                                                                 \
            xt, w, tile.mat, nullptr, nullptr, partial, n, k, 0u, 0.0f, 0u, tile.e, tile.ob,     \
            tile.nr, tid, scratch.ws, scratch.os, tile.row_ids_dev, rows, ks, tile.p,            \
            nullptr, 0u, 0u);                                                                    \
    }

#define TM_PGTX_SG_SET_EX(BM_VAL, TX_NAME, ROT_NAME, SK_NAME, WS_VAL, S10_1BUF, PIPE4, BMAJ, TM_M, NAX_V) \
    TM_PG_TX_ROT_KERNELS(                                                                        \
        BM_VAL, TX_NAME, ROT_NAME, (S10_1BUF ? 1u : 2u) * 128u * (WS_VAL),                       \
        (S10_1BUF ? 16u : (BM_VAL)), TM_M,                                                       \
        tm_pgtx_sg_run<BM_VAL, WS_VAL, S10_1BUF, PIPE4, false, false, NAX_V>,                    \
        tm_pgtx_sg_run<BM_VAL, WS_VAL, S10_1BUF, PIPE4, false, true, NAX_V>)                     \
    TM_PG_SK_KERNEL(                                                                             \
        BM_VAL, SK_NAME, (S10_1BUF ? 1u : 2u) * 128u * (WS_VAL),                                 \
        (S10_1BUF ? 16u : (BM_VAL)), BMAJ, TM_M,                                                 \
        tm_pgtx_sg_run<BM_VAL, WS_VAL, S10_1BUF, PIPE4, true, false, NAX_V>)

#define TM_PGTX_SG_SET(BM_VAL, TX_NAME, ROT_NAME, SK_NAME, WS_VAL, S10_1BUF, PIPE4, BMAJ)        \
    TM_PGTX_SG_SET_EX(BM_VAL, TX_NAME, ROT_NAME, SK_NAME, WS_VAL, S10_1BUF, PIPE4, BMAJ, 0u, false)

// Resolved tile metadata for 4-simdgroup BN=64 split-K decode.
struct TmPgBn64Tile {
    bool active;
    uint b;
    uint nr;
    uint ob;
    uint p;
    uint sg_off;
    device const uint *row_ptr;
    device const uchar *mat;
    device const half *xt;
};

template <uint BM, bool NAX_ONLY>
static inline TmPgBn64Tile tm_pg_bn64_prep(
    device const uchar *w, device const uint *ids, device const half *xh,
    uint rows, uint n, uint k, uint count, uint ks, uint3 tg) {
    TmPgBn64Tile r = {false, 0u, 0u, 0u, 0u, 0u, nullptr, nullptr, nullptr};
    uint nblk64 = n >> 6u, t = tg.y;
    uint ob64 = tg.x % nblk64, p = tg.x / nblk64;
    uint max_tiles = min(rows, (rows / BM) + count + 1u);
    uint t_lim = NAX_ONLY ? tm_pg_t_nax(ids, rows, count, max_tiles) : ids[0];
    if (ob64 >= nblk64 || p >= ks || t >= t_lim) return r;
    device const uint *meta = ids + 1u + 3u * t;
    uint b = meta[0], start = meta[1], nr = meta[2];
    if (b == count) return r;
    uint ek;
    r.active = true;
    r.b = b;
    r.nr = nr;
    r.ob = ob64 >> 1u;
    r.p = p;
    r.sg_off = (ob64 & 1u) << 2u;
    r.row_ptr = ids + 1u + 3u * max_tiles + start;
    r.mat = tm_picked_mat(w, n, k, 6u, TM_BOOK_PMUL1X_F16, b, ek);
    r.xt = xh + ulong(start) * 2ull * ulong(k);
    return r;
}

// 4-simdgroup BN=64 double-buffered WS=40 (10 KB) split-K grouped decode.
template <uint BM, bool NAX_ONLY = false>
static inline void tm_pg_sksg_bn64_body(
    device const uchar *w, device const uint *ids, device const half *xh, device float *partial,
    uint rows, uint n, uint k, uint count, uint ks, uint3 tg, uint tid,
    threadgroup half *ws, threadgroup float *os) {
    TmPgBn64Tile t = tm_pg_bn64_prep<BM, NAX_ONLY>(w, ids, xh, rows, n, k, count, ks, tg);
    if (!t.active) return;
    tm_pgtx_sg_run<BM, 40u, false, true, true, false, NAX_ONLY>(
        t.xt, w, t.mat, nullptr, nullptr, partial, n, k, 0u, 0.0f, 0u, t.b, t.ob, t.nr, tid, ws, os,
        t.row_ptr, rows, ks, t.p, nullptr, 0u, 0u, t.sg_off);
}

#define TM_PGSK_BN64(NAME, BM_VAL)                                                               \
    kernel void NAME(TM_PICK_SK_ARGS, device const half *xh [[buffer(14)]]) {                    \
        (void)x; (void)su; (void)repeat; (void)bits; (void)first; (void)su_mode;                 \
        threadgroup union { half ws[2u * 64u * 40u]; float os[BM_VAL * 64u]; } scratch;          \
        tm_pg_sksg_bn64_body<BM_VAL>(                                                            \
            w, ids, xh, partial, rows, n, k, count, ks, tg, tid, scratch.ws, scratch.os);        \
    }

// Single-simdgroup k3 kernels for BM=32 and BM=16.
TM_PGTX_SG_SET(32u, tm_pg32txsg_k3_t, tm_pg32txrot_k3_t, tm_pg32sksg_k3_t, 40u, false, false, false)
TM_PGTX_SG_SET(32u, tm_pg32txsg_s16_k3_t, tm_pg32txrot_s16_k3_t, tm_pg32sksg_s16_k3_t, 32u, false, true, true)
TM_PGTX_SG_SET(32u, tm_pg32txsg_s10_k3_t, tm_pg32txrot_s10_k3_t, tm_pg32sksg_s10_k3_t, 40u, true, true, true)
TM_PGSK_BN64(tm_pg32sksg_bn64_k3_t, 32u)
TM_PGTX_SG_SET(32u, tm_pg32txsg_w40_k3_t, tm_pg32txrot_w40_k3_t, tm_pg32sksg_w40_k3_t, 40u, false, true, true)

TM_PGTX_SG_SET(16u, tm_pg16txsg_k3_t, tm_pg16txrot_k3_t, tm_pg16sksg_k3_t, 40u, false, false, false)
TM_PGTX_SG_SET(16u, tm_pg16txsg_s16_k3_t, tm_pg16txrot_s16_k3_t, tm_pg16sksg_s16_k3_t, 32u, false, true, true)
TM_PGTX_SG_SET(16u, tm_pg16txsg_s10_k3_t, tm_pg16txrot_s10_k3_t, tm_pg16sksg_s10_k3_t, 40u, true, true, true)
TM_PGSK_BN64(tm_pg16sksg_bn64_k3_t, 16u)
TM_PGTX_SG_SET(16u, tm_pg16txsg_w40_k3_t, tm_pg16txrot_w40_k3_t, tm_pg16sksg_w40_k3_t, 40u, false, true, true)
