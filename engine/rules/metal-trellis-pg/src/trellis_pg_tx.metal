// Hybrid grouped decode tile metadata for Metal 4 matmul2d.
struct TmPgTile {
    uint t;
    uint ob;
    uint p;
    uint e;
    uint start;
    uint nr;
    device const uchar *mat;
    device const uint *row_ids_dev;
    bool active;
};

// Reads the split-nr NAX tile boundary from `meta`.
static inline uint tm_pg_t_nax(device const uint *ids, uint rows, uint count, uint max_tiles) {
    return ids[1u + 3u * max_tiles + rows + 2u * (count + 1u) + 1u];
}

template <uint K2, uint BM, bool SPLIT, bool ROT_OUT = false, bool BLOCK_MAJOR = false, uint TILE_MODE = 0u>
static inline TmPgTile tm_pg_tile(
    device const uchar *w, device const uint *ids, device float *out,
    uint rows, uint n, uint k, uint count, uint ks, uint3 tg, uint tid) {
    uint nblk = n >> 7u;
    uint ob = SPLIT ? (BLOCK_MAJOR ? (tg.x % nblk) : (tg.x / ks)) : tg.x;
    uint p = SPLIT ? (BLOCK_MAJOR ? (tg.x / nblk) : (tg.x % ks)) : 0u;
    uint max_tiles = min(rows, (rows / BM) + count + 1u);
    uint t = tg.y, t_lim = ids[0];
    if constexpr (TILE_MODE == 1u) {
        t_lim = tm_pg_t_nax(ids, rows, count, max_tiles);
    } else if constexpr (TILE_MODE == 2u) {
        t = tm_pg_t_nax(ids, rows, count, max_tiles) + tg.y;
    }
    if (ob >= nblk || (SPLIT && p >= ks) || t >= t_lim) {
        return {0u, 0u, 0u, 0u, 0u, 0u, nullptr, nullptr, false};
    }
    device const uint *meta = ids + 1u + 3u * t;
    uint b = meta[0], start = meta[1], nr = meta[2];
    device const uint *row_ptr = ids + 1u + 3u * max_tiles + start;
    if (b == count) {
        if constexpr (!SPLIT && !ROT_OUT) {
            if (tid < 128u) {
                for (uint i = 0u; i < nr; i++) {
                    out[ulong(row_ptr[i]) * n + (ob << 7u) + tid] = 0.0f;
                }
            }
        }
        return {0u, 0u, 0u, 0u, 0u, 0u, nullptr, nullptr, false};
    }
    uint ek;
    device const uchar *mat = tm_picked_mat(w, n, k, K2, TM_BOOK_PMUL1X_F16, b, ek);
    return {t, ob, p, b, start, nr, mat, row_ptr, true};
}

// Loads and rotates one 128-column input block into registers.
template <uint H>
static inline void tm_pg_xload(
    device const float *x, device const float *su, ulong su_off,
    uint k, ulong k_off, uint b, uint repeat, uint su_mode,
    uint nr, uint simd, uint lane, device const uint *row_ids_dev,
    thread half4 *xreg) {
    constexpr uint RN = H / 8u;
    uint col = (b << 7u) + (lane << 2u);
    float4 sc = tm_load_scale4(su, su_off + col, su_mode);
    #pragma unroll
    for (uint ri = 0u; ri < RN; ri++) {
        uint r = simd + ri * 8u;
        float4 v = float4(0.0f);
        if (r < nr) {
            uint xr = row_ids_dev[r] / repeat;
            v = tm_turn_in(*(device const float4 *)(x + ulong(xr) * k + k_off + col), sc, lane);
        }
        xreg[ri] = half4(v);
    }
}

// Stages one 32-column chunk of rotated rows into `xs`.
template <uint H, uint XS>
static inline void tm_pg_xput(
    threadgroup half *xs, thread const half4 *xreg, uint simd, uint lane, uint c) {
    constexpr uint RN = H / 8u;
    if ((lane >> 3u) == c) {
        uint xw = (lane & 7u) << 2u;
        #pragma unroll
        for (uint ri = 0u; ri < RN; ri++) {
            *(threadgroup half4 *)(xs + (simd + ri * 8u) * XS + xw) = xreg[ri];
        }
    }
}

// Creates a zeroed cooperative accumulator for a `matmul2d` op.
template <typename Ta, typename Tb, typename Op>
static inline auto tm_pg_acc(thread Op &op) {
    auto acc = op.template get_destination_cooperative_tensor<Ta, Tb, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    return acc;
}

// Pre-offset k3 tile pointers for one simdgroup.
struct TmPgK3Ptrs {
    device const uint *p0;
    device const uint *p1;
    ulong stride;
};

static inline TmPgK3Ptrs tm_pg_k3_ptrs(TmWalk walk, uint simd, TmWordMap wm) {
    device const uint *base = (device const uint *)walk.at + simd * 24u;
    return {base + uint(wm.i0), base + uint(wm.i1), walk.stride >> 2u};
}

// Inline Metal 4 matmul2d body for grouped decode.
template <uint K2, uint H, bool SPLIT, bool S10 = false>
static inline void tm_pgtx_body(
    device const float *x, device const uchar *w, device const uchar *mat,
    device const float *su, device const float *sv, device const float *extra,
    device float *out, uint n, uint k, uint repeat, uint post, float cap,
    uint su_mode, uint sv_mode, uint e, uint ob, uint nr, uint tid,
    threadgroup half *xs, threadgroup half *ws, threadgroup float *os,
    device const uint *row_ids_dev, uint rows = 0u, uint ks = 1u, uint p = 0u) {
    constexpr uint BOOK = TM_BOOK_PMUL1X_F16;
    constexpr uint KC = 32u, WS = KC, XS = S10 ? KC : 128u, OUT_ROWS = 8u;
    constexpr uint CHUNKS = 128u / KC, STEPS = KC / 16u, RN = H / 8u;

    uint simd = tid >> 5u, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u;
    TmWalk walk = SPLIT
        ? tm_walk_at<K2, BOOK>(w, mat, n, k, ks, ob, p)
        : tm_picked_walk<K2, BOOK>(w, mat, n, k, ob);
    TmWordMap wm = tm_word_map<K2, BOOK>(lane);
    uint wrt0 = (simd * 16u + cc) * WS + (rr << 1u);
    uint sh = (K2 == 8u) ? 20u : wm.sh;
    uint rsh = 32u - sh, rsh3 = 26u - sh;
    ulong k_off = SPLIT ? (ulong(walk.first) << 7u) : 0ul;
    ulong su_off = ulong(e) * k + k_off;

    constexpr auto desc = matmul2d_descriptor(
        H, 128, KC, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = tm_pg_acc<TmTxGroup, TmTxGroup>(op);

    device const uchar *gb = walk.at;
    TmTxGroup tb(ws, dextents<int32_t, 2>(KC, 128), array<int32_t, 2>({1, int(WS)}));
    for (uint b = 0u; b < walk.blocks; b++) {
        half4 xreg[S10 ? RN : 1u];
        if constexpr (S10) {
            tm_pg_xload<H>(x, su, su_off, k, k_off, b, repeat, su_mode, nr, simd, lane, row_ids_dev, xreg);
        } else {
            uint col = (b << 7u) + (lane << 2u);
            float4 sc = tm_load_scale4(su, su_off + col, su_mode);
            for (uint r = simd; r < H; r += 8u) {
                float4 v = float4(0.0f);
                if (r < nr) {
                    uint xr = row_ids_dev[r] / repeat;
                    v = tm_turn_in(*(device const float4 *)(x + ulong(xr) * k + k_off + col), sc, lane);
                }
                *(threadgroup half4 *)(xs + r * XS + (lane << 2u)) = half4(v);
            }
        }

        device const uint *tiles = (device const uint *)gb;
        uint ra[STEPS], rb[STEPS], rc[1] = {0u};
        tm_tx_fetch_chunk<K2, BOOK, KC, false>(tiles, 0u, simd, lane, wm, ra, rb, rc);
        #pragma unroll
        for (uint c = 0u; c < CHUNKS; c++) {
            tm_tx_decode_chunk<K2, BOOK, half, KC, WS, false>(
                ra, rb, rc, wm, sh, rsh, rsh3, ws, wrt0, nullptr);
            if constexpr (S10) tm_pg_xput<H, XS>(xs, xreg, simd, lane, c);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (c + 1u < CHUNKS) {
                tm_tx_fetch_chunk<K2, BOOK, KC, false>(tiles, c + 1u, simd, lane, wm, ra, rb, rc);
            }
            TmTxGroup ta(xs + (S10 ? 0u : c * KC), dextents<int32_t, 2>(KC, H), array<int32_t, 2>({1, int(XS)}));
            op.run(ta, tb, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        gb += walk.stride;
    }

    uint base = (ob << 7u) + (lane << 2u);
    float4 sv_sc = SPLIT ? float4(1.0f) : tm_load_scale4(sv, ulong(e) * n + base, sv_mode);
    float bscale = tm_book_scale<BOOK>();

    for (uint r_off = 0u; r_off < nr; r_off += OUT_ROWS) {
        tm_tx_slice<OUT_ROWS>(acc, acc, r_off, os);
        uint r_end = min(OUT_ROWS, nr - r_off);
        for (uint r = simd; r < r_end; r += 8u) {
            uint rr_idx = row_ids_dev[r_off + r];
            float4 y = tm_get4(os + r * 128u + (lane << 2u)) * bscale;
            if constexpr (SPLIT) {
                ulong off = (ulong(p) * rows + rr_idx) * n + base;
                *(device float4 *)(out + off) = y;
            } else {
                ulong off = ulong(rr_idx) * n + base;
                *(device float4 *)(out + off) =
                    tm_pick_post_cap(tm_turn_out(y, sv_sc, lane), post, cap, extra, base, off);
            }
        }
    }
}

// Staged input columns per row for one `s10` mode.
static inline constexpr uint tm_pg_cols(uint s10) {
    return s10 == 0u ? 128u : (s10 == 4u ? 64u : 32u);
}

// Staged output rows for one `s10` mode.
static inline constexpr uint tm_pg_outs(uint s10) {
    return s10 == 4u ? 32u : 8u;
}

// Loads one block of raw rows and returns its scales.
template <uint RN>
static inline float4 tm_pg_xfetch(
    device const float *x, thread const ulong *xo, device const float *su, ulong su_off,
    uint su_mode, uint b, uint nr, uint simd, uint lane, thread float4 *raw) {
    uint col = b << 7u;
    #pragma unroll
    for (uint ri = 0u; ri < RN; ri++) {
        raw[ri] = float4(0.0f);
        if (simd + ri * 8u < nr) raw[ri] = *(device const float4 *)(x + xo[ri] + col);
    }
    return tm_load_scale4(su, su_off + col + (lane << 2u), su_mode);
}

// Rotates raw rows into half registers.
template <uint RN>
static inline void tm_pg_xturn(
    thread const float4 *raw, float4 sc, uint nr, uint simd, uint lane, thread half4 *xreg) {
    #pragma unroll
    for (uint ri = 0u; ri < RN; ri++) {
        xreg[ri] = half4(0.0h);
        if (simd + ri * 8u < nr) xreg[ri] = half4(tm_turn_in(raw[ri], sc, lane));
    }
}

// Stores accumulated rows through cached or device row ids.
template <uint H, bool SPLIT, uint W = 128u, bool ROT_OUT = false, typename Acc, typename Rid>
static inline void tm_pg_emit(
    thread Acc &acc, device const float *sv, device const float *extra, device float *out,
    uint n, uint post, float cap, uint sv_mode, uint e, uint ob, uint nr, uint simd,
    uint lane, threadgroup float *os, Rid rid, uint rows, uint p,
    device const float *down_su = nullptr, uint down_su_mode = 0u, uint tile_start = 0u) {
    using TgF = tensor<threadgroup float, extents<int32_t, int32_t(W), int32_t(H)>, tensor_inline>;
    uint base = (ob << 7u) + (lane << 2u);
    float4 sv_sc = float4(1.0f);
    if constexpr (!SPLIT) {
        sv_sc = tm_load_scale4(sv, ulong(e) * n + base, sv_mode);
    }
    float4 dsu = float4(1.0f);
    if constexpr (ROT_OUT) {
        dsu = tm_load_scale4(down_su, ulong(e) * n + base, down_su_mode);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TgF to(os + ((W < 128u) ? simd * W : 0u), extents<int32_t, int32_t(W), int32_t(H)>(),
           array<int32_t, 2>({1, 128}));
    acc.store(to);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint ri = 0u; ri < H / 8u; ri++) {
        uint r = simd + ri * 8u;
        if constexpr (ROT_OUT) {
            float4 v = float4(0.0f);
            if (r < nr) {
                float4 y = float4(*(threadgroup const packed_float4 *)(os + r * 128u + (lane << 2u)))
                    * tm_book_scale<TM_BOOK_PMUL1X_F16>();
                ulong off = ulong((W < 128u) ? rid[r] : rid[ri]) * n + base;
                y = tm_pick_post_cap(tm_turn_out(y, sv_sc, lane), post, cap, extra, base, off);
                v = tm_turn_in(y, dsu, lane);
            }
            device half *xt = (device half *)out + ulong(tile_start) * 2ull * ulong(n);
            *(device half4 *)(xt + ulong(r) * n + base) = half4(v);
        } else {
            if (r >= nr) continue;
            float4 y = float4(*(threadgroup const packed_float4 *)(os + r * 128u + (lane << 2u)))
                * tm_book_scale<TM_BOOK_PMUL1X_F16>();
            ulong off = (SPLIT ? ulong(p) * rows : 0ul) + ((W < 128u) ? rid[r] : rid[ri]);
            off = off * n + base;
            if constexpr (!SPLIT) {
                y = tm_pick_post_cap(tm_turn_out(y, sv_sc, lane), post, cap, extra, base, off);
            }
            *(device float4 *)(out + off) = y;
        }
    }
}

// Double-buffered k3 body with scoped input fetch.
template <uint H, bool SPLIT>
static inline void tm_pgtx_db(
    device const float *x, device const uchar *w, device const uchar *mat,
    device const float *su, device const float *sv, device const float *extra,
    device float *out, uint n, uint k, uint repeat, uint post, float cap,
    uint su_mode, uint sv_mode, uint e, uint ob, uint nr, uint tid,
    threadgroup half *xs, threadgroup half *ws, threadgroup float *os,
    device const uint *row_ids_dev, uint rows = 0u, uint ks = 1u, uint p = 0u) {
    constexpr uint K2 = 6u, BOOK = TM_BOOK_PMUL1X_F16, KC = 32u, RN = H / 8u;
    constexpr uint XB = H * KC, WB = 128u * KC;
    using TaS = tensor<threadgroup half, extents<int32_t, int32_t(KC), int32_t(H)>, tensor_inline>;
    using TbS = typename TmTxB<true, KC>::Type;
    uint simd = tid >> 5u, lane = tid & 31u;
    TmWalk walk = tm_walk_at<K2, BOOK>(w, mat, n, k, ks, ob, p);
    TmWordMap wm = tm_word_map<K2, BOOK>(lane);
    uint wrt0 = (simd * 16u + (lane >> 2u)) * KC + ((lane & 3u) << 1u);
    uint sh = wm.sh, rsh = 32u - sh, rsh3 = 26u - sh;
    ulong k_off = ulong(walk.first) << 7u, su_off = ulong(e) * k + k_off;
    uint rid[RN];
    ulong xo[RN];
    #pragma unroll
    for (uint ri = 0u; ri < RN; ri++) {
        uint r = simd + ri * 8u;
        rid[ri] = (r < nr) ? row_ids_dev[r] : 0u;
        xo[ri] = ulong(rid[ri] / repeat) * k + k_off + (lane << 2u);
    }

    constexpr auto desc = matmul2d_descriptor(
        H, 128, KC, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = tm_pg_acc<TaS, TbS>(op);

    if (walk.blocks > 0u) {
        auto ta_e = extents<int32_t, int32_t(KC), int32_t(H)>();
        auto tb_e = extents<int32_t, int32_t(KC), 128>();
        TmPgK3Ptrs kp = tm_pg_k3_ptrs(walk, simd, wm);
        device const uint *p0 = kp.p0, *p1 = kp.p1;
        ulong wstride = kp.stride;
        half4 xreg[RN];
        uint ra[2], rb[2];
        tm_tx_k3_fetch(p0, p1, 0u, ra, rb);
        {
            float4 raw[RN];
            float4 sc = tm_pg_xfetch<RN>(x, xo, su, su_off, su_mode, 0u, nr, simd, lane, raw);
            tm_tx_decode_chunk<K2, BOOK, half, KC, KC, false>(
                ra, rb, ra, wm, sh, rsh, rsh3, ws, wrt0);
            tm_tx_k3_fetch(p0, p1, 384u, ra, rb);
            tm_pg_xturn<RN>(raw, sc, nr, simd, lane, xreg);
        }
        tm_pg_xput<H, KC>(xs, xreg, simd, lane, 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = 0u; b < walk.blocks; b++) {
            bool has_nxt = (b + 1u) < walk.blocks;
            #pragma unroll
            for (uint c = 0u; c < 4u; c++) {
                // `f` is the next chunk to fetch.
                uint f = (c + 2u) & 3u, d = (c + 1u) & 1u;
                TaS ta(xs + (c & 1u) * XB, ta_e, array<int32_t, 2>({1, int(KC)}));
                TbS tb(ws + (c & 1u) * WB, tb_e, array<int32_t, 2>({1, int(KC)}));
                op.run(ta, tb, acc);
                if (c == 3u && !has_nxt) continue;
                threadgroup half *xd = xs + d * XB, *wd = ws + d * WB;
                tm_pg_xput<H, KC>(xd, xreg, simd, lane, (c + 1u) & 3u);
                if (c == 2u && has_nxt) {
                    float4 raw[RN];
                    float4 sc = tm_pg_xfetch<RN>(
                        x, xo, su, su_off, su_mode, b + 1u, nr, simd, lane, raw);
                    tm_tx_decode_chunk<K2, BOOK, half, KC, KC, false>(
                        ra, rb, ra, wm, sh, rsh, rsh3, wd, wrt0);
                    p0 += wstride;
                    p1 += wstride;
                    tm_tx_k3_fetch(p0, p1, 0u, ra, rb);
                    tm_pg_xturn<RN>(raw, sc, nr, simd, lane, xreg);
                } else {
                    tm_tx_decode_chunk<K2, BOOK, half, KC, KC, false>(
                        ra, rb, ra, wm, sh, rsh, rsh3, wd, wrt0);
                    if (c != 2u || has_nxt) tm_tx_k3_fetch(p0, p1, f * 384u, ra, rb);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    tm_pg_emit<H, SPLIT>(
        acc, sv, extra, out, n, post, cap, sv_mode, e, ob, nr, simd, lane, os, rid, rows, p);
}

#define TM_PGTX_SCALAR(K2, M, KB, PF)                                                            \
    tm_pick_grp_body<K2, TM_BOOK_PMUL1X_F16, M, KB, true, false, PF, true>(                      \
        x, w, tile.mat, su, sv, extra, out, n, k, repeat, post, cap,                             \
        (turned >> 1u) & 3u, (turned >> 3u) & 3u, tile.e, tile.ob, nr, tid,                      \
        scratch.scalar.buf.xs, &scratch.scalar.buf.os[0][0], scratch.scalar.row_ids)

#define TM_PGSK_SCALAR(K2, M, KB, PF)                                                            \
    tm_pick_grp_body<K2, TM_BOOK_PMUL1X_F16, M, KB, true, true, PF>(                             \
        x, w, tile.mat, su, nullptr, nullptr, partial, n, k, repeat, 0u, 0.0f,                   \
        su_mode, 0u, tile.e, tile.ob, nr, tid,                                                   \
        scratch.scalar.buf.xs, nullptr, scratch.scalar.row_ids, nullptr, rows, ks, tile.p)

#define TM_PGTX_CALL(K2, H, S10)                                                                 \
    tm_pgtx_body<K2, H, false, S10>(                                                             \
        x, w, tile.mat, su, sv, extra, out, n, k, repeat, post, cap,                             \
        (turned >> 1u) & 3u, (turned >> 3u) & 3u, tile.e, tile.ob, nr, tid,                      \
        scratch.tx.xs, scratch.tx.ws, scratch.tx_os, tile.row_ids_dev)

#define TM_PGSK_CALL(K2, H, S10)                                                                 \
    tm_pgtx_body<K2, H, true, S10>(                                                              \
        x, w, tile.mat, su, nullptr, nullptr, partial, n, k, repeat, 0u, 0.0f,                   \
        su_mode, 0u, tile.e, tile.ob, nr, tid,                                                   \
        scratch.tx.xs, scratch.tx.ws, scratch.tx_os, tile.row_ids_dev, rows, ks, tile.p)

#define TM_PGTX_DB(K2, H, S10)                                                                   \
    tm_pgtx_db<H, false>(                                                                        \
        x, w, tile.mat, su, sv, extra, out, n, k, repeat, post, cap,                             \
        (turned >> 1u) & 3u, (turned >> 3u) & 3u, tile.e, tile.ob, nr, tid,                      \
        scratch.tx.xs, scratch.tx.ws, scratch.tx_os, tile.row_ids_dev)

#define TM_PGSK_DB(K2, H, S10)                                                                   \
    tm_pgtx_db<H, true>(                                                                         \
        x, w, tile.mat, su, nullptr, nullptr, partial, n, k, repeat, 0u, 0.0f,                   \
        su_mode, 0u, tile.e, tile.ob, nr, tid,                                                   \
        scratch.tx.xs, scratch.tx.ws, scratch.tx_os, tile.row_ids_dev, rows, ks, tile.p)

#define TM_PGTX_SCALAR_FAST(M, KB)                                                               \
    tm_pick_grp_body<6u, TM_BOOK_PMUL1X_F16, M, KB, true, false, 48u, false>(                    \
        x, w, tile.mat, su, sv, extra, out, n, k, repeat, post, cap,                             \
        (turned >> 1u) & 3u, (turned >> 3u) & 3u, tile.e, tile.ob, nr, tid,                      \
        scratch.scalar.xs, &scratch.scalar.os[0][0], tile.row_ids_dev)

#define TM_PGSK_SCALAR_FAST(M, KB)                                                               \
    tm_pick_grp_body<6u, TM_BOOK_PMUL1X_F16, M, KB, true, true, 48u, false>(                     \
        x, w, tile.mat, su, nullptr, nullptr, partial, n, k, repeat, 0u, 0.0f,                   \
        su_mode, 0u, tile.e, tile.ob, nr, tid,                                                   \
        scratch.scalar.xs, nullptr, tile.row_ids_dev, nullptr, rows, ks, tile.p)

#define TM_PGTX_DB_RUN(SPLIT, DST, KS, SCALAR_CALL, TX_CALL)                                     \
    threadgroup union {                                                                          \
        struct { half4 xs[8u * 32u]; float os[4u][128u]; } scalar;                               \
        struct { half xs[32u * 64u]; half ws[2u * 128u * 32u]; } tx;                             \
        float tx_os[32u * 128u];                                                                 \
    } scratch;                                                                                   \
    TmPgTile tile = tm_pg_tile<6u, 32u, SPLIT>(w, ids, DST, rows, n, k, count, KS, tg, tid);     \
    if (!tile.active) return;                                                                    \
    uint nr = tile.nr;                                                                           \
    if (nr <= 4u) {                                                                              \
        if (nr == 1u) { SCALAR_CALL(1u, 8u); }                                                   \
        else if (nr == 2u) { SCALAR_CALL(2u, 4u); }                                              \
        else if (nr == 3u) { SCALAR_CALL(3u, 2u); }                                              \
        else { SCALAR_CALL(4u, 2u); }                                                            \
    } else if (nr <= 8u) {                                                                       \
        TX_CALL(6u, 8u, false);                                                                  \
    } else if (nr <= 16u) {                                                                      \
        TX_CALL(6u, 16u, false);                                                                 \
    } else {                                                                                     \
        TX_CALL(6u, 32u, false);                                                                 \
    }

#define TM_PGTX_RUN(K2, BM, SPLIT, S10, M_MAX, PF, DST, KS, SCALAR_CALL, TX_CALL)                \
    threadgroup union {                                                                          \
        struct {                                                                                 \
            union { half4 xs[8u * 32u]; float os[4u][128u]; } buf;                               \
            uint row_ids[4u];                                                                    \
        } scalar;                                                                                \
        struct {                                                                                 \
            half xs[(BM) * tm_pg_cols(S10)];                                                     \
            half ws[(tm_pg_cols(S10) == 64u ? 2u : 1u) * 128u * 32u];                            \
        } tx;                                                                                    \
        float tx_os[tm_pg_outs(S10) * 128u];                                                     \
    } scratch;                                                                                   \
    TmPgTile tile = tm_pg_tile<K2, BM, SPLIT>(w, ids, DST, rows, n, k, count, KS, tg, tid);      \
    if (!tile.active) return;                                                                    \
    uint nr = tile.nr;                                                                           \
    if (nr <= (M_MAX)) {                                                                         \
        if (tid < nr) scratch.scalar.row_ids[tid] = tile.row_ids_dev[tid];                       \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                         \
        if constexpr ((M_MAX) <= 2u) {                                                           \
            if (nr == 1u) { SCALAR_CALL(K2, 1u, 8u, PF); }                                       \
            else { SCALAR_CALL(K2, 2u, 4u, PF); }                                                \
        } else {                                                                                 \
            if (nr == 1u) { SCALAR_CALL(K2, 1u, 8u, PF); }                                       \
            else if (nr == 2u) { SCALAR_CALL(K2, 2u, 4u, PF); }                                  \
            else if (nr == 3u) { SCALAR_CALL(K2, 3u, 2u, PF); }                                  \
            else { SCALAR_CALL(K2, 4u, 2u, PF); }                                                \
        }                                                                                        \
    } else if constexpr ((BM) <= 8u) {                                                           \
        TX_CALL(K2, 8u, S10);                                                                    \
    } else if (nr <= 8u) {                                                                       \
        TX_CALL(K2, 8u, S10);                                                                    \
    } else if constexpr ((BM) > 16u) {                                                           \
        if (nr <= 16u) { TX_CALL(K2, 16u, S10); } else { TX_CALL(K2, 32u, S10); }                \
    } else {                                                                                     \
        TX_CALL(K2, 16u, S10);                                                                   \
    }

#define TM_PGTX_KERNEL(NAME, K2, BM, S10, M_MAX, PF, TX_CALL)                                    \
    kernel void NAME(TM_PICKED_PF_ARGS) {                                                        \
        (void)book; (void)bits; (void)first;                                                     \
        TM_PGTX_RUN(K2, BM, false, S10, M_MAX, PF, out, 1u, TM_PGTX_SCALAR, TX_CALL)             \
    }

#define TM_PGSK_KERNEL(NAME, K2, BM, S10, M_MAX, PF, TX_CALL)                                    \
    kernel void NAME(TM_PICK_SK_ARGS) {                                                          \
        (void)bits; (void)first;                                                                 \
        TM_PGTX_RUN(K2, BM, true, S10, M_MAX, PF, partial, ks, TM_PGSK_SCALAR, TX_CALL)          \
    }

#define TM_PG_K34(TX, SK, BM, S10, M_MAX, PF)                                                    \
    TM_PGTX_KERNEL(TX##_k3_t, 6u, BM, S10, M_MAX, PF, TM_PGTX_CALL)                              \
    TM_PGSK_KERNEL(SK##_k3_t, 6u, BM, S10, M_MAX, PF, TM_PGSK_CALL)                              \
    TM_PGTX_KERNEL(TX##_k4_t, 8u, BM, S10, M_MAX, PF, TM_PGTX_CALL)                              \
    TM_PGSK_KERNEL(SK##_k4_t, 8u, BM, S10, M_MAX, PF, TM_PGSK_CALL)

TM_PG_K34(tm_pg16tx, tm_pg16sk, 16u, false, 4u, 48u)
TM_PG_K34(tm_pg32tx, tm_pg32sk, 32u, false, 4u, 48u)
TM_PG_K34(tm_pg8tx10, tm_pg8sk10, 8u, true, 4u, 48u)
TM_PG_K34(tm_pg16tx10, tm_pg16sk10, 16u, true, 4u, 48u)
TM_PG_K34(tm_pg32tx10, tm_pg32sk10, 32u, true, 4u, 48u)
TM_PG_K34(tm_pg8tx10_m2, tm_pg8sk10_m2, 8u, true, 2u, 48u)
TM_PGTX_KERNEL(tm_pg8tx10_m2p4_k3_t, 6u, 8u, true, 2u, 4u, TM_PGTX_CALL)
TM_PGSK_KERNEL(tm_pg8sk10_m2p4_k3_t, 6u, 8u, true, 2u, 4u, TM_PGSK_CALL)

#define TM_PGTX_DB_KERNEL(NAME)                                                                  \
    kernel void NAME(TM_PICKED_PF_ARGS) {                                                        \
        (void)book; (void)bits; (void)first;                                                     \
        TM_PGTX_DB_RUN(false, out, 1u, TM_PGTX_SCALAR_FAST, TM_PGTX_DB)                          \
    }

#define TM_PGSK_DB_KERNEL(NAME)                                                                  \
    kernel void NAME(TM_PICK_SK_ARGS) {                                                          \
        (void)bits; (void)first;                                                                 \
        TM_PGTX_DB_RUN(true, partial, ks, TM_PGSK_SCALAR_FAST, TM_PGSK_DB)                       \
    }

// Double-buffered k3 kernels for 32-row tiles (20,480 B).
TM_PGTX_DB_KERNEL(tm_pg32tx_db_k3_t)
TM_PGSK_DB_KERNEL(tm_pg32sk_db_k3_t)

// Barrier-free pre-swizzled scalar grouped decode for `nr <= 3`.
template <uint M, bool SPLIT, bool ROT_OUT = false>
static inline void tm_pg_swiz(
    device const half *xt, device const uchar *w, device const uchar *mat,
    device const float *sv, device const float *extra, device float *out,
    uint n, uint k, uint post, float cap, uint sv_mode,
    uint e, uint ob, uint tid, threadgroup float *os,
    device const uint *row_ids_dev, uint rows = 0u, uint ks = 1u, uint p = 0u,
    device const float *down_su = nullptr, uint down_su_mode = 0u, uint tile_start = 0u) {
    constexpr uint K2 = 6u, BOOK = TM_BOOK_PMUL1X_F16;
    uint simd = tid >> 5u, lane = tid & 31u, rr = lane & 3u;
    TmWalk walk = SPLIT ? tm_walk_at<K2, BOOK>(w, mat, n, k, ks, ob, p)
                        : tm_picked_walk<K2, BOOK>(w, mat, n, k, ob);
    TmWordMap wm = tm_word_map<K2, BOOK>(lane);
    uint rsh = 32u - wm.sh, lswap = lane ^ 1u, pswap = ((lane + 31u) & 31u) ^ 1u;
    float acc0[M], acc1[M];
    #pragma unroll
    for (uint r = 0u; r < M; r++) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
    device const uchar *gb = walk.at;
    device const half4 *xh4 = (device const half4 *)xt + ulong(walk.first * M) * 32ull + rr;
    for (uint b = 0u; b < walk.blocks; b++) {
        tm_dec_block<K2, BOOK, M, 8u>(
            gb, xh4 + ulong(b * M) * 32ull, simd, lane, wm, rsh, lswap, pswap, nullptr, acc0, acc1);
        gb += walk.stride;
    }
    tm_pick_grp_emit<BOOK, M, true, SPLIT, false, ROT_OUT>(
        acc0, acc1, sv, extra, out, n, post, cap, sv_mode, e, ob, M, simd, lane, os,
        row_ids_dev, rows, p, down_su, down_su_mode, tile_start);
}

// Fetches `N` consecutive k3 tiles from pre-offset pointers.
template <uint N>
static inline void tm_pg_k3_load(
    device const uint *p0, device const uint *p1, uint off, thread uint *w0, thread uint *w1) {
    #pragma unroll
    for (uint j = 0u; j < N; j++) {
        w0[j] = p0[off + j * 192u];
        w1[j] = p1[off + j * 192u];
    }
}

// Decodes and accumulates `N` k3 tiles into `h0`, `h1`.
template <uint M, uint N>
static inline void tm_pg_k3_step(
    thread const uint *w0, thread const uint *w1, uint sh, uint rsh, uint rsh3,
    device const half4 *xb, uint u0, thread half2 h0[M], thread half2 h1[M]) {
    #pragma unroll
    for (uint j = 0u; j < N; j++) {
        uint hi = (w0[j] << sh) | (w1[j] >> rsh);
        uint lo = extract_bits(w1[j], rsh3, 6u);
        half4 wa, wb;
        tm_decode_pmcgx_hilo<6u, TM_BOOK_PMUL1X_F16>(hi, lo, wa, wb);
        tm_dec_fma<M>(xb, u0 + j, wa, wb, h0, h1);
    }
}

// Pipelined barrier-free pre-swizzled k3 decode for `nr <= 3`.
template <uint M, bool SPLIT, bool ROT_OUT, uint PIPE_U>
static inline void tm_pg_swiz_pipe(
    device const half *xt, device const uchar *w, device const uchar *mat,
    device const float *sv, device const float *extra, device float *out,
    uint n, uint k, uint post, float cap, uint sv_mode,
    uint e, uint ob, uint tid, threadgroup float *os,
    device const uint *row_ids_dev, uint rows = 0u, uint ks = 1u, uint p = 0u,
    device const float *down_su = nullptr, uint down_su_mode = 0u, uint tile_start = 0u,
    uint sg_off = 0u) {
    static_assert(PIPE_U == 2u || PIPE_U == 4u, "even stages");
    constexpr uint K2 = 6u, BOOK = TM_BOOK_PMUL1X_F16, STAGES = 8u / PIPE_U;
    uint simd = tid >> 5u, cg = sg_off + simd, lane = tid & 31u, rr = lane & 3u;
    TmWalk walk = SPLIT ? tm_walk_at<K2, BOOK>(w, mat, n, k, ks, ob, p)
                        : tm_picked_walk<K2, BOOK>(w, mat, n, k, ob);
    TmWordMap wm = tm_word_map<K2, BOOK>(lane);
    uint sh = wm.sh, rsh = 32u - sh, rsh3 = 26u - sh;
    float acc0[M], acc1[M];
    #pragma unroll
    for (uint r = 0u; r < M; r++) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
    if (walk.blocks > 0u) {
        TmPgK3Ptrs kp = tm_pg_k3_ptrs(walk, cg, wm);
        device const uint *p0 = kp.p0, *p1 = kp.p1;
        ulong wstride = kp.stride;
        device const half4 *xh4 =
            (device const half4 *)xt + (ulong(walk.first) * ulong(M)) * 32ull + rr;
        if constexpr (PIPE_U == 2u) {
            uint w0[2], w1[2];
            tm_pg_k3_load<2u>(p0, p1, 0u, w0, w1);
            for (uint b = 0u; b < walk.blocks; b++) {
                bool has_nxt = (b + 1u) < walk.blocks;
                half2 h0[M], h1[M];
                #pragma unroll
                for (uint r = 0u; r < M; r++) { h0[r] = half2(0.0h); h1[r] = half2(0.0h); }
                #pragma unroll
                for (uint st = 0u; st < 4u; st++) {
                    uint u0 = st * 2u;
                    bool last = (st == 3u);
                    #pragma unroll
                    for (uint j = 0u; j < 2u; j++) {
                        uint u = u0 + j;
                        uint hi = (w0[j] << sh) | (w1[j] >> rsh);
                        uint lo = extract_bits(w1[j], rsh3, 6u);
                        half4 wa, wb;
                        tm_decode_pmcgx_hilo<6u, BOOK>(hi, lo, wa, wb);
                        if (!last) {
                            uint noff = (u + 2u) * 192u;
                            w0[j] = p0[noff];
                            w1[j] = p1[noff];
                        } else if (has_nxt) {
                            uint noff = j * 192u;
                            w0[j] = (p0 + wstride)[noff];
                            w1[j] = (p1 + wstride)[noff];
                        }
                        tm_dec_fma<M>(xh4, u, wa, wb, h0, h1);
                    }
                }
                if (has_nxt) { p0 += wstride; p1 += wstride; }
                #pragma unroll
                for (uint r = 0u; r < M; r++) {
                    acc0[r] += float(h0[r].x) + float(h0[r].y);
                    acc1[r] += float(h1[r].x) + float(h1[r].y);
                }
                xh4 += M * 32u;
            }
        } else {
            uint w0a[PIPE_U], w1a[PIPE_U], w0b[PIPE_U], w1b[PIPE_U];
            tm_pg_k3_load<PIPE_U>(p0, p1, 0u, w0a, w1a);
            for (uint b = 0u; b < walk.blocks; b++) {
                bool has_nxt = (b + 1u) < walk.blocks;
                half2 h0[M], h1[M];
                #pragma unroll
                for (uint r = 0u; r < M; r++) { h0[r] = half2(0.0h); h1[r] = half2(0.0h); }
                #pragma unroll
                for (uint st = 0u; st < STAGES; st++) {
                    uint u0 = st * PIPE_U;
                    bool last = (st + 1u == STAGES);
                    if (!last) {
                        uint noff = (u0 + PIPE_U) * 192u;
                        if (st & 1u) tm_pg_k3_load<PIPE_U>(p0, p1, noff, w0a, w1a);
                        else tm_pg_k3_load<PIPE_U>(p0, p1, noff, w0b, w1b);
                    } else if (has_nxt) {
                        p0 += wstride;
                        p1 += wstride;
                        tm_pg_k3_load<PIPE_U>(p0, p1, 0u, w0a, w1a);
                    }
                    if (st & 1u) {
                        tm_pg_k3_step<M, PIPE_U>(w0b, w1b, sh, rsh, rsh3, xh4, u0, h0, h1);
                    } else {
                        tm_pg_k3_step<M, PIPE_U>(w0a, w1a, sh, rsh, rsh3, xh4, u0, h0, h1);
                    }
                }
                #pragma unroll
                for (uint r = 0u; r < M; r++) {
                    acc0[r] += float(h0[r].x) + float(h0[r].y);
                    acc1[r] += float(h1[r].x) + float(h1[r].y);
                }
                xh4 += M * 32u;
            }
        }
    }
    tm_pick_grp_emit<BOOK, M, true, SPLIT, false, ROT_OUT>(
        acc0, acc1, sv, extra, out, n, post, cap, sv_mode, e, ob, M, cg, lane, os,
        row_ids_dev, rows, p, down_su, down_su_mode, tile_start);
}
