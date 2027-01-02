// Shared-KV FP8 listed GQA-256 prep and attend kernels.

#include <tessera/1/core>
#include <tessera/1/mma>
#include "gqa256_share8.cuh"
#include "gqa256_share_prep.cuh"

#if defined(TESSERA_CUDA)

#ifndef GQA256_SHARE_PREP_MIN_BLOCKS
#define GQA256_SHARE_PREP_MIN_BLOCKS 3
#endif

#ifndef GQA256_FP8_SHARE2_MIN_BLOCKS
#if defined(__CUDA_ARCH__)
#define GQA256_FP8_SHARE2_MIN_BLOCKS (__CUDA_ARCH__ < 1000 ? 3 : 4)
#else
#define GQA256_FP8_SHARE2_MIN_BLOCKS 4
#endif
#endif

#ifndef GQA256_FP8_SHARE4_MIN_BLOCKS
#define GQA256_FP8_SHARE4_MIN_BLOCKS 3
#endif

#if defined(X_BF16) && defined(Y_BF16)
#define GQA256_SHARE_NAME(BASE) bf16xy_##BASE
#elif defined(X_BF16)
#define GQA256_SHARE_NAME(BASE) bf16x_##BASE
#elif defined(Y_BF16)
#define GQA256_SHARE_NAME(BASE) bf16y_##BASE
#else
#define GQA256_SHARE_NAME(BASE) BASE
#endif

namespace {

struct alignas(16) gqa256_fp8_share2_smem {
    union { u8 v_u8[32][256]; float s[16][4][32]; } sv;
    u8 k_u8[32][256];
    u16 p8[16][16];
    float q_scale[16][4];
    u64 blk_off[8][8];
    u32 row_mask[8][2];
    u32 host_mask[8];
    float m[16], l[16], corr[16];
    u32 slot[2], r_base, h0, nh, kv_head, n_blks, t_begin, split_tiles, v_has_nan;
};

static_assert(sizeof(gqa256_fp8_share2_smem) <= 18432u, "share2 smem exceeds budget");

struct alignas(16) gqa256_fp8_share4_smem {
    union { u8 v_u8[32][256]; float s[2][16][4][32]; } sv;
    u8 k_u8[32][256];
    uint4 q1[4][2][32];
    u16 p8[2][16][16];
    float q_scale[2][16][4];
    u64 blk_off[8][8];
    u32 row_mask[8][4];
    u32 host_mask[8];
    float m[32], l[32], corr[32];
    u32 slot[4], r_base, h0, nh, kv_head, n_blks, t_begin, split_tiles, v_has_nan;
};

static_assert(sizeof(gqa256_fp8_share4_smem) <= 31488u, "share4 smem exceeds budget");

template <u32 R, typename Smem>
static __device__ __forceinline__ void gqa_share_resolve4(
    const uint2* entries, const u32* pt, u32 kv_heads, u32 ctx, u32 sh,
    u32 tile_base, u32 lane, u32 dst_half, Smem& sm) {
    u32 b_idx = (tile_base << 3u) + lane;
    u32 tile_sub = lane >> 3u, bi = lane & 7u;
    u32 m = 0u;
    bool ih = false;
    u64 off = 0ull;
    if (b_idx < sm.n_blks) {
        uint2 e = __ldg(entries + b_idx);
        u32 raw_blk = e.x;
        m = e.y;
        u32 s_idx = raw_blk >> 30u, blk = raw_blk & 0x3FFFFFFFu;
        off = (kv_row_tier(pt, sm.slot[s_idx], blk << 2u, ctx, sh, ih) * kv_heads + sm.kv_head) * 256ull;
    }
    u32 s = dst_half + tile_sub;
    sm.blk_off[s][bi] = off;
#pragma unroll
    for (u32 ri = 0u; ri < R; ri++) {
        u32 rm = ((m >> (ri << 2u)) & 0xFu) << (bi << 2u);
        rm |= __shfl_xor_sync(0xFFFFFFFFu, rm, 1u);
        rm |= __shfl_xor_sync(0xFFFFFFFFu, rm, 2u);
        rm |= __shfl_xor_sync(0xFFFFFFFFu, rm, 4u);
        if (bi == 0u) sm.row_mask[s][ri] = rm;
    }
    u32 hm = (ih ? 0xFu : 0u) << (bi << 2u);
    hm |= __shfl_xor_sync(0xFFFFFFFFu, hm, 1u);
    hm |= __shfl_xor_sync(0xFFFFFFFFu, hm, 2u);
    hm |= __shfl_xor_sync(0xFFFFFFFFu, hm, 4u);
    if (bi == 0u) sm.host_mask[s] = hm;
}

static __device__ __forceinline__ void gqa_share_cp_k(
    const u8* dev, const u8* host, const u64 blk_off[8], u32 any_mask, u32 hmask,
    u32 tk, u32 bi0, u32 sw_k, u32 lane_off, u8 k_u8[32][256]) {
    if (__builtin_expect(hmask == 0u && any_mask == 0xFFFFFFFFu, 1)) {
        attn_cp_async16(&k_u8[tk][sw_k], dev + blk_off[bi0] + lane_off, 16u);
        attn_cp_async16(&k_u8[tk + 16u][sw_k], dev + blk_off[bi0 + 4u] + lane_off, 16u);
        attn_cp_commit();
        return;
    }
#pragma unroll
    for (u32 it = 0u; it < 2u; it++) {
        u32 rr = tk + (it << 4u), bi = bi0 + (it << 2u);
        if (((any_mask >> rr) & 1u) == 0u) {
            attn_cp_async16(&k_u8[rr][sw_k], dev, 0u);
        } else if (((hmask >> rr) & 1u) != 0u) {
            *reinterpret_cast<uint4*>(&k_u8[rr][sw_k]) =
                *reinterpret_cast<const uint4*>(host + blk_off[bi] + lane_off);
        } else {
            attn_cp_async16(&k_u8[rr][sw_k], dev + blk_off[bi] + lane_off, 16u);
        }
    }
    attn_cp_commit();
}

static __device__ __forceinline__ void gqa_share_load_u4(
    const u8* dev, const u8* host, const u64 blk_off[8], u32 any_mask, u32 hmask,
    u32 tk, u32 bi0, u32 lane_off, uint4 out[2]) {
    if (__builtin_expect(hmask == 0u && any_mask == 0xFFFFFFFFu, 1)) {
        out[0] = __ldg(reinterpret_cast<const uint4*>(dev + blk_off[bi0] + lane_off));
        out[1] = __ldg(reinterpret_cast<const uint4*>(dev + blk_off[bi0 + 4u] + lane_off));
        return;
    }
#pragma unroll
    for (u32 it = 0u; it < 2u; it++) {
        u32 rr = tk + (it << 4u), bi = bi0 + (it << 2u);
        if (((any_mask >> rr) & 1u) != 0u) {
            bool is_host = ((hmask >> rr) & 1u) != 0u;
            const u8* p = (is_host ? host : dev) + blk_off[bi] + lane_off;
            out[it] = is_host ? *reinterpret_cast<const uint4*>(p)
                              : __ldg(reinterpret_cast<const uint4*>(p));
        } else {
            out[it] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

static __device__ __forceinline__ void gqa_share_stage_v(
    u8 v_u8[32][256], const uint4 vr[2], u32 tk, u32 l16, u32 lane, u32& v_has_nan) {
    u32 sw = (l16 ^ tk) << 4u;
    *reinterpret_cast<uint4*>(&v_u8[tk << 1u][sw]) = vr[0];
    *reinterpret_cast<uint4*>(&v_u8[(tk << 1u) | 1u][sw]) = vr[1];
    u32 nan_or = ((vr[0].x & 0x7F7F7F7Fu) + 0x01010101u) |
                 ((vr[0].y & 0x7F7F7F7Fu) + 0x01010101u) |
                 ((vr[0].z & 0x7F7F7F7Fu) + 0x01010101u) |
                 ((vr[0].w & 0x7F7F7F7Fu) + 0x01010101u) |
                 ((vr[1].x & 0x7F7F7F7Fu) + 0x01010101u) |
                 ((vr[1].y & 0x7F7F7F7Fu) + 0x01010101u) |
                 ((vr[1].z & 0x7F7F7F7Fu) + 0x01010101u) |
                 ((vr[1].w & 0x7F7F7F7Fu) + 0x01010101u);
    if (__builtin_expect(__any_sync(0xFFFFFFFFu, (nan_or & 0x80808080u) != 0u), 0)) {
        if (lane == 0u) atomicOr(&v_has_nan, 1u);
    }
}

static __device__ __forceinline__ void gqa_share_pv_nan_pair(
    float acc[4][4], const u8 v_u8[32][256], const u16 p8[16][16],
    u32 rm0, u32 rm1, u32 warp, u32 g, u32 t) {
    u32 c0 = (warp << 5u) + (t << 2u);
    u32 l0 = c0 >> 4u, l1 = (c0 + 16u) >> 4u, off = c0 & 15u;
    u32 any = rm0 | rm1;
#pragma unroll 1
    for (u32 k = 0u; k < 32u; k++) {
        u32 bit = 1u << k;
        if ((any & bit) == 0u) continue;
        u32 tk = k & 15u, vr = (tk << 1u) | (k >> 4u);
        u32 v0 = *reinterpret_cast<const u32*>(&v_u8[vr][((l0 ^ tk) << 4u) + off]);
        u32 v1 = *reinterpret_cast<const u32*>(&v_u8[vr][((l1 ^ tk) << 4u) + off]);
        if ((rm0 & bit) != 0u) {
            float2 pf = gqa_e4m3x2_f32(p8[g][k >> 1u]);
            float pv = ((k & 1u) != 0u) ? pf.y : pf.x;
            float2 f = gqa_e4m3x2_f32(u16(v0));
            acc[0][0] = fmaf(pv, f.x, acc[0][0]);
            acc[1][0] = fmaf(pv, f.y, acc[1][0]);
            f = gqa_e4m3x2_f32(u16(v0 >> 16u));
            acc[0][1] = fmaf(pv, f.x, acc[0][1]);
            acc[1][1] = fmaf(pv, f.y, acc[1][1]);
            f = gqa_e4m3x2_f32(u16(v1));
            acc[2][0] = fmaf(pv, f.x, acc[2][0]);
            acc[3][0] = fmaf(pv, f.y, acc[3][0]);
            f = gqa_e4m3x2_f32(u16(v1 >> 16u));
            acc[2][1] = fmaf(pv, f.x, acc[2][1]);
            acc[3][1] = fmaf(pv, f.y, acc[3][1]);
        }
        if ((rm1 & bit) != 0u) {
            float2 pf = gqa_e4m3x2_f32(p8[g + 8u][k >> 1u]);
            float pv = ((k & 1u) != 0u) ? pf.y : pf.x;
            float2 f = gqa_e4m3x2_f32(u16(v0));
            acc[0][2] = fmaf(pv, f.x, acc[0][2]);
            acc[1][2] = fmaf(pv, f.y, acc[1][2]);
            f = gqa_e4m3x2_f32(u16(v0 >> 16u));
            acc[0][3] = fmaf(pv, f.x, acc[0][3]);
            acc[1][3] = fmaf(pv, f.y, acc[1][3]);
            f = gqa_e4m3x2_f32(u16(v1));
            acc[2][2] = fmaf(pv, f.x, acc[2][2]);
            acc[3][2] = fmaf(pv, f.y, acc[3][2]);
            f = gqa_e4m3x2_f32(u16(v1 >> 16u));
            acc[2][3] = fmaf(pv, f.x, acc[2][3]);
            acc[3][3] = fmaf(pv, f.y, acc[3][3]);
        }
    }
}

static __device__ __forceinline__ void gqa_share_load_ap(
    const u16 p8[16][16], u32 g, u32 t, u32 ap[4]) {
    ap[0] = u32(p8[g][t]) | (u32(p8[g][4u + t]) << 16u);
    ap[1] = u32(p8[g + 8u][t]) | (u32(p8[g + 8u][4u + t]) << 16u);
    ap[2] = u32(p8[g][8u + t]) | (u32(p8[g][12u + t]) << 16u);
    ap[3] = u32(p8[g + 8u][8u + t]) | (u32(p8[g + 8u][12u + t]) << 16u);
}

template <bool FULL>
static __device__ __forceinline__ void gqa_share_softmax_row(
    float sum0, float sum1, u32 vmask, u32 row_m, u32 l16,
    u16 (*p8)[16], float* sm_m, float* sm_l, float* sm_corr) {
    float x0 = sum0, x1 = sum1;
    bool ok0 = true, ok1 = true;
    if constexpr (!FULL) {
        u32 k2 = l16 << 1u;
        ok0 = ((vmask >> k2) & 1u) != 0u;
        ok1 = ((vmask >> (k2 + 1u)) & 1u) != 0u;
        float neg_inf = attn_neg_inf();
        if (!ok0) x0 = neg_inf;
        if (!ok1) x1 = neg_inf;
    }
    float tmax = gqa_fmax(x0, x1);
#pragma unroll
    for (u32 o1 = 1u; o1 <= 8u; o1 <<= 1u) {
        tmax = gqa_fmax(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, o1));
    }
    float om = sm_m[row_m], nm = gqa_fmax(om, tmax), nm_e = nm - 8.0f;
    float p0 = (FULL || ok0) ? gqa_exp2(x0 - nm_e) : 0.0f;
    float p1 = (FULL || ok1) ? gqa_exp2(x1 - nm_e) : 0.0f;
    p8[row_m][l16] = gqa_e4m3x2(p0, p1);
    float ps = (p0 + p1) * (1.0f / 256.0f);
#pragma unroll
    for (u32 o1 = 1u; o1 <= 8u; o1 <<= 1u) {
        ps += __shfl_xor_sync(0xFFFFFFFFu, ps, o1);
    }
    if (l16 == 0u) {
        float ol = sm_l[row_m], alpha = (ol != 0.0f) ? gqa_exp2(om - nm) : 0.0f;
        sm_m[row_m] = nm;
        sm_l[row_m] = ol * alpha + ps;
        sm_corr[row_m] = alpha;
    }
}

template <bool UNROLL_KS = true, typename LoadQ>
static __device__ __forceinline__ void gqa_share_qk_tile_with(
    const u8 k_u8[32][256], LoadQ load_q, float s_out[16][4][32],
    u32 wg, u32 wl, u32 lane, u32 g, u32 t) {
    u32 s_xor_w = (g & 3u) << 2u;
    float s0[2][4] = {};
    u32 kr = (wg << 4u) + ((lane >> 4u) << 3u) + (lane & 7u);
    u32 ksw = kr & 7u, kbit = (lane >> 3u) & 1u;
    auto body = [&](u32 ks) {
        u32 col16 = (wl << 2u) + (ks << 1u) + kbit, kb[4], qa[4];
        load_q(ks, qa);
        attn_ldm_x4(kb, &k_u8[kr][(col16 ^ ksw) << 4u]);
        gqa_mma_fp8(s0[0], qa, kb);
        gqa_mma_fp8(s0[1], qa, kb + 2u);
    };
    if constexpr (UNROLL_KS) {
#pragma unroll
        for (u32 ks = 0u; ks < 2u; ks++) body(ks);
    } else {
#pragma unroll 1
        for (u32 ks = 0u; ks < 2u; ks++) body(ks);
    }
#pragma unroll
    for (u32 kt = 0u; kt < 2u; kt++) {
        u32 sc2 = ((wg << 3u) + (kt << 2u) + t) ^ s_xor_w;
        *reinterpret_cast<float2*>(&s_out[g][wl][sc2 << 1u]) = make_float2(s0[kt][0], s0[kt][1]);
        *reinterpret_cast<float2*>(&s_out[g + 8u][wl][sc2 << 1u]) = make_float2(s0[kt][2], s0[kt][3]);
    }
}

static __device__ __forceinline__ void gqa_share_qk_tile(
    const u8 k_u8[32][256], const u32 qf[2][4], float s_out[16][4][32],
    u32 wg, u32 wl, u32 lane, u32 g, u32 t) {
    gqa_share_qk_tile_with(
        k_u8,
        [&](u32 ks, u32 qa[4]) {
            qa[0] = qf[ks][0];
            qa[1] = qf[ks][1];
            qa[2] = qf[ks][2];
            qa[3] = qf[ks][3];
        },
        s_out, wg, wl, lane, g, t);
}

static __device__ __forceinline__ void gqa_share_reduce_softmax(
    const float s_in[16][4][32], const float q_scale[16][4],
    u32 rm0, u32 rm1, u32 tk, u32 l16,
    u16 p8[16][16], float* sm_m, float* sm_l, float* sm_corr) {
    u32 s_rd2 = (l16 ^ ((tk & 3u) << 2u)) << 1u;
    float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
    for (u32 w = 0u; w < 4u; w++) {
        float2 sv = *reinterpret_cast<const float2*>(&s_in[tk][w][s_rd2]);
        float qs = q_scale[tk][w];
        sum0 = fmaf(sv.x, qs, sum0);
        sum1 = fmaf(sv.y, qs, sum1);
    }
    u32 vmask_tk = (tk < 8u) ? rm0 : rm1;
    if (__builtin_expect(vmask_tk == 0xFFFFFFFFu, 1)) {
        gqa_share_softmax_row<true>(sum0, sum1, vmask_tk, tk, l16, p8, sm_m, sm_l, sm_corr);
    } else {
        gqa_share_softmax_row<false>(sum0, sum1, vmask_tk, tk, l16, p8, sm_m, sm_l, sm_corr);
    }
}

static __device__ __forceinline__ void gqa_share_store_out_pair(
    mma::y_t* out, const float acc[4][4], const float* sm_m, const float* sm_l,
    u32 rb_pair, u32 rows, u32 heads, u32 h0, u32 nh, u32 splits,
    u32 warp, u32 g, u32 t, u32 tid) {
    constexpr float P_INV = 1.0f / 256.0f;
    constexpr float LN2 = 0.6931471805599453f;
    u32 split = blockIdx.x;
    if (g < nh) {
#pragma unroll
        for (u32 ri = 0u; ri < 2u; ri++) {
            u32 out_row = rb_pair + ri;
            if (out_row >= rows) continue;
            u32 m_idx = g + (ri << 3u);
            float sc = ((splits == 1u) ? ((sm_l[m_idx] > 0.0f) ? (1.0f / sm_l[m_idx]) : 0.0f) : 1.0f) * P_INV;
            mma::y_t* pg = out + ((splits == 1u)
                ? u64(out_row * heads + h0 + g) * 256ull
                : (u64(out_row * heads + h0 + g) * splits + split) * 260ull);
#pragma unroll
            for (u32 p = 0u; p < 2u; p++) {
                u32 d = (warp << 5u) + (p << 4u) + (t << 2u);
                mma::store_y2(pg + d, acc[p << 1u][ri << 1u] * sc, acc[(p << 1u) + 1u][ri << 1u] * sc);
                mma::store_y2(pg + d + 2u, acc[p << 1u][(ri << 1u) + 1u] * sc, acc[(p << 1u) + 1u][(ri << 1u) + 1u] * sc);
            }
        }
    }
    if (splits > 1u && tid < nh) {
#pragma unroll
        for (u32 ri = 0u; ri < 2u; ri++) {
            u32 out_row = rb_pair + ri;
            if (out_row >= rows) continue;
            u32 m_idx = tid + (ri << 3u);
            u64 ob = (u64(out_row * heads + h0 + tid) * splits + split) * 260ull;
            mma::store_y(out, ob + 256u, sm_m[m_idx] * LN2);
            mma::store_y(out, ob + 257u, sm_l[m_idx]);
        }
    }
}

template <u32 R, typename Smem>
static __device__ __forceinline__ bool gqa_share_init_group(
    const u32* prep_buf, const u32* slots, mma::y_t* out, u32 rows, u32 queries,
    u32 keys, u32 heads, u32 kv_heads, u32 ragged, u32 splits, u32 tid, Smem& sm) {
    if (!gqa_share_place<R, GQA_SHARE_THREADS>(
            prep_buf, slots, out, rows, queries, keys, heads, kv_heads, ragged, splits, tid, sm)) {
        return false;
    }
    if (tid == 0u) sm.v_has_nan = 0u;
    if (tid < (R << 3u)) {
        sm.m[tid] = attn_neg_inf();
        sm.l[tid] = 0.0f;
        sm.corr[tid] = 0.0f;
    }
    prim::block_sync();
    return true;
}

static __device__ __forceinline__ void gqa_share_load_q_pair(
    const mma::x_t* q, u32 rb_pair, u32 rows, u32 heads, u32 h0, u32 nh,
    float sc_h, u32 wg, u32 wl, u32 g, u32 t, float q_scale[16][4], u32 qf[2][4]) {
    u32 q_col = (wl << 6u) + (t << 2u);
    bool v0 = (g < nh) && (rb_pair < rows);
    bool v1 = (g < nh) && (rb_pair + 1u < rows);
    const mma::x_t* qp0 = v0 ? (q + u64(rb_pair * heads + h0 + g) * 256ull + q_col) : nullptr;
    const mma::x_t* qp1 = v1 ? (q + u64((rb_pair + 1u) * heads + h0 + g) * 256ull + q_col) : nullptr;
    gqa_load_q_fp8(qp0, qp1, v0, v1, sc_h, wg, wl, g, t, q_scale, qf);
}

template <u32 R, typename Smem>
static __device__ __forceinline__ u32 gqa_share_any_mask(const Smem& sm, u32 slot_idx) {
    u32 m = sm.row_mask[slot_idx][0] | sm.row_mask[slot_idx][1];
    if constexpr (R == 4u) {
        m |= sm.row_mask[slot_idx][2] | sm.row_mask[slot_idx][3];
    }
    return m;
}

template <u32 R>
static __device__ __forceinline__ const uint2* gqa_share_entries(
    const u32* prep_buf, u32 entries_off, u32 r_base, u32 group_cap) {
    constexpr u32 SHIFT = (R == 4u) ? 2u : 1u;
    return reinterpret_cast<const uint2*>(prep_buf + entries_off) +
           u64(r_base >> SHIFT) * u64(group_cap);
}

template <u32 R, typename Smem>
static __device__ __forceinline__ void gqa256_fp8_share_body(
    const mma::x_t* q, const u8* k_ptr, const u8* v_ptr, const u32* prep_buf,
    const u32* slots, mma::y_t* out, float scale, u32 rows, u32 queries, u32 keys,
    u32 context, u32 heads, u32 kv_heads, u32 ragged, u32 splits,
    u32 entries_off, u32 group_cap, const u32* page_table, u32 page_shift,
    const u8* k_host, const u8* v_host, Smem& sm) {
    constexpr float LOG2E = 1.4426950408889634f;
    float sc_h = scale * LOG2E;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = lane >> 2u, t = lane & 3u, wg = warp >> 2u, wl = warp & 3u;
    if (!gqa_share_init_group<R>(
            prep_buf, slots, out, rows, queries, keys, heads, kv_heads, ragged, splits, tid, sm)) {
        return;
    }

    // Load and E4M3-quantize Q for all rows in the group.
    u32 qf0[2][4];
    if constexpr (R == 2u) {
        gqa_share_load_q_pair(q, sm.r_base, rows, heads, sm.h0, sm.nh, sc_h, wg, wl, g, t, sm.q_scale, qf0);
    } else {
        {
            u32 qf1[2][4];
            gqa_share_load_q_pair(q, sm.r_base + 2u, rows, heads, sm.h0, sm.nh, sc_h, wg, wl, g, t, sm.q_scale[1], qf1);
            if (wg == 0u) {
                sm.q1[wl][0][lane] = make_uint4(qf1[0][0], qf1[0][1], qf1[0][2], qf1[0][3]);
                sm.q1[wl][1][lane] = make_uint4(qf1[1][0], qf1[1][1], qf1[1][2], qf1[1][3]);
            }
        }
        // Keep qf1 and qf0 disjoint to avoid spills.
        asm volatile("" ::: "memory");
        gqa_share_load_q_pair(q, sm.r_base, rows, heads, sm.h0, sm.nh, sc_h, wg, wl, g, t, sm.q_scale[0], qf0);
    }
    prim::block_sync();

    if (warp == 0u || (warp == 1u && sm.split_tiles > 4u)) {
        const uint2* entries = gqa_share_entries<R>(prep_buf, entries_off, sm.r_base, group_cap);
        gqa_share_resolve4<R>(
            entries, page_table, kv_heads, context, page_shift,
            sm.t_begin + (warp << 2u), lane, warp << 2u, sm);
    }
    prim::block_sync();

    u32 t_rel = 0u, resolved_end = (sm.split_tiles < 8u) ? sm.split_tiles : 8u;
    float acc[R >> 1u][4][4] = {};
    u32 tk = tid >> 4u, l16 = tid & 15u;
    u32 bi0 = tk >> 2u;
    u32 sw_k = (l16 ^ (tk & 7u)) << 4u;
    u32 lane_off = ((tk & 3u) * kv_heads << 8u) + (l16 << 4u);
    uint4 vr[2];
    {
        u32 any_m = gqa_share_any_mask<R>(sm, 0u);
        u32 hm = sm.host_mask[0];
        gqa_share_cp_k(k_ptr, k_host, sm.blk_off[0], any_m, hm, tk, bi0, sw_k, lane_off, sm.k_u8);
        gqa_share_load_u4(v_ptr, v_host, sm.blk_off[0], any_m, hm, tk, bi0, lane_off, vr);
        attn_cp_wait0();
    }
    prim::block_sync();

    while (true) {
        // Stage 1: shared-K FP8 QK MMA and background resolve.
        if (tid == 0u) sm.v_has_nan = 0u;
        if constexpr (R == 2u) {
            gqa_share_qk_tile(sm.k_u8, qf0, sm.sv.s, wg, wl, lane, g, t);
        } else {
            gqa_share_qk_tile(sm.k_u8, qf0, sm.sv.s[0], wg, wl, lane, g, t);
            // Serialize R=4 QK halves to keep registers disjoint.
            asm volatile("" ::: "memory");
            gqa_share_qk_tile_with<false>(
                sm.k_u8,
                [&](u32 ks, u32 qa[4]) {
                    uint4 q1v = sm.q1[wl][ks][lane];
                    qa[0] = q1v.x;
                    qa[1] = q1v.y;
                    qa[2] = q1v.z;
                    qa[3] = q1v.w;
                },
                sm.sv.s[1], wg, wl, lane, g, t);
        }
        if (t_rel + 4u >= resolved_end && resolved_end < sm.split_tiles) {
            if (warp == 0u) {
                const uint2* entries = gqa_share_entries<R>(prep_buf, entries_off, sm.r_base, group_cap);
                gqa_share_resolve4<R>(
                    entries, page_table, kv_heads, context, page_shift,
                    sm.t_begin + resolved_end, lane, resolved_end & 7u, sm);
            }
            resolved_end += 4u;
        }
        prim::block_sync();

        u32 t_nxt = t_rel + 1u;
        u32 sc = t_rel & 7u;

        // Stage 2: cp.async K[nxt], per-row masked softmax, and stage V[cur].
        if (t_nxt < sm.split_tiles) {
            u32 sn = t_nxt & 7u;
            u32 any_nxt = gqa_share_any_mask<R>(sm, sn);
            gqa_share_cp_k(k_ptr, k_host, sm.blk_off[sn], any_nxt, sm.host_mask[sn], tk, bi0, sw_k, lane_off, sm.k_u8);
        }
        if constexpr (R == 2u) {
            gqa_share_reduce_softmax(
                sm.sv.s, sm.q_scale, sm.row_mask[sc][0], sm.row_mask[sc][1],
                tk, l16, sm.p8, sm.m, sm.l, sm.corr);
        } else {
            gqa_share_reduce_softmax(
                sm.sv.s[0], sm.q_scale[0], sm.row_mask[sc][0], sm.row_mask[sc][1],
                tk, l16, sm.p8[0], sm.m, sm.l, sm.corr);
            // Serialize R=4 softmax halves to avoid register spills.
            asm volatile("" ::: "memory");
            gqa_share_reduce_softmax(
                sm.sv.s[1], sm.q_scale[1], sm.row_mask[sc][2], sm.row_mask[sc][3],
                tk, l16, sm.p8[1], sm.m + 16u, sm.l + 16u, sm.corr + 16u);
        }
        __syncwarp();
        // Keep sm.sv.v_u8 writes after sm.sv.s union reads.
        asm volatile("" ::: "memory");
        gqa_share_stage_v(sm.sv.v_u8, vr, tk, l16, lane, sm.v_has_nan);
        prim::block_sync();

        // Stage 3: prefetch V[nxt] and shared-V FP8 PV MMA.
        if (t_nxt < sm.split_tiles) {
            u32 sn = t_nxt & 7u;
            u32 any_nxt = gqa_share_any_mask<R>(sm, sn);
            gqa_share_load_u4(v_ptr, v_host, sm.blk_off[sn], any_nxt, sm.host_mask[sn], tk, bi0, lane_off, vr);
        }
        mla_rescale<4u>(acc[0], sm.corr, g);
        if constexpr (R == 4u) mla_rescale<4u>(acc[1], sm.corr + 16u, g);
        if (__builtin_expect(sm.v_has_nan == 0u, 1)) {
            u32 r[4], be[2], bo[2], ap[4], l15 = lane & 15u, vr_row = (l15 << 1u) | (lane >> 4u);
            auto perm_v = [&](const u32 src[4]) {
                be[0] = __byte_perm(src[0], src[1], 0x6420u);
                be[1] = __byte_perm(src[2], src[3], 0x6420u);
                bo[0] = __byte_perm(src[0], src[1], 0x7531u);
                bo[1] = __byte_perm(src[2], src[3], 0x7531u);
            };
            if constexpr (R == 2u) {
                gqa_share_load_ap(sm.p8, g, t, ap);
                attn_ldm_x4_t(r, &sm.sv.v_u8[vr_row][((warp << 1u) ^ l15) << 4u]);
                perm_v(r);
                gqa_mma_fp8(acc[0][0], ap, be);
                gqa_mma_fp8(acc[0][1], ap, bo);
                attn_ldm_x4_t(r, &sm.sv.v_u8[vr_row][(((warp << 1u) | 1u) ^ l15) << 4u]);
                perm_v(r);
                gqa_mma_fp8(acc[0][2], ap, be);
                gqa_mma_fp8(acc[0][3], ap, bo);
            } else {
                attn_ldm_x4_t(r, &sm.sv.v_u8[vr_row][((warp << 1u) ^ l15) << 4u]);
                perm_v(r);
                gqa_share_load_ap(sm.p8[0], g, t, ap);
                gqa_mma_fp8(acc[0][0], ap, be);
                gqa_mma_fp8(acc[0][1], ap, bo);
                gqa_share_load_ap(sm.p8[1], g, t, ap);
                gqa_mma_fp8(acc[1][0], ap, be);
                gqa_mma_fp8(acc[1][1], ap, bo);
                attn_ldm_x4_t(r, &sm.sv.v_u8[vr_row][(((warp << 1u) | 1u) ^ l15) << 4u]);
                perm_v(r);
                gqa_mma_fp8(acc[1][2], ap, be);
                gqa_mma_fp8(acc[1][3], ap, bo);
                gqa_share_load_ap(sm.p8[0], g, t, ap);
                gqa_mma_fp8(acc[0][2], ap, be);
                gqa_mma_fp8(acc[0][3], ap, bo);
            }
        } else {
            asm volatile("" ::: "memory");
            if constexpr (R == 2u) {
                gqa_share_pv_nan_pair(
                    acc[0], sm.sv.v_u8, sm.p8, sm.row_mask[sc][0], sm.row_mask[sc][1],
                    warp, g, t);
            } else {
                gqa_share_pv_nan_pair(
                    acc[0], sm.sv.v_u8, sm.p8[0], sm.row_mask[sc][0], sm.row_mask[sc][1],
                    warp, g, t);
                asm volatile("" ::: "memory");
                gqa_share_pv_nan_pair(
                    acc[1], sm.sv.v_u8, sm.p8[1], sm.row_mask[sc][2], sm.row_mask[sc][3],
                    warp, g, t);
            }
        }
        if (t_nxt >= sm.split_tiles) break;
        attn_cp_wait0();
        prim::block_sync();
        t_rel = t_nxt;
    }

    asm volatile("" ::: "memory");
    TESSERA_PDL_GO();
    gqa_share_store_out_pair(
        out, acc[0], sm.m, sm.l, sm.r_base, rows, heads, sm.h0, sm.nh, splits,
        warp, g, t, tid);
    if constexpr (R == 4u) {
        gqa_share_store_out_pair(
            out, acc[1], sm.m + 16u, sm.l + 16u, sm.r_base + 2u, rows, heads, sm.h0, sm.nh,
            splits, warp, g, t, tid);
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(GQA_SHARE_THREADS, GQA256_SHARE_PREP_MIN_BLOCKS) void
tessera_gqa256_share2_prep(
    const u32* ids, const u32* slots, const u32* positions, u32* out,
    u32 rows, u32 queries, u32 keys, u32 picks, u32 ragged, u32 before, u32 after,
    u32 entries_off, u32 group_cap) {
    __shared__ gqa256_share_prep_smem sm;
    gqa256_share_prep_body<2u>(
        ids, slots, positions, out, rows, queries, keys, picks, ragged, before, after,
        entries_off, group_cap, sm);
}

extern "C" __global__ __launch_bounds__(GQA_SHARE_THREADS, GQA256_SHARE_PREP_MIN_BLOCKS) void
tessera_gqa256_share4_prep(
    const u32* ids, const u32* slots, const u32* positions, u32* out,
    u32 rows, u32 queries, u32 keys, u32 picks, u32 ragged, u32 before, u32 after,
    u32 entries_off, u32 group_cap) {
    __shared__ gqa256_share_prep_smem sm;
    gqa256_share_prep_body<4u>(
        ids, slots, positions, out, rows, queries, keys, picks, ragged, before, after,
        entries_off, group_cap, sm);
}

extern "C" __global__ __launch_bounds__(GQA_SHARE_THREADS, GQA256_SHARE_PREP_MIN_BLOCKS) void
tessera_gqa256_share8_prep(
    const u32* ids, const u32* slots, const u32* positions, u32* out,
    u32 rows, u32 queries, u32 keys, u32 picks, u32 ragged, u32 before, u32 after,
    u32 entries_off, u32 group_cap) {
    __shared__ gqa256_share_prep_smem sm;
    gqa256_share_prep_body<8u>(
        ids, slots, positions, out, rows, queries, keys, picks, ragged, before, after,
        entries_off, group_cap, sm);
}

extern "C" __global__ __launch_bounds__(GQA_SHARE_THREADS, GQA256_FP8_SHARE2_MIN_BLOCKS) void
GQA256_SHARE_NAME(tessera_gqa256_attend_fp8_share2)(
    const mma::x_t* q, const u8* k, const u8* v, const u32* prep_buf, const u32* slots,
    mma::y_t* out, float scale, u32 rows, u32 queries, u32 keys, u32 context, u32 heads,
    u32 kv_heads, u32 ragged, u32 splits, u32 entries_off, u32 group_cap,
    const u32* page_table, u32 page_shift, const u8* k_host, const u8* v_host) {
    __shared__ gqa256_fp8_share2_smem sm;
    gqa256_fp8_share_body<2u>(
        q, k, v, prep_buf, slots, out, scale, rows, queries, keys, context, heads, kv_heads,
        ragged, splits, entries_off, group_cap, page_table, page_shift, k_host, v_host, sm);
}

extern "C" __global__ __launch_bounds__(GQA_SHARE_THREADS, GQA256_FP8_SHARE4_MIN_BLOCKS) void
GQA256_SHARE_NAME(tessera_gqa256_attend_fp8_share4)(
    const mma::x_t* q, const u8* k, const u8* v, const u32* prep_buf, const u32* slots,
    mma::y_t* out, float scale, u32 rows, u32 queries, u32 keys, u32 context, u32 heads,
    u32 kv_heads, u32 ragged, u32 splits, u32 entries_off, u32 group_cap,
    const u32* page_table, u32 page_shift, const u8* k_host, const u8* v_host) {
    __shared__ gqa256_fp8_share4_smem sm;
    gqa256_fp8_share_body<4u>(
        q, k, v, prep_buf, slots, out, scale, rows, queries, keys, context, heads, kv_heads,
        ragged, splits, entries_off, group_cap, page_table, page_shift, k_host, v_host, sm);
}

extern "C" __global__ __launch_bounds__(GQA_SHARE8_THREADS, GQA256_FP8_SHARE8_MIN_BLOCKS) void
GQA256_SHARE_NAME(tessera_gqa256_attend_fp8_share8)(
    const mma::x_t* q, const u8* k, const u8* v, const u32* prep_buf, const u32* slots,
    mma::y_t* out, float scale, u32 rows, u32 queries, u32 keys, u32 context, u32 heads,
    u32 kv_heads, u32 ragged, u32 splits, u32 entries_off, u32 group_cap,
    const u32* page_table, u32 page_shift, const u8* k_host, const u8* v_host) {
    __shared__ gqa256_fp8_share8_smem sm;
    share8_args a{k, v, k_host, v_host, prep_buf, page_table, kv_heads, context, page_shift, entries_off, group_cap};
    gqa256_fp8_share8_body(q, slots, out, scale, rows, queries, keys, heads, ragged, splits, a, sm);
}

#endif
