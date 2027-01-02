// Fused MXFP4 gate+up+SwiGLU and down+mix decode kernels.

#include <tessera/1/core>
#include <tessera/1/mma>
#include "picked_group/picked_group.cuh"
#include "picked_mx4/compact_scales.cuh"
#include "picked_mx4_tc.cuh"
#include "picked_mx4_planar.cuh"
#include "picked_mx4/grp_tc.cuh"

#if defined(TESSERA_CUDA)

#if defined(PMX4_BLK)
#define PMX4_BLK_SET 1
#else
#define PMX4_BLK 4
#endif

namespace {

static __device__ __forceinline__ uint4 pmx4_ld_chunk(
    const u8* w, u64 chunk_off, u64 w_total, u32 nb, u32 lane, u32& align_rem) {
    align_rem = static_cast<u32>(chunk_off & 15ull);
    u64 base_a = chunk_off - u64(align_rem);
    u32 n_vec = (align_rem + nb * 17u + 15u) >> 4u;
    return (lane < n_vec) ? pmx4_ld_safe(w, base_a + (u64(lane) << 4u), w_total) : make_uint4(0u, 0u, 0u, 0u);
}

static __device__ __forceinline__ void pmx4_ld_pair(
    const u8* w, u64 off, u32 rb32, u64 w_total, u32 lane, uint4& pf0, uint4& pf1, u32& rem) {
    rem = static_cast<u32>(off & 15ull);
    u64 base_a = off - u64(rem);
    u32 n_vec = (rem + (rb32 << 1u) + 15u) >> 4u;
    pf0 = (lane < n_vec) ? pmx4_ld_w4(w, base_a + (u64(lane) << 4u), w_total) : make_uint4(0u, 0u, 0u, 0u);
    pf1 = (lane + 32u < n_vec) ? pmx4_ld_w4(w, base_a + (u64(lane + 32u) << 4u), w_total) : make_uint4(0u, 0u, 0u, 0u);
}

#if defined(PMX4_K32) && PMX4_K32 == 1
static __device__ __forceinline__ void pmx4_ld32(const u8* wg, const u8* wu, u64 off, u32 lane, uint4& pg, uint4& pu, u32& pt) {
    pg = pmx4_ld4(wg + off + (u64(lane) << 4u)); pu = pmx4_ld4(wu + off + (u64(lane) << 4u));
    pt = (lane < 16u) ? pmx4_ld1(((lane < 8u) ? wg : wu) + off + 512ull + (u64(lane & 7u) << 2u)) : 0u;
}
static __device__ __forceinline__ void pmx4_st32(u32* sm_g, u32* sm_u, u32 lane, uint4 pg, uint4 pu, u32 pt) {
    *reinterpret_cast<uint4*>(sm_g + (lane << 2u)) = pg; *reinterpret_cast<uint4*>(sm_u + (lane << 2u)) = pu;
    if (lane < 8u) sm_g[128u + lane] = pt; else if (lane < 16u) sm_u[120u + lane] = pt;
}
#endif

static __device__ __forceinline__ void pmx4_stage_blks(u32* sm_u32, const u8* w, u64 chunk_off, u64 w_total, u32 nb, u32 lane, u32& align_rem) {
    align_rem = static_cast<u32>(chunk_off & 15ull);
    u64 base_a = chunk_off - u64(align_rem);
    if (lane < ((align_rem + nb * 17u + 15u) >> 4u)) {
        *reinterpret_cast<uint4*>(sm_u32 + (lane << 2u)) = pmx4_ld_safe(w, base_a + (u64(lane) << 4u), w_total);
    }
}

static __device__ __forceinline__ u32 pmx4_sm_u32(const u32* s, u32 wi, u32 sh) { return sh ? __funnelshift_r(s[wi], s[wi + 1u], sh) : s[wi]; }

static __device__ __forceinline__ void pmx4_decode8_raw(u32 q, float4& w0, float4& w1) {
    u32 h0, h1, h2, h3;
    pmx4_e2m1_h4(q, h0, h1, h2, h3);
    w0 = make_float4(mma::f16_to_f32(h0 & 0xFFFFu), mma::f16_to_f32(h0 >> 16u),
                     mma::f16_to_f32(h1 & 0xFFFFu), mma::f16_to_f32(h1 >> 16u));
    w1 = make_float4(mma::f16_to_f32(h2 & 0xFFFFu), mma::f16_to_f32(h2 >> 16u),
                     mma::f16_to_f32(h3 & 0xFFFFu), mma::f16_to_f32(h3 >> 16u));
}

static __device__ __forceinline__ void pmx4_cp_x8(mma::x_t* dst, const mma::x_t* src) {
#if defined(X_BF16)
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#else
    *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(src);
    *reinterpret_cast<float4*>(dst + 4u) = *reinterpret_cast<const float4*>(src + 4u);
#endif
}

template <bool LDG>
static __device__ __forceinline__ void pmx4_ld_x8_impl(const mma::x_t* p, float4& a, float4& b) {
#if defined(X_BF16)
    pmx4_unpack_bf16x8(LDG ? __ldg(reinterpret_cast<const uint4*>(p)) : *reinterpret_cast<const uint4*>(p), a, b);
#else
    a = LDG ? __ldg(reinterpret_cast<const float4*>(p)) : *reinterpret_cast<const float4*>(p);
    b = LDG ? __ldg(reinterpret_cast<const float4*>(p + 4u)) : *reinterpret_cast<const float4*>(p + 4u);
#endif
}
static __device__ __forceinline__ void pmx4_ld_x8(const mma::x_t* p, float4& a, float4& b) { pmx4_ld_x8_impl<false>(p, a, b); }
static __device__ __forceinline__ void pmx4_ldg_x8(const mma::x_t* p, float4& a, float4& b) { pmx4_ld_x8_impl<true>(p, a, b); }

static __device__ __forceinline__ float pmx4_dot8(float4 w0, float4 w1, float4 xa, float4 xb) {
    float d = fmaf(w0.x, xa.x, fmaf(w0.y, xa.y, fmaf(w0.z, xa.z, w0.w * xa.w)));
    return fmaf(w1.x, xb.x, fmaf(w1.y, xb.y, fmaf(w1.z, xb.z, fmaf(w1.w, xb.w, d))));
}

static __device__ __forceinline__ float pmx4_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

template <u32 NR, u32 STEPS, bool ALIGNED = false, bool UNROLL = true, typename LoadXFn>
static __device__ __forceinline__ void pmx4_dual_steps(
    float acc0[NR], float acc1[NR], const u32* sm0, const u32* sm1,
    u32 base0, u32 base1, u32 b0, u32 nb, u32 lane, LoadXFn&& load_x) {
    u32 lb = lane >> 2u, sub_off = 1u + ((lane & 3u) << 2u);
    const u8* s8_0 = reinterpret_cast<const u8*>(sm0);
    const u8* s8_1 = reinterpret_cast<const u8*>(sm1);
    u32 aligned_sh = ((lb + 1u) & 3u) << 3u;
    if constexpr (ALIGNED) { (void)base0; (void)base1; (void)nb; }
    pmx4_for<STEPS, UNROLL>([&](u32 step) {
        u32 bi = step * 8u + lb;
        if constexpr (!ALIGNED) { if (bi >= nb) return; }
        u32 o0 = ALIGNED ? (bi * 17u) : (base0 + bi * 17u), o1 = ALIGNED ? o0 : (base1 + bi * 17u);
        float sc0 = pmx4_e8m0(s8_0[o0]), sc1 = pmx4_e8m0(s8_1[o1]);
        u32 qo0 = o0 + sub_off, qo1 = o1 + sub_off;
        u32 q0 = pmx4_sm_u32(sm0, qo0 >> 2u, ALIGNED ? aligned_sh : ((qo0 & 3u) << 3u));
        u32 q1 = pmx4_sm_u32(sm1, qo1 >> 2u, ALIGNED ? aligned_sh : ((qo1 & 3u) << 3u));
        u32 col = ((b0 + step * 8u) << 5u) + (lane << 3u);
        float4 w0, w1;
        if constexpr (NR == 1u) {
            float4 xa, xb; load_x(0u, col, xa, xb);
            pmx4_decode8_raw(q0, w0, w1); acc0[0] = fmaf(sc0, pmx4_dot8(w0, w1, xa, xb), acc0[0]);
            pmx4_decode8_raw(q1, w0, w1); acc1[0] = fmaf(sc1, pmx4_dot8(w0, w1, xa, xb), acc1[0]);
        } else {
            pmx4_decode8_raw(q0, w0, w1);
#pragma unroll
            for (u32 r = 0u; r < NR; r++) { float4 xa, xb; load_x(r, col, xa, xb); acc0[r] = fmaf(sc0, pmx4_dot8(w0, w1, xa, xb), acc0[r]); }
            pmx4_decode8_raw(q1, w0, w1);
#pragma unroll
            for (u32 r = 0u; r < NR; r++) { float4 xa, xb; load_x(r, col, xa, xb); acc1[r] = fmaf(sc1, pmx4_dot8(w0, w1, xa, xb), acc1[r]); }
        }
    });
}

struct Pmx4GuPrefetch {
    uint4 pg, pu;
#if defined(PMX4_K32) && PMX4_K32 == 1
    u32 pt;
#else
    u32 rg, ru;
#endif
};
static __device__ __forceinline__ void pmx4_gu_prefetch(
    const u8* wg, const u8* wu, u64 off, u64 w_total, u32 k_blks, u32 lane, Pmx4GuPrefetch& pf) {
#if defined(PMX4_K32) && PMX4_K32 == 1
    (void)w_total; (void)k_blks;
    pmx4_ld32(wg, wu, off, lane, pf.pg, pf.pu, pf.pt);
#else
    u32 nb0 = min(24u, k_blks);
    pf.pg = pmx4_ld_chunk(wg, off, w_total, nb0, lane, pf.rg);
    pf.pu = pmx4_ld_chunk(wu, off, w_total, nb0, lane, pf.ru);
#endif
}

template <u32 NR, bool GROUPED>
static __device__ __forceinline__ void pmx4_gu_row(
    float acc_g[NR], float acc_u[NR], u32* sm_g, u32* sm_u, const mma::x_t* x,
    const u64* x_off, const u8* wg, const u8* wu, u64 row_off, u64 next_off, bool has_next_row,
    u64 w_total, u32 k_blks, u32 lane, Pmx4GuPrefetch& pf) {
#pragma unroll
    for (u32 r = 0u; r < NR; r++) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }
    auto load_x = [&](u32 r, u64 col, float4& xa, float4& xb) {
        pmx4_ldg_x8(x + x_off[r] + col, xa, xb);
    };
#if defined(PMX4_K32) && PMX4_K32 == 1
    (void)w_total;
#pragma unroll 1
    for (u32 b0 = 0u; b0 < k_blks; b0 += 32u) {
        pmx4_st32(sm_g, sm_u, lane, pf.pg, pf.pu, pf.pt);
        __syncwarp();
        if (b0 + 32u < k_blks) {
            pmx4_ld32(wg, wu, row_off + u64(b0 + 32u) * 17ull, lane, pf.pg, pf.pu, pf.pt);
        } else if (has_next_row) {
            pmx4_ld32(wg, wu, next_off, lane, pf.pg, pf.pu, pf.pt);
        }
        pmx4_dual_steps<NR, 4u, true, (!GROUPED || NR == 1u)>(
            acc_g, acc_u, sm_g, sm_u, 0u, 0u, b0, 32u, lane, load_x);
        __syncwarp();
    }
#else
    u32 nb0 = min(24u, k_blks), nrg = 0u, nru = 0u;
#pragma unroll 1
    for (u32 b0 = 0u; b0 < k_blks; b0 += 24u) {
        u32 nb = min(24u, k_blks - b0);
        if (lane < 27u) {
            *reinterpret_cast<uint4*>(sm_g + (lane << 2u)) = pf.pg;
            *reinterpret_cast<uint4*>(sm_u + (lane << 2u)) = pf.pu;
        }
        __syncwarp();
        if (b0 + 24u < k_blks) {
            u32 nnb = min(24u, k_blks - (b0 + 24u));
            u64 noff = row_off + u64(b0 + 24u) * 17ull;
            pf.pg = pmx4_ld_chunk(wg, noff, w_total, nnb, lane, nrg);
            pf.pu = pmx4_ld_chunk(wu, noff, w_total, nnb, lane, nru);
        } else if (has_next_row) {
            pf.pg = pmx4_ld_chunk(wg, next_off, w_total, nb0, lane, nrg);
            pf.pu = pmx4_ld_chunk(wu, next_off, w_total, nb0, lane, nru);
        }
        pmx4_dual_steps<NR, 3u, false, !GROUPED>(
            acc_g, acc_u, sm_g, sm_u, pf.rg, pf.ru, b0, nb, lane, load_x);
        pf.rg = nrg; pf.ru = nru;
        __syncwarp();
    }
#endif
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_gu_accum(
    float acc_g[NR], float acc_u[NR], u32* sm_g, u32* sm_u, const mma::x_t* x,
    const u64 x_off[NR], const u8* wg, const u8* wu, u32 e, u32 row, u32 count, u32 stride, u32 k,
    u32 lane, const u32* csg, const u32* csu) {
#if defined(PMX4_PLANAR) && PMX4_PLANAR == 1
    pmx4_gu_accum_planar<NR>(acc_g, acc_u, sm_g, sm_u, x, x_off, wg, wu, e, row, count, stride, k,
                             lane, csg, csu);
#else
    (void)csg; (void)csu;
    u32 k_blks = k >> 5u;
    u64 row_bytes = u64(k_blks) * 17ull;
    u64 row_off = (u64(e) * u64(stride) + u64(row)) * row_bytes;
    u64 w_total = u64(count) * u64(stride) * row_bytes;
    Pmx4GuPrefetch pf{};
    pmx4_gu_prefetch(wg, wu, row_off, w_total, k_blks, lane, pf);
    pmx4_gu_row<NR, false>(acc_g, acc_u, sm_g, sm_u, x, x_off, wg, wu, row_off, 0ull, false,
                           w_total, k_blks, lane, pf);
#endif
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_grp_finish(
    u32* sm_g, u32* sm_u, float (*sm_out)[16], const u64* sm_xoff, const mma::x_t* x,
    const u8* wg, const u8* wu, u32 k, u32 e, u32 row0, u32 count, u32 stride, float lim, u32 nc,
    u32 warp, u32 lane, const u32* csg, const u32* csu) {
    if (nc == 0u) return;
#if defined(PMX4_PLANAR) && PMX4_PLANAR == 1
    pmx4_grp_finish_planar<NR>(sm_g, sm_u, sm_out, sm_xoff, x, wg, wu, k, e, row0, count, stride,
                               lim, nc, warp, lane, csg, csu);
#else
    (void)csg; (void)csu;
    u32 k_blks = k >> 5u;
    u64 row_bytes = u64(k_blks) * 17ull, w_row0 = u64(e) * u64(stride) + u64(row0);
    u64 w_total = u64(count) * u64(stride) * row_bytes;
    Pmx4GuPrefetch pf{};
    pmx4_gu_prefetch(wg, wu, w_row0 * row_bytes, w_total, k_blks, lane, pf);
#pragma unroll 1
    for (u32 c = 0u; c < nc; c++) {
        float acc_g[NR], acc_u[NR];
        u64 row_off = (w_row0 + u64(c)) * row_bytes;
        pmx4_gu_row<NR, true>(acc_g, acc_u, sm_g, sm_u, x, sm_xoff, wg, wu, row_off, row_off + row_bytes,
                              c + 1u < nc, w_total, k_blks, lane, pf);
        u32 oc = (warp << 2u) + c;
#pragma unroll
        for (u32 r = 0u; r < NR; r++) {
            float g = pmx4_warp_sum(acc_g[r]), u = pmx4_warp_sum(acc_u[r]);
            if (lane == 0u) sm_out[r][oc] = pmx4_swiglu(g, u, lim);
        }
    }
#endif
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_dgrp_finish(
    u32* sm, u8* sm_s, const mma::x_t (*sm_x)[576], float (*sm_out)[64], const float* sm_gw,
    const u64* sm_xoff, const mma::x_t* x, const u8* w, u32 n, u32 k, u32 e, u32 row0, u32 count,
    u32 stride, u32 col_cta, u32 warp, u32 lane, const u32* cs) {
    u32 col0 = col_cta + (warp << 4u);
    if (col0 >= n) return;
    u32 np = min(8u, (n - col0) >> 1u);
    u32 k_blks = k >> 5u;
#if defined(PMX4_PLANAR) && PMX4_PLANAR == 1
    pmx4_dgrp_planar<NR>(sm, sm_s, sm_x, sm_out, sm_gw, sm_xoff, x, w, k, e, row0, count, stride,
                         k_blks, np, warp, lane, cs);
    return;
#else
    (void)sm_s; (void)cs;
    u64 w_row_base = u64(e) * u64(stride) + u64(row0), row_bytes = u64(k_blks) * 17ull;
    u64 w_total = u64(count) * u64(stride) * row_bytes;
    const u8* sm8 = reinterpret_cast<const u8*>(sm);
    auto store_pair = [&](const float a0[NR], const float a1[NR], u32 p) {
#pragma unroll
        for (u32 r = 0u; r < NR; r++) {
            float s0 = pmx4_warp_sum(a0[r]), s1 = pmx4_warp_sum(a1[r]);
            if (lane == 0u) { u32 oc = (warp << 4u) + (p << 1u); sm_out[r][oc] = s0 * sm_gw[r]; sm_out[r][oc + 1u] = s1 * sm_gw[r]; }
        }
    };
#if defined(PMX4_K32) && PMX4_K32 == 1
    (void)sm_x; (void)sm8; (void)w_total;
    if (np == 0u) return;
    u32* sm1 = sm + 136u;
    const u8* r0 = w + w_row_base * row_bytes;
    uint4 pg, pu; u32 pt;
    pmx4_ld32(r0, r0 + row_bytes, 0ull, lane, pg, pu, pt);
    auto ld_x = [&](u32 r, u64 col, float4& xa, float4& xb) {
        pmx4_ldg_x8(x + sm_xoff[r] + col, xa, xb);
    };
#pragma unroll 1
    for (u32 p = 0u; p < np; p++) {
        float acc0[NR] = {}, acc1[NR] = {};
        const u8* r1 = r0 + row_bytes;
        const u8* nr0 = r0 + (row_bytes << 1u);
#pragma unroll 1
        for (u32 b0 = 0u; b0 < k_blks; b0 += 32u) {
            pmx4_st32(sm, sm1, lane, pg, pu, pt);
            __syncwarp();
            if (b0 + 32u < k_blks) {
                pmx4_ld32(r0, r1, u64(b0 + 32u) * 17ull, lane, pg, pu, pt);
            } else if (p + 1u < np) {
                pmx4_ld32(nr0, nr0 + row_bytes, 0ull, lane, pg, pu, pt);
            }
            pmx4_dual_steps<NR, 4u, true, (NR == 1u)>(
                acc0, acc1, sm, sm1, 0u, 0u, b0, 32u, lane, ld_x);
            __syncwarp();
        }
        store_pair(acc0, acc1, p);
        r0 = nr0;
    }
    return;
#else
#if defined(PMX4_K18) && PMX4_K18 == 1
    (void)sm_xoff; (void)x;
    {
#else
    if (k_blks <= 18u) {
#endif
        u32 rb32 = static_cast<u32>(row_bytes), rem = 0u, nrem = 0u;
        uint4 pf0, pf1;
        pmx4_ld_pair(w, w_row_base * row_bytes, rb32, w_total, lane, pf0, pf1, rem);
#pragma unroll 1
        for (u32 p = 0u; p < np; p++) {
            *reinterpret_cast<uint4*>(sm + (lane << 2u)) = pf0;
            if (lane < 9u) *reinterpret_cast<uint4*>(sm + ((lane + 32u) << 2u)) = pf1;
            __syncwarp();
            if (p + 1u < np) pmx4_ld_pair(w, (w_row_base + u64((p + 1u) << 1u)) * row_bytes, rb32, w_total, lane, pf0, pf1, nrem);
            float acc0[NR] = {}, acc1[NR] = {};
            pmx4_dual_steps<NR, 2u, false, (NR == 1u)>(acc0, acc1, sm, sm, rem, rem + rb32, 0u, k_blks, lane,
                [&](u32 r, u64 col, float4& xa, float4& xb) { pmx4_ld_x8(&sm_x[r][static_cast<u32>(col)], xa, xb); });
            if (k_blks > 16u && lane < 16u) {
                u32 is_r1 = lane >> 3u, bi = 16u + ((lane & 7u) >> 2u);
                if (bi < k_blks) {
                    u32 bo = rem + bi * 17u + (is_r1 ? rb32 : 0u), qo = bo + 1u + ((lane & 3u) << 2u), col_k = (bi << 5u) + ((lane & 3u) << 3u);
                    float sc = pmx4_e8m0(sm8[bo]); float4 wa, wb;
                    pmx4_decode8_raw(pmx4_sm_u32(sm, qo >> 2u, (qo & 3u) << 3u), wa, wb);
#pragma unroll
                    for (u32 r = 0u; r < NR; r++) {
                        float4 xa, xb; pmx4_ld_x8(&sm_x[r][col_k], xa, xb);
                        float d = sc * pmx4_dot8(wa, wb, xa, xb);
                        if (is_r1) acc1[r] += d; else acc0[r] += d;
                    }
                }
            }
            store_pair(acc0, acc1, p); rem = nrem;
            __syncwarp();
        }
        return;
    }
#if !defined(PMX4_K18) || PMX4_K18 == 0
#pragma unroll 1
    for (u32 p = 0u; p < np; p++) {
        float acc0[NR] = {}, acc1[NR] = {};
        u64 row0_off = (w_row_base + u64(p << 1u)) * row_bytes, row1_off = row0_off + row_bytes;
#pragma unroll 1
        for (u32 b0 = 0u; b0 < k_blks; b0 += 16u) {
            u32 nb = min(16u, k_blks - b0), rem0, rem1;
            pmx4_stage_blks(sm, w, row0_off + u64(b0) * 17ull, w_total, nb, lane, rem0);
            pmx4_stage_blks(sm + 80u, w, row1_off + u64(b0) * 17ull, w_total, nb, lane, rem1);
            __syncwarp();
            pmx4_dual_steps<NR, 2u>(acc0, acc1, sm, sm, rem0, 320u + rem1, b0, nb, lane,
                [&](u32 r, u64 col, float4& xa, float4& xb) { pmx4_ldg_x8(x + sm_xoff[r] + col, xa, xb); });
            __syncwarp();
        }
        store_pair(acc0, acc1, p);
    }
#endif
#endif
#endif
}

}  // namespace

#if !defined(PMX4_KIND) || PMX4_KIND == 1
// Single-CTA expert grouper for picked MXFP4 tiles.
extern "C" __global__ __launch_bounds__(PICKED_GROUP_THREADS, PICKED_GROUP_MIN_BLOCKS) void
ds41_pmx4_group(const u32* ids, u32* meta, u32 rows, u32 count, u32 first, u32 bm) {
    TESSERA_PDL();
    __shared__ u32 sh[PICKED_GROUP_SH_WORDS];
    __shared__ u32 wc_tot[PICKED_GROUP_WARPS], wt_tot[PICKED_GROUP_WARPS];
    picked_group_run(sh, wc_tot, wt_tot, ids, meta, rows, count, first, bm);
}
#endif

#if !defined(PMX4_KIND) || PMX4_KIND == 2
// Direct warp-cooperative fused MXFP4 gate+up+SwiGLU kernel.
extern "C" __global__ __launch_bounds__(PMX4_THREADS, PMX4_BLK) void ds41_pmx4_gu(
    const mma::x_t* x, const u8* wg, const u8* wu, const u32* ids, mma::y_t* out, u32 n, u32 k,
    u32 count, u32 stride, u32 offset, u32 repeat, u32 first, float lim PMX4_CS_P2) {
    TESSERA_PDL_WAIT();
    __shared__ __align__(16) u32 sm_g[PMX4_WARPS][136];
    __shared__ __align__(16) u32 sm_u[PMX4_WARPS][136];
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 col = (blockIdx.x << 2u) + warp;
    if (col >= n) return;
    u32 row = blockIdx.y, raw = ids[row];
    if (raw < first || (raw - first) >= count) {
        if (lane == 0u) mma::store_y(out, u64(row) * u64(n) + u64(col), 0.0f);
        return;
    }
    u64 x_off[1] = {u64(row / repeat) * u64(k)};
    float acc_g[1], acc_u[1];
    pmx4_gu_accum<1u>(acc_g, acc_u, sm_g[warp], sm_u[warp], x, x_off, wg, wu, raw - first,
                      offset + col, count, stride, k, lane, PMX4_CS_G, PMX4_CS_U);
    float g = pmx4_warp_sum(acc_g[0]), u = pmx4_warp_sum(acc_u[0]);
    TESSERA_PDL_GO();
    if (lane == 0u) mma::store_y(out, u64(row) * u64(n) + u64(col), pmx4_swiglu(g, u, lim));
}
#endif

#if !defined(PMX4_KIND) || PMX4_KIND == 3
#if defined(PMX4_PLANAR) && PMX4_PLANAR == 1 && defined(PMX4_BF16_TC) && PMX4_BF16_TC == 1
#define PMX4_GRP_TC_BF16 1
#else
#define PMX4_GRP_TC_BF16 0
#endif
constexpr u32 PMX4_GRP_BN = 16u;
// Expert-grouped fused MXFP4 gate+up+SwiGLU kernel.
extern "C" __global__ __launch_bounds__(PMX4_THREADS, PMX4_BLK) void ds41_pmx4_grp(
    const mma::x_t* x, const u8* wg, const u8* wu, const u32* meta, mma::y_t* out, u32 n, u32 k,
    u32 count, u32 stride, u32 offset, u32 repeat, u32 max_tiles, float lim PMX4_CS_P2) {
    TESSERA_PDL_WAIT();
#if PMX4_GRP_TC_BF16
    __shared__ union {
        struct { alignas(16) u16 x_bf16[16][512]; alignas(16) uint4 q[PMX4_WARPS][16][8]; } tc;
        struct { alignas(16) u16 x_bf16[8][1024]; alignas(16) uint4 q[PMX4_WARPS][16][8]; } sk4;
        struct { alignas(16) u16 x_bf16[32][256]; alignas(16) uint4 q[2][16][8]; } msp;
        struct { alignas(16) u16 x_bf16[2][5120]; alignas(16) u32 g[PMX4_WARPS][128], u[PMX4_WARPS][128]; } s12;
        alignas(16) float out_f[2][2][8][16];
        alignas(16) float out_f4[2][4][8][16];
    } sm;
#else
    __shared__ __align__(16) u32 sm_g[PMX4_WARPS][136];
    __shared__ __align__(16) u32 sm_u[PMX4_WARPS][136];
    __shared__ __align__(16) float sm_out[4][16];
    __shared__ __align__(8) u64 sm_xoff[4];
    __shared__ u32 sm_rid[4];
#endif
    u32 tile_idx = blockIdx.y;
    if (tile_idx >= meta[0]) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 col_cta = blockIdx.x << 4u;
    if (col_cta >= n) return;
    u32 e = meta[1u + 3u * tile_idx], start = meta[2u + 3u * tile_idx];
    u32 nr = meta[3u + 3u * tile_idx];
    const u32* order = meta + 1u + 3u * max_tiles;
    if (e == count) {
        u32 nc = min(PMX4_GRP_BN, n - col_cta);
        for (u32 idx = tid; idx < nr * nc; idx += PMX4_THREADS) {
            u32 r = idx / nc, c = idx - r * nc;
            mma::store_y(out, u64(order[start + r]) * u64(n) + u64(col_cta + c), 0.0f);
        }
        return;
    }
#if PMX4_GRP_TC_BF16
    u32 my_rid = (lane < nr) ? __ldg(order + start + lane) : 0u;
    Pmx4GrpCtx gc{x, wg, wu, out, PMX4_CS_G, PMX4_CS_U, my_rid / repeat, my_rid, n, k, e, count, stride, offset, col_cta, nr, tid, warp, lane, lim};
    pmx4_grp_bf16_tc_dispatch(sm.tc.x_bf16, sm.tc.q[warp], sm.sk4.x_bf16, sm.msp.x_bf16, sm.msp.q, sm.s12.x_bf16, sm.s12.g[warp], sm.s12.u[warp], sm.out_f, sm.out_f4, gc);
#else
    if (tid < nr) {
        u32 row = order[start + tid];
        sm_rid[tid] = row;
        sm_xoff[tid] = u64(row / repeat) * u64(k);
    }
    prim::block_sync();
    u32 col0 = col_cta + (warp << 2u);
    u32 nc = (col0 < n) ? min(4u, n - col0) : 0u;
    u32 row0 = offset + col0;
#define PMX4_GRP_CALL(R) \
    pmx4_grp_finish<R>(sm_g[warp], sm_u[warp], sm_out, sm_xoff, x, wg, wu, k, e, row0, count, \
                       stride, lim, nc, warp, lane, PMX4_CS_G, PMX4_CS_U)
    if (nr == 1u) PMX4_GRP_CALL(1u);
    else if (nr == 2u) PMX4_GRP_CALL(2u);
    else if (nr == 3u) PMX4_GRP_CALL(3u);
    else PMX4_GRP_CALL(4u);
#undef PMX4_GRP_CALL
    prim::block_sync();
    TESSERA_PDL_GO();
    if (warp < nr && lane < 16u && col_cta + lane < n) {
        mma::store_y(out, u64(sm_rid[warp]) * u64(n) + u64(col_cta + lane), sm_out[warp][lane]);
    }
#endif
}
#endif

#if (!defined(PMX4_KIND) || PMX4_KIND == 4) && (!defined(PMX4_DMIX_WARPS) || PMX4_DMIX_WARPS == 0)
static __device__ __forceinline__ float pmx4_dmix_blk(
    const u32* sm, const u8* sm8, u32 bo, u32 sub_off, float4 xa, float4 xb) {
    float sc = pmx4_e8m0(sm8[bo]);
    u32 qo = bo + sub_off;
    float4 w0, w1;
    pmx4_decode8_raw(pmx4_sm_u32(sm, qo >> 2u, (qo & 3u) << 3u), w0, w1);
    return sc * pmx4_dot8(w0, w1, xa, xb);
}

// Fused MXFP4 down_proj + top-k weighted mix.
extern "C" __global__ __launch_bounds__(PMX4_THREADS, PMX4_BLK) void ds41_pmx4_dmix(
    const mma::x_t* x, const u8* w, const u32* ids, const void* gates, mma::y_t* out, u32 n, u32 k,
    u32 count, u32 stride, u32 offset, u32 top_k, u32 first, u32 g_bf16 PMX4_CS_P1) {
    TESSERA_PDL_WAIT();
#if defined(PMX4_K32) && PMX4_K32 == 1 && (!defined(PMX4_PLANAR) || PMX4_PLANAR == 0)
    __shared__ __align__(16) u32 sm0[PMX4_WARPS][136];
    __shared__ __align__(16) u32 sm1[PMX4_WARPS][136];
    __shared__ float sm_red[PMX4_WARPS][2];
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 col0 = blockIdx.x << 1u;
    if (col0 >= n) return;
    bool has_r1 = (col0 + 1u) < n;
    u32 tok = blockIdx.y, k_blks = k >> 5u, n_ch = k_blks >> 5u, total = top_k * n_ch;
    u64 row_bytes = u64(k_blks) * 17ull;
    auto next_it = [&](u32 from, u32& ki_o, u32& ch_o, u32& e_o) -> u32 {
        for (u32 it = from; it < total; it += PMX4_WARPS) {
            u32 ki = it / n_ch, r = __ldg(ids + tok * top_k + ki);
            if (r >= first && (r - first) < count) {
                ki_o = ki; ch_o = it - ki * n_ch; e_o = r - first;
                return it;
            }
        }
        return total;
    };
    auto ld_it = [&](u32 e, u32 ch, uint4& pg, uint4& pu, u32& pt) {
        const u8* r0 = w + (u64(e) * u64(stride) + u64(offset) + u64(col0)) * row_bytes;
        const u8* r1 = has_r1 ? (r0 + row_bytes) : r0;
        pmx4_ld32(r0, r1, u64(ch) * 544ull, lane, pg, pu, pt);
    };
    float tot0 = 0.0f, tot1 = 0.0f;
    u32 ki = 0u, ch = 0u, e = 0u;
    u32 it = next_it(warp, ki, ch, e);
    if (it < total) {
        uint4 pg, pu; u32 pt;
        ld_it(e, ch, pg, pu, pt);
#pragma unroll 1
        while (it < total) {
            pmx4_st32(sm0[warp], sm1[warp], lane, pg, pu, pt);
            __syncwarp();
            u32 nki = 0u, nch = 0u, ne = 0u;
            u32 nit = next_it(it + PMX4_WARPS, nki, nch, ne);
            if (nit < total) ld_it(ne, nch, pg, pu, pt);
            u32 p_idx = tok * top_k + ki;
            float gw = pmx4_ld_gate(gates, p_idx, g_bf16);
            const mma::x_t* xp = x + u64(p_idx) * u64(k);
            float a0[1] = {0.0f}, a1[1] = {0.0f};
            pmx4_dual_steps<1u, 4u, true, true>(
                a0, a1, sm0[warp], sm1[warp], 0u, 0u, ch << 5u, 32u, lane,
                [&](u32, u64 col, float4& xa, float4& xb) { pmx4_ldg_x8(xp + col, xa, xb); });
            tot0 = fmaf(gw, a0[0], tot0);
            tot1 = fmaf(gw, a1[0], tot1);
            __syncwarp();
            it = nit; ki = nki; ch = nch; e = ne;
        }
    }
    tot0 = pmx4_warp_sum(tot0);
    tot1 = pmx4_warp_sum(tot1);
    if (lane == 0u) { sm_red[warp][0] = tot0; sm_red[warp][1] = tot1; }
    prim::block_sync();
    TESSERA_PDL_GO();
    if (warp == 0u && lane < 2u && (lane == 0u || has_r1)) {
        float sum = (sm_red[0][lane] + sm_red[1][lane]) + (sm_red[2][lane] + sm_red[3][lane]);
        mma::store_y(out, u64(tok) * u64(n) + u64(col0 + lane), sum);
    }
#else
    __shared__ __align__(16) u32 sm_w[PMX4_WARPS][164];
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 col0 = (blockIdx.x << 3u) + (warp << 1u);
    if (col0 >= n) return;
    bool has_r1 = (col0 + 1u) < n;
    u32 tok = blockIdx.y;
    u32* sm = sm_w[warp];
    float tot0 = 0.0f, tot1 = 0.0f;
#if defined(PMX4_PLANAR) && PMX4_PLANAR == 1
    pmx4_dmix_planar(sm, x, w, ids, gates, tok, k, count, stride, offset + col0, top_k, first,
                     g_bf16, lane, tot0, tot1, PMX4_CS_W);
#else
    u32 k_blks = k >> 5u;
    u64 row_bytes = u64(k_blks) * 17ull, w_total = u64(count) * u64(stride) * row_bytes;
    u32 lb = lane >> 2u, sub_off = 1u + ((lane & 3u) << 2u);
    const u8* sm8 = reinterpret_cast<const u8*>(sm);
    auto find_next = [&](u32 from) -> u32 {
        for (u32 j = from; j < top_k; j++) {
            u32 r = __ldg(ids + tok * top_k + j);
            if (r >= first && (r - first) < count) return j;
        }
        return top_k;
    };
#if defined(PMX4_K18) && PMX4_K18 == 1
    {
#else
    if (k_blks <= 18u && has_r1) {
#endif
        u32 rb32 = static_cast<u32>(row_bytes), ki = find_next(0u);
        auto row_off = [&](u32 p_idx) -> u64 {
            return (u64(__ldg(ids + p_idx) - first) * u64(stride) + u64(offset) + u64(col0)) * row_bytes;
        };
        if (ki < top_k) {
            u32 p_idx = tok * top_k + ki, rem = 0u, nrem = 0u;
            uint4 pf0, pf1;
            pmx4_ld_pair(w, row_off(p_idx), rb32, w_total, lane, pf0, pf1, rem);
#pragma unroll 1
            while (ki < top_k) {
                *reinterpret_cast<uint4*>(sm + (lane << 2u)) = pf0;
                if (lane < 9u) *reinterpret_cast<uint4*>(sm + ((lane + 32u) << 2u)) = pf1;
                __syncwarp();
                u32 nki = find_next(ki + 1u);
                if (nki < top_k) pmx4_ld_pair(w, row_off(tok * top_k + nki), rb32, w_total, lane, pf0, pf1, nrem);
                float gw = pmx4_ld_gate(gates, p_idx, g_bf16), acc0 = 0.0f, acc1 = 0.0f;
                const mma::x_t* xp = x + u64(p_idx) * u64(k);
#pragma unroll
                for (u32 step = 0u; step < 2u; step++) {
                    u32 bi = step * 8u + lb;
                    if (bi < k_blks) {
                        u32 bo0 = rem + bi * 17u;
                        float4 xa, xb;
                        pmx4_ldg_x8(xp + (u64(step * 8u) << 5u) + u64(lane << 3u), xa, xb);
                        acc0 += pmx4_dmix_blk(sm, sm8, bo0, sub_off, xa, xb);
                        acc1 += pmx4_dmix_blk(sm, sm8, bo0 + rb32, sub_off, xa, xb);
                    }
                }
                if (k_blks > 16u && lane < 16u) {
                    u32 is_r1 = lane >> 3u, bi = 16u + ((lane & 7u) >> 2u);
                    if (bi < k_blks) {
                        float4 xa, xb;
                        pmx4_ldg_x8(xp + (u64(bi) << 5u) + u64((lane & 3u) << 3u), xa, xb);
                        float d = pmx4_dmix_blk(sm, sm8, rem + bi * 17u + (is_r1 ? rb32 : 0u), sub_off, xa, xb);
                        if (is_r1) acc1 += d; else acc0 += d;
                    }
                }
                tot0 = fmaf(gw, acc0, tot0); tot1 = fmaf(gw, acc1, tot1);
                __syncwarp();
                ki = nki; p_idx = tok * top_k + ki; rem = nrem;
            }
        }
    }
#if !defined(PMX4_K18) || PMX4_K18 == 0
    else {
        u32 n_rows = has_r1 ? 2u : 1u;
#pragma unroll 1
        for (u32 ki = find_next(0u); ki < top_k; ki = find_next(ki + 1u)) {
            u32 p_idx = tok * top_k + ki;
            float gw = pmx4_ld_gate(gates, p_idx, g_bf16);
            u64 base_row = u64(__ldg(ids + p_idx) - first) * u64(stride) + u64(offset) + u64(col0);
            const mma::x_t* xp = x + u64(p_idx) * u64(k);
#pragma unroll 1
            for (u32 ri = 0u; ri < n_rows; ri++) {
                u64 roff = (base_row + u64(ri)) * row_bytes;
                float acc = 0.0f;
#pragma unroll 1
                for (u32 b0 = 0u; b0 < k_blks; b0 += 16u) {
                    u32 nb = min(16u, k_blks - b0), rem = 0u;
                    pmx4_stage_blks(sm, w, roff + u64(b0) * 17ull, w_total, nb, lane, rem);
                    __syncwarp();
#pragma unroll
                    for (u32 step = 0u; step < 2u; step++) {
                        u32 bi = step * 8u + lb;
                        if (bi < nb) {
                            float4 xa, xb;
                            pmx4_ldg_x8(xp + (u64(b0 + step * 8u) << 5u) + u64(lane << 3u), xa, xb);
                            acc += pmx4_dmix_blk(sm, sm8, rem + bi * 17u, sub_off, xa, xb);
                        }
                    }
                    __syncwarp();
                }
                if (ri == 0u) tot0 = fmaf(gw, acc, tot0); else tot1 = fmaf(gw, acc, tot1);
            }
        }
    }
#endif
#endif
    tot0 = pmx4_warp_sum(tot0);
    tot1 = pmx4_warp_sum(tot1);
    TESSERA_PDL_GO();
    if (lane == 0u) {
        mma::store_y(out, u64(tok) * u64(n) + u64(col0), tot0);
        if (has_r1) mma::store_y(out, u64(tok) * u64(n) + u64(col0) + 1ull, tot1);
    }
#endif
}
#endif

#if !defined(PMX4_KIND) || PMX4_KIND == 5
#if defined(PMX4_PLANAR) && PMX4_PLANAR == 1 && defined(PMX4_BF16_TC) && PMX4_BF16_TC == 1
#define PMX4_DGRP_TC_BF16 1
#define PMX4_DGRP_WIDE 0
#elif defined(PMX4_PLANAR) && PMX4_PLANAR == 1 && defined(PMX4_DGRP_BN128) && PMX4_DGRP_BN128 == 1
#define PMX4_DGRP_TC_BF16 0
#define PMX4_DGRP_WIDE 1
#else
#define PMX4_DGRP_TC_BF16 0
#define PMX4_DGRP_WIDE 0
#endif
#if PMX4_DGRP_TC_BF16 || PMX4_DGRP_WIDE
constexpr u32 PMX4_DGRP_THREADS = 256u;
#if defined(PMX4_BLK_SET)
constexpr u32 PMX4_DGRP_BLK = PMX4_BLK;
#else
constexpr u32 PMX4_DGRP_BLK = 2u;
#endif
#else
constexpr u32 PMX4_DGRP_THREADS = PMX4_THREADS;
constexpr u32 PMX4_DGRP_BLK = PMX4_BLK;
#endif
// Expert-grouped MXFP4 down_proj + weighted mix kernel.
extern "C" __global__ __launch_bounds__(PMX4_DGRP_THREADS, PMX4_DGRP_BLK) void ds41_pmx4_dgrp(
    const mma::x_t* x, const u8* w, const void* gates, const u32* meta, mma::y_t* out, u32 n, u32 k,
    u32 count, u32 stride, u32 offset, u32 top_k, u32 max_tiles, u32 g_bf16 PMX4_CS_P1) {
    TESSERA_PDL_WAIT();
    if (top_k == 0u) {
        pmx4_zero_out(out, k, n);
        return;
    }
#if PMX4_DGRP_TC_BF16
#if defined(PMX4_K18) && PMX4_K18 == 1
    __shared__ struct { alignas(16) u16 x8[8][584]; alignas(16) uint4 q[8][16 * 18]; alignas(16) u8 s[8][16 * 18]; } sm_k18;
#else
    __shared__ __align__(16) u16 sm_x[16][256];
    __shared__ __align__(16) uint4 sm_q[8][16][8];
#endif
    __shared__ u32 sm_tok[32];
    __shared__ float sm_gw[32];
#else
#if PMX4_DGRP_WIDE
    __shared__ __align__(16) mma::x_t sm_x[4][576];
    __shared__ __align__(16) u32 sm_q[8][16 * 18 * 4];
    __shared__ __align__(16) u8 sm_s[8][16 * 18];
#else
#if defined(PMX4_K64) && PMX4_K64 == 1
    const mma::x_t (*sm_x)[576] = nullptr;
    __shared__ __align__(16) u8 sm_s[PMX4_WARPS][16 * 68];
    __shared__ __align__(16) u32 sm_w[PMX4_WARPS][164];
#elif defined(PMX4_K32) && PMX4_K32 == 1 && (!defined(PMX4_PLANAR) || PMX4_PLANAR == 0)
    const mma::x_t (*sm_x)[576] = nullptr;
    __shared__ __align__(16) u32 sm_w[PMX4_WARPS][272];
#else
    __shared__ __align__(16) mma::x_t sm_x[4][576];
    __shared__ __align__(16) u32 sm_w[PMX4_WARPS][164];
#endif
    __shared__ __align__(16) float sm_out[4][64];
#if !defined(PMX4_K18) || PMX4_K18 == 0
    __shared__ __align__(8) u64 sm_xoff[4];
#else
    const u64* sm_xoff = nullptr;
#endif
#endif
    __shared__ u32 sm_tok[4];
    __shared__ float sm_gw[4];
#endif
    u32 tile_idx = blockIdx.y;
    if (tile_idx >= meta[0]) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 col_cta = blockIdx.x << ((PMX4_DGRP_TC_BF16 || PMX4_DGRP_WIDE) ? 7u : 6u);
    if (col_cta >= n) return;
    u32 e = meta[1u + 3u * tile_idx];
    if (e == count) return;
    u32 start = meta[2u + 3u * tile_idx], nr = meta[3u + 3u * tile_idx];
    const u32* order = meta + 1u + 3u * max_tiles;
#if PMX4_DGRP_TC_BF16
    u32 col_w = col_cta + (warp << 4u), k_blks = k >> 5u, row0 = offset + col_w;
    Pmx4DgrpCtx ctx{sm_tok, order, PMX4_CS_W, sm_gw, x, w, out, start, n, k, k_blks, e, row0, count, stride, col_w, nr, tid, lane};
#if defined(PMX4_K18) && PMX4_K18 == 1
    if (nr == 1u) { pmx4_dgrp_k18_nr1(sm_k18.q[warp], sm_k18.s[warp], ctx, gates, top_k, g_bf16); return; }
#endif
    if (tid < nr) {
        u32 p_idx = __ldg(order + start + tid);
        sm_tok[tid] = p_idx / top_k;
        sm_gw[tid] = pmx4_ld_gate(gates, p_idx, g_bf16);
    }
#if defined(PMX4_K18) && PMX4_K18 == 1
    pmx4_dgrp_k18_all(sm_k18.x8, sm_k18.q[warp], sm_k18.s[warp], ctx);
#else
    if (nr == 1u) pmx4_dgrp_k8_simt<1u>(sm_x, sm_q[warp], ctx);
    else if (nr == 2u) pmx4_dgrp_k8_simt<2u>(sm_x, sm_q[warp], ctx);
    else if (nr <= 8u) pmx4_dgrp_k8_tc<1u>(sm_x, sm_q[warp], ctx);
    else {
#pragma unroll 1
        for (u32 r0 = 0u; r0 < nr; r0 += 16u) {
            Pmx4DgrpCtx sub = ctx;
            sub.sm_tok += r0; sub.sm_gw += r0; sub.start += r0; sub.nr = min(16u, nr - r0);
            pmx4_dgrp_k8_tc<2u>(sm_x, sm_q[warp], sub);
            if (r0 + 16u < nr) prim::block_sync();
        }
    }
#endif
#else
    if (tid < nr) {
        u32 p_idx = order[start + tid];
        sm_tok[tid] = p_idx / top_k;
        sm_gw[tid] = pmx4_ld_gate(gates, p_idx, g_bf16);
#if !PMX4_DGRP_WIDE && (!defined(PMX4_K18) || PMX4_K18 == 0)
        sm_xoff[tid] = u64(p_idx) * u64(k);
#endif
    }
#if (!defined(PMX4_K64) || PMX4_K64 == 0) && \
    (!defined(PMX4_K32) || PMX4_K32 == 0 || (defined(PMX4_PLANAR) && PMX4_PLANAR == 1))
    if (k <= 576u) {
        u32 chunks8 = k >> 3u;
        for (u32 idx = tid; idx < nr * chunks8; idx += PMX4_DGRP_THREADS) {
            u32 r = idx / chunks8, c8 = (idx - r * chunks8) << 3u;
            u32 p_idx = order[start + r];
            pmx4_cp_x8(&sm_x[r][c8], x + u64(p_idx) * u64(k) + c8);
        }
    }
#endif
    prim::block_sync();
#if PMX4_DGRP_WIDE
    u32 col_w = col_cta + (warp << 4u), k_blks = k >> 5u, row0 = offset + col_w;
#define PMX4_BN128_CALL(R) \
    pmx4_dgrp_bn128<R>(sm_q[warp], sm_s[warp], sm_x, sm_tok, sm_gw, w, out, n, k_blks, e, row0, \
                       count, stride, col_w, lane, PMX4_CS_W)
    if (nr == 1u) PMX4_BN128_CALL(1u);
    else if (nr == 2u) PMX4_BN128_CALL(2u);
    else if (nr == 3u) PMX4_BN128_CALL(3u);
    else PMX4_BN128_CALL(4u);
#undef PMX4_BN128_CALL
#else
    u32 row0 = offset + col_cta + (warp << 4u);
#if defined(PMX4_K64) && PMX4_K64 == 1
    u8* warp_s = sm_s[warp];
#else
    u8* warp_s = nullptr;
#endif
#define PMX4_DGRP_CALL(R) \
    pmx4_dgrp_finish<R>(sm_w[warp], warp_s, sm_x, sm_out, sm_gw, sm_xoff, x, w, n, k, e, row0, \
                        count, stride, col_cta, warp, lane, PMX4_CS_W)
    if (nr == 1u) PMX4_DGRP_CALL(1u);
    else if (nr == 2u) PMX4_DGRP_CALL(2u);
    else if (nr == 3u) PMX4_DGRP_CALL(3u);
    else PMX4_DGRP_CALL(4u);
#undef PMX4_DGRP_CALL
    prim::block_sync();
    TESSERA_PDL_GO();
    if (warp < nr) {
        pmx4_add64(out, u64(sm_tok[warp]) * u64(n) + u64(col_cta), sm_out[warp], n - col_cta, lane);
    }
#endif
#endif
}
#endif

#endif
