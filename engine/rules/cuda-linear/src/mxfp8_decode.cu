// High-occupancy direct-FMA MXFP8 thin-decode kernels (M = 1..4).
#include <tessera/1/core>
#include <tessera/1/epilogue>
#include <tessera/1/mma>
#include "linear_util.cuh"
#ifndef MXD_EVICT
#define MXD_EVICT 1
#endif
#ifndef MXD_EARLY
#define MXD_EARLY 0
#endif
#ifndef MXD_WIDE_WARPS
#define MXD_WIDE_WARPS 4
#endif
#define MXD_WIDE_THREADS (MXD_WIDE_WARPS * 32)
#ifndef MXD_WIDE_M1_BLK
#define MXD_WIDE_M1_BLK ((32 / MXD_WIDE_WARPS) > 16 ? 16 : (32 / MXD_WIDE_WARPS))
#endif
#ifndef MXD_WIDE_MN_BLK
#define MXD_WIDE_MN_BLK ((24 / MXD_WIDE_WARPS) > 16 ? 16 : (24 / MXD_WIDE_WARPS))
#endif
#define MXD_NAR4_THREADS 128
#ifndef MXD_NAR4_BLK
#define MXD_NAR4_BLK 6
#endif
#define MXD_NAR8_THREADS 256
#ifndef MXD_NAR8_BLK
#define MXD_NAR8_BLK 4
#endif
#if defined(TESSERA_CUDA)
using namespace tessera;
namespace {
struct MxdStream {
    u64 pol;
    TESSERA_FN MxdStream() : pol(0ull) {
#if MXD_EVICT == 1
        pol = lu_evict_pol();
#endif
    }
    TESSERA_FN uint4 load4(const void* ptr) const {
#if MXD_EVICT == 2
        return lu_ld_cs4(ptr);
#elif MXD_EVICT == 1
        return lu_ld_evict4(ptr, pol);
#else
        return lu_ld_nc4(ptr);
#endif
    }
};
TESSERA_FN uint2 mxd_ld_sm2(const u32* s, u32 w, u32 sh) {
    if (sh == 0u) return make_uint2(s[w], s[w + 1u]);
    u32 a = s[w], b = s[w + 1u], c = s[w + 2u], o0, o1;
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(o0) : "r"(a), "r"(b), "r"(sh));
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(o1) : "r"(b), "r"(c), "r"(sh));
    return make_uint2(o0, o1);
}
TESSERA_FN float2 mxd_scale2(float2 v, float sc) { return make_float2(v.x * sc, v.y * sc); }
TESSERA_FN float mxd_fma4(float2 a, float2 b, u32 x0, u32 x1, float acc) {
    return fmaf(a.x, __uint_as_float(x0 << 16u), fmaf(a.y, __uint_as_float(x0 & 0xFFFF0000u),
                fmaf(b.x, __uint_as_float(x1 << 16u), fmaf(b.y, __uint_as_float(x1 & 0xFFFF0000u), acc))));
}
TESSERA_FN float mxd_fma4_asc(float2 a, float2 b, u32 x0, u32 x1, float acc) {
    return fmaf(b.y, __uint_as_float(x1 & 0xFFFF0000u), fmaf(b.x, __uint_as_float(x1 << 16u),
                fmaf(a.y, __uint_as_float(x0 & 0xFFFF0000u), fmaf(a.x, __uint_as_float(x0 << 16u), acc))));
}
// 8 elements/lane (256 elements per step).
template <u32 M, u32 STEPS, u32 UNROLL = STEPS>
TESSERA_FN void mxd_accum8(float acc[M], const u32* sm_u32, const u8* sm_u8, u32 mis, const mma::x_t* __restrict__ x, u64 k_off, u32 k, u32 lane) {
    u32 b_off0 = mis + (lane >> 2) * 33u, q_off0 = b_off0 + 1u + ((lane & 3u) << 3);
    u32 w0_idx = q_off0 >> 2, sh = (q_off0 & 3u) << 3;
    u64 col0 = k_off + u64(lane << 3);
#pragma unroll UNROLL
    for (u32 step = 0u; step < STEPS; step++) {
        u32 eb = sm_u8[b_off0 + step * 264u];
        float sc = lu_e8m0(eb);
        uint2 qw = mxd_ld_sm2(sm_u32, w0_idx + step * 66u, sh);
        u64 col = col0 + u64(step << 8);
#if defined(X_BF16)
        uint4 xh[M];
#pragma unroll
        for (u32 r = 0u; r < M; r++) xh[r] = __ldg(reinterpret_cast<const uint4*>(x + u64(r) * u64(k) + col));
        float2 wa0 = mxd_scale2(mma::w8x2_to_f32x2(qw.x), sc), wa1 = mxd_scale2(mma::w8x2_to_f32x2(qw.x >> 16u), sc);
#pragma unroll
        for (u32 r = 0u; r < M; r++) acc[r] = mxd_fma4(wa0, wa1, xh[r].x, xh[r].y, acc[r]);
        float2 wb0 = mxd_scale2(mma::w8x2_to_f32x2(qw.y), sc), wb1 = mxd_scale2(mma::w8x2_to_f32x2(qw.y >> 16u), sc);
#pragma unroll
        for (u32 r = 0u; r < M; r++) acc[r] = mxd_fma4(wb0, wb1, xh[r].z, xh[r].w, acc[r]);
#else
        float2 wa0 = mxd_scale2(mma::w8x2_to_f32x2(qw.x), sc), wa1 = mxd_scale2(mma::w8x2_to_f32x2(qw.x >> 16u), sc);
#pragma unroll
        for (u32 r = 0u; r < M; r++) {
            float4 xa = *reinterpret_cast<const float4*>(x + u64(r) * u64(k) + col);
            acc[r] = fmaf(wa0.x, xa.x, fmaf(wa0.y, xa.y, fmaf(wa1.x, xa.z, fmaf(wa1.y, xa.w, acc[r]))));
        }
        float2 wb0 = mxd_scale2(mma::w8x2_to_f32x2(qw.y), sc), wb1 = mxd_scale2(mma::w8x2_to_f32x2(qw.y >> 16u), sc);
#pragma unroll
        for (u32 r = 0u; r < M; r++) {
            float4 xb = *reinterpret_cast<const float4*>(x + u64(r) * u64(k) + col + 4u);
            acc[r] = fmaf(wb0.x, xb.x, fmaf(wb0.y, xb.y, fmaf(wb1.x, xb.z, fmaf(wb1.y, xb.w, acc[r]))));
        }
#endif
    }
}
#if !defined(MXD_NO_T256)
// Tail for non-512-multiple K (k % 32 == 0, k % 512 != 0).
template <u32 M>
TESSERA_FN void mxd_tail_k32(float acc[M], const mma::x_t* __restrict__ x, const u8* __restrict__ w, u32 row, u32 k, u32 lane) {
    u32 k_base = k & ~511u;
    u32 rem_groups = (k & 511u) >> 5u;
    u64 row_off = u64(row) * (u64(k >> 5u) * 33ull);
    u32 grp_in_step = lane >> 2u;
    u32 oct = lane & 3u;
#pragma unroll 1
    for (u32 gb = 0u; gb < rem_groups; gb += 8u) {
        u32 g = gb + grp_in_step;
        if (g >= rem_groups) continue;
        const u8* bp = w + row_off + u64((k_base >> 5u) + g) * 33ull;
        float sc = lu_e8m0(__ldg(bp));
        const u8* qp = bp + 1u + (oct << 3u);
        u32 q0 = u32(__ldg(qp)) | (u32(__ldg(qp + 1u)) << 8u)
               | (u32(__ldg(qp + 2u)) << 16u) | (u32(__ldg(qp + 3u)) << 24u);
        u32 q1 = u32(__ldg(qp + 4u)) | (u32(__ldg(qp + 5u)) << 8u)
               | (u32(__ldg(qp + 6u)) << 16u) | (u32(__ldg(qp + 7u)) << 24u);
        u64 col = u64(k_base) + u64(g << 5u) + u64(oct << 3u);
        float2 wa0 = mxd_scale2(mma::w8x2_to_f32x2(q0), sc);
        float2 wa1 = mxd_scale2(mma::w8x2_to_f32x2(q0 >> 16u), sc);
        float2 wb0 = mxd_scale2(mma::w8x2_to_f32x2(q1), sc);
        float2 wb1 = mxd_scale2(mma::w8x2_to_f32x2(q1 >> 16u), sc);
#if defined(X_BF16)
#pragma unroll
        for (u32 r = 0u; r < M; r++) {
            uint4 xh = __ldg(reinterpret_cast<const uint4*>(x + u64(r) * u64(k) + col));
            acc[r] = mxd_fma4_asc(wa0, wa1, xh.x, xh.y, acc[r]);
            acc[r] = mxd_fma4_asc(wb0, wb1, xh.z, xh.w, acc[r]);
        }
#else
#pragma unroll
        for (u32 r = 0u; r < M; r++) {
            float4 xa = *reinterpret_cast<const float4*>(x + u64(r) * u64(k) + col);
            float4 xb = *reinterpret_cast<const float4*>(x + u64(r) * u64(k) + col + 4u);
            acc[r] = fmaf(wa1.y, xa.w, fmaf(wa1.x, xa.z, fmaf(wa0.y, xa.y, fmaf(wa0.x, xa.x, acc[r]))));
            acc[r] = fmaf(wb1.y, xb.w, fmaf(wb1.x, xb.z, fmaf(wb0.y, xb.y, fmaf(wb0.x, xb.x, acc[r]))));
        }
#endif
    }
}
#endif
TESSERA_FN float mxd_epi(float v, u32 mode, const mma::o_t* __restrict__ other, u32 r, u32 row, u32 n) {
#if defined(MXD_PLAIN)
    (void)mode; (void)other; (void)r; (void)row; (void)n; return v;
#else
    if (mode == 0u) return v;
#if defined(MXD_MID_BF16)
    v = __uint_as_float(u32(mma::f32_to_bf16(v)) << 16u);
#endif
    u32 c = epi::code(mode);
    float o = epi::per_out(c) ? mma::load_o(other, u64(r) * u64(n) + u64(row)) : (epi::per_col(c) ? mma::load_o(other, u64(row)) : 0.0f);
    return epi::apply(v, c, o);
#endif
}
// Accumulates strided 512-elem chunks and optional K%32 tail.
template <u32 M, u32 STRIDE, bool PREFETCH>
TESSERA_FN void mxd_row_accum(float acc[M], u32* sm_u32, const mma::x_t* __restrict__ x, const u8* __restrict__ w, u32 row, u32 k, u32 start_ch, u32 lane, bool do_tail) {
    u32 chunks = k >> 9;
    u64 row_off = u64(row) * (u64(k >> 5) * 33ull);
    u32 mis = static_cast<u32>(row_off & 15ull);
    const u8* w0_a = w + (row_off & ~15ull);
    u32 tail_lanes = (mis == 0u) ? 1u : 2u;
    const u8* sm_u8 = reinterpret_cast<const u8*>(sm_u32);
#if defined(X_BF16)
    constexpr u32 UNR = 2u;
#else
    constexpr u32 UNR = 1u;
#endif
    MxdStream stream;
#pragma unroll
    for (u32 r = 0u; r < M; r++) acc[r] = 0.0f;
    if constexpr (PREFETCH) {
        uint4 cur0, cur1;
        auto prefetch = [&](u32 ch) {
            const u8* p = w0_a + u64(ch) * 528ull; cur0 = stream.load4(p + (lane << 4));
            if (lane < tail_lanes) cur1 = stream.load4(p + 512u + (lane << 4));
        };
        if (MXD_EARLY && start_ch < chunks) prefetch(start_ch);
        TESSERA_PDL(); if (!MXD_EARLY && start_ch < chunks) prefetch(start_ch);
        for (u32 ch = start_ch; ch < chunks; ch += STRIDE) {
            *reinterpret_cast<uint4*>(sm_u32 + (lane << 2)) = cur0;
            if (lane < tail_lanes) *reinterpret_cast<uint4*>(sm_u32 + 128u + (lane << 2)) = cur1;
            __syncwarp(); if (ch + STRIDE < chunks) prefetch(ch + STRIDE);
            mxd_accum8<M, 2u, UNR>(acc, sm_u32, sm_u8, mis, x, u64(ch) << 9, k, lane); __syncwarp();
        }
    } else {
        TESSERA_PDL();
        for (u32 ch = start_ch; ch < chunks; ch += STRIDE) {
            const u8* p = w0_a + u64(ch) * 528ull; *reinterpret_cast<uint4*>(sm_u32 + (lane << 2)) = stream.load4(p + (lane << 4));
            if (lane < tail_lanes) *reinterpret_cast<uint4*>(sm_u32 + 128u + (lane << 2)) = stream.load4(p + 512u + (lane << 4));
            __syncwarp(); mxd_accum8<M, 2u, UNR>(acc, sm_u32, sm_u8, mis, x, u64(ch) << 9, k, lane); __syncwarp();
        }
    }
#if !defined(MXD_NO_T256)
    if (do_tail && (k & 511u) != 0u) mxd_tail_k32<M>(acc, x, w, row, k, lane);
#else
    (void)do_tail;
#endif
}
// MXD_WIDE_WARPS-warp direct-L1 MXFP8 decode (zero K-loop block_sync).
template <u32 M>
TESSERA_FN void mxd_wide_run(const mma::x_t* __restrict__ x, const u8* __restrict__ w, const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out, u32 n, u32 k, u32 mode) {
    __shared__ __align__(16) u32 sm_buf[MXD_WIDE_WARPS][136];
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, row = blockIdx.x * MXD_WIDE_WARPS + warp;
    if (row >= n) return;
    float acc[M];
    mxd_row_accum<M, 1u, true>(acc, sm_buf[warp], x, w, row, k, 0u, lane, true);
#pragma unroll
    for (u32 r = 0u; r < M; r++) { float s = lu_warp_sum(acc[r]); if (lane == 0u) mma::store_y(out, u64(r) * u64(n) + u64(row), mxd_epi(s, mode, other, r, row, n)); }
}
// 1-row/CTA, W_WARPS K-split MXFP8 narrow decode (zero global atomics).
template <u32 M, u32 W_WARPS>
TESSERA_FN void mxd_nar_run(const mma::x_t* __restrict__ x, const u8* __restrict__ w, const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out, u32 n, u32 k, u32 mode) {
    __shared__ __align__(16) u32 sm_buf[W_WARPS][136]; __shared__ float part[M][W_WARPS];
    u32 row = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31u; if (row >= n) return;
    float acc[M];
    mxd_row_accum<M, W_WARPS, (W_WARPS == 4u)>(acc, sm_buf[warp], x, w, row, k, warp, lane, warp == 0u);
#pragma unroll
    for (u32 r = 0u; r < M; r++) { float ws = lu_warp_sum(acc[r]); if (lane == 0u) part[r][warp] = ws; }
    prim::block_sync();
    if (threadIdx.x >= M) return;
    u32 r = threadIdx.x; float s = 0.0f;
#pragma unroll
    for (u32 wi = 0u; wi < W_WARPS; wi++) s += part[r][wi];
    mma::store_y(out, u64(r) * u64(n) + u64(row), mxd_epi(s, mode, other, r, row, n));
}
}  // namespace
#define MXD_WIDE_DEF(NAME, M, BLK) extern "C" __global__ __launch_bounds__(MXD_WIDE_THREADS, BLK) void NAME(const mma::x_t* __restrict__ x, const u8* __restrict__ w, const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out, u32 n, u32 k, u32 mode) { mxd_wide_run<M>(x, w, other, out, n, k, mode); }
#define MXD_NAR_DEF(NAME, M, W, THREADS, BLK) extern "C" __global__ __launch_bounds__(THREADS, BLK) void NAME(const mma::x_t* __restrict__ x, const u8* __restrict__ w, const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out, u32 n, u32 k, u32 mode) { mxd_nar_run<M, W>(x, w, other, out, n, k, mode); }
MXD_WIDE_DEF(cuda_mxfp8_dec_wide_m1, 1u, MXD_WIDE_M1_BLK)
MXD_WIDE_DEF(cuda_mxfp8_dec_wide_m2, 2u, MXD_WIDE_MN_BLK)
MXD_WIDE_DEF(cuda_mxfp8_dec_wide_m3, 3u, MXD_WIDE_MN_BLK)
MXD_WIDE_DEF(cuda_mxfp8_dec_wide_m4, 4u, MXD_WIDE_MN_BLK)
MXD_NAR_DEF(cuda_mxfp8_dec_nar4_m2, 2u, 4u, MXD_NAR4_THREADS, MXD_NAR4_BLK)
MXD_NAR_DEF(cuda_mxfp8_dec_nar4_m3, 3u, 4u, MXD_NAR4_THREADS, MXD_NAR4_BLK)
MXD_NAR_DEF(cuda_mxfp8_dec_nar4_m4, 4u, 4u, MXD_NAR4_THREADS, MXD_NAR4_BLK)
MXD_NAR_DEF(cuda_mxfp8_dec_nar8_m2, 2u, 8u, MXD_NAR8_THREADS, MXD_NAR8_BLK)
MXD_NAR_DEF(cuda_mxfp8_dec_nar8_m3, 3u, 8u, MXD_NAR8_THREADS, MXD_NAR8_BLK)
MXD_NAR_DEF(cuda_mxfp8_dec_nar8_m4, 4u, 8u, MXD_NAR8_THREADS, MXD_NAR8_BLK)
#endif
