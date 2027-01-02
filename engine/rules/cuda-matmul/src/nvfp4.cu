// Blackwell-tuned NVFP4 decode, prefill, and pack kernels.
#include <tessera/1/core>
#include <tessera/1/mma>
#include "linear_util.cuh"
#include "nvfp4_common.cuh"
#include "nvfp4_core.cuh"
#include "nvfp4_mma.cuh"
#include "nvfp4_pack.cuh"
#include "nvfp4_a4.cuh"
#include "nvfp4_large_m_glu.cuh"
#include "nvfp4_large_m_conv.cuh"
#include "nvfp4_large_m.cu"

#if defined(TESSERA_CUDA) && NV4_MODE != 7

namespace {
TESSERA_FN void nv4_unpack8(u32 w4, float scale, float out[8]) {
#if defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH__ >= 1000
    u32 h0, h1, h2, h3;
    asm("{.reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4; "
        "cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; "
        "cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3;}"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(w4));
    out[0] = mma::f16_to_f32(h0) * scale; out[1] = mma::f16_to_f32(h0 >> 16) * scale;
    out[2] = mma::f16_to_f32(h1) * scale; out[3] = mma::f16_to_f32(h1 >> 16) * scale;
    out[4] = mma::f16_to_f32(h2) * scale; out[5] = mma::f16_to_f32(h2 >> 16) * scale;
    out[6] = mma::f16_to_f32(h3) * scale; out[7] = mma::f16_to_f32(h3 >> 16) * scale;
#else
    float2 a = nv4_pair(static_cast<u8>(w4));
    float2 b = nv4_pair(static_cast<u8>(w4 >> 8));
    float2 c = nv4_pair(static_cast<u8>(w4 >> 16));
    float2 e = nv4_pair(static_cast<u8>(w4 >> 24));
    out[0] = a.x * scale; out[1] = a.y * scale; out[2] = b.x * scale; out[3] = b.y * scale;
    out[4] = c.x * scale; out[5] = c.y * scale; out[6] = e.x * scale; out[7] = e.y * scale;
#endif
}

TESSERA_FN float nv4_fma8_bf16(float d, const float w[8], uint4 xv) {
    d = fmaf(w[0], __uint_as_float(xv.x << 16u), d);
    d = fmaf(w[1], __uint_as_float(xv.x & 0xFFFF0000u), d);
    d = fmaf(w[2], __uint_as_float(xv.y << 16u), d);
    d = fmaf(w[3], __uint_as_float(xv.y & 0xFFFF0000u), d);
    d = fmaf(w[4], __uint_as_float(xv.z << 16u), d);
    d = fmaf(w[5], __uint_as_float(xv.z & 0xFFFF0000u), d);
    d = fmaf(w[6], __uint_as_float(xv.w << 16u), d);
    d = fmaf(w[7], __uint_as_float(xv.w & 0xFFFF0000u), d);
    return d;
}

TESSERA_FN float nv4_fma8_f32(float d, const float w[8], float4 xa, float4 xb) {
    d = fmaf(w[0], xa.x, d); d = fmaf(w[1], xa.y, d);
    d = fmaf(w[2], xa.z, d); d = fmaf(w[3], xa.w, d);
    d = fmaf(w[4], xb.x, d); d = fmaf(w[5], xb.y, d);
    d = fmaf(w[6], xb.z, d); d = fmaf(w[7], xb.w, d);
    return d;
}

TESSERA_FN void nv4_accum8(
    float acc[NV4_ROWS], const u8* x, u64 first, u32 m, u32 k, u32 flags,
    u64 k_off, u32 w4, float scale) {
    float w[8];
    nv4_unpack8(w4, scale, w);
    if (flags & 1u) {
#pragma unroll
        for (u32 r = 0; r < NV4_ROWS; r++) {
            if (first + r >= m) continue;
            uint4 xv = nv4_load_u16x8(x + ((first + r) * k + k_off) * 2ull);
            acc[r] = nv4_fma8_bf16(acc[r], w, xv);
        }
    } else {
#pragma unroll
        for (u32 r = 0; r < NV4_ROWS; r++) {
            if (first + r >= m) continue;
            const float* xp = reinterpret_cast<const float*>(x) + (first + r) * k + k_off;
            float4 xa = nv4_load_f32x4(xp);
            float4 xb = nv4_load_f32x4(xp + 4);
            acc[r] = nv4_fma8_f32(acc[r], w, xa, xb);
        }
    }
}

TESSERA_FN void nv4_accum16(
    float acc[NV4_ROWS], const u8* x, u64 first, u32 m, u32 k, u32 flags,
    u64 k_off, u32 xw, u32 yw, float sc) {
    nv4_accum8(acc, x, first, m, k, flags, k_off, xw, sc);
    nv4_accum8(acc, x, first, m, k, flags, k_off + 8ull, yw, sc);
}

// Accumulates chunk range `[c0, c1)` for `k % 64 == 0`.
TESSERA_FN void nv4_mm_fast(
    float acc[NV4_ROWS], const u8* x, const u8* row, u64 first,
    u32 m, u32 k, u32 flags, float head, u32 c0, u32 c1, u32 kw, u32 lane) {
    u32 quad = lane >> 2u, q = lane & 3u;
    u64 pol = nv4_pol();
    u32 stride = NV4_KW * 8u;
    u32 c = c0 + kw * 8u + quad;
    u32 l0 = 0u, m0 = 0u, h0 = 0u;
    if (c < c1) nv4_chunk_raw(row + u64(c) * 36ull, q, pol, l0, m0, h0);
#pragma unroll 1
    for (u32 step = c0 + kw * 8u; step < c1; step += stride) {
        u32 cl = l0, cm = m0, ch = h0;
        u32 cn = c + stride;
        if (cn < c1) nv4_chunk_raw(row + u64(cn) * 36ull, q, pol, l0, m0, h0);
        u32 xw, yw, sb;
        nv4_chunk_unpack(cl, cm, ch, q, xw, yw, sb);
        if (c < c1) {
            nv4_accum16(acc, x, first, m, k, flags, u64(c) * 64ull + u64(q) * 16ull,
                        xw, yw, nv4_e4m3(sb) * head);
        }
        c = cn;
    }
}

// Byte-safe fallback when `k % 64 != 0`.
TESSERA_FN void nv4_mm_tail(
    float acc[NV4_ROWS], const u8* x, const u8* row, u64 first,
    u32 m, u32 k, u32 flags, float head, u32 kw, u32 lane) {
    u32 groups = k >> 4u;
#pragma unroll 1
    for (u32 g = kw * 32u + lane; g < groups; g += NV4_KW * 32u) {
        const u8* gp = row + u64(g) * 9ull;
        float sc = nv4_e4m3(__ldg(gp)) * head;
        u32 xw = u32(__ldg(gp + 1)) | (u32(__ldg(gp + 2)) << 8u)
               | (u32(__ldg(gp + 3)) << 16u) | (u32(__ldg(gp + 4)) << 24u);
        u32 yw = u32(__ldg(gp + 5)) | (u32(__ldg(gp + 6)) << 8u)
               | (u32(__ldg(gp + 7)) << 16u) | (u32(__ldg(gp + 8)) << 24u);
        nv4_accum16(acc, x, first, m, k, flags, u64(g) * 16ull, xw, yw, sc);
    }
}

TESSERA_FN u32 nv4_x2(const u8* x, u64 index, u32 flags) {
    if (flags & 1u) {
        const u8* p = x + index * 2ull;
        if ((reinterpret_cast<u64>(p) & 3ull) == 0ull) {
            return __ldg(reinterpret_cast<const u32*>(p));
        }
        const u16* h = reinterpret_cast<const u16*>(p);
        return u32(__ldg(h)) | (u32(__ldg(h + 1)) << 16u);
    }
    const float* fp = reinterpret_cast<const float*>(x) + index;
    float2 v = ((reinterpret_cast<u64>(fp) & 7ull) == 0ull)
                   ? __ldg(reinterpret_cast<const float2*>(fp))
                   : make_float2(__ldg(fp), __ldg(fp + 1));
    return prim::to_bf16x2(v.x, v.y);
}

// Loads a 64-wide BF16 A tile into swizzled shared memory.
TESSERA_FN void nv4_load_a(
    u32 (*sm)[32], const u8* x, u64 base, u32 m, u32 k, u32 flags, u32 c) {
    if (flags & 1u) {
        for (u32 idx = threadIdx.x; idx < NV4_BM * 8u; idx += NV4_THREADS) {
            u32 rm = idx >> 3u, c16 = idx & 7u;
            u64 gr = base + rm;
            u32 sw = (c16 ^ (rm & 7u)) << 2u;
            const u8* p = x + (gr * k + u64(c) * 64ull + u64(c16) * 8ull) * 2ull;
            nv4_cp16(&sm[rm][sw], p, gr < m);
        }
        nv4_cp_commit();
    } else {
        for (u32 idx = threadIdx.x; idx < NV4_BM * 8u; idx += NV4_THREADS) {
            u32 rm = idx >> 3u, c16 = idx & 7u;
            u64 gr = base + rm;
            u32 sw = (c16 ^ (rm & 7u)) << 2u;
            uint4 pk = make_uint4(0u, 0u, 0u, 0u);
            if (gr < m) {
                const float* p = reinterpret_cast<const float*>(x)
                               + gr * k + u64(c) * 64ull + u64(c16) * 8ull;
                float4 a = nv4_load_f32x4(p);
                float4 b = nv4_load_f32x4(p + 4);
                pk = make_uint4(prim::to_bf16x2(a.x, a.y), prim::to_bf16x2(a.z, a.w),
                                prim::to_bf16x2(b.x, b.y), prim::to_bf16x2(b.z, b.w));
            }
            *reinterpret_cast<uint4*>(&sm[rm][sw]) = pk;
        }
    }
}

TESSERA_FN void nv4_mma_step(
    float acc[NV4_TILES][NV4_NTILES][4], const u32 (*sm)[32], const u8* w,
    u64 col, u32 n, u64 row_bytes, u32 c, u64 pol, u32 pre_b2, u32 lane, u32 r, u32 q) {
    u32 wx[NV4_NTILES], wy[NV4_NTILES], wsc[NV4_NTILES];
#pragma unroll
    for (u32 nt = 0; nt < NV4_NTILES; nt++) {
        const u8* wr = nv4_wrow(w, col, nt, r, n, row_bytes);
        u32 l, mid, hi;
        nv4_chunk_raw(wr + u64(c) * 36ull, q, pol, l, mid, hi);
        nv4_chunk_unpack(l, mid, hi, q, wx[nt], wy[nt], wsc[nt]);
    }
    u32 lr = lane & 15u;
#pragma unroll
    for (u32 g = 0; g < 4u; g++) {
        u32 b[NV4_NTILES][2];
#pragma unroll
        for (u32 nt = 0; nt < NV4_NTILES; nt++) {
            u32 gx = __shfl_sync(0xffffffffu, wx[nt], g, 4);
            u32 gy = __shfl_sync(0xffffffffu, wy[nt], g, 4);
            u32 gs = __shfl_sync(0xffffffffu, wsc[nt], g, 4);
            u32 sc_h = nv4_sc_pack(gs);
            b[nt][0] = nv4_b2((gx >> (8u * q)) & 0xFFu, sc_h, pre_b2);
            b[nt][1] = nv4_b2((gy >> (8u * q)) & 0xFFu, sc_h, pre_b2);
        }
        u32 lc = (g << 1u) | (lane >> 4u);
#pragma unroll
        for (u32 j = 0; j < NV4_TILES; j++) {
            u32 rm = (j << 4u) + lr;
            u32 a[4];
            mma::ldmatrix_x4(a, &sm[rm][(lc ^ (rm & 7u)) << 2u]);
#pragma unroll
            for (u32 nt = 0; nt < NV4_NTILES; nt++) {
                mma::mma_bf16_m16n8k16(acc[j][nt], a, b[nt]);
            }
        }
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(NV4_THREADS) void tessera_nvfp4_mm(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags NV4_MORE) {
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 col_local = warp / NV4_KW, kw = warp % NV4_KW;
    u64 col = u64(blockIdx.x) * NV4_COLS_CTA + col_local;
    NV4_SELECT
    bool active = col < n;
    if constexpr (NV4_KW == 1u) {
        if (!active) return;
    }
    u64 first = u64(blockIdx.y) * NV4_ROWS;
    float acc[NV4_ROWS] = {};
    if (active) {
        float head = *reinterpret_cast<const float*>(w);
        const u8* row = w + 4 + col * u64(k >> 4u) * 9ull;
        if ((k & 63u) == 0u) {
            nv4_mm_fast(acc, x, row, first, m, k, flags, head, 0u, k >> 6u, kw, lane);
        } else {
            nv4_mm_tail(acc, x, row, first, m, k, flags, head, kw, lane);
        }
    }
    if constexpr (NV4_KW == 1u) {
#pragma unroll
        for (u32 r = 0; r < NV4_ROWS; r++) {
            float sum = lu_warp_sum(acc[r]);
            if (lane == 0u && first + r < m) {
                nv4_store_one(y, (first + r) * n + col, sum, flags);
            }
        }
    } else {
        __shared__ float part[NV4_COLS_CTA][NV4_ROWS][NV4_KW];
#pragma unroll
        for (u32 r = 0; r < NV4_ROWS; r++) {
            float sum = lu_warp_sum(acc[r]);
            if (lane == 0u) part[col_local][r][kw] = sum;
        }
        prim::block_sync();
        if (!active || kw != 0u || lane >= NV4_ROWS || first + lane >= m) return;
        float total = 0.0f;
#pragma unroll
        for (u32 s = 0; s < NV4_KW; s++) total += part[col_local][lane][s];
        nv4_store_one(y, (first + lane) * n + col, total, flags);
    }
}

// Stage 1 deterministic split-K decode for narrow N.
extern "C" __global__ __launch_bounds__(NV4_THREADS) void tessera_nvfp4_sk(
    const u8* x, const u8* w, float* out, u32 m, u32 n, u32 k, u32 flags, u32 sk) {
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 col_local = warp / NV4_KW, kw = warp % NV4_KW;
    u64 col = u64(blockIdx.x) * NV4_COLS_CTA + col_local;
    bool active = col < n;
    if constexpr (NV4_KW == 1u) {
        if (!active) return;
    }
    u32 split = blockIdx.y % sk;
    u64 first = u64(blockIdx.y / sk) * NV4_ROWS;
    u32 chunks = k >> 6u;
    u32 per = (chunks + sk - 1u) / sk;
    u32 c0 = split * per;
    u32 c1 = c0 + per;
    if (c1 > chunks) c1 = chunks;
    float acc[NV4_ROWS] = {};
    if (active && c0 < c1) {
        float head = *reinterpret_cast<const float*>(w);
        const u8* row = w + 4 + col * u64(k >> 4u) * 9ull;
        nv4_mm_fast(acc, x, row, first, m, k, flags, head, c0, c1, kw, lane);
    }
    u64 base_out = u64(split) * m * n;
    if constexpr (NV4_KW == 1u) {
#pragma unroll
        for (u32 r = 0; r < NV4_ROWS; r++) {
            float sum = lu_warp_sum(acc[r]);
            if (lane == 0u && first + r < m) {
                out[base_out + (first + r) * n + col] = sum;
            }
        }
    } else {
        __shared__ float part[NV4_COLS_CTA][NV4_ROWS][NV4_KW];
#pragma unroll
        for (u32 r = 0; r < NV4_ROWS; r++) {
            float sum = lu_warp_sum(acc[r]);
            if (lane == 0u) part[col_local][r][kw] = sum;
        }
        prim::block_sync();
        if (!active || kw != 0u || lane >= NV4_ROWS || first + lane >= m) return;
        float total = 0.0f;
#pragma unroll
        for (u32 s = 0; s < NV4_KW; s++) total += part[col_local][lane][s];
        out[base_out + (first + lane) * n + col] = total;
    }
}

// Stage 2 deterministic split-K reduction.
extern "C" __global__ __launch_bounds__(NV4_THREADS) void tessera_nvfp4_red(
    const float* part, const u8* w, u8* y, u32 mn, u32 sk, u32 flags) {
    (void)w;
    u64 idx = u64(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= mn) return;
    float total = 0.0f;
#pragma unroll 1
    for (u32 s = 0; s < sk; s++) total += part[u64(s) * mn + idx];
    nv4_store_one(y, idx, total, flags);
}

// Group products fit BF16. Power-of-two head folds before MMA.
#if NV4_MODE == 1 || NV4_MODE == 2
extern "C" __global__ __launch_bounds__(NV4_T8, NV4_TWO) void tessera_nvfp4_mma(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags NV4_MORE) {
    u64 col = u64(blockIdx.x) * 32ull;
    NV4_SELECT
    if (col >= n) return;
    nv4_mma_small_body<(NV4_MODE == 2)>(x, w, y, m, n, k, flags, col);
}
#elif NV4_MODE == 3
extern "C" __global__ __launch_bounds__(NV4_T8, NV4_TWO) void tessera_nvfp4_mma(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags NV4_MORE) {
    u64 col = u64(blockIdx.x) * 64ull;
    NV4_SELECT
    if (col >= n) return;
    nv4_mma_m64_body(x, w, y, m, n, k, flags, col);
}
#elif NV4_MODE == 4
extern "C" __global__ __launch_bounds__(NV4_T8, NV4_TWO) void tessera_nvfp4_mma(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags NV4_MORE) {
    u32 bx = blockIdx.x, by = blockIdx.y;
    nv4_swizzle(gridDim.x, gridDim.y, blockIdx.x, blockIdx.y, bx, by, 8u);
    u64 col = u64(bx) * 128ull;
    NV4_SELECT
    if (col >= n) return;
    nv4_mma_pf128_body<false>(x, w, y, m, n, k, flags, col, u64(by) * 128ull, by);
}
#elif NV4_MODE == 5
// Packs activations into 128x64 swizzled BF16 tiles for TMA.
extern "C" __global__ __launch_bounds__(NV4_T8) void tessera_nvfp4_pack_bf16(
    const u8* x, u8* out, u32 m, u32 k, u32 bf) {
    u32 nc = k >> 6u;
    u32 m_blk = (m + 127u) >> 7u;
    u64 m_pad = u64(m_blk) << 7u;
    u64 tid = u64(blockIdx.x) * NV4_T8 + threadIdx.x;
    u64 row_c = tid >> 3u;
    u32 c16 = static_cast<u32>(tid) & 7u;
    if (row_c >= m_pad * nc) return;
    u32 row = static_cast<u32>(row_c / nc);
    u32 c = static_cast<u32>(row_c - u64(row) * nc);
    u32 by = row >> 7u, lr = row & 127u;
    u64 tile = u64(by) * nc + c;
    u32 sw = (c16 ^ (lr & 7u)) << 2u;
    uint4 pk = make_uint4(0u, 0u, 0u, 0u);
    if (row < m) {
        u64 elem = u64(row) * k + (u64(c) << 6u) + (u64(c16) << 3u);
        if (bf) {
            pk = nv4_ld_cs_u4_safe(x + elem * 2ull);
        } else {
            const float* xp = reinterpret_cast<const float*>(x) + elem;
            float4 a = nv4_ld_cs_f4_safe(xp);
            float4 b = nv4_ld_cs_f4_safe(xp + 4u);
            pk = make_uint4(prim::to_bf16x2(a.x, a.y), prim::to_bf16x2(a.z, a.w),
                            prim::to_bf16x2(b.x, b.y), prim::to_bf16x2(b.z, b.w));
        }
    }
    u32* dst = reinterpret_cast<u32*>(out) + tile * 4096ull + u64(lr) * 32ull + sw;
    nv4_st_cs_u4(reinterpret_cast<uint4*>(dst), pk);
}

extern "C" __global__ __launch_bounds__(NV4_T8, NV4_TWO) void tessera_nvfp4_mma(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags NV4_MORE) {
    u32 bx = blockIdx.x, by = blockIdx.y;
    nv4_swizzle(gridDim.x, gridDim.y, blockIdx.x, blockIdx.y, bx, by, 8u);
    u64 col = u64(bx) * 128ull;
    NV4_SELECT
    if (col >= n) return;
    nv4_mma_pf128_body<true>(x, w, y, m, n, k, flags, col, u64(by) * 128ull, by);
}
#else
extern "C" __global__ __launch_bounds__(NV4_THREADS) void tessera_nvfp4_mma(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags NV4_MORE) {
    u32 lane = threadIdx.x & 31u, r = lane >> 2u, q = lane & 3u;
    u64 col = (u64(blockIdx.x) * NV4_WARPS + (threadIdx.x >> 5u)) * (8u * NV4_NTILES);
    NV4_SELECT
    bool active = col < n;
    u64 base = u64(blockIdx.y) * NV4_BM;
    float acc[NV4_TILES][NV4_NTILES][4] = {};
    u64 row_bytes = u64(k >> 4u) * 9ull;
    u32 pre_b2 = 0x3F803F80u;
    float head_post = 0.0f;
    if (active) nv4_pre_scale(*reinterpret_cast<const float*>(w), pre_b2, head_post);
    if ((k & 63u) == 0u) {
        __shared__ __align__(16) u32 sm_a[2][NV4_BM][32];
        u32 chunks = k >> 6u;
        u64 pol = nv4_pol();
        nv4_load_a(sm_a[0], x, base, m, k, flags, 0u);
        if (flags & 1u) nv4_cp_wait();
        prim::block_sync();
#pragma unroll 1
        for (u32 c = 0; c < chunks; c++) {
            u32 st = c & 1u, nxt = st ^ 1u;
            if (c + 1u < chunks && (flags & 1u)) {
                nv4_load_a(sm_a[nxt], x, base, m, k, flags, c + 1u);
            }
            if (active) {
                nv4_mma_step(acc, sm_a[st], w, col, n, row_bytes, c, pol, pre_b2, lane, r, q);
            }
            if (c + 1u < chunks) {
                if (flags & 1u) nv4_cp_wait();
                else nv4_load_a(sm_a[nxt], x, base, m, k, flags, c + 1u);
                prim::block_sync();
            }
        }
    } else if (active) {
        u32 groups = k >> 4u;
#pragma unroll 1
        for (u32 i = 0; i < groups; i++) {
            u32 b[NV4_NTILES][2];
#pragma unroll
            for (u32 nt = 0; nt < NV4_NTILES; nt++) {
                const u8* g = nv4_wrow(w, col, nt, r, n, row_bytes) + u64(i) * 9ull;
                u32 sc_h = nv4_sc_pack(__ldg(g));
                b[nt][0] = nv4_b2(__ldg(g + 1u + q), sc_h, pre_b2);
                b[nt][1] = nv4_b2(__ldg(g + 5u + q), sc_h, pre_b2);
            }
#pragma unroll
            for (u32 j = 0; j < NV4_TILES; j++) {
                u64 rr = base + 16u * j + r;
                u64 pos = u64(i) * 16u + u64(q) * 2u;
                u64 a0 = (rr < m ? rr : base) * k + pos;
                u64 a1 = (rr + 8u < m ? rr + 8u : base) * k + pos;
                u32 a[4] = {nv4_x2(x, a0, flags), nv4_x2(x, a1, flags),
                            nv4_x2(x, a0 + 8u, flags), nv4_x2(x, a1 + 8u, flags)};
#pragma unroll
                for (u32 nt = 0; nt < NV4_NTILES; nt++) {
                    mma::mma_bf16_m16n8k16(acc[j][nt], a, b[nt]);
                }
            }
        }
    }
    if (!active) return;
    nv4_store_tile<NV4_TILES, NV4_NTILES, false>(acc, y, base, col, m, n, flags, head_post, r, q);
}
#endif

#endif
