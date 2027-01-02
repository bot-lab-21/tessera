// Blackwell NVFP4 activation pack kernels (planar, legacy, tiled, dynamic).
#ifndef TESSERA_NVFP4_PACK_CUH
#define TESSERA_NVFP4_PACK_CUH

#if defined(TESSERA_CUDA) && NV4_A4 && defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)

namespace {
struct Nv4Block {
    u32 p[8];
    u32 scales;
};
} // namespace

#if NV4_MODE == 1 || NV4_MODE == 2
// Planar FP4 pack for small-M activation paths.
extern "C" __global__ __launch_bounds__(NV4_T8) void tessera_nvfp4_pack(
    const u8* x, u8* out, u32 groups, u32 bf, float scale) {
    u64 warp_base = u64(blockIdx.x) * blockDim.x + (threadIdx.x & ~31u);
    u32 lane = threadIdx.x & 31u;
    if (warp_base >= groups) return;
    u32* out_c32 = reinterpret_cast<u32*>(out);
    const float* xf = reinterpret_cast<const float*>(x);
    u32 sc_words[4];
#pragma unroll
    for (u32 p = 0u; p < 4u; p += 2u) {
        u32 packed_p[2];
#pragma unroll
        for (u32 sub = 0u; sub < 2u; sub++) {
            u64 g0 = warp_base + (p + sub) * 8u;
            u64 elem = g0 * 16ull + lane * 4u;
            float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (g0 + (lane >> 2u) < groups) {
                if (bf) {
                    const u32* xb = reinterpret_cast<const u32*>(x + elem * 2ull);
                    uint2 v = __ldg(reinterpret_cast<const uint2*>(xb));
                    a = make_float4(__uint_as_float(v.x << 16u), __uint_as_float(v.x & 0xFFFF0000u),
                                    __uint_as_float(v.y << 16u), __uint_as_float(v.y & 0xFFFF0000u));
                } else {
                    a = nv4_ld_cs_f4(xf + elem);
                }
            }
            __syncwarp();
            float mx = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2, 4));
            u32 s = mma::f2_e4m3x2(fminf(448.0f, (mx / 6.0f) / scale), 0.0f) & 0xFFu;
            float den = scale * mma::e4m3_to_f32(s);
            u32 c2 = (s && den > 0.0f)
                         ? (nv4_encode(a.x / den, a.y / den) | (nv4_encode(a.z / den, a.w / den) << 8u))
                         : 0u;
            u32 peer = __shfl_down_sync(0xffffffffu, c2, 1, 4);
            packed_p[sub] = c2 | (peer << 16u);
            u32 gs = __shfl_sync(0xffffffffu, s, (lane & 7u) << 2u);
            sc_words[p + sub] = nv4_scales(0xffffffffu, gs);
        }
        u32 src_l = (lane & 15u) << 1u;
        u32 w0 = __shfl_sync(0xffffffffu, packed_p[0], src_l);
        u32 w1 = __shfl_sync(0xffffffffu, packed_p[1], src_l);
        if (warp_base + p * 8u + (lane >> 1u) < groups) {
            out_c32[(warp_base + p * 8u) * 2ull + lane] = (lane < 16u) ? w0 : w1;
        }
    }
    u32 src_s = (lane & 1u) ? 4u : 0u;
    u32 s0 = __shfl_sync(0xffffffffu, sc_words[0], src_s);
    u32 s1 = __shfl_sync(0xffffffffu, sc_words[1], src_s);
    u32 s2 = __shfl_sync(0xffffffffu, sc_words[2], src_s);
    u32 s3 = __shfl_sync(0xffffffffu, sc_words[3], src_s);
    u32 s_out = (lane < 2u) ? s0 : ((lane < 4u) ? s1 : ((lane < 6u) ? s2 : s3));
    if (lane < 8u && (warp_base >> 2u) + lane < (groups >> 2u)) {
        out_c32[u64(groups) * 2ull + (warp_base >> 2u) + lane] = s_out;
    }
}
#elif NV4_MODE == 0
extern "C" __global__ __launch_bounds__(NV4_THREADS) void tessera_nvfp4_pack(
    const u8* x, Nv4Block* out, u32 groups, u32 bf, float scale) {
    u64 warp_id = (u64(blockIdx.x) * blockDim.x + threadIdx.x) >> 5u;
    u32 lane = threadIdx.x & 31u;
    u64 g_warp = warp_id * 32ull;
    if (g_warp >= groups) return;
    float inv6s = (1.0f / 6.0f) / scale;
    if (bf) {
        u32 blk = lane / 9u, off = lane - blk * 9u;
        u32 src_p = blk * 8u + (off & 7u), src_s = blk * 8u;
#pragma unroll
        for (u32 pass = 0u; pass < 2u; pass++) {
            u64 g0 = g_warp + pass * 16u;
            if (g0 >= groups) break;
            u32 rem = static_cast<u32>((groups - g0 < 16ull) ? (groups - g0) : 16ull);
            u32 half_g = lane >> 1u;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
            if (half_g < rem) {
                uint4 a = nv4_load_u16x8(x + (g0 * 2ull + lane) * 16ull);
                v0 = __uint_as_float(a.x << 16u); v1 = __uint_as_float(a.x & 0xFFFF0000u);
                v2 = __uint_as_float(a.y << 16u); v3 = __uint_as_float(a.y & 0xFFFF0000u);
                v4 = __uint_as_float(a.z << 16u); v5 = __uint_as_float(a.z & 0xFFFF0000u);
                v6 = __uint_as_float(a.w << 16u); v7 = __uint_as_float(a.w & 0xFFFF0000u);
            }
            float m0 = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            float m1 = fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)));
            float mx = fmaxf(0.0f, fmaxf(m0, m1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1u));
            u32 s = (half_g < rem && mx > 0.0f)
                ? (mma::f2_e4m3x2(fminf(448.0f, mx * inv6s), 0.0f) & 0xFFu)
                : 0u;
            float den = scale * mma::e4m3_to_f32(s);
            u32 p = 0u;
            if (s && den > 0.0f) {
                float inv = 1.0f / den;
                p = nv4_encode8(v0 * inv, v1 * inv, v2 * inv, v3 * inv,
                                v4 * inv, v5 * inv, v6 * inv, v7 * inv);
            }
            u32 sc = s;
            sc |= __shfl_xor_sync(0xffffffffu, sc, 2u, 8) << 8u;
            sc |= __shfl_xor_sync(0xffffffffu, sc, 4u, 8) << 16u;
            u32 n_words = ((rem + 3u) >> 2u) * 9u;
            u32* out_w = reinterpret_cast<u32*>(out + (g0 >> 2u));
            u32 vp = __shfl_sync(0xffffffffu, p, src_p);
            u32 vs = __shfl_sync(0xffffffffu, sc, src_s);
            if (lane < n_words) out_w[lane] = (off == 8u) ? vs : vp;
            u32 tp = __shfl_sync(0xffffffffu, p, 29u + (lane & 3u));
            u32 ts = __shfl_sync(0xffffffffu, sc, 24u);
            if (n_words == 36u && lane < 4u) out_w[32u + lane] = (lane == 3u) ? ts : tp;
        }
    } else {
        u32 blk = (lane >= 9u) ? 1u : 0u, off = lane - blk * 9u;
        u32 src_p = (blk * 8u + (off & 7u)) * 2u, src_s = blk * 16u;
#pragma unroll
        for (u32 pass = 0u; pass < 4u; pass++) {
            u64 g0 = g_warp + pass * 8u;
            if (g0 >= groups) break;
            u32 rem = static_cast<u32>((groups - g0 < 8ull) ? (groups - g0) : 8ull);
            u32 grp = lane >> 2u;
            float4 a = (grp < rem)
                ? nv4_load_f32x4(reinterpret_cast<const float*>(x) + g0 * 16ull + lane * 4ull)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float mx = fmaxf(0.0f, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)),
                                         fmaxf(fabsf(a.z), fabsf(a.w))));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1u, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2u, 4));
            u32 s = (grp < rem && mx > 0.0f)
                ? (mma::f2_e4m3x2(fminf(448.0f, mx * inv6s), 0.0f) & 0xFFu)
                : 0u;
            float den = scale * mma::e4m3_to_f32(s);
            u32 q16 = 0u;
            if (s && den > 0.0f) {
                float inv = 1.0f / den;
                q16 = nv4_encode4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
            }
            u32 p32 = q16 | (__shfl_down_sync(0xffffffffu, q16, 1u) << 16u);
            u32 sc = s
                   | (__shfl_down_sync(0xffffffffu, s, 4u) << 8u)
                   | (__shfl_down_sync(0xffffffffu, s, 8u) << 16u)
                   | (__shfl_down_sync(0xffffffffu, s, 12u) << 24u);
            u32 n_words = ((rem + 3u) >> 2u) * 9u;
            u32* out_w = reinterpret_cast<u32*>(out + (g0 >> 2u));
            u32 vp = __shfl_sync(0xffffffffu, p32, src_p);
            u32 vs = __shfl_sync(0xffffffffu, sc, src_s);
            if (lane < n_words) out_w[lane] = (off == 8u) ? vs : vp;
        }
    }
}
#endif

#if NV4_MODE == 3
// Tiled-swizzled static FP4 pack for TMA 256x128 prefill.
extern "C" __global__ __launch_bounds__(NV4_T8) void tessera_nvfp4_pack_tiled(
    const u8* x, u8* out, u32 m, u32 k, u32 bf, float scale) {
    u32 ns = (k + 127u) >> 7u;
    u32 m_blk = ((m + 255u) >> 8u) << 1u;
    u64 m_pad = u64(m_blk) << 7u;
    u64 warp_id = (u64(blockIdx.x) * blockDim.x + threadIdx.x) >> 5u;
    u32 lane = threadIdx.x & 31u;
    if (warp_id >= m_pad * ns) return;
    u32 row = static_cast<u32>(warp_id / ns);
    u32 s = static_cast<u32>(warp_id - u64(row) * ns);
    u32 by0 = row >> 7u, lr = row & 127u;
    u64 tile = u64(by0) * ns + s;
    u32* out_u32 = reinterpret_cast<u32*>(out);
    u64 c_off = tile * 2048ull + lr * 16u;
    u64 s_off = u64(m_blk) * ns * 2048ull + tile * 256ull + lr * 2u;
    if (row >= m) {
        if (lane < 16u) nv4_st_cs_u32(out_u32 + c_off + lane, 0u);
        if (lane < 2u) nv4_st_cs_u32(out_u32 + s_off + lane, 0u);
        return;
    }
    u32 col = (s << 7u) + (lane << 2u);
    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (col < k) {
        if (bf) {
            uint2 v = nv4_ld_cs_u2_safe(x + (u64(row) * k + col) * 2ull);
            a = make_float4(__uint_as_float(v.x << 16u), __uint_as_float(v.x & 0xFFFF0000u),
                            __uint_as_float(v.y << 16u), __uint_as_float(v.y & 0xFFFF0000u));
        } else {
            a = nv4_ld_cs_f4_safe(reinterpret_cast<const float*>(x) + u64(row) * k + col);
        }
    }
    __syncwarp();
    float inv6s = (scale > 0.0f) ? ((1.0f / 6.0f) / scale) : 0.0f;
    nv4_emit_fp4_tile(a, scale, inv6s, out_u32, c_off, s_off, lr, lane);
}
#elif NV4_MODE == 4
__device__ __forceinline__ uint2 nv4_ld_elem(const u8* x, u64 idx, uint2*) {
    return nv4_ld_cs_u2_safe(x + idx * 2ull);
}

__device__ __forceinline__ float4 nv4_ld_elem(const u8* x, u64 idx, float4*) {
    return nv4_ld_cs_f4_safe(reinterpret_cast<const float*>(x) + idx);
}

__device__ __forceinline__ float4 nv4_to_f4(uint2 v) {
    return make_float4(
        __uint_as_float(v.x << 16u), __uint_as_float(v.x & 0xFFFF0000u),
        __uint_as_float(v.y << 16u), __uint_as_float(v.y & 0xFFFF0000u));
}

__device__ __forceinline__ float4 nv4_to_f4(float4 v) { return v; }

__device__ __forceinline__ float nv4_f4_amax(float cur, float4 a) {
    return fmaxf(cur, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
}

__device__ __forceinline__ void nv4_row_scale(
    float local_mx, float* sm_wmax, float* row_scales, u32 row,
    u32 tid, u32 warp, u32 lane, float& row_sc, float& inv6s) {
    float row_mx = nv4_block_max8(local_mx, sm_wmax, warp, lane);
    row_sc = (row_mx > 1e-26f) ? (row_mx * (1.0f / (6.0f * 448.0f))) : 0.0f;
    if (tid == 0u) row_scales[row] = row_sc;
    inv6s = (row_sc > 0.0f) ? ((1.0f / 6.0f) / row_sc) : 0.0f;
}

__device__ __forceinline__ void nv4_emit_dyn(
    float4 a, float row_sc, float inv6s, u32* out_u32, u64 c_tiles,
    u32 by0, u32 ns, u32 s, u32 lr, u32 lane) {
    u64 tile = u64(by0) * ns + s;
    nv4_emit_fp4_tile(
        a, row_sc, inv6s, out_u32,
        tile * 2048ull + lr * 16u, c_tiles + tile * 256ull + lr * 2u, lr, lane);
}

template <typename T, u32 N>
__device__ __forceinline__ void nv4_pack_reg(
    const u8* x, u64 row_off, u32 k, float* sm_wmax, float* row_scales,
    u32 row, u32 tid, u32 warp, u32 lane, u32* out_u32, u64 c_tiles, u32 by0, u32 ns, u32 lr) {
    T reg[N];
    float local_mx = 0.0f;
#pragma unroll
    for (u32 i = 0u; i < N; i++) {
        u32 col = (i << 10u) + (tid << 2u);
        T v = {};
        if (col < k) {
            v = nv4_ld_elem(x, row_off + col, static_cast<T*>(nullptr));
            local_mx = nv4_f4_amax(local_mx, nv4_to_f4(v));
        }
        reg[i] = v;
    }
    float row_sc, inv6s;
    nv4_row_scale(local_mx, sm_wmax, row_scales, row, tid, warp, lane, row_sc, inv6s);
#pragma unroll
    for (u32 i = 0u; i < N; i++) {
        u32 s = warp + (i << 3u);
        if (s < ns) {
            nv4_emit_dyn(nv4_to_f4(reg[i]), row_sc, inv6s, out_u32, c_tiles, by0, ns, s, lr, lane);
        }
    }
}

// Dynamic per-row tiled FP4 pack.
extern "C" __global__ __launch_bounds__(NV4_T8) void tessera_nvfp4_pack_dyn(
    const u8* x, u8* out, u32 m, u32 k, u32 bf) {
    extern __shared__ __align__(16) u32 dyn_sm[];
    __shared__ float sm_wmax[8];
    u32 ns = (k + 127u) >> 7u;
    u32 m_blk = ((m + 255u) >> 8u) << 1u;
    u32 row = blockIdx.x;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    if (row >= (m_blk << 7u)) return;

    u32* out_u32 = reinterpret_cast<u32*>(out);
    u64 c_tiles = u64(m_blk) * ns * 2048ull;
    u64 s_tiles = u64(m_blk) * ns * 256ull;
    float* row_scales = reinterpret_cast<float*>(out_u32 + c_tiles + s_tiles);
    u32 by0 = row >> 7u, lr = row & 127u;

    if (row >= m) {
        nv4_zero_fp4_row(out_u32, c_tiles, row_scales, true, by0, lr, ns, row, tid, warp, lane);
        return;
    }

    u64 row_off = u64(row) * k;
    if (bf && k <= 4096u) {
        nv4_pack_reg<uint2, 4>(
            x, row_off, k, sm_wmax, row_scales, row, tid, warp, lane, out_u32, c_tiles, by0, ns, lr);
        return;
    }
    if (!bf && k <= 2048u) {
        nv4_pack_reg<float4, 2>(
            x, row_off, k, sm_wmax, row_scales, row, tid, warp, lane, out_u32, c_tiles, by0, ns, lr);
        return;
    }

    float local_mx = 0.0f;
    bool use_sm = (k <= 8192u);
    uint2* sm_bf = reinterpret_cast<uint2*>(dyn_sm);
    float4* sm_f4 = reinterpret_cast<float4*>(dyn_sm);
    for (u32 col = tid << 2u; col < k; col += 1024u) {
        float4 a;
        if (bf) {
            uint2 v = nv4_ld_cs_u2_safe(x + (row_off + col) * 2ull);
            if (use_sm) sm_bf[col >> 2u] = v;
            a = nv4_to_f4(v);
        } else {
            a = nv4_ld_cs_f4_safe(reinterpret_cast<const float*>(x) + row_off + col);
            if (use_sm) sm_f4[col >> 2u] = a;
        }
        local_mx = nv4_f4_amax(local_mx, a);
    }
    float row_sc, inv6s;
    nv4_row_scale(local_mx, sm_wmax, row_scales, row, tid, warp, lane, row_sc, inv6s);

    for (u32 s = warp; s < ns; s += 8u) {
        u32 col = (s << 7u) + (lane << 2u);
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (col < k) {
            if (bf) {
                uint2 v = use_sm ? sm_bf[col >> 2u] : nv4_ld_cs_u2_safe(x + (row_off + col) * 2ull);
                a = nv4_to_f4(v);
            } else {
                a = use_sm ? sm_f4[col >> 2u] : nv4_ld_cs_f4_safe(reinterpret_cast<const float*>(x) + row_off + col);
            }
        }
        nv4_emit_dyn(a, row_sc, inv6s, out_u32, c_tiles, by0, ns, s, lr, lane);
    }
}
#endif

#endif
#endif
