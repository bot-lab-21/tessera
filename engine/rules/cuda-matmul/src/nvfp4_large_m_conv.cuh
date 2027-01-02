// Fused NVFP4 large-M 4-tap conv epilogue and fixup.
#include <tessera/1/core>
#include <tessera/1/mma>

#ifndef TESSERA_NVFP4_LARGE_M_CONV_CUH
#define TESSERA_NVFP4_LARGE_M_CONV_CUH

#ifndef NV4LM_CONV
#define NV4LM_CONV 0
#endif
#ifndef NV4C_W_BF16
#define NV4C_W_BF16 1
#endif
#ifndef NV4C_Y_BF16
#define NV4C_Y_BF16 1
#endif
#ifndef NV4C_RMS_DIM
#define NV4C_RMS_DIM 0
#endif
#ifndef NV4C_FAST_MATH
#define NV4C_FAST_MATH 1
#endif

#if defined(TESSERA_CUDA) && (NV4LM_CONV != 0) && defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
using namespace tessera;

namespace {

TESSERA_FN float4 nv4c_z4() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }

TESSERA_FN float4 nv4c_unpack_bf4(uint2 r) {
    return make_float4(__uint_as_float(r.x << 16u), __uint_as_float(r.x & 0xFFFF0000u),
                       __uint_as_float(r.y << 16u), __uint_as_float(r.y & 0xFFFF0000u));
}

TESSERA_FN uint2 nv4c_pack_bf4(float4 v) {
    return make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
}

TESSERA_FN float4 nv4c_rnd4(float4 v) { return nv4c_unpack_bf4(nv4c_pack_bf4(v)); }

TESSERA_FN float4 nv4c_ld_bf4(const u16* p, u64 off) {
    return nv4c_unpack_bf4(*reinterpret_cast<const uint2*>(p + off));
}

TESSERA_FN float4 nv4c_ld_y4(const u8* p, u64 off) {
#if NV4C_Y_BF16
    return nv4c_ld_bf4(reinterpret_cast<const u16*>(p), off);
#else
    return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(p) + off);
#endif
}

TESSERA_FN void nv4c_st_y4(u8* p, u64 off, float4 v) {
#if NV4C_Y_BF16
    *reinterpret_cast<uint2*>(reinterpret_cast<u16*>(p) + off) = nv4c_pack_bf4(v);
#else
    *reinterpret_cast<float4*>(reinterpret_cast<float*>(p) + off) = v;
#endif
}

TESSERA_FN void nv4c_store_raw_pair(u8* yt, u64 off, u32 pk) {
#if NV4C_Y_BF16
    u16* p = reinterpret_cast<u16*>(yt) + off;
    if ((reinterpret_cast<u64>(p) & 3ull) == 0ull) *reinterpret_cast<u32*>(p) = pk;
    else { p[0] = static_cast<u16>(pk); p[1] = static_cast<u16>(pk >> 16u); }
#else
    float* p = reinterpret_cast<float*>(yt) + off;
    float v0 = __uint_as_float(pk << 16u), v1 = __uint_as_float(pk & 0xFFFF0000u);
    if ((reinterpret_cast<u64>(p) & 7ull) == 0ull) *reinterpret_cast<float2*>(p) = make_float2(v0, v1);
    else { p[0] = v0; p[1] = v1; }
#endif
}

TESSERA_FN float nv4c_rsqrt(float v) {
#if NV4C_FAST_MATH
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v));
    return r;
#else
    return rsqrtf(v);
#endif
}

TESSERA_FN float nv4c_silu(float v) {
#if NV4C_FAST_MATH
    float hv = __fmul_rn(v, 0.5f), t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(hv));
    return fmaf(hv, t, hv);
#else
    return v / (1.0f + expf(-v));
#endif
}

TESSERA_FN void nv4c_tap2_f4(
    float4 w0, float4 w1, u32 pk0, u32 pk1, u32 pk2, u32 pk3, float& s0, float& s1
) {
    float h0_0 = __uint_as_float(pk0 << 16u), h0_1 = __uint_as_float(pk0 & 0xFFFF0000u);
    float h1_0 = __uint_as_float(pk1 << 16u), h1_1 = __uint_as_float(pk1 & 0xFFFF0000u);
    float h2_0 = __uint_as_float(pk2 << 16u), h2_1 = __uint_as_float(pk2 & 0xFFFF0000u);
    float c_0  = __uint_as_float(pk3 << 16u), c_1  = __uint_as_float(pk3 & 0xFFFF0000u);
    s0 = fmaf(c_0, w0.w, fmaf(h2_0, w0.z, fmaf(h1_0, w0.y, h0_0 * w0.x)));
    s1 = fmaf(c_1, w1.w, fmaf(h2_1, w1.z, fmaf(h1_1, w1.y, h0_1 * w1.x)));
}

template <bool W_BF16>
struct Nv4cTap4 {
    uint2 bf[4];
    float4 fp[4];

    TESSERA_FN void load(const u8* w, u64 c_off) {
        if constexpr (W_BF16) {
            const uint4* p = reinterpret_cast<const uint4*>(w + (c_off << 3u));
            uint4 a = __ldg(p), b = __ldg(p + 1u);
            bf[0] = make_uint2(a.x, a.y); bf[1] = make_uint2(a.z, a.w);
            bf[2] = make_uint2(b.x, b.y); bf[3] = make_uint2(b.z, b.w);
        } else {
            const float4* p = reinterpret_cast<const float4*>(w) + c_off;
            float4 r[4] = {__ldg(p), __ldg(p + 1u), __ldg(p + 2u), __ldg(p + 3u)};
            fp[0] = make_float4(r[0].x, r[1].x, r[2].x, r[3].x); fp[1] = make_float4(r[0].y, r[1].y, r[2].y, r[3].y);
            fp[2] = make_float4(r[0].z, r[1].z, r[2].z, r[3].z); fp[3] = make_float4(r[0].w, r[1].w, r[2].w, r[3].w);
        }
    }

    TESSERA_FN float4 sum(float4 h0, float4 h1, float4 h2, float4 cur) const {
        if constexpr (W_BF16) {
            return make_float4(
                prim::dot4_bf16_u2(bf[0].x, bf[0].y, h0.x, h1.x, h2.x, cur.x),
                prim::dot4_bf16_u2(bf[1].x, bf[1].y, h0.y, h1.y, h2.y, cur.y),
                prim::dot4_bf16_u2(bf[2].x, bf[2].y, h0.z, h1.z, h2.z, cur.z),
                prim::dot4_bf16_u2(bf[3].x, bf[3].y, h0.w, h1.w, h2.w, cur.w)
            );
        }
        auto mac = [](float4 a, float4 b, float4 c) {
            return make_float4(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y), fmaf(a.z, b.z, c.z), fmaf(a.w, b.w, c.w));
        };
        return mac(cur, fp[3], mac(h2, fp[2], mac(h1, fp[1], mac(h0, fp[0], nv4c_z4()))));
    }
};

TESSERA_FN float4 nv4c_post4(float4 sum, float eps, float conv_scale, u32 io) {
    if ((io & 8u) != 0u) sum = nv4c_rnd4(sum);
    float4 y = make_float4(nv4c_silu(sum.x), nv4c_silu(sum.y), nv4c_silu(sum.z), nv4c_silu(sum.w));
#if NV4C_RMS_DIM != 0
    if ((io & 16u) != 0u) y = nv4c_rnd4(y);
    float ss = fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w)));
    if constexpr (NV4C_RMS_DIM >= 8) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
    if constexpr (NV4C_RMS_DIM >= 16) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
    if constexpr (NV4C_RMS_DIM >= 32) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 4);
    if constexpr (NV4C_RMS_DIM >= 64) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 8);
    if constexpr (NV4C_RMS_DIM >= 128) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 16);
    float inv = nv4c_rsqrt(ss * (1.0f / float(NV4C_RMS_DIM)) + eps);
    y = make_float4(__fmul_rn(y.x, inv), __fmul_rn(y.y, inv), __fmul_rn(y.z, inv), __fmul_rn(y.w, inv));
    if ((io & 32u) != 0u) y = nv4c_rnd4(y);
    if (conv_scale != 1.0f) {
        y = make_float4(__fmul_rn(y.x, conv_scale), __fmul_rn(y.y, conv_scale),
                        __fmul_rn(y.z, conv_scale), __fmul_rn(y.w, conv_scale));
    }
#else
    (void)eps; (void)conv_scale;
#endif
    return y;
}

TESSERA_FN bool nv4c_span_part(
    const u32* __restrict__ slots, const u32* __restrict__ pos,
    u32 r0, u32 nr, u32 min_nr, u32 seqs, u32 idx, u32 stride
) {
    if (nr < min_nr) return false;
    u32 s0 = __ldg(slots + r0), p0 = __ldg(pos + r0);
    if (s0 >= seqs || 0xFFFFFFFFu - p0 < nr - 1u) return false;
    for (u32 i = idx; i < nr; i += stride) {
        if (__ldg(slots + r0 + i) != s0 || __ldg(pos + r0 + i) != p0 + i) return false;
    }
    return true;
}

TESSERA_FN bool nv4c_cons_all(bool ok, u32 warp, u32 lane, u32* sm_flags) {
    u32 w_ok = __all_sync(0xFFFFFFFFu, ok ? 1 : 0);
    if (lane == 0u) sm_flags[warp] = w_ok;
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    u32 all_ok = 1u;
#pragma unroll
    for (u32 w = 0u; w < 8u; w++) all_ok &= sm_flags[w];
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    return all_ok != 0u;
}

TESSERA_FN bool nv4c_single_span_cons(
    const u32* __restrict__ slots, const u32* __restrict__ pos,
    u32 m, u32 seqs, u32 tid, u32 warp, u32 lane, u32* sm_flags
) {
    bool ok = nv4c_span_part(slots, pos, 0u, m, 3u, seqs, tid, 256u);
    return nv4c_cons_all(ok, warp, lane, sm_flags);
}

TESSERA_FN bool nv4c_single_span_blk(
    const u32* __restrict__ slots, const u32* __restrict__ pos,
    u32 m, u32 seqs, u32 tid
) {
    return __syncthreads_and(nv4c_span_part(slots, pos, 0u, m, 3u, seqs, tid, 256u)) != 0;
}

TESSERA_FN bool nv4c_tile_contig_cons(
    const u32* __restrict__ slots, const u32* __restrict__ pos,
    u32 m, u32 seqs, u32 by, u32 tid, u32 warp, u32 lane, u32* sm_flags
) {
    u32 r0 = by << 8u;
    u32 nr = min(256u, m - r0);
    bool ok = nv4c_span_part(slots, pos, r0, nr, 4u, seqs, tid, 256u);
    return nv4c_cons_all(ok, warp, lane, sm_flags);
}

TESSERA_FN bool nv4c_tile_contig_warp(
    const u32* __restrict__ slots, const u32* __restrict__ pos,
    u32 m, u32 seqs, u32 by, u32 lane
) {
    u32 r0 = by << 8u;
    u32 nr = min(256u, m - r0);
    bool ok = nv4c_span_part(slots, pos, r0, nr, 4u, seqs, lane, 32u);
    return __all_sync(0xFFFFFFFFu, ok ? 1 : 0) != 0;
}

TESSERA_FN void nv4c_epi_raw_fallback(
    const float (&acc)[8][4][4], u8* yt,
    u64 r0, u64 n0, u32 m, u32 n, u32 m_base, u32 n_base,
    float w_head, float static_head, bool dyn_sc, const float* row_scales,
    u32 r, u32 q
) {
#if NV4C_Y_BF16
    if ((reinterpret_cast<u64>(yt) & 15ull) == 0ull) {
        nv4_epi_bf16_shfl<8u, false, 2u>(
            acc, reinterpret_cast<u16*>(yt), r0 + m_base, n0 + n_base,
            m, n, w_head, static_head, dyn_sc, row_scales, r, q
        );
        return;
    }
#endif
#pragma unroll
    for (u32 j = 0u; j < 8u; j++) {
        u64 ra = r0 + m_base + j * 16u + r;
        float h0 = dyn_sc ? (w_head * ((ra < m) ? __ldg(row_scales + ra) : 0.0f)) : static_head;
        float h1 = dyn_sc ? (w_head * ((ra + 8u < m) ? __ldg(row_scales + ra + 8u) : 0.0f)) : static_head;
#pragma unroll
        for (u32 nt_i = 0u; nt_i < 4u; nt_i++) {
            u64 cc = n0 + n_base + nt_i * 8u + q * 2u;
            if (ra < m) {
                nv4c_store_raw_pair(yt, ra * n + cc, prim::to_bf16x2(acc[j][nt_i][0] * h0, acc[j][nt_i][1] * h0));
            }
            if (ra + 8u < m) {
                nv4c_store_raw_pair(yt, (ra + 8u) * n + cc, prim::to_bf16x2(acc[j][nt_i][2] * h1, acc[j][nt_i][3] * h1));
            }
        }
    }
}

TESSERA_FN void nv4c_conv_epilogue(
    const float (&acc)[8][4][4], u32 (&sm_h)[3][64], float2 (&sm_ss)[2][8][8],
    u8* yt, u16* halo_u16, const u8* conv_w, u32 m, u32 n, u64 r0, u64 n0, u32 by, u32 f_cnt,
    float w_head, float static_head, bool dyn_sc, const float* row_scales,
    u32 io, float eps, float conv_scale, u32 warp, u32 lane, u32 r, u32 q
) {
    u32 warp_m = warp >> 2u;
    u32 warp_n = warp & 3u;
    u32 m_base = warp_m * 128u;
    u32 n_base = warp_n * 32u;
    u32 nr = min(256u, m - static_cast<u32>(r0));
    bool full_nr = (nr == 256u);
    u32 h_cnt = min(4u, nr);
    u32 h_start = nr - h_cnt;

#if NV4C_RMS_DIM < 64 && NV4C_W_BF16
    float4 cw_lo[4], cw_hi[4];
#elif NV4C_RMS_DIM >= 64 && NV4C_W_BF16 && NV4C_Y_BF16
    uint4 cw_bf[4];
#endif

    // Hand off rows 125..127 via double-buffered sm_h.
    if (warp_m == 0u && r >= 5u) {
        u64 gr_h = r0 + 120u + r;
        float hh = dyn_sc ? (w_head * ((full_nr || gr_h < m) ? __ldg(row_scales + gr_h) : 0.0f)) : static_head;
#pragma unroll
        for (u32 nt_i = 0u; nt_i < 4u; nt_i++) {
            u32 pk = prim::to_bf16x2(acc[7][nt_i][2] * hh, acc[7][nt_i][3] * hh);
            sm_h[r - 5u][warp_n * 16u + nt_i * 4u + q] = pk;
        }
    }
    asm volatile("bar.sync 1, 256;\n" ::: "memory");

    u32 prev_pk[4] = {};
    if (warp_m == 1u && r >= 5u) {
#pragma unroll
        for (u32 nt_i = 0u; nt_i < 4u; nt_i++) {
            prev_pk[nt_i] = sm_h[r - 5u][warp_n * 16u + nt_i * 4u + q];
        }
    }

#if NV4C_Y_BF16
    bool bf16_aln = (reinterpret_cast<u64>(yt) & 15ull) == 0ull;
#endif
#if NV4C_RMS_DIM == 0
    (void)eps; (void)conv_scale; (void)sm_ss;
#elif NV4C_RMS_DIM < 64
    (void)sm_ss;
#endif

    auto conv_one = [&](float4 w0, float4 w1, u32 cv, u32 pv, float& y_lo, float& y_hi) {
        u32 c_m1 = __shfl_sync(0xFFFFFFFFu, (r == 7u) ? pv : cv, (lane - 4u) & 31u);
        u32 c_m2 = __shfl_sync(0xFFFFFFFFu, (r >= 6u) ? pv : cv, (lane - 8u) & 31u);
        u32 c_m3 = __shfl_sync(0xFFFFFFFFu, (r >= 5u) ? pv : cv, (lane - 12u) & 31u);
        float s0, s1;
        nv4c_tap2_f4(w0, w1, c_m3, c_m2, c_m1, cv, s0, s1);
        if ((io & 8u) != 0u) {
            u32 rpk = prim::to_bf16x2(s0, s1);
            s0 = __uint_as_float(rpk << 16u);
            s1 = __uint_as_float(rpk & 0xFFFF0000u);
        }
        float a = nv4c_silu(s0), b = nv4c_silu(s1);
#if NV4C_RMS_DIM != 0
        if ((io & 16u) != 0u) {
            u32 rpk = prim::to_bf16x2(a, b);
            a = __uint_as_float(rpk << 16u);
            b = __uint_as_float(rpk & 0xFFFF0000u);
        }
#endif
        y_lo = a;
        y_hi = b;
    };

#if NV4C_RMS_DIM != 0
    auto scale_elem = [&](float& ylo, float& yhi, float inv) {
        float a = __fmul_rn(ylo, inv);
        float b = __fmul_rn(yhi, inv);
        if ((io & 32u) != 0u) {
            u32 rpk = prim::to_bf16x2(a, b);
            a = __uint_as_float(rpk << 16u);
            b = __uint_as_float(rpk & 0xFFFF0000u);
        }
        if (conv_scale != 1.0f) {
            a = __fmul_rn(a, conv_scale);
            b = __fmul_rn(b, conv_scale);
        }
        ylo = a;
        yhi = b;
    };
#if NV4C_RMS_DIM < 64
    auto rms_small = [&](float y_lo[4], float y_hi[4]) {
        if constexpr (NV4C_RMS_DIM == 4) {
#pragma unroll
            for (u32 nt_i = 0u; nt_i < 4u; nt_i++) {
                float ss = fmaf(y_lo[nt_i], y_lo[nt_i], y_hi[nt_i] * y_hi[nt_i]);
                ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
                scale_elem(y_lo[nt_i], y_hi[nt_i], nv4c_rsqrt(ss * 0.25f + eps));
            }
        } else if constexpr (NV4C_RMS_DIM == 8) {
#pragma unroll
            for (u32 nt_i = 0u; nt_i < 4u; nt_i++) {
                float ss = fmaf(y_lo[nt_i], y_lo[nt_i], y_hi[nt_i] * y_hi[nt_i]);
                ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
                ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
                scale_elem(y_lo[nt_i], y_hi[nt_i], nv4c_rsqrt(ss * 0.125f + eps));
            }
        } else if constexpr (NV4C_RMS_DIM == 16) {
            float ss0 = fmaf(y_lo[0], y_lo[0], fmaf(y_hi[0], y_hi[0], fmaf(y_lo[1], y_lo[1], y_hi[1] * y_hi[1])));
            ss0 += __shfl_xor_sync(0xFFFFFFFFu, ss0, 1);
            ss0 += __shfl_xor_sync(0xFFFFFFFFu, ss0, 2);
            float inv0 = nv4c_rsqrt(ss0 * 0.0625f + eps);
            scale_elem(y_lo[0], y_hi[0], inv0); scale_elem(y_lo[1], y_hi[1], inv0);
            float ss1 = fmaf(y_lo[2], y_lo[2], fmaf(y_hi[2], y_hi[2], fmaf(y_lo[3], y_lo[3], y_hi[3] * y_hi[3])));
            ss1 += __shfl_xor_sync(0xFFFFFFFFu, ss1, 1); ss1 += __shfl_xor_sync(0xFFFFFFFFu, ss1, 2);
            float inv1 = nv4c_rsqrt(ss1 * 0.0625f + eps);
            scale_elem(y_lo[2], y_hi[2], inv1); scale_elem(y_lo[3], y_hi[3], inv1);
        } else {
            float ss = 0.0f;
#pragma unroll
            for (u32 nt_i = 0u; nt_i < 4u; nt_i++) {
                ss = fmaf(y_lo[nt_i], y_lo[nt_i], fmaf(y_hi[nt_i], y_hi[nt_i], ss));
            }
            ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
            ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
            float inv = nv4c_rsqrt(ss * 0.03125f + eps);
#pragma unroll
            for (u32 nt_i = 0u; nt_i < 4u; nt_i++) scale_elem(y_lo[nt_i], y_hi[nt_i], inv);
        }
    };
#elif !NV4C_W_BF16 || !NV4C_Y_BF16
    auto rms_large_1row = [&](float y_lo[4], float y_hi[4], u32 sbuf) {
        float ss = 0.0f;
#pragma unroll
        for (u32 nt_i = 0u; nt_i < 4u; nt_i++) {
            ss = fmaf(y_lo[nt_i], y_lo[nt_i], fmaf(y_hi[nt_i], y_hi[nt_i], ss));
        }
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
        if (q == 0u) sm_ss[sbuf][warp][r].x = ss;
        if (warp_m == 0u) asm volatile("bar.sync 2, 128;\n" ::: "memory");
        else asm volatile("bar.sync 3, 128;\n" ::: "memory");
        float tot;
        if constexpr (NV4C_RMS_DIM == 64) {
            tot = sm_ss[sbuf][warp][r].x + sm_ss[sbuf][warp ^ 1u][r].x;
        } else {
            u32 hw = warp & ~3u;
            tot = (sm_ss[sbuf][hw][r].x + sm_ss[sbuf][hw + 1u][r].x)
                + (sm_ss[sbuf][hw + 2u][r].x + sm_ss[sbuf][hw + 3u][r].x);
        }
        float inv = nv4c_rsqrt(tot * (1.0f / float(NV4C_RMS_DIM)) + eps);
#pragma unroll
        for (u32 nt_i = 0u; nt_i < 4u; nt_i++) scale_elem(y_lo[nt_i], y_hi[nt_i], inv);
    };
#endif
#endif

    auto emit_row = [&](const float y_lo[4], const float y_hi[4], u64 gr, bool live) {
#if NV4C_Y_BF16
        if (bf16_aln) {
            uint4 out_v = nv4_bf16_shfl_x4(prim::to_bf16x2(y_lo[0], y_hi[0]), prim::to_bf16x2(y_lo[1], y_hi[1]),
                                           prim::to_bf16x2(y_lo[2], y_hi[2]), prim::to_bf16x2(y_lo[3], y_hi[3]), q);
            if (live) {
                u64 cc = n0 + n_base + (u64(q) << 3u);
                nv4_st_cs_u4(reinterpret_cast<uint4*>(reinterpret_cast<u16*>(yt) + gr * n + cc), out_v);
            }
        } else
#endif
        {
            if (live) {
#pragma unroll
                for (u32 nt_i = 0u; nt_i < 4u; nt_i++) {
                    u64 col = n0 + n_base + nt_i * 8u + q * 2u;
                    nv4_store_pair<true>(
                        yt, gr * n + col, y_lo[nt_i], y_hi[nt_i], true, NV4C_Y_BF16 ? 2u : 0u
                    );
                }
            }
        }
    };

    auto store_halo_one = [&](u32 local_r, u32 nt_i, u32 pk) {
        u64 h_off = (u64(by) * 4ull + (local_r - h_start)) * n + n0 + n_base + nt_i * 8u + q * 2u;
        *reinterpret_cast<u32*>(halo_u16 + h_off) = pk;
    };

#pragma unroll
    for (u32 mi = 0u; mi < 8u; mi++) {
        u32 local_r0 = m_base + mi * 16u + r;
        u32 local_r1 = local_r0 + 8u;
        u64 gr0 = r0 + local_r0;
        u64 gr1 = gr0 + 8u;
        float h0 = dyn_sc ? (w_head * ((full_nr || gr0 < m) ? __ldg(row_scales + gr0) : 0.0f)) : static_head;
        float h1 = dyn_sc ? (w_head * ((full_nr || gr1 < m) ? __ldg(row_scales + gr1) : 0.0f)) : static_head;
        bool raw0 = (mi == 0u && warp_m == 0u && r < f_cnt);
        bool halo0 = (!full_nr && local_r0 >= h_start && local_r0 < nr);
        bool halo1 = (((mi == 7u && warp_m == 1u) || !full_nr) && local_r1 >= h_start && local_r1 < nr);
#if NV4C_RMS_DIM >= 64 && NV4C_W_BF16 && NV4C_Y_BF16
        float y0_lo[4], y0_hi[4], y1_lo[4], y1_hi[4];
        float ss0 = 0.0f, ss1 = 0.0f;
#pragma unroll
        for (u32 nt_i = 0u; nt_i < 4u; nt_i++) {
            u64 col = n0 + n_base + nt_i * 8u + q * 2u;
            uint4 qw;
            if (mi <= 1u) {
                qw = __ldg(reinterpret_cast<const uint4*>(conv_w + (col << 3u)));
                if (mi == 1u) cw_bf[nt_i] = qw;
            } else {
                qw = cw_bf[nt_i];
            }
            float4 w0 = nv4c_unpack_bf4(make_uint2(qw.x, qw.y));
            float4 w1 = nv4c_unpack_bf4(make_uint2(qw.z, qw.w));
            u32 c0 = prim::to_bf16x2(acc[mi][nt_i][0] * h0, acc[mi][nt_i][1] * h0);
            u32 c1 = prim::to_bf16x2(acc[mi][nt_i][2] * h1, acc[mi][nt_i][3] * h1);
            if (raw0) nv4c_store_raw_pair(yt, gr0 * n + col, c0);
            if (halo0) store_halo_one(local_r0, nt_i, c0);
            if (halo1) store_halo_one(local_r1, nt_i, c1);
            conv_one(w0, w1, c0, prev_pk[nt_i], y0_lo[nt_i], y0_hi[nt_i]);
            conv_one(w0, w1, c1, c0, y1_lo[nt_i], y1_hi[nt_i]);
            prev_pk[nt_i] = c1;
            ss0 = fmaf(y0_lo[nt_i], y0_lo[nt_i], fmaf(y0_hi[nt_i], y0_hi[nt_i], ss0));
            ss1 = fmaf(y1_lo[nt_i], y1_lo[nt_i], fmaf(y1_hi[nt_i], y1_hi[nt_i], ss1));
        }
        ss0 += __shfl_xor_sync(0xFFFFFFFFu, ss0, 1);
        ss1 += __shfl_xor_sync(0xFFFFFFFFu, ss1, 1);
        ss0 += __shfl_xor_sync(0xFFFFFFFFu, ss0, 2);
        ss1 += __shfl_xor_sync(0xFFFFFFFFu, ss1, 2);
        u32 sbuf = mi & 1u;
        if (q == 0u) sm_ss[sbuf][warp][r] = make_float2(ss0, ss1);
        if (warp_m == 0u) asm volatile("bar.sync 2, 128;\n" ::: "memory");
        else asm volatile("bar.sync 3, 128;\n" ::: "memory");
        float2 tot;
        if constexpr (NV4C_RMS_DIM == 64) {
            float2 a = sm_ss[sbuf][warp][r], b = sm_ss[sbuf][warp ^ 1u][r];
            tot = make_float2(a.x + b.x, a.y + b.y);
        } else {
            u32 hw = warp & ~3u;
            float2 a = sm_ss[sbuf][hw][r], b = sm_ss[sbuf][hw + 1u][r];
            float2 c = sm_ss[sbuf][hw + 2u][r], d = sm_ss[sbuf][hw + 3u][r];
            tot = make_float2((a.x + b.x) + (c.x + d.x), (a.y + b.y) + (c.y + d.y));
        }
        float inv0 = nv4c_rsqrt(tot.x * (1.0f / float(NV4C_RMS_DIM)) + eps);
        float inv1 = nv4c_rsqrt(tot.y * (1.0f / float(NV4C_RMS_DIM)) + eps);
#pragma unroll
        for (u32 nt_i = 0u; nt_i < 4u; nt_i++) {
            scale_elem(y0_lo[nt_i], y0_hi[nt_i], inv0);
            scale_elem(y1_lo[nt_i], y1_hi[nt_i], inv1);
        }
        emit_row(y0_lo, y0_hi, gr0, (mi > 0u || warp_m != 0u || r >= f_cnt) && (full_nr || gr0 < m));
        emit_row(y1_lo, y1_hi, gr1, full_nr || gr1 < m);
#else
        auto load_w = [&](u64 col, u32 nt_i, bool store_cache, bool use_cache, float4& w0, float4& w1) {
#if NV4C_RMS_DIM < 64 && NV4C_W_BF16
            if (use_cache) { w0 = cw_lo[nt_i]; w1 = cw_hi[nt_i]; return; }
#else
            (void)nt_i; (void)store_cache; (void)use_cache;
#endif
#if NV4C_W_BF16
            uint4 qw = __ldg(reinterpret_cast<const uint4*>(conv_w + (col << 3u)));
            w0 = nv4c_unpack_bf4(make_uint2(qw.x, qw.y)); w1 = nv4c_unpack_bf4(make_uint2(qw.z, qw.w));
#else
            const float4* wp = reinterpret_cast<const float4*>(conv_w) + col;
            w0 = __ldg(wp); w1 = __ldg(wp + 1u);
#endif
#if NV4C_RMS_DIM < 64 && NV4C_W_BF16
            if (store_cache) { cw_lo[nt_i] = w0; cw_hi[nt_i] = w1; }
#endif
        };
#pragma unroll
        for (u32 sub = 0u; sub < 2u; sub++) {
            u32 lr_s = local_r0 + sub * 8u;
            u64 gr = gr0 + sub * 8u;
            float h = (sub == 0u) ? h0 : h1;
            bool do_raw = (sub == 0u) && raw0;
            bool do_halo = (sub == 0u) ? halo0 : halo1;
            float y_lo[4], y_hi[4];
#pragma unroll
            for (u32 nt_i = 0u; nt_i < 4u; nt_i++) {
                u64 col = n0 + n_base + nt_i * 8u + q * 2u;
                float4 w0, w1;
                load_w(col, nt_i, (sub == 0u) && (mi == 1u), (sub == 0u) ? (mi > 1u) : (mi > 0u), w0, w1);
                u32 c = prim::to_bf16x2(acc[mi][nt_i][sub * 2u] * h, acc[mi][nt_i][sub * 2u + 1u] * h);
                if (do_raw) nv4c_store_raw_pair(yt, gr * n + col, c);
                if (do_halo) store_halo_one(lr_s, nt_i, c);
                conv_one(w0, w1, c, prev_pk[nt_i], y_lo[nt_i], y_hi[nt_i]);
                prev_pk[nt_i] = c;
            }
#if NV4C_RMS_DIM >= 64
            rms_large_1row(y_lo, y_hi, sub);
#elif NV4C_RMS_DIM != 0
            rms_small(y_lo, y_hi);
#endif
            bool live = (sub == 0u)
                ? ((mi > 0u || warp_m != 0u || r >= f_cnt) && (full_nr || gr < m))
                : (full_nr || gr < m);
            emit_row(y_lo, y_hi, gr, live);
        }
#endif
    }
}
constexpr u32 NV4C_KZ = ~0u;
constexpr u32 NV4C_KS2 = ~1u;
constexpr u32 NV4C_KS1 = ~2u;
constexpr u32 NV4C_KS0 = ~3u;
constexpr u32 NV4C_MAX_CONTIG_BITS = 4096u;
constexpr u32 NV4C_MAX_ACT_SEQS = 1024u;

struct alignas(128) Nv4cFixupSmem {
    u32 contig[NV4C_MAX_CONTIG_BITS / 32u];
    u32 act_mask[NV4C_MAX_ACT_SEQS / 32u];
    u32 act_seqs[NV4C_MAX_ACT_SEQS];
    u32 n_act;
    u32 dup_pad[3];
    float4 dup_y[32];
};
static_assert(sizeof(Nv4cFixupSmem) <= 90752u, "Nv4cFixupSmem exceeds SMEM_STD");

TESSERA_FN void nv4c_ld_state3(
    const float* src, u64 stb, u32 n, float4& v0, float4& v1, float4& v2
) {
    v0 = *reinterpret_cast<const float4*>(src + stb);
    v1 = *reinterpret_cast<const float4*>(src + stb + n);
    v2 = *reinterpret_cast<const float4*>(src + stb + 2ull * n);
}

TESSERA_FN void nv4c_st_state3(
    float* dst, u64 stb, u32 n, float4 v0, float4 v1, float4 v2
) {
    *reinterpret_cast<float4*>(dst + stb) = v0;
    *reinterpret_cast<float4*>(dst + stb + n) = v1;
    *reinterpret_cast<float4*>(dst + stb + 2ull * n) = v2;
}

template <u32 NEED>
TESSERA_FN bool nv4c_scan_back(
    const u32* __restrict__ slp, const u32* __restrict__ psp,
    u32 limit, u32 s, u32 init_r, u32 init_p, u32 lane,
    u32& k0, u32& k1, u32& k2, u32& k3
) {
    k0 = NV4C_KZ; k1 = NV4C_KZ; k2 = NV4C_KZ; k3 = NV4C_KZ;
    u32 got = 0u, cand = init_r, cpos = init_p;
    bool have = (NEED == 4u), fresh = false;
    auto emit = [&](u32 v) {
        u32 slot = NEED - 1u - got;
        if (slot == 0u) k0 = v;
        else if (slot == 1u) k1 = v;
        else if (slot == 2u) k2 = v;
        else k3 = v;
        got++;
    };
    auto push = [&](u32 row, u32 p) -> bool {
        if (!have) { have = true; cand = row; cpos = p; return false; }
        if (p == cpos) { cand = row; return false; }
        emit(cand);
        if (cpos == 0u || got == NEED) { fresh = true; have = false; return true; }
        cand = row; cpos = p;
        return false;
    };
    for (u32 rem = limit; rem > 0u && !fresh;) {
        u32 chunk = (rem >= 32u) ? 32u : rem;
        u32 b = rem - chunk;
        rem = b;
        u32 idx = b + lane;
        bool hs = (lane < chunk) && (__ldg(slp + idx) == s);
        u32 sm = __ballot_sync(0xFFFFFFFFu, hs ? 1 : 0);
        if (sm == 0u) continue;
        u32 pl = hs ? __ldg(psp + idx) : 0u;
        while (sm != 0u) {
            u32 bit = 31u - u32(__clz(int(sm)));
            sm &= ~(1u << bit);
            u32 pb = __shfl_sync(0xFFFFFFFFu, pl, int(bit));
            if (push(b + bit, pb)) break;
        }
    }
    if (!have && got == 0u) return false;
    if (!fresh && have) {
        emit(cand);
        fresh = (cpos == 0u || got == NEED);
    }
    if (!fresh) {
        if (got < NEED) k0 = NV4C_KS2 - (NEED - 1u - got);
        if (1u + got < NEED) k1 = NV4C_KS2 - (NEED - 2u - got);
        if constexpr (NEED > 3u) {
            if (2u + got < NEED) k2 = NV4C_KS2 - (NEED - 3u - got);
        }
    }
    return true;
}

TESSERA_FN float4 nv4c_load_halo_row(const u16* halo, u32 r, u32 m, u32 n, u32 c) {
    u32 rb = r >> 8u;
    u32 rb_r0 = rb << 8u;
    u32 rb_nr = min(256u, m - rb_r0);
    u32 h_cnt = min(4u, rb_nr);
    u32 idx = r - (rb_r0 + rb_nr - h_cnt);
    return nv4c_ld_bf4(halo, (u64(rb) * 4ull + idx) * n + c);
}

TESSERA_FN bool nv4c_is_contig(
    u32 by, const u32* sm_contig,
    const u32* slots, const u32* pos, u32 m, u32 seqs, u32 lane
) {
    if (by < NV4C_MAX_CONTIG_BITS) {
        return ((sm_contig[by >> 5u] >> (by & 31u)) & 1u) != 0u;
    }
    return nv4c_tile_contig_warp(slots, pos, m, seqs, by, lane);
}

TESSERA_FN float4 nv4c_load_tag(
    u32 tag, const u8* out, const u16* halo, const float* state,
    u64 stb, u32 m, u32 n, u32 c,
    const u32* sm_contig, const u32* slots, const u32* pos, u32 seqs, u32 lane
) {
    if (tag == NV4C_KZ) return nv4c_z4();
    if (tag == NV4C_KS0) return *reinterpret_cast<const float4*>(state + stb);
    if (tag == NV4C_KS1) return *reinterpret_cast<const float4*>(state + stb + n);
    if (tag == NV4C_KS2) return *reinterpret_cast<const float4*>(state + stb + 2ull * n);
    u32 rb = tag >> 8u;
    if (nv4c_is_contig(rb, sm_contig, slots, pos, m, seqs, lane)) {
        u32 rb_r0 = rb << 8u;
        u32 rb_nr = min(256u, m - rb_r0);
        u32 h_start = rb_r0 + rb_nr - 4u;
        if (tag >= h_start) {
            return nv4c_ld_bf4(halo, (u64(rb) * 4ull + (tag - h_start)) * n + c);
        }
    }
    return nv4c_ld_y4(out, u64(tag) * n + c);
}

TESSERA_FN float4 nv4c_eval_row(
    const Nv4cTap4<NV4C_W_BF16 != 0>& t4,
    const u8* out, const u16* halo, const float* state,
    const u32* sm_contig, const u32* slots, const u32* pos,
    u32 r, u32 s, u32 p, u32 m, u32 n, u32 seqs, u32 c,
    u32 io, float eps, float conv_scale, u32 lane
) {
    if (s >= seqs) {
        float4 cur = nv4c_ld_y4(out, u64(r) * n + c);
        return nv4c_post4(t4.sum(nv4c_z4(), nv4c_z4(), nv4c_z4(), cur), eps, conv_scale, io);
    }
    u32 k0, k1, k2, k3;
    nv4c_scan_back<4u>(slots, pos, r, s, r, p, lane, k0, k1, k2, k3);
    u64 stb = (u64(s) * 3ull) * n + c;
    float4 h0 = nv4c_load_tag(k0, out, halo, state, stb, m, n, c, sm_contig, slots, pos, seqs, lane);
    float4 h1 = nv4c_load_tag(k1, out, halo, state, stb, m, n, c, sm_contig, slots, pos, seqs, lane);
    float4 h2 = nv4c_load_tag(k2, out, halo, state, stb, m, n, c, sm_contig, slots, pos, seqs, lane);
    float4 eff = nv4c_load_tag(k3, out, halo, state, stb, m, n, c, sm_contig, slots, pos, seqs, lane);
    return nv4c_post4(t4.sum(h0, h1, h2, eff), eps, conv_scale, io);
}

TESSERA_FN void nv4c_fixup_body(
    const u8* conv_w, const u32* slots, const u32* pos,
    float* state, u8* out, float* halo_f, u8* raw_smem,
    u32 m, u32 n, u32 seqs, u32 io, float eps, float conv_scale
) {
    u32 ob = blockIdx.x, nblk = n >> 7u;
    if (m == 0u || n == 0u || ob >= nblk) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 c = (ob << 7u) + (lane << 2u);
    bool single = nv4c_single_span_blk(slots, pos, m, seqs, tid);
    Nv4cTap4<NV4C_W_BF16 != 0> t4{};
    t4.load(conv_w, u64(c));
    u32 mb = (m + 255u) >> 8u;
    const u16* halo = reinterpret_cast<const u16*>(halo_f);

    if (single) {
        u32 s0 = __ldg(slots), p0 = __ldg(pos);
        u64 stb = (u64(s0) * 3ull) * n + c;
        for (u32 rblk = warp; rblk < mb; rblk += 8u) {
            u32 r0 = rblk << 8u;
            u32 f_cnt = min(3u, m - r0);
            float4 h0, h1, h2;
            if (rblk == 0u) {
                if (p0 == 0u) {
                    h0 = nv4c_z4(); h1 = nv4c_z4(); h2 = nv4c_z4();
                } else {
                    nv4c_ld_state3(state, stb, n, h0, h1, h2);
                }
            } else {
                u64 hb = (u64(rblk - 1u) * 4ull + 1ull) * n + c;
                h0 = nv4c_ld_bf4(halo, hb);
                h1 = nv4c_ld_bf4(halo, hb + n);
                h2 = nv4c_ld_bf4(halo, hb + 2ull * n);
            }
            float4 raw0 = nv4c_ld_y4(out, u64(r0) * n + c);
            float4 raw1 = (f_cnt > 1u) ? nv4c_ld_y4(out, u64(r0 + 1u) * n + c) : nv4c_z4();
            float4 raw2 = (f_cnt > 2u) ? nv4c_ld_y4(out, u64(r0 + 2u) * n + c) : nv4c_z4();
            nv4c_st_y4(out, u64(r0) * n + c, nv4c_post4(t4.sum(h0, h1, h2, raw0), eps, conv_scale, io));
            if (f_cnt > 1u) {
                nv4c_st_y4(out, u64(r0 + 1u) * n + c, nv4c_post4(t4.sum(h1, h2, raw0, raw1), eps, conv_scale, io));
            }
            if (f_cnt > 2u) {
                nv4c_st_y4(out, u64(r0 + 2u) * n + c, nv4c_post4(t4.sum(h2, raw0, raw1, raw2), eps, conv_scale, io));
            }
        }
        prim::block_sync();
        if (warp == 0u) {
            nv4c_st_state3(
                state, stb, n,
                nv4c_load_halo_row(halo, m - 3u, m, n, c),
                nv4c_load_halo_row(halo, m - 2u, m, n, c),
                nv4c_load_halo_row(halo, m - 1u, m, n, c)
            );
        }
        return;
    }

    Nv4cFixupSmem& sm = *reinterpret_cast<Nv4cFixupSmem*>(raw_smem);
    if (tid < NV4C_MAX_CONTIG_BITS / 32u) sm.contig[tid] = 0u;
    if (tid < NV4C_MAX_ACT_SEQS / 32u) sm.act_mask[tid] = 0u;
    prim::block_sync();

    u32 mb_cap = min(mb, NV4C_MAX_CONTIG_BITS);
    for (u32 by = warp; by < mb_cap; by += 8u) {
        if (nv4c_tile_contig_warp(slots, pos, m, seqs, by, lane) && lane == 0u) {
            atomicOr(&sm.contig[by >> 5u], 1u << (by & 31u));
        }
    }
    bool compact_seqs = (seqs <= NV4C_MAX_ACT_SEQS);
    if (compact_seqs) {
        for (u32 i = tid; i < m; i += 256u) {
            u32 s = __ldg(slots + i);
            if (s < seqs) atomicOr(&sm.act_mask[s >> 5u], 1u << (s & 31u));
        }
    }
    prim::block_sync();

    if (compact_seqs && tid == 0u) {
        u32 cnt = 0u;
        u32 nw = (seqs + 31u) >> 5u;
        for (u32 w = 0u; w < nw; w++) {
            u32 mask = sm.act_mask[w];
            while (mask != 0u) {
                u32 bit = u32(__ffs(int(mask)) - 1);
                mask &= mask - 1u;
                sm.act_seqs[cnt++] = (w << 5u) + bit;
            }
        }
        sm.n_act = cnt;
    }
    prim::block_sync();

    // Snapshot final states before modifying `out`.
    float* new_state = halo_f + u64(mb) * 2ull * n;
    u32 n_iter = compact_seqs ? sm.n_act : seqs;
    for (u32 idx = warp; idx < n_iter; idx += 8u) {
        u32 s = compact_seqs ? sm.act_seqs[idx] : idx;
        u64 stb = (u64(s) * 3ull) * n + c;
        u32 k0, k1, k2, k3;
        if (nv4c_scan_back<3u>(slots, pos, m, s, 0u, 0u, lane, k0, k1, k2, k3)) {
            float4 v0 = nv4c_load_tag(k0, out, halo, state, stb, m, n, c, sm.contig, slots, pos, seqs, lane);
            float4 v1 = nv4c_load_tag(k1, out, halo, state, stb, m, n, c, sm.contig, slots, pos, seqs, lane);
            float4 v2 = nv4c_load_tag(k2, out, halo, state, stb, m, n, c, sm.contig, slots, pos, seqs, lane);
            nv4c_st_state3(new_state, stb, n, v0, v1, v2);
        } else if (!compact_seqs) {
            float4 v0, v1, v2;
            nv4c_ld_state3(state, stb, n, v0, v1, v2);
            nv4c_st_state3(new_state, stb, n, v0, v1, v2);
        }
    }
    prim::block_sync();

    // Fix contiguous tile boundary rows in parallel.
    for (u32 by = warp; by < mb; by += 8u) {
        if (!nv4c_is_contig(by, sm.contig, slots, pos, m, seqs, lane)) continue;
        u32 r0 = by << 8u;
        u32 s0 = __ldg(slots + r0), p0 = __ldg(pos + r0);
        bool first_clean = (r0 == 0u) || (__ldg(slots + r0 - 1u) == s0 && __ldg(pos + r0 - 1u) != p0);
        u32 f_cnt = first_clean ? 3u : 4u;
        u64 stb = (u64(s0) * 3ull) * n + c;

        float4 raw0 = nv4c_ld_y4(out, u64(r0) * n + c);
        float4 raw1 = nv4c_ld_y4(out, u64(r0 + 1u) * n + c);
        float4 raw2 = nv4c_ld_y4(out, u64(r0 + 2u) * n + c);
        float4 raw3 = (f_cnt > 3u) ? nv4c_ld_y4(out, u64(r0 + 3u) * n + c) : nv4c_z4();

        float4 h0, h1, h2, eff;
        bool prev_contig = (by > 0u)
            && nv4c_is_contig(by - 1u, sm.contig, slots, pos, m, seqs, lane);
        if (prev_contig && first_clean && p0 > 0u && __ldg(pos + r0 - 1u) + 1u == p0) {
            u64 hb = (u64(by - 1u) * 4ull + 1ull) * n + c;
            h0 = nv4c_ld_bf4(halo, hb);
            h1 = nv4c_ld_bf4(halo, hb + n);
            h2 = nv4c_ld_bf4(halo, hb + 2ull * n);
            eff = raw0;
        } else if (first_clean && p0 == 0u) {
            h0 = nv4c_z4(); h1 = nv4c_z4(); h2 = nv4c_z4(); eff = raw0;
        } else {
            u32 k0, k1, k2, k3;
            nv4c_scan_back<4u>(slots, pos, r0, s0, r0, p0, lane, k0, k1, k2, k3);
            h0 = nv4c_load_tag(k0, out, halo, state, stb, m, n, c, sm.contig, slots, pos, seqs, lane);
            h1 = nv4c_load_tag(k1, out, halo, state, stb, m, n, c, sm.contig, slots, pos, seqs, lane);
            h2 = nv4c_load_tag(k2, out, halo, state, stb, m, n, c, sm.contig, slots, pos, seqs, lane);
            eff = (k3 == r0) ? raw0
                : nv4c_load_tag(k3, out, halo, state, stb, m, n, c, sm.contig, slots, pos, seqs, lane);
        }
        nv4c_st_y4(out, u64(r0) * n + c, nv4c_post4(t4.sum(h0, h1, h2, eff), eps, conv_scale, io));
        nv4c_st_y4(out, u64(r0 + 1u) * n + c, nv4c_post4(t4.sum(h1, h2, eff, raw1), eps, conv_scale, io));
        nv4c_st_y4(out, u64(r0 + 2u) * n + c, nv4c_post4(t4.sum(h2, eff, raw1, raw2), eps, conv_scale, io));
        if (f_cnt > 3u) {
            nv4c_st_y4(out, u64(r0 + 3u) * n + c, nv4c_post4(t4.sum(eff, raw1, raw2, raw3), eps, conv_scale, io));
        }
    }
    prim::block_sync();

    // Fix non-contiguous tiles in reverse with all warps.
    for (u32 rev = 0u; rev < mb; rev++) {
        u32 by = mb - 1u - rev;
        if (nv4c_is_contig(by, sm.contig, slots, pos, m, seqs, lane)) continue;
        u32 r0 = by << 8u;
        u32 nr = min(256u, m - r0);
        u32 s0 = __ldg(slots + r0), p0 = __ldg(pos + r0);
        bool dup_ok = (s0 < seqs) && (nr > 1u);
        if (dup_ok && tid < nr) {
            dup_ok = (__ldg(slots + r0 + tid) == s0) && (__ldg(pos + r0 + tid) == p0);
        }
        if (__syncthreads_and(dup_ok) != 0) {
            if (warp == 0u) {
                sm.dup_y[lane] = nv4c_eval_row(
                    t4, out, halo, state, sm.contig, slots, pos,
                    r0, s0, p0, m, n, seqs, c, io, eps, conv_scale, lane
                );
            }
            prim::block_sync();
            float4 yv = sm.dup_y[lane];
            for (u32 rt = warp; rt < nr; rt += 8u) {
                nv4c_st_y4(out, u64(r0 + rt) * n + c, yv);
            }
            prim::block_sync();
            continue;
        }
        u32 groups = (nr + 7u) >> 3u;
        for (u32 g = groups; g > 0u; g--) {
            u32 base = (g - 1u) << 3u;
            u32 rt = base + warp;
            float4 yv = nv4c_z4();
            bool active = (rt < nr);
            if (active) {
                u32 r = r0 + rt;
                yv = nv4c_eval_row(
                    t4, out, halo, state, sm.contig, slots, pos,
                    r, __ldg(slots + r), __ldg(pos + r), m, n, seqs, c, io, eps, conv_scale, lane
                );
            }
            prim::block_sync();
            if (active) {
                nv4c_st_y4(out, u64(r0 + rt) * n + c, yv);
            }
            prim::block_sync();
        }
    }

    // Commit saved final states.
    for (u32 idx = warp; idx < n_iter; idx += 8u) {
        u32 s = compact_seqs ? sm.act_seqs[idx] : idx;
        u64 stb = (u64(s) * 3ull) * n + c;
        float4 v0, v1, v2;
        nv4c_ld_state3(new_state, stb, n, v0, v1, v2);
        nv4c_st_state3(state, stb, n, v0, v1, v2);
    }
}

}  // namespace

#endif
#endif
