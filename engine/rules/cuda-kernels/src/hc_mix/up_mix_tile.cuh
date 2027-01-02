// Square up-mix tiles whose warps own all four streams.

#include "hc_mix/up_mix_q8.cuh"

#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

using namespace tessera;

#ifndef HCM_TILE
#define HCM_TILE 64
#endif
#ifndef HCM_FLAGS
#define HCM_FLAGS 0
#endif
#ifndef HCM_UNPACK
#define HCM_UNPACK 0
#endif
#ifndef HCM_HN_AHEAD
#define HCM_HN_AHEAD 1
#endif
#ifndef HCM_HN_FLIGHT
#define HCM_HN_FLIGHT 2
#endif
#ifndef HCM_HN_CACHE
#define HCM_HN_CACHE 0
#endif
#ifndef HCM_RECOMPUTE_HN
#define HCM_RECOMPUTE_HN 0
#endif
#ifndef HCM_GAIN_BF16
#define HCM_GAIN_BF16 1
#endif
#ifndef HCM_TILE_CP
#define HCM_TILE_CP 0
#endif

namespace {

// Tile side, K-values per stage, 16-byte chunks per stage row.
constexpr u32 HUT_N = HCM_TILE, HUT_KS = 2048u / HUT_N, HUT_KC = HUT_KS / 8u;
// Rows and columns of a warp, and its MMA blocks.
constexpr u32 HUT_WR = HUT_N / 4u, HUT_WC = HUT_N / 2u, HUT_NB = HUT_WR / 8u, HUT_AC = HUT_WC / 16u;
// Rows and columns a thread emits.
constexpr u32 HUT_RT = 2u * HUT_NB, HUT_CT = HUT_WC / 8u;
// `hn` rows loaded before the last multiply: 16 words.
constexpr u32 HUT_RA = HCM_HN_AHEAD * 64u / HUT_N;
constexpr bool HUT_DB = (HCM_FLAGS & 1) != 0;
constexpr bool HUT_HB = (HCM_FLAGS & 2) != 0;
constexpr bool HUT_OB = (HCM_FLAGS & 4) != 0;
constexpr u32 HUT_HW = HUT_HB ? HUT_CT / 2u : HUT_CT, HUT_OW = HUT_OB ? HUT_CT / 2u : HUT_CT;
static_assert(HUT_N == 32u || HUT_N == 64u, "the tile side is 32 or 64");

struct alignas(16) hut_stage {
    u32 w[4u * HUT_N][HUT_KS / 2u];
    u32 x[HUT_N][HUT_KS / 2u];
};

// Word of chunk `c` in row `r`, without bank conflicts.
TESSERA_FN u32 hut_word(u32 r, u32 c) {
    return (c ^ ((r / (8u / HUT_KC)) & (HUT_KC - 1u))) << 2u;
}

template <u32 N>
TESSERA_FN void hut_ld(const void* p, u32 (&v)[N]) {
#if HCM_HN_CACHE
    if constexpr (N == 1u) {
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v[0]) : "l"(p));
    } else if constexpr (N == 2u) {
        asm volatile("ld.global.ca.v2.u32 {%0,%1}, [%2];" : "=r"(v[0]), "=r"(v[1]) : "l"(p));
    } else {
        asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "l"(p));
    }
#else
    if constexpr (N == 1u) {
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v[0]) : "l"(p));
    } else if constexpr (N == 2u) {
        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v[0]), "=r"(v[1]) : "l"(p));
    } else {
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "l"(p));
    }
#endif
}

template <u32 N>
TESSERA_FN void hut_st(void* p, const u32 (&v)[N]) {
    if constexpr (N == 1u) {
        asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(p), "r"(v[0]));
    } else if constexpr (N == 2u) {
        asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(v[0]), "r"(v[1]));
    } else {
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(p), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]));
    }
}

// Value `j` of packed words, as FP32.
template <u32 N>
TESSERA_FN float hut_at(const u32 (&v)[N], u32 j) {
    if constexpr (HUT_HB) {
        return __uint_as_float((j & 1u) ? (v[j >> 1u] & 0xFFFF0000u) : (v[j >> 1u] << 16u));
    } else {
        return __uint_as_float(v[j]);
    }
}

TESSERA_FN uint4 hut_ld_cs4(const u8* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// Turns `groups` Q8_0 groups into BF16 rows, coalesced per warp.
TESSERA_FN void hut_unpack(const u8* __restrict__ w_up, void* __restrict__ out_p, u32 groups) {
    __shared__ alignas(16) u32 sm[8][512];
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 g0 = (blockIdx.x * 8u + warp) << 5u;
    bool fast = g0 + 32u <= groups
        && ((reinterpret_cast<u64>(w_up) | reinterpret_cast<u64>(out_p)) & 15ull) == 0ull;
    if (fast) {
        const u8* src = w_up + u64(g0) * 34ull;
        uint4 v0 = hut_ld_cs4(src + (lane << 4u));
        uint4 v1 = hut_ld_cs4(src + ((lane + 32u) << 4u));
        uint4 v2 = lane < 4u ? hut_ld_cs4(src + ((lane + 64u) << 4u)) : make_uint4(0u, 0u, 0u, 0u);
        TESSERA_PDL();
        uint4* sm4 = reinterpret_cast<uint4*>(sm[warp]);
        sm4[lane] = v0;
        sm4[lane + 32u] = v1;
        if (lane < 4u) sm4[lane + 64u] = v2;
        __syncwarp();
        u32 w0 = (lane * 34u) >> 2u;
        bool odd = (lane & 1u) != 0u;
        u32 q[9];
#pragma unroll
        for (u32 i = 0u; i < 9u; i++) q[i] = sm[warp][w0 + i];
        __syncwarp();
        float sc = mma::f16_to_f32(odd ? (q[0] >> 16u) : (q[0] & 0xFFFFu));
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            u32 a = odd ? q[i * 2u + 1u] : __byte_perm(q[i * 2u], q[i * 2u + 1u], 0x5432u);
            u32 b = odd ? q[i * 2u + 2u] : __byte_perm(q[i * 2u + 1u], q[i * 2u + 2u], 0x5432u);
            sm4[lane * 4u + i] = hc_pack_mma8(hc_q8_unpack4(a, sc), hc_q8_unpack4(b, sc));
        }
        __syncwarp();
        uint4* dst = reinterpret_cast<uint4*>(static_cast<u8*>(out_p) + u64(g0) * 64ull);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) dst[i * 32u + lane] = sm4[i * 32u + lane];
        return;
    }
    u32 g = blockIdx.x * blockDim.x + threadIdx.x;
    HcQ8Raw raw = hc_q8_fetch(w_up, 0u, groups, g);
    TESSERA_PDL();
    if (raw.ok) hc_q8_store(static_cast<u32 (*)[32]>(out_p) + (g >> 1u), 0u, g & 1u, raw);
}

// Eight warps. Stored weights load before the dependent-launch wait.
TESSERA_FN void hut_body(
    const void* __restrict__ down_p, const void* __restrict__ w_up, const void* __restrict__ hn_p,
    const void* __restrict__ gain_p, const float* __restrict__ inv_p, void* __restrict__ out_p,
    u32 m, u32 hidden, u32 k, hut_stage (&sm)[2]) {
#if !HCM_RECOMPUTE_HN
    (void)gain_p;
    (void)inv_p;
#endif
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 wm = warp >> 1u, wn = warp & 1u, steps = k / HUT_KS, bx, by;
    matmul::swizzle(hidden / HUT_N, (m + HUT_N - 1u) / HUT_N, blockIdx.x, blockIdx.y, bx, by);
    u32 c0 = bx * HUT_N, r0 = by * HUT_N, lr = tid / HUT_KC, lc = tid % HUT_KC;

    // Neighbour columns sit 8 rows apart in the stage.
    u32 cl = lr % HUT_WC, q = cl % HUT_CT;
    u32 slot = (lr - cl) + ((q >> 1u) << 4u) + ((q & 1u) << 3u) + cl / HUT_CT;
    auto load_w_only = [&](u32 s) {
#pragma unroll
        for (u32 h = 0u; h < 4u; h++) {
            u32 p = h * HUT_N + slot;
            const u16* src = static_cast<const u16*>(w_up) + (u64(h) * hidden + c0 + lr) * k + s * HUT_KS + (lc << 3u);
            matmul::cp16_bf16(&sm[s & 1u].w[p][hut_word(p, lc)], src, true);
        }
    };
    auto load_w = [&](u32 s) {
        load_w_only(s);
        matmul::cp_commit();
    };
    auto load_x_cp = [&](u32 s) {
        bool ok = r0 + lr < m;
        const u16* src = static_cast<const u16*>(down_p) + u64(ok ? (r0 + lr) : 0u) * k + s * HUT_KS + (lc << 3u);
        matmul::cp16_bf16(&sm[s & 1u].x[lr][hut_word(lr, lc)], src, ok);
    };

    float4 x0, x1;
    uint4 xb;
    auto load_x = [&](u32 s) {
        x0 = x1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        xb = make_uint4(0u, 0u, 0u, 0u);
        if (r0 + lr >= m) return;
        u64 o = u64(r0 + lr) * k + s * HUT_KS + (lc << 3u);
        if constexpr (HUT_DB) {
            xb = __ldca(reinterpret_cast<const uint4*>(static_cast<const u16*>(down_p) + o));
        } else {
            const float4* src = reinterpret_cast<const float4*>(static_cast<const float*>(down_p) + o);
            x0 = __ldca(&src[0]);
            x1 = __ldca(&src[1]);
        }
    };
    auto store_x = [&](u32 s) {
        uint4 v = xb;
        if constexpr (!HUT_DB) v = hc_pack_mma8(x0, x1);
        *reinterpret_cast<uint4*>(&sm[s & 1u].x[lr][hut_word(lr, lc)]) = v;
    };

    u32 hv[HUT_RT][4][HUT_HW];
    auto row_of = [&](u32 r) { return r0 + wm * HUT_WR + ((r >> 1u) << 3u) + (t << 1u) + (r & 1u); };
    u32 col = c0 + wn * HUT_WC + g * HUT_CT;
    auto load_hn = [&](u32 r) {
        u32 row = row_of(r);
        if (row >= m) return;
#pragma unroll
        for (u32 h = 0u; h < 4u; h++) {
            u64 o = (u64(row) * 4ull + h) * hidden + col;
            hut_ld<HUT_HW>(static_cast<const u8*>(hn_p) + o * (HUT_HB ? 2u : 4u), hv[r][h]);
        }
    };

#if HCM_RECOMPUTE_HN
    constexpr u32 GW = HCM_GAIN_BF16 ? (HUT_CT / 2u) : HUT_CT;
    u32 gv[4][GW];
    auto load_gain = [&]() {
#pragma unroll
        for (u32 h = 0u; h < 4u; h++) {
            u64 go = u64(h) * hidden + col;
            if constexpr (HCM_GAIN_BF16) {
                const u16* gp = static_cast<const u16*>(gain_p) + go;
                if constexpr (HUT_CT == 4u) {
                    uint2 u = __ldg(reinterpret_cast<const uint2*>(gp));
                    gv[h][0] = u.x;
                    gv[h][1] = u.y;
                } else {
                    gv[h][0] = __ldg(reinterpret_cast<const u32*>(gp));
                }
            } else {
                const float* gp = static_cast<const float*>(gain_p) + go;
                if constexpr (HUT_CT == 4u) {
                    float4 u = __ldg(reinterpret_cast<const float4*>(gp));
                    gv[h][0] = __float_as_uint(u.x);
                    gv[h][1] = __float_as_uint(u.y);
                    gv[h][2] = __float_as_uint(u.z);
                    gv[h][3] = __float_as_uint(u.w);
                } else {
                    float2 u = __ldg(reinterpret_cast<const float2*>(gp));
                    gv[h][0] = __float_as_uint(u.x);
                    gv[h][1] = __float_as_uint(u.y);
                }
            }
        }
    };
#endif

    float acc[4u * HUT_AC][HUT_NB][4] = {};
    auto mma_stage = [&](const hut_stage& st) {
        u32 la_row = lane & 15u, la_half = lane >> 4u, lb_half = (lane >> 3u) & 1u;
        u32 lb_row = wm * HUT_WR + (lane & 7u) + (HUT_NB == 2u ? (lane >> 4u) << 3u : 0u);
#if HCM_TILE_CP
        u32 b[2][HUT_NB][2], f[2][4];
        auto ld_b = [&](u32 ks, u32 sb) {
            hc_ld_rows(b[sb], &st.x[lb_row][hut_word(lb_row, (ks << 1u) | lb_half)]);
        };
        auto ld_a = [&](u32 ks, u32 a, u32 sf) {
            u32 ar = (a / HUT_AC) * HUT_N + wn * HUT_WC + ((a % HUT_AC) << 4u) + la_row;
            mma::ldmatrix_x4(f[sf], &st.w[ar][hut_word(ar, (ks << 1u) | la_half)]);
        };
        ld_b(0u, 0u);
        ld_a(0u, 0u, 0u);
#pragma unroll
        for (u32 ks = 0u; ks < HUT_KS / 16u; ks++) {
            u32 sb = ks & 1u;
            if (ks + 1u < HUT_KS / 16u) ld_b(ks + 1u, sb ^ 1u);
#pragma unroll
            for (u32 a = 0u; a < 4u * HUT_AC; a++) {
                if (a + 1u < 4u * HUT_AC) ld_a(ks, a + 1u, (a + 1u) & 1u);
                else if (ks + 1u < HUT_KS / 16u) ld_a(ks + 1u, 0u, 0u);
#pragma unroll
                for (u32 n = 0u; n < HUT_NB; n++) mma::mma_staged_m16n8k16(acc[a][n], f[a & 1u], b[sb][n]);
            }
        }
#else
#pragma unroll
        for (u32 ks = 0u; ks < HUT_KS / 16u; ks++) {
            u32 b[HUT_NB][2];
            hc_ld_rows(b, &st.x[lb_row][hut_word(lb_row, (ks << 1u) | lb_half)]);
#pragma unroll
            for (u32 a = 0u; a < 4u * HUT_AC; a++) {
                u32 ar = (a / HUT_AC) * HUT_N + wn * HUT_WC + ((a % HUT_AC) << 4u) + la_row, f[4];
                mma::ldmatrix_x4(f, &st.w[ar][hut_word(ar, (ks << 1u) | la_half)]);
#pragma unroll
                for (u32 n = 0u; n < HUT_NB; n++) mma::mma_staged_m16n8k16(acc[a][n], f, b[n]);
            }
        }
#endif
    };

    constexpr bool USE_CP = HCM_TILE_CP != 0 && HUT_DB;
    if (HCM_UNPACK) TESSERA_PDL();
    if constexpr (USE_CP) load_w_only(0u);
    else load_w(0u);
    if (!HCM_UNPACK) TESSERA_PDL();
    if constexpr (USE_CP) {
        load_x_cp(0u);
        matmul::cp_commit();
    } else {
        load_x(0u);
        store_x(0u);
    }
#pragma unroll 1
    for (u32 s = 0u; s < steps; s++) {
        bool more = s + 1u < steps;
        if constexpr (USE_CP) {
            matmul::cp_wait0();
        } else if (more) {
            load_w(s + 1u);
            matmul::cp_wait1();
        } else {
            matmul::cp_wait0();
        }
        prim::block_sync();
        if (more) {
            if constexpr (USE_CP) {
                load_w_only(s + 1u);
                load_x_cp(s + 1u);
                matmul::cp_commit();
            } else {
                load_x(s + 1u);
            }
        } else {
#if HCM_RECOMPUTE_HN
            load_gain();
#endif
#pragma unroll
            for (u32 r = 0u; r < HUT_RA; r++) load_hn(r);
        }
        mma_stage(sm[s & 1u]);
        if constexpr (!USE_CP) {
            if (more) {
                store_x(s + 1u);
                prim::block_sync();
            }
        }
    }

    constexpr u32 READY = HUT_RA > HCM_HN_FLIGHT ? HUT_RA : HCM_HN_FLIGHT;
#pragma unroll
    for (u32 r = HUT_RA; r < READY && r < HUT_RT; r++) load_hn(r);
#pragma unroll
    for (u32 r = 0u; r < HUT_RT; r++) {
        u32 row = row_of(r);
        if (row < m) {
#if HCM_RECOMPUTE_HN
            float4 iv4 = *reinterpret_cast<const float4*>(inv_p + u64(row) * 4ull);
            float ivs[4] = {iv4.x, iv4.y, iv4.z, iv4.w};
#endif
            float v[HUT_CT];
#pragma unroll
            for (u32 j = 0u; j < HUT_CT; j++) v[j] = 0.0f;
#pragma unroll
            for (u32 h = 0u; h < 4u; h++) {
#if HCM_RECOMPUTE_HN
#pragma unroll
                for (u32 j = 0u; j < HUT_CT; j += 2u) {
                    float o0 = hut_at(hv[r][h], j) * ivs[h];
                    float o1 = hut_at(hv[r][h], j + 1u) * ivs[h];
                    float g0 = HCM_GAIN_BF16 ? __uint_as_float(gv[h][j >> 1u] << 16u)
                                             : __uint_as_float(gv[h][j]);
                    float g1 = HCM_GAIN_BF16 ? __uint_as_float(gv[h][j >> 1u] & 0xFFFF0000u)
                                             : __uint_as_float(gv[h][j + 1u]);
                    u32 pk = mma::f32x2_to_bf16x2(fmaf(o0, g0, o0), fmaf(o1, g1, o1));
                    o0 = __uint_as_float(pk << 16u);
                    o1 = __uint_as_float(pk & 0xFFFF0000u);
                    float z0 = acc[h * HUT_AC + (j >> 1u)][r >> 1u][r & 1u];
                    float z1 = acc[h * HUT_AC + (j >> 1u)][r >> 1u][2u + (r & 1u)];
                    v[j] = fmaf(o0, hc_sig(z0), v[j]);
                    v[j + 1u] = fmaf(o1, hc_sig(z1), v[j + 1u]);
                }
#else
#pragma unroll
                for (u32 j = 0u; j < HUT_CT; j++) {
                    float z = acc[h * HUT_AC + (j >> 1u)][r >> 1u][((j & 1u) << 1u) + (r & 1u)];
                    v[j] = fmaf(hut_at(hv[r][h], j), hc_sig(z), v[j]);
                }
#endif
            }
#pragma unroll
            for (u32 j = 0u; j < HUT_CT; j++) v[j] *= 0.25f;
            u32 w[HUT_OW];
#pragma unroll
            for (u32 j = 0u; j < HUT_OW; j++) {
                if constexpr (HUT_OB) w[j] = mma::f32x2_to_bf16x2(v[2u * j], v[2u * j + 1u]);
                else w[j] = __float_as_uint(v[j]);
            }
            hut_st<HUT_OW>(static_cast<u8*>(out_p) + (u64(row) * hidden + col) * (HUT_OB ? 2u : 4u), w);
        }
        u32 next = r + HCM_HN_FLIGHT;
        if (next >= READY && next < HUT_RT) load_hn(next);
    }
}

}  // namespace

#if HCM_RECOMPUTE_HN
extern "C" __global__ __launch_bounds__(HCM_THREADS, HCM_GROUPS) void cuda_hc_up_mix_tile_rn(
    const void* __restrict__ down_p, const void* __restrict__ w_up,
    const void* __restrict__ hyper_p, const void* __restrict__ gain_p,
    const float* __restrict__ inv_p, void* __restrict__ out_p, u32 m, u32 hidden, u32 k,
    u32 flags) {
    static_assert(HCM_THREADS == 256, "cuda_hc_up_mix_tile_rn assumes 256 threads");
    (void)flags;
    __shared__ hut_stage sm[2];
    hut_body(down_p, w_up, hyper_p, gain_p, inv_p, out_p, m, hidden, k, sm);
}
#endif

#endif  // __CUDA_ARCH__ >= 800
