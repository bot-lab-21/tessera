// CUDA decode and Tensor-Core matmul for int8 group weights.

#include "prefill_util.cuh"
#include "int8_g_a8.cuh"

#ifndef I8G_G
#define I8G_G 64u
#endif

#ifndef I8G_WARPS
#define I8G_WARPS 4u
#endif

#ifndef I8G_RN
#define I8G_RN 4u
#endif

#ifndef I8G_SW
#define I8G_SW 8u
#endif

#ifndef I8G_MM_THREADS
#define I8G_MM_THREADS 256
#endif

#ifndef I8G_MM_BLK
#define I8G_MM_BLK 1
#endif

#ifndef I8G_FAST_PIPE
#define I8G_FAST_PIPE 1u
#endif

#ifndef I8G_MV_STREAM
#define I8G_MV_STREAM 0u
#endif

#ifndef I8G_SM_WARPS
#define I8G_SM_WARPS 4u
#endif

#ifndef I8G_SM_BLK
#define I8G_SM_BLK 1
#endif

#ifndef I8G_SM_CS
#define I8G_SM_CS 0u
#endif

#ifndef I8G_SM128
#define I8G_SM128 0
#endif

#ifndef I8G_TAIL
#define I8G_TAIL 0
#endif

#ifndef I8G_A8
#define I8G_A8 0
#endif

#if defined(TESSERA_CUDA)

namespace {

constexpr u32 BLK = I8G_G + 2u;

TESSERA_FN float i8g_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

// Scales apply to group sums, so weights stay exact.
TESSERA_FN float i8g_scale(const u8* p) {
    return mma::f16_to_f32(*reinterpret_cast<const u16*>(p));
}

// Four codes at a 2-byte aligned `p`, unpacked to f32.
TESSERA_FN float4 i8g_load4(const u8* p) {
    u32 lo = *reinterpret_cast<const u16*>(p), hi = *reinterpret_cast<const u16*>(p + 2u);
    return make_float4(static_cast<float>(static_cast<signed char>(lo & 0xFFu)),
                       static_cast<float>(static_cast<signed char>(lo >> 8u)),
                       static_cast<float>(static_cast<signed char>(hi & 0xFFu)),
                       static_cast<float>(static_cast<signed char>(hi >> 8u)));
}

// Four codes at a 2-byte aligned `p`, dotted with `x`.
TESSERA_FN float i8g_dot4(const u8* p, float4 x) {
    u32 lo = *reinterpret_cast<const u16*>(p), hi = *reinterpret_cast<const u16*>(p + 2u);
    float d = static_cast<float>(static_cast<signed char>(lo & 0xFFu)) * x.x;
    d = fmaf(static_cast<float>(static_cast<signed char>(lo >> 8u)), x.y, d);
    d = fmaf(static_cast<float>(static_cast<signed char>(hi & 0xFFu)), x.z, d);
    return fmaf(static_cast<float>(static_cast<signed char>(hi >> 8u)), x.w, d);
}

// Loads 16 bytes from any 2-byte aligned address.
TESSERA_FN uint4 i8g_load_u4(const u8* p) {
    u64 a = reinterpret_cast<u64>(p);
    if ((a & 15ull) == 0ull) return __ldg(reinterpret_cast<const uint4*>(p));
    if ((a & 7ull) == 0ull) {
        const uint2* d = reinterpret_cast<const uint2*>(p);
        uint2 lo = __ldg(d), hi = __ldg(d + 1u);
        return make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
    if ((a & 3ull) == 0ull) {
        const u32* q = reinterpret_cast<const u32*>(p);
        return make_uint4(__ldg(q), __ldg(q + 1u), __ldg(q + 2u), __ldg(q + 3u));
    }
    const u16* h = reinterpret_cast<const u16*>(p);
    u32 h0 = __ldg(h), h1 = __ldg(h + 1u), h2 = __ldg(h + 2u), h3 = __ldg(h + 3u);
    u32 h4 = __ldg(h + 4u), h5 = __ldg(h + 5u), h6 = __ldg(h + 6u), h7 = __ldg(h + 7u);
    return make_uint4(h0 | (h1 << 16u), h2 | (h3 << 16u), h4 | (h5 << 16u), h6 | (h7 << 16u));
}

// Decode: one warp reads RN rows, eight blocks a step.
template <u32 MT, u32 RN, bool SPLIT>
TESSERA_FN void i8g_mv(const mma::x_t* x, const u8* w, mma::y_t* y, u32 m, u32 n, u32 k, u32 ks,
                       float* part, u32* cnt) {
    constexpr u32 CHB = 8u * BLK, CHV = CHB / 16u, TOT = RN * CHV, PER = (TOT + 31u) / 32u;
    constexpr u32 SPAN = I8G_G / 4u;
    __shared__ __align__(16) u8 sm[I8G_WARPS][RN * CHB];
    I8G_EARLY_WAIT();
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 nblk = (n + I8G_WARPS * RN - 1u) / (I8G_WARPS * RN);
    u32 bx = SPLIT ? (blockIdx.x % nblk) : blockIdx.x;
    u32 sp = SPLIT ? (blockIdx.x / nblk) : 0u;
    u32 r0 = (bx * I8G_WARPS + warp) * RN;
    if (!SPLIT && r0 >= n) return;
    u32 ng = k / I8G_G;
    u64 row_bytes = u64(ng) * BLK;
    u32 chunks = ng >> 3u;
    u32 ch0 = SPLIT ? (chunks * sp) / ks : 0u;
    u32 ch1 = SPLIT ? (chunks * (sp + 1u)) / ks : chunks;
#if I8G_TAIL
    u32 rem = ng & 7u;
    bool aligned = ((reinterpret_cast<u64>(w) | row_bytes) & 15ull) == 0ull;
#endif
    u8* buf = sm[warp];
    uint4 cur[PER];
    auto fetch = [&](u32 ch) {
#pragma unroll
        for (u32 i = 0u; i < PER; i++) {
            u32 idx = lane + 32u * i;
            if (idx >= TOT) continue;
            u32 row = min(r0 + idx / CHV, n - 1u);
            const u8* src = w + u64(row) * row_bytes + u64(ch) * CHB + (idx % CHV) * 16u;
#if I8G_TAIL
            cur[i] = aligned ? __ldg(reinterpret_cast<const uint4*>(src)) : i8g_load_u4(src);
#elif I8G_MV_STREAM
            cur[i] = lu_ld_cs4(src);
#else
            cur[i] = __ldg(reinterpret_cast<const uint4*>(src));
#endif
        }
    };
    float acc[MT][RN] = {};
    u32 blk = lane >> 2u, q = lane & 3u;
    auto mv_accum = [&](u64 base) {
        float part_g[MT][RN] = {};
#if I8G_FAST_PIPE && !defined(X_BF16)
        constexpr bool HOIST_W = (MT >= 2u && (MT <= 4u || I8G_G == 32u));
#elif I8G_FAST_PIPE
        constexpr bool HOIST_W = (MT >= 2u && MT <= 4u);
#else
        constexpr bool HOIST_W = false;
#endif
        if constexpr (HOIST_W) {
#pragma unroll
            for (u32 e = 0u; e < SPAN; e += 4u) {
                float4 xv[MT];
#pragma unroll
                for (u32 mi = 0u; mi < MT; mi++) {
                    xv[mi] = mi < m ? mma::load_x4(x + u64(mi) * k + base + e)
                                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
                u32 woff = blk * BLK + 2u + q * SPAN + e;
#pragma unroll
                for (u32 r = 0u; r < RN; r++) {
                    float4 wv = i8g_load4(buf + r * CHB + woff);
#pragma unroll
                    for (u32 mi = 0u; mi < MT; mi++) {
                        float p = fmaf(wv.x, xv[mi].x, part_g[mi][r]);
                        p = fmaf(wv.y, xv[mi].y, p);
                        p = fmaf(wv.z, xv[mi].z, p);
                        part_g[mi][r] = fmaf(wv.w, xv[mi].w, p);
                    }
                }
            }
        } else {
#pragma unroll
            for (u32 e = 0u; e < SPAN; e += 4u) {
#pragma unroll
                for (u32 mi = 0u; mi < MT; mi++) {
                    float4 xv = mi < m ? mma::load_x4(x + u64(mi) * k + base + e)
                                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                    for (u32 r = 0u; r < RN; r++) {
                        part_g[mi][r] +=
                            i8g_dot4(buf + r * CHB + blk * BLK + 2u + q * SPAN + e, xv);
                    }
                }
            }
        }
#pragma unroll
        for (u32 r = 0u; r < RN; r++) {
            float sc = i8g_scale(buf + r * CHB + blk * BLK);
#pragma unroll
            for (u32 mi = 0u; mi < MT; mi++) acc[mi][r] = fmaf(sc, part_g[mi][r], acc[mi][r]);
        }
    };
    if (r0 < n) {
        if (ch0 < ch1) fetch(ch0);
        I8G_LATE_WAIT();
        for (u32 ch = ch0; ch < ch1; ch++) {
            __syncwarp();
#pragma unroll
            for (u32 i = 0u; i < PER; i++) {
                u32 idx = lane + 32u * i;
                if (idx < TOT) *reinterpret_cast<uint4*>(buf + idx * 16u) = cur[i];
            }
            __syncwarp();
            if (ch + 1u < ch1) fetch(ch + 1u);
            mv_accum(u64(ch) * 8u * I8G_G + blk * I8G_G + q * SPAN);
        }
#if I8G_TAIL
        if (rem > 0u && (!SPLIT || sp + 1u == ks)) {
            u32 rem_h = (rem * BLK) >> 1u, tot_h = RN * rem_h;
            __syncwarp();
            for (u32 idx = lane; idx < tot_h; idx += 32u) {
                u32 ri = idx / rem_h, hi = idx % rem_h, row = min(r0 + ri, n - 1u);
                const u8* src = w + u64(row) * row_bytes + u64(chunks) * CHB + hi * 2u;
                *reinterpret_cast<u16*>(buf + ri * CHB + hi * 2u) =
                    __ldg(reinterpret_cast<const u16*>(src));
            }
            __syncwarp();
            if (blk < rem) mv_accum(u64(chunks) * 8u * I8G_G + blk * I8G_G + q * SPAN);
        }
#endif
    }
    if constexpr (!SPLIT) {
#pragma unroll
        for (u32 r = 0u; r < RN; r++) {
#pragma unroll
            for (u32 mi = 0u; mi < MT; mi++) {
                float v = i8g_warp_sum(acc[mi][r]);
                if (lane == 0u && mi < m && r0 + r < n) {
                    mma::store_y(y, u64(mi) * n + r0 + r, v);
                }
            }
        }
        return;
    }
    u64 p_stride = u64(m) * n;
    if (r0 < n) {
#pragma unroll
        for (u32 r = 0u; r < RN; r++) {
#pragma unroll
            for (u32 mi = 0u; mi < MT; mi++) {
                float v = i8g_warp_sum(acc[mi][r]);
                if (lane == 0u && mi < m && r0 + r < n) {
                    part[u64(sp) * p_stride + u64(mi) * n + r0 + r] = v;
                }
            }
        }
    }
    __threadfence();
    prim::block_sync();
    if (threadIdx.x == 0u) {
        u32 last = (prim::fetch_add_gpu(cnt + bx, 1u) + 1u == ks) ? 1u : 0u;
        if (last) prim::store_relaxed_gpu(cnt + bx, 0u);
        *reinterpret_cast<u32*>(sm[0]) = last;
    }
    prim::block_sync();
    if (!*reinterpret_cast<u32*>(sm[0]) || r0 >= n) return;
    for (u32 r = 0u; r < RN; r++) {
        if (r0 + r >= n) continue;
        for (u32 mi = 0u; mi < MT; mi++) {
            if (mi >= m) continue;
            float sum = 0.0f;
            for (u32 s = lane; s < ks; s += 32u) {
                sum += part[u64(s) * p_stride + u64(mi) * n + r0 + r];
            }
            sum = i8g_warp_sum(sum);
            if (lane == 0u) mma::store_y(y, u64(mi) * n + r0 + r, sum);
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// Matmul tile: 128 rows, 128 outputs, 128 inputs a stage.
constexpr u32 CB = 128u + 256u / I8G_G;
// Copies start 8-byte aligned. Rows shift up to 6.
constexpr u32 RS = (!I8G_TAIL && CB % 8u == 0u) ? CB : (CB + 11u) / 8u * 8u;
// Raw x words one thread stages per sx slice.
constexpr u32 I8G_STAGES = I8G_FAST_PIPE ? 2u : 1u;
constexpr bool MM_HALF_X = (!I8G_A8) && (I8G_FAST_PIPE != 0u) && (I8G_MM_BLK >= 2);
constexpr u32 SX_W = I8G_A8 ? 32u : (MM_HALF_X ? 16u : (I8G_FAST_PIPE ? 32u : 64u));
constexpr u32 XV = sizeof(mma::x_t) * (I8G_FAST_PIPE ? (MM_HALF_X ? 1u : 2u) : 4u);

union alignas(16) i8g_smem {
    struct {
        u8 sw[I8G_STAGES][128][RS];
        u32 sx[128][SX_W];
#if I8G_A8
        float sxs[128];
#endif
    } k;
    float out[64][132];
};

// Two codes times a scale as f16x2, via exponent 1024.
TESSERA_FN u32 i8g_f16x2(const u8* p, u32 s2) {
    u32 v = *reinterpret_cast<const u16*>(p) ^ 0x8080u, out;
    v = __byte_perm(v, 0x64646464u, 0x4140u);
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(v), "r"(0x64806480u));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(out), "r"(s2));
    return out;
}

TESSERA_FN u32 i8g_scale2(const u8* p) {
    u32 s = *reinterpret_cast<const u16*>(p);
    return s | (s << 16u);
}

// Starts copying one stage of weight rows.
template <u32 ROWS, u32 THREADS>
TESSERA_FN void i8g_load_w(u8 (*sw)[RS], const u8* w, u32 n0, u32 n, u64 row_bytes, u32 ch, u32 tid) {
#if I8G_TAIL
    u64 off = u64(ch) * CB;
    if (off + CB > row_bytes) {
        constexpr u32 H = CB >> 1u;
        u32 bytes = u32(row_bytes - off);
        for (u32 i = tid; i < ROWS * H; i += THREADS) {
            u32 nr = i / H, lo = (i % H) << 1u;
            u16 v = (n0 + nr < n && lo < bytes)
                        ? __ldg(reinterpret_cast<const u16*>(w + u64(n0 + nr) * row_bytes + off + lo))
                        : 0u;
            *reinterpret_cast<u16*>(&sw[nr][lo]) = v;
        }
        matmul::cp_commit();
        return;
    }
    constexpr u32 VT = RS / 8u;
    for (u32 i = tid; i < ROWS * VT; i += THREADS) {
        u32 nr = i / VT, lo = (i % VT) * 8u;
        u64 at = u64(n0 + nr) * row_bytes + off;
        if (n0 + nr >= n || lo >= u32(at & 7u) + CB) continue;
        matmul::cp8(&sw[nr][lo], w + (at & ~7ull) + lo, true);
    }
    matmul::cp_commit();
    return;
#endif
    constexpr u32 V = RS / 8u;
    if constexpr (CB % 8u == 0u) {
#pragma unroll
        for (u32 i = tid; i < ROWS * V; i += THREADS) {
            u32 nr = i / V, lo = (i % V) * 8u;
            if (n0 + nr >= n) continue;
            matmul::cp8(&sw[nr][lo], w + u64(n0 + nr) * row_bytes + u64(ch) * CB + lo, true);
        }
        matmul::cp_commit();
        return;
    }
    for (u32 i = tid; i < ROWS * V; i += THREADS) {
        u32 nr = i / V, lo = (i % V) * 8u;
        u64 at = u64(n0 + nr) * row_bytes + u64(ch) * CB;
        u32 span = u32(at & 7u) + CB;
        if (n0 + nr >= n || lo >= span) continue;
        const u8* src = w + (at & ~7ull) + lo;
        if (lo + 8u <= span) matmul::cp8(&sw[nr][lo], src, true);
        else prefill_cp4(&sw[nr][lo], src, true);
    }
    matmul::cp_commit();
}

// One thread's raw inputs of x from `at`.
TESSERA_FN void i8g_fetch_x(uint4 (&xr)[XV], const mma::x_t* x, u32 r0, u32 m, u32 k, u32 at, u32 tid) {
    u32 r = tid >> 1u;
    constexpr u32 HALF_SH = I8G_FAST_PIPE ? (MM_HALF_X ? 4u : 5u) : 6u;
    constexpr u32 EL = 16u / sizeof(mma::x_t);
    u32 col = at + ((tid & 1u) << HALF_SH);
    const uint4* p = reinterpret_cast<const uint4*>(x + u64(r0 + r) * k + col);
#pragma unroll
    for (u32 i = 0u; i < XV; i++) {
        bool ok = r0 + r < m && (!I8G_TAIL || col + i * EL < k);
        xr[i] = ok ? __ldg(p + i) : make_uint4(0u, 0u, 0u, 0u);
    }
}

// Writes fetched x into the stage as swizzled f16.
TESSERA_FN void i8g_store_x(u32 (*sx)[SX_W], const uint4 (&xr)[XV], u32 tid) {
    u32 r = tid >> 1u;
    constexpr u32 NC = I8G_FAST_PIPE ? (MM_HALF_X ? 2u : 4u) : 8u;
    constexpr u32 CSH = I8G_FAST_PIPE ? (MM_HALF_X ? 1u : 2u) : 3u;
    constexpr u32 MASK = MM_HALF_X ? 3u : 7u;
#pragma unroll
    for (u32 c = 0u; c < NC; c++) {
        const mma::x_t* e = reinterpret_cast<const mma::x_t*>(xr) + c * 8u;
        float4 a = mma::load_x4(e), b = mma::load_x4(e + 4u);
        uint4 v = make_uint4(mma::f32x2_to_f16x2(a.x, a.y), mma::f32x2_to_f16x2(a.z, a.w),
                             mma::f32x2_to_f16x2(b.x, b.y), mma::f32x2_to_f16x2(b.z, b.w));
        u32 chunk = ((tid & 1u) << CSH) + c;
        *reinterpret_cast<uint4*>(&sx[r][(chunk ^ (r & MASK)) << 2u]) = v;
    }
}

// Stage slice: each warp makes 32 outputs for 64 rows.
template <u32 K0, u32 NK>
TESSERA_FN void i8g_stage(const u8 (*sw)[RS], const u32 (*sx)[SX_W], const u32 (&sh)[2][2],
                          u32 n_base, u32 m_base, u32 lane, float (&acc)[2][8][4]) {
    constexpr u32 MASK = MM_HALF_X ? 3u : 7u;
    u32 g = lane >> 2u, t = lane & 3u;
    u32 lb_row = ((lane >> 4u) << 3u) | (lane & 7u), lb_half = (lane >> 3u) & 1u;
    const u8* lo[2];
    const u8* hi[2];
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 sh0 = (!I8G_TAIL && I8G_FAST_PIPE && CB % 8u == 0u) ? 0u : sh[ni][0];
        u32 sh1 = (!I8G_TAIL && I8G_FAST_PIPE && CB % 8u == 0u) ? 0u : sh[ni][1];
        lo[ni] = sw[n_base + (ni << 4u) + g] + sh0;
        hi[ni] = sw[n_base + (ni << 4u) + g + 8u] + sh1;
    }
    u32 s_lo[2], s_hi[2];
#pragma unroll
    for (u32 kl = 0u; kl < NK; kl++) {
        u32 kk = K0 + kl;
        u32 fb[8][2];
#pragma unroll
        for (u32 h = 0u; h < 4u; h++) {
            u32 mr = m_base + (h << 4u) + lb_row, f[4];
            lu_ldm4(f, &sx[mr][(((kl << 1u) | lb_half) ^ (mr & MASK)) << 2u]);
            fb[h * 2u][0] = f[0]; fb[h * 2u][1] = f[1];
            fb[h * 2u + 1u][0] = f[2]; fb[h * 2u + 1u][1] = f[3];
        }
        u32 c = (kk << 4u) + (t << 1u), sb = c / I8G_G * BLK;
        u32 b0 = sb + 2u + c % I8G_G, b1 = b0 + 8u;
#pragma unroll
        for (u32 ni = 0u; ni < 2u; ni++) {
            if (!I8G_FAST_PIPE || kl == 0u || (kk & ((I8G_G >> 4u) - 1u)) == 0u) {
                s_lo[ni] = i8g_scale2(lo[ni] + sb);
                s_hi[ni] = i8g_scale2(hi[ni] + sb);
            }
            u32 a[4] = {i8g_f16x2(lo[ni] + b0, s_lo[ni]), i8g_f16x2(hi[ni] + b0, s_hi[ni]),
                        i8g_f16x2(lo[ni] + b1, s_lo[ni]), i8g_f16x2(hi[ni] + b1, s_hi[ni])};
#pragma unroll
            for (u32 mi = 0u; mi < 8u; mi++) mma::mma_m16n8k16(acc[ni][mi], a, fb[mi]);
        }
    }
}

TESSERA_FN void i8g_mm(const mma::x_t* x, const u8* w, mma::y_t* y, u32 m, u32 n, u32 k,
                       i8g_smem& sm) {
    I8G_EARLY_WAIT();
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wn = warp & 3u, wm = warp >> 2u;
    u32 bx, by;
    matmul::swizzle((n + 127u) >> 7u, (m + 127u) >> 7u, blockIdx.x, blockIdx.y, bx, by, I8G_SW);
    u32 n0 = bx << 7u, r0 = by << 7u;
    u32 n_base = wn << 5u, m_base = wm << 6u, chunks = (k + 127u) >> 7u;
    u64 row_bytes = I8G_TAIL ? u64(k / I8G_G) * BLK : u64(chunks) * CB;
    float acc[2][8][4] = {};
#if !I8G_A8
    uint4 xr[XV];
#endif
    u32 row_sh[2][2] = {};
    if constexpr (I8G_TAIL || CB % 8u != 0u) {
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            u64 row = n0 + n_base + ((i >> 1u) << 4u) + (lane >> 2u) + ((i & 1u) << 3u);
            row_sh[i >> 1u][i & 1u] = u32((row * row_bytes) & 7u);
        }
    }
    auto calc_sh = [&](u32 ch, u32 (&sh)[2][2]) {
        if constexpr (I8G_TAIL || CB % 8u != 0u) {
            if (I8G_TAIL && u64(ch) * CB + CB > row_bytes) return;
            u32 ch_sh = u32((u64(ch) * CB) & 7u);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) sh[i >> 1u][i & 1u] = (row_sh[i >> 1u][i & 1u] + ch_sh) & 7u;
        }
    };
    constexpr bool FAST = (I8G_FAST_PIPE != 0u);
    if constexpr (FAST) i8g_load_w<128u, 256u>(sm.k.sw[0], w, n0, n, row_bytes, 0u, tid);
    I8G_LATE_WAIT();
#if I8G_A8
    u32 k_pad = chunks << 7u;
    const u8* xq = reinterpret_cast<const u8*>(x);
    const float* xs = reinterpret_cast<const float*>(xq + u64(m) * k_pad);
    uint4 axr[4];
    float xs_r = (tid < 128u && r0 + tid < m) ? __ldg(xs + r0 + tid) : 0.0f;
    i8g_a8_fetch_x(axr, xq, r0, m, k_pad, 0u, tid);
#else
    i8g_fetch_x(xr, x, r0, m, k, 0u, tid);
#endif
    for (u32 ch = 0u; ch < chunks; ch++) {
        u32 cur = FAST ? (ch & 1u) : 0u;
        if constexpr (!FAST) i8g_load_w<128u, 256u>(sm.k.sw[0], w, n0, n, row_bytes, ch, tid);
#if I8G_A8
        i8g_a8_store_x(sm.k.sx, axr, tid);
        if (tid < 128u) sm.k.sxs[tid] = xs_r;
        if (ch + 1u < chunks) {
            i8g_a8_fetch_x(axr, xq, r0, m, k_pad, (ch + 1u) << 7u, tid);
            if (tid < 128u) {
                xs_r = (r0 + tid < m) ? __ldg(xs + u64(ch + 1u) * m + r0 + tid) : 0.0f;
            }
        }
#else
        i8g_store_x(sm.k.sx, xr, tid);
        if constexpr (MM_HALF_X) {
            i8g_fetch_x(xr, x, r0, m, k, (ch << 7u) + 32u, tid);
        } else if constexpr (FAST) {
            i8g_fetch_x(xr, x, r0, m, k, (ch << 7u) + 64u, tid);
        } else if (ch + 1u < chunks) {
            i8g_fetch_x(xr, x, r0, m, k, (ch + 1u) << 7u, tid);
        }
#endif
        matmul::cp_wait0();
        prim::block_sync();
        if constexpr (FAST) {
            if (ch + 1u < chunks) {
                i8g_load_w<128u, 256u>(sm.k.sw[cur ^ 1u], w, n0, n, row_bytes, ch + 1u, tid);
            }
        }
        u32 sh[2][2] = {};
        calc_sh(ch, sh);
#if I8G_A8
        i8g_a8_stage_mm<RS>(sm.k.sw[cur], 0u, sm.k.sx, sm.k.sxs, sh, n_base, m_base, lane, acc);
        if (ch + 1u < chunks) prim::block_sync();
#else
        if constexpr (MM_HALF_X) {
            i8g_stage<0u, 2u>(sm.k.sw[cur], sm.k.sx, sh, n_base, m_base, lane, acc);
            prim::block_sync();
            i8g_store_x(sm.k.sx, xr, tid);
            i8g_fetch_x(xr, x, r0, m, k, (ch << 7u) + 64u, tid);
            prim::block_sync();
            i8g_stage<2u, 2u>(sm.k.sw[cur], sm.k.sx, sh, n_base, m_base, lane, acc);
            prim::block_sync();
            i8g_store_x(sm.k.sx, xr, tid);
            i8g_fetch_x(xr, x, r0, m, k, (ch << 7u) + 96u, tid);
            prim::block_sync();
            i8g_stage<4u, 2u>(sm.k.sw[cur], sm.k.sx, sh, n_base, m_base, lane, acc);
            prim::block_sync();
            i8g_store_x(sm.k.sx, xr, tid);
            if (ch + 1u < chunks) i8g_fetch_x(xr, x, r0, m, k, (ch + 1u) << 7u, tid);
            prim::block_sync();
            i8g_stage<6u, 2u>(sm.k.sw[cur], sm.k.sx, sh, n_base, m_base, lane, acc);
            if (ch + 1u < chunks) prim::block_sync();
        } else {
            i8g_stage<0u, FAST ? 4u : 8u>(sm.k.sw[cur], sm.k.sx, sh, n_base, m_base, lane, acc);
            prim::block_sync();
            if constexpr (FAST) {
                i8g_store_x(sm.k.sx, xr, tid);
                if (ch + 1u < chunks) i8g_fetch_x(xr, x, r0, m, k, (ch + 1u) << 7u, tid);
                prim::block_sync();
                i8g_stage<4u, 4u>(sm.k.sw[cur], sm.k.sx, sh, n_base, m_base, lane, acc);
                if (ch + 1u < chunks) prim::block_sync();
            }
        }
#endif
    }
    prefill_store_2pass<2u, 8u, 132u, 64u, 8u, 0u, false>(
        sm.out, acc, nullptr, nullptr, y, m, n, r0, n0, 0u, wm << 1u, n_base, lane >> 2u,
        lane & 3u, tid >> 5u, (tid & 31u) << 2u, 0u);
}

// Small-M tile: MT rows, SM_N outputs, optional split-K.
constexpr u32 SM_W = I8G_SM_WARPS;
constexpr u32 SM_N = SM_W * 16u;
constexpr u32 SM_S = SM_N + 4u;

constexpr u32 SM_SW_N = (I8G_SM_CS == 0u) ? 2u : 1u;
constexpr u32 SM_SW_S = (I8G_SM_CS == 2u) ? (2u * CB) : RS;
constexpr u32 SM_SX_W = I8G_A8 ? 32u : 64u;
constexpr u32 SM_KH = (I8G_SM_CS == 2u) ? 2u : 1u;

// Streaming loads leave L1 first.
TESSERA_FN void i8g_ld_cs(uint4& v, const u8* p) {
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
}

TESSERA_FN void i8g_ld_cs(uint2& v, const u8* p) {
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
}

template <u32 BYTES> struct i8g_piece { using type = uint2; };
template <> struct i8g_piece<16u> { using type = uint4; };

template <u32 MT, u32 RK_W>
union alignas(16) i8g_sm_buf {
    static constexpr u32 SX_H = (!I8G_A8 && I8G_SM_CS == 2u && RK_W == 1u) ? 1u : SM_KH;
    struct {
        u8 sw[SM_SW_N][SM_N][SM_SW_S];
        u32 sx[SX_H][MT][SM_SX_W];
#if I8G_A8
        float sxs[SM_KH][MT];
#endif
    } k;
    float out[RK_W * MT][SM_S];
};

// Raw inputs of x behind eight f16 values.
constexpr u32 SM_XV = I8G_A8 ? 1u : sizeof(mma::x_t) / 2u;

TESSERA_FN uint4 i8g_x8(const uint4* h) {
    const mma::x_t* e = reinterpret_cast<const mma::x_t*>(h);
    float4 a = mma::load_x4(e), b = mma::load_x4(e + 4u);
    return make_uint4(mma::f32x2_to_f16x2(a.x, a.y), mma::f32x2_to_f16x2(a.z, a.w),
                      mma::f32x2_to_f16x2(b.x, b.y), mma::f32x2_to_f16x2(b.z, b.w));
}

template <u32 MT, u32 THREADS>
TESSERA_FN void i8g_load_xs(u32 (*sx)[SM_SX_W], const mma::x_t* x, u32 r0, u32 m, u32 k, u32 at,
                            u32 tid) {
    for (u32 i = tid; i < MT * 16u; i += THREADS) {
        u32 r = i >> 4u, chunk = i & 15u;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r0 + r < m && (!I8G_TAIL || at + (chunk << 3u) < k)) {
            const uint4* p = reinterpret_cast<const uint4*>(x + u64(r0 + r) * k + at + (chunk << 3u));
            uint4 h[SM_XV];
#pragma unroll
            for (u32 q = 0u; q < SM_XV; q++) h[q] = __ldg(p + q);
            v = i8g_x8(h);
        }
        *reinterpret_cast<uint4*>(&sx[r][(chunk ^ (r & 7u)) << 2u]) = v;
    }
}

template <u32 K0, u32 NK, u32 MI, u32 SW_S>
TESSERA_FN void i8g_stage_s(const u8 (*sw)[SW_S], u32 sw_off, const u32 (*sx)[SM_SX_W],
                            const u32 (&sh)[2], u32 n_base, u32 m_base, u32 lane,
                            float (&acc)[MI][4]) {
    u32 g = lane >> 2u, t = lane & 3u;
    u32 lb_row = ((lane >> 4u) << 3u) | (lane & 7u), lb_half = (lane >> 3u) & 1u;
    const u8* lo = sw[n_base + g] + sw_off + ((!I8G_TAIL && CB % 8u == 0u) ? 0u : sh[0]);
    const u8* hi = sw[n_base + g + 8u] + sw_off + ((!I8G_TAIL && CB % 8u == 0u) ? 0u : sh[1]);
    u32 s_lo = 0u, s_hi = 0u;
#pragma unroll
    for (u32 kl = 0u; kl < NK; kl++) {
        u32 kk = K0 + kl;
        u32 fb[MI][2];
#pragma unroll
        for (u32 h = 0u; h < MI / 2u; h++) {
            u32 mr = m_base + (h << 4u) + lb_row, f[4];
            lu_ldm4(f, &sx[mr][(((kk << 1u) | lb_half) ^ (mr & 7u)) << 2u]);
            fb[h * 2u][0] = f[0]; fb[h * 2u][1] = f[1];
            fb[h * 2u + 1u][0] = f[2]; fb[h * 2u + 1u][1] = f[3];
        }
        if constexpr ((MI & 1u) != 0u) {
            u32 mr = m_base + ((MI - 1u) << 3u) + (lane & 7u), f2[2];
            mma::ldmatrix_x2(f2, &sx[mr][(((kk << 1u) | lb_half) ^ (mr & 7u)) << 2u]);
            fb[MI - 1u][0] = f2[0]; fb[MI - 1u][1] = f2[1];
        }
        u32 c = (kk << 4u) + (t << 1u), sb = c / I8G_G * BLK;
        u32 b0 = sb + 2u + c % I8G_G, b1 = b0 + 8u;
        if (kl == 0u || (kk & ((I8G_G >> 4u) - 1u)) == 0u) {
            s_lo = i8g_scale2(lo + sb);
            s_hi = i8g_scale2(hi + sb);
        }
        u32 a[4] = {i8g_f16x2(lo + b0, s_lo), i8g_f16x2(hi + b0, s_hi),
                    i8g_f16x2(lo + b1, s_lo), i8g_f16x2(hi + b1, s_hi)};
#pragma unroll
        for (u32 mi = 0u; mi < MI; mi++) mma::mma_m16n8k16(acc[mi], a, fb[mi]);
    }
}

template <u32 MT, u32 RM_W, u32 RK_W, bool SPLIT>
TESSERA_FN void i8g_sm(const mma::x_t* x, const u8* w, mma::y_t* y, u32 m, u32 n, u32 k, u32 ks,
                       float* part, u32* cnt, i8g_sm_buf<MT, RK_W>& sm) {
    constexpr u32 THREADS = SM_W * RM_W * RK_W * 32u;
    constexpr u32 MI = (MT / RM_W) / 8u;
    I8G_EARLY_WAIT();
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wn = warp % SM_W, wp = warp / SM_W;
    u32 wm = (RM_W > 1u) ? wp : 0u, wk = (RK_W > 1u) ? wp : 0u;
    u32 nblk = (n + SM_N - 1u) / SM_N, mblk = (m + MT - 1u) / MT;
    u32 bx, by, sp = 0u;
    if constexpr (SPLIT) {
        bx = blockIdx.x % nblk;
        sp = blockIdx.x / nblk;
        by = blockIdx.y;
    } else {
        matmul::swizzle(nblk, mblk, blockIdx.x, blockIdx.y, bx, by, I8G_SW);
    }
    u32 n0 = bx * SM_N, r0 = by * MT;
    u32 n_base = wn << 4u, m_base = wm * (MT / RM_W);
    u32 chunks = (I8G_SM_CS == 2u) ? (k >> 8u) : ((k + 127u) >> 7u);
    u32 ch0 = SPLIT ? (chunks * sp) / ks : 0u;
    u32 ch1 = SPLIT ? (chunks * (sp + 1u)) / ks : chunks;
    u64 row_bytes = I8G_TAIL ? u64(k / I8G_G) * BLK : u64(k >> 7u) * CB;
    float acc[MI][4] = {};
    u32 row_sh[2] = {};
    if constexpr (I8G_TAIL || CB % 8u != 0u) {
        u64 r_lo = n0 + n_base + (lane >> 2u);
        row_sh[0] = u32((r_lo * row_bytes) & 7u);
        row_sh[1] = u32(((r_lo + 8u) * row_bytes) & 7u);
    }
#if I8G_A8
    u32 k_pad = (k + 127u) & ~127u;
    const u8* xq = reinterpret_cast<const u8*>(x);
    const float* xs = reinterpret_cast<const float*>(xq + u64(m) * k_pad);
#endif
    constexpr bool SM_SPLIT_X = (!I8G_A8) && (I8G_SM_CS == 2u) && (RK_W == 1u);
    auto run_stage = [&](const u8 (*sw)[SM_SW_S], u32 half, const u32 (&sh)[2]) {
        // Two K warps split a stage between them.
        constexpr bool SHARE = RK_W == 2u && SM_KH == 1u;
        constexpr u32 NK = (I8G_A8 ? 4u : 8u) / (SHARE ? 2u : 1u), K1 = SHARE ? NK : 0u;
#if I8G_A8
        if (SHARE && wk != 0u) i8g_a8_stage_s<K1, NK, MI, SM_SW_S>(sw, half * CB, sm.k.sx[half], sm.k.sxs[half], sh, n_base, m_base, lane, acc);
        else i8g_a8_stage_s<0u, NK, MI, SM_SW_S>(sw, half * CB, sm.k.sx[half], sm.k.sxs[half], sh, n_base, m_base, lane, acc);
#else
        u32 sx_h = SM_SPLIT_X ? 0u : half;
        if (SHARE && wk != 0u) i8g_stage_s<K1, NK, MI, SM_SW_S>(sw, half * CB, sm.k.sx[sx_h], sh, n_base, m_base, lane, acc);
        else i8g_stage_s<0u, NK, MI, SM_SW_S>(sw, half * CB, sm.k.sx[sx_h], sh, n_base, m_base, lane, acc);
#endif
    };
    if constexpr (I8G_SM_CS != 0u) {
        // The next stage loads into registers while one runs.
        constexpr u32 PB = 8u * SM_KH, WV = SM_SW_S / PB, WPER = (SM_N * WV + THREADS - 1u) / THREADS;
        constexpr u32 XC = I8G_A8 ? 8u : 16u, XT = XC * SM_KH, XPER = (MT * XT + THREADS - 1u) / THREADS;
        using piece = typename i8g_piece<PB>::type;
        piece wr[WPER];
        uint4 xr[SM_SPLIT_X ? 1u : XPER][SM_XV];
        float xsr[SM_KH] = {};
        const u32 sh[2] = {};
        // Pieces of w and x left for this thread.
        int wl = int(min(SM_N, n - n0) * WV) - int(tid), xl = int(min(MT, m - r0) * XT) - int(tid);
        const u8* wt = w + u64(n0) * row_bytes;
        auto fetch_w = [&](u32 ch) {
#pragma unroll
            for (u32 j = 0u; j < WPER; j++) {
                u32 i = tid + j * THREADS;
                if (int(j * THREADS) < wl) i8g_ld_cs(wr[j], wt + u64(ch) * SM_SW_S + (i / WV * u32(row_bytes) + i % WV * PB));
            }
        };
        auto prefetch = [&](u32 ch) {
            i8g_prefetch<SM_N, SM_SW_S>(w, n0, n, row_bytes, ch, ch < ch1, tid);
        };
#if I8G_A8
        const u8* xt = xq + u64(r0 + tid / XT) * k_pad + tid % XT * 16u;
        u32 xs_row = THREADS / XT * k_pad, x_in = 128u * SM_KH;
#else
        const u8* xt = reinterpret_cast<const u8*>(x + u64(r0 + tid / XT) * k + tid % XT * 8u);
        u32 xs_row = THREADS / XT * k * u32(sizeof(mma::x_t)), x_in = 128u * SM_KH * u32(sizeof(mma::x_t));
#endif
        auto fetch_x = [&](u32 ch) {
            if constexpr (!SM_SPLIT_X) {
#pragma unroll
                for (u32 j = 0u; j < XPER; j++) {
                    if (int(j * THREADS) >= xl) continue;
                    const uint4* p = reinterpret_cast<const uint4*>(xt + u64(ch) * x_in + j * xs_row);
#pragma unroll
                    for (u32 q = 0u; q < SM_XV; q++) xr[j][q] = __ldg(p + q);
                }
            }
#if I8G_A8
#pragma unroll
            for (u32 h = 0u; h < SM_KH; h++) {
                if (tid < MT && r0 + tid < m) xsr[h] = __ldg(xs + u64(ch * SM_KH + h) * m + r0 + tid);
            }
#endif
        };
        auto store_x = [&]() {
            if constexpr (!SM_SPLIT_X) {
#pragma unroll
                for (u32 j = 0u; j < XPER; j++) {
                    u32 i = tid + j * THREADS, r = i / XT, c = i % XT;
                    if (r >= MT) continue;
                    uint4 v = I8G_A8 ? xr[j][0] : i8g_x8(xr[j]);
                    *reinterpret_cast<uint4*>(&sm.k.sx[c / XC][r][((c % XC) ^ (r & 7u)) << 2u]) = v;
                }
            }
#if I8G_A8
#pragma unroll
            for (u32 h = 0u; h < SM_KH; h++) {
                if (tid < MT) sm.k.sxs[h][tid] = xsr[h];
            }
#endif
        };
        auto store_w = [&]() {
#pragma unroll
            for (u32 j = 0u; j < WPER; j++) {
                u32 i = tid + j * THREADS;
                if (i < SM_N * WV) reinterpret_cast<piece*>(sm.k.sw[0])[i] = wr[j];
            }
        };
        if (ch0 < ch1) fetch_w(ch0);
#pragma unroll
        for (u32 d = 1u; d < I8G_PREFETCH; d++) prefetch(ch0 + d);
        I8G_LATE_WAIT();
        if constexpr (SM_SPLIT_X) {
            for (u32 ch = ch0; ch < ch1; ch++) {
                store_w();
                i8g_load_xs<MT, THREADS>(sm.k.sx[0], x, r0, m, k, ch << 8u, tid);
                prim::block_sync();
                if (I8G_PREFETCH > 0u) prefetch(ch + I8G_PREFETCH);
                if (ch + 1u < ch1) fetch_w(ch + 1u);
                run_stage(sm.k.sw[0], 0u, sh);
                prim::block_sync();
                i8g_load_xs<MT, THREADS>(sm.k.sx[0], x, r0, m, k, (ch << 8u) + 128u, tid);
                prim::block_sync();
                run_stage(sm.k.sw[0], 1u, sh);
                if (ch + 1u < ch1) prim::block_sync();
            }
        } else {
            if (ch0 < ch1) fetch_x(ch0);
            for (u32 ch = ch0; ch < ch1; ch++) {
                store_x();
                store_w();
                prim::block_sync();
                if (I8G_PREFETCH > 0u) prefetch(ch + I8G_PREFETCH);
                if (ch + 1u < ch1) {
                    fetch_w(ch + 1u);
                    fetch_x(ch + 1u);
                }
                if constexpr (RK_W == 2u) {
                    run_stage(sm.k.sw[0], SM_KH == 2u ? wk : 0u, sh);
                } else {
#pragma unroll
                    for (u32 h = 0u; h < SM_KH; h++) run_stage(sm.k.sw[0], h, sh);
                }
                if (ch + 1u < ch1) prim::block_sync();
            }
        }
    } else {
        if (ch0 < ch1) i8g_load_w<SM_N, THREADS>(sm.k.sw[0], w, n0, n, row_bytes, ch0, tid);
        I8G_LATE_WAIT();
        for (u32 ch = ch0; ch < ch1; ch++) {
            u32 cur = (ch - ch0) & 1u;
#if I8G_A8
            i8g_a8_load_xs<MT, THREADS>(sm.k.sx[0], xq, r0, m, k_pad, ch << 7u, tid);
            if (tid < MT) sm.k.sxs[0][tid] = (r0 + tid < m) ? __ldg(xs + u64(ch) * m + r0 + tid) : 0.0f;
#else
            i8g_load_xs<MT, THREADS>(sm.k.sx[0], x, r0, m, k, ch << 7u, tid);
#endif
            matmul::cp_wait0();
            prim::block_sync();
            if (ch + 1u < ch1) {
                i8g_load_w<SM_N, THREADS>(sm.k.sw[cur ^ 1u], w, n0, n, row_bytes, ch + 1u, tid);
            }
            u32 sh[2] = {};
            if constexpr (I8G_TAIL || CB % 8u != 0u) {
                if (!I8G_TAIL || u64(ch) * CB + CB <= row_bytes) {
                    u32 ch_sh = u32((u64(ch) * CB) & 7u);
                    sh[0] = (row_sh[0] + ch_sh) & 7u;
                    sh[1] = (row_sh[1] + ch_sh) & 7u;
                }
            }
            run_stage(sm.k.sw[cur], 0u, sh);
            if (ch + 1u < ch1) prim::block_sync();
        }
    }
    prim::block_sync();
    u32 g = lane >> 2u, t = lane & 3u, out_off = wk * MT + m_base;
    u32 c0 = n_base + g, c1 = c0 + 8u;
#pragma unroll
    for (u32 mi = 0u; mi < MI; mi++) {
        u32 lr = out_off + (mi << 3u) + (t << 1u);
        sm.out[lr][c0] = acc[mi][0];
        sm.out[lr][c1] = acc[mi][2];
        sm.out[lr + 1u][c0] = acc[mi][1];
        sm.out[lr + 1u][c1] = acc[mi][3];
    }
    prim::block_sync();
    constexpr u32 COLS4 = SM_N >> 2u, P = MT * COLS4 / THREADS;
    float v[P][4];
    bool ok[P];
#pragma unroll
    for (u32 p = 0u; p < P; p++) {
        u32 i = tid + p * THREADS, lr = i / COLS4, sc4 = (i % COLS4) << 2u;
        ok[p] = r0 + lr < m && n0 + sc4 < n;
        float4 a = *reinterpret_cast<const float4*>(&sm.out[lr][sc4]);
        if constexpr (RK_W == 2u) {
            float4 b = *reinterpret_cast<const float4*>(&sm.out[MT + lr][sc4]);
            a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        }
        v[p][0] = a.x; v[p][1] = a.y; v[p][2] = a.z; v[p][3] = a.w;
    }
    if constexpr (SPLIT) {
        u32 tile = by * nblk + bx;
        if (!i8g_gather(v, ok, part + u64(tile * ks) * (MT * SM_N), cnt + tile, sp, ks, reinterpret_cast<u32*>(&sm))) return;
    }
#pragma unroll
    for (u32 p = 0u; p < P; p++) {
        u32 i = tid + p * THREADS, row = r0 + i / COLS4, col = n0 + ((i % COLS4) << 2u);
        if (ok[p]) prefill_st_cs4(y + u64(row) * n + col, make_float4(v[p][0], v[p][1], v[p][2], v[p][3]));
    }
}

#endif

}  // namespace

#define I8G_MV(NAME, SK_NAME, MT, BLK)                                                           \
    extern "C" __global__ __launch_bounds__(I8G_WARPS * 32u, BLK) void NAME(                     \
        const mma::x_t* x, const u8* w, mma::y_t* y, u32 m, u32 n, u32 k) {                      \
        i8g_mv<MT, I8G_RN, false>(x, w, y, m, n, k, 1u, nullptr, nullptr);                       \
    }                                                                                            \
    extern "C" __global__ __launch_bounds__(I8G_WARPS * 32u, BLK) void SK_NAME(                  \
        const mma::x_t* x, const u8* w, mma::y_t* y, u32 m, u32 n, u32 k, u32 ks, float* part,   \
        u32* cnt) {                                                                              \
        i8g_mv<MT, I8G_RN, true>(x, w, y, m, n, k, ks, part, cnt);                               \
    }

I8G_MV(tessera_i8g_mv_r1, tessera_i8g_mv_r1_sk, 1u, 16u / I8G_WARPS)
I8G_MV(tessera_i8g_mv_r2, tessera_i8g_mv_r2_sk, 2u, 16u / I8G_WARPS)
I8G_MV(tessera_i8g_mv_r4, tessera_i8g_mv_r4_sk, 4u, 16u / I8G_WARPS)
I8G_MV(tessera_i8g_mv_r8, tessera_i8g_mv_r8_sk, 8u, 8u / I8G_WARPS)
#undef I8G_MV

template <u32 MT, u32 RM_W, u32 RK_W, bool SPLIT>
TESSERA_FN void i8g_sm_call(const mma::x_t* x, const u8* w, mma::y_t* y, u32 m, u32 n, u32 k,
                            u32 ks, float* part, u32* cnt) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (MT >= 128u) {
        extern __shared__ __align__(16) u8 raw_smem[];
        i8g_sm<MT, RM_W, RK_W, SPLIT>(x, w, y, m, n, k, ks, part, cnt,
                                      *reinterpret_cast<i8g_sm_buf<MT, RK_W>*>(raw_smem));
    } else {
        __shared__ i8g_sm_buf<MT, RK_W> sm;
        i8g_sm<MT, RM_W, RK_W, SPLIT>(x, w, y, m, n, k, ks, part, cnt, sm);
    }
#else
    (void)x; (void)w; (void)y; (void)m; (void)n; (void)k; (void)ks; (void)part; (void)cnt;
#endif
}

#define I8G_SM(NAME, SK_NAME, MT, RM_W, RK_W)                                                    \
    extern "C" __global__ __launch_bounds__(I8G_SM_WARPS * RM_W * RK_W * 32u, I8G_SM_BLK)        \
        void NAME(const mma::x_t* x, const u8* w, mma::y_t* y, u32 m, u32 n, u32 k) {            \
        i8g_sm_call<MT, RM_W, RK_W, false>(x, w, y, m, n, k, 1u, nullptr, nullptr);              \
    }                                                                                            \
    extern "C" __global__ __launch_bounds__(I8G_SM_WARPS * RM_W * RK_W * 32u, I8G_SM_BLK)        \
        void SK_NAME(const mma::x_t* x, const u8* w, mma::y_t* y, u32 m, u32 n, u32 k, u32 ks,   \
                     float* part, u32* cnt) {                                                    \
        i8g_sm_call<MT, RM_W, RK_W, true>(x, w, y, m, n, k, ks, part, cnt);                      \
    }

I8G_SM(tessera_i8g_sm16, tessera_i8g_sm16_sk, 16u, 1u, 2u)
I8G_SM(tessera_i8g_sm32, tessera_i8g_sm32_sk, 32u, 2u, 1u)
I8G_SM(tessera_i8g_sm48, tessera_i8g_sm48_sk, 48u, 2u, 1u)
I8G_SM(tessera_i8g_sm64, tessera_i8g_sm64_sk, 64u, 2u, 1u)
#if I8G_SM128
I8G_SM(tessera_i8g_sm128, tessera_i8g_sm128_sk, 128u, 2u, 1u)
#endif
#undef I8G_SM

extern "C" __global__ __launch_bounds__(I8G_MM_THREADS, I8G_MM_BLK) void tessera_i8g_mm(
    const mma::x_t* x, const u8* w, mma::y_t* y, u32 m, u32 n, u32 k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) u8 raw_smem[];
    i8g_mm(x, w, y, m, n, k, *reinterpret_cast<i8g_smem*>(raw_smem));
#else
    (void)x; (void)w; (void)y; (void)m; (void)n; (void)k;
#endif
}

#if I8G_AHEAD
extern "C" __global__ __launch_bounds__(I8G_MM_THREADS, I8G_MM_BLK) void tessera_i8g_ahead(
    const mma::x_t* x, const u8* w, mma::y_t* y, u32 m, u32 n, u32 k) {
    extern __shared__ __align__(16) u8 raw_smem[];
    i8g_ahead<false>(x, w, y, m, n, k, I8G_SW, raw_smem, 1u, nullptr, nullptr);
}

extern "C" __global__ __launch_bounds__(I8G_MM_THREADS, I8G_MM_BLK) void tessera_i8g_ahead_sk(
    const mma::x_t* x, const u8* w, mma::y_t* y, u32 m, u32 n, u32 k, u32 ks, float* part, u32* cnt) {
    extern __shared__ __align__(16) u8 raw_smem[];
    i8g_ahead<true>(x, w, y, m, n, k, I8G_SW, raw_smem, ks, part, cnt);
}
#if I8G_AHEAD_PART
extern "C" __global__ __launch_bounds__(I8G_MM_THREADS, I8G_MM_BLK) void tessera_i8g_ahead_part(
    const mma::x_t* x, const u8* w, mma::y_t* y, float* part, u32 m, u32 n, u32 k, u32 ks,
    u32 mode) {
    if (mode != 0u) {
        i8g_ahead_reduce_part(part, y, reinterpret_cast<const u8*>(x), m, n, ks, mode);
        return;
    }
    extern __shared__ __align__(16) u8 raw_smem[];
    i8g_ahead<true, true>(x, w, y, m, n, k, I8G_SW, raw_smem, ks, part, nullptr);
}
#endif
#endif

#endif
