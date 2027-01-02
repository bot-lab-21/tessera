// Shared CUDA coalesced multi-Householder delta helpers.

#include <tessera/1/core>

#ifndef TESSERA_DELTA_HH_CO_COMMON_CUH
#define TESSERA_DELTA_HH_CO_COMMON_CUH

using namespace tessera;

#if defined(TESSERA_CUDA)

namespace {

TESSERA_FN u32 co_pack_f16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 r;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
#else
    u16 lo, hi;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(lo) : "f"(a));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hi) : "f"(b));
    return u32(lo) | (u32(hi) << 16u);
#endif
}

TESSERA_FN float2 co_unpack_f16x2(u32 w) {
    float a, b;
    u16 lo = u16(w & 0xFFFFu), hi = u16(w >> 16u);
    asm("cvt.f32.f16 %0, %1;" : "=f"(a) : "h"(lo));
    asm("cvt.f32.f16 %0, %1;" : "=f"(b) : "h"(hi));
    return make_float2(a, b);
}

TESSERA_FN void co_mul4(float4& s, float f) { s.x *= f; s.y *= f; s.z *= f; s.w *= f; }
TESSERA_FN void co_fma4(float4& a, float4 b, float c) {
    a.x = fmaf(b.x, c, a.x); a.y = fmaf(b.y, c, a.y); a.z = fmaf(b.z, c, a.z); a.w = fmaf(b.w, c, a.w);
}
TESSERA_FN float co_wred1(float x) {
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 8);
    return x + __shfl_xor_sync(0xFFFFFFFFu, x, 16);
}
TESSERA_FN void co_wred4(float4& v) {
    v.x = co_wred1(v.x); v.y = co_wred1(v.y); v.z = co_wred1(v.z); v.w = co_wred1(v.w);
}
template <u32 WARPS> TESSERA_FN float4 co_sum_w(const float4 r[WARPS][8], u32 j) {
    float4 s = r[0][j];
#pragma unroll
    for (u32 w = 1u; w < WARPS; w++) {
        float4 t = r[w][j];
        s.x += t.x; s.y += t.y; s.z += t.z; s.w += t.w;
    }
    return s;
}

template <u32 WARPS, u32 K_SLOTS, bool COMMIT> struct alignas(16) CoSmem;
template <u32 WARPS, u32 K_SLOTS> struct alignas(16) CoSmem<WARPS, K_SLOTS, false> {
    float4 red_a[2][WARPS][8], red_o[WARPS][8];
    float k[K_SLOTS][128], q[128];
};
template <u32 WARPS, u32 K_SLOTS> struct alignas(16) CoSmem<WARPS, K_SLOTS, true> {
    float4 red_a[2][WARPS][8];
    float k[K_SLOTS][128];
};

TESSERA_FN float co_ld1(const float* p, u64 idx, bool bf) {
    return bf ? prim::from_bf16(reinterpret_cast<const u16*>(p)[idx]) : p[idx];
}
TESSERA_FN float2 co_ld2(const float* p, u64 idx, bool bf) {
    if (!bf) return *reinterpret_cast<const float2*>(p + idx);
    u32 bits = *reinterpret_cast<const u32*>(reinterpret_cast<const u16*>(p) + idx);
    return make_float2(__uint_as_float(bits << 16u), __uint_as_float(bits & 0xFFFF0000u));
}
TESSERA_FN float4 co_ld4(const float* p, u64 idx, bool bf) {
    if (!bf) return *reinterpret_cast<const float4*>(p + idx);
    uint2 bits = *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(p) + idx);
    return make_float4(__uint_as_float(bits.x << 16u), __uint_as_float(bits.x & 0xFFFF0000u),
                       __uint_as_float(bits.y << 16u), __uint_as_float(bits.y & 0xFFFF0000u));
}
TESSERA_FN void co_st4(float* p, u64 idx, float4 v, bool bf) {
    if (bf) {
        *reinterpret_cast<uint2*>(reinterpret_cast<u16*>(p) + idx) =
            make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
    } else {
        *reinterpret_cast<float4*>(p + idx) = v;
    }
}

template <int STATE_FMT, int EVICT> struct CdhStateStream {
    u64 policy = 0ull;
    TESSERA_FN CdhStateStream() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (EVICT != 0) {
            asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
        }
#endif
    }
    TESSERA_FN float4 fetch(const float* base, u64 off) const {
        if constexpr (STATE_FMT == 0) {
            const float* src = base + off;
            float4 dst;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            if constexpr (EVICT == 2) {
                asm("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                    : "=f"(dst.x), "=f"(dst.y), "=f"(dst.z), "=f"(dst.w) : "l"(src), "l"(policy));
            } else if constexpr (EVICT != 0) {
                asm("ld.global.L1::no_allocate.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                    : "=f"(dst.x), "=f"(dst.y), "=f"(dst.z), "=f"(dst.w) : "l"(src), "l"(policy));
            } else {
                dst = *reinterpret_cast<const float4*>(src);
            }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (EVICT != 0) {
                asm("ld.global.L1::no_allocate.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                    : "=f"(dst.x), "=f"(dst.y), "=f"(dst.z), "=f"(dst.w) : "l"(src), "l"(policy));
            } else {
                dst = *reinterpret_cast<const float4*>(src);
            }
#else
            dst = *reinterpret_cast<const float4*>(src);
#endif
            return dst;
        } else {
            const u16* src = reinterpret_cast<const u16*>(base) + off;
            uint2 bits;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            if constexpr (EVICT == 2) {
                asm("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                    : "=r"(bits.x), "=r"(bits.y) : "l"(src), "l"(policy));
            } else if constexpr (EVICT != 0) {
                asm("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                    : "=r"(bits.x), "=r"(bits.y) : "l"(src), "l"(policy));
            } else {
                bits = *reinterpret_cast<const uint2*>(src);
            }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (EVICT != 0) {
                asm("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                    : "=r"(bits.x), "=r"(bits.y) : "l"(src), "l"(policy));
            } else {
                bits = *reinterpret_cast<const uint2*>(src);
            }
#else
            bits = *reinterpret_cast<const uint2*>(src);
#endif
            if constexpr (STATE_FMT == 1) {
                return make_float4(__uint_as_float(bits.x << 16u), __uint_as_float(bits.x & 0xFFFF0000u),
                                   __uint_as_float(bits.y << 16u), __uint_as_float(bits.y & 0xFFFF0000u));
            } else {
                float2 a = co_unpack_f16x2(bits.x), b = co_unpack_f16x2(bits.y);
                return make_float4(a.x, a.y, b.x, b.y);
            }
        }
    }
    TESSERA_FN void commit(float* base, u64 off, float4 val) const {
        if constexpr (STATE_FMT == 0) {
            float* dst = base + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (EVICT != 0) {
                asm("st.global.L1::no_allocate.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                    :: "l"(dst), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w), "l"(policy));
            } else {
                *reinterpret_cast<float4*>(dst) = val;
            }
#else
            *reinterpret_cast<float4*>(dst) = val;
#endif
        } else {
            u16* dst = reinterpret_cast<u16*>(base) + off;
            u32 w0, w1;
            if constexpr (STATE_FMT == 1) {
                w0 = prim::to_bf16x2(val.x, val.y);
                w1 = prim::to_bf16x2(val.z, val.w);
            } else {
                w0 = co_pack_f16x2(val.x, val.y);
                w1 = co_pack_f16x2(val.z, val.w);
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (EVICT != 0) {
                asm("st.global.L1::no_allocate.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                    :: "l"(dst), "r"(w0), "r"(w1), "l"(policy));
            } else {
                *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
            }
#else
            *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
#endif
        }
    }
};

template <u32 WARPS, u32 K_SLOTS, bool COMMIT>
TESSERA_FN void co_load_kq_core(
    CoSmem<WARPS, K_SLOTS, COMMIT>& sm, const float* __restrict__ q, const float* __restrict__ k,
    u64 q_base, u64 k_base, u32 chunk, bool load_q, u32 tid, bool bf_q, bool bf_k) {
    if constexpr (WARPS == 4u) {
#pragma unroll
        for (u32 s = 0u; s < K_SLOTS; s++)
            if (s < chunk) sm.k[s][tid] = co_ld1(k, (k_base + u64(s)) * 128ull + u64(tid), bf_k);
        if constexpr (!COMMIT) if (load_q) sm.q[tid] = co_ld1(q, q_base + u64(tid), bf_q);
    } else {
        u32 d2 = tid << 1u;
#pragma unroll
        for (u32 s = 0u; s < K_SLOTS; s++)
            if (s < chunk)
                *reinterpret_cast<float2*>(&sm.k[s][d2]) = co_ld2(k, (k_base + u64(s)) * 128ull + u64(d2), bf_k);
        if constexpr (!COMMIT) if (load_q) *reinterpret_cast<float2*>(&sm.q[d2]) = co_ld2(q, q_base + u64(d2), bf_q);
    }
}

template <u32 WARPS, u32 K_SLOTS, bool COMMIT, bool LDS4, bool FADE, bool READ_Q>
TESSERA_FN void co_step_core(
    CoSmem<WARPS, K_SLOTS, COMMIT>& sm, float4 st[32u / WARPS], const float* __restrict__ v,
    const float* __restrict__ rate, u64 step_idx, u32 k_slot, u32 pp, u32 sg, u32 i_sub, u32 j_sub,
    u32 i_base, u32 j_col, u32 width, float fade, bool bf_v, bool bf_b) {
    constexpr u32 I_PER = 32u / WARPS;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (LDS4) {
#pragma unroll
        for (u32 u = 0u; u < I_PER; u += 4u) {
            float4 kv = *reinterpret_cast<const float4*>(&sm.k[k_slot][i_base + u]);
            if constexpr (FADE) {
                co_mul4(st[u], fade); co_mul4(st[u + 1u], fade);
                co_mul4(st[u + 2u], fade); co_mul4(st[u + 3u], fade);
            }
            co_fma4(acc, st[u], kv.x); co_fma4(acc, st[u + 1u], kv.y);
            co_fma4(acc, st[u + 2u], kv.z); co_fma4(acc, st[u + 3u], kv.w);
        }
    } else {
#pragma unroll
        for (u32 u = 0u; u < I_PER; u++) {
            if constexpr (FADE) co_mul4(st[u], fade);
            co_fma4(acc, st[u], sm.k[k_slot][i_base + u]);
        }
    }
    co_wred4(acc);
    if (i_sub == 0u) sm.red_a[pp][sg][j_sub] = acc;
    __syncthreads();
    float4 a = co_sum_w<WARPS>(sm.red_a[pp], j_sub);
    float4 vin = co_ld4(v, step_idx * u64(width) + u64(j_col), bf_v);
    float beta = co_ld1(rate, step_idx, bf_b);
    float4 c = make_float4((vin.x - a.x) * beta, (vin.y - a.y) * beta,
                           (vin.z - a.z) * beta, (vin.w - a.w) * beta);
    u32 ib2 = i_base;
    asm("" : "+r"(ib2));
    if constexpr (READ_Q && !COMMIT) {
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if constexpr (LDS4) {
#pragma unroll
            for (u32 u = 0u; u < I_PER; u += 4u) {
                float4 kv = *reinterpret_cast<const float4*>(&sm.k[k_slot][ib2 + u]);
                float4 qv = *reinterpret_cast<const float4*>(&sm.q[i_base + u]);
                co_fma4(st[u], c, kv.x); co_fma4(st[u + 1u], c, kv.y);
                co_fma4(st[u + 2u], c, kv.z); co_fma4(st[u + 3u], c, kv.w);
                co_fma4(o, st[u], qv.x); co_fma4(o, st[u + 1u], qv.y);
                co_fma4(o, st[u + 2u], qv.z); co_fma4(o, st[u + 3u], qv.w);
            }
        } else {
#pragma unroll
            for (u32 u = 0u; u < I_PER; u++) {
                co_fma4(st[u], c, sm.k[k_slot][ib2 + u]);
                co_fma4(o, st[u], sm.q[i_base + u]);
            }
        }
        co_wred4(o);
        if (i_sub == 0u) sm.red_o[sg][j_sub] = o;
        __syncthreads();
    } else {
        if constexpr (LDS4) {
#pragma unroll
            for (u32 u = 0u; u < I_PER; u += 4u) {
                float4 kv = *reinterpret_cast<const float4*>(&sm.k[k_slot][ib2 + u]);
                co_fma4(st[u], c, kv.x); co_fma4(st[u + 1u], c, kv.y);
                co_fma4(st[u + 2u], c, kv.z); co_fma4(st[u + 3u], c, kv.w);
            }
        } else {
#pragma unroll
            for (u32 u = 0u; u < I_PER; u++) co_fma4(st[u], c, sm.k[k_slot][ib2 + u]);
        }
    }
}

template <u32 STEP, u32 END, u32 WARPS, u32 K_SLOTS, bool COMMIT, bool LDS4>
TESSERA_FN void co_unroll_core(
    CoSmem<WARPS, K_SLOTS, COMMIT>& sm, float4 st[32u / WARPS], const float* __restrict__ v,
    const float* __restrict__ rate, u64 h_base, u32 sg, u32 i_sub, u32 j_sub,
    u32 i_base, u32 j_col, u32 width, float fade, bool bf_v, bool bf_b) {
    co_step_core<WARPS, K_SLOTS, COMMIT, LDS4, STEP == 0u, !COMMIT && (STEP + 1u == END)>(
        sm, st, v, rate, h_base + u64(STEP), STEP, STEP & 1u, sg, i_sub, j_sub, i_base, j_col, width,
        STEP == 0u ? fade : 1.0f, bf_v, bf_b);
    if constexpr (STEP + 1u < END)
        co_unroll_core<STEP + 1u, END, WARPS, K_SLOTS, COMMIT, LDS4>(
            sm, st, v, rate, h_base, sg, i_sub, j_sub, i_base, j_col, width, fade, bf_v, bf_b);
}

template <u32 WARPS, u32 FIXED_HH, bool COMMIT, bool LDS4, bool FAST_EXP, int STATE_FMT, int EVICT>
TESSERA_FN void co_run_slot(
    const CdhStateStream<STATE_FMT, EVICT>& stream,
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ decay, const float* __restrict__ rate,
    const u32* __restrict__ slots, const u32* __restrict__ positions,
    const float* state, float* __restrict__ out, float* keep,
    float scale, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store,
    u32 seq, u32 head, u32 kh, u32 hh, u32 m, u32 pos_lane, u32 base,
    u32 tid, u32 sg, u32 lane, u32 j_sub, u32 i_sub, u32 i_part, u32 i_base, u32 j_col,
    bool bf_q, bool bf_k, bool bf_v, bool bf_dec, bool bf_b, bool bf_out) {
    constexpr u32 I_PER = 32u / WARPS;
    constexpr u32 K_SLOTS = (FIXED_HH > 0u) ? FIXED_HH : 4u;
    __shared__ CoSmem<WARPS, K_SLOTS, COMMIT> sm;
    if constexpr (COMMIT) { (void)q; (void)out; (void)scale; }
    u32 pos0 = __shfl_sync(0xFFFFFFFFu, pos_lane, u32(__ffs(m) - 1));
    u64 st_off = ((u64(seq) * u64(heads) + u64(head)) * 128ull + u64(i_base)) * u64(width) + u64(j_col);
    float4 st[I_PER];
    if (pos0 == 0u) {
#pragma unroll
        for (u32 u = 0u; u < I_PER; u++) st[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
#pragma unroll
        for (u32 u = 0u; u < I_PER; u++) st[u] = stream.fetch(state, st_off + u64(u) * u64(width));
    }
    bool seen = false;
    u32 prev = 0u;
    for (;;) {
        while (m != 0u) {
            u32 off_r = u32(__ffs(m) - 1);
            m &= (m - 1u);
            u32 r = base + off_r, pos = __shfl_sync(0xFFFFFFFFu, pos_lane, off_r);
            if (seen && pos == 0u && prev != 0u) {
#pragma unroll
                for (u32 u = 0u; u < I_PER; u++) st[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            if (!seen || pos != prev) {
                if constexpr (COMMIT) if (seen) __syncthreads();
                u64 q_base = (u64(r) * u64(kv_heads) + u64(kh)) * 128ull;
                u64 k_base = (u64(r) * u64(kv_heads) + u64(kh)) * u64(hh);
                u64 rh = u64(r) * u64(heads) + u64(head), h_base = rh * u64(hh);
                float dec = co_ld1(decay, rh, bf_dec);
                float fade;
                if constexpr (FAST_EXP) fade = __expf(dec);
                else fade = expf(dec);
                if constexpr (FIXED_HH > 0u) {
                    co_load_kq_core<WARPS, K_SLOTS, COMMIT>(sm, q, k, q_base, k_base, FIXED_HH, true, tid, bf_q, bf_k);
                    __syncthreads();
                    co_unroll_core<0u, FIXED_HH, WARPS, K_SLOTS, COMMIT, LDS4>(
                        sm, st, v, rate, h_base, sg, i_sub, j_sub, i_base, j_col, width, fade, bf_v, bf_b);
                } else {
                    for (u32 sb = 0u; sb < hh; sb += 4u) {
                        if (sb > 0u) __syncthreads();
                        u32 chunk = (hh - sb < 4u) ? (hh - sb) : 4u;
                        co_load_kq_core<WARPS, K_SLOTS, COMMIT>(
                            sm, q, k, q_base, k_base + u64(sb), chunk, sb + chunk == hh, tid, bf_q, bf_k);
                        __syncthreads();
                        for (u32 cs = 0u; cs < chunk; cs++) {
                            u64 si = h_base + u64(sb + cs);
                            if (sb == 0u && cs == 0u)
                                co_step_core<WARPS, K_SLOTS, COMMIT, LDS4, true, false>(
                                    sm, st, v, rate, si, cs, cs & 1u, sg, i_sub, j_sub, i_base, j_col,
                                    width, fade, bf_v, bf_b);
                            else if (!COMMIT && sb + cs + 1u == hh)
                                co_step_core<WARPS, K_SLOTS, COMMIT, LDS4, false, !COMMIT>(
                                    sm, st, v, rate, si, cs, cs & 1u, sg, i_sub, j_sub, i_base, j_col,
                                    width, 1.0f, bf_v, bf_b);
                            else
                                co_step_core<WARPS, K_SLOTS, COMMIT, LDS4, false, false>(
                                    sm, st, v, rate, si, cs, cs & 1u, sg, i_sub, j_sub, i_base, j_col,
                                    width, 1.0f, bf_v, bf_b);
                        }
                    }
                }
                prev = pos; seen = true;
            }
            if constexpr (!COMMIT) {
                if (i_part == 0u) {
                    float4 y = co_sum_w<WARPS>(sm.red_o, j_sub);
                    co_mul4(y, scale);
                    co_st4(out, (u64(r) * u64(heads) + u64(head)) * u64(width) + u64(j_col), y, bf_out);
                }
            }
        }
        base += 32u;
        if (base >= rows) break;
        u32 rl = base + lane;
        m = __ballot_sync(0xFFFFFFFFu, rl < rows && slots[rl] == seq);
        if (m != 0u) pos_lane = (rl < rows) ? positions[rl] : 0u;
    }
    TESSERA_PDL_GO();
    if (COMMIT || (store & 1u) != 0u) {
#pragma unroll
        for (u32 u = 0u; u < I_PER; u++) stream.commit(keep, st_off + u64(u) * u64(width), st[u]);
    }
}

}  // namespace

#endif  // defined(TESSERA_CUDA)

#endif  // TESSERA_DELTA_HH_CO_COMMON_CUH
