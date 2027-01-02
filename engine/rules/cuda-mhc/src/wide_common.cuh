// Shared multi-stream wide-residual vector and stream primitives.

#include <tessera/1/core>
#include <tessera/1/whole>

#ifndef TESSERA_WIDE_COMMON_CUH
#define TESSERA_WIDE_COMMON_CUH

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

using namespace tessera;

#if !defined(WR_THREADS)
#define WR_THREADS 256u
#endif

#if !defined(WR_STREAM)
#define WR_STREAM 0u
#endif

#if !defined(WR_VEC)
#if defined(TESSERA_CUDA)
#define WR_VEC 8u
#else
#define WR_VEC 4u
#endif
#endif

constexpr u32 WR_MAX_STREAMS = 8u;
constexpr u32 WR_VEC_SHIFT = (WR_VEC == 8u) ? 3u : 2u;

namespace {

TESSERA_FN const void* wr_row_cptr(const void* p, u64 elems, bool bf16) {
    return bf16 ? static_cast<const void*>(static_cast<const u16*>(p) + elems)
                : static_cast<const void*>(static_cast<const float*>(p) + elems);
}

TESSERA_FN void* wr_row_ptr(void* p, u64 elems, bool bf16) {
    return bf16 ? static_cast<void*>(static_cast<u16*>(p) + elems)
                : static_cast<void*>(static_cast<float*>(p) + elems);
}

TESSERA_FN float wr_scalar(const void* p, u32 idx, bool bf16) {
    return bf16 ? prim::from_bf16(static_cast<const u16*>(p)[idx])
                : static_cast<const float*>(p)[idx];
}

TESSERA_FN float4 wr_unpack4(uint2 v) {
    return make_float4(
        __uint_as_float(v.x << 16u), __uint_as_float(v.x & 0xFFFF0000u),
        __uint_as_float(v.y << 16u), __uint_as_float(v.y & 0xFFFF0000u)
    );
}

#if defined(TESSERA_CUDA)
// Explicit 64-bit global offset avoids truncated ULEA address folding.
template <typename Elem>
TESSERA_FN u64 wr_gaddr(const void* p, u64 off) {
    u64 out;
    asm("add.u64 %0, %1, %2;"
        : "=l"(out)
        : "l"(u64(__cvta_generic_to_global(p))), "l"(off * sizeof(Elem)));
    return out;
}
#endif

template <typename V, typename Elem, bool Stream = false>
TESSERA_FN V wr_ld(const void* p, u64 off) {
#if defined(TESSERA_CUDA)
    u64 q = wr_gaddr<Elem>(p, off);
    V v;
    constexpr bool CS = Stream && (WR_STREAM > 0);
    if constexpr (sizeof(V) == 16 && sizeof(Elem) == 4) {
        if constexpr (CS) {
            asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(q));
        } else {
            asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(q));
        }
    } else if constexpr (sizeof(V) == 16) {
        if constexpr (CS) {
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(q));
        } else {
            asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(q));
        }
    } else if constexpr (CS) {
        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(q));
    } else {
        asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(q));
    }
    return v;
#else
    return *reinterpret_cast<const V*>(static_cast<const Elem*>(p) + off);
#endif
}

template <typename V, typename Elem>
TESSERA_FN V wr_ldg(const void* p, u64 off) {
    const V* q = reinterpret_cast<const V*>(static_cast<const Elem*>(p) + off);
#if defined(TESSERA_CUDA)
    return __ldg(q);
#else
    return *q;
#endif
}

template <bool Stream = false>
TESSERA_FN float4 wr_load4(const void* p, u64 off, bool bf16) {
    return bf16 ? wr_unpack4(wr_ld<uint2, u16, Stream>(p, off)) : wr_ld<float4, float, Stream>(p, off);
}

TESSERA_FN float4 wr_load4_ro(const void* p, u64 off, bool bf16) {
    return bf16 ? wr_unpack4(wr_ldg<uint2, u16>(p, off)) : wr_ldg<float4, float>(p, off);
}

template <typename V, typename Elem, bool Stream = false>
TESSERA_FN void wr_st(void* p, u64 off, V v) {
#if defined(TESSERA_CUDA)
    u64 q = wr_gaddr<Elem>(p, off);
    constexpr bool CS = Stream && (WR_STREAM > 0);
    if constexpr (sizeof(V) == 16 && sizeof(Elem) == 4) {
        if constexpr (CS) {
            asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                         :: "l"(q), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
        } else {
            asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"
                         :: "l"(q), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
        }
    } else if constexpr (sizeof(V) == 16) {
        if constexpr (CS) {
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(q), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        } else {
            asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(q), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
    } else if constexpr (CS) {
        asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};"
                     :: "l"(q), "r"(v.x), "r"(v.y) : "memory");
    } else {
        asm volatile("st.global.v2.u32 [%0], {%1,%2};"
                     :: "l"(q), "r"(v.x), "r"(v.y) : "memory");
    }
#else
    *reinterpret_cast<V*>(static_cast<Elem*>(p) + off) = v;
#endif
}

template <bool Stream = false>
TESSERA_FN void wr_store4(void* p, u64 off, float4 v, bool bf16) {
    if (bf16) {
        wr_st<uint2, u16, Stream>(
            p, off, make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w))
        );
    } else {
        wr_st<float4, float, Stream>(p, off, v);
    }
}

TESSERA_FN float wr_sig(float z) {
    return 1.0f / (1.0f + __expf(-z));
}

TESSERA_FN float4 wr_fma4(float4 a, float s, float4 b) {
    return make_float4(fmaf(a.x, s, b.x), fmaf(a.y, s, b.y), fmaf(a.z, s, b.z), fmaf(a.w, s, b.w));
}

TESSERA_FN float4 wr_scale4(float4 v, float inv, float4 g) {
    return make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w);
}

TESSERA_FN float wr_sq4(float4 v) {
    return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
}

#if WR_VEC == 8u
struct WrVec {
    float4 lo;
    float4 hi;
};

TESSERA_FN WrVec wr_zero() {
    float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return {z, z};
}

TESSERA_FN float wr_sq(WrVec v) {
    return wr_sq4(v.lo) + wr_sq4(v.hi);
}

TESSERA_FN WrVec wr_fma(WrVec a, float s, WrVec b) {
    return {wr_fma4(a.lo, s, b.lo), wr_fma4(a.hi, s, b.hi)};
}

template <bool Stream = false>
TESSERA_FN WrVec wr_load(const void* p, u64 off, bool bf16) {
    if (bf16) {
        uint4 r = wr_ld<uint4, u16, Stream>(p, off);
        return {wr_unpack4(make_uint2(r.x, r.y)), wr_unpack4(make_uint2(r.z, r.w))};
    }
    return {wr_ld<float4, float, Stream>(p, off), wr_ld<float4, float, Stream>(p, off + 4u)};
}

TESSERA_FN WrVec wr_load_ro(const void* p, u64 off, bool bf16) {
    if (bf16) {
        uint4 r = wr_ldg<uint4, u16>(p, off);
        return {wr_unpack4(make_uint2(r.x, r.y)), wr_unpack4(make_uint2(r.z, r.w))};
    }
    return {wr_ldg<float4, float>(p, off), wr_ldg<float4, float>(p, off + 4u)};
}

template <bool Stream = false>
TESSERA_FN void wr_store(void* p, u64 off, WrVec v, bool bf16) {
    if (bf16) {
        uint4 pk = make_uint4(
            prim::to_bf16x2(v.lo.x, v.lo.y),
            prim::to_bf16x2(v.lo.z, v.lo.w),
            prim::to_bf16x2(v.hi.x, v.hi.y),
            prim::to_bf16x2(v.hi.z, v.hi.w)
        );
        wr_st<uint4, u16, Stream>(p, off, pk);
    } else {
        wr_st<float4, float, Stream>(p, off, v.lo);
        wr_st<float4, float, Stream>(p, off + 4u, v.hi);
    }
}
#else
using WrVec = float4;

TESSERA_FN WrVec wr_zero() {
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

TESSERA_FN float wr_sq(WrVec v) {
    return wr_sq4(v);
}

TESSERA_FN WrVec wr_fma(WrVec a, float s, WrVec b) {
    return wr_fma4(a, s, b);
}

template <bool Stream = false>
TESSERA_FN WrVec wr_load(const void* p, u64 off, bool bf16) {
    return wr_load4<Stream>(p, off, bf16);
}

TESSERA_FN WrVec wr_load_ro(const void* p, u64 off, bool bf16) {
    return wr_load4_ro(p, off, bf16);
}

template <bool Stream = false>
TESSERA_FN void wr_store(void* p, u64 off, WrVec v, bool bf16) {
    wr_store4<Stream>(p, off, v, bf16);
}
#endif

TESSERA_FN void wr_load_read_smem(const void* logit, u32 n, bool bf16, float* sm_rw) {
    if (threadIdx.x < n) {
        sm_rw[threadIdx.x] = wr_sig(wr_scalar(logit, threadIdx.x, bf16));
    }
}

TESSERA_FN void wr_load_write_smem(
    const void* w_logit, const void* r_logit, u32 n, float w_scale, float max_forget,
    bool wb, bool rb, float* sm_ww, float* sm_ret
) {
    if (threadIdx.x < n) {
        u32 s = threadIdx.x;
        sm_ww[s] = w_scale * wr_sig(wr_scalar(w_logit, s, wb));
        sm_ret[s] = 1.0f - max_forget * wr_sig(-wr_scalar(r_logit, s, rb));
    }
}

struct WrDual {
    WrVec a;
    WrVec b;
};

#if WR_VEC == 8u
template <bool HasRead, bool Dual>
TESSERA_FN u32 wr_bf16_pair(
    u32 uw, u32 sw, float ws, float rs, bool emit, float ra, float rb,
    float& a0, float& a1, float& b0, float& b1
) {
    float n0 = fmaf(__uint_as_float(sw << 16u), rs, __uint_as_float(uw << 16u) * ws);
    float n1 = fmaf(__uint_as_float(sw & 0xFFFF0000u), rs, __uint_as_float(uw & 0xFFFF0000u) * ws);
    u32 pk = 0u;
    if (emit) {
        pk = prim::to_bf16x2(n0, n1);
        n0 = __uint_as_float(pk << 16u);
        n1 = __uint_as_float(pk & 0xFFFF0000u);
    }
    if constexpr (HasRead) {
        a0 = fmaf(n0, ra, a0);
        a1 = fmaf(n1, ra, a1);
        if constexpr (Dual) {
            b0 = fmaf(n0, rb, b0);
            b1 = fmaf(n1, rb, b1);
        }
    }
    return pk;
}

template <bool HasRead, bool Dual>
TESSERA_FN void wr_bf16_apply(
    uint4 u, uint4 st, void* dst, u64 off, bool emit,
    float ws, float rs, float ra, float rb, WrVec& a, WrVec& b
) {
    u32 p0 = wr_bf16_pair<HasRead, Dual>(u.x, st.x, ws, rs, emit, ra, rb, a.lo.x, a.lo.y, b.lo.x, b.lo.y);
    u32 p1 = wr_bf16_pair<HasRead, Dual>(u.y, st.y, ws, rs, emit, ra, rb, a.lo.z, a.lo.w, b.lo.z, b.lo.w);
    u32 p2 = wr_bf16_pair<HasRead, Dual>(u.z, st.z, ws, rs, emit, ra, rb, a.hi.x, a.hi.y, b.hi.x, b.hi.y);
    u32 p3 = wr_bf16_pair<HasRead, Dual>(u.w, st.w, ws, rs, emit, ra, rb, a.hi.z, a.hi.w, b.hi.z, b.hi.w);
    if (emit) wr_st<uint4, u16, true>(dst, off, make_uint4(p0, p1, p2, p3));
}

template <bool Dual>
TESSERA_FN void wr_bf16_acc(uint4 st, float ra, float rb, WrVec& a, WrVec& b) {
    WrVec v = {wr_unpack4(make_uint2(st.x, st.y)), wr_unpack4(make_uint2(st.z, st.w))};
    a = wr_fma(v, ra, a);
    if constexpr (Dual) b = wr_fma(v, rb, b);
}
#else
template <bool HasRead, bool Dual>
TESSERA_FN void wr_f32_apply(
    float4 u, float4 st, void* dst, u64 off, bool emit,
    float ws, float rs, float ra, float rb, float4& a, float4& b
) {
    float4 ns = make_float4(
        fmaf(st.x, rs, u.x * ws), fmaf(st.y, rs, u.y * ws),
        fmaf(st.z, rs, u.z * ws), fmaf(st.w, rs, u.w * ws)
    );
    if (emit) wr_st<float4, float, true>(dst, off, ns);
    if constexpr (HasRead) a = wr_fma4(ns, ra, a);
    if constexpr (Dual) b = wr_fma4(ns, rb, b);
}
#endif

template <bool Dual, bool FastS3 = true>
TESSERA_FN WrDual wr_mix_streams(
    const void* s_row, u32 off, u32 dim, u32 s_cnt,
    bool sb, const float* rwa, const float* rwb
) {
    WrVec acc_a = wr_zero();
    WrVec acc_b = wr_zero();
#if WR_VEC == 8u
    if (sb) {
        if constexpr (FastS3) {
            if (s_cnt == 3u) {
                u64 o0 = u64(off), o1 = o0 + u64(dim), o2 = o0 + 2ull * u64(dim);
                uint4 s0 = wr_ld<uint4, u16, true>(s_row, o0);
                uint4 s1 = wr_ld<uint4, u16, true>(s_row, o1);
                uint4 s2 = wr_ld<uint4, u16, true>(s_row, o2);
                wr_bf16_acc<Dual>(s0, rwa[0], Dual ? rwb[0] : 0.0f, acc_a, acc_b);
                wr_bf16_acc<Dual>(s1, rwa[1], Dual ? rwb[1] : 0.0f, acc_a, acc_b);
                wr_bf16_acc<Dual>(s2, rwa[2], Dual ? rwb[2] : 0.0f, acc_a, acc_b);
                return {acc_a, acc_b};
            }
        }
        u64 so = u64(off);
#pragma unroll 1
        for (u32 s = 0u; s < s_cnt; s++, so += u64(dim)) {
            uint4 st = wr_ld<uint4, u16, true>(s_row, so);
            wr_bf16_acc<Dual>(st, rwa[s], Dual ? rwb[s] : 0.0f, acc_a, acc_b);
        }
        return {acc_a, acc_b};
    }
#else
    if constexpr (FastS3) {
        if (!sb && s_cnt == 3u) {
            u64 o0 = u64(off), o1 = o0 + u64(dim), o2 = o0 + 2ull * u64(dim);
            float4 s0 = wr_ld<float4, float, true>(s_row, o0);
            float4 s1 = wr_ld<float4, float, true>(s_row, o1);
            float4 s2 = wr_ld<float4, float, true>(s_row, o2);
            acc_a = wr_fma4(s2, rwa[2], wr_fma4(s1, rwa[1], wr_fma4(s0, rwa[0], acc_a)));
            if constexpr (Dual) {
                acc_b = wr_fma4(s2, rwb[2], wr_fma4(s1, rwb[1], wr_fma4(s0, rwb[0], acc_b)));
            }
            return {acc_a, acc_b};
        }
    }
#endif
    u64 so = u64(off);
#pragma unroll 1
    for (u32 s = 0u; s < s_cnt; s++, so += u64(dim)) {
        WrVec v = wr_load<true>(s_row, so, sb);
        acc_a = wr_fma(v, rwa[s], acc_a);
        if constexpr (Dual) acc_b = wr_fma(v, rwb[s], acc_b);
    }
    return {acc_a, acc_b};
}

template <bool HasRead, bool Dual>
TESSERA_FN void wr_step4_gen(
    const void* s_row, const void* u_row, void* so_row,
    u32 off, u32 dim, u32 s_cnt, bool sb, bool ub, bool sob, bool emit_out,
    const float* ww, const float* ret, const float* rwa, const float* rwb,
    float4& acc_a, float4& acc_b
) {
    float4 u = wr_load4<true>(u_row, u64(off), ub);
    u64 so = u64(off);
#pragma unroll 1
    for (u32 s = 0u; s < s_cnt; s++, so += u64(dim)) {
        float4 st = wr_load4<true>(s_row, so, sb);
        float ws = ww[s];
        float rs = ret[s];
        float4 ns = make_float4(
            fmaf(st.x, rs, u.x * ws), fmaf(st.y, rs, u.y * ws),
            fmaf(st.z, rs, u.z * ws), fmaf(st.w, rs, u.w * ws)
        );
        if (emit_out) {
            if (sob) {
                uint2 pk = make_uint2(prim::to_bf16x2(ns.x, ns.y), prim::to_bf16x2(ns.z, ns.w));
                wr_st<uint2, u16, true>(so_row, so, pk);
                ns = wr_unpack4(pk);
            } else {
                wr_st<float4, float, true>(so_row, so, ns);
            }
        }
        if constexpr (HasRead) acc_a = wr_fma4(ns, rwa[s], acc_a);
        if constexpr (Dual) acc_b = wr_fma4(ns, rwb[s], acc_b);
    }
}

template <typename V, typename Elem, bool HasRead, bool Dual>
TESSERA_FN WrDual wr_write_s3(
    const void* s_row, void* so_row, V u_val, u32 off, u32 dim, bool emit_out,
    const float* ww, const float* ret, const float* rwa, const float* rwb
) {
    WrVec acc_a = wr_zero(), acc_b = wr_zero();
    u64 o0 = u64(off), o1 = o0 + u64(dim), o2 = o0 + 2ull * u64(dim);
    // Issue all stream loads before any store.
    V s0 = wr_ld<V, Elem, true>(s_row, o0);
    V s1 = wr_ld<V, Elem, true>(s_row, o1);
    V s2 = wr_ld<V, Elem, true>(s_row, o2);
    auto step = [&](V st, u64 o, u32 s) {
        float ra = HasRead ? rwa[s] : 0.0f;
        float rb = Dual ? rwb[s] : 0.0f;
#if WR_VEC == 8u
        wr_bf16_apply<HasRead, Dual>(u_val, st, so_row, o, emit_out, ww[s], ret[s], ra, rb, acc_a, acc_b);
#else
        wr_f32_apply<HasRead, Dual>(u_val, st, so_row, o, emit_out, ww[s], ret[s], ra, rb, acc_a, acc_b);
#endif
    };
    step(s0, o0, 0u);
    step(s1, o1, 1u);
    step(s2, o2, 2u);
    return {acc_a, acc_b};
}

template <bool HasRead, bool Dual, bool FastS3 = true>
TESSERA_FN WrDual wr_step_write(
    const void* s_row, const void* u_row, void* so_row,
    u32 off, u32 dim, u32 s_cnt, bool sb, bool ub, bool sob, bool emit_out,
    const float* ww, const float* ret, const float* rwa, const float* rwb
) {
    WrVec acc_a = wr_zero();
    WrVec acc_b = wr_zero();
#if WR_VEC == 8u
    if (sb && ub && (!emit_out || sob)) {
        uint4 u_raw = wr_ld<uint4, u16, true>(u_row, u64(off));
        if constexpr (FastS3) {
            if (s_cnt == 3u) {
                return wr_write_s3<uint4, u16, HasRead, Dual>(
                    s_row, so_row, u_raw, off, dim, emit_out, ww, ret, rwa, rwb
                );
            }
        }
        u64 so = u64(off);
#pragma unroll 1
        for (u32 s = 0u; s < s_cnt; s++, so += u64(dim)) {
            uint4 st = wr_ld<uint4, u16, true>(s_row, so);
            wr_bf16_apply<HasRead, Dual>(
                u_raw, st, so_row, so, emit_out, ww[s], ret[s],
                HasRead ? rwa[s] : 0.0f, Dual ? rwb[s] : 0.0f, acc_a, acc_b
            );
        }
        return {acc_a, acc_b};
    }
    wr_step4_gen<HasRead, Dual>(
        s_row, u_row, so_row, off, dim, s_cnt,
        sb, ub, sob, emit_out, ww, ret, rwa, rwb, acc_a.lo, acc_b.lo
    );
    wr_step4_gen<HasRead, Dual>(
        s_row, u_row, so_row, off + 4u, dim, s_cnt,
        sb, ub, sob, emit_out, ww, ret, rwa, rwb, acc_a.hi, acc_b.hi
    );
    return {acc_a, acc_b};
#else
    if constexpr (FastS3) {
        if (!sb && (!emit_out || !sob) && s_cnt == 3u) {
            float4 u = wr_load4<true>(u_row, u64(off), ub);
            return wr_write_s3<float4, float, HasRead, Dual>(
                s_row, so_row, u, off, dim, emit_out, ww, ret, rwa, rwb
            );
        }
    }
    wr_step4_gen<HasRead, Dual>(
        s_row, u_row, so_row, off, dim, s_cnt,
        sb, ub, sob, emit_out, ww, ret, rwa, rwb, acc_a, acc_b
    );
    return {acc_a, acc_b};
#endif
}

TESSERA_FN void wr_store_norm(
    void* o_row, const void* gain, u32 off, WrVec v, float inv, bool gb, bool ob
) {
    WrVec g = wr_load_ro(gain, u64(off), gb);
#if WR_VEC == 8u
    WrVec y = {wr_scale4(v.lo, inv, g.lo), wr_scale4(v.hi, inv, g.hi)};
#else
    WrVec y = wr_scale4(v, inv, g);
#endif
    wr_store<(WR_STREAM >= 2u)>(o_row, u64(off), y, ob);
}

template <bool Dual>
TESSERA_FN float2 wr_block_sum(float a, float b, float* red) {
#if defined(TESSERA_CUDA)
    constexpr u32 NW = WR_THREADS >> 5u;
    u32 lane = threadIdx.x & 31u, warp = threadIdx.x >> 5u;
    a = warp_sum(a);
    if constexpr (Dual) b = warp_sum(b);
    if constexpr (NW == 1u) return make_float2(a, b);
    if (lane == 0u) {
        red[warp] = a;
        if constexpr (Dual) red[NW + warp] = b;
    }
    prim::block_sync();
    float sa = 0.0f, sb = 0.0f;
#pragma unroll
    for (u32 w = 0u; w < NW; w++) {
        sa += red[w];
        if constexpr (Dual) sb += red[NW + w];
    }
    return make_float2(sa, sb);
#else
    float sa = block_sum(a, red);
    float sb = 0.0f;
    if constexpr (Dual) sb = block_sum(b, red);
    return make_float2(sa, sb);
#endif
}

struct WrRow {
    u32 d_vec;
    u64 row_u;
    const void* s_row;
    const void* u_row;
    void* so_row;
    bool sb;
    bool ub;
    bool sob;
    bool emit;
};

template <bool HasWrite, bool Dual>
TESSERA_FN WrRow wr_init_row(
    const void* streams, const void* upd, const void* w_logit, const void* r_logit,
    const void* read_a, const void* read_b, void* streams_out,
    u32 row, u32 s_cnt, u32 dim, float w_scale, float max_forget,
    u32 emit_out, u32 mask, float* rwa, float* rwb, float* ww, float* ret
) {
    bool sb = (mask & 1u) != 0u;
    bool ub = HasWrite && ((mask >> 1u) & 1u) != 0u;
    bool sob = HasWrite && ((mask >> (Dual ? 10u : 7u)) & 1u) != 0u;
    bool emit = HasWrite && (emit_out != 0u);

    wr_load_read_smem(read_a, s_cnt, ((mask >> (HasWrite ? 4u : 1u)) & 1u) != 0u, rwa);
    if constexpr (Dual) {
        wr_load_read_smem(read_b, s_cnt, ((mask >> 6u) & 1u) != 0u, rwb);
    }
    if constexpr (HasWrite) {
        wr_load_write_smem(
            w_logit, r_logit, s_cnt, w_scale, max_forget,
            ((mask >> 2u) & 1u) != 0u, ((mask >> 3u) & 1u) != 0u, ww, ret
        );
    }
    prim::block_sync();

    u64 row_u = u64(row) * u64(dim);
    u64 row_s = row_u * u64(s_cnt);
    return {
        dim >> WR_VEC_SHIFT,
        row_u,
        wr_row_cptr(streams, row_s, sb),
        HasWrite ? wr_row_cptr(upd, row_u, ub) : nullptr,
        emit ? wr_row_ptr(streams_out, row_s, sob) : nullptr,
        sb,
        ub,
        sob,
        emit,
    };
}

template <bool HasWrite, bool Dual, bool FastS3 = true>
TESSERA_FN WrDual wr_eval_row(
    const WrRow& r, u32 off, u32 dim, u32 s_cnt, bool do_emit,
    const float* ww, const float* ret, const float* rwa, const float* rwb
) {
    if constexpr (HasWrite) {
        return wr_step_write<true, Dual, FastS3>(
            r.s_row, r.u_row, r.so_row, off, dim, s_cnt,
            r.sb, r.ub, r.sob, do_emit, ww, ret, rwa, rwb
        );
    }
    return wr_mix_streams<Dual, FastS3>(r.s_row, off, dim, s_cnt, r.sb, rwa, rwb);
}

}  // namespace

#endif
#endif
