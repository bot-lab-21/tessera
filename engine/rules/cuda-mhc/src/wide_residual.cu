// Fused multi-stream wide-residual CUDA and ROCm kernels.

#include <tessera/1/core>
#include <tessera/1/whole>
#include "wide_common.cuh"

using namespace tessera;

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

#if !defined(WR_CACHE_SLOTS)
#define WR_CACHE_SLOTS 3u
#endif

#if defined(TESSERA_CUDA)
#define WR_REG_CACHE (WR_CACHE_SLOTS == 1u || (WR_VEC == 4u && WR_CACHE_SLOTS == 2u))
#else
#define WR_REG_CACHE 0
#endif

namespace {

#if WR_CACHE_SLOTS > 0
TESSERA_FN void wr_sm_put(float* sm_c, u32 k, u32 tid, WrVec v) {
    u32 b = k * (WR_VEC * WR_THREADS) + tid;
#if WR_VEC == 8u
    sm_c[b] = v.lo.x; sm_c[b + WR_THREADS] = v.lo.y;
    sm_c[b + 2u * WR_THREADS] = v.lo.z; sm_c[b + 3u * WR_THREADS] = v.lo.w;
    sm_c[b + 4u * WR_THREADS] = v.hi.x; sm_c[b + 5u * WR_THREADS] = v.hi.y;
    sm_c[b + 6u * WR_THREADS] = v.hi.z; sm_c[b + 7u * WR_THREADS] = v.hi.w;
#else
    sm_c[b] = v.x; sm_c[b + WR_THREADS] = v.y;
    sm_c[b + 2u * WR_THREADS] = v.z; sm_c[b + 3u * WR_THREADS] = v.w;
#endif
}

TESSERA_FN WrVec wr_sm_get(const float* sm_c, u32 k, u32 tid) {
    u32 b = k * (WR_VEC * WR_THREADS) + tid;
#if WR_VEC == 8u
    return {
        make_float4(sm_c[b], sm_c[b + WR_THREADS], sm_c[b + 2u * WR_THREADS], sm_c[b + 3u * WR_THREADS]),
        make_float4(sm_c[b + 4u * WR_THREADS], sm_c[b + 5u * WR_THREADS], sm_c[b + 6u * WR_THREADS], sm_c[b + 7u * WR_THREADS]),
    };
#else
    return make_float4(sm_c[b], sm_c[b + WR_THREADS], sm_c[b + 2u * WR_THREADS], sm_c[b + 3u * WR_THREADS]);
#endif
}

template <bool UseSmem>
struct WrSlotCache {
    WrVec slot[WR_CACHE_SLOTS];
    TESSERA_FN WrSlotCache(float*, u32) {}
    TESSERA_FN void put(u32 k, WrVec v) { slot[k] = v; }
    TESSERA_FN WrVec get(u32 k) const { return slot[k]; }
};

template <>
struct WrSlotCache<true> {
    float* sm_c;
    u32 tid;
    TESSERA_FN WrSlotCache(float* s, u32 t) : sm_c(s), tid(t) {}
    TESSERA_FN void put(u32 k, WrVec v) { wr_sm_put(sm_c, k, tid, v); }
    TESSERA_FN WrVec get(u32 k) const { return wr_sm_get(sm_c, k, tid); }
};

template <bool Unroll, typename Fn>
TESSERA_FN void wr_for_slots(Fn&& fn) {
    if constexpr (Unroll) {
#pragma unroll
        for (u32 k = 0u; k < WR_CACHE_SLOTS; k++) {
            fn(k);
        }
    } else {
#pragma unroll 1
        for (u32 k = 0u; k < WR_CACHE_SLOTS; k++) {
            fn(k);
        }
    }
}
#endif

template <bool HasWrite, bool UseSmem>
TESSERA_FN void wr_norm_body(
    const void* streams, const void* upd, const void* w_logit, const void* r_logit,
    const void* read_logit, const void* gain, void* out, void* streams_out,
    float* sm_c, u32 rows, u32 s_cnt, u32 dim, float w_scale, float max_forget, float eps,
    u32 emit_out, u32 mask
) {
    u32 row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    __shared__ float rw[WR_MAX_STREAMS];
    __shared__ float ww[WR_MAX_STREAMS];
    __shared__ float ret[WR_MAX_STREAMS];
    WrRow r = wr_init_row<HasWrite, false>(
        streams, upd, w_logit, r_logit, read_logit, nullptr, streams_out,
        row, s_cnt, dim, w_scale, max_forget, emit_out, mask, rw, nullptr, ww, ret
    );
    __shared__ float sm[WR_THREADS / 32u];
    float ss = 0.0f;
    auto eval_vec = [&](u32 off, bool do_emit) -> WrVec {
        return wr_eval_row<HasWrite, false, true>(
            r, off, dim, s_cnt, do_emit, ww, ret, rw, nullptr
        ).a;
    };
    constexpr bool FALLBACK_S3 = (WR_CACHE_SLOTS == 0);
    auto eval_fb = [&](u32 off, bool do_emit) -> WrVec {
        return wr_eval_row<HasWrite, false, FALLBACK_S3>(
            r, off, dim, s_cnt, do_emit, ww, ret, rw, nullptr
        ).a;
    };

    auto inv_rms = [&]() -> float {
        return rsqrtf(wr_block_sum<false>(ss, 0.0f, sm).x / float(dim) + eps);
    };
    auto store_norm = [&](u32 off, WrVec v, float inv) {
        bool gb = ((mask >> (HasWrite ? 5u : 2u)) & 1u) != 0u;
        bool ob = ((mask >> (HasWrite ? 6u : 3u)) & 1u) != 0u;
        wr_store_norm(wr_row_ptr(out, r.row_u, ob), gain, off, v, inv, gb, ob);
    };

#if defined(TESSERA_CUDA) && WR_CACHE_SLOTS == 1
    (void)sm_c;
    if (r.d_vec <= WR_THREADS) {
        WrVec v = wr_zero();
        if (tid < r.d_vec) {
            v = eval_vec(tid << WR_VEC_SHIFT, r.emit);
            ss = wr_sq(v);
        }
        float inv = inv_rms();
        if (tid < r.d_vec) store_norm(tid << WR_VEC_SHIFT, v, inv);
        return;
    }
#elif WR_CACHE_SLOTS > 0
    if (r.d_vec <= WR_THREADS * WR_CACHE_SLOTS) {
        WrSlotCache<UseSmem> cache(sm_c, tid);
        wr_for_slots<!UseSmem>([&](u32 k) {
            u32 j = tid + k * WR_THREADS;
            if (j < r.d_vec) {
                WrVec v = eval_vec(j << WR_VEC_SHIFT, r.emit);
                cache.put(k, v);
                ss += wr_sq(v);
            }
        });
        float inv = inv_rms();
        wr_for_slots<!UseSmem>([&](u32 k) {
            u32 j = tid + k * WR_THREADS;
            if (j < r.d_vec) store_norm(j << WR_VEC_SHIFT, cache.get(k), inv);
        });
        return;
    }
#else
    (void)sm_c;
#endif

#pragma unroll 1
    for (u32 j = tid; j < r.d_vec; j += WR_THREADS) {
        ss += wr_sq(eval_fb(j << WR_VEC_SHIFT, r.emit));
    }
    float inv = inv_rms();
#pragma unroll 1
    for (u32 j = tid; j < r.d_vec; j += WR_THREADS) {
        u32 off = j << WR_VEC_SHIFT;
        WrVec v = r.emit
            ? wr_mix_streams<false, FALLBACK_S3>(r.so_row, off, dim, s_cnt, r.sob, rw, nullptr).a
            : eval_fb(off, false);
        store_norm(off, v, inv);
    }
}

TESSERA_FN void wr_read_body(
    const void* streams, const void* read_logit, void* out,
    u32 rows, u32 s_cnt, u32 dim, u32 mask
) {
    u32 row = blockIdx.y, j = blockIdx.x * WR_THREADS + threadIdx.x;
    u32 d_vec = dim >> WR_VEC_SHIFT;
    if (row >= rows) return;
    __shared__ float rw[WR_MAX_STREAMS];
    wr_load_read_smem(read_logit, s_cnt, ((mask >> 1u) & 1u) != 0u, rw);
    prim::block_sync();
    if (j >= d_vec) return;
    bool sb = (mask & 1u) != 0u;
    bool ob = ((mask >> 2u) & 1u) != 0u;
    u64 row_u = u64(row) * u64(dim);
    u32 off = j << WR_VEC_SHIFT;
    const void* s_row = wr_row_cptr(streams, row_u * u64(s_cnt), sb);
    WrVec v = wr_mix_streams<false>(s_row, off, dim, s_cnt, sb, rw, nullptr).a;
    wr_store<(WR_STREAM >= 2u)>(wr_row_ptr(out, row_u, ob), u64(off), v, ob);
}

TESSERA_FN void wr_write_body(
    const void* streams, const void* upd, const void* w_logit, const void* r_logit, void* out,
    u32 rows, u32 s_cnt, u32 dim, float w_scale, float max_forget, u32 mask
) {
    u32 row = blockIdx.y, j = blockIdx.x * WR_THREADS + threadIdx.x;
    u32 d_vec = dim >> WR_VEC_SHIFT;
    if (row >= rows) return;
    __shared__ float ww[WR_MAX_STREAMS];
    __shared__ float ret[WR_MAX_STREAMS];
    wr_load_write_smem(
        w_logit, r_logit, s_cnt, w_scale, max_forget,
        ((mask >> 2u) & 1u) != 0u, ((mask >> 3u) & 1u) != 0u, ww, ret
    );
    prim::block_sync();
    if (j >= d_vec) return;
    bool sb = (mask & 1u) != 0u;
    bool ub = ((mask >> 1u) & 1u) != 0u;
    bool sob = ((mask >> 4u) & 1u) != 0u;
    u64 row_u = u64(row) * u64(dim);
    u64 row_s = row_u * u64(s_cnt);
    (void)wr_step_write<false, false>(
        wr_row_cptr(streams, row_s, sb), wr_row_cptr(upd, row_u, ub), wr_row_ptr(out, row_s, sob),
        j << WR_VEC_SHIFT, dim, s_cnt, sb, ub, sob, true, ww, ret, nullptr, nullptr
    );
}

#if defined(TESSERA_CUDA)
TESSERA_FN void wr_norm2_body(
    const void* streams, const void* upd, const void* w_logit, const void* r_logit,
    const void* read_a, const void* gain_a, const void* read_b, const void* gain_b,
    void* out_a, void* out_b, void* streams_out, float* sm_dyn,
    u32 rows, u32 s_cnt, u32 dim, float w_scale, float max_forget,
    float eps_a, float eps_b, u32 emit_out, u32 mask
) {
    u32 row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;

    constexpr u32 CACHE_FLOATS =
        (WR_CACHE_SLOTS > 0u && !WR_REG_CACHE) ? (WR_CACHE_SLOTS * WR_VEC * WR_THREADS) : 0u;
    float* sm_c0 = sm_dyn;
    float* sm_c1 = sm_c0 + CACHE_FLOATS;
    float* rwa = sm_c1 + CACHE_FLOATS;
    float* rwb = rwa + WR_MAX_STREAMS;
    float* ww = rwb + WR_MAX_STREAMS;
    float* ret = ww + WR_MAX_STREAMS;
    float* red = ret + WR_MAX_STREAMS;

    WrRow r = wr_init_row<true, true>(
        streams, upd, w_logit, r_logit, read_a, read_b, streams_out,
        row, s_cnt, dim, w_scale, max_forget, emit_out, mask, rwa, rwb, ww, ret
    );
    float ssa = 0.0f, ssb = 0.0f;
    auto finish_pair = [&](u32 off, WrDual v, float2 inv) {
        bool ob_a = ((mask >> 9u) & 1u) != 0u;
        bool ob_b = ((mask >> 8u) & 1u) != 0u;
        wr_store_norm(
            wr_row_ptr(out_a, r.row_u, ob_a), gain_a, off, v.a, inv.x,
            ((mask >> 5u) & 1u) != 0u, ob_a
        );
        wr_store_norm(
            wr_row_ptr(out_b, r.row_u, ob_b), gain_b, off, v.b, inv.y,
            ((mask >> 7u) & 1u) != 0u, ob_b
        );
    };

#if WR_CACHE_SLOTS == 1
    if (r.d_vec <= WR_THREADS) {
        WrDual v = {wr_zero(), wr_zero()};
        if (tid < r.d_vec) {
            v = wr_eval_row<true, true, true>(
                r, tid << WR_VEC_SHIFT, dim, s_cnt, r.emit, ww, ret, rwa, rwb
            );
            ssa = wr_sq(v.a);
            ssb = wr_sq(v.b);
        }
        float2 tot = wr_block_sum<true>(ssa, ssb, red);
        float2 inv = make_float2(
            rsqrtf(tot.x / float(dim) + eps_a),
            rsqrtf(tot.y / float(dim) + eps_b)
        );
        if (tid < r.d_vec) finish_pair(tid << WR_VEC_SHIFT, v, inv);
        return;
    }
#elif WR_CACHE_SLOTS > 1
    if (r.d_vec <= WR_THREADS * WR_CACHE_SLOTS) {
        constexpr bool USE_SMEM = !WR_REG_CACHE;
        WrSlotCache<USE_SMEM> c0(sm_c0, tid);
        WrSlotCache<USE_SMEM> c1(sm_c1, tid);
        wr_for_slots<!USE_SMEM>([&](u32 k) {
            u32 j = tid + k * WR_THREADS;
            if (j < r.d_vec) {
                WrDual v = wr_eval_row<true, true, true>(
                    r, j << WR_VEC_SHIFT, dim, s_cnt, r.emit, ww, ret, rwa, rwb
                );
                c0.put(k, v.a);
                c1.put(k, v.b);
                ssa += wr_sq(v.a);
                ssb += wr_sq(v.b);
            }
        });
        float2 tot = wr_block_sum<true>(ssa, ssb, red);
        float2 inv = make_float2(
            rsqrtf(tot.x / float(dim) + eps_a),
            rsqrtf(tot.y / float(dim) + eps_b)
        );
        wr_for_slots<!USE_SMEM>([&](u32 k) {
            u32 j = tid + k * WR_THREADS;
            if (j < r.d_vec) finish_pair(j << WR_VEC_SHIFT, {c0.get(k), c1.get(k)}, inv);
        });
        return;
    }
#endif

    constexpr bool FALLBACK_S3 = (WR_CACHE_SLOTS == 0);
#pragma unroll 1
    for (u32 j = tid; j < r.d_vec; j += WR_THREADS) {
        WrDual v = wr_eval_row<true, true, FALLBACK_S3>(
            r, j << WR_VEC_SHIFT, dim, s_cnt, r.emit, ww, ret, rwa, rwb
        );
        ssa += wr_sq(v.a);
        ssb += wr_sq(v.b);
    }
    float2 tot = wr_block_sum<true>(ssa, ssb, red);
    float2 inv = make_float2(
        rsqrtf(tot.x / float(dim) + eps_a),
        rsqrtf(tot.y / float(dim) + eps_b)
    );
#pragma unroll 1
    for (u32 j = tid; j < r.d_vec; j += WR_THREADS) {
        u32 off = j << WR_VEC_SHIFT;
        WrDual v = r.emit
            ? wr_mix_streams<true, FALLBACK_S3>(r.so_row, off, dim, s_cnt, r.sob, rwa, rwb)
            : wr_eval_row<true, true, FALLBACK_S3>(
                r, off, dim, s_cnt, false, ww, ret, rwa, rwb
            );
        finish_pair(off, v, inv);
    }
}
#endif

}  // namespace

#if defined(TESSERA_CUDA)
#define WR_BOUNDS __launch_bounds__(WR_THREADS)
#define WR_ENTER() TESSERA_PDL()
#define WR_READ_SYM tessera_wide_read
#define WR_READ_NORM_SYM tessera_wide_read_norm
#define WR_WRITE_SYM tessera_wide_write
#define WR_WR_NORM_SYM tessera_wide_write_read_norm
#elif defined(TESSERA_HIP)
#if defined(ROCM_WR_WAVES)
#define WR_BOUNDS __launch_bounds__(WR_THREADS) __attribute__((amdgpu_waves_per_eu(ROCM_WR_WAVES, 16)))
#else
#define WR_BOUNDS __launch_bounds__(WR_THREADS)
#endif
#define WR_ENTER() ((void)0)
#define WR_READ_SYM rocm_wide_read
#define WR_READ_NORM_SYM rocm_wide_read_norm
#define WR_WRITE_SYM rocm_wide_write
#define WR_WR_NORM_SYM rocm_wide_wr_norm
#endif

// Weighted sum across wide-residual streams.
extern "C" __global__ WR_BOUNDS void WR_READ_SYM(
    const void* streams, const void* read_logit, void* out,
    u32 rows, u32 s_cnt, u32 dim, u32 mask
) {
    WR_ENTER();
    wr_read_body(streams, read_logit, out, rows, s_cnt, dim, mask);
}

// Fused wide-residual stream read and RMSNorm.
extern "C" __global__ WR_BOUNDS void WR_READ_NORM_SYM(
    const void* streams, const void* read_logit, const void* gain, void* out,
    u32 rows, u32 s_cnt, u32 dim, float eps, u32 mask
) {
    WR_ENTER();
#if defined(TESSERA_CUDA) && WR_CACHE_SLOTS > 0 && !WR_REG_CACHE
    extern __shared__ float sm_dyn[];
    constexpr bool USE_SMEM = true;
    float* sm_ptr = sm_dyn;
#else
    constexpr bool USE_SMEM = false;
    float* sm_ptr = nullptr;
#endif
    wr_norm_body<false, USE_SMEM>(
        streams, nullptr, nullptr, nullptr, read_logit, gain, out, nullptr, sm_ptr,
        rows, s_cnt, dim, 0.0f, 0.0f, eps, 0u, mask
    );
}

// Gated wide-residual stream retention and update write.
extern "C" __global__ WR_BOUNDS void WR_WRITE_SYM(
    const void* streams, const void* upd, const void* w_logit, const void* r_logit, void* out,
    u32 rows, u32 s_cnt, u32 dim, float w_scale, float max_forget, u32 mask
) {
    WR_ENTER();
    wr_write_body(streams, upd, w_logit, r_logit, out, rows, s_cnt, dim, w_scale, max_forget, mask);
}

// Fused wide-residual write, next-sublayer read, and RMSNorm.
extern "C" __global__ WR_BOUNDS void WR_WR_NORM_SYM(
    const void* streams, const void* upd, const void* w_logit, const void* r_logit,
    const void* read_logit, const void* gain, void* out_norm, void* streams_out,
    u32 rows, u32 s_cnt, u32 dim, float w_scale, float max_forget, float eps,
    u32 emit_out, u32 mask
) {
    WR_ENTER();
#if defined(TESSERA_CUDA) && WR_CACHE_SLOTS > 0 && !WR_REG_CACHE
    extern __shared__ float sm_dyn[];
    constexpr bool USE_SMEM = true;
    float* sm_ptr = sm_dyn;
#elif defined(TESSERA_HIP) && WR_CACHE_SLOTS > 0
    __shared__ float sm_c[WR_CACHE_SLOTS * WR_VEC * WR_THREADS];
    constexpr bool USE_SMEM = true;
    float* sm_ptr = sm_c;
#else
    constexpr bool USE_SMEM = false;
    float* sm_ptr = nullptr;
#endif
    wr_norm_body<true, USE_SMEM>(
        streams, upd, w_logit, r_logit, read_logit, gain, out_norm, streams_out, sm_ptr,
        rows, s_cnt, dim, w_scale, max_forget, eps, emit_out, mask
    );
}

#if defined(TESSERA_CUDA)
// Fused wide-residual write and two sibling read-RMSNorm outputs.
extern "C" __global__ WR_BOUNDS void tessera_wide_wr2_norm(
    const void* streams, const void* upd, const void* w_logit, const void* r_logit,
    const void* read_a, const void* gain_a, const void* read_b, const void* gain_b,
    void* out_a, void* out_b, void* streams_out,
    u32 rows, u32 s_cnt, u32 dim, float w_scale, float max_forget,
    float eps_a, float eps_b, u32 emit_out, u32 mask
) {
    WR_ENTER();
    extern __shared__ float sm_dyn[];
    wr_norm2_body(
        streams, upd, w_logit, r_logit, read_a, gain_a, read_b, gain_b,
        out_a, out_b, streams_out, sm_dyn,
        rows, s_cnt, dim, w_scale, max_forget, eps_a, eps_b, emit_out, mask
    );
}
#endif

#endif
