// Fused wide-residual stream read/write, RMSNorm, and Blackwell MXFP8 prep.

#include <tessera/1/core>
#include <tessera/1/whole>
#include <tessera/1/mma>
#include <tessera/1/matmul>
#include "wide_common.cuh"

using namespace tessera;

#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

#ifndef WMX_SLOTS
#define WMX_SLOTS 1u
#endif

#ifndef WMX_KEEP_NORM
#define WMX_KEEP_NORM 1
#endif

#define WMX_BOUNDS __launch_bounds__(WR_THREADS)

constexpr u32 WMX_NW = WR_THREADS >> 5u;

namespace {

// Uniformly quantizes and stores eight normalized values to MXFP8 prep.
TESSERA_FN void wmx_finish_mx8(
    void* out_mx8, void* out_norm, const void* gain,
    u32 rows, u32 dim, u32 row, u32 off, bool live,
    WrVec v, float inv, bool gb, bool ob
) {
    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (live) {
        WrVec g = wr_load_ro(gain, u64(off), gb);
        a = wr_scale4(v.lo, inv, g.lo);
        b = wr_scale4(v.hi, inv, g.hi);
        if (ob) {
            uint4 pk = make_uint4(
                prim::to_bf16x2(a.x, a.y), prim::to_bf16x2(a.z, a.w),
                prim::to_bf16x2(b.x, b.y), prim::to_bf16x2(b.z, b.w)
            );
#if WMX_KEEP_NORM
            wr_st<uint4, u16, (WR_STREAM >= 2u)>(out_norm, u64(row) * dim + off, pk);
#endif
            a = wr_unpack4(make_uint2(pk.x, pk.y));
            b = wr_unpack4(make_uint2(pk.z, pk.w));
        } else {
#if WMX_KEEP_NORM
            wr_st<float4, float, (WR_STREAM >= 2u)>(out_norm, u64(row) * dim + off, a);
            wr_st<float4, float, (WR_STREAM >= 2u)>(out_norm, u64(row) * dim + off + 4u, b);
#endif
        }
    }
#if !WMX_KEEP_NORM
    (void)out_norm;
#endif
    matmul::mx8_store8(out_mx8, rows, dim, row, off, live, a, b);
}

template <bool HasWrite, bool Dual>
TESSERA_FN void wmx_body(
    const void* streams, const void* upd, const void* w_logit, const void* r_logit,
    const void* read_a, const void* gain_a, const void* read_b, const void* gain_b,
    void* out_mx8, void* out_p, void* out_a, void* streams_out,
    u32 rows, u32 s_cnt, u32 dim, float w_scale, float max_forget,
    float eps_a, float eps_b, u32 emit_out, u32 mask
) {
    u32 row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    __shared__ float rwa[WR_MAX_STREAMS];
    __shared__ float rwb[WR_MAX_STREAMS];
    __shared__ float ww[WR_MAX_STREAMS];
    __shared__ float ret[WR_MAX_STREAMS];
    __shared__ float red[WMX_NW * (Dual ? 2u : 1u)];

    WrRow r = wr_init_row<HasWrite, Dual>(
        streams, upd, w_logit, r_logit, read_a, read_b, streams_out,
        row, s_cnt, dim, w_scale, max_forget, emit_out, mask, rwa, rwb, ww, ret
    );
    bool gb_a = ((mask >> (HasWrite ? 5u : 2u)) & 1u) != 0u;
    bool gb_b = Dual && ((mask >> 7u) & 1u) != 0u;
    bool ob_p = ((mask >> (Dual ? 8u : (HasWrite ? 6u : 3u))) & 1u) != 0u;
    bool ob_a = Dual && ((mask >> 9u) & 1u) != 0u;
    void* oa_row = Dual ? wr_row_ptr(out_a, r.row_u, ob_a) : nullptr;
    const void* gp = Dual ? gain_b : gain_a;
    bool gbp = Dual ? gb_b : gb_a;

    auto eval_vec = [&](u32 off, bool do_emit) -> WrDual {
        return wr_eval_row<HasWrite, Dual>(r, off, dim, s_cnt, do_emit, ww, ret, rwa, rwb);
    };

    auto emit_pair = [&](u32 off, bool live, WrDual v, float inv_a, float inv_b) {
        if constexpr (Dual) {
            if (live) wr_store_norm(oa_row, gain_a, off, v.a, inv_a, gb_a, ob_a);
            wmx_finish_mx8(out_mx8, out_p, gp, rows, dim, row, off, live, v.b, inv_b, gbp, ob_p);
        } else {
            wmx_finish_mx8(out_mx8, out_p, gp, rows, dim, row, off, live, v.a, inv_a, gbp, ob_p);
        }
    };

#if WMX_SLOTS == 1
    if (r.d_vec <= WR_THREADS) {
        bool live = tid < r.d_vec;
        WrDual v = live ? eval_vec(tid << 3u, r.emit) : WrDual{wr_zero(), wr_zero()};
        float ssa = live ? wr_sq(v.a) : 0.0f;
        float ssb = (Dual && live) ? wr_sq(v.b) : 0.0f;
        float2 tot = wr_block_sum<Dual>(ssa, ssb, red);
        float inv_a = rsqrtf(tot.x / float(dim) + eps_a);
        float inv_b = Dual ? rsqrtf(tot.y / float(dim) + eps_b) : 0.0f;
        emit_pair(tid << 3u, live, v, inv_a, inv_b);
        return;
    }
#endif
    u32 lim = ((r.d_vec + WR_THREADS - 1u) / WR_THREADS) * WR_THREADS;
    float ssa = 0.0f, ssb = 0.0f;
#pragma unroll 1
    for (u32 base = 0u; base < lim; base += WR_THREADS) {
        u32 j = base + tid;
        if (j < r.d_vec) {
            WrDual v = eval_vec(j << 3u, r.emit);
            ssa += wr_sq(v.a);
            if constexpr (Dual) ssb += wr_sq(v.b);
        }
    }
    float2 tot = wr_block_sum<Dual>(ssa, ssb, red);
    float inv_a = rsqrtf(tot.x / float(dim) + eps_a);
    float inv_b = Dual ? rsqrtf(tot.y / float(dim) + eps_b) : 0.0f;
#pragma unroll 1
    for (u32 base = 0u; base < lim; base += WR_THREADS) {
        u32 j = base + tid;
        bool live = j < r.d_vec;
        u32 off = j << 3u;
        WrDual v = {wr_zero(), wr_zero()};
        if (live) {
            v = r.emit
                ? wr_mix_streams<Dual>(r.so_row, off, dim, s_cnt, r.sob, rwa, rwb)
                : eval_vec(off, false);
        }
        emit_pair(off, live, v, inv_a, inv_b);
    }
}

}  // namespace

// Fused wide-residual stream read, RMSNorm, and MXFP8 prep.
extern "C" __global__ WMX_BOUNDS void tessera_wmx_read_norm(
    const void* streams, const void* read_logit, const void* gain,
    void* out_mx8, void* out_norm, u32 rows, u32 s_cnt, u32 dim, float eps, u32 mask
) {
    TESSERA_PDL();
    wmx_body<false, false>(
        streams, nullptr, nullptr, nullptr, read_logit, gain, nullptr, nullptr,
        out_mx8, out_norm, nullptr, nullptr, rows, s_cnt, dim, 0.0f, 0.0f, eps, 0.0f, 0u, mask
    );
}

// Fused wide-residual write, next read, RMSNorm, and MXFP8 prep.
extern "C" __global__ WMX_BOUNDS void tessera_wmx_wr_norm(
    const void* streams, const void* upd, const void* w_logit, const void* r_logit,
    const void* read_logit, const void* gain, void* out_mx8, void* out_norm, void* streams_out,
    u32 rows, u32 s_cnt, u32 dim, float w_scale, float max_forget, float eps,
    u32 emit_out, u32 mask
) {
    TESSERA_PDL();
    wmx_body<true, false>(
        streams, upd, w_logit, r_logit, read_logit, gain, nullptr, nullptr,
        out_mx8, out_norm, nullptr, streams_out,
        rows, s_cnt, dim, w_scale, max_forget, eps, 0.0f, emit_out, mask
    );
}

// Fused wide-residual write, sibling norm, and primary MXFP8 prep.
extern "C" __global__ WMX_BOUNDS void tessera_wmx_wr2_norm(
    const void* streams, const void* upd, const void* w_logit, const void* r_logit,
    const void* read_a, const void* gain_a, const void* read_b, const void* gain_b,
    void* out_mx8, void* out_b, void* out_a, void* streams_out,
    u32 rows, u32 s_cnt, u32 dim, float w_scale, float max_forget,
    float eps_a, float eps_b, u32 emit_out, u32 mask
) {
    TESSERA_PDL();
    wmx_body<true, true>(
        streams, upd, w_logit, r_logit, read_a, gain_a, read_b, gain_b,
        out_mx8, out_b, out_a, streams_out,
        rows, s_cnt, dim, w_scale, max_forget, eps_a, eps_b, emit_out, mask
    );
}

#endif
