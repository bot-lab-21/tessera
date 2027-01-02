// Decode pieces the dense and the row-form kernels share.

#include "relu2/common.cuh"
#include "rowset.cuh"
#if defined(TESSERA_CUDA)

namespace {
enum : u32 {
    R2_GROUPED = 1u << 0u, R2_X_BF16 = 1u << 1u, R2_HAS_SIGNS_IN = 1u << 2u,
    R2_SIGNS_IN_BF16 = 1u << 3u, R2_X_ROUND_BF16 = 1u << 4u, R2_BM4 = 1u << 8u,
    R2_ROW_DOWN = 1u << 11u, R2_ROW_ALL = 1u << 12u,
    R2_HAS_SIGNS_OUT = 1u << 1u, R2_SIGNS_OUT_BF16 = 1u << 2u, R2_OUT_BF16 = 1u << 3u,
    R2_MIX_W_BF16 = 1u << 6u, R2_DOWN_Y_BF16 = 1u << 7u,
};
// A row chunk: 128 activations, then its live map.
constexpr u32 R2_ROW_REC = 132u;
}  // namespace

#ifndef R2_DEC_MIX
#define R2_DEC_MIX 0
#endif
#if R2_DEC_MIX
#define R2_M_PASTE(n) m_##n
#define R2_M_NAME(n) R2_M_PASTE(n)
#define R2_DN_ENTRY(n) R2_ENTRY(R2_M_NAME(n))
#define R2_MIX_P , void* pick_buf, u32* cnt, const void* wts, u32 mix_k
#define R2_MIX_A , pick_buf, cnt, wts, mix_k
#define R2_DN_HEAD void* pick_buf, u32* cnt, const void* wts, u32 mix_k,
#define R2_SPLIT_MIX const void* wts, u32 mix_k,
#else
#define R2_DN_ENTRY(n) R2_ENTRY(n)
#define R2_MIX_P
#define R2_MIX_A
#define R2_DN_HEAD
#define R2_SPLIT_MIX
#endif

static __device__ __forceinline__ void r2_load4(const void* p, u64 off, bool bf16, float v[4]) {
    if (bf16) trellis::load_e4(reinterpret_cast<const u16*>(p) + off, v);
    else trellis::load_e4(reinterpret_cast<const float*>(p) + off, v);
}
static __device__ __forceinline__ void r2_store4(void* p, u64 off, bool bf16, float4 v) {
    if (bf16) trellis::store_e4(reinterpret_cast<u16*>(p) + off, v);
    else trellis::store_e4(reinterpret_cast<float*>(p) + off, v);
}

template <bool DUAL>
static __device__ __forceinline__ void r2_dn_zero(
    void* out, u32 rid, u32 out_dim, u32 ob0, bool has1, u32 lane, bool out_bf16) {
    float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    u64 rbase = u64(rid) * out_dim + (lane << 2u);
    r2_store4(out, rbase + (ob0 << 7u), out_bf16, z);
    if constexpr (DUAL) { if (has1) r2_store4(out, rbase + ((ob0 + 1u) << 7u), out_bf16, z); }
}

static __device__ __forceinline__ void r2_dn_scale(
    float v[4], const void* down_sv, const void* signs_out, u32 out_dim, u32 flags, u32 ob,
    u32 raw, u32 lane) {
    u32 base = (ob << 7u) + (lane << 2u);
    float sv[4];
    trellis::wht128(v, trellis::INV_SQRT128);
    r2_scale4<0>(down_sv, u64(raw) * out_dim + base, sv);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) v[i] *= sv[i];
    if ((flags & R2_HAS_SIGNS_OUT) != 0u) {
        float sg[4];
        r2_load4(signs_out, base, (flags & R2_SIGNS_OUT_BF16) != 0u, sg);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] *= sg[i];
    }
}

static __device__ __forceinline__ void r2_dn_epi(
    float v[4], const void* down_sv, const void* signs_out, void* out, u32 out_dim,
    u32 flags, u32 rid, u32 ob, u32 raw, u32 lane) {
    r2_dn_scale(v, down_sv, signs_out, out_dim, flags, ob, raw, lane);
    r2_store4(out, u64(rid) * out_dim + (ob << 7u) + (lane << 2u), (flags & R2_OUT_BF16) != 0u,
              make_float4(v[0], v[1], v[2], v[3]));
}

#if R2_DEC_MIX
template <bool BF16_BUF>
static __device__ __forceinline__ float4 r2_mix_ld4(const void* buf, u64 off, bool y_bf16) {
    if constexpr (BF16_BUF) {
        if (y_bf16) {
            uint2 b;
            asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
                         : "=r"(b.x), "=r"(b.y)
                         : "l"(reinterpret_cast<const u16*>(buf) + off));
            return make_float4(prim::from_bf16(u16(b.x)), prim::from_bf16(u16(b.x >> 16u)),
                               prim::from_bf16(u16(b.y)), prim::from_bf16(u16(b.y >> 16u)));
        }
    } else {
        (void)y_bf16;
    }
    return trellis::ld_cg_f4(reinterpret_cast<const float*>(buf) + off);
}

// Sums `mix_k` routed rows of one output block in order.
template <bool BF16_BUF>
static __device__ __forceinline__ void r2_mix_sum(
    const void* pick_buf, const void* wts, void* out, u32 out_dim, u32 mix_k, u32 flags, u32 ob,
    u32 tok, u32 lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.acquire.gpu;" ::: "memory");
#else
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
#endif
    u32 col = (ob << 7u) + (lane << 2u), row0 = tok * mix_k;
    bool w_bf16 = (flags & R2_MIX_W_BF16) != 0u;
    bool y_bf16 = BF16_BUF && ((flags & R2_DOWN_Y_BF16) != 0u);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (u32 ki = 0u; ki < mix_k; ki++) {
        u32 r = row0 + ki;
        float wt = w_bf16 ? prim::from_bf16(__ldg(reinterpret_cast<const u16*>(wts) + r))
                          : __ldg(reinterpret_cast<const float*>(wts) + r);
        float4 p = r2_mix_ld4<BF16_BUF>(pick_buf, u64(r) * out_dim + col, y_bf16);
        s0 = fmaf(p.x, wt, s0); s1 = fmaf(p.y, wt, s1);
        s2 = fmaf(p.z, wt, s2); s3 = fmaf(p.w, wt, s3);
    }
    r2_store4(out, u64(tok) * out_dim + col, (flags & R2_OUT_BF16) != 0u,
              make_float4(s0, s1, s2, s3));
}

// Publishes one row block and reduces when `mix_k` arrive.
template <bool BF16_BUF>
static __device__ __forceinline__ void r2_mix_arrive(
    const void* pick_buf, const void* wts, void* out, u32* cnt, u32 out_dim, u32 mix_k, u32 flags,
    u32 ob, u32 rid, u32 lane) {
    __syncwarp();
    u32 tok = rid / mix_k, done = 0u;
    if (lane == 0u) {
        u32 idx = tok * (out_dim >> 7u) + ob, old;
        asm volatile("atom.release.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(old) : "l"(cnt + idx) : "memory");
        done = (old + 1u == mix_k) ? 1u : 0u;
        if (done) prim::store_relaxed_gpu(cnt + idx, 0u);
    }
    if (__shfl_sync(0xFFFFFFFFu, done, 0) != 0u) {
        r2_mix_sum<BF16_BUF>(pick_buf, wts, out, out_dim, mix_k, flags, ob, tok, lane);
    }
}

template <bool BF16_BUF>
static __device__ __forceinline__ void r2_dn_mix(
    float v[4], const void* down_sv, const void* signs_out, void* pick_buf, u32 out_dim,
    u32 flags, u32 rid, u32 ob, u32 raw, u32 lane) {
    r2_dn_scale(v, down_sv, signs_out, out_dim, flags, ob, raw, lane);
    bool y_bf16 = (flags & R2_DOWN_Y_BF16) != 0u;
    if constexpr (!BF16_BUF) {
        if (y_bf16) {
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) v[i] = prim::round_bf16(v[i]);
        }
    }
    r2_store4(pick_buf, u64(rid) * out_dim + (ob << 7u) + (lane << 2u), BF16_BUF && y_bf16,
              make_float4(v[0], v[1], v[2], v[3]));
}
#endif

template <bool DUAL>
static __device__ __forceinline__ void r2_dn_off(
    void* out, u32 rid, u32 out_dim, u32 ob0, bool has1, u32 lane, u32 flags R2_MIX_P) {
#if R2_DEC_MIX
    r2_dn_zero<DUAL>(pick_buf, rid, out_dim, ob0, has1, lane, (flags & R2_DOWN_Y_BF16) != 0u);
    r2_mix_arrive<true>(pick_buf, wts, out, cnt, out_dim, mix_k, flags, ob0, rid, lane);
    if constexpr (DUAL) {
        if (has1) r2_mix_arrive<true>(pick_buf, wts, out, cnt, out_dim, mix_k, flags, ob0 + 1u, rid, lane);
    }
#else
    r2_dn_zero<DUAL>(out, rid, out_dim, ob0, has1, lane, (flags & R2_OUT_BF16) != 0u);
#endif
}

template <bool DUAL>
static __device__ __forceinline__ void r2_dn_finish(
    const float sm_out[2][8][128], const void* down_sv, const void* signs_out, void* out,
    u32 out_dim, u32 flags, u32 rid, u32 ob0, bool has1, u32 raw, u32 j, u32 lane R2_MIX_P) {
    float v0[4];
    trellis::load4(&sm_out[0][j][lane << 2u], v0);
#if R2_DEC_MIX
    r2_dn_mix<true>(v0, down_sv, signs_out, pick_buf, out_dim, flags, rid, ob0, raw, lane);
    if constexpr (DUAL) {
        if (has1) {
            float v1[4];
            trellis::load4(&sm_out[1][j][lane << 2u], v1);
            r2_dn_mix<true>(v1, down_sv, signs_out, pick_buf, out_dim, flags, rid, ob0 + 1u, raw, lane);
        }
    }
    r2_mix_arrive<true>(pick_buf, wts, out, cnt, out_dim, mix_k, flags, ob0, rid, lane);
    if constexpr (DUAL) {
        if (has1) r2_mix_arrive<true>(pick_buf, wts, out, cnt, out_dim, mix_k, flags, ob0 + 1u, rid, lane);
    }
#else
    r2_dn_epi(v0, down_sv, signs_out, out, out_dim, flags, rid, ob0, raw, lane);
    if constexpr (DUAL) {
        if (has1) {
            float v1[4];
            trellis::load4(&sm_out[1][j][lane << 2u], v1);
            r2_dn_epi(v1, down_sv, signs_out, out, out_dim, flags, rid, ob0 + 1u, raw, lane);
        }
    }
#endif
}

static __device__ __forceinline__ void r2_split_off(
    void* out, u32 total_rows, u32 slot, u32 out_dim, u32 ob, u32 lane, u32 flags R2_MIX_P) {
#if R2_DEC_MIX
    u32* mcnt = cnt + u64(total_rows) * (out_dim >> 7u);
    r2_dn_zero<false>(pick_buf, slot, out_dim, ob, false, lane, false);
    r2_mix_arrive<false>(pick_buf, wts, out, mcnt, out_dim, mix_k, flags, ob, slot, lane);
#else
    (void)total_rows;
    r2_dn_zero<false>(out, slot, out_dim, ob, false, lane, (flags & R2_OUT_BF16) != 0u);
#endif
}

static __device__ __forceinline__ void r2_split_epi(
    float v[4], const void* down_sv, const void* signs_out, void* out, u32 total_rows, u32 out_dim,
    u32 flags, u32 slot, u32 ob, u32 raw, u32 lane R2_MIX_P) {
#if R2_DEC_MIX
    u32* mcnt = cnt + u64(total_rows) * (out_dim >> 7u);
    r2_dn_mix<false>(v, down_sv, signs_out, pick_buf, out_dim, flags, slot, ob, raw, lane);
    r2_mix_arrive<false>(pick_buf, wts, out, mcnt, out_dim, mix_k, flags, ob, slot, lane);
#else
    (void)total_rows;
    r2_dn_epi(v, down_sv, signs_out, out, out_dim, flags, slot, ob, raw, lane);
#endif
}

// One lane's four scaled activations of chunk `c`.
static __device__ __forceinline__ void r2_up_act(
    float uv[4], const void* up_sv, const void* down_su, u32 ffn, u32 flags, u32 c, u32 raw,
    u32 lane, float a[4]) {
    u32 base = (c << 7u) + (lane << 2u);
    trellis::wht128(uv, trellis::INV_SQRT128);
    float usv[4], dsu[4];
    r2_scale4<1>(up_sv, u64(raw) * ffn + base, usv);
    r2_scale4<2>(down_su, u64(raw) * ffn + base, dsu);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) a[i] = r2_act(uv[i] * usv[i], flags) * dsu[i];
}

// Row form: each tile member's activations and live map.
static __device__ __forceinline__ void r2_up_rows(
    float uv[4], const void* up_sv, const void* down_su, u32* down_btab, u32 ffn, u32 flags,
    u32 c, u32 slot, u32 raw, u32 nr, const u32* mem, u32 j, u32 lane) {
    if (j >= nr) return;
    if ((flags & R2_GROUPED) != 0u) slot = mem[j];
    float a[4];
    r2_up_act(uv, up_sv, down_su, ffn, flags, c, raw, lane, a);
    u32* rec = down_btab + (u64(slot) * (ffn >> 7u) + c) * R2_ROW_REC;
    *reinterpret_cast<float4*>(rec + (lane << 2u)) = make_float4(a[0], a[1], a[2], a[3]);
    u32 live = 15u;
    if ((flags & R2_ROW_ALL) == 0u) {
        live = u32(a[0] != 0.0f) | (u32(a[1] != 0.0f) << 1u) | (u32(a[2] != 0.0f) << 2u) |
               (u32(a[3] != 0.0f) << 3u);
    }
    u32 m = live << ((lane & 7u) << 2u);
#pragma unroll
    for (u32 s = 1u; s < 8u; s <<= 1u) m |= __shfl_xor_sync(0xFFFFFFFFu, m, s);
    if ((lane & 7u) == 0u) rec[128u + (lane >> 3u)] = m;
}

#endif  // TESSERA_CUDA
