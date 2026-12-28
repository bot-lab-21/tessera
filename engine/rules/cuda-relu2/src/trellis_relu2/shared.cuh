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
};
// A row chunk: 128 activations, then its live map.
constexpr u32 R2_ROW_REC = 132u;
}  // namespace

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

static __device__ __forceinline__ void r2_dn_epi(
    float v[4], const void* down_sv, const void* signs_out, void* out, u32 out_dim,
    u32 flags, u32 rid, u32 ob, u32 raw, u32 lane) {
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
    r2_store4(out, u64(rid) * out_dim + base, (flags & R2_OUT_BF16) != 0u,
              make_float4(v[0], v[1], v[2], v[3]));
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
