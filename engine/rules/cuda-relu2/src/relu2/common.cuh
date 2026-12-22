// ReLU^2 helpers shared by the decode and prefill kernels.

#include <tessera/1/core>
#include <tessera/1/trellis>

#ifndef TESSERA_RELU2_COMMON_CUH
#define TESSERA_RELU2_COMMON_CUH

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {
enum : u32 {
    R2_UP_Y_BF16 = 1u << 5u, R2_RELU_BF16 = 1u << 6u, R2_INNER_BF16 = 1u << 7u,
    R2_CAP_SCALE_BF16 = 1u << 9u, R2_CAP_TANH_BF16 = 1u << 10u,
};
// 2-bit scale mode shifts: 0 f32, 1 f16, 2 b128_f16.
constexpr u32 R2_USU_SHIFT = 16u, R2_USV_SHIFT = 18u, R2_DSU_SHIFT = 20u, R2_DSV_SHIFT = 16u;
}  // namespace

// Loads four scales at element `off` in storage mode `mode`.
static __device__ __forceinline__ void r2_load_scale4(const void* p, u64 off, u32 mode, float dst[4]) {
    if (mode == 2u) {
        float s = prim::from_fp16(reinterpret_cast<const u16*>(p)[off >> 7u]);
        dst[0] = dst[1] = dst[2] = dst[3] = s;
    } else if (mode == 1u) {
        uint2 h = *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(p) + off);
        dst[0] = prim::from_fp16(u16(h.x));
        dst[1] = prim::from_fp16(u16(h.x >> 16u));
        dst[2] = prim::from_fp16(u16(h.y));
        dst[3] = prim::from_fp16(u16(h.y >> 16u));
    } else {
        trellis::load4(reinterpret_cast<const float*>(p) + off, dst);
    }
}

// Address of element `off`, a multiple of 128.
static __device__ __forceinline__ const void* r2_scale_at(const void* p, u64 off, u32 mode) {
    u64 bytes = (mode == 2u) ? ((off >> 7u) << 1u) : (off << ((mode == 1u) ? 1u : 2u));
    return reinterpret_cast<const u8*>(p) + bytes;
}

// Squared ReLU with optional BF16 rounding between steps.
static __device__ __forceinline__ float r2_act(float v, u32 flags) {
    if ((flags & R2_UP_Y_BF16) != 0u) v = prim::round_bf16(v);
#if defined(R2_CLAMP_BITS)
    v = prim::softcap_bits(
        v, u32(R2_CLAMP_BITS), (flags & R2_CAP_SCALE_BF16) != 0u, (flags & R2_CAP_TANH_BF16) != 0u);
#endif
    float r = (v > 0.0f) ? v : 0.0f;
    if ((flags & R2_RELU_BF16) != 0u) r = prim::round_bf16(r);
    float sq = r * r;
    if ((flags & R2_INNER_BF16) != 0u) sq = prim::round_bf16(sq);
    return sq;
}

// Weights of expert `e`. Sets `ek` to its K2 width.
static __device__ __forceinline__ const u8* r2_mat(const u8* w, u32 n, u32 k, u32 k2, u32 e, u32& ek) {
    if (k2 == 0u) {
        const u8* row = w + trellis::MIX_TABLE + u64(e) * trellis::MIX_ROW;
        ek = (*reinterpret_cast<const u32*>(row + 8u)) << 1u;
        return w + *reinterpret_cast<const u64*>(row);
    }
    ek = k2;
    if (trellis::word(w, 8u) & trellis::PAGED) return w + *reinterpret_cast<const u64*>(w + trellis::TABLE + u64(e) * 8u);
    return w + trellis::HEAD + u64(e) * u64(k >> 4u) * u64(n >> 4u) * u64(16u * k2);
}

#endif  // TESSERA_CUDA

#endif  // TESSERA_RELU2_COMMON_CUH
