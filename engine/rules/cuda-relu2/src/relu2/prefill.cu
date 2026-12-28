#include <tessera/1/core>
#include <tessera/1/matmul>
#include <tessera/1/trellis>
#include "a8.cuh"
#include "relu2/common.cuh"
#if defined(TESSERA_CUDA)
using namespace tessera;
#ifndef R2_THREADS
#define R2_THREADS 256
#define R2_PREP(name) name
#else
#define R2_PREP_NAME(n, name) t##n##_##name
#define R2_PREP_ENTRY(n, name) R2_PREP_NAME(n, name)
#define R2_PREP(name) R2_PREP_ENTRY(R2_THREADS, name)
#endif
#ifndef R2_PF_UP8_K2_BLK
#ifdef R2_PF_UP_BLK
#define R2_PF_UP8_K2_BLK R2_PF_UP_BLK
#else
#define R2_PF_UP8_K2_BLK 3
#endif
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && __CUDA_ARCH__ != 700
#define R2_PF_DEF_BLK 1
#else
#define R2_PF_DEF_BLK 2
#endif
#ifndef R2_PF_UP_BLK
#define R2_PF_UP_BLK R2_PF_DEF_BLK
#endif
#ifndef R2_PF_DN_BLK
#define R2_PF_DN_BLK R2_PF_DEF_BLK
#endif
#ifndef R2_PF_DN_SWIZZLE
#define R2_PF_DN_SWIZZLE 0
#endif
#ifndef R2_PF_PRE_CS
#define R2_PF_PRE_CS 0
#endif
#if defined(R2_PF_A8)
#define R2_PF_MX8 0
#define R2_PF_FN(base) base##_a8
#define R2_PF_TILE a8::TILE
#define R2_PF_SCALES 8u
#elif !defined(R2_PF_FORCE_FP16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define R2_PF_MX8 1
#define R2_PF_FN(base) base
#define R2_PF_TILE trellis::MX8_TILE
#else
#define R2_PF_MX8 0
#define R2_PF_FN(base) base##_f16
#define R2_PF_TILE 512u
#endif
#ifndef R2_PF_SCALES
#define R2_PF_SCALES 0u
#endif
#define R2_PF_SLOT(NT) ((NT) * (R2_PF_TILE + R2_PF_SCALES))
// 64 accumulators (dual_ob or NT=16): sums go per tile.
#if defined(R2_PF_KIND) && R2_PF_KIND >= 4
constexpr bool R2P_A8_STREAM = false; constexpr u32 R2P_A8_CHUNK = 1u;
#else
constexpr bool R2P_A8_STREAM = true; constexpr u32 R2P_A8_CHUNK = 4u;
#endif
#ifndef R2_PF_PREP_BLK
#define R2_PF_PREP_BLK (R2_PF_MX8 ? 6 : 4)
#endif
enum : u32 {
    R2_X_BF16 = 1u << 1u, R2_HAS_SIGNS_IN = 1u << 2u, R2_SIGNS_IN_BF16 = 1u << 3u, R2_X_ROUND_BF16 = 1u << 4u,
    R2_HAS_SIGNS_OUT = 1u << 1u, R2_SIGNS_OUT_BF16 = 1u << 2u, R2_OUT_BF16 = 1u << 3u, R2_SKIP_ZERO = 1u << 4u,
    R2_DN_SPLIT_HALF = 1u << 5u, R2_MIX_W_BF16 = 1u << 6u, R2_ZERO_PHASE = 1u << 24u, R2_ROW_IN = 1u << 11u,
};
static __device__ __forceinline__ void r2p_store4(void* p, u64 off, bool bf16, float4 v) {
    if (bf16) {
        u32 lo = trellis::f32x2_to_bf16x2(v.x, v.y), hi = trellis::f32x2_to_bf16x2(v.z, v.w);
        u16* dst = reinterpret_cast<u16*>(p) + off;
        asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(dst), "r"(lo), "r"(hi) : "memory");
    } else {
        float* dst = reinterpret_cast<float*>(p) + off;
        asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
}
static __device__ __forceinline__ int r2p_code(float x) { return int(fminf(fmaxf(rintf(x), -127.0f), 127.0f)); }
// One `int8_g128` block per warp.
static __device__ __forceinline__ void r2p_store_blk(void* p, u64 blk, float4 v, u32 lane) {
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    // A NaN stays the block's maximum.
    float s = (v.x + v.y) + (v.z + v.w); if (s != s) m = s;
#pragma unroll
    for (u32 w = 1u; w < 32u; w <<= 1u) {
        float t = __shfl_xor_sync(0xffffffffu, m, w); m = (t > m || t != t) ? t : m;
    }
    float want = m * (1.0f / 127.0f);
    u32 h = want > 65504.0f ? 0x7c00u : u32(prim::to_fp16(want));
    float sc = prim::from_fp16(u16(h)), inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    u32 lo = (u32(r2p_code(v.x * inv)) & 0xffu) | ((u32(r2p_code(v.y * inv)) & 0xffu) << 8u);
    u32 hi = (u32(r2p_code(v.z * inv)) & 0xffu) | ((u32(r2p_code(v.w * inv)) & 0xffu) << 8u);
    u16* dst = reinterpret_cast<u16*>(reinterpret_cast<u8*>(p) + blk * 130u);
    if (lane == 0u) dst[0] = u16(h);
    asm volatile("st.global.cs.u16 [%0], %1; st.global.cs.u16 [%0+2], %2;" :: "l"(dst + 1u + (lane << 1u)), "r"(lo), "r"(hi) : "memory");
}
#ifndef R2_PF_RUN
#define R2_PF_RUN 0
#endif
#if R2_PF_RUN
#define R2P_RUN_P , void* means
#define R2P_RUN_A , means
// One mean per run, stored by its first lane.
static __device__ __forceinline__ void r2p_run_mean(void* means, u64 at, float4 v, u32 lane) {
    float t = (v.x + v.y) + (v.z + v.w);
#pragma unroll
    for (u32 w = 1u; w < R2_PF_RUN / 4u; w <<= 1u) t += __shfl_xor_sync(0xffffffffu, t, w);
    if ((lane & (R2_PF_RUN / 4u - 1u)) != 0u) return;
    t *= 1.0f / float(R2_PF_RUN);
#if defined(R2_PF_RUN_BF16) && R2_PF_RUN_BF16
    reinterpret_cast<u16*>(means)[at] = prim::to_bf16(t);
#else
    reinterpret_cast<float*>(means)[at] = t;
#endif
}
#else
#define R2P_RUN_P
#define R2P_RUN_A
#endif
#ifndef R2_PF_MIX
#define R2_PF_MIX 0
#endif
#if R2_PF_MIX
#define R2P_MIX_P , const void* wts, u32 mix_k
#define R2P_MIX_A , wts, mix_k
#define R2P_MIX_SM(NT) float wts[(NT) * 8u];
#define R2_M_PASTE(n) m_##n
#define R2_M_NAME(n) R2_M_PASTE(n)
#define R2_DN_ENTRY(n) R2_ENTRY(R2_M_NAME(n))
#define R2_DN_PDL() TESSERA_PDL_WAIT(); if (r2p_dn_zero_mix(out, rows, mix_k, n, flags)) return; TESSERA_PDL_GO();
static __device__ __forceinline__ bool r2p_dn_zero_mix(void* out, u32 rows, u32 mix_k, u32 n, u32 flags) {
    if ((flags & R2_ZERO_PHASE) == 0u) return false;
    u64 idx = u64(blockIdx.x) * R2_THREADS + threadIdx.x, n_v4 = (u64(rows / mix_k) * n) >> 2u;
    if (idx < n_v4) reinterpret_cast<uint4*>(out)[idx] = make_uint4(0u, 0u, 0u, 0u);
    return true;
}
static __device__ __forceinline__ void r2p_add4(float* dst, float4 o, float wt) {
    float r0 = o.x * wt, r1 = o.y * wt, r2 = o.z * wt, r3 = o.w * wt;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(dst), "f"(r0), "f"(r1), "f"(r2), "f"(r3) : "memory");
#else
    atomicAdd(dst, r0); atomicAdd(dst + 1u, r1); atomicAdd(dst + 2u, r2); atomicAdd(dst + 3u, r3);
#endif
}
#else
#define R2P_MIX_P
#define R2P_MIX_A
#define R2P_MIX_SM(NT)
#define R2_DN_ENTRY(n) R2_ENTRY(n)
#define R2_DN_PDL() TESSERA_PDL();
#endif
#if R2_PF_PRE_CS
static __device__ __forceinline__ void r2p_st_v4(uint4* dst, uint4 v) { trellis::store_cs_v4(dst, v); }
#else
static __device__ __forceinline__ void r2p_st_v4(uint4* dst, uint4 v) { *dst = v; }
#endif
#if R2_PF_MX8
template <u32 NT_EFF> static __device__ __forceinline__ void r2p_blk_mma_k2_mul1_dual_mx8(
    const u8* wg0_nxt, const u8* wg1_nxt, bool has_nxt, bool has1, u64 pol, const u32* btab,
    u32 lane, u32 i0, u32 i1, u32 sh, u32 raw0[4], u32 raw1[4], float acc0[][4], float acc1[][4]) {
    constexpr u32 NQ = (NT_EFF + 3u) >> 2u; u32 sb4[NQ]; trellis::load_sb4_mx8<NT_EFF>(btab, lane, sb4);
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) {
        u32 fa0[4], fa1[4];
        trellis::decode_k2_mul1_half(raw0[p], i0, i1, sh, fa0[0], fa0[1]);
        trellis::decode_k2_mul1_half(raw0[p], i0 | 16u, i1 | 16u, sh, fa0[2], fa0[3]);
        if (has1) { trellis::decode_k2_mul1_half(raw1[p], i0, i1, sh, fa1[0], fa1[1]); trellis::decode_k2_mul1_half(raw1[p], i0 | 16u, i1 | 16u, sh, fa1[2], fa1[3]); }
        if (has_nxt) { raw0[p] = trellis::ld_w_u32(wg0_nxt + (p << 10u), pol); if (has1) raw1[p] = trellis::ld_w_u32(wg1_nxt + (p << 10u), pol); }
#pragma unroll
        for (u32 t_i = 0u; t_i < 4u; t_i++) {
#pragma unroll
            for (u32 q = 0u; q < NQ; q++) {
                u32 ti = (q << 2u) + t_i; if (ti >= NT_EFF) continue;
                uint2 b2 = *reinterpret_cast<const uint2*>(btab + ti * trellis::MX8_TILE + p * 64u + (lane << 1u));
                u32 fb[2] = {b2.x, b2.y};
                trellis::mma_mx8_bt(acc0[ti], fa0, fb, 127u, sb4[q], u16(p), u16(t_i));
                if (has1) trellis::mma_mx8_bt(acc1[ti], fa1, fb, 127u, sb4[q], u16(p), u16(t_i));
            }
        }
    }
}
template <u32 NT> static __device__ __forceinline__ void r2p_run_mma_k2_mul1_dual(
    const u8* wg0_nxt, const u8* wg1_nxt, bool has_nxt, bool has1, u64 pol, const u32* btab, u32 lane,
    u32 i0, u32 i1, u32 sh, u32 active_ti, u32 raw0[4], u32 raw1[4], float acc0[NT][4], float acc1[NT][4]) {
    if (active_ti <= 2u) r2p_blk_mma_k2_mul1_dual_mx8<2u>(wg0_nxt, wg1_nxt, has_nxt, has1, pol, btab, lane, i0, i1, sh, raw0, raw1, acc0, acc1);
    else if (active_ti <= 4u) r2p_blk_mma_k2_mul1_dual_mx8<4u>(wg0_nxt, wg1_nxt, has_nxt, has1, pol, btab, lane, i0, i1, sh, raw0, raw1, acc0, acc1);
    else if (active_ti <= 6u) r2p_blk_mma_k2_mul1_dual_mx8<6u>(wg0_nxt, wg1_nxt, has_nxt, has1, pol, btab, lane, i0, i1, sh, raw0, raw1, acc0, acc1);
    else r2p_blk_mma_k2_mul1_dual_mx8<8u>(wg0_nxt, wg1_nxt, has_nxt, has1, pol, btab, lane, i0, i1, sh, raw0, raw1, acc0, acc1);
}
template <u32 K2, u32 BOOK> static __device__ __forceinline__ void r2p_dec_k2_l2(u32 raw, const trellis::word_map& wm, u32& r_lo, u32& r_hi) {
    if constexpr ((K2 % 2u) != 0u) trellis::decode_word_k2_e4m3<K2, BOOK>(raw, wm, r_lo, r_hi);
    else trellis::decode_word_e4m3<K2 / 2u, BOOK>(raw, wm, r_lo, r_hi);
}
template <u32 K2, u32 BOOK, u32 NT_EFF, bool PARTIAL = false> static __device__ __forceinline__ void r2p_blk_mma_k2_l2_mx8(
    const u8* wg_nxt, bool has_nxt, u64 pol, const u32* btab, u32 lane, const trellis::word_map& wm,
    u32 raw0[4], u32 raw1[4], float acc[][4], u32 active_ti = NT_EFF) {
    constexpr u32 NQ = (NT_EFF + 3u) >> 2u, TW = 4u * K2, STEP = 256u * K2, HALF = 128u * K2;
    constexpr u32 SA = (BOOK == trellis::BOOK_PMUL1X_F16 || BOOK == trellis::BOOK_MUL1_F16) ? 128u : 127u;
    u32 sb4[NQ]; trellis::load_sb4_mx8<NT_EFF, PARTIAL>(btab, lane, sb4, active_ti);
    trellis::word_map wm_hi{wm.i0 | 16u, wm.i1 | 16u, wm.sh}; bool w_ok = (TW == 32u) || (lane < TW);
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) {
        u32 fa[4];
        if constexpr (K2 == 4u) {
            r2p_dec_k2_l2<K2, BOOK>(raw0[p], wm, fa[0], fa[1]); r2p_dec_k2_l2<K2, BOOK>(raw0[p], wm_hi, fa[2], fa[3]);
            if (has_nxt) raw0[p] = trellis::ld_w_u32(wg_nxt + (p << 10u), pol);
        } else {
            r2p_dec_k2_l2<K2, BOOK>(raw0[p], wm, fa[0], fa[1]); r2p_dec_k2_l2<K2, BOOK>(raw1[p], wm, fa[2], fa[3]);
            if (has_nxt && w_ok) { raw0[p] = trellis::ld_w_u32(wg_nxt + p * STEP, pol); raw1[p] = trellis::ld_w_u32(wg_nxt + p * STEP + HALF, pol); }
        }
#pragma unroll
        for (u32 t_i = 0u; t_i < 4u; t_i++) {
#pragma unroll
            for (u32 q = 0u; q < NQ; q++) {
                u32 ti = (q << 2u) + t_i; if (ti >= NT_EFF || (PARTIAL && ti >= active_ti)) continue;
                uint2 b2 = *reinterpret_cast<const uint2*>(btab + ti * trellis::MX8_TILE + p * 64u + (lane << 1u));
                u32 fb[2] = {b2.x, b2.y}; trellis::mma_mx8_bt(acc[ti], fa, fb, SA, sb4[q], u16(p), u16(t_i));
            }
        }
    }
}
template <u32 K2, u32 BOOK, u32 NT> static __device__ __forceinline__ void r2p_run_mma_k2_l2_mx8(
    const u8* wg_nxt, bool has_nxt, u64 pol, const u32* btab, u32 lane, const trellis::word_map& wm,
    u32 active_ti, u32 raw0[4], u32 raw1[4], float acc[NT][4]) {
    if constexpr (NT == 8u) {
        if (active_ti <= 2u) r2p_blk_mma_k2_l2_mx8<K2, BOOK, 2u>(wg_nxt, has_nxt, pol, btab, lane, wm, raw0, raw1, acc);
        else if (active_ti <= 4u) r2p_blk_mma_k2_l2_mx8<K2, BOOK, 4u>(wg_nxt, has_nxt, pol, btab, lane, wm, raw0, raw1, acc);
        else if (active_ti <= 6u) r2p_blk_mma_k2_l2_mx8<K2, BOOK, 6u>(wg_nxt, has_nxt, pol, btab, lane, wm, raw0, raw1, acc);
        else r2p_blk_mma_k2_l2_mx8<K2, BOOK, 8u>(wg_nxt, has_nxt, pol, btab, lane, wm, raw0, raw1, acc);
    } else if constexpr (NT == 16u) {
        if (active_ti <= 4u) r2p_blk_mma_k2_l2_mx8<K2, BOOK, 4u>(wg_nxt, has_nxt, pol, btab, lane, wm, raw0, raw1, acc);
        else if (active_ti <= 8u) r2p_blk_mma_k2_l2_mx8<K2, BOOK, 8u>(wg_nxt, has_nxt, pol, btab, lane, wm, raw0, raw1, acc);
        else if (active_ti <= 12u) r2p_blk_mma_k2_l2_mx8<K2, BOOK, 12u>(wg_nxt, has_nxt, pol, btab, lane, wm, raw0, raw1, acc);
        else r2p_blk_mma_k2_l2_mx8<K2, BOOK, 16u>(wg_nxt, has_nxt, pol, btab, lane, wm, raw0, raw1, acc);
    } else if (active_ti < NT) r2p_blk_mma_k2_l2_mx8<K2, BOOK, NT, true>(wg_nxt, has_nxt, pol, btab, lane, wm, raw0, raw1, acc, active_ti);
    else r2p_blk_mma_k2_l2_mx8<K2, BOOK, NT, false>(wg_nxt, has_nxt, pol, btab, lane, wm, raw0, raw1, acc);
}
#endif
template <u32 K2> static __device__ __forceinline__ void r2p_ld_w(
    const u8* base, u32 tid, bool aligned, bool keep_l2, u32* pref) {
    if (keep_l2) trellis::blk_load_k2<K2, false>(base, tid, aligned, pref);
    else trellis::blk_load_k2<K2, true>(base, tid, aligned, pref);
}
template <u32 K2> static __device__ __forceinline__ void r2p_pref_next(
    const u8*& base, u64 stride, bool has_nxt, u32 tid, bool aln, bool keep_l2, u32* pref) {
    if (has_nxt) { base += stride; r2p_ld_w<K2>(base, tid, aln, keep_l2, pref); }
}
template <u32 NT> static __device__ __forceinline__ void r2p_cp_btab_nc(
    u32* dst, const u32* src, u32 tid, u32 active_ti, u32 sc_off = NT * R2_PF_TILE) {
    constexpr u32 PAD = (NT == 16u) ? 4u : 2u;
    u32 n_v4 = active_ti * (R2_PF_TILE >> 2u);
    u32 tot_v4 = ((active_ti + PAD - 1u) & ~(PAD - 1u)) * (R2_PF_TILE >> 2u);
    for (u32 i = tid; i < tot_v4; i += 256u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        u32* p = dst + (i << 2u); asm volatile("" : "+l"(p));
        u32 sm = static_cast<u32>(__cvta_generic_to_shared(p)), sz = (i < n_v4) ? 16u : 0u;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sm), "l"(src + (i << 2u)), "r"(sz));
#else
        matmul::cp16(dst + (i << 2u), src + (i << 2u), i < n_v4);
#endif
    }
    if (R2_PF_SCALES != 0u && tid < 2u * active_ti) matmul::cp16(dst + NT * R2_PF_TILE + (tid << 2u), src + sc_off + (tid << 2u), true);
}
template <u32 NT> static __device__ __forceinline__ void r2p_cp_btab(
    u32* dst, const u32* src, u32 tid, u32 active_ti, u32 sc_off = NT * R2_PF_TILE) { r2p_cp_btab_nc<NT>(dst, src, tid, active_ti, sc_off); matmul::cp_commit(); }
#if !R2_PF_MX8 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <u32 K2> static __device__ __forceinline__ void r2p_cp_w(u32* dst, const u8* blk, u32 tid) {
#pragma unroll
    for (u32 c = 0u; c < trellis::blk_regs<K2> / 4u; c++) {
        if (!trellis::blk_part<K2>(c, tid)) continue;
        u32* p = dst + 1024u * c + (tid << 2u); asm volatile("" : "+l"(p));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::
                     "r"(static_cast<u32>(__cvta_generic_to_shared(p))), "l"(blk + 4096u * c + (tid << 4u)));
    }
}
template <u32 K2, u32 NT> static __device__ __forceinline__ void r2p_cp_bw(
    u32* bd, u32* wd, const u32* xs, const u8* wb, u32 tid, u32 active_ti, u32 sc_off = NT * R2_PF_TILE) {
    r2p_cp_btab_nc<NT>(bd, xs, tid, active_ti, sc_off); r2p_cp_w<K2>(wd, wb, tid); matmul::cp_commit();
}
#endif
template <u32 NT> static __device__ __forceinline__ void r2p_step_btab(
    u32* dst, const u32*& slot, u64 c_step, bool has_nxt, u32 tid, u32 active_ti, u32 sc_off = NT * R2_PF_TILE) {
    if (has_nxt) { slot += c_step; r2p_cp_btab<NT>(dst, slot, tid, active_ti, sc_off); matmul::cp_wait1(); }
    else matmul::cp_wait0();
    prim::block_sync();
}
template <u32 K2, u32 BOOK, u32 NT> static __device__ __forceinline__ void r2p_run_mma(
    const u32* wtiles, const u32* btab, u32 j, u32 lane, u32 active_ti,
    const trellis::word_map& wm, float acc[NT][4]) {
#if R2_PF_MX8
    if constexpr ((K2 % 2u) == 0u || BOOK == trellis::BOOK_PMUL1X_F16 || trellis::e4m3_pair(BOOK)) {
        if constexpr (NT != 8u) {
            if (active_ti < NT) trellis::blk_mma_mx8_b<K2, BOOK, NT, true>(wtiles, btab, j, lane, wm, acc, active_ti);
            else trellis::blk_mma_mx8_b<K2, BOOK, NT, false>(wtiles, btab, j, lane, wm, acc);
            return;
        }
        switch ((active_ti + 1u) >> 1u) {
            case 0u: case 1u: trellis::blk_mma_mx8_b<K2, BOOK, 2u, false>(wtiles, btab, j, lane, wm, acc); break;
            case 2u: trellis::blk_mma_mx8_b<K2, BOOK, 4u, false>(wtiles, btab, j, lane, wm, acc); break;
            case 3u: trellis::blk_mma_mx8_b<K2, BOOK, 6u, false>(wtiles, btab, j, lane, wm, acc); break;
            default: trellis::blk_mma_mx8_b<K2, BOOK, 8u, false>(wtiles, btab, j, lane, wm, acc); break;
        }
    }
#elif defined(R2_PF_A8)
    a8::block<K2, NT, (R2P_A8_STREAM && NT <= 8u), (NT <= 8u ? R2P_A8_CHUNK : 1u)>(wtiles, btab, j, lane, active_ti, wm, acc);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    trellis::sm70_blk_mma_batched<K2, BOOK, NT, 8u, true>(wtiles, btab + (lane << 1u), R2_PF_TILE, j, active_ti, wm, acc);
#else
    const u32* x_ptr = btab + (lane << 1u);
    if (active_ti <= 1u) { trellis::blk_mma_k2<K2, BOOK, 1u>(wtiles, x_ptr, R2_PF_TILE, j, wm, acc); return; }
    if constexpr (NT == 4u) {
        if (active_ti == 2u) trellis::blk_mma_k2<K2, BOOK, 2u>(wtiles, x_ptr, R2_PF_TILE, j, wm, acc);
        else trellis::blk_mma_k2<K2, BOOK, 4u>(wtiles, x_ptr, R2_PF_TILE, j, wm, acc);
    } else switch ((active_ti + 1u) >> 1u) {
        case 1u: trellis::blk_mma_k2<K2, BOOK, 2u>(wtiles, x_ptr, R2_PF_TILE, j, wm, acc); break;
        case 2u: trellis::blk_mma_k2<K2, BOOK, 4u>(wtiles, x_ptr, R2_PF_TILE, j, wm, acc); break;
        case 3u: trellis::blk_mma_k2<K2, BOOK, 6u>(wtiles, x_ptr, R2_PF_TILE, j, wm, acc); break;
        default: trellis::blk_mma_k2<K2, BOOK, 8u>(wtiles, x_ptr, R2_PF_TILE, j, wm, acc); break;
    }
#endif
}
template <template <u32, u32> class Run, u32 BOOK, class... A>
static __device__ __forceinline__ void r2p_dispatch_b(u32 ek, A&&... a) {
#if !R2_PF_MX8
    if constexpr (BOOK == trellis::BOOK_PMUL1X_F16 || trellis::e4m3_pair(BOOK)) {
        if (ek == 3u) { Run<3u, BOOK>::run(static_cast<A&&>(a)...); return; }
        if (ek == 5u) { Run<5u, BOOK>::run(static_cast<A&&>(a)...); return; }
    }
#endif
    if (ek == 4u) Run<4u, BOOK>::run(static_cast<A&&>(a)...);
    else if (ek == 6u) Run<6u, BOOK>::run(static_cast<A&&>(a)...);
    else if (ek == 8u) Run<8u, BOOK>::run(static_cast<A&&>(a)...);
    else if (ek == 10u) Run<10u, BOOK>::run(static_cast<A&&>(a)...);
    else if (ek == 12u) Run<12u, BOOK>::run(static_cast<A&&>(a)...);
    else __trap();
}
template <template <u32, u32> class Run, class... A>
static __device__ void r2p_dispatch(u32 k2, u32 book, A&&... a) {
#if !R2_PF_MX8 && defined(R2_PF_K2_BOOK)
    (void)book; r2p_dispatch_b<Run, R2_PF_K2_BOOK>(k2, static_cast<A&&>(a)...);
#else
#if !R2_PF_MX8
    if (book == trellis::BOOK_PMUL1X_F16) { r2p_dispatch_b<Run, trellis::BOOK_PMUL1X_F16>(k2, static_cast<A&&>(a)...); return; }
    if (book == trellis::BOOK_MUL1_F16) { r2p_dispatch_b<Run, trellis::BOOK_MUL1_F16>(k2, static_cast<A&&>(a)...); return; }
#endif
    if (book == trellis::BOOK_PMCGX) r2p_dispatch_b<Run, trellis::BOOK_PMCGX>(k2, static_cast<A&&>(a)...);
    else if (book == trellis::BOOK_PMUL1X) r2p_dispatch_b<Run, trellis::BOOK_PMUL1X>(k2, static_cast<A&&>(a)...);
    else if (book == trellis::BOOK_MUL1) r2p_dispatch_b<Run, trellis::BOOK_MUL1>(k2, static_cast<A&&>(a)...);
    else r2p_dispatch_b<Run, trellis::BOOK_MCG>(k2, static_cast<A&&>(a)...);
#endif
}
#if !R2_PF_MX8 && defined(R2_PF_K2_BOOK) && defined(R2_PF_K2_BITS)
static constexpr bool R2P_F16_WDB = true;
#else
static constexpr bool R2P_F16_WDB = false;
#endif
template <u32 WW, u32 NT> struct r2p_k_smem {
    static constexpr u32 BS = (R2_PF_MX8 && NT == 8u) ? 3u : 2u;
    static constexpr u32 WS = ((R2_PF_MX8 && NT <= 8u) || (!R2_PF_MX8 && R2P_F16_WDB && WW <= 2048u && (2u * R2_PF_SLOT(NT) + 2u * WW) * 4u <= 49152u)) ? 2u : 1u;
    u32 btab[BS][R2_PF_SLOT(NT)]; u32 wtiles[WS][WW];
};
#if !R2_PF_MX8 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <u32 K2, u32 BOOK, u32 WW, u32 NT> static __device__ __forceinline__ void r2p_cp_loop_1(
    r2p_k_smem<WW, NT>& ksm, const u32* xs, u64 xs_step, const u8* wb, u64 wb_step, u32 nblk,
    u32 tid, u32 j, u32 lane, u32 active_ti, const trellis::word_map& wm, float acc[NT][4], u32 sc_off = NT * R2_PF_TILE) {
    if (nblk > 0u) r2p_cp_bw<K2, NT>(ksm.btab[0], ksm.wtiles[0], xs, wb, tid, active_ti, sc_off);
    for (u32 b = 0u; b < nblk; b++) {
        u32 st = b & 1u; matmul::cp_wait0(); prim::block_sync();
        if (b + 1u < nblk) { xs += xs_step; wb += wb_step; r2p_cp_bw<K2, NT>(ksm.btab[st ^ 1u], ksm.wtiles[st ^ 1u], xs, wb, tid, active_ti, sc_off); }
        r2p_run_mma<K2, BOOK, NT>(ksm.wtiles[st], ksm.btab[st], j, lane, active_ti, wm, acc);
    }
}
#endif
template <u32 NT> struct r2p_k_smem<0u, NT> {
    static constexpr u32 BS = 2u; static constexpr u32 WS = 0u;
    u32 btab[2][R2_PF_SLOT(NT)];
};

static __device__ __forceinline__ void r2p_frag(u32* tile, u32 j, u32 lane, bool ok, const float v[4], float* sx) {
#if defined(R2_PF_A8)
    float s = R2A_SM120 ? r2a_store_row(tile, j, lane, v, a8::row_max(v)) : a8::store_row(tile, j, lane, v, a8::row_max(v));
    (void)ok; if (lane == 0u) *sx = 4.0f * s;
#else
    (void)sx; trellis::store_frag<R2_PF_MX8>(tile, j, lane, ok, v);
#endif
}
#if !defined(R2_PF_KIND) || R2_PF_KIND == 1
// Rotates routed prefill inputs into one MXFP8 or FP16 slot.
extern "C" __global__ __launch_bounds__(R2_THREADS, R2_PF_PREP_BLK) void R2_PREP(R2_ENTRY(R2_PF_FN(r2_pf_prep)))(
    const void* x, const u32* meta, const void* up_su, const void* signs_in, float* out,
    u32 rows, u32 hidden, u32 count, u32 repeat, u32 first, u32 bm, u32 flags) {
    TESSERA_PDL();
    u32 t = blockIdx.x, c0 = blockIdx.y, nblk = hidden >> 7u;
    if (c0 >= nblk || t >= meta[0]) return; u32 max_t = min(rows, (rows / bm) + count + 1u);
    const u32* tiles = meta + 1u; const u32* order = tiles + 3u * max_t;
    u32 b = tiles[3u * t], off = tiles[3u * t + 1u], nr = tiles[3u * t + 2u];
    if (b >= count || nr == 0u) return; constexpr u32 BATCH = (R2_PF_MX8 || R2_PF_SCALES) ? 8u : 4u;
    __shared__ u32 sm_rids[128]; __shared__ alignas(16) u32 btab[BATCH * R2_PF_TILE];
    u32 tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u; u32 col = (c0 << 7u) + (lane << 2u);
    bool x_bf16 = (flags & R2_X_BF16) != 0u, has_sg = (flags & R2_HAS_SIGNS_IN) != 0u;
    bool sg_bf16 = (flags & R2_SIGNS_IN_BF16) != 0u; bool x_rnd = has_sg && ((flags & R2_X_ROUND_BF16) != 0u);
    for (u32 i = tid; i < nr; i += R2_THREADS) {
        u32 oid = order[off + i];
        sm_rids[i] = ((repeat & (repeat - 1u)) == 0u) ? (oid >> (__ffs(repeat) - 1)) : (oid / repeat);
    }
    prim::block_sync();
    (void)first;
    float usu[4], sg[4]; r2_scale4<0>(up_su, u64(b) * hidden + col, usu);
    if (has_sg) {
        trellis::load_e4_as(signs_in, col, sg_bf16, sg);
        if (!x_rnd) {
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) usu[i] *= sg[i];
        }
    }
    u32 stride = (bm >> 3u) * (R2_PF_TILE + R2_PF_SCALES);
    float* sx_out = reinterpret_cast<float*>(out) + (u64(t) * nblk + c0) * stride + (bm >> 3u) * R2_PF_TILE;
    u32* base_out = reinterpret_cast<u32*>(out) + (u64(t) * nblk + c0) * stride; u32 active_ti = (nr + 7u) >> 3u;
    auto rot_row = [&](float v[4]) {
        if (x_rnd) {
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) v[i] = prim::round_bf16(v[i] * sg[i]);
        }
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] *= usu[i]; trellis::wht128(v, trellis::INV_SQRT128);
    };
    for (u32 t0 = 0u; t0 < active_ti; t0 += BATCH) {
        if (t0 > 0u) prim::block_sync(); u32 cnt = min(BATCH, active_ti - t0);
        for (u32 j = warp; j < 8u; j += R2_THREADS / 32u) {
            for (u32 dt = 0u; dt < cnt; dt += 2u) {
                u32 lr0 = ((t0 + dt) << 3u) + j; u32 lr1 = ((t0 + dt + 1u) << 3u) + j;
                bool ok0 = lr0 < nr; bool has1 = (dt + 1u) < cnt;
                bool ok1 = has1 && (lr1 < nr);
                float v0[4] = {}, v1[4] = {};
                if (ok0) trellis::load_e4_as(x, u64(sm_rids[lr0]) * hidden + col, x_bf16, v0);
                if (ok1) trellis::load_e4_as(x, u64(sm_rids[lr1]) * hidden + col, x_bf16, v1);
                if (ok0) rot_row(v0); r2p_frag(btab + dt * R2_PF_TILE, j, lane, ok0, v0, sx_out + lr0);
                if (has1) { if (ok1) rot_row(v1); r2p_frag(btab + (dt + 1u) * R2_PF_TILE, j, lane, ok1, v1, sx_out + lr1); }
            }
        }
        prim::block_sync();
        u32 n_v4 = cnt * (R2_PF_TILE >> 2u), off_v4 = t0 * (R2_PF_TILE >> 2u);
        uint4* dst = reinterpret_cast<uint4*>(base_out) + off_v4;
        bool stream_out = (u64(rows) * hidden) >= (32ull << 20u);
        for (u32 i = tid; i < n_v4; i += R2_THREADS) {
            if (stream_out) trellis::store_cs_v4(dst + i, reinterpret_cast<const uint4*>(btab)[i]);
            else r2p_st_v4(dst + i, reinterpret_cast<const uint4*>(btab)[i]);
        }
    }
}
#endif

#if !defined(R2_PF_KIND) || R2_PF_KIND == 2 || R2_PF_KIND == 5
template <u32 WW, u32 NT> union alignas(16) r2_pf_up_smem {
    r2p_k_smem<WW, NT> k;
    struct { float u[32][132]; u32 rot[4u * R2_PF_TILE]; R2A_UP_SXS } ep;
};
struct r2_pf_up_tile {
    u32 c, t, b, raw, nr, active_ti, ek; bool keep_l2;
    const u8* mat; const u32* xslot;
};
template <u32 NT> static __device__ __forceinline__ bool r2p_up_start(
    const float* xpre_f, const u32* meta, const u8* up_w, u32 hidden, u32 ffn, u32 count,
    u32 first, u32 uk2, r2_pf_up_tile& pt) {
    u32 chunks = ffn >> 7u, num_t = meta[0]; pt.c = blockIdx.x; pt.t = blockIdx.y;
    if (pt.c >= chunks || pt.t >= num_t) return false; const u32* td = meta + 1u + 3u * pt.t;
    pt.b = td[0]; pt.nr = td[2];
    if (pt.b >= count || pt.nr == 0u) return false; (void)first; pt.raw = pt.b;
    pt.active_ti = (pt.nr + 7u) >> 3u; pt.keep_l2 = (pt.t + 1u < num_t && td[3] == pt.b);
    if (uk2 != 0u && threadIdx.x == 0u && pt.c == 0u && (pt.t == 0u || td[-3] != pt.b)) trellis::note_hit(up_w, pt.b);
    pt.mat = r2_mat(up_w, ffn, hidden, uk2, pt.b, pt.ek);
    pt.xslot = reinterpret_cast<const u32*>(xpre_f) + u64(pt.t) * (hidden >> 7u) * R2_PF_SLOT(NT);
    return true;
}
template <u32 K2, u32 BOOK, u32 WW, u32 NT> static __device__ __forceinline__ void r2p_up_body(
    const u8* up_w, const void* up_sv, const void* down_su, float* down_pre, u32 hidden, u32 ffn,
    u32 flags, const r2_pf_up_tile& pt, r2_pf_up_smem<WW, NT>& sm) {
    constexpr u32 TB = 16u * K2, BS = r2p_k_smem<WW, NT>::BS, WS = r2p_k_smem<WW, NT>::WS, STRIDE = R2_PF_SLOT(NT);
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u, nblk = hidden >> 7u;
    bool u_in = (trellis::word(up_w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 u_stride = (u_in ? u64(ffn >> 1u) : 64ull) * u64(TB);
    const u8* u_base = pt.mat + (u_in ? (u64(pt.c) * 64u) : (u64(pt.c) * (hidden >> 1u))) * TB;
    bool u_aln = (reinterpret_cast<u64>(pt.mat) & 15ull) == 0ull; float acc[NT][4] = {};
#if R2_PF_MX8
    if constexpr (WW == 0u && K2 == 4u && BOOK == trellis::BOOK_MUL1) {
        const u8* wg = u_base + (j << 6u) + ((lane >> 4u) << 9u) + ((lane & 15u) << 2u);
        u32 i0 = ((lane + 31u) >> 1u) & 15u, i1 = ((lane + 1u) >> 1u) & 15u, sh = (lane & 1u) ? 2u : 18u;
        u64 pol = trellis::w_cache_pol(pt.keep_l2); r2p_cp_btab<NT>(sm.k.btab[0], pt.xslot, tid, pt.active_ti); u32 raw[4];
#pragma unroll
        for (u32 p = 0u; p < 4u; p++) raw[p] = trellis::ld_w_u32(wg + (p << 10u), pol);
        for (u32 blk = 0u; blk < nblk; blk++) {
            u32 bst = blk & 1u; bool has_nxt = (blk + 1u < nblk); matmul::cp_wait0(); prim::block_sync();
            if (has_nxt) { r2p_cp_btab<NT>(sm.k.btab[bst ^ 1u], pt.xslot + u64(blk + 1u) * STRIDE, tid, pt.active_ti); wg += u_stride; }
            trellis::run_mma_k2_mul1_mx8<NT, true>(wg, has_nxt, pol, sm.k.btab[bst], lane, i0, i1, sh, pt.active_ti, raw, acc);
        }
    } else if constexpr (WW == 0u && ((K2 == 6u && BOOK == trellis::BOOK_MUL1)
                         || (K2 <= 8u && (BOOK == trellis::BOOK_PMUL1X_F16 || BOOK == trellis::BOOK_MUL1_F16 || trellis::e4m3_pair(BOOK))))) {
        constexpr u32 TW = 4u * K2, STEP = 256u * K2, HALF = 128u * K2;
        const u8* wg = u_base + (K2 == 4u ? ((j << 6u) + ((lane >> 4u) << 9u) + ((lane & 15u) << 2u)) : (j * TB + (lane << 2u)));
        trellis::word_map wm = trellis::book_map<K2, BOOK, true>(lane); u64 pol = trellis::w_cache_pol(pt.keep_l2);
        r2p_cp_btab<NT>(sm.k.btab[0], pt.xslot, tid, pt.active_ti); u32 raw0[4], raw1[4]; bool w_ok = (TW == 32u) || (lane < TW);
#pragma unroll
        for (u32 p = 0u; p < 4u; p++) {
            if constexpr (K2 == 4u) raw0[p] = trellis::ld_w_u32(wg + (p << 10u), pol);
            else { raw0[p] = w_ok ? trellis::ld_w_u32(wg + p * STEP, pol) : 0u; raw1[p] = w_ok ? trellis::ld_w_u32(wg + p * STEP + HALF, pol) : 0u; }
        }
        for (u32 blk = 0u; blk < nblk; blk++) {
            u32 bst = blk & 1u; bool has_nxt = (blk + 1u < nblk); matmul::cp_wait0(); prim::block_sync();
            if (has_nxt) { r2p_cp_btab<NT>(sm.k.btab[bst ^ 1u], pt.xslot + u64(blk + 1u) * STRIDE, tid, pt.active_ti); wg += u_stride; }
            if constexpr (BOOK == trellis::BOOK_MUL1) trellis::run_mma_k3_mul1_mx8<NT, true>(wg, has_nxt, pol, sm.k.btab[bst], lane, wm, pt.active_ti, raw0, raw1, acc);
            else r2p_run_mma_k2_l2_mx8<K2, BOOK, NT>(wg, has_nxt, pol, sm.k.btab[bst], lane, wm, pt.active_ti, raw0, raw1, acc);
        }
    } else
#endif
    {
        trellis::word_map wm = trellis::book_map<K2, BOOK, R2_PF_MX8 != 0>(lane);
        const u32* xslot = pt.xslot;
#if R2A_SM120
        if (r2a_kloop<K2, BOOK, WW, NT>(sm.k, xslot, STRIDE, u_base, u_stride, nblk, pt.keep_l2, tid, j, lane, pt.active_ti, wm, acc)) goto up_done;
#endif
#if !R2_PF_MX8 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (WS == 2u) { if (u_aln) { r2p_cp_loop_1<K2, BOOK, WW, NT>(sm.k, xslot, STRIDE, u_base, u_stride, nblk, tid, j, lane, pt.active_ti, wm, acc); goto up_done; } }
#endif
        if constexpr (WW > 0u) {
            u32 pref[trellis::blk_regs<K2>]; r2p_cp_btab<NT>(sm.k.btab[0], xslot, tid, pt.active_ti); r2p_ld_w<K2>(u_base, tid, u_aln, pt.keep_l2, pref);
            if constexpr (WS == 2u) trellis::blk_store_k2<K2>(pref, tid, sm.k.wtiles[0]);
            for (u32 blk = 0u, bs = 0u; blk < nblk; blk++) {
                u32 bs_nxt = (BS == 3u) ? ((bs + 1u == 3u) ? 0u : (bs + 1u)) : (bs ^ 1u);
                u32* wt0 = (WS == 2u && (blk & 1u)) ? sm.k.wtiles[1] : sm.k.wtiles[0]; bool has_nxt = (blk + 1u < nblk);
                if constexpr (WS == 1u) { trellis::blk_store_k2<K2>(pref, tid, wt0); r2p_pref_next<K2>(u_base, u_stride, has_nxt, tid, u_aln, pt.keep_l2, pref); }
                r2p_step_btab<NT>(sm.k.btab[bs_nxt], xslot, STRIDE, has_nxt, tid, pt.active_ti);
                if constexpr (WS == 2u) r2p_pref_next<K2>(u_base, u_stride, has_nxt, tid, u_aln, pt.keep_l2, pref);
                r2p_run_mma<K2, BOOK, NT>(wt0, sm.k.btab[bs], j, lane, pt.active_ti, wm, acc);
                if (has_nxt) { if constexpr (WS == 2u) trellis::blk_store_k2<K2>(pref, tid, (blk & 1u) ? sm.k.wtiles[0] : sm.k.wtiles[1]); else prim::block_sync(); }
                bs = bs_nxt;
            }
        }
#if !R2_PF_MX8 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    up_done:;
#endif
    }
    trellis::scale_acc<BOOK, NT>(acc);
    prim::block_sync();
    u32 chunks = ffn >> 7u, off_c = (pt.c << 7u) + (lane << 2u); u64 ev_off = u64(pt.raw) * ffn + off_c;
    float usv[4], dsu[4]; r2_scale4<0>(up_sv, ev_off, usv);
    r2_scale4<1>(down_su, ev_off, dsu); u32 col = (j << 4u) + (lane >> 2u), rc = (lane & 3u) << 1u;
    u32* base_dst = reinterpret_cast<u32*>(down_pre) + (u64(pt.t) * chunks + pt.c) * STRIDE;
    const uint4* src = reinterpret_cast<const uint4*>(sm.ep.rot);
#pragma unroll 1
    for (u32 h = 0u; h < NT; h += 4u) {
        if (h >= pt.active_ti) break; u32 n_ti = min(4u, pt.active_ti - h);
        if (R2A_SM120 && h > 0u) prim::block_sync();
        r2a_scatter<NT, 4u>(acc, sm.ep.u, h, pt.active_ti, col, rc);
        prim::block_sync();
#pragma unroll 1
        for (u32 dt = 0u; dt < n_ti; dt++) {
            u32 ti = h + dt, lr = (dt << 3u) + j, r = (ti << 3u) + j;
            float a[4] = {};
            if (r < pt.nr) {
                float uv[4]; trellis::load4(&sm.ep.u[lr][lane << 2u], uv);
                trellis::wht128(uv, trellis::INV_SQRT128);
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) a[i] = r2_act(uv[i] * usv[i], flags) * dsu[i];
                if ((flags & R2_ROW_IN) == 0u) trellis::wht128(a, trellis::INV_SQRT128);
            }
#if R2A_SM120
            float* sxp = &sm.ep.sxs[lr];
#else
            float* sxp = reinterpret_cast<float*>(base_dst + STRIDE - R2_PF_SCALES * NT) + r;
#endif
            r2p_frag(sm.ep.rot + dt * R2_PF_TILE, j, lane, r < pt.nr, a, sxp);
        }
        prim::block_sync();
        u32 n_v4 = n_ti * (R2_PF_TILE >> 2u); uint4* dst = reinterpret_cast<uint4*>(base_dst + h * R2_PF_TILE);
        for (u32 i = tid; i < n_v4; i += 256u) r2p_st_v4(dst + i, src[i]);
#if R2A_SM120
        if (tid < (n_ti << 1u)) r2p_st_v4(reinterpret_cast<uint4*>(base_dst + STRIDE - 8u * NT + (h << 3u)) + tid, reinterpret_cast<const uint4*>(sm.ep.sxs)[tid]);
#endif
    }
}
template <u32 NT> struct r2_pf_up_run {
    template <u32 K2, u32 BOOK> struct at {
        static __device__ __noinline__ void run(
            const u8* up_w, const void* up_sv, const void* down_su, float* down_pre, u32 hidden,
            u32 ffn, u32 flags, const r2_pf_up_tile& pt, r2_pf_up_smem<2048u, NT>& sm) {
            r2p_up_body<K2, BOOK, 2048u, NT>(up_w, up_sv, down_su, down_pre, hidden, ffn, flags, pt, sm);
        }
    };
};
#define R2_PF_UP_ARGS                                                                              \
    const float* xpre_f, const u32* meta, const u8* up_w, const void* up_sv,                      \
    const void* down_su, float* down_pre, u32 rows, u32 hidden, u32 ffn, u32 count, u32 first,    \
    u32 uk2, u32 ubook, u32 flags
#define R2_PF_UP_FAST(NAME, K2, BOOK, WW, NT, BLK)                                                 \
    extern "C" __global__ __launch_bounds__(R2_THREADS, BLK) void R2_ENTRY(NAME)(R2_PF_UP_ARGS) {            \
        TESSERA_PDL(); (void)rows; (void)uk2; (void)ubook; r2_pf_up_tile pt;                       \
        if (!r2p_up_start<NT>(xpre_f, meta, up_w, hidden, ffn, count, first, K2, pt)) return;      \
        __shared__ r2_pf_up_smem<WW, NT> sm;                                                       \
        r2p_up_body<K2, BOOK, WW, NT>(up_w, up_sv, down_su, down_pre, hidden, ffn, flags, pt, sm); \
    }
#define R2_PF_UP_GEN(NAME, NT)                                                                     \
    extern "C" __global__ __launch_bounds__(R2_THREADS, R2_PF_UP_BLK) void R2_ENTRY(NAME)(R2_PF_UP_ARGS) {   \
        TESSERA_PDL(); (void)rows; __shared__ r2_pf_up_tile pt; __shared__ u32 ok;                 \
        __shared__ r2_pf_up_smem<2048u, NT> sm;                                                    \
        if (threadIdx.x == 0u) ok = r2p_up_start<NT>(xpre_f, meta, up_w, hidden, ffn, count, first, uk2, pt); \
        prim::block_sync(); if (!ok) return;                                                       \
        r2p_dispatch<r2_pf_up_run<NT>::at>(pt.ek, ubook, up_w, up_sv, down_su, down_pre, hidden,   \
                                           ffn, flags, pt, sm);                                    \
    }
#if R2_PF_MX8
#if defined(R2_PF_K2_BOOK) && defined(R2_PF_K2_BITS)
#define R2_PF_K2_WW ((R2_PF_K2_BITS <= 8u && R2_PF_K2_BOOK >= 2u && R2_PF_K2_BOOK <= 5u) ? 0u : (256u * R2_PF_K2_BITS))
#if !defined(R2_PF_KIND) || R2_PF_KIND == 2
R2_PF_UP_FAST(r2_pf_up_k2_mx8, R2_PF_K2_BITS, R2_PF_K2_BOOK, R2_PF_K2_WW, 8u, R2_PF_UP_BLK)
#endif
#if !defined(R2_PF_KIND) || R2_PF_KIND == 5
R2_PF_UP_FAST(r2_pf16_up_k2_mx8, R2_PF_K2_BITS, R2_PF_K2_BOOK, R2_PF_K2_WW, 16u, R2_PF_UP_BLK)
#endif
#undef R2_PF_K2_WW
#else
#define R2_PF_UP_FAMILY(PRE, NT, K2BLK)                                                            \
    R2_PF_UP_FAST(PRE##_k2_mul1, 4u, trellis::BOOK_MUL1, 0u, NT, K2BLK)                            \
    R2_PF_UP_FAST(PRE##_k3_mul1, 6u, trellis::BOOK_MUL1, ((NT) == 16u ? 0u : 1536u), NT, R2_PF_UP_BLK) \
    R2_PF_UP_FAST(PRE##_k4_mul1, 8u, trellis::BOOK_MUL1, 2048u, NT, R2_PF_UP_BLK)                  \
    R2_PF_UP_FAST(PRE##_k3_pmcgx, 6u, trellis::BOOK_PMCGX, 1536u, NT, R2_PF_UP_BLK)                \
    R2_PF_UP_FAST(PRE##_k4_pmcgx, 8u, trellis::BOOK_PMCGX, 2048u, NT, R2_PF_UP_BLK)                \
    R2_PF_UP_GEN(PRE##_gen, NT)
#if !defined(R2_PF_KIND) || R2_PF_KIND == 2
R2_PF_UP_FAMILY(r2_pf_up, 8u, R2_PF_UP8_K2_BLK)
#endif
#if !defined(R2_PF_KIND) || R2_PF_KIND == 5
R2_PF_UP_FAMILY(r2_pf16_up, 16u, R2_PF_UP_BLK)
#endif
#undef R2_PF_UP_FAMILY
#endif
#elif !defined(R2_PF_KIND) || R2_PF_KIND == 2 || (defined(R2_PF_A8) && R2_PF_KIND == 5)
#if defined(R2_PF_K2_BOOK) && defined(R2_PF_K2_BITS)
#if !defined(R2_PF_KIND) || R2_PF_KIND == 2
#ifdef R2_PF_BM32
R2_PF_UP_FAST(r2_pf32_up_k2_f16, R2_PF_K2_BITS, R2_PF_K2_BOOK, 256u * R2_PF_K2_BITS, 4u, R2_PF_UP_BLK)
#else
R2_PF_UP_FAST(R2_PF_FN(r2_pf_up_k2), R2_PF_K2_BITS, R2_PF_K2_BOOK, 256u * R2_PF_K2_BITS, 8u, R2_PF_UP_BLK)
#endif
#endif
#if defined(R2_PF_A8) && (!defined(R2_PF_KIND) || R2_PF_KIND == 5)
R2_PF_UP_FAST(r2_pf16_up_k2_a8, R2_PF_K2_BITS, R2_PF_K2_BOOK, r2a_ww(R2_PF_K2_BITS, R2_PF_K2_BOOK, false, 16u), 16u, R2_PF_UP_BLK)
#endif
#elif !defined(R2_PF_KIND) || R2_PF_KIND == 2
R2_PF_UP_GEN(R2_PF_FN(r2_pf_up_k2), 8u)
#endif
#endif
#undef R2_PF_UP_FAST
#undef R2_PF_UP_GEN
#endif

#if !defined(R2_PF_KIND) || R2_PF_KIND == 3 || R2_PF_KIND == 4 || R2_PF_KIND == 6 || R2_PF_KIND == 7
template <u32 WW, u32 NT> union alignas(16) r2_pf_dn_smem {
    static constexpr u32 EP_TI = (R2_PF_SCALES != 0u && NT == 16u) ? 8u : 4u;
    r2p_k_smem<WW, NT> k;
    struct { float out[EP_TI * 8u][132]; u32 rids[NT * 8u]; R2P_MIX_SM(NT) } e;
};
struct r2_pf_dn_tile {
    u32 ob0, t, half, b, raw, nr, active_ti, ek; bool has1, keep_l2;
    const u8* mat; const u32* rids;
};
template <bool DUAL, u32 NT> static __device__ __forceinline__ bool r2p_dn_loc(
    const u32* meta, u32 rows, u32 n, u32 count, u32 flags, u32& ob0, bool& has1,
    u32& t, u32& half, const u32*& td, u32& nr, const u32*& rids) {
    bool split = (flags & R2_DN_SPLIT_HALF) != 0u; u32 n_ob = n >> 7u, across = DUAL ? ((n_ob + 1u) >> 1u) : n_ob;
    u32 num_t = meta[0], num_ht = split ? (num_t << 1u) : num_t;
    if (blockIdx.x >= across || blockIdx.y >= num_ht) return false; u32 bx = blockIdx.x, ht = blockIdx.y;
#if R2_PF_DN_SWIZZLE > 0
    matmul::swizzle(across, num_ht, blockIdx.x, blockIdx.y, bx, ht, u32(R2_PF_DN_SWIZZLE));
#endif
    ob0 = DUAL ? (bx << 1u) : bx; has1 = DUAL && ((ob0 + 1u) < n_ob);
    t = split ? (ht >> 1u) : ht; half = split ? (ht & 1u) : 0u;
    u32 tile_bm = split ? (NT * 16u) : (NT * 8u), max_t = min(rows, (rows / tile_bm) + count + 1u);
    td = meta + 1u + 3u * t; u32 row_off = half * (NT * 8u);
    if (td[2] <= row_off) return false;
    nr = min(NT * 8u, td[2] - row_off); rids = meta + 1u + 3u * max_t + td[1] + row_off;
    return true;
}
template <bool DUAL, u32 NT> static __device__ __forceinline__ u32 r2p_dn_start(
    const u32* meta, const u8* down_w, u32 rows, u32 n, u32 ffn, u32 count, u32 first, u32 dk2,
    u32 flags, r2_pf_dn_tile& pt) {
    const u32* td;
    if (!r2p_dn_loc<DUAL, NT>(meta, rows, n, count, flags, pt.ob0, pt.has1, pt.t, pt.half, td, pt.nr, pt.rids)) return 0u;
    pt.b = td[0]; if (pt.b >= count) return (R2_PF_MIX || (flags & R2_SKIP_ZERO) != 0u) ? 0u : 1u; (void)first; pt.raw = pt.b;
    pt.active_ti = (pt.nr + 7u) >> 3u;
    pt.keep_l2 = ((flags & R2_DN_SPLIT_HALF) != 0u && pt.half == 0u && td[2] > (NT * 8u))
                 || (pt.t + 1u < meta[0] && td[3] == pt.b);
    if (threadIdx.x == 0u && dk2 != 0u && pt.ob0 == 0u && pt.half == 0u && (pt.t == 0u || td[-3] != pt.b)) trellis::note_hit(down_w, pt.b);
    pt.mat = r2_mat(down_w, n, ffn, dk2, pt.b, pt.ek);
    return 2u;
}
template <bool DUAL, u32 NT> static __device__ __forceinline__ void r2p_dn_zero(
    const r2_pf_dn_tile& pt, void* out, u32 n, u32 flags, u32 rids[NT * 8u] R2P_RUN_P) {
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u;
    if (tid < pt.nr) rids[tid] = pt.rids[tid];
    prim::block_sync();
    [[maybe_unused]] bool out_bf16 = (flags & R2_OUT_BF16) != 0u; float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (u32 r = j; r < pt.nr; r += 8u) {
#if defined(R2_PF_OUT_I8) && R2_PF_OUT_I8
        u64 bbase = u64(rids[r]) * (n >> 7u) + pt.ob0; r2p_store_blk(out, bbase, z, lane);
        if constexpr (DUAL) { if (pt.has1) r2p_store_blk(out, bbase + 1u, z, lane); }
#else
        u64 rbase = u64(rids[r]) * n + (lane << 2u); r2p_store4(out, rbase + (pt.ob0 << 7u), out_bf16, z);
        if constexpr (DUAL) { if (pt.has1) r2p_store4(out, rbase + ((pt.ob0 + 1u) << 7u), out_bf16, z); }
#endif
#if R2_PF_RUN
        u64 mbase = u64(rids[r]) * (n / R2_PF_RUN), mcol = ((pt.ob0 << 7u) + (lane << 2u)) / R2_PF_RUN;
        r2p_run_mean(means, mbase + mcol, z, lane);
        if constexpr (DUAL) { if (pt.has1) r2p_run_mean(means, mbase + mcol + 128u / R2_PF_RUN, z, lane); }
#endif
    }
}
template <u32 WW, u32 NT> static __device__ __forceinline__ void r2p_dn_epi(
    const float acc[NT][4], const void* down_sv, const void* signs_out, void* out, u32 ob,
    u32 raw, u32 nr, u32 n, u32 flags, bool sync0, u32 j, u32 lane, r2_pf_dn_smem<WW, NT>& sm R2P_RUN_P) {
    u32 base_col = (ob << 7u) + (lane << 2u), col = (j << 4u) + (lane >> 2u), rc = (lane & 3u) << 1u;
    [[maybe_unused]] bool out_bf16 = (flags & R2_OUT_BF16) != 0u; float sc[4], sg[4];
    r2_scale4<0>(down_sv, u64(raw) * n + base_col, sc);
    if ((flags & R2_HAS_SIGNS_OUT) != 0u) {
        trellis::load_e4_as(signs_out, base_col, (flags & R2_SIGNS_OUT_BF16) != 0u, sg);
        sc[0] *= sg[0]; sc[1] *= sg[1]; sc[2] *= sg[2]; sc[3] *= sg[3];
    }
    constexpr u32 EP_TI = r2_pf_dn_smem<WW, NT>::EP_TI;
#pragma unroll 1
    for (u32 h = 0u; h < NT && (h << 3u) < nr; h += EP_TI) {
        u32 r_off = h << 3u, cnt = min(EP_TI * 8u, nr - r_off); if (sync0 || h > 0u) prim::block_sync();
        r2a_scatter<NT, EP_TI>(acc, sm.e.out, h, (nr + 7u) >> 3u, col, rc);
        prim::block_sync();
#pragma unroll 1
        for (u32 r = j; r < cnt; r += 8u) {
            float v[4]; trellis::load4(&sm.e.out[r][lane << 2u], v); trellis::wht128(v, trellis::INV_SQRT128);
            float4 o = make_float4(v[0] * sc[0], v[1] * sc[1], v[2] * sc[2], v[3] * sc[3]);
#if R2_PF_MIX
            if (out_bf16) { o.x = prim::round_bf16(o.x); o.y = prim::round_bf16(o.y); o.z = prim::round_bf16(o.z); o.w = prim::round_bf16(o.w); }
            r2p_add4(reinterpret_cast<float*>(out) + u64(sm.e.rids[r_off + r]) * n + base_col, o, sm.e.wts[r_off + r]);
#elif defined(R2_PF_OUT_I8) && R2_PF_OUT_I8
            r2p_store_blk(out, u64(sm.e.rids[r_off + r]) * (n >> 7u) + ob, o, lane);
#else
            r2p_store4(out, u64(sm.e.rids[r_off + r]) * n + base_col, out_bf16, o);
#endif
#if R2_PF_RUN
            r2p_run_mean(means, u64(sm.e.rids[r_off + r]) * (n / R2_PF_RUN) + base_col / R2_PF_RUN, o, lane);
#endif
        }
    }
}
template <bool DUAL, u32 WW, u32 NT> static __device__ __forceinline__ void r2p_dn_flush(
    float acc0[NT][4], float (*acc1)[4], const u32* meta, const void* down_sv,
    const void* signs_out, void* out, u32 rows, u32 n, u32 count, u32 flags, u32 tid, u32 j,
    u32 lane, r2_pf_dn_smem<WW, NT>& sm R2P_RUN_P R2P_MIX_P) {
    u32 ob0, t, half, nr; bool has1; const u32* td; const u32* rids;
    r2p_dn_loc<DUAL, NT>(meta, rows, n, count, flags, ob0, has1, t, half, td, nr, rids);
    prim::block_sync();
    if (tid < nr) {
        u32 rid = rids[tid];
#if R2_PF_MIX
        sm.e.rids[tid] = rid / mix_k;
        sm.e.wts[tid] = ((flags & R2_MIX_W_BF16) != 0u) ? prim::from_bf16(reinterpret_cast<const u16*>(wts)[rid]) : reinterpret_cast<const float*>(wts)[rid];
#else
        sm.e.rids[tid] = rid;
#endif
    }
    r2p_dn_epi<WW, NT>(acc0, down_sv, signs_out, out, ob0, td[0], nr, n, flags, false, j, lane, sm R2P_RUN_A);
    if (DUAL && has1) r2p_dn_epi<WW, NT>(acc1, down_sv, signs_out, out, ob0 + 1u, td[0], nr, n, flags, true, j, lane, sm R2P_RUN_A);
}
template <u32 K2, u32 BOOK, bool DUAL, u32 WW, u32 NT> static __device__ __forceinline__ void r2p_dn_body(
    const float* down_pre_f, const u32* meta, const u8* down_w, const void* down_sv,
    const void* signs_out, void* out, u32 rows, u32 n, u32 ffn, u32 count, u32 flags,
    const r2_pf_dn_tile& pt, r2_pf_dn_smem<WW, NT>& sm R2P_RUN_P R2P_MIX_P) {
    constexpr u32 TB = 16u * K2; constexpr u32 BS = r2p_k_smem<WW, NT>::BS;
    constexpr u32 WS = r2p_k_smem<WW, NT>::WS; constexpr u32 STRIDE = R2_PF_SLOT(NT);
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u, chunks = ffn >> 7u;
    bool split = (flags & R2_DN_SPLIT_HALF) != 0u; u32 c_step = split ? (2u * STRIDE) : STRIDE;
    u32 sc_off = split ? ((2u - pt.half) * NT * R2_PF_TILE + pt.half * NT * R2_PF_SCALES) : (NT * R2_PF_TILE);
    const u32* dslot = reinterpret_cast<const u32*>(down_pre_f) + u64(pt.t) * chunks * c_step
                       + (pt.half ? u64(NT * R2_PF_TILE) : 0ull);
    bool in_side = (trellis::word(down_w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 stride = (in_side ? u64(n >> 1u) : 64ull) * u64(TB);
    u64 ob_step = (in_side ? 64ull : u64(ffn >> 1u)) * u64(TB); const u8* base0 = pt.mat + u64(pt.ob0) * ob_step;
    bool aln = (reinterpret_cast<u64>(pt.mat) & 15ull) == 0ull;
#if R2_PF_MX8
    if constexpr (WW == 0u && BOOK == trellis::BOOK_MUL1 && (K2 == 4u || (!DUAL && K2 == 6u))) {
        u64 pol = trellis::w_cache_pol(pt.keep_l2); u32 raw0[4], raw1[4];
        const u8* wg0 = base0 + (K2 == 4u ? ((j << 6u) + ((lane >> 4u) << 9u) + ((lane & 15u) << 2u))
                                          : (j * 96u + (lane << 2u)));
        const u8* wg1 = wg0 + ob_step;
        u32 i0 = ((lane + 31u) >> 1u) & 15u, i1 = ((lane + 1u) >> 1u) & 15u, sh = (lane & 1u) ? 2u : 18u;
        trellis::word_map wm = trellis::map_word<3u>(lane);
        r2p_cp_btab<NT>(sm.k.btab[0], dslot, tid, pt.active_ti);
#pragma unroll
        for (u32 p = 0u; p < 4u; p++) {
            if constexpr (K2 == 4u) {
                raw0[p] = trellis::ld_w_u32(wg0 + (p << 10u), pol);
                if constexpr (DUAL) raw1[p] = pt.has1 ? trellis::ld_w_u32(wg1 + (p << 10u), pol) : 0u;
            } else {
                raw0[p] = (lane < 24u) ? trellis::ld_w_u32(wg0 + p * 1536u, pol) : 0u;
                raw1[p] = (lane < 24u) ? trellis::ld_w_u32(wg0 + p * 1536u + 768u, pol) : 0u;
            }
        }
        float acc0[NT][4] = {}, acc1[NT][4] = {};
        for (u32 c = 0u; c < chunks; c++) {
            u32 bst = c & 1u; bool has_nxt = (c + 1u < chunks);
            matmul::cp_wait0(); prim::block_sync();
            if (has_nxt) {
                dslot += c_step; r2p_cp_btab<NT>(sm.k.btab[bst ^ 1u], dslot, tid, pt.active_ti);
                wg0 += stride; if constexpr (K2 == 4u && DUAL) wg1 += stride;
            }
            if constexpr (K2 == 4u && !DUAL) trellis::run_mma_k2_mul1_mx8<NT, true>(wg0, has_nxt, pol, sm.k.btab[bst], lane, i0, i1, sh, pt.active_ti, raw0, acc0);
            else if constexpr (K2 == 4u) r2p_run_mma_k2_mul1_dual<NT>(wg0, wg1, has_nxt, pt.has1, pol, sm.k.btab[bst], lane, i0, i1, sh, pt.active_ti, raw0, raw1, acc0, acc1);
            else trellis::run_mma_k3_mul1_mx8<NT, true>(wg0, has_nxt, pol, sm.k.btab[bst], lane, wm, pt.active_ti, raw0, raw1, acc0);
        }
        r2p_dn_flush<DUAL, WW, NT>(acc0, DUAL ? acc1 : nullptr, meta, down_sv, signs_out, out, rows, n, count, flags, tid, j, lane, sm R2P_RUN_A R2P_MIX_A);
        return;
    } else if constexpr (WW == 0u && !DUAL && K2 <= 8u
                         && (BOOK == trellis::BOOK_PMUL1X_F16 || BOOK == trellis::BOOK_MUL1_F16
                             || trellis::e4m3_pair(BOOK))) {
        constexpr u32 TW = 4u * K2, STEP = 256u * K2, HALF = 128u * K2;
        u64 pol = trellis::w_cache_pol(pt.keep_l2); u32 raw0[4], raw1[4];
        const u8* wg0 = base0 + (K2 == 4u ? ((j << 6u) + ((lane >> 4u) << 9u) + ((lane & 15u) << 2u))
                                          : (j * TB + (lane << 2u)));
        trellis::word_map wm = trellis::book_map<K2, BOOK, true>(lane);
        bool w_ok = (TW == 32u) || (lane < TW);
        r2p_cp_btab<NT>(sm.k.btab[0], dslot, tid, pt.active_ti);
#pragma unroll
        for (u32 p = 0u; p < 4u; p++) {
            if constexpr (K2 == 4u) raw0[p] = trellis::ld_w_u32(wg0 + (p << 10u), pol);
            else { raw0[p] = w_ok ? trellis::ld_w_u32(wg0 + p * STEP, pol) : 0u; raw1[p] = w_ok ? trellis::ld_w_u32(wg0 + p * STEP + HALF, pol) : 0u; }
        }
        float acc0[NT][4] = {};
        for (u32 c = 0u; c < chunks; c++) {
            u32 bst = c & 1u; bool has_nxt = (c + 1u < chunks);
            matmul::cp_wait0(); prim::block_sync();
            if (has_nxt) { dslot += c_step; r2p_cp_btab<NT>(sm.k.btab[bst ^ 1u], dslot, tid, pt.active_ti); wg0 += stride; }
            r2p_run_mma_k2_l2_mx8<K2, BOOK, NT>(wg0, has_nxt, pol, sm.k.btab[bst], lane, wm, pt.active_ti, raw0, raw1, acc0);
        }
        trellis::scale_acc<BOOK, NT>(acc0);
        r2p_dn_flush<false, WW, NT>(acc0, nullptr, meta, down_sv, signs_out, out, rows, n, count, flags, tid, j, lane, sm R2P_RUN_A R2P_MIX_A);
        return;
    } else
#endif
    {
        trellis::word_map wm = trellis::book_map<K2, BOOK, R2_PF_MX8 != 0>(lane);
        float acc0[NT][4] = {}, acc1[DUAL ? NT : 1u][4] = {};
#if R2A_SM120
        if constexpr (!DUAL) if (r2a_kloop<K2, BOOK, WW, NT>(sm.k, dslot, c_step, base0, stride, chunks, pt.keep_l2, tid, j, lane, pt.active_ti, wm, acc0, sc_off)) goto dn_done;
#endif
#if !R2_PF_MX8 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (WS == 2u) { if (aln) {
            if constexpr (!DUAL) r2p_cp_loop_1<K2, BOOK, WW, NT>(sm.k, dslot, c_step, base0, stride, chunks, tid, j, lane, pt.active_ti, wm, acc0, sc_off);
            else {
                if (chunks > 0u) r2p_cp_bw<K2, NT>(sm.k.btab[0], sm.k.wtiles[0], dslot, base0, tid, pt.active_ti, sc_off);
                for (u32 c = 0u; c < chunks; c++) {
                    u32 bs = c & 1u; bool has_nxt = (c + 1u < chunks); matmul::cp_wait0(); prim::block_sync();
                    if (pt.has1) { r2p_cp_w<K2>(sm.k.wtiles[1], base0 + ob_step, tid); matmul::cp_commit(); }
                    r2p_run_mma<K2, BOOK, NT>(sm.k.wtiles[0], sm.k.btab[bs], j, lane, pt.active_ti, wm, acc0);
                    if (pt.has1) { matmul::cp_wait0(); prim::block_sync(); } else if (has_nxt) prim::block_sync();
                    if (has_nxt) { dslot += c_step; base0 += stride; r2p_cp_bw<K2, NT>(sm.k.btab[bs ^ 1u], sm.k.wtiles[0], dslot, base0, tid, pt.active_ti, sc_off); }
                    if (pt.has1) r2p_run_mma<K2, BOOK, NT>(sm.k.wtiles[1], sm.k.btab[bs], j, lane, pt.active_ti, wm, acc1);
                }
            }
            goto dn_done;
        } }
#endif
        if constexpr (WW > 0u) {
            u32 pref[trellis::blk_regs<K2>]; r2p_cp_btab<NT>(sm.k.btab[0], dslot, tid, pt.active_ti, sc_off); r2p_ld_w<K2>(base0, tid, aln, pt.keep_l2, pref);
            if constexpr (WS == 2u) trellis::blk_store_k2<K2>(pref, tid, sm.k.wtiles[0]); u32 bs = 0u;
            for (u32 c = 0u; c < chunks; c++) {
                u32 bs_nxt = (BS == 3u) ? ((bs + 1u == 3u) ? 0u : (bs + 1u)) : (bs ^ 1u); bool has_nxt = (c + 1u < chunks);
                u32* wt0 = (!DUAL && WS == 2u && (c & 1u)) ? sm.k.wtiles[1] : sm.k.wtiles[0];
                if constexpr (WS == 1u) { trellis::blk_store_k2<K2>(pref, tid, wt0); if constexpr (!DUAL) r2p_pref_next<K2>(base0, stride, has_nxt, tid, aln, pt.keep_l2, pref); }
                r2p_step_btab<NT>(sm.k.btab[bs_nxt], dslot, c_step, has_nxt, tid, pt.active_ti, sc_off);
                if constexpr (DUAL) { if (pt.has1) r2p_ld_w<K2>(base0 + ob_step, tid, aln, pt.keep_l2, pref); }
                else if constexpr (WS == 2u) r2p_pref_next<K2>(base0, stride, has_nxt, tid, aln, pt.keep_l2, pref);
                r2p_run_mma<K2, BOOK, NT>(wt0, sm.k.btab[bs], j, lane, pt.active_ti, wm, acc0);
                if constexpr (DUAL) {
                    u32* wt1 = (WS == 2u) ? sm.k.wtiles[1] : sm.k.wtiles[0];
                    if (pt.has1) { if constexpr (WS == 1u) prim::block_sync(); trellis::blk_store_k2<K2>(pref, tid, wt1); prim::block_sync(); }
                    r2p_pref_next<K2>(base0, stride, has_nxt, tid, aln, pt.keep_l2, pref);
                    if (pt.has1) r2p_run_mma<K2, BOOK, NT>(wt1, sm.k.btab[bs], j, lane, pt.active_ti, wm, acc1);
                }
                if (has_nxt) {
                    if constexpr (WS == 2u) { if constexpr (DUAL) { if (!pt.has1) prim::block_sync(); } trellis::blk_store_k2<K2>(pref, tid, (!DUAL && (c & 1u) == 0u) ? sm.k.wtiles[1] : sm.k.wtiles[0]); }
                    else prim::block_sync();
                }
                bs = bs_nxt;
            }
        }
#if !R2_PF_MX8 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    dn_done:;
#endif
        trellis::scale_acc<BOOK, NT>(acc0);
        if constexpr (DUAL) { if (pt.has1) trellis::scale_acc<BOOK, NT>(acc1); }
        r2p_dn_flush<DUAL, WW, NT>(acc0, DUAL ? acc1 : nullptr, meta, down_sv, signs_out, out, rows, n, count, flags, tid, j, lane, sm R2P_RUN_A R2P_MIX_A);
    }
}
template <bool DUAL, u32 NT> struct r2_pf_dn_run {
    template <u32 K2, u32 BOOK> struct at {
        static __device__ __noinline__ void run(const float* down_pre_f, const u32* meta, const u8* down_w,
            const void* down_sv, const void* signs_out, void* out, u32 rows, u32 n, u32 ffn, u32 count,
            u32 flags, const r2_pf_dn_tile& pt, r2_pf_dn_smem<2048u, NT>& sm R2P_RUN_P R2P_MIX_P) {
            r2p_dn_body<K2, BOOK, DUAL, 2048u, NT>(down_pre_f, meta, down_w, down_sv, signs_out, out, rows, n, ffn, count, flags, pt, sm R2P_RUN_A R2P_MIX_A);
        }
    };
};
#define R2_PF_DN_ARGS                                                                              \
    const float* down_pre_f, const u32* meta, const u8* down_w, const void* down_sv,              \
    const void* signs_out, void* out, u32 rows, u32 n, u32 ffn, u32 count, u32 first, u32 dk2,     \
    u32 dbook, u32 flags R2P_RUN_P R2P_MIX_P
#define R2_PF_DN_PROLOGUE(DUAL, K2ARG, WW, NT)                                                     \
    R2_DN_PDL()                                                                                    \
    if (blockIdx.y >= (meta[0] << (((flags & R2_DN_SPLIT_HALF) != 0u) ? 1u : 0u))) return;         \
    __shared__ r2_pf_dn_tile pt; __shared__ u32 status; __shared__ r2_pf_dn_smem<WW, NT> sm;       \
    if (threadIdx.x == 0u)                                                                         \
        status = r2p_dn_start<DUAL, NT>(meta, down_w, rows, n, ffn, count, first, K2ARG, flags, pt); \
    prim::block_sync(); if (status == 0u) return;                                                  \
    if constexpr (!R2_PF_MIX) { if (status == 1u) { r2p_dn_zero<DUAL, NT>(pt, out, n, flags, sm.e.rids R2P_RUN_A); return; } }
#define R2_PF_DN_FAST(NAME, K2, BOOK, DUAL, WW, NT)                                                \
    extern "C" __global__ __launch_bounds__(R2_THREADS, R2_PF_DN_BLK) void R2_DN_ENTRY(NAME)(R2_PF_DN_ARGS) { \
        R2_DN_PDL() (void)dk2; (void)dbook;                                                        \
        if (blockIdx.y >= (meta[0] << (((flags & R2_DN_SPLIT_HALF) != 0u) ? 1u : 0u))) return;     \
        r2_pf_dn_tile pt;                                                                          \
        u32 status = r2p_dn_start<DUAL, NT>(meta, down_w, rows, n, ffn, count, first, K2, flags, pt); \
        if (status == 0u) return;                                                                  \
        __shared__ r2_pf_dn_smem<WW, NT> sm;                                                       \
        if constexpr (!R2_PF_MIX) { if (status == 1u) { r2p_dn_zero<DUAL, NT>(pt, out, n, flags, sm.e.rids R2P_RUN_A); return; } } \
        r2p_dn_body<K2, BOOK, DUAL, WW, NT>(down_pre_f, meta, down_w, down_sv, signs_out, out, rows, n, ffn, count, flags, pt, sm R2P_RUN_A R2P_MIX_A); \
    }
#define R2_PF_DN_GEN(NAME, DUAL, NT)                                                               \
    extern "C" __global__ __launch_bounds__(R2_THREADS, R2_PF_DN_BLK) void R2_DN_ENTRY(NAME)(R2_PF_DN_ARGS) { \
        R2_PF_DN_PROLOGUE(DUAL, dk2, 2048u, NT)                                                    \
        r2p_dispatch<r2_pf_dn_run<DUAL, NT>::at>(pt.ek, dbook, down_pre_f, meta, down_w, down_sv,  \
                                                 signs_out, out, rows, n, ffn, count, flags, pt, sm R2P_RUN_A R2P_MIX_A); \
    }
#if R2_PF_MX8
#if defined(R2_PF_K2_BOOK) && defined(R2_PF_K2_BITS)
#define R2_PF_K2_WW ((R2_PF_K2_BITS <= 8u && R2_PF_K2_BOOK >= 2u && R2_PF_K2_BOOK <= 5u) ? 0u : (256u * R2_PF_K2_BITS))
#define R2_PF_DN_FAMILY(PRE, DUAL, NT) \
    R2_PF_DN_FAST(PRE##_k2_mx8, R2_PF_K2_BITS, R2_PF_K2_BOOK, DUAL, ((DUAL) ? (256u * R2_PF_K2_BITS) : R2_PF_K2_WW), NT)
#else
#define R2_PF_DN_FAMILY(PRE, DUAL, NT)                                                             \
    R2_PF_DN_FAST(PRE##_k2_mul1, 4u, trellis::BOOK_MUL1, DUAL, 0u, NT)                             \
    R2_PF_DN_FAST(PRE##_k3_mul1, 6u, trellis::BOOK_MUL1, DUAL, ((!(DUAL) && (NT) == 16u) ? 0u : 1536u), NT) \
    R2_PF_DN_FAST(PRE##_k4_mul1, 8u, trellis::BOOK_MUL1, DUAL, 2048u, NT)                          \
    R2_PF_DN_FAST(PRE##_k3_pmcgx, 6u, trellis::BOOK_PMCGX, DUAL, 1536u, NT)                        \
    R2_PF_DN_FAST(PRE##_k4_pmcgx, 8u, trellis::BOOK_PMCGX, DUAL, 2048u, NT)                        \
    R2_PF_DN_GEN(PRE##_gen, DUAL, NT)
#endif
#else
#define R2_PF_DN_NAME(x) R2_PF_FN(x)
#if defined(R2_PF_K2_BOOK) && defined(R2_PF_K2_BITS)
#define R2_PF_DN_FAMILY(PRE, DUAL, NT) \
    R2_PF_DN_FAST(R2_PF_DN_NAME(PRE##_k2), R2_PF_K2_BITS, R2_PF_K2_BOOK, DUAL, r2a_ww(R2_PF_K2_BITS, R2_PF_K2_BOOK, DUAL, NT), NT)
#else
#define R2_PF_DN_FAMILY(PRE, DUAL, NT) R2_PF_DN_GEN(R2_PF_DN_NAME(PRE##_k2), DUAL, NT)
#endif
#endif
#if !defined(R2_PF_KIND) || R2_PF_KIND == 3
#ifdef R2_PF_BM32
R2_PF_DN_FAMILY(r2_pf32_dn1, false, 4u)
#else
R2_PF_DN_FAMILY(r2_pf_dn1, false, 8u)
#endif
#endif
#if !defined(R2_PF_KIND) || R2_PF_KIND == 4
#ifdef R2_PF_BM32
R2_PF_DN_FAMILY(r2_pf32_dn2, true, 4u)
#else
R2_PF_DN_FAMILY(r2_pf_dn2, true, 8u)
#endif
#endif
#if (R2_PF_MX8 || (defined(R2_PF_A8) && defined(R2_PF_K2_BOOK) && defined(R2_PF_K2_BITS))) && (!defined(R2_PF_KIND) || R2_PF_KIND == 6)
R2_PF_DN_FAMILY(r2_pf16_dn1, false, 16u)
#endif
#undef R2_PF_DN_FAMILY
#undef R2_PF_K2_WW
#undef R2_PF_DN_NAME
#undef R2_PF_DN_FAST
#undef R2_PF_DN_GEN
#undef R2_PF_DN_PROLOGUE
#endif
#endif
