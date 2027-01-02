#include <tessera/1/core>
#include <tessera/1/mma>
#include "common.cuh"

#if defined(TESSERA_CUDA)

#define MM_BF_THREADS 256
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
#define MM_BF_D64 2
#define MM_BF_D128 1
#else
#define MM_BF_D64 3
#define MM_BF_D128 2
#endif
#ifndef MM_BF64_BLK
#define MM_BF64_BLK MM_BF_D64
#endif
#ifndef MM_BF64_SK_BLK
#define MM_BF64_SK_BLK MM_BF_D64
#endif
#ifndef MM_BF128_BLK
#define MM_BF128_BLK MM_BF_D128
#endif
#ifndef MM_BF128X128_BLK
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define MM_BF128X128_BLK 1
#else
#define MM_BF128X128_BLK MM_BF_D128
#endif
#endif
#ifndef MM_MXI8_BLK
#define MM_MXI8_BLK 2
#endif
#ifndef MM_MXI8_SK_BLK
#define MM_MXI8_SK_BLK 2
#endif
#ifndef MM_MXI8_BIG_BLK
#define MM_MXI8_BIG_BLK 2
#endif

static __device__ __forceinline__ void bf_cp16(void* dst, const void* src, bool ok) {
#if defined(X_F16)
    matmul::cp16(dst, src, ok);
#else
    matmul::cp16_bf16(dst, src, ok);
#endif
}
static __device__ __forceinline__ void bf_cp16_evict(void* dst, const void* src, bool ok, u64 wp) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    matmul::cp16_evict(dst, src, ok, wp);
#elif defined(W_F16)
    (void)wp; *reinterpret_cast<uint4*>(dst) = ok ? matmul::ld_nc4(src) : make_uint4(0u, 0u, 0u, 0u);
#else
    (void)wp; *reinterpret_cast<uint4*>(dst) = ok ? dl_bf16_u4(matmul::ld_nc4(src)) : make_uint4(0u, 0u, 0u, 0u);
#endif
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ void bf_cp16_s(u32 sdst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sdst), "l"(src));
}
static __device__ __forceinline__ void bf_cp16_sz(u32 sdst, const void* src, const void* safe, bool ok) {
    u32 sz = ok ? 16u : 0u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sdst), "l"(ok ? src : safe), "r"(sz));
}
static __device__ __forceinline__ void bf_cp16_ev_s(u32 sdst, const void* src, u64 wp) {
#if __CUDA_ARCH__ >= 900
    (void)wp; bf_cp16_s(sdst, src);
#else
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(sdst), "l"(src), "l"(wp));
#endif
}
static __device__ __forceinline__ void bf_cp16_ev_sz(
    u32 sdst, const void* src, const void* safe, bool ok, u64 wp) {
#if __CUDA_ARCH__ >= 900
    (void)wp; bf_cp16_sz(sdst, src, safe, ok);
#else
    u32 sz = ok ? 16u : 0u;
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                 :: "r"(sdst), "l"(ok ? src : safe), "r"(sz), "l"(wp));
#endif
}
static __device__ __forceinline__ void bf_ldm4(u32 d[4], u32 s) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(s));
}
template <u32 KS>
static __device__ __forceinline__ void bf_ld_b_s(u32 sx_k, u32 b[4][2]) {
    constexpr u32 R16 = KS << 6u;
    u32 t0[4], t1[4];
    bf_ldm4(t0, sx_k);
    bf_ldm4(t1, sx_k + R16);
    b[0][0] = t0[0]; b[0][1] = t0[1]; b[1][0] = t0[2]; b[1][1] = t0[3];
    b[2][0] = t1[0]; b[2][1] = t1[1]; b[3][0] = t1[2]; b[3][1] = t1[3];
}
template <u32 KS_N, u32 NI, u32 KS, typename Acc>
static __device__ __forceinline__ void bf_mma_s(u32 sx_s, u32 sw_s, Acc& acc) {
    constexpr u32 R16 = KS << 6u;
    if constexpr (NI == 1u) {
        u32 b[2][4][2], a[2][4];
        bf_ldm4(a[0], sw_s);
        bf_ld_b_s<KS>(sx_s, b[0]);
#pragma unroll
        for (u32 k = 0u; k < KS_N; k++) {
            if (k + 1u < KS_N) {
                u32 xk = (k + 1u) << 5u;
                bf_ldm4(a[(k + 1u) & 1u], sw_s ^ xk);
                bf_ld_b_s<KS>(sx_s ^ xk, b[(k + 1u) & 1u]);
            }
#pragma unroll
            for (u32 mi = 0u; mi < 4u; mi++) matmul::mma_half(acc[0][mi], a[k & 1u], b[k & 1u][mi]);
        }
    } else {
#pragma unroll
        for (u32 k = 0u; k < KS_N; k++) {
            u32 sx_k = (k == 0u) ? sx_s : (sx_s ^ (k << 5u));
            u32 sw_k = (k == 0u) ? sw_s : (sw_s ^ (k << 5u));
            u32 b[4][2], a[2][4];
            bf_ld_b_s<KS>(sx_k, b);
            bf_ldm4(a[0], sw_k);
#pragma unroll
            for (u32 ni = 0u; ni < NI; ni++) {
                if (ni + 1u < NI) bf_ldm4(a[(ni + 1u) & 1u], sw_k + (ni + 1u) * R16);
#pragma unroll
                for (u32 mi = 0u; mi < 4u; mi++) matmul::mma_half(acc[ni][mi], a[ni & 1u], b[mi]);
            }
        }
    }
}
#endif
template <bool FULL>
static __device__ __forceinline__ void bf_cp_pair(
    u32 sdst, u32 (*dst)[16], u32 tr, u32 tsw, const u16* p0, u64 k64,
    const u16* safe, u32 okm, u32 sh, bool kok, bool ev, u64 wp) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    (void)dst; (void)tr; (void)tsw;
    if constexpr (FULL) {
        (void)safe; (void)okm; (void)sh; (void)kok;
        if (ev) { bf_cp16_ev_s(sdst, p0, wp); bf_cp16_ev_s(sdst + 4096u, p0 + k64, wp); }
        else { bf_cp16_s(sdst, p0); bf_cp16_s(sdst + 4096u, p0 + k64); }
    } else {
        bool o0 = ((okm >> sh) & 1u) && kok, o1 = ((okm >> (sh + 1u)) & 1u) && kok;
        if (ev) { bf_cp16_ev_sz(sdst, p0, safe, o0, wp); bf_cp16_ev_sz(sdst + 4096u, p0 + k64, safe, o1, wp); }
        else { bf_cp16_sz(sdst, p0, safe, o0); bf_cp16_sz(sdst + 4096u, p0 + k64, safe, o1); }
    }
#else
    (void)sdst; (void)safe;
    bool o0 = FULL || (((okm >> sh) & 1u) && kok), o1 = FULL || (((okm >> (sh + 1u)) & 1u) && kok);
    if (ev) { bf_cp16_evict(&dst[tr][tsw], p0, o0, wp); bf_cp16_evict(&dst[tr + 64u][tsw], p0 + k64, o1, wp); }
    else { bf_cp16(&dst[tr][tsw], p0, o0); bf_cp16(&dst[tr + 64u][tsw], p0 + k64, o1); }
#endif
}
template <bool FULL, typename Iss, typename Mma>
static __device__ __forceinline__ void bf_pipe_128(u32 steps, Iss&& iss, Mma&& mma) {
#pragma unroll
    for (u32 p = 0u; p < 2u; p++) { if (p < steps) iss(p, p); else matmul::cp_commit(); }
    u32 s = 0u;
    if constexpr (FULL) {
        auto step_f = [&](u32 st, u32 ns, u32 si) {
            matmul::cp_wait1(); prim::block_sync(); iss(ns, si + 2u); mma(st);
        };
#pragma unroll 1
        for (; s + 4u < steps; s += 3u) { step_f(0u, 2u, s); step_f(1u, 0u, s + 1u); step_f(2u, 1u, s + 2u); }
    }
#pragma unroll 1
    for (u32 st = 0u, ns = 2u; s < steps;
         s++, st = (st == 2u) ? 0u : st + 1u, ns = (ns == 2u) ? 0u : ns + 1u) {
        u32 nxt = s + 2u; matmul::cp_wait1(); prim::block_sync();
        if (nxt < steps) iss(ns, nxt); else matmul::cp_commit();
        mma(st);
    }
}
static __device__ __forceinline__ void bf_cp16_z(
    void* dst, const void* src, const void* safe, bool ok, bool full) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 sdst = matmul::smem_addr(dst);
    if (full) bf_cp16_s(sdst, src); else bf_cp16_sz(sdst, src, safe, ok);
#else
    (void)safe; bf_cp16(dst, src, full || ok);
#endif
}
static __device__ __forceinline__ void bf_cp16_evict_z(
    void* dst, const void* src, const void* safe, bool ok, bool full, u64 wp) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 sdst = matmul::smem_addr(dst);
    if (full) bf_cp16_ev_s(sdst, src, wp); else bf_cp16_ev_sz(sdst, src, safe, ok, wp);
#else
    (void)safe; bf_cp16_evict(dst, src, full || ok, wp);
#endif
}
template <u32 KS_N, u32 NI, u32 KS, typename Acc>
static __device__ __forceinline__ void bf_mma_stage(
    const u32 (*sx)[KS], const u32 (*sw)[KS], u32 mb, u32 nb, u32 lane, Acc& acc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 lar = lane & 15u, lah = lane >> 4u, lbr = (lah << 3u) | (lane & 7u), lbh = (lane >> 3u) & 1u;
    u32 sx_s = matmul::smem_addr(&sx[mb + lbr][matmul::swiz<KS>(lbr, lbh)]);
    u32 sw_s = matmul::smem_addr(&sw[nb + lar][matmul::swiz<KS>(lar, lah)]);
    bf_mma_s<KS_N, NI, KS>(sx_s, sw_s, acc);
#else
    matmul::mma_stage<KS_N, NI, KS>(sx, sw, mb, nb, lane, acc);
#endif
}
#if !defined(X_BF16) && !defined(X_F16)
template <bool NC> static __device__ __forceinline__ float4 bf_ld4(const float* p) {
    if constexpr (NC) { uint4 u = matmul::ld_nc4(p); return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w)); }
    return *reinterpret_cast<const float4*>(p);
}
template <bool NC> static __device__ __forceinline__ void bf_ld8(
    const float* x, u32 r, u32 k, u32 kk, bool ok, float4& a, float4& b) {
    if (ok) { const float* p = x + u64(r) * k + kk; a = bf_ld4<NC>(p); b = bf_ld4<NC>(p + 4u); }
}
template <bool NC> static __device__ __forceinline__ void bf_pk_sm(
    u32* d, const float* x, u32 r, u32 k, u32 kk, bool ok) {
    float4 a = make_float4(0, 0, 0, 0), b = a; bf_ld8<NC>(x, r, k, kk, ok, a, b);
    *reinterpret_cast<uint4*>(d) = ok ? matmul::pk8_f32(a, b) : make_uint4(0, 0, 0, 0);
}
template <bool NC, u32 HALF, u32 KS> static __device__ __forceinline__ void bf_pk_pair(
    u32 (*sx)[KS], u32 tr, u32 tsw0, u32 tsw1, const float* x, u32 r0, u32 k, u32 kk, bool x0, bool x1) {
    bool ok = kk < k;
    bf_pk_sm<NC>(&sx[tr][tsw0], x, r0 + tr, k, kk, x0 && ok);
    bf_pk_sm<NC>(&sx[tr + HALF][tsw1], x, r0 + tr + HALF, k, kk, x1 && ok);
}
template <bool NC, u32 KS_N, u32 NI, u32 KS, u32 HALF, typename Acc>
static __device__ __forceinline__ void bf_mma_step(
    u32 (*sx_cur)[KS], u32 (*sx_nxt)[KS], const u32 (*sw_cur)[KS], const float* x,
    u32 r0, u32 k, u32 kn, u32 tr, u32 tsw0, u32 tsw1, bool x0, bool x1, bool hn,
    u32 m_base, u32 n_base, u32 lane, Acc& acc) {
    float4 v00 = make_float4(0, 0, 0, 0), v01 = v00, v10 = v00, v11 = v00;
    bool ko = hn && kn < k;
    bf_ld8<NC>(x, r0 + tr, k, kn, ko && x0, v00, v01);
    bf_ld8<NC>(x, r0 + tr + HALF, k, kn, ko && x1, v10, v11);
    bf_mma_stage<KS_N, NI, KS>(sx_cur, sw_cur, m_base, n_base, lane, acc);
    if (hn) {
        *reinterpret_cast<uint4*>(&sx_nxt[tr][tsw0]) = (ko && x0) ? matmul::pk8_f32(v00, v01) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sx_nxt[tr + HALF][tsw1]) = (ko && x1) ? matmul::pk8_f32(v10, v11) : make_uint4(0, 0, 0, 0);
    }
}
#endif

template <u32 BN> union alignas(128) bf_smem { struct { u32 sw[2][BN][32]; u32 sx[2][64][32]; } k; float out[64][BN + 4u]; };
union alignas(64) bf128x128_smem { struct { u32 sw[3][128][16]; u32 sx[3][128][16]; } k; float out[64][132]; };

template <u32 BN, bool SPLIT>
static __device__ __forceinline__ void fg_bf16_tile(
    const mma::x_t* x, const u16* w, const mma::o_t* other, const u8* bias_p,
    mma::y_t* out, u32 m, u32 n, u32 k, u32 mode, u32 ks, bf_smem<BN>& sm) {
    constexpr u32 NI = BN >> 6u, NSH = (BN == 128u) ? 7u : 6u, WNS = (BN == 128u) ? 5u : 4u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, nb = (n + BN - 1u) >> NSH, mb = (m + 63u) >> 6u;
    u32 ob = SPLIT ? (blockIdx.x % nb) : blockIdx.x, p = SPLIT ? (blockIdx.x / nb) : 0u;
    if (ob >= nb || p >= ks || blockIdx.y >= mb) return;
    u32 bx = ob, by = blockIdx.y; if constexpr (!SPLIT) matmul::swizzle(nb, mb, ob, blockIdx.y, bx, by);
    u32 n0 = bx << NSH, r0 = by << 6u, n_base = (warp & 3u) << WNS, m_base = (warp >> 2u) << 5u;
    u32 steps = (k + 63u) >> 6u, sp = SPLIT ? ((steps + ks - 1u) / ks) : steps;
    u32 s0 = SPLIT ? (p * sp) : 0u, s1 = SPLIT ? min(steps, s0 + sp) : steps;
    u32 tr = tid >> 3u, tc = tid & 7u, tsw = matmul::swiz<32u>(tr, tc);
    float acc[NI][4][4] = {};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
#if defined(X_BF16) || defined(X_F16)
    mma::sm70_bf_tile<BN, true>(x, w, sm.k.sw, sm.k.sx, n0, r0, m, n, k, s0, s1, tr, tc, tsw, m_base, n_base, lane, acc);
#else
    mma::sm70_bf_tile<BN, false>(x, w, sm.k.sw, sm.k.sx, n0, r0, m, n, k, s0, s1, tr, tc, tsw, m_base, n_base, lane, acc);
#endif
#else
    bool w_ok[4] = {n0 + tr < n, n0 + tr + 32u < n, BN == 128u && n0 + tr + 64u < n, BN == 128u && n0 + tr + 96u < n};
    bool x0 = r0 + tr < m, x1 = r0 + tr + 32u < m; u64 wp = matmul::evict_pol();
    bool full = (n0 + BN <= n) && (r0 + 64u <= m) && ((k & 63u) == 0u);
    u64 k32 = u64(k) << 5u;
    const u16* wp0 = w + u64(n0 + tr) * k + (tc << 3u);
#if defined(X_BF16) || defined(X_F16)
    const u16* xp0 = x + u64(r0 + tr) * k + (tc << 3u);
#endif
    auto issue = [&](u32 st, u32 si) {
        u32 off = si << 6u; bool kok = off + (tc << 3u) < k;
        const u16* wpi = wp0 + off;
#pragma unroll
        for (u32 q = 0u; q < (BN >> 5u); q++)
            bf_cp16_evict_z(&sm.k.sw[st][tr + (q << 5u)][tsw], wpi + u64(q) * k32, w, w_ok[q] && kok, full, wp);
#if defined(X_BF16) || defined(X_F16)
        const u16* xpi = xp0 + off;
        bf_cp16_z(&sm.k.sx[st][tr][tsw], xpi, x, x0 && kok, full);
        bf_cp16_z(&sm.k.sx[st][tr + 32u][tsw], xpi + k32, x, x1 && kok, full);
#endif
        matmul::cp_commit();
    };
    if (s0 < s1) {
        issue(0u, s0);
#if !defined(X_BF16) && !defined(X_F16)
        bf_pk_pair<false, 32u, 32u>(sm.k.sx[0], tr, tsw, tsw, x, r0, k, (s0 << 6u) + (tc << 3u), x0, x1);
#endif
    }
#if defined(X_BF16) || defined(X_F16)
    u32 s = s0;
#pragma unroll 1
    for (; s + 1u < s1; s += 2u) {
        issue(1u, s + 1u); matmul::cp_wait1(); prim::block_sync();
        bf_mma_stage<4u, NI, 32u>(sm.k.sx[0], sm.k.sw[0], m_base, n_base, lane, acc);
        prim::block_sync();
        bool hn = s + 2u < s1;
        if (hn) { issue(0u, s + 2u); matmul::cp_wait1(); } else { matmul::cp_wait0(); }
        prim::block_sync();
        bf_mma_stage<4u, NI, 32u>(sm.k.sx[1], sm.k.sw[1], m_base, n_base, lane, acc);
        if (hn) prim::block_sync();
    }
    if (s < s1) {
        matmul::cp_wait0(); prim::block_sync();
        bf_mma_stage<4u, NI, 32u>(sm.k.sx[0], sm.k.sw[0], m_base, n_base, lane, acc);
    }
#else
    for (u32 s = s0; s < s1; s++) {
        u32 st = (s - s0) & 1u, nxt = st ^ 1u; bool hn = s + 1u < s1;
        if (hn) { issue(nxt, s + 1u); matmul::cp_wait1(); } else { matmul::cp_wait0(); }
        prim::block_sync();
        bf_mma_step<false, 4u, NI, 32u, 32u>(sm.k.sx[st], sm.k.sx[nxt], sm.k.sw[st], x, r0, k, ((s + 1u) << 6u) + (tc << 3u), tr, tsw, tsw, x0, x1, hn, m_base, n_base, lane, acc);
        if (hn) prim::block_sync();
    }
#endif
#endif
    prim::block_sync(); matmul::stage_out<NI, BN + 4u>(sm.out, acc, m_base, n_base, lane); prim::block_sync();
    matmul::drain_out<(BN == 128u) ? 5u : 4u, BN + 4u, SPLIT>(sm.out, other, bias_p, out, r0, n0, m, n, mode, p, tid);
}

static __device__ __forceinline__ void bf128x128_swizzle(
    u32 nb, u32 mb, u32 ob, u32 by_in, u32 k, u32& bx, u32& by) {
    // 12 MiB L2 strip swizzle with lower DRAM sweep.
    u32 kk = max(k, 1u), sw_n = min(nb, max(4u, 49152u / kk));
#if defined(X_BF16) || defined(X_F16)
    constexpr u64 XM = 1ull; u32 sw_m = min(mb, max(4u, 49152u / kk));
#else
    constexpr u64 XM = 2ull; u32 sw_m = min(mb, max(4u, 24576u / kk));
#endif
    u32 sn = (nb + sw_n - 1u) / sw_n, sm = (mb + sw_m - 1u) / sw_m, lin = by_in * nb + ob;
    if (u64(mb) * XM + u64(sm) * u64(nb) < u64(nb) + u64(sn) * u64(mb) * XM) {
        u32 grp = sw_m * nb, g = lin / grp, rem = lin - g * grp, ht = min(sw_m, mb - g * sw_m);
        u32 xi = rem / ht; bx = (g & 1u) ? (nb - 1u - xi) : xi; by = g * sw_m + (rem - xi * ht);
    } else {
        u32 grp = sw_n * mb, g = lin / grp, rem = lin - g * grp, wd = min(sw_n, nb - g * sw_n);
        u32 yi = rem / wd; by = (g & 1u) ? (mb - 1u - yi) : yi; bx = g * sw_n + (rem - yi * wd);
    }
}

static __device__ __forceinline__ void fg_bf16_128x128(
    const mma::x_t* x, const u16* w, const mma::o_t* other, const u8* bias_p,
    mma::y_t* out, u32 m, u32 n, u32 k, u32 mode, bf128x128_smem& sm) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, wm = warp >> 1u;
    u32 nb = (n + 127u) >> 7u, mb = (m + 127u) >> 7u; if (blockIdx.x >= nb || blockIdx.y >= mb) return;
    u32 bx = blockIdx.x, by = blockIdx.y; bf128x128_swizzle(nb, mb, blockIdx.x, blockIdx.y, k, bx, by);
    u32 n0 = bx << 7u, r0 = by << 7u, m_base = wm << 5u, n_base = (warp & 1u) << 6u, steps = (k + 31u) >> 5u;
    u32 tr = tid >> 2u, tc = tid & 3u, tsw = matmul::swiz<16u>(tr, tc);
    float acc[4][4][4] = {}; u64 wp = matmul::evict_pol();
    bool full = (n0 + 128u <= n) && (r0 + 128u <= m) && ((k & 31u) == 0u);
    const u16* wp0 = w + u64(n0 + tr) * k + (tc << 3u); u64 k64 = u64(k) << 6u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 s_cp = matmul::smem_addr(&sm.k.sw[0][tr][tsw]);
#else
    u32 s_cp = 0u;
#endif
#if defined(X_BF16) || defined(X_F16)
    const u16* xp0 = x + u64(r0 + tr) * k + (tc << 3u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 lar = lane & 15u, lah = lane >> 4u, lbr = (lah << 3u) | (lane & 7u), lbh = (lane >> 3u) & 1u;
    u32 sw_ld0 = matmul::smem_addr(&sm.k.sw[0][n_base + lar][matmul::swiz<16u>(lar, lah)]);
    u32 sx_ld0 = matmul::smem_addr(&sm.k.sx[0][m_base + lbr][matmul::swiz<16u>(lbr, lbh)]);
#endif
    auto step_m = [&](u32 st) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        bf_mma_s<2u, 4u, 16u>(sx_ld0 + (st << 13u), sw_ld0 + (st << 13u), acc);
#else
        bf_mma_stage<2u, 4u, 16u>(sm.k.sx[st], sm.k.sw[st], m_base, n_base, lane, acc);
#endif
    };
    if (full) {
        auto iss_f = [&](u32 st, u32 si) {
            u32 off = si << 5u, sw_d = s_cp + (st << 13u);
            bf_cp_pair<true>(sw_d, sm.k.sw[st], tr, tsw, wp0 + off, k64, w, 0u, 0u, true, true, wp);
            bf_cp_pair<true>(sw_d + 24576u, sm.k.sx[st], tr, tsw, xp0 + off, k64, x, 0u, 2u, true, false, wp);
            matmul::cp_commit();
        };
        bf_pipe_128<true>(steps, iss_f, step_m);
    } else {
        u32 okm = u32(n0 + tr < n) | (u32(n0 + tr + 64u < n) << 1u) | (u32(r0 + tr < m) << 2u) | (u32(r0 + tr + 64u < m) << 3u);
        asm("" : "+r"(okm));
        auto iss_e = [&](u32 st, u32 si) {
            u32 off = si << 5u, sw_d = s_cp + (st << 13u);
            bool kok = off + (tc << 3u) < k;
            bf_cp_pair<false>(sw_d, sm.k.sw[st], tr, tsw, wp0 + off, k64, w, okm, 0u, kok, true, wp);
            bf_cp_pair<false>(sw_d + 24576u, sm.k.sx[st], tr, tsw, xp0 + off, k64, x, okm, 2u, kok, false, wp);
            matmul::cp_commit();
        };
        bf_pipe_128<false>(steps, iss_e, step_m);
    }
#else
    u32 okm = u32(n0 + tr < n) | (u32(n0 + tr + 64u < n) << 1u) | (u32(r0 + tr < m) << 2u) | (u32(r0 + tr + 64u < m) << 3u);
    asm("" : "+r"(okm));
    auto issue = [&](u32 st, u32 si) {
        u32 off = si << 5u, sw_d = s_cp + (st << 13u);
        if (full) bf_cp_pair<true>(sw_d, sm.k.sw[st], tr, tsw, wp0 + off, k64, w, 0u, 0u, true, true, wp);
        else bf_cp_pair<false>(sw_d, sm.k.sw[st], tr, tsw, wp0 + off, k64, w, okm, 0u, off + (tc << 3u) < k, true, wp);
        matmul::cp_commit();
    };
#pragma unroll
    for (u32 p = 0u; p < 2u; p++) {
        if (p < steps) {
            issue(p, p);
            bf_pk_pair<true, 64u, 16u>(sm.k.sx[p], tr, tsw, tsw, x, r0, k, (p << 5u) + (tc << 3u), (okm & 4u) != 0u, (okm & 8u) != 0u);
        } else { matmul::cp_commit(); }
    }
    for (u32 s = 0u, st = 0u, ns = 2u; s < steps; s++, st = (st == 2u) ? 0u : st + 1u, ns = (ns == 2u) ? 0u : ns + 1u) {
        u32 nxt = s + 2u; bool hn = nxt < steps; matmul::cp_wait1(); prim::block_sync();
        if (hn) issue(ns, nxt); else matmul::cp_commit();
        bf_mma_step<true, 2u, 4u, 16u, 64u>(sm.k.sx[st], sm.k.sx[ns], sm.k.sw[st], x, r0, k, (nxt << 5u) + (tc << 3u), tr, tsw, tsw, (okm & 4u) != 0u, (okm & 8u) != 0u, hn, m_base, n_base, lane, acc);
    }
#endif
    matmul::cp_wait0();
#pragma unroll 1
    for (u32 pass = 0u; pass < 2u; pass++) {
        prim::block_sync(); if ((wm >> 1u) == pass) matmul::stage_out<4u, 132u>(sm.out, acc, (wm & 1u) << 5u, n_base, lane); prim::block_sync();
        matmul::drain_out<5u, 132u, false>(sm.out, other, bias_p, out, r0 + (pass << 6u), n0, m, n, mode, 0u, tid);
    }
}

#if defined(MM_ROW_SCALE_ADD)
// BF16 Tensor-Core matmuls with row-scaled residual add.
extern "C" __global__ __launch_bounds__(MM_BF_THREADS, MM_BF128X128_BLK) void tessera_mm_bf128x128_rsa(const mma::x_t* x, const u16* w, const mma::o_t* o, const u8* b, mma::y_t* y, u32 m, u32 n, u32 k, u32 md) { __shared__ bf128x128_smem sm; fg_bf16_128x128(x, w, o, b, y, m, n, k, md, sm); }
extern "C" __global__ __launch_bounds__(MM_BF_THREADS, MM_BF128_BLK) void tessera_mm_bf128_rsa(const mma::x_t* x, const u16* w, const mma::o_t* o, const u8* b, mma::y_t* y, u32 m, u32 n, u32 k, u32 md) { __shared__ bf_smem<128u> sm; fg_bf16_tile<128u, false>(x, w, o, b, y, m, n, k, md, 1u, sm); }
extern "C" __global__ __launch_bounds__(MM_BF_THREADS, MM_BF64_BLK) void tessera_mm_bf64_rsa(const mma::x_t* x, const u16* w, const mma::o_t* o, const u8* b, mma::y_t* y, u32 m, u32 n, u32 k, u32 md) { __shared__ bf_smem<64u> sm; fg_bf16_tile<64u, false>(x, w, o, b, y, m, n, k, md, 1u, sm); }
#else
// 3-stage pipelined native BF16 Tensor-Core matmul, 128x128 per block.
extern "C" __global__ __launch_bounds__(MM_BF_THREADS, MM_BF128X128_BLK) void tessera_mm_bf128x128(const mma::x_t* x, const u16* w, const mma::o_t* o, const u8* b, mma::y_t* y, u32 m, u32 n, u32 k, u32 md) { __shared__ bf128x128_smem sm; fg_bf16_128x128(x, w, o, b, y, m, n, k, md, sm); }
// f32 rows to BF16 pairs, rounded as in the tiles.
extern "C" __global__ __launch_bounds__(MM_BF_THREADS) void tessera_mm_x_bf16(const float* x, u32* y, u64 n4) {
    u64 i = u64(blockIdx.x) * 256ull + threadIdx.x;
    if (i >= n4) return;
    float4 v = reinterpret_cast<const float4*>(x)[i];
    reinterpret_cast<uint2*>(y)[i] = make_uint2(mma::f32x2_to_bf16x2(v.x, v.y), mma::f32x2_to_bf16x2(v.z, v.w));
}
// MXINT8 weights on BF16 Tensor Cores, whole and split-K.
extern "C" __global__ __launch_bounds__(MM_BF_THREADS, MM_MXI8_BLK) void tessera_mm_mxi8(const mma::x_t* x, const u8* w, const mma::o_t* o, const u8* b, mma::y_t* y, u32 m, u32 n, u32 k, u32 md) { __shared__ matmul::mx8_smem<64u> sm; matmul::mx8_tile<64u, false>(x, w, o, b, y, m, n, k, md, 1u, sm); }
extern "C" __global__ __launch_bounds__(MM_BF_THREADS, MM_MXI8_SK_BLK) void tessera_mm_mxi8_sk(const mma::x_t* x, const u8* w, const mma::o_t* o, const u8* b, mma::y_t* y, u32 m, u32 n, u32 k, u32 md, u32 ks) { __shared__ matmul::mx8_smem<64u> sm; matmul::mx8_tile<64u, true>(x, w, o, b, y, m, n, k, md, ks, sm); }
extern "C" __global__ __launch_bounds__(MM_BF_THREADS, MM_MXI8_BIG_BLK) void tessera_mm_mxi8_128(const mma::x_t* x, const u8* w, const mma::o_t* o, const u8* b, mma::y_t* y, u32 m, u32 n, u32 k, u32 md) { __shared__ matmul::mx8_smem<128u> sm; matmul::mx8_tile<128u, false>(x, w, o, b, y, m, n, k, md, 1u, sm); }
// Pipelined native BF16 Tensor-Core matmul, 64x128 per block.
extern "C" __global__ __launch_bounds__(MM_BF_THREADS, MM_BF128_BLK) void tessera_mm_bf128(const mma::x_t* x, const u16* w, const mma::o_t* o, const u8* b, mma::y_t* y, u32 m, u32 n, u32 k, u32 md) { __shared__ bf_smem<128u> sm; fg_bf16_tile<128u, false>(x, w, o, b, y, m, n, k, md, 1u, sm); }
// Pipelined native BF16 Tensor-Core matmul, 64x64 per block.
extern "C" __global__ __launch_bounds__(MM_BF_THREADS, MM_BF64_BLK) void tessera_mm_bf64(const mma::x_t* x, const u16* w, const mma::o_t* o, const u8* b, mma::y_t* y, u32 m, u32 n, u32 k, u32 md) { __shared__ bf_smem<64u> sm; fg_bf16_tile<64u, false>(x, w, o, b, y, m, n, k, md, 1u, sm); }
// Split-K pipelined native BF16 Tensor-Core matmul, 64x64 per block.
extern "C" __global__ __launch_bounds__(MM_BF_THREADS, MM_BF64_SK_BLK) void tessera_mm_bf64_sk(const mma::x_t* x, const u16* w, const mma::o_t* o, const u8* b, mma::y_t* y, u32 m, u32 n, u32 k, u32 md, u32 ks) { __shared__ bf_smem<64u> sm; fg_bf16_tile<64u, true>(x, w, o, b, y, m, n, k, md, ks, sm); }
#endif

#endif
