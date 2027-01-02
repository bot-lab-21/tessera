// Persistent warp-specialized NVFP4 large-M prefill GEMM for Blackwell.
#include <tessera/1/core>
#include <tessera/1/mma>
#include "nvfp4_common.cuh"
#include "nvfp4_large_m_glu.cuh"
#include "nvfp4_large_m_conv.cuh"

#ifndef NV4LM_MULTI
#define NV4LM_MULTI 0
#endif
#ifndef NV4LM_STREAM_W
#define NV4LM_STREAM_W 0
#endif
#ifndef NV4LM_TAIL
#define NV4LM_TAIL 0
#endif
#ifndef NV4LM_CONV
#define NV4LM_CONV 0
#endif

#if defined(TESSERA_CUDA) && !NV4LM_GLU_PACK && (!defined(TESSERA_NVFP4_CORE_CUH) || NV4_MODE == 7) && defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)

#if NV4LM_MULTI
#define NV4LM_SLOT(i) , const u8* w##i, u8* y##i, u32 n##i
#define NV4LM_MORE NV4LM_SLOT(1) NV4LM_SLOT(2) NV4LM_SLOT(3)
#define NV4LM_NEXT(i) if (col >= nt) { col -= nt; wt = w##i; yt = y##i; nt = n##i; }
#define NV4LM_SELECT NV4LM_NEXT(1) NV4LM_NEXT(2) NV4LM_NEXT(3)
#define NV4LM_NTOTAL (u64(n) + u64(n1) + u64(n2) + u64(n3))
#else
#define NV4LM_MORE
#define NV4LM_SELECT
#define NV4LM_NTOTAL u64(n)
#endif

#define NV4LM_PICK_TILE(BN_VAL) \
    u32 bx = 0u, by = 0u; \
    nv4_swizzle_lin(nb, mb, tile_id, bx, by, sw); \
    const u8* wt = w; \
    u8* yt = y; \
    u32 nt = n; \
    u64 col = u64(bx) * u64(BN_VAL); \
    NV4LM_SELECT

namespace {

TESSERA_FN uint4 nv4lm_ld_u4_w(const u8* p) {
#if NV4LM_STREAM_W
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#else
    return __ldg(reinterpret_cast<const uint4*>(p));
#endif
}

template <bool STREAM_PAD>
struct alignas(128) Nv4LmSmem {
    u32 a[3][256][16];
    u32 sa[3][256][2];
    u32 b[3][128][16];
    u32 sb[3][128][2];
    u32 tmp[4][16][28];
    u64 full[3];
    u64 empty[3];
    u32 pad[STREAM_PAD ? 1044 : 148];
};
static_assert(sizeof(Nv4LmSmem<false>) == 90752u, "Nv4LmSmem<false> size mismatch");
static_assert(sizeof(Nv4LmSmem<true>) == 94336u, "Nv4LmSmem<true> size mismatch");

struct alignas(128) Nv4LmConvSmem {
    u32 a[3][256][16];
    u32 sa[3][256][2];
    u32 b[3][128][16];
    u32 sb[3][128][2];
    u32 tmp[4][16][28];
    u32 h[2][3][64];
    float2 ss[2][8][8];
    u32 flags[8];
    u64 full[3];
    u64 empty[3];
};
static_assert(sizeof(Nv4LmConvSmem) == 92800u, "Nv4LmConvSmem size mismatch");

struct Nv4LmGeom {
    u32 ns;
    u32 m_blk;
    const u8* x_sc;
    u64 w_row_bytes;
    bool has_k64_tail;
};

TESSERA_FN Nv4LmGeom nv4lm_geom(const u8* x, u32 m, u32 k) {
    u32 ns = (k + 127u) >> 7u;
    u32 m_blk = ((m + 255u) >> 8u) << 1u;
    return {ns, m_blk, x + u64(m_blk) * ns * 8192ull, u64(k >> 4u) * 9ull, (k & 64u) != 0u};
}

#if !NV4LM_TAIL
TESSERA_FN u32 nv4lm_sw(u32 k, u32 mb) {
#if NV4LM_STREAM_W
    return (k >= 12288u) ? ((mb <= 8u) ? 6u : 8u) : 8u;
#else
    return (k >= 12288u) ? ((mb <= 8u) ? 6u : 12u) : 8u;
#endif
}
#endif

template <u32 BN, u32 BM>
TESSERA_FN u32 nv4lm_tile_grid(u64 n_total, u32 m, u32& nb, u32& mb) {
    nb = static_cast<u32>((n_total + u64(BN - 1u)) / u64(BN));
    mb = (m + BM - 1u) / BM;
    return nb * mb;
}

struct Nv4LmProdIds {
    u32 ptid;
    u32 pwarp;
    u32 br_w;
    u32 br0;
    u32 q;
};

TESSERA_FN Nv4LmProdIds nv4lm_prod_ids(u32 tid, u32 warp, u32 lane, u32 prod_warp0) {
    u32 ptid = tid - prod_warp0 * 32u;
    return {ptid, warp - prod_warp0, lane >> 2u, ptid >> 2u, ptid & 3u};
}

TESSERA_FN u64 nv4lm_row_base(
    const u8* wt, u64 gn, u32 nt, u64 w_row_bytes, u32& off_out) {
    u64 bp = reinterpret_cast<u64>(wt + 4ull) + (gn < nt ? gn : 0ull) * w_row_bytes;
    off_out = (static_cast<u32>(bp) & 15u) >> 2u;
    return bp;
}

TESSERA_FN bool nv4lm_full_b(
    const u8* wt, const u8* w_end, u32 nt, u64 n0, u64 bn, u64 w_row_bytes, u32 ns) {
    u64 max_rp = reinterpret_cast<u64>(wt + 4ull) + (n0 + bn - 1ull) * w_row_bytes
               + u64(ns > 0u ? ns - 1u : 0u) * 72ull;
    return (n0 + bn <= nt)
        && ((n0 > 0ull) || ((reinterpret_cast<u64>(wt) & 15ull) == 0ull))
        && (((max_rp & ~15ull) + 96ull) <= reinterpret_cast<u64>(w_end));
}

template <bool FP>
TESSERA_FN void nv4lm_ldg_row(
    u64 bp, u64 gn, u32 nt, u64 s_off, u32 q, bool full_b,
    const u8* wt, const u8* w_end, uint4& va, uint4& vb) {
    u64 rp = bp + s_off;
    const u8* aln = reinterpret_cast<const u8*>(rp & ~15ull);
    if (FP || full_b) {
        va = nv4lm_ld_u4_w(aln + (u64(q) << 4u));
        if (q < 2u) {
            vb = nv4lm_ld_u4_w(aln + (u64(4u + q) << 4u));
        }
    } else {
        va = (gn < nt) ? nv4_ld_u4_safe(aln + (u64(q) << 4u), wt, w_end) : make_uint4(0u, 0u, 0u, 0u);
        vb = (gn < nt && q < 2u)
                 ? nv4_ld_u4_safe(aln + (u64(4u + q) << 4u), wt, w_end)
                 : make_uint4(0u, 0u, 0u, 0u);
    }
}

template <u32 ConsWarps>
TESSERA_FN void nv4lm_init_bars(u64 (&full)[3], u64 (&empty)[3], u32 tid) {
    if (tid == 0u) {
#pragma unroll
        for (u32 s = 0u; s < 3u; s++) {
            Nv4Bar::init(&full[s], 129u);
            Nv4Bar::init(&empty[s], ConsWarps);
        }
        Nv4Bar::fence_init();
    }
    prim::block_sync();
}

TESSERA_FN void nv4lm_unpack_b_row(
    u32 (*sm_b)[16], u32 (*sm_sb)[2], const u32* tp, u32 dst_r,
    u32 off, u32 s_w, u32 q, bool do_sub1) {
    const u32* rawp = tp + ((off + s_w) & 3u);
    u32 b0, b1, sb;
    nv4_unpack_b_bl(rawp, q, b0, b1, sb);
    sm_b[dst_r][nv4_swiz16(dst_r, 0u) + q] = b0;
    sm_b[dst_r][nv4_swiz16(dst_r, 1u) + q] = b1;
    if (q == 0u) sm_sb[dst_r][0] = sb;
    if (do_sub1) {
        nv4_unpack_b_bl(rawp + 9u, q, b0, b1, sb);
        sm_b[dst_r][nv4_swiz16(dst_r, 2u) + q] = b0;
        sm_b[dst_r][nv4_swiz16(dst_r, 3u) + q] = b1;
        if (q == 0u) sm_sb[dst_r][1] = sb;
    }
}

template <u32 MI, bool PIPE_A, bool DO_SUB1>
TESSERA_FN void nv4lm_mma_slice(
    float (&acc)[MI][4][4], const u32 (*sm_a)[16], const u32 (*sm_sa)[2],
    const u32 (*sm_b)[16], const u32 (*sm_sb)[2],
    u32 m_base, u32 n_base, u32 sa_r, u32 r, u32 lr, u32 lhalf, u32 blr, u32 bhalf) {
    constexpr u32 NSUB = DO_SUB1 ? 2u : 1u;
#pragma unroll
    for (u32 sub = 0u; sub < NSUB; sub++) {
        u32 lc16 = (sub << 1u) | lhalf;
        u32 blc16 = (sub << 1u) | bhalf;
        u32 br0 = n_base + blr;
        u32 br1 = n_base + 16u + blr;
        u32 b01[4], b23[4];
        mma::ldmatrix_x4(b01, &sm_b[br0][nv4_swiz16(br0, blc16)]);
        mma::ldmatrix_x4(b23, &sm_b[br1][nv4_swiz16(br1, blc16)]);
        u32 sb0 = sm_sb[n_base + r][sub];
        u32 sb1 = sm_sb[n_base + 8u + r][sub];
        u32 sb2 = sm_sb[n_base + 16u + r][sub];
        u32 sb3 = sm_sb[n_base + 24u + r][sub];
        if constexpr (!PIPE_A) {
#pragma unroll
            for (u32 j = 0u; j < MI; j++) {
                u32 rm = m_base + j * 16u + lr;
                u32 a[4];
                mma::ldmatrix_x4(a, &sm_a[rm][nv4_swiz16(rm, lc16)]);
                u32 sa = sm_sa[sa_r + j * 16u][sub];
                nv4_mma_nvf4(acc[j][0], a, b01[0], b01[1], sa, sb0);
                nv4_mma_nvf4(acc[j][1], a, b01[2], b01[3], sa, sb1);
                nv4_mma_nvf4(acc[j][2], a, b23[0], b23[1], sa, sb2);
                nv4_mma_nvf4(acc[j][3], a, b23[2], b23[3], sa, sb3);
            }
        } else {
            u32 a_cur[4], sa_cur;
            u32 rm0 = m_base + lr;
            mma::ldmatrix_x4(a_cur, &sm_a[rm0][nv4_swiz16(rm0, lc16)]);
            sa_cur = sm_sa[sa_r][sub];
#pragma unroll
            for (u32 j = 0u; j < MI; j++) {
                u32 a_nxt[4], sa_nxt;
                if (j + 1u < MI) {
                    u32 rmn = m_base + (j + 1u) * 16u + lr;
                    mma::ldmatrix_x4(a_nxt, &sm_a[rmn][nv4_swiz16(rmn, lc16)]);
                    sa_nxt = sm_sa[sa_r + (j + 1u) * 16u][sub];
                }
                nv4_mma_nvf4(acc[j][0], a_cur, b01[0], b01[1], sa_cur, sb0);
                nv4_mma_nvf4(acc[j][1], a_cur, b01[2], b01[3], sa_cur, sb1);
                nv4_mma_nvf4(acc[j][2], a_cur, b23[0], b23[1], sa_cur, sb2);
                nv4_mma_nvf4(acc[j][3], a_cur, b23[2], b23[3], sa_cur, sb3);
                if (j + 1u < MI) {
                    a_cur[0] = a_nxt[0]; a_cur[1] = a_nxt[1];
                    a_cur[2] = a_nxt[2]; a_cur[3] = a_nxt[3];
                    sa_cur = sa_nxt;
                }
            }
        }
    }
}

template <u32 MI>
TESSERA_FN void nv4lm_arrive_empty(u64* bar, const float (&acc)[MI][4][4], u32 lane) {
    u32 dep = __float_as_uint(acc[MI - 1u][1][0]) ^ __float_as_uint(acc[MI - 1u][2][0])
            ^ __float_as_uint(acc[MI - 1u][3][0]);
#pragma unroll
    for (u32 j = 0u; j < MI; j++) dep ^= __float_as_uint(acc[j][0][0]);
    u32 addr = nv4_sm_ptr(bar) + (dep & lane);
    __syncwarp();
    if (lane == 0u) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(addr) : "memory");
}

template <u32 MI, bool PIPE_A, typename Smem>
TESSERA_FN void nv4lm_accum_k(
    float (&acc)[MI][4][4], Smem& sm, Nv4LmRing<3u>& ring, u32 ns, bool has_k64_tail,
    u32 m_base, u32 n_base, u32 sa_r, u32 r, u32 lr, u32 lhalf, u32 blr, u32 bhalf, u32 lane) {
    u32 ns_full = has_k64_tail ? (ns - 1u) : ns;
#pragma unroll 1
    for (u32 s = 0u; s < ns_full; s++) {
        u32 st = ring.slot;
        Nv4Bar::wait_sleep(&sm.full[st], ring.phase);
        nv4lm_mma_slice<MI, PIPE_A, true>(
            acc, sm.a[st], sm.sa[st], sm.b[st], sm.sb[st],
            m_base, n_base, sa_r, r, lr, lhalf, blr, bhalf);
        nv4lm_arrive_empty<MI>(&sm.empty[st], acc, lane);
        ring.next();
    }
    if (has_k64_tail) {
        u32 st = ring.slot;
        Nv4Bar::wait_sleep(&sm.full[st], ring.phase);
        nv4lm_mma_slice<MI, PIPE_A, false>(
            acc, sm.a[st], sm.sa[st], sm.b[st], sm.sb[st],
            m_base, n_base, sa_r, r, lr, lhalf, blr, bhalf);
        nv4lm_arrive_empty<MI>(&sm.empty[st], acc, lane);
        ring.next();
    }
}

template <u32 MI, bool PIPE_A, bool FAST_FULL, typename Smem>
TESSERA_FN void nv4lm_consume_tile(
    Smem& sm, Nv4LmRing<3u>& ring, u32 ns, bool has_k64_tail,
    u32 m_base, u32 n_base, u32 sa_r, u32 r, u32 q, u32 lr, u32 lhalf, u32 blr, u32 bhalf,
    u32 lane, const u8* wt, u8* yt, u32 m, u32 nt, u64 r0, u64 n0,
    u32 flags, float scale, bool dyn_sc, const float* row_scales) {
    float acc[MI][4][4] = {};
    nv4lm_accum_k<MI, PIPE_A>(
        acc, sm, ring, ns, has_k64_tail, m_base, n_base, sa_r, r, lr, lhalf, blr, bhalf, lane);
    float w_head = *reinterpret_cast<const float*>(wt);
    float static_head = w_head * scale;
    bool bf16_aln = (flags & 2u) != 0u && (nt & 7u) == 0u
                 && (reinterpret_cast<u64>(yt) & 15ull) == 0ull;
    if constexpr (FAST_FULL) {
        bool full_tile = (r0 + 256ull <= m) && (n0 + 128ull <= nt);
        if (bf16_aln && full_tile && !dyn_sc) {
            nv4_epi_bf16_shfl<MI, true, 0u>(
                acc, reinterpret_cast<u16*>(yt), r0 + m_base, n0 + n_base,
                m, nt, w_head, static_head, false, row_scales, r, q);
            return;
        }
        if (bf16_aln && full_tile) {
            nv4_epi_bf16_shfl<MI, true, 1u>(
                acc, reinterpret_cast<u16*>(yt), r0 + m_base, n0 + n_base,
                m, nt, w_head, static_head, true, row_scales, r, q);
            return;
        }
    }
    if (bf16_aln) {
        nv4_epi_bf16_shfl<MI, false, 2u>(
            acc, reinterpret_cast<u16*>(yt), r0 + m_base, n0 + n_base,
            m, nt, w_head, static_head, dyn_sc, row_scales, r, q);
    } else {
        nv4_epi_scalar<MI>(
            acc, yt, r0 + m_base, n0 + n_base, m, nt, flags,
            w_head, static_head, dyn_sc, row_scales, r, q);
    }
}

template <bool TWO_TMP, typename Smem>
TESSERA_FN void nv4lm_produce_main_tile(
    Smem& sm, Nv4LmRing<3u>& ring, const u8* x, const u8* wt,
    u32 nt, u64 n0, u32 by, const Nv4LmGeom& gm, const Nv4LmProdIds& pid) {
    u32 ptid = pid.ptid, pwarp = pid.pwarp, br_w = pid.br_w, br0 = pid.br0, q = pid.q;
    u32 ns = gm.ns;
    const u8* x_sc = gm.x_sc;
    u64 w_row_bytes = gm.w_row_bytes;
    bool has_k64_tail = gm.has_k64_tail;
    const u8* w_end = wt + 4ull + u64(nt) * w_row_bytes;
    bool full_b = nv4lm_full_b(wt, w_end, nt, n0, 128ull, w_row_bytes, ns);
    u32 off0 = 0u, off1 = 0u, off2 = 0u, off3 = 0u;
    u64 base0 = nv4lm_row_base(wt, n0 + br0, nt, w_row_bytes, off0);
    u64 base1 = nv4lm_row_base(wt, n0 + br0 + 32u, nt, w_row_bytes, off1);
    u64 base2 = nv4lm_row_base(wt, n0 + br0 + 64u, nt, w_row_bytes, off2);
    u64 base3 = nv4lm_row_base(wt, n0 + br0 + 96u, nt, w_row_bytes, off3);

#define NV4LM_RUN_MAIN_TILE(FP_VAL) \
    do { \
        constexpr bool FP = (FP_VAL); \
        auto ldg_r = [&](u64 bp, u64 gn, u64 s_off, uint4& va, uint4& vb) { \
            nv4lm_ldg_row<FP>(bp, gn, nt, s_off, q, full_b, wt, w_end, va, vb); \
        }; \
 \
        uint4 r0a = {}, r0b = {}, r1a = {}, r1b = {}, r2a = {}, r2b = {}, r3a = {}, r3b = {}; \
        if (ns > 0u) { \
            ldg_r(base0, n0 + br0,       0ull, r0a, r0b); \
            ldg_r(base1, n0 + br0 + 32u, 0ull, r1a, r1b); \
            ldg_r(base2, n0 + br0 + 64u, 0ull, r2a, r2b); \
            ldg_r(base3, n0 + br0 + 96u, 0ull, r3a, r3b); \
        } \
 \
        _Pragma("unroll 1") \
        for (u32 s = 0u; s < ns; s++) { \
            u32 st = ring.slot; \
            Nv4Bar::wait_sleep(&sm.empty[st], ring.phase ^ 1u); \
            if (ptid == 0u) { \
                u64 t0 = u64(by * 2u) * ns + s; \
                u64 t1 = u64(by * 2u + 1u) * ns + s; \
                Nv4Bar::expect_tx(&sm.full[st], 18432u); \
                Nv4Bar::tma_1d(&sm.a[st][0][0],    x    + t0 * 8192ull, 8192u, &sm.full[st]); \
                Nv4Bar::tma_1d(&sm.a[st][128][0],  x    + t1 * 8192ull, 8192u, &sm.full[st]); \
                Nv4Bar::tma_1d(&sm.sa[st][0][0],   x_sc + t0 * 1024ull, 1024u, &sm.full[st]); \
                Nv4Bar::tma_1d(&sm.sa[st][128][0], x_sc + t1 * 1024ull, 1024u, &sm.full[st]); \
            } \
 \
            bool has_nxt = (s + 1u < ns); \
            u64 nxt_off = u64(s + 1u) * 72ull; \
            u32 s_w = (s & 1u) ? 2u : 0u; \
            bool do_sub1 = FP ? true : !((s + 1u == ns) && has_k64_tail); \
 \
            auto unp_from = [&](const u32* tp, u32 dst_r, u32 off) { \
                nv4lm_unpack_b_row(sm.b[st], sm.sb[st], tp, dst_r, off, s_w, q, do_sub1); \
            }; \
 \
            if constexpr (!TWO_TMP) { \
                u32* my_tmp = sm.tmp[pwarp][br_w]; \
                auto proc_r = [&](u32 dst_r, u32 off, u64 bp, uint4& va, uint4& vb) { \
                    *reinterpret_cast<uint4*>(&my_tmp[q << 2u]) = va; \
                    if (q < 2u) *reinterpret_cast<uint4*>(&my_tmp[(4u + q) << 2u]) = vb; \
                    __syncwarp(); \
                    if (has_nxt) ldg_r(bp, n0 + dst_r, nxt_off, va, vb); \
                    unp_from(my_tmp, dst_r, off); \
                    __syncwarp(); \
                }; \
                proc_r(br0,       off0, base0, r0a, r0b); \
                proc_r(br0 + 32u, off1, base1, r1a, r1b); \
                proc_r(br0 + 64u, off2, base2, r2a, r2b); \
                proc_r(br0 + 96u, off3, base3, r3a, r3b); \
            } else { \
                u32* tp0 = sm.tmp[pwarp][br_w]; \
                u32* tp1 = sm.tmp[pwarp][br_w + 8u]; \
                *reinterpret_cast<uint4*>(&tp0[q << 2u]) = r0a; \
                if (q < 2u) *reinterpret_cast<uint4*>(&tp0[(4u + q) << 2u]) = r0b; \
                *reinterpret_cast<uint4*>(&tp1[q << 2u]) = r1a; \
                if (q < 2u) *reinterpret_cast<uint4*>(&tp1[(4u + q) << 2u]) = r1b; \
                __syncwarp(); \
                if (has_nxt) { \
                    ldg_r(base0, n0 + br0,       nxt_off, r0a, r0b); \
                    ldg_r(base1, n0 + br0 + 32u, nxt_off, r1a, r1b); \
                } \
                unp_from(tp0, br0,       off0); \
                unp_from(tp1, br0 + 32u, off1); \
                __syncwarp(); \
 \
                *reinterpret_cast<uint4*>(&tp0[q << 2u]) = r2a; \
                if (q < 2u) *reinterpret_cast<uint4*>(&tp0[(4u + q) << 2u]) = r2b; \
                *reinterpret_cast<uint4*>(&tp1[q << 2u]) = r3a; \
                if (q < 2u) *reinterpret_cast<uint4*>(&tp1[(4u + q) << 2u]) = r3b; \
                __syncwarp(); \
                if (has_nxt) { \
                    ldg_r(base2, n0 + br0 + 64u, nxt_off, r2a, r2b); \
                    ldg_r(base3, n0 + br0 + 96u, nxt_off, r3a, r3b); \
                } \
                unp_from(tp0, br0 + 64u, off2); \
                unp_from(tp1, br0 + 96u, off3); \
                __syncwarp(); \
            } \
 \
            Nv4Bar::arrive(&sm.full[st]); \
            ring.next(); \
        } \
    } while (0)
    if (full_b && !has_k64_tail) {
        NV4LM_RUN_MAIN_TILE(true);
    } else {
        NV4LM_RUN_MAIN_TILE(false);
    }
#undef NV4LM_RUN_MAIN_TILE
}

struct Nv4LmState {
    u32 tid;
    u32 warp;
    u32 lane;
    u32 nb;
    u32 mb;
    u32 total_tiles;
    Nv4LmGeom gm;
};

template <u32 ConsWarps, u32 BN, u32 BM, typename Smem>
TESSERA_FN Nv4LmState nv4lm_setup(Smem& sm, const u8* x, u32 m, u32 k, u64 n_total) {
    u32 tid = threadIdx.x;
    nv4lm_init_bars<ConsWarps>(sm.full, sm.empty, tid);
    u32 nb = 0u, mb = 0u;
    u32 total_tiles = nv4lm_tile_grid<BN, BM>(n_total, m, nb, mb);
    return {tid, tid >> 5u, tid & 31u, nb, mb, total_tiles, nv4lm_geom(x, m, k)};
}

struct Nv4LmConsIds {
    u32 r;
    u32 q;
    u32 lr;
    u32 lhalf;
    u32 blr;
    u32 bhalf;
    u32 m_base;
    u32 n_base;
    u32 sa_r;
    const float* row_scales;
};

template <u32 WarpNShift, u32 WarpM>
TESSERA_FN Nv4LmConsIds nv4lm_cons_ids(u32 warp, u32 lane, const Nv4LmGeom& gm) {
    u32 r = lane >> 2u, q = lane & 3u;
    u32 m_base = (warp >> WarpNShift) * WarpM;
    u32 n_base = (warp & ((1u << WarpNShift) - 1u)) * 32u;
    u32 sa_r = m_base + r + ((q & 1u) ? 8u : 0u);
    u32 blr = ((lane >> 4u) << 3u) | (lane & 7u);
    u32 bhalf = (lane >> 3u) & 1u;
    const float* row_scales = reinterpret_cast<const float*>(gm.x_sc + u64(gm.m_blk) * gm.ns * 1024ull);
    return {r, q, lane & 15u, lane >> 4u, blr, bhalf, m_base, n_base, sa_r, row_scales};
}

#if !NV4LM_TAIL
template <bool TWO_TMP, bool PIPE_A, typename Smem, typename Pick, typename InitCons, typename Epi>
TESSERA_FN void nv4lm_drive_12w(
    Smem& sm, const u8* x, u32 m, u32 k, u64 n_total,
    Pick pick, InitCons init_cons, Epi epi) {
    Nv4LmState st = nv4lm_setup<8u, 128u, 256u>(sm, x, m, k, n_total);
    u32 sw = nv4lm_sw(k, st.mb);

    if (st.warp >= 8u) {
#if NV4LM_CONV
        asm volatile("setmaxnreg.dec.sync.aligned.u32 88;\n");
#else
        asm volatile("setmaxnreg.dec.sync.aligned.u32 96;\n");
#endif
        Nv4LmProdIds pid = nv4lm_prod_ids(st.tid, st.warp, st.lane, 8u);
        Nv4LmRing<3u> ring;
#pragma unroll 1
        for (u32 tile_id = blockIdx.x; tile_id < st.total_tiles; tile_id += gridDim.x) {
            u32 bx = 0u, by = 0u;
            nv4_swizzle_lin(st.nb, st.mb, tile_id, bx, by, sw);
            const u8* wt = nullptr;
            u8* yt = nullptr;
            u32 nt = 0u;
            u64 col = 0ull;
            pick(bx, wt, yt, nt, col);
            (void)yt;
            nv4lm_produce_main_tile<TWO_TMP>(sm, ring, x, wt, nt, col, by, st.gm, pid);
        }
        return;
    }

#if NV4LM_CONV
    asm volatile("setmaxnreg.inc.sync.aligned.u32 208;\n");
#else
    asm volatile("setmaxnreg.inc.sync.aligned.u32 200;\n");
#endif
    Nv4LmConsIds cid = nv4lm_cons_ids<2u, 128u>(st.warp, st.lane, st.gm);
    init_cons(st.tid, st.warp, st.lane);
    Nv4LmRing<3u> ring;

#pragma unroll 1
    for (u32 tile_id = blockIdx.x; tile_id < st.total_tiles; tile_id += gridDim.x) {
        u32 bx = 0u, by = 0u;
        nv4_swizzle_lin(st.nb, st.mb, tile_id, bx, by, sw);
        const u8* wt = nullptr;
        u8* yt = nullptr;
        u32 nt = 0u;
        u64 col = 0ull;
        pick(bx, wt, yt, nt, col);
        epi(
            ring, st.gm, wt, yt, nt, by, col, cid, st.lane, st.warp
        );
    }
}
#endif

} // namespace

#if NV4LM_TAIL

namespace {

struct alignas(128) Nv4TailSmem {
    u32 a[3][128][16];
    u32 sa[3][128][2];
    u32 b[3][64][16];
    u32 sb[3][64][2];
    u32 tmp[4][8][28];
    u32 epi[4][8][16];
    u64 full[3];
    u64 empty[3];
};
static_assert(sizeof(Nv4TailSmem) == 47232u, "Nv4TailSmem size mismatch");

} // namespace

// Persistent 128x64x128 small-tail NVFP4 GEMM (256t, 2 CTAs/SM).
extern "C" __global__ __launch_bounds__(NV4LM_T8, NV4LM_TWO) void tessera_nvfp4_tail_128x64(
    const u8* __restrict__ x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags NV4LM_MORE, float scale) {
    if (m == 0u || n == 0u || k == 0u) return;

    extern __shared__ __align__(128) u8 raw_smem[];
    Nv4TailSmem& sm = *reinterpret_cast<Nv4TailSmem*>(raw_smem);

    Nv4LmState st = nv4lm_setup<4u, 64u, 128u>(sm, x, m, k, NV4LM_NTOTAL);
    u32 nb = st.nb, mb = st.mb, sw = 6u;

    if (st.warp >= 4u) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 96;\n");
        Nv4LmProdIds pid = nv4lm_prod_ids(st.tid, st.warp, st.lane, 4u);
        Nv4LmRing<3u> ring;

#pragma unroll 1
        for (u32 tile_id = blockIdx.x; tile_id < st.total_tiles; tile_id += gridDim.x) {
            NV4LM_PICK_TILE(64u)
            (void)yt;
            u64 n0 = col;
            const u8* w_end = wt + 4ull + u64(nt) * st.gm.w_row_bytes;
            bool full_b = nv4lm_full_b(wt, w_end, nt, n0, 64ull, st.gm.w_row_bytes, st.gm.ns);
            u32 off0 = 0u, off1 = 0u;
            u64 base0 = nv4lm_row_base(wt, n0 + pid.br0, nt, st.gm.w_row_bytes, off0);
            u64 base1 = nv4lm_row_base(wt, n0 + pid.br0 + 32u, nt, st.gm.w_row_bytes, off1);

            uint4 r0a = {}, r0b = {}, r1a = {}, r1b = {};
            if (st.gm.ns > 0u) {
                nv4lm_ldg_row<false>(base0, n0 + pid.br0, nt, 0ull, pid.q, full_b, wt, w_end, r0a, r0b);
                nv4lm_ldg_row<false>(base1, n0 + pid.br0 + 32u, nt, 0ull, pid.q, full_b, wt, w_end, r1a, r1b);
            }

#pragma unroll 1
            for (u32 s = 0u; s < st.gm.ns; s++) {
                u32 slot = ring.slot;
                Nv4Bar::wait_sleep(&sm.empty[slot], ring.phase ^ 1u);
                if (pid.ptid == 0u) {
                    u64 t0 = u64(by) * st.gm.ns + s;
                    Nv4Bar::expect_tx(&sm.full[slot], 9216u);
                    Nv4Bar::tma_1d(&sm.a[slot][0][0],  x          + t0 * 8192ull, 8192u, &sm.full[slot]);
                    Nv4Bar::tma_1d(&sm.sa[slot][0][0], st.gm.x_sc + t0 * 1024ull, 1024u, &sm.full[slot]);
                }

                bool has_nxt = (s + 1u < st.gm.ns);
                u64 nxt_off = u64(s + 1u) * 72ull;
                u32 s_w = (s & 1u) ? 2u : 0u;
                bool do_sub1 = !((s + 1u == st.gm.ns) && st.gm.has_k64_tail);

                u32* my_tmp = sm.tmp[pid.pwarp][pid.br_w];
                auto proc_r = [&](u32 dst_r, u32 off, u64 bp, uint4& va, uint4& vb) {
                    *reinterpret_cast<uint4*>(&my_tmp[pid.q << 2u]) = va;
                    if (pid.q < 2u) *reinterpret_cast<uint4*>(&my_tmp[(4u + pid.q) << 2u]) = vb;
                    __syncwarp();
                    if (has_nxt) nv4lm_ldg_row<false>(bp, n0 + dst_r, nt, nxt_off, pid.q, full_b, wt, w_end, va, vb);
                    nv4lm_unpack_b_row(sm.b[slot], sm.sb[slot], my_tmp, dst_r, off, s_w, pid.q, do_sub1);
                    __syncwarp();
                };
                proc_r(pid.br0,       off0, base0, r0a, r0b);
                proc_r(pid.br0 + 32u, off1, base1, r1a, r1b);

                Nv4Bar::arrive(&sm.full[slot]);
                ring.next();
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n");
    Nv4LmConsIds cid = nv4lm_cons_ids<1u, 64u>(st.warp, st.lane, st.gm);
    bool dyn_sc = (scale == 0.0f);
    Nv4LmRing<3u> ring;

#pragma unroll 1
    for (u32 tile_id = blockIdx.x; tile_id < st.total_tiles; tile_id += gridDim.x) {
        NV4LM_PICK_TILE(64u)
        nv4lm_consume_tile<4u, true, false>(
            sm, ring, st.gm.ns, st.gm.has_k64_tail,
            cid.m_base, cid.n_base, cid.sa_r, cid.r, cid.q, cid.lr, cid.lhalf, cid.blr, cid.bhalf,
            st.lane, wt, yt, m, nt, u64(by) * 128ull, col, flags, scale, dyn_sc, cid.row_scales);
    }
}

#elif NV4LM_CONV == 1

// Phase 0: persistent GEMM plus interior conv. Phase 1: fixup.
extern "C" __global__ __launch_bounds__(NV4LM_T12, NV4LM_ONE) void tessera_nvfp4_large_m_conv(
    const u8* __restrict__ x, const u8* w, const u8* conv_w,
    const u32* slots, const u32* pos, float* state, u8* y, float* halo_f,
    u32 m, u32 n, u32 k, u32 seqs, u32 io, float scale, float eps, float conv_scale, u32 phase
) {
    extern __shared__ __align__(128) u8 raw_smem[];
    if (phase != 0u) {
        nv4c_fixup_body(
            conv_w, slots, pos, state, y, halo_f, raw_smem, m, n, seqs, io, eps, conv_scale
        );
        return;
    }
    if (m == 0u || n == 0u || k == 0u) return;

    Nv4LmConvSmem& sm = *reinterpret_cast<Nv4LmConvSmem*>(raw_smem);
    bool dyn_sc = (scale == 0.0f);
    float w_head = 0.0f;
    float static_head = 0.0f;
    bool single = false;
    u32 tile_buf = 0u;
    u16* halo_u16 = reinterpret_cast<u16*>(halo_f);

    nv4lm_drive_12w<true, true>(
        sm, x, m, k, u64(n),
        [&](u32 bx, const u8*& wt, u8*& yt, u32& nt, u64& col) {
            wt = w;
            yt = y;
            nt = n;
            col = u64(bx) * 128ull;
        },
        [&](u32 tid, u32 warp, u32 lane) {
            w_head = *reinterpret_cast<const float*>(w);
            static_head = w_head * scale;
            single = nv4c_single_span_cons(slots, pos, m, seqs, tid, warp, lane, sm.flags);
        },
        [&](Nv4LmRing<3u>& ring, const Nv4LmGeom& gm, const u8*, u8*, u32, u32 by, u64 col,
            const Nv4LmConsIds& cid, u32 lane, u32 warp) {
            float acc[8][4][4] = {};
            nv4lm_accum_k<8u, true>(
                acc, sm, ring, gm.ns, gm.has_k64_tail,
                cid.m_base, cid.n_base, cid.sa_r, cid.r, cid.lr, cid.lhalf, cid.blr, cid.bhalf, lane);
            u64 r0 = u64(by) * 256ull;
            u32 ctid = (warp << 5u) | lane;
            bool tile_ok = single
                || nv4c_tile_contig_cons(slots, pos, m, seqs, by, ctid, warp, lane, sm.flags);
            if (tile_ok) {
                u32 f_cnt = min(3u, m - static_cast<u32>(r0));
                if (!single) {
                    u32 s0 = __ldg(slots + r0), p0 = __ldg(pos + r0);
                    bool first_clean = (r0 == 0ull)
                        || (__ldg(slots + r0 - 1ull) == s0 && __ldg(pos + r0 - 1ull) != p0);
                    f_cnt = first_clean ? 3u : 4u;
                }
                nv4c_conv_epilogue(
                    acc, sm.h[tile_buf], sm.ss, y, halo_u16, conv_w,
                    m, n, r0, col, by, f_cnt, w_head, static_head, dyn_sc, cid.row_scales,
                    io, eps, conv_scale, warp, lane, cid.r, cid.q);
                tile_buf ^= 1u;
            } else {
                nv4c_epi_raw_fallback(
                    acc, y, r0, col, m, n, cid.m_base, cid.n_base,
                    w_head, static_head, dyn_sc, cid.row_scales, cid.r, cid.q);
                asm volatile("bar.sync 1, 256;\n" ::: "memory");
            }
        }
    );
}

#else

extern "C" __global__ __launch_bounds__(NV4LM_T12, NV4LM_ONE) void tessera_nvfp4_large_m(
    const u8* __restrict__ x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags NV4LM_MORE, float scale) {
    if (m == 0u || n == 0u || k == 0u) return;

    constexpr bool STREAM_PAD = (NV4LM_STREAM_W != 0);
    extern __shared__ __align__(128) u8 raw_smem[];
    Nv4LmSmem<STREAM_PAD>& sm = *reinterpret_cast<Nv4LmSmem<STREAM_PAD>*>(raw_smem);
    bool dyn_sc = (scale == 0.0f);

    nv4lm_drive_12w<true, true>(
        sm, x, m, k, NV4LM_NTOTAL,
        [&](u32 bx, const u8*& wt, u8*& yt, u32& nt, u64& col) {
            wt = w;
            yt = y;
            nt = n;
            col = u64(bx) * 128ull;
            NV4LM_SELECT
        },
        [](u32, u32, u32) {},
        [&](Nv4LmRing<3u>& ring, const Nv4LmGeom& gm, const u8* wt, u8* yt, u32 nt, u32 by, u64 col,
            const Nv4LmConsIds& cid, u32 lane, u32) {
            nv4lm_consume_tile<8u, true, true>(
                sm, ring, gm.ns, gm.has_k64_tail,
                cid.m_base, cid.n_base, cid.sa_r, cid.r, cid.q, cid.lr, cid.lhalf, cid.blr, cid.bhalf,
                lane, wt, yt, m, nt, u64(by) * 256ull, col, flags, scale, dyn_sc, cid.row_scales);
        }
    );
}
#endif
#endif
