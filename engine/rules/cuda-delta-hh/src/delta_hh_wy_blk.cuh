// Shared block-tile write and inversion helpers for WY prefill.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

namespace {

constexpr u32 HH_STRIDE_V16 = 8u;

TESSERA_FN u32 hh_sw8(u32 r, u32 cu) { return cu ^ (((r >> 2u) & 1u) << 2u); }
TESSERA_FN u32 hh_blk_idx(u32 m, u32 k) { return ((m * (m + 1u)) >> 1u) + k; }

TESSERA_FN void hh_pack_hilo2(float a, float b, u32& hi, u32& lo) {
    hi = hh_pack_bf16(a, b);
    lo = hh_pack_bf16(a - prim::from_bf16(u16(hi)), b - prim::from_bf16(u16(hi >> 16u)));
}

TESSERA_FN void hh_st2p_blk(
    u32 (&dst)[2][16][HH_STRIDE_V16], u32 lr0, u32 cu,
    float a0, float a1, float b0, float b1) {
    u32 hi, lo, sw0 = hh_sw8(lr0, cu), sw1 = hh_sw8(lr0 + 8u, cu);
    hh_pack_hilo2(a0, a1, hi, lo);
    dst[0][lr0][sw0] = hi; dst[1][lr0][sw0] = lo;
    hh_pack_hilo2(b0, b1, hi, lo);
    dst[0][lr0 + 8u][sw1] = hi; dst[1][lr0 + 8u][sw1] = lo;
}
TESSERA_FN void hh_st1p_blk(
    u32 (&dst)[16][HH_STRIDE_V16], u32 lr0, u32 cu,
    float a0, float a1, float b0, float b1) {
    dst[lr0][hh_sw8(lr0, cu)] = hh_pack_f16(a0, a1);
    dst[lr0 + 8u][hh_sw8(lr0 + 8u, cu)] = hh_pack_f16(b0, b1);
}
TESSERA_FN void hh_st_blk(u32 (&d)[2][16][HH_STRIDE_V16], u32 r, u32 c, float a0, float a1, float b0, float b1) {
    hh_st2p_blk(d, r, c, a0, a1, b0, b1);
}
TESSERA_FN void hh_st_blk(u32 (&d)[16][HH_STRIDE_V16], u32 r, u32 c, float a0, float a1, float b0, float b1) {
    hh_st1p_blk(d, r, c, a0, a1, b0, b1);
}

TESSERA_FN void hh_st_cq_pair(u32 (&cq)[2][HH_MAX_TOKS_CAP][HH_STRIDE_U64], u32 r, u32 cu, float a, float b) {
    u32 hi, lo, sw = hh_sw64(r, cu);
    hh_pack_hilo2(a, b, hi, lo);
    cq[0][r][sw] = hi; cq[1][r][sw] = lo;
}
TESSERA_FN void hh_st_cq_pair(u32 (&cq)[HH_MAX_TOKS_CAP][HH_STRIDE_U64], u32 r, u32 cu, float a, float b) {
    cq[r][hh_sw64(r, cu)] = hh_pack_f16(a, b);
}

template <typename CqBuf>
TESSERA_FN void hh_write_cq_blk(
    CqBuf& cq, const float (&dmat)[HH_MAX_TOKS_CAP][32], const u32 (&tok_step)[HH_CHUNK],
    u32 qm, u32 nb, u32 cnt, u32 L, u32 g, u32 t, const float qk[2][4], bool& bad) {
    u32 r0 = qm + g, r1 = r0 + 8u;
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 c0 = nb + (ni << 3u) + (t << 1u), c1 = c0 + 1u;
        u32 tc0 = tok_step[c0] >> 8u, tc1 = tok_step[c1] >> 8u;
        float p00 = (r0 < cnt && c0 < L && tc0 <= r0) ? (dmat[r0][tc0] * qk[ni][0]) : 0.0f;
        float p01 = (r0 < cnt && c1 < L && tc1 <= r0) ? (dmat[r0][tc1] * qk[ni][1]) : 0.0f;
        float p10 = (r1 < cnt && c0 < L && tc0 <= r1) ? (dmat[r1][tc0] * qk[ni][2]) : 0.0f;
        float p11 = (r1 < cnt && c1 < L && tc1 <= r1) ? (dmat[r1][tc1] * qk[ni][3]) : 0.0f;
        if (!(fabsf(p00) <= 16.0f && fabsf(p01) <= 16.0f &&
              fabsf(p10) <= 16.0f && fabsf(p11) <= 16.0f)) bad = true;
        u32 cu = c0 >> 1u;
        if (r0 < HH_MAX_TOKS_CAP) hh_st_cq_pair(cq, r0, cu, p00, p01);
        if (r1 < HH_MAX_TOKS_CAP) hh_st_cq_pair(cq, r1, cu, p10, p11);
    }
}

template <typename TBlk>
TESSERA_FN void hh_write_a_blk(
    float (&l_diag)[4][16][16], TBlk& t_blk,
    const float (&dmat)[HH_MAX_TOKS_CAP][32], const u32 (&tok_step)[HH_CHUNK],
    const float (&beta)[HH_CHUNK], u32 mb, u32 nb, u32 L, u32 g, u32 t,
    const float kk[2][4], bool& bad) {
    u32 r0 = mb + g, r1 = r0 + 8u, bm = mb >> 4u, bn = nb >> 4u;
    u32 tr0 = tok_step[r0] >> 8u, tr1 = tok_step[r1] >> 8u;
    float br0 = beta[r0], br1 = beta[r1];
    bool is_diag = (bm == bn);
    u32 b_out = hh_blk_idx(bm, bn);
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 lc0 = (ni << 3u) + (t << 1u), lc1 = lc0 + 1u;
        u32 c0 = nb + lc0, c1 = nb + lc1;
        u32 tc0 = tok_step[c0] >> 8u, tc1 = tok_step[c1] >> 8u;
        float k00 = kk[ni][0], k01 = kk[ni][1], k10 = kk[ni][2], k11 = kk[ni][3];
        if (r0 < L && ((c0 == r0 && !(br0 * k00 >= -1.0f && br0 * k00 <= 2.5f)) ||
                       (c1 == r0 && !(br0 * k01 >= -1.0f && br0 * k01 <= 2.5f)))) bad = true;
        if (r1 < L && ((c0 == r1 && !(br1 * k10 >= -1.0f && br1 * k10 <= 2.5f)) ||
                       (c1 == r1 && !(br1 * k11 >= -1.0f && br1 * k11 <= 2.5f)))) bad = true;
        float l00 = (r0 < L && c0 < r0) ? (br0 * dmat[tr0][tc0] * k00) : 0.0f;
        float l01 = (r0 < L && c1 < r0) ? (br0 * dmat[tr0][tc1] * k01) : 0.0f;
        float l10 = (r1 < L && c0 < r1) ? (br1 * dmat[tr1][tc0] * k10) : 0.0f;
        float l11 = (r1 < L && c1 < r1) ? (br1 * dmat[tr1][tc1] * k11) : 0.0f;
        if (!(fabsf(l00) <= 4.0f && fabsf(l01) <= 4.0f &&
              fabsf(l10) <= 4.0f && fabsf(l11) <= 4.0f)) bad = true;
        if (is_diag) {
            u32 lr0 = g, lr1 = g + 8u;
            l_diag[bm][lr0][lc0 ^ lr0] = l00; l_diag[bm][lr0][lc1 ^ lr0] = l01;
            l_diag[bm][lr1][lc0 ^ lr1] = l10; l_diag[bm][lr1][lc1 ^ lr1] = l11;
        } else {
            hh_st_blk(t_blk[b_out], g, lc0 >> 1u, l00, l01, l10, l11);
        }
    }
}

// Zero-SHFL single-warp 16x16 block-doubling inversion in place.
TESSERA_FN bool hh_inv16_bd_core(float (&l_diag)[4][16][16], u32 b, u32 lane) {
    bool bad = false;
    if (lane < 4u) {
        u32 o = lane << 2u;
        float a10 = l_diag[b][o + 1u][(o + 0u) ^ (o + 1u)], a20 = l_diag[b][o + 2u][(o + 0u) ^ (o + 2u)];
        float a21 = l_diag[b][o + 2u][(o + 1u) ^ (o + 2u)], a30 = l_diag[b][o + 3u][(o + 0u) ^ (o + 3u)];
        float a31 = l_diag[b][o + 3u][(o + 1u) ^ (o + 3u)], a32 = l_diag[b][o + 3u][(o + 2u) ^ (o + 3u)];
        float t10 = -a10, t21 = -a21, t32 = -a32;
        float t20 = fmaf(a21, a10, -a20), t31 = fmaf(a32, a21, -a31);
        float t30 = -fmaf(a32, t20, fmaf(a31, t10, a30));
        if (!(fabsf(t10) <= 16.0f && fabsf(t21) <= 16.0f && fabsf(t32) <= 16.0f &&
              fabsf(t20) <= 16.0f && fabsf(t31) <= 16.0f && fabsf(t30) <= 16.0f)) bad = true;
        l_diag[b][o + 0u][(o + 0u) ^ (o + 0u)] = 1.0f; l_diag[b][o + 1u][(o + 0u) ^ (o + 1u)] = t10;
        l_diag[b][o + 1u][(o + 1u) ^ (o + 1u)] = 1.0f; l_diag[b][o + 2u][(o + 0u) ^ (o + 2u)] = t20;
        l_diag[b][o + 2u][(o + 1u) ^ (o + 2u)] = t21;  l_diag[b][o + 2u][(o + 2u) ^ (o + 2u)] = 1.0f;
        l_diag[b][o + 3u][(o + 0u) ^ (o + 3u)] = t30;  l_diag[b][o + 3u][(o + 1u) ^ (o + 3u)] = t31;
        l_diag[b][o + 3u][(o + 2u) ^ (o + 3u)] = t32;  l_diag[b][o + 3u][(o + 3u) ^ (o + 3u)] = 1.0f;
    }
    __syncwarp();
    {
        u32 half = lane >> 4u, r = (lane >> 2u) & 3u, c = lane & 3u, o0 = half << 3u, o1 = o0 + 4u;
        float z = 0.0f;
#pragma unroll
        for (u32 k = 0u; k < 4u; k++)
            z = fmaf(l_diag[b][o1 + r][(o1 + k) ^ (o1 + r)], l_diag[b][o1 + k][(o0 + c) ^ (o1 + k)], z);
        u32 sr = (half << 2u) + r;
        l_diag[b][sr][(8u + c) ^ sr] = -z;
        __syncwarp();
        float t = 0.0f;
#pragma unroll
        for (u32 k = 0u; k < 4u; k++)
            t = fmaf(l_diag[b][sr][(8u + k) ^ sr], l_diag[b][o0 + k][(o0 + c) ^ (o0 + k)], t);
        if (!(fabsf(t) <= 16.0f)) bad = true;
        l_diag[b][o1 + r][(o0 + c) ^ (o1 + r)] = t;
    }
    __syncwarp();
    {
        u32 r0 = lane >> 3u, r1 = r0 + 4u, c = lane & 7u;
        float z0 = 0.0f, z1 = 0.0f;
#pragma unroll
        for (u32 k = 0u; k < 8u; k++) {
            float lk = l_diag[b][8u + k][c ^ (8u + k)];
            z0 = fmaf(l_diag[b][8u + r0][(8u + k) ^ (8u + r0)], lk, z0);
            z1 = fmaf(l_diag[b][8u + r1][(8u + k) ^ (8u + r1)], lk, z1);
        }
        l_diag[b][r0][(8u + c) ^ r0] = -z0; l_diag[b][r1][(8u + c) ^ r1] = -z1;
        __syncwarp();
        float t0 = 0.0f, t1 = 0.0f;
#pragma unroll
        for (u32 k = 0u; k < 8u; k++) {
            float tk = l_diag[b][k][c ^ k];
            t0 = fmaf(l_diag[b][r0][(8u + k) ^ r0], tk, t0);
            t1 = fmaf(l_diag[b][r1][(8u + k) ^ r1], tk, t1);
        }
        if (!(fabsf(t0) <= 16.0f && fabsf(t1) <= 16.0f)) bad = true;
        l_diag[b][8u + r0][c ^ (8u + r0)] = t0; l_diag[b][8u + r1][c ^ (8u + r1)] = t1;
    }
    __syncwarp();
    return bad;
}

TESSERA_FN void hh_mma_f16(float d[4], const u32 a[4], const u32 b[2]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <bool TWO_PLANE, bool DO_Q>
TESSERA_FN void hh_kq_step(
    float pk[4], float pq[4], u32 ak_row, u32 aq_row, u32 bs_hi, u32 bs_lo,
    u32 a_sw, u32 b_sw, u32 a_c0, u32 b_c0, u32 step) {
    u32 fb_hi[2], ka[4];
    u32 a_off = (((step << 1u) | a_c0) ^ a_sw) << 4u;
    u32 b_off = (((step << 1u) | b_c0) ^ b_sw) << 4u;
    hh_ldm4(ka, ak_row + a_off);
    hh_ldm2(fb_hi, bs_hi + b_off);
    if constexpr (TWO_PLANE) {
        u32 fb_lo[2];
        if constexpr (DO_Q) {
            u32 qa[4];
            hh_ldm4(qa, aq_row + a_off);
            hh_ldm2(fb_lo, bs_lo + b_off);
            hh_mma(pk, ka, fb_hi);
            hh_mma(pq, qa, fb_hi);
            hh_mma(pk, ka, fb_lo);
            hh_mma(pq, qa, fb_lo);
        } else {
            hh_ldm2(fb_lo, bs_lo + b_off);
            hh_mma(pk, ka, fb_hi);
            hh_mma(pk, ka, fb_lo);
        }
    } else {
        if constexpr (DO_Q) {
            u32 qa[4];
            hh_ldm4(qa, aq_row + a_off);
            hh_mma_f16(pk, ka, fb_hi);
            hh_mma_f16(pq, qa, fb_hi);
        } else {
            hh_mma_f16(pk, ka, fb_hi);
        }
    }
}

template <bool TWO_PLANE, u32 Q_HALF>
TESSERA_FN void hh_gemm_kq_s(
    float pk[4], float pq[4], u32 a_k, u32 a_q, u32 a_s_hi, u32 a_s_lo,
    u32 mb_k, u32 mb_q, u32 nb, u32 warp, u32 lane) {
    u32 ar_k = mb_k + (lane & 15u), br = nb + (lane & 7u);
    u32 ak_row = a_k + (ar_k << 8u);
    u32 ar_q = (mb_q == 16u) ? (16u + (lane & 7u)) : (lane & 15u);
    u32 aq_row = a_q + (ar_q << 8u);
    u32 bs_hi = a_s_hi + (br << 8u), bs_lo = TWO_PLANE ? (a_s_lo + (br << 8u)) : 0u;
    u32 a_sw = lane & 7u, b_sw = br & 7u, a_c0 = lane >> 4u, b_c0 = (lane >> 3u) & 1u;
    if (warp < Q_HALF) {
#pragma unroll
        for (u32 step = 0u; step < 4u; step++)
            hh_kq_step<TWO_PLANE, true>(pk, pq, ak_row, aq_row, bs_hi, bs_lo, a_sw, b_sw, a_c0, b_c0, step);
#pragma unroll
        for (u32 step = 4u; step < 8u; step++)
            hh_kq_step<TWO_PLANE, false>(pk, pq, ak_row, aq_row, bs_hi, bs_lo, a_sw, b_sw, a_c0, b_c0, step);
    } else {
#pragma unroll
        for (u32 step = 0u; step < 4u; step++)
            hh_kq_step<TWO_PLANE, false>(pk, pq, ak_row, aq_row, bs_hi, bs_lo, a_sw, b_sw, a_c0, b_c0, step);
#pragma unroll
        for (u32 step = 4u; step < 8u; step++)
            hh_kq_step<TWO_PLANE, true>(pk, pq, ak_row, aq_row, bs_hi, bs_lo, a_sw, b_sw, a_c0, b_c0, step);
    }
}

}  // namespace

#endif
