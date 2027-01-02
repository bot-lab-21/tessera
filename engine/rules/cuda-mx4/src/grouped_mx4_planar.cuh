// Planar MXFP4 grouped gate+up+SwiGLU kernel (per-expert [codes, scales]).
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

#ifndef DS41_MX4_GU_BM
#define DS41_MX4_GU_BM 128u
#endif

#if DS41_MX4_GU_BM == 64u
#define DS41_MX4_PL_THR DS41_MX4_THREADS
#define DS41_MX4_PL_MB DS41_MX4_MIN_BLOCKS
#else
#define DS41_MX4_PL_THR DS41_MX4_THREADS_96
#define DS41_MX4_PL_MB DS41_MX4_MIN_BLK_96
#endif

struct alignas(16) mx4_smem_pl64 {
    union {
        struct {
            u32 a_q[2][2][64][16];
            u32 w_q[192][8][4];
        };
        float ep[64][100];
    };
    u32 rows[64];
    Mx4Epi epi;
};

constexpr u32 DS41_MX4_PL_EP_STRIDE = 108u;

struct alignas(16) mx4_smem_pl128 {
    union {
        struct {
            u32 a_q[3][2][128][16];
            u32 w_q[2][192][8][4];
        };
        float ep[128][DS41_MX4_PL_EP_STRIDE];
    };
    u32 rows[128];
    Mx4Epi epi;
};
static_assert(sizeof(mx4_smem_pl64) <= 43520u, "gu96_p64 smem");
static_assert(sizeof(mx4_smem_pl128) <= 99328u, "gu96_p smem");

static __device__ __forceinline__ void mx4_ldm_b4x16_x4(u32 dst[4], const void* ptr) {
    u32 addr = static_cast<u32>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n16.x4.shared.b8x16.b4x16_p64 {%0,%1,%2,%3}, [%4];"
                 : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
                 : "r"(addr));
}

static __device__ __forceinline__ void mx4_mma_bid(
    float d[4], const u32 a[4], const u32 b[2], u32 sa, u32 sb, u16 bid) {
    const u16 z = 0u;
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1"
        ".f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sa), "h"(bid), "h"(z), "r"(sb), "h"(bid), "h"(z));
}

static __device__ __forceinline__ const u8* mx4_pl64_scale(
    u32 tid, u32 n0, u64 s_rb, u32 k_blks, const u8* wg_s, const u8* wu_s, const u8* x_s,
    const u32 (&rows)[64], u32 (&w_q)[192][8][4]) {
    if (tid < 96u) return wg_s + u64(n0 + tid) * s_rb;
    if (tid < 192u) return wu_s + u64(n0 + tid - 96u) * s_rb;
    u32 xr = tid - 192u, sr = rows[xr];
    if (sr != 0xFFFFFFFFu) return x_s + u64(sr) * mx4_xs_stride(k_blks);
#pragma unroll
    for (u32 s = 0u; s < 2u; s++) w_q[xr][s ^ (xr & 7u)][3] = 0x7F7F7F7Fu;
    return nullptr;
}

static __device__ __forceinline__ void mx4_pl64_scwr(
    u32 tid, u32 st, u32 ks, u32 k_steps, const u8* sp, uint4& s_cur, uint4& s_nxt,
    u32 (&w_q)[192][8][4], u64 w_pol) {
    if (!sp) return;
    u32 sub = ks & 3u;
    u32 sv = (sub == 0u) ? s_cur.x
        : ((sub == 1u) ? s_cur.y : ((sub == 2u) ? s_cur.z : s_cur.w));
    if (tid < 192u) w_q[tid][st ^ (tid & 7u)][2] = sv;
    else {
        u32 xr = tid - 192u;
        w_q[xr][st ^ (xr & 7u)][3] = sv;
    }
    if (sub == 0u && ks + 4u < k_steps) {
        const void* ptr = sp + ((ks + 4u) << 2u);
#if __CUDA_ARCH__ == 1210
        s_nxt = (tid < 192u) ? mx4_ld_ev256_4(ptr, w_pol)
                             : __ldg(reinterpret_cast<const uint4*>(ptr));
#else
        (void)w_pol;
        s_nxt = __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
    }
    if (sub == 3u) s_cur = s_nxt;
}

struct Mx4PlInit {
    u32 k_steps;
    u64 q_rb;
    const u8 *wg_q, *wu_q, *sp;
    uint4 s_cur, s_nxt;
};

static __device__ __forceinline__ Mx4PlInit mx4_pl64_init(
    u32 tid, u32 k, u32 stride, const Mx4GuTile& tile, const u8* wg, const u8* wu, const u8* x_s,
    const u32 (&rows)[64], u32 (&w_q)[192][8][4]) {
    u32 k_blks = k >> 5u, k_steps = k_blks >> 2u;
    u64 q_rb = u64(k) >> 1u, s_rb = u64(k_blks), q_exp = u64(stride) * q_rb;
    u64 exp_off = u64(tile.e) * u64(stride) * (q_rb + s_rb);
    const u8 *wg_q = wg + exp_off, *wg_s = wg_q + q_exp;
    const u8 *wu_q = wu + exp_off, *wu_s = wu_q + q_exp;
    const u8* sp = mx4_pl64_scale(tid, tile.n0, s_rb, k_blks, wg_s, wu_s, x_s, rows, w_q);
    uint4 s_cur = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
    if (k_steps > 0u && sp) s_cur = __ldg(reinterpret_cast<const uint4*>(sp));
    return {k_steps, q_rb, wg_q, wu_q, sp, s_cur, s_cur};
}

static __device__ __forceinline__ u64 mx4_evict_last_pol() {
    u64 pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

template <u32 NM>
static __device__ __forceinline__ u32 mx4_pl_mmask(u32 warp_m0, u32 n_tok) {
    u32 m_mask = 0u;
#pragma unroll
    for (u32 mi = 0u; mi < NM; mi++) {
        if (warp_m0 + (mi << 4u) < n_tok) m_mask |= (1u << mi);
    }
    return m_mask;
}

struct Mx4PlA64 {
    const u8* ptr[2];
    u32 off[2];

    __device__ __forceinline__ void cp(u32* aq_st, u32 aoff) const {
#pragma unroll
        for (u32 j = 0u; j < 2u; j++) {
            if (ptr[j]) matmul::cp16(aq_st + off[j], ptr[j] + aoff, true);
        }
    }
};

static __device__ __forceinline__ Mx4PlA64 mx4_pl64_init_a(
    u32 tid, u32 k, const u8* x_q, const u32 (&rows)[64], u32 (&a_q)[2][2][64][16]) {
    Mx4PlA64 out = {};
#pragma unroll
    for (u32 j = 0u; j < 2u; j++) {
        u32 u = tid + j * 256u;
        u32 r = u >> 3u, c16 = u & 7u, sr = rows[r];
        out.off[j] = ((c16 >> 2u) << 10u) | (r << 4u) | mx4_swiz16(r, c16 & 3u);
        if (sr != 0xFFFFFFFFu) {
            out.ptr[j] = x_q + u64(sr) * mx4_xq_stride(k) + (c16 << 4u);
        } else {
#pragma unroll
            for (u32 s = 0u; s < 2u; s++) {
                *reinterpret_cast<uint4*>(&a_q[s][0][0][0] + out.off[j]) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    return out;
}

// Quantizes 16 floats to MXFP8 and writes with evict-first hint.
static __device__ __forceinline__ void mx4_pl_q16(
    const float4* src, u8* oq, u8* os, u64 s_row, u32 col, u32 n, u32 blk, u32 sub, bool ok,
    u64 ef) {
    float4 v[4] = {};
    u32 uam = 0u;
    if (ok) {
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            v[j] = src[j];
            uam = max(uam, mx4_u4(v[j]));
        }
    }
    uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
    if (!ok) return;
    float inv = 1.0f;
    u32 sc = (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
    uint4 pk = make_uint4(mx4_pack4(v[0], inv), mx4_pack4(v[1], inv),
                          mx4_pack4(v[2], inv), mx4_pack4(v[3], inv));
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(oq + s_row * u64(n) + u64(col)), "r"(pk.x), "r"(pk.y), "r"(pk.z),
                    "r"(pk.w), "l"(ef)
                 : "memory");
    if (sub == 0u) os[s_row * u64(n >> 5u) + u64(blk)] = static_cast<u8>(sc);
}

template <u32 NH>
static __device__ __forceinline__ void mx4_pl_st_swiglu(
    float* dst, const float acc[NH * 2u][4], u32 idx, float lim) {
#pragma unroll
    for (u32 ni = 0u; ni < NH; ni++) {
        float v0 = mx4_swiglu(acc[ni][idx], acc[ni + NH][idx], lim);
        float v1 = mx4_swiglu(acc[ni][idx + 1u], acc[ni + NH][idx + 1u], lim);
        *reinterpret_cast<float2*>(dst + (ni << 3u)) = make_float2(v0, v1);
    }
}

// SwiGLU and MXFP8 epilogue for BM=64/128 BN=96/128 kernels.
template <u32 NM, u32 NH, u32 BN = 96u>
static __device__ __forceinline__ void mx4_gu96_epi(
    float (&ep_sm)[64][BN + 4u], const float acc[NM][NH * 2u][4], const volatile Mx4Epi* ep,
    u32 m_mask) {
    constexpr u32 PASSES = NM >> 1u;
    u8 *oq = static_cast<u8*>(ep->out_ptr), *os = static_cast<u8*>(ep->out_s_ptr);
    u32 e_start = ep->start, e_ntok = ep->n_tok, e_m0 = ep->m0, e_n0 = ep->n0, e_n = ep->n;
    float e_lim = ep->swiglu_lim;
    u32 tid = mx4_fresh_tid(), warp = tid >> 5u, lane = tid & 31u;
    u32 wm = (BN == 128u) ? (warp >> 3u) : (warp >> 2u);
    u32 wn = (BN == 128u) ? (warp & 7u) : (warp & 3u);
    u32 g = lane >> 2u, t4 = lane & 3u;
    u32 c_base = wn * (NH << 3u) + (t4 << 1u);
    u64 ef = mx4_evict_pol();
    prim::block_sync();
#pragma unroll
    for (u32 hp = 0u; hp < PASSES; hp++) {
#pragma unroll
        for (u32 d = 0u; d < 2u; d++) {
            u32 mi = (hp << 1u) | d;
            if ((m_mask >> mi) & 1u) {
                u32 lr0 = (wm << 5u) + (d << 4u) + g;
                u32 t_r0 = e_m0 + ((wm * NM + mi) << 4u) + g;
                if (t_r0 < e_ntok) mx4_pl_st_swiglu<NH>(&ep_sm[lr0][c_base], acc[mi], 0u, e_lim);
                if (t_r0 + 8u < e_ntok) {
                    mx4_pl_st_swiglu<NH>(&ep_sm[lr0 + 8u][c_base], acc[mi], 2u, e_lim);
                }
            }
        }
        prim::block_sync();
        if constexpr (BN == 128u) {
            u32 rr = tid >> 3u, u = tid & 7u, blk = u >> 1u, sub = u & 1u;
            u32 col0 = (blk << 5u) + (sub << 4u);
            u32 t_r = (PASSES == 1u)
                ? (e_m0 + rr)
                : (e_m0 + ((((rr >> 5u) << 2u) + (hp << 1u) + ((rr >> 4u) & 1u)) << 4u)
                   + (rr & 15u));
            mx4_pl_q16(reinterpret_cast<const float4*>(&ep_sm[rr][col0]), oq, os,
                       u64(e_start + t_r), e_n0 + col0, e_n, (e_n0 >> 5u) + blk, sub,
                       t_r < e_ntok, ef);
            if (PASSES > 1u && hp == 0u) prim::block_sync();
        } else {
            if (tid < 192u) {
                u32 r0 = tid / 6u, u = tid - r0 * 6u, blk = u >> 1u, sub = u & 1u;
                u32 col0 = (blk << 5u) + (sub << 4u);
                u32 t_r0 = e_m0 + r0;
                mx4_pl_q16(reinterpret_cast<const float4*>(&ep_sm[r0][col0]), oq, os,
                           u64(e_start + t_r0), e_n0 + col0, e_n, (e_n0 >> 5u) + blk, sub,
                           t_r0 < e_ntok, ef);
                if (e_m0 + 32u < e_ntok) {
                    u32 rr1 = r0 + 32u, t_r1 = e_m0 + rr1;
                    mx4_pl_q16(reinterpret_cast<const float4*>(&ep_sm[rr1][col0]), oq, os,
                               u64(e_start + t_r1), e_n0 + col0, e_n, (e_n0 >> 5u) + blk, sub,
                               t_r1 < e_ntok, ef);
                }
            }
        }
    }
}

template <bool BOTH>
static __device__ __forceinline__ void mx4_gu64_comp(
    const mx4_smem_pl64& sm, u32 st, u32 wm, u32 wn24, u32 g, u32 a_ld_r, u32 half_c,
    u32 sa_off, u32 wr_ld0, u32 wr_ld1, u32 wr_ld2, u32 w_sw, float acc[2][6][4]) {
    u32 ar0 = (wm << 5u) + sa_off;
    u32 sa0 = sm.w_q[ar0][st ^ (ar0 & 7u)][3];
    u32 sa1 = BOTH ? sm.w_q[ar0 + 16u][st ^ (ar0 & 7u)][3] : 0x7F7F7F7Fu;
    u32 swp[6];
#pragma unroll
    for (u32 i = 0u; i < 3u; i++) {
        u32 wr = wn24 + (i << 3u) + g;
        u32 h = st ^ (wr & 7u);
        swp[i] = sm.w_q[wr][h][2];
        swp[i + 3u] = sm.w_q[96u + wr][h][2];
    }
#pragma unroll
    for (u32 sb = 0u; sb < 4u; sb++) {
        u32 kh = sb >> 1u, cb = (sb & 1u) << 1u, wh = (sb << 1u) ^ w_sw;
        u32 af0[4], af1[4], b0[4], b1[4], b2[4];
        u32 r0 = (wm << 5u) + a_ld_r;
        mma::ldmatrix_x4(af0, &sm.a_q[st][kh][r0][mx4_swiz16(r0, cb | half_c)]);
        if constexpr (BOTH) {
            u32 r1 = r0 + 16u;
            mma::ldmatrix_x4(af1, &sm.a_q[st][kh][r1][mx4_swiz16(r1, cb | half_c)]);
        }
        mx4_ldm_b4x16_x4(b0, &sm.w_q[wr_ld0][wh][0]);
        mx4_ldm_b4x16_x4(b1, &sm.w_q[wr_ld1][wh][0]);
        mx4_ldm_b4x16_x4(b2, &sm.w_q[wr_ld2][wh][0]);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) b0[i] <<= 2u;
        {
            u32 bw0[2] = {b0[0], b0[1]}, bw1[2] = {b0[2], b0[3]};
            mx4_mma_bid(acc[0][0], af0, bw0, sa0, swp[0], u16(sb));
            if constexpr (BOTH) mx4_mma_bid(acc[1][0], af1, bw0, sa1, swp[0], u16(sb));
            mx4_mma_bid(acc[0][1], af0, bw1, sa0, swp[1], u16(sb));
            if constexpr (BOTH) mx4_mma_bid(acc[1][1], af1, bw1, sa1, swp[1], u16(sb));
        }
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) b1[i] <<= 2u;
        {
            u32 bw2[2] = {b1[0], b1[1]}, bw3[2] = {b1[2], b1[3]};
            mx4_mma_bid(acc[0][2], af0, bw2, sa0, swp[2], u16(sb));
            if constexpr (BOTH) mx4_mma_bid(acc[1][2], af1, bw2, sa1, swp[2], u16(sb));
            mx4_mma_bid(acc[0][3], af0, bw3, sa0, swp[3], u16(sb));
            if constexpr (BOTH) mx4_mma_bid(acc[1][3], af1, bw3, sa1, swp[3], u16(sb));
        }
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) b2[i] <<= 2u;
        {
            u32 bw4[2] = {b2[0], b2[1]}, bw5[2] = {b2[2], b2[3]};
            mx4_mma_bid(acc[0][4], af0, bw4, sa0, swp[4], u16(sb));
            if constexpr (BOTH) mx4_mma_bid(acc[1][4], af1, bw4, sa1, swp[4], u16(sb));
            mx4_mma_bid(acc[0][5], af0, bw5, sa0, swp[5], u16(sb));
            if constexpr (BOTH) mx4_mma_bid(acc[1][5], af1, bw5, sa1, swp[5], u16(sb));
        }
    }
}

// BM=64 BN=96 planar gate+up+SwiGLU with b4x16_p64 ldmatrix.
static __device__ __forceinline__ void mx4_guq_bn96p64_body(
    const u8* x_q, u32 k, const Mx4GuTile& tile, Mx4PlInit& p, mx4_smem_pl64& sm) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wm = warp >> 2u, wn = warp & 3u;
    u32 m_mask = mx4_pl_mmask<2u>(tile.m0 + (wm << 5u), tile.n_tok);
    u32 wr0 = tid >> 2u, wc0 = tid & 3u;
    u32 wsw0 = (wc0 << 1u) ^ (wr0 & 7u), wsw1 = wsw0 ^ 1u;
    const u8* wp[3] = {
        p.wg_q + u64(tile.n0 + wr0) * p.q_rb + (wc0 << 4u),
        (wr0 < 32u ? (p.wg_q + u64(tile.n0 + wr0 + 64u) * p.q_rb)
                   : (p.wu_q + u64(tile.n0 + wr0 - 32u) * p.q_rb)) + (wc0 << 4u),
        p.wu_q + u64(tile.n0 + wr0 + 32u) * p.q_rb + (wc0 << 4u),
    };
    auto a = mx4_pl64_init_a(tid, k, x_q, sm.rows, sm.a_q);
    bool ev_w = (tile.n_tok <= 64u);
    u64 w_norm = mx4_norm_pol(), w_ev = mx4_evict_pol();
    uint4 rw[3];
    auto issue = [&](u32 st, u32 ks) {
        u32 qoff = ks << 6u, aoff = ks << 7u;
        a.cp(&sm.a_q[st][0][0][0], aoff);
        matmul::cp_commit();
        u64 wp_cur = (ev_w && (ks & 3u) == 3u) ? w_ev : w_norm;
#pragma unroll
        for (u32 j = 0u; j < 3u; j++) rw[j] = mx4_ld_ev256_4(wp[j] + qoff, wp_cur);
#if __CUDA_ARCH__ == 1210
        if ((ks & 3u) == 0u && ks + 4u < p.k_steps && wc0 < 2u) {
            u32 poff = ((ks + 4u) << 6u) + (wc0 << 7u);
#pragma unroll
            for (u32 j = 0u; j < 3u; j++) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"(wp[j] + poff));
            }
        }
#endif
        mx4_pl64_scwr(tid, st, ks, p.k_steps, p.sp, p.s_cur, p.s_nxt, sm.w_q, w_norm);
    };
    auto st_w = [&]() {
#pragma unroll
        for (u32 j = 0u; j < 3u; j++) {
            u32 r = wr0 + (j << 6u);
            *reinterpret_cast<uint2*>(&sm.w_q[r][wsw0][0]) = make_uint2(rw[j].x, rw[j].y);
            *reinterpret_cast<uint2*>(&sm.w_q[r][wsw1][0]) = make_uint2(rw[j].z, rw[j].w);
        }
    };
    float acc[2][6][4] = {};
    u32 g = lane >> 2u, t4 = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
    u32 sa_off = g + ((t4 & 1u) << 3u), wn24 = wn * 24u;
    u32 wr_ld0 = wn24 + ((lane >> 4u) << 3u) + (lane & 7u);
    u32 wr_ld1 = (lane < 16u) ? (wn24 + 16u + (lane & 7u)) : (96u + wn24 + (lane & 7u));
    u32 wr_ld2 = 96u + wn24 + 8u + ((lane >> 4u) << 3u) + (lane & 7u);
    u32 w_sw = ((lane >> 3u) & 1u) ^ (lane & 7u);
    auto comp = [&](u32 st) {
        if (m_mask == 3u) {
            mx4_gu64_comp<true>(sm, st, wm, wn24, g, a_ld_r, half_c, sa_off,
                                wr_ld0, wr_ld1, wr_ld2, w_sw, acc);
        } else if (m_mask != 0u) {
            mx4_gu64_comp<false>(sm, st, wm, wn24, g, a_ld_r, half_c, sa_off,
                                 wr_ld0, wr_ld1, wr_ld2, w_sw, acc);
        }
    };
    if (p.k_steps > 0u) {
        issue(0u, 0u);
        st_w();
        matmul::cp_wait0();
        prim::block_sync();
    }
#pragma unroll 1
    for (u32 ks = 0u; ks < p.k_steps; ks++) {
        u32 st = ks & 1u, nxt = st ^ 1u;
        bool has_nxt = (ks + 1u) < p.k_steps;
        if (has_nxt) issue(nxt, ks + 1u);
        comp(st);
        if (has_nxt) {
            prim::block_sync();
            st_w();
            matmul::cp_wait0();
            prim::block_sync();
        }
    }
    TESSERA_PDL_GO();
    mx4_gu96_epi<2u, 3u>(sm.ep, acc, &sm.epi, m_mask);
}

// Single-pass bank-padded SwiGLU + MXFP8 epilogue for BM=128.
static __device__ __forceinline__ void mx4_pl128_epi_1pass(
    float (&ep_sm)[128][DS41_MX4_PL_EP_STRIDE], const float acc[4][4][4],
    const volatile Mx4Epi* ep) {
    u8 *oq = static_cast<u8*>(ep->out_ptr), *os = static_cast<u8*>(ep->out_s_ptr);
    u32 e_start = ep->start, e_ntok = ep->n_tok, e_m0 = ep->m0, e_n0 = ep->n0, e_n = ep->n;
    float e_lim = ep->swiglu_lim;
    u32 tid = mx4_fresh_tid(), warp = tid >> 5u, lane = tid & 31u;
    u32 wm = (warp >= 6u) ? 1u : 0u, wn = warp - wm * 6u;
    u32 rem_tok = (e_ntok > e_m0) ? min(128u, e_ntok - e_m0) : 0u;
    u32 tot_mi = (rem_tok + 15u) >> 4u, half_mi = (tot_mi + 1u) >> 1u;
    u32 my_mi0 = wm * half_mi, my_nmi = (wm == 0u) ? half_mi : (tot_mi - half_mi);
    u32 g = lane >> 2u, t4 = lane & 3u;
    u32 c_base = (wn << 4u) + (t4 << 1u);
    u64 ef = mx4_evict_pol();
    prim::block_sync();
#pragma unroll
    for (u32 mi = 0u; mi < 4u; mi++) {
        if (mi < my_nmi) {
            u32 lr0 = ((my_mi0 + mi) << 4u) + g;
            u32 t_r0 = e_m0 + lr0;
            bool ok0 = t_r0 < e_ntok, ok1 = (t_r0 + 8u) < e_ntok;
#pragma unroll
            for (u32 ni = 0u; ni < 2u; ni++) {
                u32 c = c_base + (ni << 3u);
                u32 cs = c + ((c >> 5u) << 2u);
                if (ok0) {
                    *reinterpret_cast<float2*>(&ep_sm[lr0][cs]) = make_float2(
                        mx4_swiglu(acc[mi][ni][0], acc[mi][ni + 2u][0], e_lim),
                        mx4_swiglu(acc[mi][ni][1], acc[mi][ni + 2u][1], e_lim));
                }
                if (ok1) {
                    *reinterpret_cast<float2*>(&ep_sm[lr0 + 8u][cs]) = make_float2(
                        mx4_swiglu(acc[mi][ni][2], acc[mi][ni + 2u][2], e_lim),
                        mx4_swiglu(acc[mi][ni][3], acc[mi][ni + 2u][3], e_lim));
                }
            }
        }
    }
    prim::block_sync();
    u32 r0 = mx4_div_tk(tid, 6u), u = tid - r0 * 6u, blk = u >> 1u, sub = u & 1u;
    u32 col_sm = blk * 36u + (sub << 4u);
    u32 col_gl = (blk << 5u) + (sub << 4u);
    u32 t_r0 = e_m0 + r0;
    mx4_pl_q16(reinterpret_cast<const float4*>(&ep_sm[r0][col_sm]), oq, os,
               u64(e_start + t_r0), e_n0 + col_gl, e_n, (e_n0 >> 5u) + blk, sub,
               t_r0 < e_ntok, ef);
    if (e_m0 + 64u < e_ntok) {
        u32 rr1 = r0 + 64u, t_r1 = e_m0 + rr1;
        mx4_pl_q16(reinterpret_cast<const float4*>(&ep_sm[rr1][col_sm]), oq, os,
                   u64(e_start + t_r1), e_n0 + col_gl, e_n, (e_n0 >> 5u) + blk, sub,
                   t_r1 < e_ntok, ef);
    }
}

template <u32 NMI>
static __device__ __forceinline__ void mx4_pl128_comp(
    const mx4_smem_pl128& sm, u32 st, u32 ws, u32 aw_sm, u32 sc_pack, float acc[4][4][4]) {
    u32 a_sm_off0 = aw_sm & 0xFFFu, w_sm_off = aw_sm >> 12u;
    u32 sa_base = (sc_pack >> 14u) & 0x7Fu, sw_g = sc_pack >> 21u;
    u32 sa[NMI], swp[4];
#pragma unroll
    for (u32 i = 0u; i < NMI; i++) {
        u32 ar = sa_base + (i << 4u);
        sa[i] = sm.w_q[1][ar][st ^ (ar & 7u)][2];
    }
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        u32 wr = (i >> 1u) * 96u + sw_g + ((i & 1u) << 3u);
        swp[i] = sm.w_q[0][wr][st ^ (wr & 7u)][2];
    }
    const u32* aq = &sm.a_q[st][0][0][0];
    const u32* wq = &sm.w_q[ws][0][0][0];
    u32 a_sm_off1 = a_sm_off0 ^ 8u;
    u32 af[2][4], b0[4], b1[4];
    mma::ldmatrix_x4(af[0], aq + a_sm_off0);
    mx4_ldm_b4x16_x4(b0, wq + w_sm_off);
    mx4_ldm_b4x16_x4(b1, wq + w_sm_off + 3072u);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) b0[i] <<= 2u;
#pragma unroll
    for (u32 sb = 0u; sb < 4u; sb++) {
        u32 kh_off = (sb >> 1u) << 11u;
        u32 a_off = ((sb & 1u) ? a_sm_off1 : a_sm_off0) + kh_off;
#pragma unroll
        for (u32 mi = 0u; mi < NMI; mi++) {
            u32 cur = (sb * NMI + mi) & 1u;
            if (mi + 1u < NMI) {
                mma::ldmatrix_x4(af[cur ^ 1u], aq + a_off + ((mi + 1u) << 8u));
            } else if (sb + 1u < 4u) {
                u32 nkh = ((sb + 1u) >> 1u) << 11u;
                u32 na = ((sb + 1u) & 1u) ? a_sm_off1 : a_sm_off0;
                mma::ldmatrix_x4(af[cur ^ 1u], aq + na + nkh);
            }
            u32 bw0[2] = {b0[0], b0[1]}, bw1[2] = {b0[2], b0[3]};
            mx4_mma_bid(acc[mi][0], af[cur], bw0, sa[mi], swp[0], u16(sb));
            mx4_mma_bid(acc[mi][1], af[cur], bw1, sa[mi], swp[1], u16(sb));
            if (mi == 0u) {
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) b1[i] <<= 2u;
            }
            if (mi + 1u == NMI && sb + 1u < 4u) {
                u32 nw = w_sm_off ^ ((sb + 1u) << 3u);
                mx4_ldm_b4x16_x4(b0, wq + nw);
            }
            u32 bw2[2] = {b1[0], b1[1]}, bw3[2] = {b1[2], b1[3]};
            mx4_mma_bid(acc[mi][2], af[cur], bw2, sa[mi], swp[2], u16(sb));
            mx4_mma_bid(acc[mi][3], af[cur], bw3, sa[mi], swp[3], u16(sb));
            if (mi + 1u == NMI && sb + 1u < 4u) {
                u32 nw = w_sm_off ^ ((sb + 1u) << 3u);
                mx4_ldm_b4x16_x4(b1, wq + nw + 3072u);
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) b0[i] <<= 2u;
            }
        }
    }
}

// BM=128 BN=96 planar gate+up+SwiGLU with balanced warp-M.
static __device__ __forceinline__ void mx4_guq_bn96p128_body(
    const u8* x_q, const u8* x_s, const u8* wg, const u8* wu, u32 k, u32 stride,
    const Mx4GuTile& tile, mx4_smem_pl128& sm) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wm = (warp >= 6u) ? 1u : 0u, wn = warp - wm * 6u;
    u32 rem_tok = (tile.n_tok > tile.m0) ? min(128u, tile.n_tok - tile.m0) : 0u;
    u32 tot_mi = (rem_tok + 15u) >> 4u;
    if (tot_mi == 0u) return;
    u32 active_r = tot_mi << 4u;
    u32 k_blks = k >> 5u, k_steps = k_blks >> 2u;
    u64 q_rb = u64(k) >> 1u, s_rb = u64(k_blks), q_exp = u64(stride) * q_rb;
    u64 exp_off = u64(tile.e) * u64(stride) * (q_rb + s_rb);
    const u8 *wg_q = wg + exp_off, *wg_s = wg_q + q_exp;
    const u8 *wu_q = wu + exp_off, *wu_s = wu_q + q_exp;
    const u8* sp = nullptr;
    if (tid < 96u) sp = wg_s + u64(tile.n0 + tid) * s_rb;
    else if (tid < 192u) sp = wu_s + u64(tile.n0 + tid - 96u) * s_rb;
    else if (tid < 320u) {
        u32 xr = tid - 192u;
        if (xr < active_r) {
            u32 sr = sm.rows[xr];
            if (sr != 0xFFFFFFFFu) {
                sp = x_s + u64(sr) * mx4_xs_stride(k_blks);
            } else {
#pragma unroll
                for (u32 s = 0u; s < 3u; s++) sm.w_q[1][xr][s ^ (xr & 7u)][2] = 0x7F7F7F7Fu;
            }
        }
    }
    uint4 s_cur = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
    if (k_steps > 0u && sp) {
        s_cur = (tid < 192u) ? mx4_ld_ev256_4(sp, mx4_norm_pol())
                             : __ldg(reinterpret_cast<const uint4*>(sp));
    }
    u32 half_mi = (tot_mi + 1u) >> 1u;
    u32 my_mi0 = wm * half_mi;
    u32 my_nmi = (wm == 0u) ? half_mi : (tot_mi - half_mi);

    u32 wr0 = tid >> 2u, wc0 = tid & 3u;
    u32 wsw0 = (wc0 << 1u) ^ (wr0 & 7u);
    u32 w_st0 = (wr0 << 5u) | (wsw0 << 2u);
    const u8* wp0 = wg_q + u64(tile.n0 + wr0) * q_rb + (wc0 << 4u);
    u64 wu_diff = reinterpret_cast<u64>(wu) - reinterpret_cast<u64>(wg);
    u32 sc_off = (tid < 192u)
        ? ((tid << 5u) | ((tid & 7u) << 2u) | 2u)
        : (6144u + (((tid - 192u) << 5u) | (((tid - 192u) & 7u) << 2u) | 2u));
    u32 ar0 = tid >> 3u, ac16 = tid & 7u;
    u32 a_off0 = ((ac16 >> 2u) << 11u) | (ar0 << 4u) | mx4_swiz16(ar0, ac16 & 3u);
    u32 aw_st = a_off0 | (w_st0 << 12u) | (wc0 << 24u)
        | (u32(tile.n_tok <= 128u) << 26u) | (my_nmi << 27u);
    const u8* a_ptr[3] = {};
#pragma unroll
    for (u32 j = 0u; j < 3u; j++) {
        u32 r = ar0 + j * 48u;
        if (r < active_r) {
            u32 sr = sm.rows[r];
            if (sr != 0xFFFFFFFFu) {
                a_ptr[j] = x_q + u64(sr) * mx4_xq_stride(k) + (ac16 << 4u);
            } else {
#pragma unroll
                for (u32 s = 0u; s < 3u; s++) {
                    *reinterpret_cast<uint4*>(&sm.a_q[s][0][0][0] + a_off0 + j * 768u) =
                        make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    }
    u32 aw_sm, sc_pack;
    {
        u32 g = lane >> 2u, t4 = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
        u32 r_base = (my_mi0 << 4u) + a_ld_r;
        u32 a_sm_off0 = (r_base << 4u) | mx4_swiz16(a_ld_r, half_c);
        u32 sa_base = (my_mi0 << 4u) + g + ((t4 & 1u) << 3u);
        u32 sw_g = (wn << 4u) + g;
        u32 wr_g = (wn << 4u) + ((lane >> 4u) << 3u) + (lane & 7u);
        u32 w_sw = ((lane >> 3u) & 1u) ^ (wr_g & 7u);
        u32 w_sm_off = (wr_g << 5u) | (w_sw << 2u);
        aw_sm = a_sm_off0 | (w_sm_off << 12u);
        sc_pack = sc_off | (sa_base << 14u) | (sw_g << 21u);
    }
    uint4 rw0, rw1;
    auto issue_a = [&](u32 st, u32 ks) {
        u32 aoff = ks << 7u;
        u32* ab = &sm.a_q[st][0][0][0] + (aw_st & 0xFFFu);
#pragma unroll
        for (u32 j = 0u; j < 3u; j++) {
            if (a_ptr[j]) matmul::cp16(ab + j * 768u, a_ptr[j] + aoff, true);
        }
        matmul::cp_commit();
        if (sp) {
            u32 sub = ks & 3u;
            u32 sv = (sub == 0u) ? s_cur.x
                : ((sub == 1u) ? s_cur.y : ((sub == 2u) ? s_cur.z : s_cur.w));
            (&sm.w_q[0][0][0][0])[(sc_pack & 0x3FFFu) ^ (st << 2u)] = sv;
            if (sub == 3u && ks + 1u < k_steps) {
                const void* np = sp + ((ks + 1u) << 2u);
                s_cur = ((sc_pack & 0x3FFFu) < 6144u) ? mx4_ld_ev256_4(np, mx4_norm_pol())
                                                      : __ldg(reinterpret_cast<const uint4*>(np));
            }
        }
    };
    auto ld_w = [&](u32 ks, bool ev_now) {
        u32 qoff = ks << 6u;
        u64 w_pol = ev_now ? mx4_evict_pol() : mx4_norm_pol();
        const u8* p0 = wp0 + qoff;
        const u8* p1 = reinterpret_cast<const u8*>(reinterpret_cast<u64>(p0) + wu_diff);
        rw0 = mx4_ld_ev256_4(p0, w_pol);
        rw1 = mx4_ld_ev256_4(p1, w_pol);
        u32 wc = (aw_st >> 24u) & 3u;
        if ((ks & 3u) == 0u && ks + 4u < k_steps && wc < 2u) {
            const u8* pf0 = wp0 + ((ks + 4u) << 6u) + (wc << 7u);
            const u8* pf1 = reinterpret_cast<const u8*>(reinterpret_cast<u64>(pf0) + wu_diff);
            asm volatile("prefetch.global.L2 [%0];" :: "l"(pf0));
            asm volatile("prefetch.global.L2 [%0];" :: "l"(pf1));
        }
    };
    auto st_w = [&](u32 ws) {
        u32* wb = &sm.w_q[ws][0][0][0];
        u32 ws0 = (aw_st >> 12u) & 0xFFFu;
        u32 ws1 = ws0 ^ 4u;
        *reinterpret_cast<uint2*>(wb + ws0) = make_uint2(rw0.x, rw0.y);
        *reinterpret_cast<uint2*>(wb + ws1) = make_uint2(rw0.z, rw0.w);
        *reinterpret_cast<uint2*>(wb + ws0 + 3072u) = make_uint2(rw1.x, rw1.y);
        *reinterpret_cast<uint2*>(wb + ws1 + 3072u) = make_uint2(rw1.z, rw1.w);
    };
    float acc[4][4][4] = {};
    if (k_steps > 0u) {
        issue_a(0u, 0u);
        ld_w(0u, false);
        st_w(0u);
        if (k_steps > 1u) {
            issue_a(1u, 1u);
            ld_w(1u, false);
            matmul::cp_wait1();
        } else {
            matmul::cp_wait0();
        }
        prim::block_sync();
    }
    if (tot_mi == 8u) {
        auto step_full = [&](u32 s, u32 s2, u32 ws, u32 ks) {
            if (ks + 2u < k_steps) issue_a(s2, ks + 2u);
            mx4_pl128_comp<4u>(sm, s, ws, aw_sm, sc_pack, acc);
            if (ks + 1u < k_steps) {
                st_w(ws ^ 1u);
                if (ks + 2u < k_steps) {
                    ld_w(ks + 2u, ((aw_st >> 26u) & 1u) && (((ks + 2u) & 3u) == 3u));
                    matmul::cp_wait1();
                } else {
                    matmul::cp_wait0();
                }
                prim::block_sync();
            }
        };
        u32 ks = 0u;
#pragma unroll 1
        for (; ks + 3u <= k_steps; ks += 3u) {
            u32 ws = ks & 1u;
            step_full(0u, 2u, ws, ks);
            step_full(1u, 0u, ws ^ 1u, ks + 1u);
            step_full(2u, 1u, ws, ks + 2u);
        }
        if (ks < k_steps) step_full(0u, 2u, ks & 1u, ks);
        if (ks + 1u < k_steps) step_full(1u, 0u, (ks + 1u) & 1u, ks + 1u);
    } else {
        auto comp_part = [&](u32 st, u32 ws) {
            u32 nmi = (aw_st >> 27u) & 7u;
            if (nmi == 4u) {
                mx4_pl128_comp<4u>(sm, st, ws, aw_sm, sc_pack, acc);
            } else if (nmi == 3u) {
                mx4_pl128_comp<3u>(sm, st, ws, aw_sm, sc_pack, acc);
            } else if (nmi == 2u) {
                mx4_pl128_comp<2u>(sm, st, ws, aw_sm, sc_pack, acc);
            } else if (nmi == 1u) {
                mx4_pl128_comp<1u>(sm, st, ws, aw_sm, sc_pack, acc);
            }
        };
        u32 s = 0u, s2 = 2u, ws = 0u;
#pragma unroll 1
        for (u32 ks = 0u; ks < k_steps; ks++) {
            if (ks + 2u < k_steps) issue_a(s2, ks + 2u);
            comp_part(s, ws);
            if (ks + 1u < k_steps) {
                st_w(ws ^ 1u);
                if (ks + 2u < k_steps) {
                    ld_w(ks + 2u, ((aw_st >> 26u) & 1u) && (((ks + 2u) & 3u) == 3u));
                    matmul::cp_wait1();
                } else {
                    matmul::cp_wait0();
                }
                prim::block_sync();
            }
            u32 ns = (s == 2u) ? 0u : (s + 1u);
            s2 = s;
            s = ns;
            ws ^= 1u;
        }
    }
    TESSERA_PDL_GO();
    mx4_pl128_epi_1pass(sm.ep, acc, &sm.epi);
}

#if !defined(DS41_MX4_ONLY_BN128) && !defined(DS41_MX4_ONLY_DMR_F32) && !defined(DS41_MX4_ONLY_TMA) && !defined(DS41_MX4_ONLY_W4A4)
extern "C" __global__ __launch_bounds__(DS41_MX4_PL_THR, DS41_MX4_PL_MB) void
ds41_mx4_guq_bn96p(
    const u8* x_q, const u8* x_s, const u8* wg, const u8* wu, const u32* offsets, const u32* perm,
    const u32* tile_meta, u8* oq, u8* os, u32 n, u32 k, u32 stride, u32 repeat, float lim) {
    TESSERA_PDL_WAIT();
    extern __shared__ u32 sm_raw[];
    Mx4GuTile tile;
#if DS41_MX4_GU_BM == 64u
    auto& sm = *reinterpret_cast<mx4_smem_pl64*>(sm_raw);
    if (!mx4_gu_q_setup<64u, 96u>(wg, wu, offsets, perm, tile_meta, oq, os, n, k,
                                  stride, repeat, lim, sm.rows, sm.epi, tile)) {
        return;
    }
    auto p = mx4_pl64_init(threadIdx.x, k, stride, tile, wg, wu, x_s, sm.rows, sm.w_q);
    mx4_guq_bn96p64_body(x_q, k, tile, p, sm);
#else
    auto& sm = *reinterpret_cast<mx4_smem_pl128*>(sm_raw);
    if (!mx4_gu_q_setup<128u, 96u>(wg, wu, offsets, perm, tile_meta, oq, os, n, k,
                                   stride, repeat, lim, sm.rows, sm.epi, tile)) {
        return;
    }
    mx4_guq_bn96p128_body(x_q, x_s, wg, wu, k, stride, tile, sm);
#endif
}
#endif

#elif defined(TESSERA_CUDA) && !defined(DS41_MX4_ONLY_W4A4)
extern "C" __global__ void ds41_mx4_guq_bn96p(
    const u8*, const u8*, const u8*, const u8*, const u32*, const u32*, const u32*, u8*, u8*, u32,
    u32, u32, u32, float) {}
#endif
