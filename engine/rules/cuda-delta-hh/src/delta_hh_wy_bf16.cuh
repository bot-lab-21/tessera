// L2-windowed chunk-parallel BF16 MMA Householder WY prefill.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

namespace {

constexpr u32 HH_BF_TILE = 16u;
constexpr u32 HH_BF_NT = 2u;
constexpr u32 HH_BF_PREP_BYTES = 17024u;

struct alignas(128) Bf16ChunkPrep64 {
    u32 t_blk[10][2][16][HH_STRIDE_V16];
    u32 cq_hilo[2][HH_MAX_TOKS_CAP][HH_STRIDE_U64];
    float exp_g[32];
    float exp_last[32];
    float beta[HH_CHUNK];
    u32 bad;
    u32 pad[31];
};
static_assert(sizeof(Bf16ChunkPrep64) == HH_BF_PREP_BYTES, "Bf16ChunkPrep64 size");

struct alignas(16) Bf16RecCursor {
    u32 cid;
    u32 prev_row;
    u32 loaded;
    u32 pad;
};
static_assert(sizeof(Bf16RecCursor) == 16u, "Bf16RecCursor size");

struct alignas(128) Bf16PrepWinSmem {
    u32 row_idx[HH_MAX_TOKS_CAP];
    u32 tok_step[HH_CHUNK];
    double g_tok[32];
    float exp_g[32];
    float exp_last[32];
    float beta[HH_CHUNK];
    float dmat[HH_MAX_TOKS_CAP][32];
    u32 cq_hilo[2][HH_MAX_TOKS_CAP][HH_STRIDE_U64];
    union {
        struct {
            u32 buf_k[HH_CHUNK][HH_STRIDE_K];
            u32 buf_q[HH_MAX_TOKS_CAP][HH_STRIDE_K];
        } qk;
        struct {
            u32 t_blk[10][2][16][HH_STRIDE_V16];
            float l_diag[4][16][16];
            u32 z_blk[4][2][16][HH_STRIDE_V16];
        } inv;
    } u;
};

struct alignas(128) Bf16RecWinSmem {
    u32 buf_k[2][HH_CHUNK][HH_STRIDE_K];
    union {
        struct {
            u32 buf_q[HH_MAX_TOKS_CAP][HH_STRIDE_K];
            u32 buf_s[2][HH_BF_TILE][HH_STRIDE_K];
        } p1;
        struct {
            u32 rhs_hilo[2][HH_CHUNK][HH_STRIDE_V16];
            u32 t_blk[10][2][16][HH_STRIDE_V16];
        } p2;
        struct {
            u32 u_dec_hilo[2][HH_CHUNK][HH_STRIDE_V16];
            u32 u_hilo[2][HH_CHUNK][HH_STRIDE_V16];
            u32 cq_hilo[2][HH_MAX_TOKS_CAP][HH_STRIDE_U64];
        } p3;
        SeqSmem64T<HH_BF_TILE> seq;
    } w;
};
static_assert(sizeof(Bf16RecWinSmem) == 47104u, "Bf16RecWinSmem size");

union alignas(128) Bf16WinSmem64 {
    Bf16PrepWinSmem prep;
    Bf16RecWinSmem rec;
};
static_assert(sizeof(Bf16WinSmem64) == 47104u, "Bf16WinSmem64 size");

// One unrolled step of 2-plane K@S (+ optional Q@S).
TESSERA_FN void hh_ldm2_trans(u32 (&r)[2], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}

TESSERA_FN void hh_st2p_v16(
    u32 (&dst)[2][HH_CHUNK][HH_STRIDE_V16], u32 r0, u32 cu,
    float a0, float a1, float b0, float b1) {
    u32 hi, lo, sw0 = hh_sw8(r0, cu), sw1 = hh_sw8(r0 + 8u, cu);
    hh_pack_hilo2(a0, a1, hi, lo);
    dst[0][r0][sw0] = hi; dst[1][r0][sw0] = lo;
    hh_pack_hilo2(b0, b1, hi, lo);
    dst[0][r0 + 8u][sw1] = hi; dst[1][r0 + 8u][sw1] = lo;
}

// Three-term 2-plane BF16 MMA with optional exact abs-peak.
template <bool WITH_PEAK>
TESSERA_FN void hh_mma_3t_core(
    float acc[4], float peak[4], u32 a_hi, u32 a_lo, u32 b_hi, u32 b_lo,
    u32 a_off, u32 b_off) {
    u32 fa_hi[4], fa_lo[4], fb_hi[2], fb_lo[2];
    hh_ldm4(fa_hi, a_hi + a_off);
    hh_ldm2_trans(fb_hi, b_hi + b_off);
    hh_mma(acc, fa_hi, fb_hi);
    if constexpr (WITH_PEAK) {
        u32 aa[4] = {fa_hi[0] & 0x7FFF7FFFu, fa_hi[1] & 0x7FFF7FFFu,
                     fa_hi[2] & 0x7FFF7FFFu, fa_hi[3] & 0x7FFF7FFFu};
        u32 bb[2] = {fb_hi[0] & 0x7FFF7FFFu, fb_hi[1] & 0x7FFF7FFFu};
        hh_mma(peak, aa, bb);
    }
    hh_ldm2_trans(fb_lo, b_lo + b_off);
    hh_mma(acc, fa_hi, fb_lo);
    hh_ldm4(fa_lo, a_lo + a_off);
    hh_mma(acc, fa_lo, fb_hi);
}

// Multiply two 16x16 swizzled 2-plane blocks into one 16x8 tile.
TESSERA_FN void hh_mma_blk_3t(
    float acc[4], u32 a_base, u32 b_base, u32 ni, u32 lane) {
    u32 lr = lane & 15u, sw = (lr >> 2u) & 1u;
    u32 a_off = (lr << 5u) | (((lane >> 4u) ^ sw) << 4u);
    u32 b_off = (lr << 5u) | ((ni ^ sw) << 4u);
    float dummy[4];
    hh_mma_3t_core<false>(acc, dummy, a_base, a_base + 512u, b_base, b_base + 512u, a_off, b_off);
}

TESSERA_FN bool hh_inv16_blk_warp(
    float (&l_diag)[4][16][16], u32 (&t_dst)[2][16][HH_STRIDE_V16],
    u32 b, u32 L, u32 lane) {
    bool bad = hh_inv16_bd_core(l_diag, b, lane);
    u32 base = b << 4u;
#pragma unroll
    for (u32 it = 0u; it < 4u; it++) {
        u32 idx = (it << 5u) + lane, r = idx >> 3u, cu = idx & 7u, c0 = cu << 1u, c1 = c0 + 1u;
        float v0 = (base + r < L && c0 <= r) ? l_diag[b][r][c0 ^ r] : 0.0f;
        float v1 = (base + r < L && c1 <= r) ? l_diag[b][r][c1 ^ r] : 0.0f;
        u32 hi, lo, sw = hh_sw8(r, cu);
        hh_pack_hilo2(v0, v1, hi, lo);
        t_dst[0][r][sw] = hi; t_dst[1][r][sw] = lo;
    }
    return bad;
}

// Block-indexed 64x64 inversion using warp-16 and BF16 TC merges.
TESSERA_FN bool hh_inv64_blk_tc(
    float (&l_diag)[4][16][16], u32 (&t_blk)[10][2][16][HH_STRIDE_V16],
    u32 (&z_blk)[4][2][16][HH_STRIDE_V16], u32 L, u32 warp, u32 lane, u32 g, u32 t) {
    bool bad = false;
    if (warp < 4u) {
        u32 d_idx = (warp * (warp + 3u)) >> 1u;
        bad = hh_inv16_blk_warp(l_diag, t_blk[d_idx], warp, L, lane);
    }
    __syncthreads();
    if (L <= 16u) return bad;

    u32 a_t = hh_smem_addr(&t_blk[0][0][0][0]);
    u32 a_z = hh_smem_addr(&z_blk[0][0][0][0]);

    // B=16 merge for blocks (1,0) and (3,2).
    if (warp < 4u) {
        u32 p = warp >> 1u, ni = warp & 1u, rb = (p == 0u) ? 16u : 48u;
        u32 dm = (p == 0u) ? 2u : 9u, ob = (p == 0u) ? 1u : 8u;
        if (rb < L) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            hh_mma_blk_3t(acc, a_t + (dm << 10u), a_t + (ob << 10u), ni, lane);
            bool in0 = (rb + g < L), in1 = (rb + g + 8u < L);
            hh_st2p_blk(z_blk[p], g, (ni << 2u) + t,
                        in0 ? -acc[0] : 0.0f, in0 ? -acc[1] : 0.0f,
                        in1 ? -acc[2] : 0.0f, in1 ? -acc[3] : 0.0f);
        }
    }
    __syncthreads();
    if (warp < 4u) {
        u32 p = warp >> 1u, ni = warp & 1u, rb = (p == 0u) ? 16u : 48u;
        u32 dk = (p == 0u) ? 0u : 5u, ob = (p == 0u) ? 1u : 8u;
        if (rb < L) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            hh_mma_blk_3t(acc, a_z + (p << 10u), a_t + (dk << 10u), ni, lane);
            if (!(fabsf(acc[0]) <= 16.0f && fabsf(acc[1]) <= 16.0f &&
                  fabsf(acc[2]) <= 16.0f && fabsf(acc[3]) <= 16.0f)) bad = true;
            bool in0 = (rb + g < L), in1 = (rb + g + 8u < L);
            hh_st2p_blk(t_blk[ob], g, (ni << 2u) + t,
                        in0 ? acc[0] : 0.0f, in0 ? acc[1] : 0.0f,
                        in1 ? acc[2] : 0.0f, in1 ? acc[3] : 0.0f);
        }
    }
    __syncthreads();
    if (L <= 32u) return bad;

    // B=32 merge for blocks (2,0), (2,1), (3,0), (3,1).
    if (warp < 8u) {
        u32 mi = warp >> 2u, nb = (warp >> 1u) & 1u, ni = warp & 1u;
        u32 m = 2u + mi, mb = m << 4u, z_idx = (mi << 1u) | nb;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (mb < L) {
            for (u32 ks = 2u; ks <= m; ks++) {
                u32 ai = hh_blk_idx(m, ks), bi = hh_blk_idx(ks, nb);
                hh_mma_blk_3t(acc, a_t + (ai << 10u), a_t + (bi << 10u), ni, lane);
            }
        }
        bool in0 = (mb + g < L), in1 = (mb + g + 8u < L);
        hh_st2p_blk(z_blk[z_idx], g, (ni << 2u) + t,
                    in0 ? -acc[0] : 0.0f, in0 ? -acc[1] : 0.0f,
                    in1 ? -acc[2] : 0.0f, in1 ? -acc[3] : 0.0f);
    }
    __syncthreads();
    if (warp < 8u) {
        u32 mi = warp >> 2u, nb = (warp >> 1u) & 1u, ni = warp & 1u;
        u32 m = 2u + mi, mb = m << 4u;
        if (mb < L) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (u32 ks = nb; ks < 2u; ks++) {
                u32 az = (mi << 1u) | ks, bt = hh_blk_idx(ks, nb);
                hh_mma_blk_3t(acc, a_z + (az << 10u), a_t + (bt << 10u), ni, lane);
            }
            if (!(fabsf(acc[0]) <= 16.0f && fabsf(acc[1]) <= 16.0f &&
                  fabsf(acc[2]) <= 16.0f && fabsf(acc[3]) <= 16.0f)) bad = true;
            bool in0 = (mb + g < L), in1 = (mb + g + 8u < L);
            hh_st2p_blk(t_blk[hh_blk_idx(m, nb)], g, (ni << 2u) + t,
                        in0 ? acc[0] : 0.0f, in0 ? acc[1] : 0.0f,
                        in1 ? acc[2] : 0.0f, in1 ? acc[3] : 0.0f);
        }
    }
    return bad;
}

TESSERA_FN bool hh_pack_s_v16_2p(
    u32 (&dst_hi)[HH_BF_TILE][HH_STRIDE_K], u32 (&dst_lo)[HH_BF_TILE][HH_STRIDE_K],
    const float s_reg[HH_BF_NT][4], u32 warp, u32 g, u32 t) {
    bool bad = false;
#pragma unroll
    for (u32 ni = 0u; ni < HH_BF_NT; ni++) {
#pragma unroll
        for (u32 half = 0u; half < 2u; half++) {
            float a = s_reg[ni][half << 1u], b = s_reg[ni][(half << 1u) + 1u];
            if (!(fabsf(a) <= HH_LIMIT && fabsf(b) <= HH_LIMIT)) bad = true;
            u32 h, l, col = ni * 8u + g, sw = hh_sw64(col, warp * 8u + half * 4u + t);
            hh_pack_hilo2(a, b, h, l);
            dst_hi[col][sw] = hh_transpose(h);
            dst_lo[col][sw] = hh_transpose(l);
        }
    }
    return bad;
}

TESSERA_FN void hh_state_upd_2p_step(
    float s_reg[2][4], u32 k_addr, u32 uhi_addr, u32 ulo_addr) {
    u32 ka[4], uhi[4], ulo[4];
    hh_ldm4_trans(ka, k_addr);
    hh_ldm4_trans(uhi, uhi_addr);
    hh_ldm4_trans(ulo, ulo_addr);
    hh_mma(s_reg[0], ka, uhi); hh_mma(s_reg[1], ka, uhi + 2u);
    hh_mma(s_reg[0], ka, ulo); hh_mma(s_reg[1], ka, ulo + 2u);
}

// Unrolled 2-plane state update S += K^T @ U_dec (shared V16/V32).
template <u32 U_STEP_SHIFT>
TESSERA_FN void hh_state_upd_2p(
    float s_reg[2][4], u32 a_k, u32 u_base_hi, u32 u_base_lo,
    u32 kw, u32 lane, u32 k_steps) {
    u32 ul = ((lane >> 4u) << 3u) | (lane & 7u);
    u32 kc = (kw << 1u) | ((lane >> 3u) & 1u);
    u32 kb = a_k + (ul << 8u) + ((kc ^ (ul & 7u)) << 4u);
    if (k_steps == 4u) {
#pragma unroll
        for (u32 step = 0u; step < 4u; step++) {
            hh_state_upd_2p_step(s_reg, kb + (step << 12u),
                                 u_base_hi + (step << U_STEP_SHIFT),
                                 u_base_lo + (step << U_STEP_SHIFT));
        }
    } else {
#pragma unroll 1
        for (u32 step = 0u; step < k_steps; step++) {
            hh_state_upd_2p_step(s_reg, kb + (step << 12u),
                                 u_base_hi + (step << U_STEP_SHIFT),
                                 u_base_lo + (step << U_STEP_SHIFT));
        }
    }
}

TESSERA_FN bool hh_bf_check_u(
    u32 proj_exp, const float u_acc[4], const float pk_u[4], const float bv[4],
    u32 r0, u32 L, bool v_in0, bool v_in1) {
    bool bad = false;
    if (r0 < L && v_in0) {
        if (hh_u_bad(proj_exp, 0u, u_acc[0], pk_u[0] * 1.02f, bv[0])) bad = true;
        if (v_in1 && hh_u_bad(proj_exp, 1u, u_acc[1], pk_u[1] * 1.02f, bv[1])) bad = true;
    }
    if (r0 + 8u < L && v_in0) {
        if (hh_u_bad(proj_exp, 2u, u_acc[2], pk_u[2] * 1.02f, bv[2])) bad = true;
        if (v_in1 && hh_u_bad(proj_exp, 3u, u_acc[3], pk_u[3] * 1.02f, bv[3])) bad = true;
    }
    return bad;
}

struct HhBfIo {
    const float* q;
    const float* k;
    const float* v;
    const float* decay;
    const float* rate;
    float* out;
    float scale;
    u32 heads, kv_heads, head, kh, width, v_base, hh, io;
};

template <u32 VTILE, u32 OWARPS, u32 U_STEP_SHIFT>
TESSERA_FN void hh_bf_chunk_done(
    bool use_seq, SeqSmem64T<VTILE>& seq_sm, float s_reg[2][4],
    const HhBfIo& p, const u32* row_idx, const float pq_reg[4],
    u32 a_k, u32 u_base_hi, u32 u_base_lo, float exp_g_last,
    u32 qm_s1, u32 cnt, u32 L, bool v_in0, bool v_in1,
    bool prefetch_next, u32& fl, u32 tid, u32 warp, u32 kw, u32 lane, u32 g, u32 t) {
    if (use_seq) {
        if (prefetch_next) { hh_cp_async_wait<0>(); __syncthreads(); }
        fl &= ~2u;
#pragma unroll 1
        for (u32 step = 0u; step < cnt; step++) {
            hh_seq_token<VTILE, 2u>(
                seq_sm, s_reg, p.q, p.k, p.v, p.decay, p.rate, p.out, p.scale,
                p.heads, p.kv_heads, p.width, p.hh, p.head, p.kh, p.v_base,
                row_idx[step], p.io, tid, warp, g, t);
        }
        return;
    }
    if (warp < OWARPS && qm_s1 < cnt) {
        u32 vc = (warp & (OWARPS / 2u - 1u)) * 8u + (t << 1u);
        bool bf_o = (p.io & 32u) != 0u;
#pragma unroll 1
        for (u32 half = 0u; half < 2u; half++) {
            u32 rr = qm_s1 + g + (half << 3u);
            float o0 = (half == 0u) ? pq_reg[0] : pq_reg[2];
            float o1 = (half == 0u) ? pq_reg[1] : pq_reg[3];
            if (rr < cnt && v_in0) {
                u64 o_off = (u64(__ldg(&row_idx[rr])) * u64(p.heads) + u64(p.head)) * u64(p.width)
                    + u64(p.v_base + vc);
                if (v_in1) hh_st2<true>(p.out, o_off, o0 * p.scale, o1 * p.scale, bf_o);
                else hh_st1(p.out, o_off, o0 * p.scale, bf_o);
            }
        }
    }
    hh_scale_s<2u>(s_reg, exp_g_last);
    hh_state_upd_2p<U_STEP_SHIFT>(s_reg, a_k, u_base_hi, u_base_lo, kw, lane, (L + 15u) >> 4u);
    if (prefetch_next) {
        hh_cp_async_wait<0>();
        fl = (fl ^ 1u) | 2u;
    } else {
        fl &= ~2u;
    }
    __syncthreads();
}

TESSERA_FN void hh_bf16_prep_win(
    Bf16PrepWinSmem& sm,
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ decay, const float* __restrict__ rate,
    const u32* __restrict__ scan_buf, Bf16ChunkPrep64* __restrict__ preps,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 store, u32 c_begin) {
    u32 local_c = blockIdx.x, head = blockIdx.y;
    if (head >= heads) return;
    if (gridDim.x <= 65535u && gridDim.y == heads) {
        u32 lin = head * gridDim.x + local_c;
        local_c = lin / heads; head = lin - local_c * heads;
    }
    // Reverse chunk order so chunk 0 stays MRU in L2.
    local_c = (gridDim.x - 1u) - local_c;
    u32 cid = c_begin + local_c;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 io = (store >> 1u) & 63u, hh = store >> 8u;
    bool k_u4 = ((io & 2u) != 0u) && ((reinterpret_cast<u64>(k) & 15ull) == 0ull);
    bool q_u4 = ((io & 1u) != 0u) && ((reinterpret_cast<u64>(q) & 15ull) == 0ull);
    u32 kh = hh_decode_gqa_head(head, heads, kv_heads);

    hh_init_tok_step(sm.tok_step, hh, tid);
    TESSERA_PDL_WAIT();
    if (scan_buf[1] != 0u || cid >= scan_buf[0]) { TESSERA_PDL_GO(); return; }

    const SlimChunkDesc64& desc = hh_scan_descs(scan_buf, seqs)[cid];
    u32 cnt = desc.cnt;
    if (desc.dup_r != 0xFFFFFFFFu || cnt <= 1u) { TESSERA_PDL_GO(); return; }
    u32 L = cnt * hh;

    Bf16ChunkPrep64& prep = preps[u64(local_c) * u64(heads) + u64(head)];
    bool bad = prep_stage_chunk(
        sm, sm.u.qk.buf_k, sm.u.qk.buf_q, desc, q, k, decay, rate, scale,
        heads, kv_heads, head, kh, cnt, hh, L, io, k_u4, q_u4, tid, warp, lane);
    if (__syncthreads_or(bad ? 1 : 0) != 0) {
        if (tid == 0u) prep.bad = 1u;
        TESSERA_PDL_GO();
        return;
    }

    u32 a_k = hh_smem_addr(&sm.u.qk.buf_k[0][0]);
    u32 a_q = hh_smem_addr(&sm.u.qk.buf_q[0][0]);
    {
        float qk[2][4] = {{0.0f}};
        u32 qm = 0u, q_nb = 0u;
        bool has_qk = prep_qk_gemm(qk, qm, q_nb, a_q, a_k, cnt, hh, L, warp, true);
        uint4* cq_z = reinterpret_cast<uint4*>(&sm.cq_hilo[0][0][0]);
        cq_z[tid] = make_uint4(0u, 0u, 0u, 0u);
        if (tid < 128u) cq_z[tid + 256u] = make_uint4(0u, 0u, 0u, 0u);
        hh_build_decay_mat(sm.dmat, sm.g_tok, cnt, tid, 256u);
        __syncthreads();
        if (has_qk) {
            hh_write_cq_blk(sm.cq_hilo, sm.dmat, sm.tok_step, qm, q_nb, cnt, L, g, t, qk, bad);
        }
    }

    float c0[2][4] = {{0.0f}}, c1[2][4] = {{0.0f}};
    u32 mb0 = 0u, nb0 = 0u;
    bool dual = (warp == 2u || warp == 3u);
    prep_kk_gemm(c0, c1, mb0, nb0, a_k, warp);
    __syncthreads();

    // Flush Cq to L2 while writing A blocks.
    uint4* cq_dst = reinterpret_cast<uint4*>(&prep.cq_hilo[0][0][0]);
    const uint4* cq_src = reinterpret_cast<const uint4*>(&sm.cq_hilo[0][0][0]);
    cq_dst[tid] = cq_src[tid];
    if (tid < 128u) cq_dst[tid + 256u] = cq_src[tid + 256u];
    if (dual) {
        hh_write_a_blk(sm.u.inv.l_diag, sm.u.inv.t_blk, sm.dmat, sm.tok_step, sm.beta, mb0, 0u, L, g, t, c0, bad);
        hh_write_a_blk(sm.u.inv.l_diag, sm.u.inv.t_blk, sm.dmat, sm.tok_step, sm.beta, mb0 + 16u, 0u, L, g, t, c1, bad);
    } else {
        hh_write_a_blk(sm.u.inv.l_diag, sm.u.inv.t_blk, sm.dmat, sm.tok_step, sm.beta, mb0, nb0, L, g, t, c0, bad);
    }
    if (__syncthreads_or(bad ? 1 : 0) != 0) {
        if (tid == 0u) prep.bad = 1u;
        TESSERA_PDL_GO();
        return;
    }

    bad = hh_inv64_blk_tc(sm.u.inv.l_diag, sm.u.inv.t_blk, sm.u.inv.z_blk, L, warp, lane, g, t);
    int any_bad = __syncthreads_or(bad ? 1 : 0);

    uint4* t_dst = reinterpret_cast<uint4*>(&prep.t_blk[0][0][0][0]);
    const uint4* t_src = reinterpret_cast<const uint4*>(&sm.u.inv.t_blk[0][0][0][0]);
    t_dst[tid] = t_src[tid];
    t_dst[tid + 256u] = t_src[tid + 256u];
    if (tid < 128u) t_dst[tid + 512u] = t_src[tid + 512u];
    if (tid < 32u) {
        prep.exp_g[tid] = sm.exp_g[tid];
        prep.exp_last[tid] = sm.exp_last[tid];
    }
    if (tid < HH_CHUNK) prep.beta[tid] = sm.beta[tid];
    if (tid == 0u) prep.bad = any_bad ? 1u : 0u;
    TESSERA_PDL_GO();
}

TESSERA_FN bool hh_bf16_is_wy(
    const SlimChunkDesc64* descs, const Bf16ChunkPrep64* preps,
    u32 c, u32 c_begin, u32 c_end, u32 heads, u32 head) {
    if (c == 0xFFFFFFFFu || c >= c_end) return false;
    const SlimChunkDesc64& d = descs[c];
    if (d.dup_r != 0xFFFFFFFFu || d.cnt <= 1u) return false;
    return __ldg(&preps[u64(c - c_begin) * u64(heads) + u64(head)].bad) == 0u;
}

TESSERA_FN void hh_bf16_rec_win(
    Bf16RecWinSmem& sm,
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ decay, const float* __restrict__ rate,
    const u32* __restrict__ slots, const u32* __restrict__ positions,
    const float* state, const u32* __restrict__ scan_buf,
    float* __restrict__ out, float* keep,
    const Bf16ChunkPrep64* __restrict__ preps, Bf16RecCursor* __restrict__ cursors,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store,
    u32 c_begin, u32 c_end, u32 win_flags) {
    u32 pair = blockIdx.y, seq, head;
    hh_divmod_small(pair, heads, seq, head);
    if (seq >= seqs || rows == 0u) return;

    u32 v_base = blockIdx.x * HH_BF_TILE;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 kh = hh_decode_gqa_head(head, heads, kv_heads);

    bool is_first = (win_flags & 2u) != 0u;
    bool is_last = (win_flags & 4u) != 0u;
    TESSERA_PDL_WAIT();
    if (scan_buf[1] != 0u) {
        if (is_first) {
            hh_seq_fallback<HH_BF_TILE, HH_BF_NT>(
                sm.w.seq, q, k, v, decay, rate, slots, positions, state, out, keep,
                scale, heads, kv_heads, width, rows, store, pair, seq, head, kh,
                v_base, tid, warp, g, t);
        }
        TESSERA_PDL_GO();
        return;
    }
    if (c_begin >= scan_buf[0]) { TESSERA_PDL_GO(); return; }

    u64 cta_idx = u64(pair) * u64(gridDim.x) + u64(blockIdx.x);
    const SlimChunkDesc64* descs = hh_scan_descs(scan_buf, seqs);
    u32 cid, prev_row, loaded;
    if (is_first) {
        cid = hh_scan_heads(scan_buf)[seq];
        prev_row = 0xFFFFFFFFu;
        loaded = 0u;
    } else {
        Bf16RecCursor cur = cursors[cta_idx];
        cid = cur.cid; prev_row = cur.prev_row; loaded = cur.loaded;
    }
    if (cid == 0xFFFFFFFFu || cid >= c_end) {
        if (is_first && !is_last && tid == 0u) cursors[cta_idx] = {cid, prev_row, loaded, 0u};
        TESSERA_PDL_GO();
        return;
    }

    u32 hh = store >> 8u;
    const HhBfIo bf_io = {q, k, v, decay, rate, out, scale, heads, kv_heads, head, kh,
                          width, v_base, hh, (store >> 1u) & 63u};
    bool fast_async = ((store & 6u) == 6u)
        && ((reinterpret_cast<u64>(k) & 15ull) == 0ull)
        && ((reinterpret_cast<u64>(q) & 15ull) == 0ull);
    bool v_fast_async = ((store & 8u) != 0u)
        && ((reinterpret_cast<u64>(v) & 15ull) == 0ull)
        && ((width & 7u) == 0u)
        && (v_base + HH_BF_TILE <= width);
    // Balance T@rhs across SMSPs (5 blocks per SMSP).
    u32 wm = (warp >> 1u) ^ (warp >> 2u), wn = warp & 1u;
    u32 r0 = (wm << 4u) + g, vc = (wn << 3u) + (t << 1u);
    u32 qm_s1 = (wm & 1u) << 4u;
    u32 qs_slot = ((wm & 1u) << 1u) | wn;
    bool v_in0 = (v_base + vc < width), v_in1 = (v_base + vc + 1u < width);

    u32 ts_r01 = hh_pack_ts_r01(r0, hh);
    u32 k_step_pack = hh_make_k_step(tid, hh);
    u32 v_pack = 0u;
    if (tid < 128u) {
        u32 vu = tid >> 1u, vc8 = tid & 1u, vtk, vm;
        hh_divmod_small(vu, hh, vtk, vm);
        if (vtk >= HH_MAX_TOKS_CAP) vtk = HH_MAX_TOKS_CAP - 1u;
        v_pack = (vtk << 24u) | (vm << 16u) | (vu << 8u) | vc8;
    }

    float s_reg[HH_BF_NT][4];
    hh_zero_s<HH_BF_NT>(s_reg);
    u64 state_base = u64(pair) * u64(HH_DK) * u64(width) + u64(v_base);
    if (loaded != 0u) {
        hh_load_s<HH_BF_TILE, HH_BF_NT, true>(s_reg, keep, state_base, width, v_base, warp, g, t);
    }
    // Flags: stage (bit 0), k_ready (bit 1), async (bit 5).
    u32 fl = fast_async ? 32u : 0u;

    while (cid != 0xFFFFFFFFu && cid < c_end) {
        const SlimChunkDesc64& desc = descs[cid];
        u32 cnt = desc.cnt, next_cid = desc.next_cid;
        if (desc.dup_r != 0xFFFFFFFFu) {
            hh_dup_chunk<HH_BF_TILE>(out, desc.row_idx, cnt, prev_row, heads, head, width,
                                     v_base, (store & 64u) != 0u, tid);
            fl &= ~2u;
            cid = next_cid;
            continue;
        }
        if (cnt == 0u) { cid = 0xFFFFFFFFu; break; }

        if (loaded == 0u) {
            if (desc.action == 1u) {
                hh_load_s<HH_BF_TILE, HH_BF_NT>(s_reg, state, state_base, width, v_base, warp, g, t);
            }
            loaded = 1u;
        }
        if (desc.action == 2u) hh_zero_s<HH_BF_NT>(s_reg);
        prev_row = desc.row_idx[cnt - 1u];

        const Bf16ChunkPrep64& prep = preps[u64(cid - c_begin) * u64(heads) + u64(head)];
        u32 L = cnt * hh;
        bool use_seq = (cnt <= 1u) || (__ldg(&prep.bad) != 0u);

        float pq_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float rhs[4] = {0.0f, 0.0f, 0.0f, 0.0f}, bv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        bool prefetch_next = false;
        u32 proj_exp = 0u;
        u32 stage = fl & 1u;

        // Phase 1: Stage Q/K/V/S (2-plane), balanced split-K K@S + Q@S, rhs.
        if (!use_seq) {
            bool do_async = (fl & 32u) != 0u;
            u32* buf_v = &sm.buf_k[stage ^ 1u][8u][0];
            if (v_fast_async && tid < 128u) {
                u32 vu = (v_pack >> 8u) & 255u, vc8 = v_pack & 1u;
                if (vu < L) {
                    u32 vtk = v_pack >> 24u, vm = (v_pack >> 16u) & 255u;
                    u64 idx4 = (((u64(__ldg(&desc.row_idx[vtk])) * u64(heads) + u64(head))
                                 * u64(hh) + u64(vm)) * u64(width) + u64(v_base)) >> 3u;
                    hh_cp_async_16(buf_v + (vu << 3u) + (vc8 << 2u),
                                   reinterpret_cast<const uint4*>(v) + idx4 + u64(vc8), true);
                } else {
                    hh_cp_async_16(buf_v + (vu << 3u) + (vc8 << 2u), nullptr, false);
                }
            }
            if (do_async) {
                if ((fl & 2u) == 0u) {
                    rec_issue_k_async(sm.buf_k[stage], desc.row_idx, k_step_pack,
                                      k, kv_heads, kh, hh, L, tid);
                }
                rec_issue_q_async(sm.w.p1.buf_q, desc.row_idx, q, kv_heads, kh, cnt, tid);
            } else {
                if (v_fast_async) hh_cp_async_commit();
                if ((fl & 2u) == 0u) {
                    rec_load_k_sync(sm.buf_k[stage], desc.row_idx, k, kv_heads, kh,
                                    hh, L, (store & 4u) != 0u, tid);
                }
                rec_load_q_sync(sm.w.p1.buf_q, desc.row_idx, q, kv_heads, kh,
                                cnt, (store & 2u) != 0u, tid);
            }
            bool bad = hh_pack_s_v16_2p(sm.w.p1.buf_s[0], sm.w.p1.buf_s[1], s_reg, warp, g, t);
            if (do_async || v_fast_async) hh_cp_async_wait<0>();
            __syncthreads();

            float2 v0 = make_float2(0.0f, 0.0f), v1 = make_float2(0.0f, 0.0f);
            if (v_fast_async) {
                u32 p0 = buf_v[(r0 << 3u) + (vc >> 1u)];
                u32 p1 = buf_v[((r0 + 8u) << 3u) + (vc >> 1u)];
                v0 = make_float2(__uint_as_float(p0 << 16u), __uint_as_float(p0 & 0xFFFF0000u));
                v1 = make_float2(__uint_as_float(p1 << 16u), __uint_as_float(p1 & 0xFFFF0000u));
            } else {
                hh_load_v_pair<true>(
                    v0, v1, desc.row_idx, v, heads, head, width, v_base,
                    hh, L, r0, vc, ts_r01, (store & 8u) != 0u);
            }

            float pk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            hh_gemm_kq_s<true, 4u>(
                pk, pq_reg,
                hh_smem_addr(&sm.buf_k[stage][0][0]),
                hh_smem_addr(&sm.w.p1.buf_q[0][0]),
                hh_smem_addr(&sm.w.p1.buf_s[0][0][0]),
                hh_smem_addr(&sm.w.p1.buf_s[1][0][0]),
                wm << 4u, qm_s1, wn << 3u, warp, lane);

            // Park upper split-K Q@S partials in free buf_k[stage^1].
            float (*qs_part)[4][32] = reinterpret_cast<float (*)[4][32]>(&sm.buf_k[stage ^ 1u][0][0]);
            if (warp >= 4u) {
                qs_part[qs_slot][0][lane] = pq_reg[0];
                qs_part[qs_slot][1][lane] = pq_reg[1];
                qs_part[qs_slot][2][lane] = pq_reg[2];
                qs_part[qs_slot][3][lane] = pq_reg[3];
            }

            bad |= hh_rhs_compute<true>(
                rhs, bv, proj_exp, pk, v0, v1, prep.beta, prep.exp_g,
                r0, ts_r01, L, v_in0, v_in1);
            if (__syncthreads_or(bad ? 1 : 0) != 0) use_seq = true;
        }

        // Phase 2 and 3: BF16 MMA T@rhs and Cq@U.
        if (!use_seq) {
            float (*qs_part)[4][32] = reinterpret_cast<float (*)[4][32]>(&sm.buf_k[stage ^ 1u][0][0]);
            if (warp < 4u) {
                u32 qr0 = qm_s1 + g, qr1 = qr0 + 8u;
                float e0 = __ldg(&prep.exp_g[qr0]), e1 = __ldg(&prep.exp_g[qr1]);
                pq_reg[0] = (pq_reg[0] + qs_part[qs_slot][0][lane]) * e0;
                pq_reg[1] = (pq_reg[1] + qs_part[qs_slot][1][lane]) * e0;
                pq_reg[2] = (pq_reg[2] + qs_part[qs_slot][2][lane]) * e1;
                pq_reg[3] = (pq_reg[3] + qs_part[qs_slot][3][lane]) * e1;
            }
            const uint4* t_src = reinterpret_cast<const uint4*>(&prep.t_blk[0][0][0][0]);
            uint4* t_dst = reinterpret_cast<uint4*>(&sm.w.p2.t_blk[0][0][0][0]);
            hh_cp_async_16(t_dst + tid, t_src + tid, true);
            hh_cp_async_16(t_dst + tid + 256u, t_src + tid + 256u, true);
            if (tid < 128u) hh_cp_async_16(t_dst + tid + 512u, t_src + tid + 512u, true);
            hh_cp_async_commit();
            hh_st2p_v16(sm.w.p2.rhs_hilo, r0, vc >> 1u, rhs[0], rhs[1], rhs[2], rhs[3]);
            hh_cp_async_wait<0>();
            __syncthreads();

            prefetch_next = ((fl & 32u) != 0u)
                && hh_bf16_is_wy(descs, preps, next_cid, c_begin, c_end, heads, head);
            if (prefetch_next) {
                const SlimChunkDesc64& nd = descs[next_cid];
                rec_issue_k_async(sm.buf_k[stage ^ 1u], nd.row_idx, k_step_pack,
                                  k, kv_heads, kh, hh, nd.cnt * hh, tid);
            }

            float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float pk_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if ((wm << 4u) < L) {
                u32 a_t = hh_smem_addr(&sm.w.p2.t_blk[0][0][0][0]);
                u32 a_rhi = hh_smem_addr(&sm.w.p2.rhs_hilo[0][0][0]);
                u32 a_rlo = hh_smem_addr(&sm.w.p2.rhs_hilo[1][0][0]);
                u32 lr = lane & 15u, sw = (lr >> 2u) & 1u;
                u32 a_off = (lr << 5u) | (((lane >> 4u) ^ sw) << 4u);
                u32 b_col = (wn ^ sw) << 4u;
                for (u32 ks = 0u; ks <= wm; ks++) {
                    u32 tb = a_t + (hh_blk_idx(wm, ks) << 10u);
                    u32 b_off = (((ks << 4u) + lr) << 5u) | b_col;
                    hh_mma_3t_core<true>(u_acc, pk_u, tb, tb + 512u, a_rhi, a_rlo, a_off, b_off);
                }
            }

            bool bad_u = hh_bf_check_u(proj_exp, u_acc, pk_u, bv, r0, L, v_in0, v_in1);
            if (__syncthreads_or(bad_u ? 1 : 0) != 0) use_seq = true;

            if (!use_seq) {
                // Stagger cq_hilo loads across the two U packs.
                const uint4* csrc = reinterpret_cast<const uint4*>(&prep.cq_hilo[0][0][0]);
                uint4* cdst = reinterpret_cast<uint4*>(&sm.w.p3.cq_hilo[0][0][0]);
                uint4 cq0 = __ldg(csrc + tid);
                float u00 = (r0 < L) ? u_acc[0] : 0.0f, u01 = (r0 < L) ? u_acc[1] : 0.0f;
                float u10 = (r0 + 8u < L) ? u_acc[2] : 0.0f, u11 = (r0 + 8u < L) ? u_acc[3] : 0.0f;
                u32 tk0 = (ts_r01 >> 8u) & 255u, tk1 = (ts_r01 >> 24u) & 255u;
                float ee0 = (r0 < L) ? __ldg(&prep.exp_last[tk0]) : 0.0f;
                float ee1 = (r0 + 8u < L) ? __ldg(&prep.exp_last[tk1]) : 0.0f;
                hh_st2p_v16(sm.w.p3.u_dec_hilo, r0, vc >> 1u, u00 * ee0, u01 * ee0, u10 * ee1, u11 * ee1);
                cdst[tid] = cq0;
                uint4 cq1 = (tid < 128u) ? __ldg(csrc + tid + 256u) : make_uint4(0u, 0u, 0u, 0u);
                hh_st2p_v16(sm.w.p3.u_hilo, r0, vc >> 1u, u00, u01, u10, u11);
                if (tid < 128u) cdst[tid + 256u] = cq1;
                __syncthreads();

                bool bad_o = false;
                if (warp < 4u && qm_s1 < cnt) {
                    float co[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float pk_o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    u32 ar_q = (qm_s1 == 16u) ? (16u + (lane & 7u)) : (lane & 15u);
                    u32 a_chi = hh_smem_addr(&sm.w.p3.cq_hilo[0][0][0]) + (ar_q << 7u);
                    u32 a_clo = hh_smem_addr(&sm.w.p3.cq_hilo[1][0][0]) + (ar_q << 7u);
                    u32 a_uhi = hh_smem_addr(&sm.w.p3.u_hilo[0][0][0]);
                    u32 a_ulo = hh_smem_addr(&sm.w.p3.u_hilo[1][0][0]);
                    u32 a_c0 = lane >> 4u, a_sw = ar_q & 7u;
                    u32 lr = lane & 15u, b_col = (wn ^ ((lr >> 2u) & 1u)) << 4u;
                    for (u32 ks = 0u; ks < 4u; ks++) {
                        if ((ks << 4u) < L && (qm_s1 > 0u || (ks << 4u) < 16u * hh)) {
                            u32 a_off = (((ks << 1u) | a_c0) ^ a_sw) << 4u;
                            u32 b_off = (((ks << 4u) + lr) << 5u) | b_col;
                            hh_mma_3t_core<true>(co, pk_o, a_chi, a_clo, a_uhi, a_ulo, a_off, b_off);
                        }
                    }
                    float pq0 = pq_reg[0], pq1 = pq_reg[1], pq2 = pq_reg[2], pq3 = pq_reg[3];
                    pq_reg[0] += co[0]; pq_reg[1] += co[1];
                    pq_reg[2] += co[2]; pq_reg[3] += co[3];
                    pk_o[0] *= 1.02f; pk_o[1] *= 1.02f; pk_o[2] *= 1.02f; pk_o[3] *= 1.02f;
                    bad_o = hh_check_cq_bad(pq_reg, pk_o, pq0, pq1, pq2, pq3, wm, g, cnt, v_in0, v_in1);
                }
                if (__syncthreads_or(bad_o ? 1 : 0) != 0) use_seq = true;
            }
        }

        {
            u32 ul15 = lane & 15u;
            u32 u_off = (ul15 << 5u) + (((lane >> 4u) ^ ((ul15 >> 2u) & 1u)) << 4u);
            float eg_last = use_seq ? 0.0f : __ldg(&prep.exp_g[cnt - 1u]);
            hh_bf_chunk_done<HH_BF_TILE, 4u, 9u>(
                use_seq, sm.w.seq, s_reg, bf_io, desc.row_idx, pq_reg,
                hh_smem_addr(&sm.buf_k[stage][0][0]),
                hh_smem_addr(&sm.w.p3.u_dec_hilo[0][0][0]) + u_off,
                hh_smem_addr(&sm.w.p3.u_dec_hilo[1][0][0]) + u_off,
                eg_last, qm_s1, cnt, L, v_in0, v_in1, prefetch_next, fl,
                tid, warp, warp, lane, g, t);
        }
        cid = next_cid;
    }

    TESSERA_PDL_GO();
    if (!is_last && tid == 0u) cursors[cta_idx] = {cid, prev_row, loaded, 0u};
    if (loaded != 0u) {
        if (!is_last) {
            hh_store_s<HH_BF_TILE, HH_BF_NT, true>(s_reg, keep, state_base, width, v_base, warp, g, t);
        } else if ((store & 1u) != 0u) {
            hh_store_s<HH_BF_TILE, HH_BF_NT, false>(s_reg, keep, state_base, width, v_base, warp, g, t);
        }
    }
}

}  // namespace

// L2-windowed chunk-parallel prep and BF16 MMA V16 recurrence.
extern "C" __global__ __launch_bounds__(CDH_WY_THREADS, CDH_WY_GROUPS) void cuda_delta_hh_wy_bf16_v16(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ decay, const float* __restrict__ rate,
    const u32* __restrict__ slots, const u32* __restrict__ positions,
    const float* state, const u32* __restrict__ scan_buf,
    float* __restrict__ out, float* keep, float* __restrict__ scratch,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store,
    u32 c_begin, u32 c_end, u32 win_flags) {
    __shared__ Bf16WinSmem64 sm;
    Bf16ChunkPrep64* preps = reinterpret_cast<Bf16ChunkPrep64*>(scratch);
    if ((win_flags & 1u) == 0u) {
        hh_bf16_prep_win(sm.prep, q, k, decay, rate, scan_buf, preps,
                         scale, seqs, heads, kv_heads, store, c_begin);
        return;
    }
    u32 win_chunks = win_flags >> 3u;
    Bf16RecCursor* cursors = reinterpret_cast<Bf16RecCursor*>(preps + u64(win_chunks) * u64(heads));
    hh_bf16_rec_win(sm.rec, q, k, v, decay, rate, slots, positions, state, scan_buf,
                    out, keep, preps, cursors, scale, seqs, heads, kv_heads, width, rows, store,
                    c_begin, c_end, win_flags);
}

#endif
