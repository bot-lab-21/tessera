// Fused 32-column single-pass Householder WY prefill kernel.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

namespace {

constexpr u32 HH_V32_TILE = 32u;
constexpr u32 HH_V32_NT = 2u;
constexpr u32 HH_V32_THREADS = 512u;

struct alignas(128) FusedSmem64V32 {
    u32 buf_k[2][HH_CHUNK][HH_STRIDE_K];
    u32 row_idx[HH_MAX_TOKS_CAP];
    u32 tok_step[HH_CHUNK];
    double g_tok[32];
    float exp_g[32];
    float exp_last[32];
    float beta[HH_CHUNK];
    u32 pad_meta[8];
    union {
        struct {
            u32 buf_q[HH_MAX_TOKS_CAP][HH_STRIDE_K];
            union {
                struct {
                    u32 buf_s[3][HH_V32_TILE][HH_STRIDE_K];
                    float qs_part[8][32][4];
                } p1;
                struct {
                    float rhs[HH_CHUNK][HH_V32_TILE];
                    float T_mat[HH_CHUNK][HH_CHUNK];
                    float decay_mat[HH_MAX_TOKS_CAP][32];
                } prep;
            } sub;
        } s1;
        struct {
            float cq[HH_MAX_TOKS_CAP][HH_CHUNK];
            union {
                struct {
                    float rhs[HH_CHUNK][HH_V32_TILE];
                    float T_mat[HH_CHUNK][HH_CHUNK];
                } p2;
                struct {
                    u32 u_hilo[3][HH_V32_TILE][HH_STRIDE_U64];
                    float u_f32[HH_CHUNK][HH_V32_TILE];
                    union {
                        float u_peak[HH_CHUNK][HH_V32_TILE];
                        struct {
                            float cq_o[HH_MAX_TOKS_CAP][HH_V32_TILE];
                            float cq_p[HH_MAX_TOKS_CAP][HH_V32_TILE];
                        } o;
                    } tmp;
                } p34;
            } sub;
        } s234;
        SeqSmem64T<HH_V32_TILE> seq;
    } w;
};
static_assert(sizeof(FusedSmem64V32) == 68736u, "FusedSmem64V32 size");

TESSERA_FN void hh_write_cq_v32(
    float (&cq)[HH_MAX_TOKS_CAP][HH_CHUNK], const float (&dmat)[HH_MAX_TOKS_CAP][32],
    const u32 (&tok_step)[HH_CHUNK], u32 qm, u32 nb, u32 cnt, u32 L, u32 g, u32 t,
    const float qk[2][4], bool& bad) {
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
              fabsf(p10) <= 16.0f && fabsf(p11) <= 16.0f)) {
            bad = true;
        }
        if (r0 < cnt) { cq[r0][c0] = p00; cq[r0][c1] = p01; }
        if (r1 < cnt) { cq[r1][c0] = p10; cq[r1][c1] = p11; }
    }
}

TESSERA_FN bool hh_invert_check_512(
    float (&L)[HH_CHUNK][HH_CHUNK], u32 cnt, u32 tid, u32 warp, u32 lane) {
    hh_invert_64x64<true>(L, cnt, tid, warp, lane);
    bool bad = false;
#pragma unroll 1
    for (u32 idx = tid; idx < cnt * HH_CHUNK; idx += HH_V32_THREADS) {
        u32 r = idx >> 6u, c = idx & 63u;
        if (c <= r && !(fabsf(L[r][hh_sw64_f(r, c)]) <= 16.0f)) bad = true;
    }
    return bad;
}

TESSERA_FN void hh_v32_prep_gemm(
    float c0[2][4], float c1[2][4], u32& p_mb, u32& p_nb,
    bool& p_is_q, bool& p_dual, bool& p_run,
    u32 a_k, u32 a_q, u32 cnt, u32 hh, u32 L, u32 warp) {
    p_mb = 0u; p_nb = 0u; p_is_q = (warp >= 10u); p_dual = false; p_run = false;
    if (!p_is_q) {
        p_mb = ((0xFFA94u >> (warp << 1u)) & 3u) << 4u;
        p_nb = ((0xE4910u >> (warp << 1u)) & 3u) << 4u;
        p_run = (p_mb < L);
        if (p_run) hh_gemm_ab_k128<false, false>(c0, c1, a_k, 0u, a_k, p_mb, 0u, p_nb);
        return;
    }
    if (warp == 10u) {
        p_run = true;
    } else if (warp == 11u) {
        p_nb = 16u;
        p_run = (16u < L && 16u < 16u * hh);
        p_dual = (cnt > 16u && 16u < L);
    } else if (warp == 12u) {
        p_nb = 32u;
        p_run = (32u < L && 32u < 16u * hh);
    } else if (warp == 13u) {
        if (cnt > 16u) { p_mb = 16u; p_run = true; }
        else { p_nb = 48u; p_run = (48u < L && 48u < 16u * hh); }
    } else if (warp == 14u) {
        p_mb = 16u; p_nb = 32u; p_run = (cnt > 16u && 32u < L);
    } else {
        p_mb = 16u; p_nb = 48u; p_run = (cnt > 16u && 48u < L);
    }
    if (p_dual) hh_gemm_ab_k128<true, true>(c0, c1, a_q, a_q, a_k, 0u, 16u, 16u);
    else if (p_run) hh_gemm_ab_k128<false, true>(c0, c1, a_q, 0u, a_k, p_mb, 0u, p_nb);
}

TESSERA_FN void hh_v32_init_s(
    float s_reg[HH_V32_NT][4], const SlimChunkDesc64& first, const float* state,
    u32 pair, u32 width, u32 v_base, u32 kw, u32 vw, u32 g, u32 t) {
    hh_zero_s<HH_V32_NT>(s_reg);
    if (first.dup_r == 0xFFFFFFFFu && first.cnt > 0u && first.action == 1u) {
        u32 vb = v_base + (vw << 4u);
        u64 sb = u64(pair) * u64(HH_DK) * u64(width) + u64(vb);
        hh_load_s<HH_V32_TILE, HH_V32_NT>(s_reg, state, sb, width, vb, kw, g, t);
    }
}

TESSERA_FN void hh_v32_save_s(
    const float s_reg[HH_V32_NT][4], float* keep, u32 fl, u32 store,
    u32 pair, u32 width, u32 v_base, u32 kw, u32 vw, u32 g, u32 t) {
    TESSERA_PDL_GO();
    if ((fl & 16u) != 0u && (store & 1u) != 0u) {
        u32 vb = v_base + (vw << 4u);
        u64 sb = u64(pair) * u64(HH_DK) * u64(width) + u64(vb);
        hh_store_s<HH_V32_TILE, HH_V32_NT>(s_reg, keep, sb, width, vb, kw, g, t);
    }
}

// Handle dup/empty/reset at chunk start: 0=compute, 1=dup, -1=stop.
TESSERA_FN int hh_v32_begin_chunk(
    const SlimChunkDesc64& desc, float s_reg[HH_V32_NT][4], float* out,
    u32& prev_row, u32& fl, u32 heads, u32 head, u32 width, u32 v_base,
    bool bf_o, u32 tid) {
    if (desc.dup_r != 0xFFFFFFFFu) {
        hh_dup_chunk<HH_V32_TILE>(out, desc.row_idx, desc.cnt, prev_row, heads, head, width,
                                  v_base, bf_o, tid);
        fl &= ~2u;
        return 1;
    }
    if (desc.cnt == 0u) return -1;
    fl |= 16u;
    prev_row = desc.row_idx[desc.cnt - 1u];
    if (desc.action == 2u) hh_zero_s<HH_V32_NT>(s_reg);
    return 0;
}

TESSERA_FN u32 hh_v32_enter(
    SeqSmem64T<HH_V32_TILE>& seq_sm, const SlimChunkDesc64*& descs,
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, const u32* scan_buf,
    float* out, float* keep, float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows,
    u32 store, u32 pair, u32 seq, u32 head, u32 kh, u32 v_base) {
    TESSERA_PDL_WAIT();
    if (scan_buf[1] != 0u) {
        u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
        hh_seq_fallback<HH_V32_TILE, HH_V32_NT>(
            seq_sm, q, k, v, decay, rate, slots, positions, state, out, keep,
            scale, heads, kv_heads, width, rows, store, pair, seq, head, kh,
            v_base, tid, warp, lane >> 2u, lane & 3u);
        return 0xFFFFFFFFu;
    }
    descs = hh_scan_descs(scan_buf, seqs);
    return hh_scan_heads(scan_buf)[seq];
}

}  // namespace

// Fused 32-column single-pass Householder WY recurrence.
extern "C" __global__ __launch_bounds__(HH_V32_THREADS, CDH_WY_GROUPS) void cuda_delta_hh_wy_fused_v32(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ decay, const float* __restrict__ rate,
    const u32* __restrict__ slots, const u32* __restrict__ positions,
    const float* state, const u32* __restrict__ scan_buf,
    float* __restrict__ out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store) {
    u32 pair = blockIdx.y;
    u32 seq, head;
    hh_divmod_small(pair, heads, seq, head);
    if (seq >= seqs || rows == 0u) return;

    u32 v_base = blockIdx.x * HH_V32_TILE;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 kw = warp & 7u, vw = warp >> 3u;
    u32 kh, gqa_grp, tmp;
    hh_divmod_small(heads, kv_heads, gqa_grp, tmp);
    hh_divmod_small(head, gqa_grp, kh, tmp);

    extern __shared__ __align__(128) u8 sm_raw[];
    FusedSmem64V32& sm = *reinterpret_cast<FusedSmem64V32*>(sm_raw);

    const SlimChunkDesc64* descs = nullptr;
    u32 cid = hh_v32_enter(
        sm.w.seq, descs, q, k, v, decay, rate, slots, positions, state, scan_buf, out, keep,
        scale, seqs, heads, kv_heads, width, rows, store, pair, seq, head, kh, v_base);
    if (cid == 0xFFFFFFFFu) return;

    u32 io = (store >> 1u) & 63u, hh = store >> 8u;
    bool bf_q = (io & 1u) != 0u, bf_k = (io & 2u) != 0u;
    bool bf_v = (io & 4u) != 0u, bf_d = (io & 8u) != 0u, bf_b = (io & 16u) != 0u;
    bool k_u4 = bf_k && ((reinterpret_cast<u64>(k) & 15ull) == 0ull);
    bool q_u4 = bf_q && ((reinterpret_cast<u64>(q) & 15ull) == 0ull);
    bool scale_bad = !(fabsf(scale) <= 64.0f);

    if (tid < HH_CHUNK) {
        u32 tk, m;
        hh_divmod_small(tid, hh, tk, m);
        if (tk >= HH_MAX_TOKS_CAP) tk = HH_MAX_TOKS_CAP - 1u;
        sm.tok_step[tid] = (tk << 8u) | m;
    }

    u32 wm = warp >> 2u, wn = warp & 3u;
    u32 r0 = (wm << 4u) + g, vc = (wn << 3u) + (t << 1u);
    u32 ts_r01;
    {
        u32 tk0, m0, tk1, m1;
        hh_divmod_small(r0, hh, tk0, m0);
        hh_divmod_small(r0 + 8u, hh, tk1, m1);
        if (tk0 >= HH_MAX_TOKS_CAP) tk0 = HH_MAX_TOKS_CAP - 1u;
        if (tk1 >= HH_MAX_TOKS_CAP) tk1 = HH_MAX_TOKS_CAP - 1u;
        ts_r01 = (tk0 << 8u) | m0 | (tk1 << 24u) | (m1 << 16u);
    }
    u32 k_step_pack = hh_make_k_step(tid & 255u, hh);

    float s_reg[HH_V32_NT][4];
    u32 prev_row = 0xFFFFFFFFu, fl = 0u;
    hh_v32_init_s(s_reg, descs[cid], state, pair, width, v_base, kw, vw, g, t);

    while (cid != 0xFFFFFFFFu) {
        const SlimChunkDesc64& desc = descs[cid];
        u32 cnt = desc.cnt, next_cid = desc.next_cid;
        int st = hh_v32_begin_chunk(
            desc, s_reg, out, prev_row, fl, heads, head, width, v_base, (io & 32u) != 0u, tid);
        if (st > 0) { cid = next_cid; continue; }
        if (st < 0) break;

        u32 L = cnt * hh;
        bool use_seq = (cnt <= 1u) || scale_bad;
        bool prefetch_next = false;

        float pq_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float rhs00 = 0.0f, rhs01 = 0.0f, rhs10 = 0.0f, rhs11 = 0.0f;
        float bv00 = 0.0f, bv01 = 0.0f, bv10 = 0.0f, bv11 = 0.0f;
        u32 proj_exp = 0u;

        if (!use_seq) {
            u32 stage = fl & 1u;
            if (tid < cnt) sm.row_idx[tid] = desc.row_idx[tid];
            __syncthreads();

            if (tid < 256u) {
                if ((fl & 2u) == 0u && k_u4) {
                    rec_issue_k_async(sm.buf_k[stage], desc.row_idx, k_step_pack,
                                      k, kv_heads, kh, hh, L, tid);
                }
                if (q_u4) {
                    rec_issue_q_async(sm.w.s1.buf_q, desc.row_idx, q, kv_heads, kh, cnt, tid);
                }
            }
            bool bad = prep_scan_decay_rate(
                sm, decay, rate, heads, head, cnt, hh, L, bf_d, bf_b, warp, lane);
            if ((!k_u4 && (fl & 2u) == 0u) || !q_u4) {
                bad |= hh_load_qk_sync(
                    sm.buf_k[stage], sm.w.s1.buf_q, sm.row_idx, sm.tok_step,
                    q, k, kv_heads, kh, cnt, hh, L, bf_q, bf_k,
                    !k_u4 && (fl & 2u) == 0u, !q_u4, tid);
            }
            // Pack S into 3 BF16 planes while async copies land.
            {
                u32 v_off = vw << 4u;
#pragma unroll
                for (u32 ni = 0u; ni < HH_V32_NT; ni++) {
#pragma unroll
                    for (u32 half = 0u; half < 2u; half++) {
                        float a = s_reg[ni][half << 1u];
                        float b = s_reg[ni][(half << 1u) + 1u];
                        if (!(fabsf(a) <= HH_LIMIT && fabsf(b) <= HH_LIMIT)) bad = true;
                        hh_store_planes(
                            sm.w.s1.sub.p1.buf_s[0], sm.w.s1.sub.p1.buf_s[1],
                            sm.w.s1.sub.p1.buf_s[2],
                            v_off + ni * 8u + g, kw * 8u + half * 4u + t, a, b);
                    }
                }
            }
            if (k_u4 || q_u4) hh_cp_async_wait<0>();
            __syncthreads();
            if (k_u4 || q_u4) {
                bad |= hh_check_qk_async(sm.buf_k[stage], sm.w.s1.buf_q, cnt, L, k_u4, q_u4, tid);
            }
            if (__syncthreads_or(bad ? 1 : 0) != 0) use_seq = true;
        }

        if (!use_seq) {
            u32 stage = fl & 1u;
            float2 v0 = make_float2(0.0f, 0.0f), v1 = make_float2(0.0f, 0.0f);
            bool v_in0 = (v_base + vc < width), v_in1 = (v_base + vc + 1u < width);
            hh_load_v_pair<false>(
                v0, v1, sm.row_idx, v, heads, head, width, v_base, hh, L, r0, vc, ts_r01, bf_v);

            float pk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            u32 a_k = hh_smem_addr(&sm.buf_k[stage][0][0]);
            u32 a_q = hh_smem_addr(&sm.w.s1.buf_q[0][0]);
            u32 qm_s1 = ((warp & 7u) >> 2u) << 4u;
            hh_gemm_kq_s<2>(
                pk, pq_reg, a_k, a_q,
                hh_smem_addr(&sm.w.s1.sub.p1.buf_s[0][0][0]),
                hh_smem_addr(&sm.w.s1.sub.p1.buf_s[1][0][0]),
                hh_smem_addr(&sm.w.s1.sub.p1.buf_s[2][0][0]),
                wm << 4u, qm_s1, wn << 3u, warp, lane);
            if (warp >= 8u) {
                sm.w.s1.sub.p1.qs_part[warp - 8u][lane][0] = pq_reg[0];
                sm.w.s1.sub.p1.qs_part[warp - 8u][lane][1] = pq_reg[1];
                sm.w.s1.sub.p1.qs_part[warp - 8u][lane][2] = pq_reg[2];
                sm.w.s1.sub.p1.qs_part[warp - 8u][lane][3] = pq_reg[3];
            }

            float rhs_v[4], bv_v[4];
            bool bad = hh_rhs_compute<false>(
                rhs_v, bv_v, proj_exp, pk, v0, v1, sm.beta, sm.exp_g,
                r0, ts_r01, L, v_in0, v_in1);
            rhs00 = rhs_v[0]; rhs01 = rhs_v[1]; rhs10 = rhs_v[2]; rhs11 = rhs_v[3];
            bv00 = bv_v[0]; bv01 = bv_v[1]; bv10 = bv_v[2]; bv11 = bv_v[3];
            if (__syncthreads_or(bad ? 1 : 0) != 0) use_seq = true;
            if (!use_seq) {
                if (warp < 8u) {
                    u32 qr0 = qm_s1 + g, qr1 = qr0 + 8u;
                    float e0 = sm.exp_g[qr0], e1 = sm.exp_g[qr1];
                    pq_reg[0] = (pq_reg[0] + sm.w.s1.sub.p1.qs_part[warp][lane][0]) * e0;
                    pq_reg[1] = (pq_reg[1] + sm.w.s1.sub.p1.qs_part[warp][lane][1]) * e0;
                    pq_reg[2] = (pq_reg[2] + sm.w.s1.sub.p1.qs_part[warp][lane][2]) * e1;
                    pq_reg[3] = (pq_reg[3] + sm.w.s1.sub.p1.qs_part[warp][lane][3]) * e1;
                }
                // Fused prep GEMMs: 10 K@K^T + <=7 Q@K^T across 16 warps.
                float c0[2][4] = {{0.0f}}, c1[2][4] = {{0.0f}};
                u32 p_mb, p_nb;
                bool p_is_q, p_dual, p_run;
                hh_v32_prep_gemm(c0, c1, p_mb, p_nb, p_is_q, p_dual, p_run,
                                 a_k, a_q, cnt, hh, L, warp);
                __syncthreads();
                // buf_s, qs_part, and buf_q are now dead.
                *reinterpret_cast<float2*>(&sm.w.s1.sub.prep.rhs[r0][vc]) = make_float2(rhs00, rhs01);
                *reinterpret_cast<float2*>(&sm.w.s1.sub.prep.rhs[r0 + 8u][vc]) = make_float2(rhs10, rhs11);
                hh_build_decay_mat(sm.w.s1.sub.prep.decay_mat, sm.g_tok, cnt, tid, HH_V32_THREADS);
                __syncthreads();

                bool bad_prep = false;
                if (!p_is_q) {
                    prep_write_l_block(sm.w.s1.sub.prep.T_mat, sm.w.s1.sub.prep.decay_mat,
                                       sm.tok_step, sm.beta, p_mb, p_nb, L, g, t, c0, bad_prep);
                } else if (p_dual) {
                    hh_write_cq_v32(sm.w.s234.cq, sm.w.s1.sub.prep.decay_mat,
                                    sm.tok_step, 0u, 16u, cnt, L, g, t, c0, bad_prep);
                    hh_write_cq_v32(sm.w.s234.cq, sm.w.s1.sub.prep.decay_mat,
                                    sm.tok_step, 16u, 16u, cnt, L, g, t, c1, bad_prep);
                } else if (p_run) {
                    hh_write_cq_v32(sm.w.s234.cq, sm.w.s1.sub.prep.decay_mat,
                                    sm.tok_step, p_mb, p_nb, cnt, L, g, t, c0, bad_prep);
                }
                if (__syncthreads_or(bad_prep ? 1 : 0) != 0) use_seq = true;
            }
        }

        if (!use_seq) {
            bool bad_t = hh_invert_check_512(sm.w.s1.sub.prep.T_mat, L, tid, warp, lane);
            if (__syncthreads_or(bad_t ? 1 : 0) != 0) use_seq = true;
        }

        if (!use_seq) {
            prefetch_next = k_u4 && (next_cid != 0xFFFFFFFFu)
                && (descs[next_cid].dup_r == 0xFFFFFFFFu) && (descs[next_cid].cnt > 1u);
            if (prefetch_next && tid < 256u) {
                const SlimChunkDesc64& nd = descs[next_cid];
                rec_issue_k_async(sm.buf_k[(fl & 1u) ^ 1u], nd.row_idx, k_step_pack,
                                  k, kv_heads, kh, hh, nd.cnt * hh, tid);
            }
            // Phase 2: exact FP32 U = T @ rhs across 512 threads.
            u32 p_row = (warp << 1u) | (lane >> 4u);
            u32 lv = (lane & 15u) << 1u;
            u32 r_lo = p_row, r_hi = 63u - p_row;
            float ul0 = 0.0f, ul1 = 0.0f, pl0 = 0.0f, pl1 = 0.0f;
            float uh0 = 0.0f, uh1 = 0.0f, ph0 = 0.0f, ph1 = 0.0f;
            if (r_lo < L) {
#pragma unroll 4
                for (u32 c = 0u; c < r_lo; c++) {
                    float tv = sm.w.s234.sub.p2.T_mat[r_lo][hh_sw64_f(r_lo, c)];
                    float2 rv = *reinterpret_cast<const float2*>(&sm.w.s234.sub.p2.rhs[c][lv]);
                    ul0 = fmaf(tv, rv.x, ul0);
                    ul1 = fmaf(tv, rv.y, ul1);
                    float at = fabsf(tv);
                    pl0 = fmaf(at, fabsf(rv.x), pl0);
                    pl1 = fmaf(at, fabsf(rv.y), pl1);
                }
                float2 d0 = *reinterpret_cast<const float2*>(&sm.w.s234.sub.p2.rhs[r_lo][lv]);
                ul0 += d0.x; ul1 += d0.y;
                pl0 += fabsf(d0.x); pl1 += fabsf(d0.y);
            }
            if (r_hi < L) {
#pragma unroll 4
                for (u32 c = 0u; c < r_hi; c++) {
                    float tv = sm.w.s234.sub.p2.T_mat[r_hi][hh_sw64_f(r_hi, c)];
                    float2 rv = *reinterpret_cast<const float2*>(&sm.w.s234.sub.p2.rhs[c][lv]);
                    uh0 = fmaf(tv, rv.x, uh0);
                    uh1 = fmaf(tv, rv.y, uh1);
                    float at = fabsf(tv);
                    ph0 = fmaf(at, fabsf(rv.x), ph0);
                    ph1 = fmaf(at, fabsf(rv.y), ph1);
                }
                float2 d1 = *reinterpret_cast<const float2*>(&sm.w.s234.sub.p2.rhs[r_hi][lv]);
                uh0 += d1.x; uh1 += d1.y;
                ph0 += fabsf(d1.x); ph1 += fabsf(d1.y);
            }
            __syncthreads();
            *reinterpret_cast<float2*>(&sm.w.s234.sub.p34.u_f32[r_lo][lv]) = make_float2(ul0, ul1);
            *reinterpret_cast<float2*>(&sm.w.s234.sub.p34.tmp.u_peak[r_lo][lv]) = make_float2(pl0, pl1);
            *reinterpret_cast<float2*>(&sm.w.s234.sub.p34.u_f32[r_hi][lv]) = make_float2(uh0, uh1);
            *reinterpret_cast<float2*>(&sm.w.s234.sub.p34.tmp.u_peak[r_hi][lv]) = make_float2(ph0, ph1);
            __syncthreads();

            bool bad_u = hh_check_pack_u<HH_V32_TILE, false>(
                sm.w.s234.sub.p34.u_f32, sm.w.s234.sub.p34.tmp.u_peak, sm.w.s234.sub.p34.u_hilo,
                sm.exp_last, r0, vc, (wn << 3u) + g, t, ts_r01, proj_exp,
                bv00, bv01, bv10, bv11, L, v_base + vc < width, v_base + vc + 1u < width);
            if (__syncthreads_or(bad_u ? 1 : 0) != 0) use_seq = true;
        }

        if (!use_seq) {
            // Phase 3: exact FP32 Cq @ U across 512 threads.
            u32 r_a = warp, r_b = cnt - 1u - warp;
            bool has_a = r_a < cnt;
            bool has_b = (cnt > 16u) && (warp < cnt - 16u);
            float oa = 0.0f, pa = 0.0f, ob = 0.0f, pb = 0.0f;
            if (has_a) {
                u32 lim = (r_a + 1u) * hh;
#pragma unroll 4
                for (u32 c = 0u; c < lim; c++) {
                    float cv = sm.w.s234.cq[r_a][c];
                    float uv = sm.w.s234.sub.p34.u_f32[c][lane];
                    oa = fmaf(cv, uv, oa);
                    pa = fmaf(fabsf(cv), fabsf(uv), pa);
                }
                sm.w.s234.sub.p34.tmp.o.cq_o[r_a][lane] = oa;
                sm.w.s234.sub.p34.tmp.o.cq_p[r_a][lane] = pa;
            }
            if (has_b) {
                u32 lim = (r_b + 1u) * hh;
#pragma unroll 4
                for (u32 c = 0u; c < lim; c++) {
                    float cv = sm.w.s234.cq[r_b][c];
                    float uv = sm.w.s234.sub.p34.u_f32[c][lane];
                    ob = fmaf(cv, uv, ob);
                    pb = fmaf(fabsf(cv), fabsf(uv), pb);
                }
                sm.w.s234.sub.p34.tmp.o.cq_o[r_b][lane] = ob;
                sm.w.s234.sub.p34.tmp.o.cq_p[r_b][lane] = pb;
            }
            __syncthreads();

            bool bad_o = false;
            if (warp < 8u) {
                bad_o = hh_add_cq_check<HH_V32_TILE>(
                    pq_reg, sm.w.s234.sub.p34.tmp.o.cq_o, sm.w.s234.sub.p34.tmp.o.cq_p,
                    warp >> 2u, g, vc, cnt, v_base, width);
            }
            if (__syncthreads_or(bad_o ? 1 : 0) != 0) use_seq = true;
        }

        if (use_seq) {
            if (prefetch_next) {
                hh_cp_async_wait<0>();
                __syncthreads();
            }
            fl &= ~2u;
#pragma unroll 1
            for (u32 step = 0u; step < cnt; step++) {
                hh_seq_token<HH_V32_TILE, HH_V32_NT>(
                    sm.w.seq, s_reg, q, k, v, decay, rate, out, scale, heads, kv_heads,
                    width, hh, head, kh, v_base, desc.row_idx[step], io, tid, warp, g, t);
            }
            cid = next_cid;
            continue;
        }

        if (warp < 8u && ((warp >> 2u) << 4u) < cnt) {
            bool bf_o = (io & 32u) != 0u;
            u32 qr0 = ((warp >> 2u) << 4u) + g;
#pragma unroll 1
            for (u32 half = 0u; half < 2u; half++) {
                u32 rr = qr0 + (half << 3u);
                float o0 = (half == 0u) ? pq_reg[0] : pq_reg[2];
                float o1 = (half == 0u) ? pq_reg[1] : pq_reg[3];
                if (rr < cnt && v_base + vc < width) {
                    u64 o_off = (u64(sm.row_idx[rr]) * u64(heads) + u64(head)) * u64(width) + u64(v_base + vc);
                    if (v_base + vc + 1u < width) hh_st2(out, o_off, o0 * scale, o1 * scale, bf_o);
                    else hh_st1(out, o_off, o0 * scale, bf_o);
                }
            }
        }

        hh_scale_s<HH_V32_NT>(s_reg, sm.exp_g[cnt - 1u]);
        {
            u32 u_off = (vw << 4u);
            hh_state_upd_v16(
                s_reg,
                hh_smem_addr(&sm.buf_k[fl & 1u][0][0]),
                hh_smem_addr(&sm.w.s234.sub.p34.u_hilo[0][u_off][0]),
                hh_smem_addr(&sm.w.s234.sub.p34.u_hilo[1][u_off][0]),
                hh_smem_addr(&sm.w.s234.sub.p34.u_hilo[2][u_off][0]),
                kw, lane, (L + 15u) >> 4u);
        }
        if (prefetch_next) {
            hh_cp_async_wait<0>();
            fl = (fl ^ 1u) | 2u;
        } else {
            fl &= ~2u;
        }
        __syncthreads();

        cid = next_cid;
    }

    hh_v32_save_s(s_reg, keep, fl, store, pair, width, v_base, kw, vw, g, t);
}

#endif
