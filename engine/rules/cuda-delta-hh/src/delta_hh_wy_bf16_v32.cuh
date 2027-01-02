// Single-pass 32-column 1-plane FP16 MMA Householder WY prefill.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

#ifndef CDH_WY_BF_ALL
#define CDH_WY_BF_ALL 0
#endif
#define HH_V32_GROUPS 1

namespace {

constexpr u32 HH_STRIDE_V32 = 16u;

struct alignas(128) F16V32Smem64 {
    u32 buf_k[2][HH_CHUNK][HH_STRIDE_K];
    u32 buf_q[2][HH_MAX_TOKS_CAP][HH_STRIDE_K];
    u32 buf_v[2][HH_CHUNK][HH_STRIDE_V32];
    u32 row_idx[2][HH_MAX_TOKS_CAP];
    float buf_decay[2][32];
    float buf_rate[2][HH_CHUNK];
    u32 tok_step[HH_CHUNK];
    float g_tok[32];
    float exp_g[32];
    float exp_last[32];
    float beta[HH_CHUNK];
    float dmat[HH_MAX_TOKS_CAP][32];
    union {
        struct {
            u32 buf_s[HH_V32_TILE][HH_STRIDE_K];
            u32 pad_qs[2560];
            float qs_part[8][4][32];
        } p1;
        struct {
            u32 cq_f16[HH_MAX_TOKS_CAP][HH_STRIDE_U64];
            u32 t_blk[10][16][HH_STRIDE_V16];
            u32 rhs_f16[HH_CHUNK][HH_STRIDE_V32];
            union {
                struct {
                    float l_diag[4][16][16];
                    u32 z_blk[4][16][HH_STRIDE_V16];
                } inv;
                struct {
                    u32 u_f16[HH_CHUNK][HH_STRIDE_V32];
                    u32 u_dec_f16[HH_CHUNK][HH_STRIDE_V32];
                } u;
            } sub;
        } p23;
        SeqSmem64T<HH_V32_TILE> seq;
    } w;
};
static_assert(sizeof(F16V32Smem64) <= 98304u, "F16V32Smem64 size");
static_assert(
    sizeof(decltype(F16V32Smem64::w.p1.buf_s))
        + sizeof(decltype(F16V32Smem64::w.p1.pad_qs))
        >= sizeof(decltype(F16V32Smem64::w.p23.cq_f16))
            + sizeof(decltype(F16V32Smem64::w.p23.t_blk))
            + sizeof(decltype(F16V32Smem64::w.p23.rhs_f16))
            + sizeof(decltype(F16V32Smem64::w.p23.sub.inv)),
    "qs_part must not alias phase 2a/inv");

TESSERA_FN u32 hh_sw16(u32 r, u32 cu) { return cu ^ (((r >> 1u) & 3u) << 2u); }

TESSERA_FN u32 hh_bf16x2_to_f16x2(u32 w) {
    return hh_pack_f16(__uint_as_float(w << 16u), __uint_as_float(w & 0xFFFF0000u));
}

TESSERA_FN void hh_st1p_v32(
    u32 (&dst)[HH_CHUNK][HH_STRIDE_V32], u32 r0, u32 cu,
    float a0, float a1, float b0, float b1) {
    dst[r0][hh_sw16(r0, cu)] = hh_pack_f16(a0, a1);
    dst[r0 + 8u][hh_sw16(r0 + 8u, cu)] = hh_pack_f16(b0, b1);
}

TESSERA_FN bool hh_pack_s_v32_1p(
    u32 (&dst)[HH_V32_TILE][HH_STRIDE_K],
    const float s_reg[HH_V32_NT][4], u32 kw, u32 vw, u32 g, u32 t) {
    bool bad = false;
    u32 v_off = vw << 4u;
#pragma unroll
    for (u32 ni = 0u; ni < HH_V32_NT; ni++) {
#pragma unroll
        for (u32 half = 0u; half < 2u; half++) {
            float a = s_reg[ni][half << 1u], b = s_reg[ni][(half << 1u) + 1u];
            if (!(fabsf(a) <= HH_LIMIT && fabsf(b) <= HH_LIMIT)) bad = true;
            u32 col = v_off + ni * 8u + g, sw = hh_sw64(col, kw * 8u + half * 4u + t);
            dst[col][sw] = hh_transpose(hh_pack_f16(a, b));
        }
    }
    return bad;
}

template <bool WITH_PEAK>
TESSERA_FN void hh_mma_1p_core(
    float acc[4], float peak[4], u32 a_base, u32 b_base, u32 a_off, u32 b_off) {
    u32 fa[4], fb[2];
    hh_ldm4(fa, a_base + a_off);
    hh_ldm2_trans(fb, b_base + b_off);
    hh_mma_f16(acc, fa, fb);
    if constexpr (WITH_PEAK) {
        u32 aa[4] = {fa[0] & 0x7FFF7FFFu, fa[1] & 0x7FFF7FFFu,
                     fa[2] & 0x7FFF7FFFu, fa[3] & 0x7FFF7FFFu};
        u32 bb[2] = {fb[0] & 0x7FFF7FFFu, fb[1] & 0x7FFF7FFFu};
        hh_mma_f16(peak, aa, bb);
    }
}

TESSERA_FN void hh_mma_blk_1p(
    float acc[4], u32 a_base, u32 b_base, u32 ni, u32 lane) {
    u32 lr = lane & 15u, sw = (lr >> 2u) & 1u;
    u32 a_off = (lr << 5u) | (((lane >> 4u) ^ sw) << 4u);
    u32 b_off = (lr << 5u) | ((ni ^ sw) << 4u);
    float dummy[4];
    hh_mma_1p_core<false>(acc, dummy, a_base, b_base, a_off, b_off);
}

TESSERA_FN void hh_mma_blk_1p_2n(
    float acc0[4], float acc1[4], u32 a_base, u32 b_base, u32 lane) {
    u32 lr = lane & 15u, sw = (lr >> 2u) & 1u;
    u32 a_off = (lr << 5u) | (((lane >> 4u) ^ sw) << 4u);
    u32 b_off0 = (lr << 5u) | (sw << 4u);
    u32 b_off1 = (lr << 5u) | ((1u ^ sw) << 4u);
    u32 fa[4], fb0[2], fb1[2];
    hh_ldm4(fa, a_base + a_off);
    hh_ldm2_trans(fb0, b_base + b_off0);
    hh_ldm2_trans(fb1, b_base + b_off1);
    hh_mma_f16(acc0, fa, fb0);
    hh_mma_f16(acc1, fa, fb1);
}

template <bool CLAMP_Q>
TESSERA_FN void hh_gemm_ab_k128_f16(
    float c0[2][4], u32 a0, u32 b_base, u32 mb0, u32 nb) {
    u32 lane = threadIdx.x & 31u;
    u32 ar0 = CLAMP_Q ? ((mb0 == 16u) ? (16u + (lane & 7u)) : (lane & 15u)) : (mb0 + (lane & 15u));
    u32 br = nb + (((lane >> 4u) << 3u) | (lane & 7u));
    u32 r0 = a0 + (ar0 << 8u), rb = b_base + (br << 8u);
    u32 a_sw = lane & 7u, b_sw = br & 7u, a_c0 = lane >> 4u, b_c0 = (lane >> 3u) & 1u;
#pragma unroll 2
    for (u32 step = 0u; step < 8u; step++) {
        u32 ka[4], kb[4];
        u32 a_off = (((step << 1u) | a_c0) ^ a_sw) << 4u;
        u32 b_off = (((step << 1u) | b_c0) ^ b_sw) << 4u;
        hh_ldm4(kb, rb + b_off);
        hh_ldm4(ka, r0 + a_off);
        hh_mma_f16(c0[0], ka, kb);
        hh_mma_f16(c0[1], ka, kb + 2u);
    }
}

TESSERA_FN bool hh_inv16_4warp_bd_1p(
    float (&l_diag)[4][16][16], u32 (&t_dst)[16][HH_STRIDE_V16],
    u32 b, u32 L, u32 lane) {
    bool bad = hh_inv16_bd_core(l_diag, b, lane);
    u32 base = b << 4u;
#pragma unroll
    for (u32 it = 0u; it < 4u; it++) {
        u32 idx = (it << 5u) + lane, r = idx >> 3u, cu = idx & 7u, c0 = cu << 1u, c1 = c0 + 1u;
        float v0 = (base + r < L && c0 <= r) ? l_diag[b][r][c0 ^ r] : 0.0f;
        float v1 = (base + r < L && c1 <= r) ? l_diag[b][r][c1 ^ r] : 0.0f;
        t_dst[r][hh_sw8(r, cu)] = hh_pack_f16(v0, v1);
    }
    return bad;
}

TESSERA_FN void hh_state_upd_1p(
    float s_reg[2][4], u32 a_k, u32 u_base, u32 kw, u32 lane, u32 k_steps) {
    u32 ul = ((lane >> 4u) << 3u) | (lane & 7u);
    u32 kc = (kw << 1u) | ((lane >> 3u) & 1u);
    u32 kb = a_k + (ul << 8u) + ((kc ^ (ul & 7u)) << 4u);
    if (k_steps == 4u) {
#pragma unroll
        for (u32 step = 0u; step < 4u; step++) {
            u32 ka[4], uf[4];
            hh_ldm4_trans(ka, kb + (step << 12u));
            hh_ldm4_trans(uf, u_base + (step << 10u));
            hh_mma_f16(s_reg[0], ka, uf);
            hh_mma_f16(s_reg[1], ka, uf + 2u);
        }
    } else {
#pragma unroll 1
        for (u32 step = 0u; step < k_steps; step++) {
            u32 ka[4], uf[4];
            hh_ldm4_trans(ka, kb + (step << 12u));
            hh_ldm4_trans(uf, u_base + (step << 10u));
            hh_mma_f16(s_reg[0], ka, uf);
            hh_mma_f16(s_reg[1], ka, uf + 2u);
        }
    }
}

TESSERA_FN bool f16_check_and_cvt_qk(
    u32 (&buf_k)[HH_CHUNK][HH_STRIDE_K], u32 (&buf_q)[HH_MAX_TOKS_CAP][HH_STRIDE_K],
    u32 cnt, u32 L, bool k_u4, bool q_u4, u32 tid) {
    bool bad = false;
    constexpr u32 KLIM = 0x4280u;
    u32 ku0 = tid >> 4u, kc4 = tid & 15u, k_sw = (kc4 ^ (ku0 & 7u)) << 2u;
    if (k_u4) {
        if (ku0 < L) {
            uint4 kv = *reinterpret_cast<const uint4*>(&buf_k[ku0][k_sw]);
            bad |= hh_bf16x8_bad(kv, KLIM);
            *reinterpret_cast<uint4*>(&buf_k[ku0][k_sw]) = make_uint4(
                hh_bf16x2_to_f16x2(kv.x), hh_bf16x2_to_f16x2(kv.y),
                hh_bf16x2_to_f16x2(kv.z), hh_bf16x2_to_f16x2(kv.w));
        }
        if (ku0 + 32u < L) {
            uint4 kv = *reinterpret_cast<const uint4*>(&buf_k[ku0 + 32u][k_sw]);
            bad |= hh_bf16x8_bad(kv, KLIM);
            *reinterpret_cast<uint4*>(&buf_k[ku0 + 32u][k_sw]) = make_uint4(
                hh_bf16x2_to_f16x2(kv.x), hh_bf16x2_to_f16x2(kv.y),
                hh_bf16x2_to_f16x2(kv.z), hh_bf16x2_to_f16x2(kv.w));
        }
    }
    if (q_u4 && tid >= 128u) {
        u32 qt = tid - 128u;
        u32 qu = qt >> 4u, qc4 = qt & 15u, q_sw = (qc4 ^ (qu & 7u)) << 2u;
        if (qu < cnt) {
            uint4 qv = *reinterpret_cast<const uint4*>(&buf_q[qu][q_sw]);
            bad |= hh_bf16x8_bad(qv, KLIM);
            *reinterpret_cast<uint4*>(&buf_q[qu][q_sw]) = make_uint4(
                hh_bf16x2_to_f16x2(qv.x), hh_bf16x2_to_f16x2(qv.y),
                hh_bf16x2_to_f16x2(qv.z), hh_bf16x2_to_f16x2(qv.w));
        }
    }
    return bad;
}

TESSERA_FN void f16_build_dmat_fast(
    float (&dmat)[HH_MAX_TOKS_CAP][32], const float (&g_tok)[32], u32 cnt, u32 warp, u32 lane) {
    float gc = g_tok[lane];
    if (warp < cnt) {
        dmat[warp][lane] = (lane <= warp) ? __expf(g_tok[warp] - gc) : 0.0f;
    }
    u32 r2 = warp + 16u;
    if (r2 < cnt) {
        dmat[r2][lane] = (lane <= r2) ? __expf(g_tok[r2] - gc) : 0.0f;
    }
}

}  // namespace

// Single-pass fused 32-column 1-plane FP16 MMA Householder WY prefill.
extern "C" __global__ __launch_bounds__(HH_V32_THREADS, HH_V32_GROUPS) void cuda_delta_hh_wy_bf16_v32(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ decay, const float* __restrict__ rate,
    const u32* __restrict__ slots, const u32* __restrict__ positions,
    const float* state, const u32* __restrict__ scan_buf,
    float* __restrict__ out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store) {
    constexpr bool BF_ALL = (CDH_WY_BF_ALL != 0);
    u32 pair = blockIdx.y, seq, head;
    hh_divmod_small(pair, heads, seq, head);
    if (seq >= seqs || rows == 0u) return;

    u32 v_base = blockIdx.x * HH_V32_TILE;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 kw = warp & 7u, vw = warp >> 3u;
    u32 kh = hh_decode_gqa_head(head, heads, kv_heads);

    extern __shared__ __align__(128) u8 sm_raw[];
    F16V32Smem64& sm = *reinterpret_cast<F16V32Smem64*>(sm_raw);

    const SlimChunkDesc64* descs = nullptr;
    u32 cid = hh_v32_enter(
        sm.w.seq, descs, q, k, v, decay, rate, slots, positions, state, scan_buf, out, keep,
        scale, seqs, heads, kv_heads, width, rows, store, pair, seq, head, kh, v_base);
    if (cid == 0xFFFFFFFFu) return;

    u32 io = (store >> 1u) & 63u, hh = store >> 8u;
    const HhBfIo bf_io = {q, k, v, decay, rate, out, scale, heads, kv_heads, head, kh,
                          width, v_base, hh, io};
    const bool bf_q = BF_ALL ? true : ((io & 1u) != 0u);
    const bool bf_k = BF_ALL ? true : ((io & 2u) != 0u);
    const bool bf_v = BF_ALL ? true : ((io & 4u) != 0u);
    const bool bf_d = BF_ALL ? true : ((io & 8u) != 0u);
    const bool bf_b = BF_ALL ? true : ((io & 16u) != 0u);
    const bool bf_o = BF_ALL ? true : ((io & 32u) != 0u);
    const bool k_u4 = bf_k && ((reinterpret_cast<u64>(k) & 15ull) == 0ull);
    const bool q_u4 = bf_q && ((reinterpret_cast<u64>(q) & 15ull) == 0ull);
    const bool v_u4 = bf_v && ((reinterpret_cast<u64>(v) & 15ull) == 0ull)
        && ((width & 7u) == 0u) && (v_base + HH_V32_TILE <= width);
    const bool scale_bad = !(fabsf(scale) <= 64.0f);

    hh_init_tok_step(sm.tok_step, hh, tid);

    u32 wm = warp >> 2u, wn = warp & 3u;
    u32 r0 = (wm << 4u) + g, vc = (wn << 3u) + (t << 1u);
    u32 qm_s1 = ((warp & 7u) >> 2u) << 4u;
    bool v_in0 = (v_base + vc < width), v_in1 = (v_base + vc + 1u < width);
    u32 ts_r01 = hh_pack_ts_r01(r0, hh);

    u32 k_pack, v_pack = 0u;
    {
        u32 ku0 = tid >> 4u, ktk0, km0, ktk1, km1;
        hh_divmod_small(ku0, hh, ktk0, km0);
        hh_divmod_small(ku0 + 32u, hh, ktk1, km1);
        if (ktk0 >= HH_MAX_TOKS_CAP) ktk0 = HH_MAX_TOKS_CAP - 1u;
        if (ktk1 >= HH_MAX_TOKS_CAP) ktk1 = HH_MAX_TOKS_CAP - 1u;
        k_pack = (ktk0 << 24u) | (km0 << 16u) | (ktk1 << 8u) | km1;
        if (tid < 256u) {
            u32 vtk, vm;
            hh_divmod_small(tid >> 2u, hh, vtk, vm);
            if (vtk >= HH_MAX_TOKS_CAP) vtk = HH_MAX_TOKS_CAP - 1u;
            v_pack = (vtk << 8u) | vm;
        }
    }

    float s_reg[HH_V32_NT][4];
    u32 prev_row = 0xFFFFFFFFu, fl = 0u;
    hh_v32_init_s(s_reg, descs[cid], state, pair, width, v_base, kw, vw, g, t);
    __syncthreads();

    while (cid != 0xFFFFFFFFu) {
        const SlimChunkDesc64& desc = descs[cid];
        u32 cnt = desc.cnt, next_cid = desc.next_cid;
        int st = hh_v32_begin_chunk(
            desc, s_reg, out, prev_row, fl, heads, head, width, v_base, bf_o, tid);
        if (st > 0) { cid = next_cid; continue; }
        if (st < 0) break;

        u32 L = cnt * hh;
        bool use_seq = (cnt <= 1u) || scale_bad;
        bool prefetch_next = false;
        u32 stage = fl & 1u;
        u32 nd_cnt = 0u, nd_L = 0u;

        float pq_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float rhs[4] = {0.0f, 0.0f, 0.0f, 0.0f}, bv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        u16 pref_u16 = 0u;
        float pref_f32 = 0.0f;
        u32 proj_exp = 0u;
        bool bad = false;

        if (!use_seq) {
            if ((fl & 2u) == 0u) {
                if (tid < cnt) sm.row_idx[stage][tid] = __ldg(&desc.row_idx[tid]);
                __syncthreads();
                if (k_u4) {
                    u32 ku0 = tid >> 4u, kc4 = tid & 15u, k_sw = (kc4 ^ (ku0 & 7u)) << 2u;
                    const uint4* kp4 = reinterpret_cast<const uint4*>(k);
                    if (ku0 < L) hh_cp_async_16(&sm.buf_k[stage][ku0][k_sw], kp4 + (((u64(sm.row_idx[stage][k_pack >> 24u]) * u64(kv_heads) + u64(kh)) * u64(hh) + u64((k_pack >> 16u) & 255u)) * 16ull + u64(kc4)), true);
                    else hh_cp_async_16(&sm.buf_k[stage][ku0][k_sw], nullptr, false);
                    if (ku0 + 32u < L) hh_cp_async_16(&sm.buf_k[stage][ku0 + 32u][k_sw], kp4 + (((u64(sm.row_idx[stage][(k_pack >> 8u) & 255u]) * u64(kv_heads) + u64(kh)) * u64(hh) + u64(k_pack & 255u)) * 16ull + u64(kc4)), true);
                    else hh_cp_async_16(&sm.buf_k[stage][ku0 + 32u][k_sw], nullptr, false);
                }
                if (q_u4 && tid >= 128u) {
                    u32 qt = tid - 128u, qu = qt >> 4u, qc4 = qt & 15u, q_sw = (qc4 ^ (qu & 7u)) << 2u;
                    if (qu < cnt) hh_cp_async_16(&sm.buf_q[stage][qu][q_sw], reinterpret_cast<const uint4*>(q) + ((u64(sm.row_idx[stage][qu]) * u64(kv_heads) + u64(kh)) * 16ull + u64(qc4)), true);
                    else hh_cp_async_16(&sm.buf_q[stage][qu][q_sw], nullptr, false);
                }
                if (v_u4 && tid < 256u) {
                    u32 vu = tid >> 2u, vc4 = tid & 3u, v_sw = (vc4 ^ ((vu >> 1u) & 3u)) << 2u;
                    if (vu < L) hh_cp_async_16(&sm.buf_v[stage][vu][v_sw], reinterpret_cast<const uint4*>(v) + ((((u64(sm.row_idx[stage][v_pack >> 8u]) * u64(heads) + u64(head)) * u64(hh) + u64(v_pack & 255u)) * u64(width) + u64(v_base)) >> 3u) + u64(vc4), true);
                    else hh_cp_async_16(&sm.buf_v[stage][vu][v_sw], nullptr, false);
                }
                if (k_u4 || q_u4 || v_u4) hh_cp_async_commit();
                if (warp == 0u) {
                    sm.buf_decay[stage][lane] = (lane < cnt) ? hh_ld1(decay, u64(sm.row_idx[stage][lane]) * u64(heads) + u64(head), bf_d) : 0.0f;
                } else if (warp < 3u) {
                    u32 u = ((warp - 1u) << 5u) + lane;
                    float bval = 0.0f;
                    if (u < L) {
                        u32 ts = sm.tok_step[u];
                        bval = hh_ld1(rate, (u64(sm.row_idx[stage][ts >> 8u]) * u64(heads) + u64(head)) * u64(hh) + u64(ts & 255u), bf_b);
                    }
                    sm.buf_rate[stage][u] = bval;
                }
                if (k_u4 || q_u4 || v_u4) hh_cp_async_wait<0>();
                __syncthreads();
            }

            // Phase 1a: scan decay/rate, convert Q/K, pack S.
            if (warp == 0u) {
                float gv = 0.0f;
                if (lane < cnt) {
                    float raw_g = sm.buf_decay[stage][lane];
                    if (!(raw_g <= 0.0f && isfinite(raw_g))) bad = true;
                    gv = fmaxf(fminf(raw_g, 0.0f), -104.0f);
                }
                float sc = gv;
#pragma unroll
                for (u32 off = 1u; off < 32u; off <<= 1u) {
                    float up = __shfl_up_sync(0xFFFFFFFFu, sc, off);
                    if (lane >= off) sc += up;
                }
                float g_last = __shfl_sync(0xFFFFFFFFu, sc, cnt - 1u);
                float gt = (lane < cnt) ? sc : 0.0f;
                float eg = (lane < cnt) ? __expf(gt) : 0.0f;
                float el = (lane < cnt) ? __expf(g_last - gt) : 0.0f;
                sm.g_tok[lane] = gt; sm.exp_g[lane] = eg; sm.exp_last[lane] = el;
                if (!(fabsf(eg) <= 64.0f && fabsf(el) <= 64.0f)) bad = true;
            } else if (warp < 3u) {
                u32 u = ((warp - 1u) << 5u) + lane;
                float bv_l = (u < L) ? sm.buf_rate[stage][u] : 0.0f;
                if (u < L && !(fabsf(bv_l) <= 16.0f)) bad = true;
                sm.beta[u] = bv_l;
            }
            if (!k_u4 || !q_u4) {
                bad |= hh_load_qk_sync<HH_V32_THREADS, true>(
                    sm.buf_k[stage], sm.buf_q[stage], sm.row_idx[stage], sm.tok_step,
                    q, k, kv_heads, kh, cnt, hh, L, bf_q, bf_k, !k_u4, !q_u4, tid);
            }
            bad |= f16_check_and_cvt_qk(sm.buf_k[stage], sm.buf_q[stage], cnt, L, k_u4, q_u4, tid);
            bad |= hh_pack_s_v32_1p(sm.w.p1.buf_s, s_reg, kw, vw, g, t);
            __syncthreads();

            // Phase 1b: bank-conflict-free decay matrix.
            f16_build_dmat_fast(sm.dmat, sm.g_tok, cnt, warp, lane);

            // Phase 1c: V load, 1-plane K@S + Q@S, rhs.
            float2 v0 = make_float2(0.0f, 0.0f), v1 = make_float2(0.0f, 0.0f);
            if (v_u4) {
                u32 p0 = sm.buf_v[stage][r0][hh_sw16(r0, vc >> 1u)];
                u32 p1 = sm.buf_v[stage][r0 + 8u][hh_sw16(r0 + 8u, vc >> 1u)];
                v0 = make_float2(__uint_as_float(p0 << 16u), __uint_as_float(p0 & 0xFFFF0000u));
                v1 = make_float2(__uint_as_float(p1 << 16u), __uint_as_float(p1 & 0xFFFF0000u));
            } else {
                hh_load_v_pair<false>(
                    v0, v1, sm.row_idx[stage], v, heads, head, width, v_base,
                    hh, L, r0, vc, ts_r01, bf_v);
            }
            float pk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            u32 a_k = hh_smem_addr(&sm.buf_k[stage][0][0]);
            u32 a_q = hh_smem_addr(&sm.buf_q[stage][0][0]);
            hh_gemm_kq_s<false, 8u>(pk, pq_reg, a_k, a_q, hh_smem_addr(&sm.w.p1.buf_s[0][0]), 0u, wm << 4u, qm_s1, wn << 3u, warp, lane);
            if (warp >= 8u) {
                sm.w.p1.qs_part[warp - 8u][0][lane] = pq_reg[0];
                sm.w.p1.qs_part[warp - 8u][1][lane] = pq_reg[1];
                sm.w.p1.qs_part[warp - 8u][2][lane] = pq_reg[2];
                sm.w.p1.qs_part[warp - 8u][3][lane] = pq_reg[3];
            }
            bad |= hh_rhs_compute<false>(
                rhs, bv, proj_exp, pk, v0, v1, sm.beta, sm.exp_g,
                r0, ts_r01, L, v_in0, v_in1);

            // Phase 1d: 10 K@K^T blocks + next row_idx preload.
            float kk0[2][4] = {{0.0f}};
            u32 p_mb = 0u, p_nb = 0u;
            bool p_run = false;
            if (warp < 10u) {
                p_mb = ((0xFFA94u >> (warp << 1u)) & 3u) << 4u;
                p_nb = ((0xE4910u >> (warp << 1u)) & 3u) << 4u;
                p_run = (p_mb < L);
                if (p_run) hh_gemm_ab_k128_f16<false>(kk0, a_k, a_k, p_mb, p_nb);
            }
            if (next_cid != 0xFFFFFFFFu) {
                const SlimChunkDesc64& nd = descs[next_cid];
                nd_cnt = nd.cnt; nd_L = nd_cnt * hh;
                prefetch_next = (k_u4 || q_u4 || v_u4) && (nd.dup_r == 0xFFFFFFFFu) && (nd_cnt > 1u);
                if (prefetch_next && warp == 10u && lane < nd_cnt) {
                    sm.row_idx[stage ^ 1u][lane] = __ldg(&nd.row_idx[lane]);
                }
            }
            __syncthreads();

            // Phase 2a: dribble Q/V, reduce Q@S, write A.
            if (prefetch_next) {
                u32 nstg = stage ^ 1u;
                if (q_u4 && tid >= 128u) {
                    u32 qt = tid - 128u, qu = qt >> 4u, qc4 = qt & 15u, q_sw = (qc4 ^ (qu & 7u)) << 2u;
                    if (qu < nd_cnt) hh_cp_async_16(&sm.buf_q[nstg][qu][q_sw], reinterpret_cast<const uint4*>(q) + ((u64(sm.row_idx[nstg][qu]) * u64(kv_heads) + u64(kh)) * 16ull + u64(qc4)), true);
                    else hh_cp_async_16(&sm.buf_q[nstg][qu][q_sw], nullptr, false);
                }
                if (v_u4 && tid < 256u) {
                    u32 vu = tid >> 2u, vc4 = tid & 3u, v_sw = (vc4 ^ ((vu >> 1u) & 3u)) << 2u;
                    if (vu < nd_L) hh_cp_async_16(&sm.buf_v[nstg][vu][v_sw], reinterpret_cast<const uint4*>(v) + ((((u64(sm.row_idx[nstg][v_pack >> 8u]) * u64(heads) + u64(head)) * u64(hh) + u64(v_pack & 255u)) * u64(width) + u64(v_base)) >> 3u) + u64(vc4), true);
                    else hh_cp_async_16(&sm.buf_v[nstg][vu][v_sw], nullptr, false);
                }
                if (q_u4 || v_u4) hh_cp_async_commit();
            }
            if (warp < 8u) {
                u32 qr0 = qm_s1 + g, qr1 = qr0 + 8u;
                float e0 = sm.exp_g[qr0], e1 = sm.exp_g[qr1];
                pq_reg[0] = (pq_reg[0] + sm.w.p1.qs_part[warp][0][lane]) * e0;
                pq_reg[1] = (pq_reg[1] + sm.w.p1.qs_part[warp][1][lane]) * e0;
                pq_reg[2] = (pq_reg[2] + sm.w.p1.qs_part[warp][2][lane]) * e1;
                pq_reg[3] = (pq_reg[3] + sm.w.p1.qs_part[warp][3][lane]) * e1;
            }
            hh_st1p_v32(sm.w.p23.rhs_f16, r0, vc >> 1u, rhs[0], rhs[1], rhs[2], rhs[3]);
            if (p_run) {
                hh_write_a_blk(sm.w.p23.sub.inv.l_diag, sm.w.p23.t_blk,
                                  sm.dmat, sm.tok_step, sm.beta, p_mb, p_nb, L, g, t, kk0, bad);
            }
            __syncthreads();

            // Phase 2b: dribble K[0..31], inv16, Q@K^T, B16, B32.
            if (prefetch_next && k_u4) {
                u32 nstg = stage ^ 1u, ku0 = tid >> 4u, kc4 = tid & 15u, k_sw = (kc4 ^ (ku0 & 7u)) << 2u;
                if (ku0 < nd_L) hh_cp_async_16(&sm.buf_k[nstg][ku0][k_sw], reinterpret_cast<const uint4*>(k) + (((u64(sm.row_idx[nstg][k_pack >> 24u]) * u64(kv_heads) + u64(kh)) * u64(hh) + u64((k_pack >> 16u) & 255u)) * 16ull + u64(kc4)), true);
                else hh_cp_async_16(&sm.buf_k[nstg][ku0][k_sw], nullptr, false);
                hh_cp_async_commit();
            }
            if (warp < 4u) {
                u32 d_idx = (warp * (warp + 3u)) >> 1u;
                bad |= hh_inv16_4warp_bd_1p(sm.w.p23.sub.inv.l_diag, sm.w.p23.t_blk[d_idx], warp, L, lane);
            } else if (warp < 12u) {
                u32 qw = warp - 4u, qm = (qw >> 2u) << 4u, qnb = (qw & 3u) << 4u;
                bool q_run = (qm < cnt && qnb < L && (qm > 0u || qnb < 16u * hh));
                float qk[2][4] = {{0.0f}};
                if (q_run) hh_gemm_ab_k128_f16<true>(qk, a_q, a_k, qm, qnb);
                hh_write_cq_blk(sm.w.p23.cq_f16, sm.dmat, sm.tok_step, qm, qnb, cnt, L, g, t, qk, bad);
            } else if (prefetch_next && warp < 15u) {
                u32 w_off = warp - 12u;
                if (w_off == 0u) {
                    if (lane < nd_cnt) {
                        u64 rh = u64(sm.row_idx[stage ^ 1u][lane]) * u64(heads) + u64(head);
                        if (BF_ALL || bf_d) pref_u16 = reinterpret_cast<const u16*>(decay)[rh];
                        else pref_f32 = decay[rh];
                    }
                } else {
                    u32 u = ((w_off - 1u) << 5u) + lane;
                    if (u < nd_L) {
                        u32 ts = sm.tok_step[u], tk = ts >> 8u, m = ts & 255u;
                        u64 b_idx = (u64(sm.row_idx[stage ^ 1u][tk]) * u64(heads) + u64(head)) * u64(hh) + u64(m);
                        if (BF_ALL || bf_b) pref_u16 = reinterpret_cast<const u16*>(rate)[b_idx];
                        else pref_f32 = rate[b_idx];
                    }
                }
            }
            __syncthreads();

            if (L > 16u) {
                u32 a_t = hh_smem_addr(&sm.w.p23.t_blk[0][0][0]);
                u32 a_z = hh_smem_addr(&sm.w.p23.sub.inv.z_blk[0][0][0]);
                if (warp < 2u) {
                    u32 p = warp, rb = (p == 0u) ? 16u : 48u;
                    u32 dm = (p == 0u) ? 2u : 9u, dk = (p == 0u) ? 0u : 5u, ob = (p == 0u) ? 1u : 8u;
                    if (rb < L) {
                        float z0[4] = {0.0f}, z1[4] = {0.0f};
                        hh_mma_blk_1p_2n(z0, z1, a_t + (dm << 9u), a_t + (ob << 9u), lane);
                        bool in0 = (rb + g < L), in1 = (rb + g + 8u < L);
                        hh_st1p_blk(sm.w.p23.sub.inv.z_blk[2u + p], g, t, in0 ? -z0[0] : 0.0f, in0 ? -z0[1] : 0.0f, in1 ? -z0[2] : 0.0f, in1 ? -z0[3] : 0.0f);
                        hh_st1p_blk(sm.w.p23.sub.inv.z_blk[2u + p], g, 4u + t, in0 ? -z1[0] : 0.0f, in0 ? -z1[1] : 0.0f, in1 ? -z1[2] : 0.0f, in1 ? -z1[3] : 0.0f);
                        __syncwarp();
                        float t0r[4] = {0.0f}, t1r[4] = {0.0f};
                        hh_mma_blk_1p_2n(t0r, t1r, a_z + ((2u + p) << 9u), a_t + (dk << 9u), lane);
                        if (!(fabsf(t0r[0]) <= 16.0f && fabsf(t0r[1]) <= 16.0f && fabsf(t0r[2]) <= 16.0f && fabsf(t0r[3]) <= 16.0f &&
                              fabsf(t1r[0]) <= 16.0f && fabsf(t1r[1]) <= 16.0f && fabsf(t1r[2]) <= 16.0f && fabsf(t1r[3]) <= 16.0f)) bad = true;
                        hh_st1p_blk(sm.w.p23.t_blk[ob], g, t, in0 ? t0r[0] : 0.0f, in0 ? t0r[1] : 0.0f, in1 ? t0r[2] : 0.0f, in1 ? t0r[3] : 0.0f);
                        hh_st1p_blk(sm.w.p23.t_blk[ob], g, 4u + t, in0 ? t1r[0] : 0.0f, in0 ? t1r[1] : 0.0f, in1 ? t1r[2] : 0.0f, in1 ? t1r[3] : 0.0f);
                    }
                } else if (warp < 4u && L > 32u) {
                    u32 nb = warp - 2u;
                    float z0[4] = {0.0f}, z1[4] = {0.0f};
                    hh_mma_blk_1p_2n(z0, z1, a_t + (5u << 9u), a_t + ((3u + nb) << 9u), lane);
                    bool in0 = (32u + g < L), in1 = (32u + g + 8u < L);
                    hh_st1p_blk(sm.w.p23.sub.inv.z_blk[nb], g, t, in0 ? -z0[0] : 0.0f, in0 ? -z0[1] : 0.0f, in1 ? -z0[2] : 0.0f, in1 ? -z0[3] : 0.0f);
                    hh_st1p_blk(sm.w.p23.sub.inv.z_blk[nb], g, 4u + t, in0 ? -z1[0] : 0.0f, in0 ? -z1[1] : 0.0f, in1 ? -z1[2] : 0.0f, in1 ? -z1[3] : 0.0f);
                }
                __syncthreads();
                if (L > 32u) {
                    if (warp < 4u && 48u < L) {
                        u32 nb = warp >> 1u, ni = warp & 1u;
                        float acc_z[4] = {0.0f};
                        hh_mma_blk_1p(acc_z, a_t + (8u << 9u), a_t + ((3u + nb) << 9u), ni, lane);
                        hh_mma_blk_1p(acc_z, a_t + (9u << 9u), a_t + ((6u + nb) << 9u), ni, lane);
                        bool in0 = (48u + g < L), in1 = (48u + g + 8u < L);
                        hh_st1p_blk(sm.w.p23.sub.inv.z_blk[2u + nb], g, (ni << 2u) + t, in0 ? -acc_z[0] : 0.0f, in0 ? -acc_z[1] : 0.0f, in1 ? -acc_z[2] : 0.0f, in1 ? -acc_z[3] : 0.0f);
                    }
                    __syncthreads();
                    if (warp < 8u) {
                        u32 mi = warp >> 2u, nb = (warp >> 1u) & 1u, ni = warp & 1u;
                        u32 m = 2u + mi, mb = m << 4u;
                        if (mb < L) {
                            float acc_t[4] = {0.0f};
                            for (u32 ks = nb; ks < 2u; ks++) {
                                hh_mma_blk_1p(acc_t, a_z + (((mi << 1u) | ks) << 9u), a_t + (hh_blk_idx(ks, nb) << 9u), ni, lane);
                            }
                            if (!(fabsf(acc_t[0]) <= 16.0f && fabsf(acc_t[1]) <= 16.0f && fabsf(acc_t[2]) <= 16.0f && fabsf(acc_t[3]) <= 16.0f)) bad = true;
                            bool in0 = (mb + g < L), in1 = (mb + g + 8u < L);
                            hh_st1p_blk(sm.w.p23.t_blk[hh_blk_idx(m, nb)], g, (ni << 2u) + t, in0 ? acc_t[0] : 0.0f, in0 ? acc_t[1] : 0.0f, in1 ? acc_t[2] : 0.0f, in1 ? acc_t[3] : 0.0f);
                        }
                    }
                    __syncthreads();
                }
            }

            // Phase 2c: dribble K[32..63], 1-plane T@rhs, pack U and U_dec.
            if (prefetch_next && k_u4) {
                u32 nstg = stage ^ 1u, ku0 = tid >> 4u, kc4 = tid & 15u, k_sw = (kc4 ^ (ku0 & 7u)) << 2u;
                u32 u1 = ku0 + 32u;
                if (u1 < nd_L) hh_cp_async_16(&sm.buf_k[nstg][u1][k_sw], reinterpret_cast<const uint4*>(k) + (((u64(sm.row_idx[nstg][(k_pack >> 8u) & 255u]) * u64(kv_heads) + u64(kh)) * u64(hh) + u64(k_pack & 255u)) * 16ull + u64(kc4)), true);
                else hh_cp_async_16(&sm.buf_k[nstg][u1][k_sw], nullptr, false);
                hh_cp_async_commit();
            }
            float u_acc[4] = {0.0f}, pk_u[4] = {0.0f};
            if ((wm << 4u) < L) {
                u32 lr = lane & 15u, sw = (lr >> 2u) & 1u, a_off = (lr << 5u) | (((lane >> 4u) ^ sw) << 4u);
                u32 b_col = (wn ^ ((lr >> 1u) & 3u)) << 4u;
                u32 a_t = hh_smem_addr(&sm.w.p23.t_blk[0][0][0]), a_r = hh_smem_addr(&sm.w.p23.rhs_f16[0][0]);
#pragma unroll
                for (u32 ks = 0u; ks < 4u; ks++)
                    if (ks <= wm) hh_mma_1p_core<true>(u_acc, pk_u, a_t + (hh_blk_idx(wm, ks) << 9u), a_r, a_off, (((ks << 4u) + lr) << 6u) | b_col);
            }
            bad |= hh_bf_check_u(proj_exp, u_acc, pk_u, bv, r0, L, v_in0, v_in1);
            float u00 = (r0 < L) ? u_acc[0] : 0.0f, u01 = (r0 < L) ? u_acc[1] : 0.0f;
            float u10 = (r0 + 8u < L) ? u_acc[2] : 0.0f, u11 = (r0 + 8u < L) ? u_acc[3] : 0.0f;
            float ee0 = (r0 < L) ? sm.exp_last[(ts_r01 >> 8u) & 255u] : 0.0f;
            float ee1 = (r0 + 8u < L) ? sm.exp_last[(ts_r01 >> 24u) & 255u] : 0.0f;
            hh_st1p_v32(sm.w.p23.sub.u.u_f16, r0, vc >> 1u, u00, u01, u10, u11);
            hh_st1p_v32(sm.w.p23.sub.u.u_dec_f16, r0, vc >> 1u, u00 * ee0, u01 * ee0, u10 * ee1, u11 * ee1);
            __syncthreads();

            // Phase 3b: 8-warp Cq@U and deferred guard.
            if (warp < 8u && qm_s1 < cnt) {
                float co[4] = {0.0f}, pk_o[4] = {0.0f};
                u32 ar_q = (qm_s1 == 16u) ? (16u + (lane & 7u)) : (lane & 15u);
                u32 a_c = hh_smem_addr(&sm.w.p23.cq_f16[0][0]) + (ar_q << 7u);
                u32 a_u = hh_smem_addr(&sm.w.p23.sub.u.u_f16[0][0]);
                u32 a_c0 = lane >> 4u, a_sw = ar_q & 7u, lr = lane & 15u, b_col = (wn ^ ((lr >> 1u) & 3u)) << 4u;
#pragma unroll
                for (u32 ks = 0u; ks < 4u; ks++)
                    if ((ks << 4u) < L && (qm_s1 > 0u || (ks << 4u) < 16u * hh))
                        hh_mma_1p_core<true>(co, pk_o, a_c, a_u, (((ks << 1u) | a_c0) ^ a_sw) << 4u, (((ks << 4u) + lr) << 6u) | b_col);
                float pq0 = pq_reg[0], pq1 = pq_reg[1], pq2 = pq_reg[2], pq3 = pq_reg[3];
                pq_reg[0] += co[0]; pq_reg[1] += co[1]; pq_reg[2] += co[2]; pq_reg[3] += co[3];
                pk_o[0] *= 1.02f; pk_o[1] *= 1.02f; pk_o[2] *= 1.02f; pk_o[3] *= 1.02f;
                bad |= hh_check_cq_bad(pq_reg, pk_o, pq0, pq1, pq2, pq3, warp >> 2u, g, cnt, v_in0, v_in1);
            }
            if (__syncthreads_or(bad ? 1 : 0) != 0) use_seq = true;
        }

        // Phase 4: store O, update S, commit prefetch.
        if (use_seq) {
            if (prefetch_next) { hh_cp_async_wait<0>(); __syncthreads(); }
            fl &= ~2u;
#pragma unroll 1
            for (u32 step = 0u; step < cnt; step++) {
                hh_seq_token<HH_V32_TILE, 2u>(
                    sm.w.seq, s_reg, bf_io.q, bf_io.k, bf_io.v, bf_io.decay, bf_io.rate, bf_io.out, bf_io.scale,
                    bf_io.heads, bf_io.kv_heads, bf_io.width, bf_io.hh, bf_io.head, bf_io.kh, bf_io.v_base,
                    desc.row_idx[step], bf_io.io, tid, warp, g, t);
            }
        } else {
            if (warp < 8u && qm_s1 < cnt) {
                u32 vc_o = (warp & 3u) * 8u + (t << 1u);
                bool in0 = (v_base + vc_o < width), in1 = (v_base + vc_o + 1u < width);
                u32 qr0 = qm_s1 + g, qr1 = qr0 + 8u;
                if (qr0 < cnt && in0) {
                    u64 base = (u64(sm.row_idx[stage][qr0]) * u64(heads) + u64(head)) * u64(width) + u64(v_base + vc_o);
                    if (in1) hh_st2<true>(out, base, pq_reg[0] * scale, pq_reg[1] * scale, bf_o);
                    else hh_st1(out, base, pq_reg[0] * scale, bf_o);
                }
                if (qr1 < cnt && in0) {
                    u64 base = (u64(sm.row_idx[stage][qr1]) * u64(heads) + u64(head)) * u64(width) + u64(v_base + vc_o);
                    if (in1) hh_st2<true>(out, base, pq_reg[2] * scale, pq_reg[3] * scale, bf_o);
                    else hh_st1(out, base, pq_reg[2] * scale, bf_o);
                }
            }
            hh_scale_s<2u>(s_reg, sm.exp_g[cnt - 1u]);
            u32 lr = lane & 15u;
            u32 u_off = (lr << 6u) | ((((vw << 1u) | (lane >> 4u)) ^ ((lr >> 1u) & 3u)) << 4u);
            hh_state_upd_1p(
                s_reg, hh_smem_addr(&sm.buf_k[stage][0][0]),
                hh_smem_addr(&sm.w.p23.sub.u.u_dec_f16[0][0]) + u_off,
                kw, lane, (L + 15u) >> 4u);
            if (prefetch_next) {
                if (warp == 12u) {
                    sm.buf_decay[stage ^ 1u][lane] = (lane < nd_cnt)
                        ? ((BF_ALL || bf_d) ? prim::from_bf16(pref_u16) : pref_f32) : 0.0f;
                } else if (warp == 13u || warp == 14u) {
                    u32 u = ((warp - 13u) << 5u) + lane;
                    sm.buf_rate[stage ^ 1u][u] = (u < nd_L)
                        ? ((BF_ALL || bf_b) ? prim::from_bf16(pref_u16) : pref_f32) : 0.0f;
                }
                hh_cp_async_wait<0>();
                fl = (fl ^ 1u) | 2u;
            } else {
                fl &= ~2u;
            }
            __syncthreads();
        }
        cid = next_cid;
    }

    hh_v32_save_s(s_reg, keep, fl, store, pair, width, v_base, kw, vw, g, t);
}

#endif
