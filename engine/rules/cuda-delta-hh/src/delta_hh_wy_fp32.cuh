// Chunk scan, pure-FP32 WY solves, and shared 16-column GEMM helpers.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700 || __CUDA_ARCH__ >= 800)

namespace {

TESSERA_FN float2 hh_unpack_f16(u32 w) {
    float a, b;
    u16 lo = u16(w & 0xFFFFu), hi = u16(w >> 16u);
    asm("cvt.f32.f16 %0, %1;" : "=f"(a) : "h"(lo));
    asm("cvt.f32.f16 %0, %1;" : "=f"(b) : "h"(hi));
    return make_float2(a, b);
}

template <bool CACHED>
TESSERA_FN float hh_state_ld1(const float* s, u64 idx) {
#if CDH_WY_STATE_FMT == 0
    return CACHED ? s[idx] : __ldcs(s + idx);
#elif CDH_WY_STATE_FMT == 1
    const u16* p = reinterpret_cast<const u16*>(s) + idx;
    return prim::from_bf16(CACHED ? *p : __ldcs(p));
#else
    const u16* p = reinterpret_cast<const u16*>(s) + idx;
    u16 h = CACHED ? *p : __ldcs(p);
    float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f;
#endif
}

template <bool CACHED>
TESSERA_FN float2 hh_state_ld2(const float* s, u64 idx) {
#if CDH_WY_STATE_FMT == 0
    const float2* p = reinterpret_cast<const float2*>(s + idx);
    return CACHED ? *p : __ldcs(p);
#else
    const u32* p = reinterpret_cast<const u32*>(reinterpret_cast<const u16*>(s) + idx);
    u32 w = CACHED ? *p : __ldcs(p);
#if CDH_WY_STATE_FMT == 1
    return make_float2(__uint_as_float(w << 16u), __uint_as_float(w & 0xFFFF0000u));
#else
    return hh_unpack_f16(w);
#endif
#endif
}

template <bool CACHED>
TESSERA_FN void hh_state_st1(float* k, u64 idx, float v) {
#if CDH_WY_STATE_FMT == 0
    if constexpr (CACHED) k[idx] = v; else __stcs(k + idx, v);
#else
    u16* p = reinterpret_cast<u16*>(k) + idx;
#if CDH_WY_STATE_FMT == 1
    u16 h = prim::to_bf16(v);
#else
    u16 h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
#endif
    if constexpr (CACHED) *p = h; else __stcs(p, h);
#endif
}

template <bool CACHED>
TESSERA_FN void hh_state_st2(float* k, u64 idx, float a, float b) {
#if CDH_WY_STATE_FMT == 0
    float2* p = reinterpret_cast<float2*>(k + idx);
    if constexpr (CACHED) *p = make_float2(a, b); else __stcs(p, make_float2(a, b));
#else
    u32* p = reinterpret_cast<u32*>(reinterpret_cast<u16*>(k) + idx);
#if CDH_WY_STATE_FMT == 1
    u32 w = prim::to_bf16x2(a, b);
#else
    u32 w = hh_pack_f16(a, b);
#endif
    if constexpr (CACHED) *p = w; else __stcs(p, w);
#endif
}

template <u32 VTILE, u32 NT, bool CACHED = false>
TESSERA_FN void hh_load_s(
    float s_reg[NT][4], const float* state, u64 state_base, u32 width, u32 v_base,
    u32 warp, u32 g, u32 t) {
    constexpr u64 ALIGN_MASK = (CDH_WY_STATE_FMT == 0) ? 7ull : 3ull;
    bool aligned_2 = ((width & 1u) == 0u) && ((reinterpret_cast<u64>(state) & ALIGN_MASK) == 0ull);
    u32 d0 = (warp << 4u) + g, d1 = d0 + 8u;
    u64 r0 = state_base + u64(d0) * u64(width), r1 = state_base + u64(d1) * u64(width);
#pragma unroll
    for (u32 ni = 0u; ni < NT; ni++) {
        u32 vl = (ni << 3u) + (t << 1u);
        if (aligned_2 && v_base + vl + 1u < width) {
            float2 a = hh_state_ld2<CACHED>(state, r0 + vl), b = hh_state_ld2<CACHED>(state, r1 + vl);
            s_reg[ni][0] = a.x; s_reg[ni][1] = a.y; s_reg[ni][2] = b.x; s_reg[ni][3] = b.y;
        } else {
            s_reg[ni][0] = (v_base + vl < width) ? hh_state_ld1<CACHED>(state, r0 + vl) : 0.0f;
            s_reg[ni][1] = (v_base + vl + 1u < width) ? hh_state_ld1<CACHED>(state, r0 + vl + 1u) : 0.0f;
            s_reg[ni][2] = (v_base + vl < width) ? hh_state_ld1<CACHED>(state, r1 + vl) : 0.0f;
            s_reg[ni][3] = (v_base + vl + 1u < width) ? hh_state_ld1<CACHED>(state, r1 + vl + 1u) : 0.0f;
        }
    }
}

template <u32 VTILE, u32 NT, bool CACHED = false>
TESSERA_FN void hh_store_s(
    const float s_reg[NT][4], float* keep, u64 state_base, u32 width, u32 v_base,
    u32 warp, u32 g, u32 t) {
    constexpr u64 ALIGN_MASK = (CDH_WY_STATE_FMT == 0) ? 7ull : 3ull;
    bool aligned_2 = ((width & 1u) == 0u) && ((reinterpret_cast<u64>(keep) & ALIGN_MASK) == 0ull);
    u32 d0 = (warp << 4u) + g, d1 = d0 + 8u;
    u64 r0 = state_base + u64(d0) * u64(width), r1 = state_base + u64(d1) * u64(width);
#pragma unroll
    for (u32 ni = 0u; ni < NT; ni++) {
        u32 vl = (ni << 3u) + (t << 1u);
        if (aligned_2 && v_base + vl + 1u < width) {
            hh_state_st2<CACHED>(keep, r0 + vl, s_reg[ni][0], s_reg[ni][1]);
            hh_state_st2<CACHED>(keep, r1 + vl, s_reg[ni][2], s_reg[ni][3]);
        } else {
            if (v_base + vl < width) hh_state_st1<CACHED>(keep, r0 + vl, s_reg[ni][0]);
            if (v_base + vl + 1u < width) hh_state_st1<CACHED>(keep, r0 + vl + 1u, s_reg[ni][1]);
            if (v_base + vl < width) hh_state_st1<CACHED>(keep, r1 + vl, s_reg[ni][2]);
            if (v_base + vl + 1u < width) hh_state_st1<CACHED>(keep, r1 + vl + 1u, s_reg[ni][3]);
        }
    }
}

TESSERA_FN bool hh_check_cq_bad(
    const float o_acc[4], const float p_acc[4],
    float pq0, float pq1, float pq2, float pq3,
    u32 qm, u32 g, u32 cnt, bool col0_in, bool col1_in) {
    u32 r0 = (qm << 4u) + g, r1 = r0 + 8u;
    bool bad = false;
    if (r0 < cnt && col0_in) {
        if (hh_o_bad(o_acc[0], fabsf(pq0) + p_acc[0])) bad = true;
        if (col1_in && hh_o_bad(o_acc[1], fabsf(pq1) + p_acc[1])) bad = true;
    }
    if (r1 < cnt && col0_in) {
        if (hh_o_bad(o_acc[2], fabsf(pq2) + p_acc[2])) bad = true;
        if (col1_in && hh_o_bad(o_acc[3], fabsf(pq3) + p_acc[3])) bad = true;
    }
    return bad;
}

template <u32 VTILE>
TESSERA_FN bool hh_add_cq_check(
    float pq_reg[4],
    const float (&cq_o)[HH_MAX_TOKS_CAP][VTILE],
    const float (&cq_p)[HH_MAX_TOKS_CAP][VTILE],
    u32 qm, u32 g, u32 vc, u32 cnt, u32 v_base, u32 width) {
    u32 qr0 = (qm << 4u) + g, qr1 = qr0 + 8u;
    float pq0 = pq_reg[0], pq1 = pq_reg[1], pq2 = pq_reg[2], pq3 = pq_reg[3];
    float op[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (qr0 < cnt) {
        float2 ov = *reinterpret_cast<const float2*>(&cq_o[qr0][vc]);
        float2 pv = *reinterpret_cast<const float2*>(&cq_p[qr0][vc]);
        pq_reg[0] += ov.x; pq_reg[1] += ov.y;
        op[0] = pv.x; op[1] = pv.y;
    }
    if (qr1 < cnt) {
        float2 ov = *reinterpret_cast<const float2*>(&cq_o[qr1][vc]);
        float2 pv = *reinterpret_cast<const float2*>(&cq_p[qr1][vc]);
        pq_reg[2] += ov.x; pq_reg[3] += ov.y;
        op[2] = pv.x; op[3] = pv.y;
    }
    return hh_check_cq_bad(
        pq_reg, op, pq0, pq1, pq2, pq3, qm, g, cnt,
        v_base + vc < width, v_base + vc + 1u < width);
}

TESSERA_FN u32 hh_tpack_col(u32 p, u32 k) {
    return k ^ ((p & 7u) << 2u);
}

// Stage packed lower-triangular T from global into swizzled SMEM.
TESSERA_FN void hh_load_t_pack(
    float (&t_sm)[32][HH_CHUNK], const float (&t_gl)[32][HH_CHUNK], u32 tid) {
    if (tid >= 256u) return;
    const float4* src = reinterpret_cast<const float4*>(&t_gl[0][0]);
#pragma unroll
    for (u32 it = 0u; it < 2u; it++) {
        u32 idx = tid + (it << 8u);
        u32 p = idx >> 4u, c4 = idx & 15u;
        u32 sc = (c4 ^ (p & 7u)) << 2u;
        *reinterpret_cast<float4*>(&t_sm[p][sc]) = __ldg(src + idx);
    }
}

// Stage packed causal Cq from global into SMEM.
TESSERA_FN void hh_load_cq_pack(
    float (&cq_sm)[HH_CQ_PACK], const float (&cq_gl)[HH_CQ_PACK], u32 tid) {
    if (tid < (HH_CQ_PACK >> 2u)) {
        const float4* src = reinterpret_cast<const float4*>(cq_gl);
        reinterpret_cast<float4*>(cq_sm)[tid] = __ldg(src + tid);
    }
}

// One row dot of packed lower-triangular T against rhs.
template <u32 VTILE, u32 NCOL>
TESSERA_FN void hh_t_row_dot(
    float u_acc[NCOL], float pk_acc[NCOL],
    const float (&t_sm)[32][HH_CHUNK], const float (&rhs)[HH_CHUNK][VTILE],
    u32 p, u32 row, u32 t_off, u32 lim, u32 vc) {
#pragma unroll 4
    for (u32 c = 0u; c < lim; c++) {
        float tv = t_sm[p][hh_tpack_col(p, t_off + c)];
        float at = fabsf(tv);
        if constexpr (NCOL == 2u) {
            float2 rv = *reinterpret_cast<const float2*>(&rhs[c][vc]);
            u_acc[0] = fmaf(tv, rv.x, u_acc[0]);
            u_acc[1] = fmaf(tv, rv.y, u_acc[1]);
            pk_acc[0] = fmaf(at, fabsf(rv.x), pk_acc[0]);
            pk_acc[1] = fmaf(at, fabsf(rv.y), pk_acc[1]);
        } else {
            float rv = rhs[c][vc];
            u_acc[0] = fmaf(tv, rv, u_acc[0]);
            pk_acc[0] = fmaf(at, fabsf(rv), pk_acc[0]);
        }
    }
    if constexpr (NCOL == 2u) {
        float2 d = *reinterpret_cast<const float2*>(&rhs[row][vc]);
        u_acc[0] += d.x; u_acc[1] += d.y;
        pk_acc[0] += fabsf(d.x); pk_acc[1] += fabsf(d.y);
    } else {
        float d = rhs[row][vc];
        u_acc[0] += d; pk_acc[0] += fabsf(d);
    }
}

// Exact FP32 triangular solve U = T @ rhs from packed T.
template <u32 VTILE>
TESSERA_FN void hh_fp32_t_rhs_pack(
    const float (&t_sm)[32][HH_CHUNK], const float (&rhs)[HH_CHUNK][VTILE],
    float (&u_out)[HH_CHUNK][VTILE], float (&pk_out)[HH_CHUNK][VTILE],
    u32 L, u32 tid) {
    constexpr u32 NCOL = (VTILE == 16u) ? 2u : 1u;
    u32 p = tid >> 3u, vc = (tid & 7u) * NCOL;
    u32 r_lo = p, r_hi = 63u - p;
    float ul[NCOL] = {}, pl[NCOL] = {}, uh[NCOL] = {}, ph[NCOL] = {};
    if (tid < 256u) {
        if (r_lo < L) hh_t_row_dot<VTILE, NCOL>(ul, pl, t_sm, rhs, p, r_lo, 0u, p, vc);
        if (r_hi < L) hh_t_row_dot<VTILE, NCOL>(uh, ph, t_sm, rhs, p, r_hi, p, 63u - p, vc);
    }
    __syncthreads();
    if (tid < 256u) {
        if constexpr (NCOL == 2u) {
            *reinterpret_cast<float2*>(&u_out[r_lo][vc]) = make_float2(ul[0], ul[1]);
            *reinterpret_cast<float2*>(&pk_out[r_lo][vc]) = make_float2(pl[0], pl[1]);
            *reinterpret_cast<float2*>(&u_out[r_hi][vc]) = make_float2(uh[0], uh[1]);
            *reinterpret_cast<float2*>(&pk_out[r_hi][vc]) = make_float2(ph[0], ph[1]);
        } else {
            u_out[r_lo][vc] = ul[0]; pk_out[r_lo][vc] = pl[0];
            u_out[r_hi][vc] = uh[0]; pk_out[r_hi][vc] = ph[0];
        }
    }
    __syncthreads();
}

// Transpose rounded planes from V pairs to row pairs.
TESSERA_FN u32 hh_transpose(u32 x) {
#if __CUDA_ARCH__ == 700
    return hh70::transpose(x);
#else
    u32 y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
#endif
}

template <u32 STRIDE>
TESSERA_FN void hh_store_planes(
    u32 (*hi)[STRIDE], u32 (*lo)[STRIDE], u32 (*rem)[STRIDE],
    u32 col, u32 pair, float a, float b) {
    u32 h, l, r;
    hh_pack_hilo3(a, b, h, l, r);
    u32 sw = hh_sw64(col, pair);
    hi[col][sw] = hh_transpose(h);
    lo[col][sw] = hh_transpose(l);
    rem[col][sw] = hh_transpose(r);
}

// Check U bounds and pack scaled U planes.
template <u32 VTILE, bool USE_LDG>
TESSERA_FN bool hh_check_pack_u(
    const float (&u_f32)[HH_CHUNK][VTILE], const float (&u_peak)[HH_CHUNK][VTILE],
    u32 (&u_hilo)[3][VTILE][HH_STRIDE_U64], const float* exp_last,
    u32 r0, u32 vc, u32 col_plane, u32 t, u32 ts_r01, u32 proj_exp,
    float bv00, float bv01, float bv10, float bv11, u32 L, bool v_in0, bool v_in1) {
    bool bad = false;
#pragma unroll 1
    for (u32 half = 0u; half < 2u; half++) {
        u32 rr = r0 + (half << 3u);
        float2 uv = *reinterpret_cast<const float2*>(&u_f32[rr][vc]);
        float2 pv = *reinterpret_cast<const float2*>(&u_peak[rr][vc]);
        float u0 = (rr < L) ? uv.x : 0.0f;
        float u1 = (rr < L) ? uv.y : 0.0f;
        if (rr < L && v_in0) {
            float bvx = (half == 0u) ? bv00 : bv10;
            float bvy = (half == 0u) ? bv01 : bv11;
            if (hh_u_bad(proj_exp, half << 1u, u0, pv.x, bvx)) bad = true;
            if (v_in1 && hh_u_bad(proj_exp, (half << 1u) | 1u, u1, pv.y, bvy)) bad = true;
        }
        u32 tk = ((half == 0u) ? (ts_r01 >> 8u) : (ts_r01 >> 24u)) & 255u;
        float ee = (rr < L) ? (USE_LDG ? __ldg(&exp_last[tk]) : exp_last[tk]) : 0.0f;
        hh_store_planes(u_hilo[0], u_hilo[1], u_hilo[2], col_plane, (rr >> 3u) * 4u + t, u0 * ee, u1 * ee);
    }
    return bad;
}

// Exact FP32 causal Cq*U from packed Cq.
template <u32 VTILE>
TESSERA_FN void hh_fp32_cq_u_pack(
    const float (&cq_sm)[HH_CQ_PACK], const float (&u_f32)[HH_CHUNK][VTILE],
    float (&o_out)[HH_MAX_TOKS_CAP][VTILE], float (&pk_out)[HH_MAX_TOKS_CAP][VTILE],
    u32 cnt, u32 hh, u32 tid) {
    if constexpr (VTILE == 16u) {
        u32 slot = tid >> 4u, vc = tid & 15u;
        u32 r0 = slot, r1 = cnt - 1u - slot;
        bool has0 = (tid < 256u) && (r0 < cnt);
        bool has1 = (tid < 256u) && (cnt > 16u) && (slot < cnt - 16u);
        float a0 = 0.0f, p0 = 0.0f, a1 = 0.0f, p1 = 0.0f;
        if (has0) {
            u32 off = hh * ((r0 * (r0 + 1u)) >> 1u);
            u32 lim = (r0 + 1u) * hh;
#pragma unroll 4
            for (u32 c = 0u; c < lim; c++) {
                float cv = cq_sm[off + c], uv = u_f32[c][vc];
                a0 = fmaf(cv, uv, a0);
                p0 = fmaf(fabsf(cv), fabsf(uv), p0);
            }
        }
        if (has1) {
            u32 off = hh * ((r1 * (r1 + 1u)) >> 1u);
            u32 lim = (r1 + 1u) * hh;
#pragma unroll 4
            for (u32 c = 0u; c < lim; c++) {
                float cv = cq_sm[off + c], uv = u_f32[c][vc];
                a1 = fmaf(cv, uv, a1);
                p1 = fmaf(fabsf(cv), fabsf(uv), p1);
            }
        }
        __syncthreads();
        if (has0) { o_out[r0][vc] = a0; pk_out[r0][vc] = p0; }
        if (has1) { o_out[r1][vc] = a1; pk_out[r1][vc] = p1; }
    } else {
        u32 r0 = tid >> 3u, vc = tid & 7u;
        bool has0 = (tid < 256u) && (r0 < cnt);
        float a0 = 0.0f, p0 = 0.0f;
        if (has0) {
            u32 off = hh * ((r0 * (r0 + 1u)) >> 1u);
            u32 lim = (r0 + 1u) * hh;
#pragma unroll 4
            for (u32 c = 0u; c < lim; c++) {
                float cv = cq_sm[off + c], uv = u_f32[c][vc];
                a0 = fmaf(cv, uv, a0);
                p0 = fmaf(fabsf(cv), fabsf(uv), p0);
            }
        }
        __syncthreads();
        if (has0) { o_out[r0][vc] = a0; pk_out[r0][vc] = p0; }
    }
    __syncthreads();
}

TESSERA_FN void hh_state_upd_v16(
    float s_reg[2][4], u32 a_k, u32 a_ud_hi, u32 a_ud_lo, u32 a_ud_rem,
    u32 warp, u32 lane, u32 k_steps) {
#if __CUDA_ARCH__ == 700
    hh70::state_upd<2u>(s_reg, a_k, a_ud_hi, a_ud_lo, a_ud_rem, warp, lane, k_steps);
#else
    u32 u_loc = ((lane >> 4u) << 3u) | (lane & 7u);
    u32 k_c4 = (warp << 1u) | ((lane >> 3u) & 1u);
    u32 k_off = (k_c4 ^ (u_loc & 7u)) << 4u;
    u32 br = u_loc;
    u32 b_sw = br & 7u, b_c0 = (lane >> 3u) & 1u;
    u32 rb_hi = a_ud_hi + (br << 7u);
    u32 rb_lo = a_ud_lo + (br << 7u);
    u32 rb_rem = a_ud_rem + (br << 7u);
#pragma unroll 1
    for (u32 step = 0u; step < k_steps; step++) {
        u32 u_row = (step << 4u) + u_loc;
        u32 ka[4], u0[4];
        hh_ldm4_trans(ka, a_k + (u_row << 8u) + k_off);
        u32 b_off = (((step << 1u) | b_c0) ^ b_sw) << 4u;
        hh_ldm4(u0, rb_hi + b_off);
        hh_mma(s_reg[0], ka, u0);
        hh_mma(s_reg[1], ka, u0 + 2u);
        hh_ldm4(u0, rb_lo + b_off);
        hh_mma(s_reg[0], ka, u0);
        hh_mma(s_reg[1], ka, u0 + 2u);
        hh_ldm4(u0, rb_rem + b_off);
        hh_mma(s_reg[0], ka, u0);
        hh_mma(s_reg[1], ka, u0 + 2u);
    }
#endif
}

// Q_MODE: 0 = K@S only, 1 = K@S + Q@S, 2 = split-K.
template <int Q_MODE, bool THREE_PLANE = true, u32 Q_HALF = 8u>
TESSERA_FN void hh_gemm_kq_s(
    float pk[4], float pq[4], u32 a_k, u32 a_q, u32 a_s_hi, u32 a_s_lo, u32 a_s_rem,
    u32 mb_k, u32 mb_q, u32 nb, u32 warp, u32 lane) {
#if __CUDA_ARCH__ == 700
    hh70::gemm_v16<Q_MODE != 0>(pk, pq, a_k, a_q, a_s_hi, a_s_lo, a_s_rem, mb_k, nb, lane);
#else
    u32 ar_k = mb_k + (lane & 15u), br = nb + (lane & 7u);
    u32 ak_row = a_k + (ar_k << 8u);
    u32 ar_q = (mb_q == 16u) ? (16u + (lane & 7u)) : (lane & 15u);
    u32 aq_row = a_q + (ar_q << 8u);
    u32 bs_hi = a_s_hi + (br << 8u);
    u32 bs_lo = a_s_lo + (br << 8u);
    u32 bs_rem = THREE_PLANE ? (a_s_rem + (br << 8u)) : 0u;
    u32 a_sw = lane & 7u, b_sw = br & 7u, a_c0 = lane >> 4u, b_c0 = (lane >> 3u) & 1u;
    bool q_lo = warp < Q_HALF;
#pragma unroll 1
    for (u32 step = 0u; step < 8u; step++) {
        u32 fb[2], ka[4];
        u32 a_off = (((step << 1u) | a_c0) ^ a_sw) << 4u;
        u32 b_off = (((step << 1u) | b_c0) ^ b_sw) << 4u;
        hh_ldm4(ka, ak_row + a_off);
        hh_ldm2(fb, bs_hi + b_off);
        hh_mma(pk, ka, fb);
        bool do_q = (Q_MODE == 1) || (Q_MODE == 2 && (q_lo ? (step < 4u) : (step >= 4u)));
        if (do_q) {
            u32 qa[4];
            hh_ldm4(qa, aq_row + a_off);
            hh_mma(pq, qa, fb);
            hh_ldm2(fb, bs_lo + b_off);
            hh_mma(pk, ka, fb);
            hh_mma(pq, qa, fb);
            if constexpr (THREE_PLANE) {
                hh_ldm2(fb, bs_rem + b_off);
                hh_mma(pk, ka, fb);
                hh_mma(pq, qa, fb);
            }
        } else {
            hh_ldm2(fb, bs_lo + b_off);
            hh_mma(pk, ka, fb);
            if constexpr (THREE_PLANE) {
                hh_ldm2(fb, bs_rem + b_off);
                hh_mma(pk, ka, fb);
            }
        }
    }
#endif
}

}  // namespace

// Single-CTA chunk scan emitting descriptors and overflow flag.
extern "C" __global__ __launch_bounds__(CDH_WY_THREADS, CDH_WY_SCAN_GROUPS) void cuda_delta_hh_wy_scan_v2(
    const u32* __restrict__ slots, const u32* __restrict__ positions,
    u32* __restrict__ scan_buf,
    u32 seqs, u32 rows, u32 max_toks, u32 max_chunks) {
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u, lane = tid & 31u;

    __shared__ u32 sm_fast_ok;
    __shared__ u32 sm_total;
    __shared__ u32 sm_overflow;
    __shared__ union {
        struct {
            u32 seq_start[32];
            u32 seq_end[32];
            u32 seq_cbase[32];
        } fast;
        u32 rows[8][HH_MAX_TOKS_CAP];
    } sm_buf;
    static_assert(sizeof(sm_buf) <= 768u, "wy scan smem bound");

    if (tid == 0u) {
        sm_fast_ok = (seqs <= 32u && rows > 0u) ? 1u : 0u;
        sm_total = 0u;
        sm_overflow = 0u;
    }
    if (tid < 32u) {
        sm_buf.fast.seq_start[tid] = 0xFFFFFFFFu;
        sm_buf.fast.seq_end[tid] = 0u;
        sm_buf.fast.seq_cbase[tid] = 0u;
    }
    u32* seq_head = scan_buf + 4u;
    SlimChunkDesc64* descs = reinterpret_cast<SlimChunkDesc64*>(scan_buf + hh_descs_off(seqs));
    for (u32 s = tid; s < seqs; s += CDH_WY_THREADS) seq_head[s] = 0xFFFFFFFFu;
    __syncthreads();
    TESSERA_PDL_WAIT();

    // Parallel fast path for contiguous slot blocks.
    if (sm_fast_ok != 0u) {
        bool ok = true;
        for (u32 r = tid; r < rows; r += CDH_WY_THREADS) {
            u32 s = slots[r];
            u32 p = positions[r];
            if (s >= seqs) { ok = false; break; }
            if (r == 0u) {
                sm_buf.fast.seq_start[s] = 0u;
            } else {
                u32 sp = slots[r - 1u];
                if (s < sp) { ok = false; break; }
                if (s > sp) {
                    sm_buf.fast.seq_end[sp] = r;
                    sm_buf.fast.seq_start[s] = r;
                } else {
                    u32 pp = positions[r - 1u];
                    if (p == pp || p == 0u) { ok = false; break; }
                }
            }
            if (r + 1u == rows) sm_buf.fast.seq_end[s] = rows;
        }
        if (__syncthreads_or(ok ? 0 : 1) != 0) {
            if (tid == 0u) sm_fast_ok = 0u;
        }
        __syncthreads();
    }

    if (sm_fast_ok != 0u) {
        if (warp == 0u) {
            u32 st = (lane < seqs) ? sm_buf.fast.seq_start[lane] : 0xFFFFFFFFu;
            u32 en = (lane < seqs && st != 0xFFFFFFFFu) ? sm_buf.fast.seq_end[lane] : 0u;
            u32 n_tok = (st != 0xFFFFFFFFu) ? (en - st) : 0u;
            u32 n_chk = (n_tok > 0u) ? ((n_tok + max_toks - 1u) / max_toks) : 0u;
            u32 excl = n_chk;
#pragma unroll
            for (u32 off = 1u; off < 32u; off <<= 1u) {
                u32 up = __shfl_up_sync(0xFFFFFFFFu, excl, off);
                if (lane >= off) excl += up;
            }
            u32 total = __shfl_sync(0xFFFFFFFFu, excl, 31u);
            u32 base = excl - n_chk;
            if (lane < seqs) {
                sm_buf.fast.seq_cbase[lane] = base;
                seq_head[lane] = (n_chk > 0u) ? base : 0xFFFFFFFFu;
            }
            if (lane == 0u) {
                sm_total = total;
                if (total > max_chunks) sm_overflow = 1u;
            }
        }
        __syncthreads();
        if (sm_overflow == 0u) {
            u32 total = sm_total;
            for (u32 cid = tid; cid < total; cid += CDH_WY_THREADS) {
                u32 s = 0u;
                for (u32 j = 0u; j < seqs; j++) {
                    if (sm_buf.fast.seq_start[j] != 0xFFFFFFFFu && sm_buf.fast.seq_cbase[j] <= cid) s = j;
                }
                u32 local_c = cid - sm_buf.fast.seq_cbase[s];
                u32 st = sm_buf.fast.seq_start[s], en = sm_buf.fast.seq_end[s];
                u32 r0 = st + local_c * max_toks;
                u32 cnt = (en - r0 < max_toks) ? (en - r0) : max_toks;
                u32 action = (local_c == 0u) ? ((positions[st] == 0u) ? 2u : 1u) : 0u;
                u32 next_cid = (r0 + cnt < en) ? (cid + 1u) : 0xFFFFFFFFu;
                SlimChunkDesc64& d = descs[cid];
                for (u32 i = 0u; i < cnt; i++) d.row_idx[i] = r0 + i;
                for (u32 i = cnt; i < HH_MAX_TOKS_CAP; i++) d.row_idx[i] = r0 + cnt - 1u;
                d.cnt = cnt;
                d.action = action;
                d.dup_r = 0xFFFFFFFFu;
                d.next_cid = next_cid;
            }
            __syncthreads();
        }
        TESSERA_PDL_GO();
        if (tid == 0u) {
            u32 ov = sm_overflow;
            scan_buf[0] = ov ? 0u : sm_total;
            scan_buf[1] = ov;
            scan_buf[2] = 0u;
            scan_buf[3] = 0u;
        }
        return;
    }

    // General fallback with 32-row warp-ballot skip over non-matching slots.
    for (u32 base_s = 0u; base_s < seqs; base_s += 8u) {
        u32 seq = base_s + warp;
        if (seq < seqs) {
            u32 cursor = 0u, loaded = 0u, prev_pos = 0xFFFFFFFFu;
            u32 first_cid = 0xFFFFFFFFu, tail_cid = 0xFFFFFFFFu;
            while (cursor < rows && sm_overflow == 0u) {
                while (cursor < rows) {
                    u32 rr = cursor + lane;
                    u32 m = __ballot_sync(0xFFFFFFFFu, rr < rows && slots[rr] == seq);
                    if (m != 0u) { cursor += u32(__ffs(m) - 1); break; }
                    cursor += 32u;
                }
                if (cursor >= rows) break;

                u32 cnt = 0u, next_cur = rows, action = 0u, dup_r = 0xFFFFFFFFu, new_prev = prev_pos;
                bool fast = false;
                u32 rem = (rows - cursor < max_toks) ? (rows - cursor) : max_toks;
                if (rem > 0u) {
                    u32 sl = (lane < rem) ? slots[cursor + lane] : seq;
                    u32 po = (lane < rem) ? positions[cursor + lane] : 0u;
                    u32 prev_po = __shfl_up_sync(0xFFFFFFFFu, po, 1);
                    bool ok = (lane >= rem) ||
                        ((sl == seq) &&
                         (lane == 0u ? (loaded == 0u || (po != 0u && po != prev_pos))
                                     : (po != 0u && po != prev_po)));
                    if (__all_sync(0xFFFFFFFFu, ok ? 1 : 0)) {
                        u32 po0 = __shfl_sync(0xFFFFFFFFu, po, 0);
                        u32 po_last = __shfl_sync(0xFFFFFFFFu, po, rem - 1u);
                        if (lane < rem) sm_buf.rows[warp][lane] = cursor + lane;
                        cnt = rem;
                        next_cur = cursor + rem;
                        action = (loaded == 0u) ? ((po0 == 0u) ? 2u : 1u) : 0u;
                        dup_r = 0xFFFFFFFFu;
                        new_prev = po_last;
                        fast = true;
                    }
                }
                if (!fast) {
                    if (lane == 0u) {
                        u32 c = 0u, cur = cursor, act = 0u, ld = loaded, pv = prev_pos, dr = 0xFFFFFFFFu;
                        while (cur < rows && c < max_toks) {
                            if (slots[cur] != seq) { cur++; continue; }
                            u32 po = positions[cur];
                            if (ld == 0u) { ld = 1u; act = (po == 0u) ? 2u : 1u; }
                            else if (po == pv) {
                                if (c > 0u && dr == 0xFFFFFFFFu) break;
                                if (dr == 0xFFFFFFFFu) dr = cur;
                                sm_buf.rows[warp][c++] = cur++;
                                continue;
                            }
                            else if (po == 0u) { if (c > 0u) break; act = 2u; }
                            if (dr != 0xFFFFFFFFu) break;
                            sm_buf.rows[warp][c++] = cur++;
                            pv = po;
                        }
                        cnt = c; next_cur = cur; action = act; dup_r = dr; new_prev = pv;
                    }
                    cnt = __shfl_sync(0xFFFFFFFFu, cnt, 0);
                    next_cur = __shfl_sync(0xFFFFFFFFu, next_cur, 0);
                    action = __shfl_sync(0xFFFFFFFFu, action, 0);
                    dup_r = __shfl_sync(0xFFFFFFFFu, dup_r, 0);
                    new_prev = __shfl_sync(0xFFFFFFFFu, new_prev, 0);
                }
                __syncwarp();

                if (dup_r == 0xFFFFFFFFu && cnt == 0u) break;

                u32 cid = 0xFFFFFFFFu;
                if (lane == 0u) {
                    cid = atomicAdd(&sm_total, 1u);
                    if (cid < max_chunks) {
                        if (first_cid == 0xFFFFFFFFu) {
                            first_cid = cid;
                            seq_head[seq] = cid;
                        } else {
                            descs[tail_cid].next_cid = cid;
                        }
                        tail_cid = cid;
                        descs[cid].cnt = cnt;
                        descs[cid].action = action;
                        descs[cid].dup_r = dup_r;
                        descs[cid].next_cid = 0xFFFFFFFFu;
                    } else {
                        atomicExch(&sm_overflow, 1u);
                    }
                }
                cid = __shfl_sync(0xFFFFFFFFu, cid, 0);
                if (cid >= max_chunks) break;
                if (lane < cnt) descs[cid].row_idx[lane] = sm_buf.rows[warp][lane];
                __syncwarp();

                cursor = next_cur;
                if (dup_r == 0xFFFFFFFFu) {
                    loaded = 1u;
                    prev_pos = new_prev;
                }
            }
            if (lane == 0u && first_cid == 0xFFFFFFFFu) {
                seq_head[seq] = 0xFFFFFFFFu;
            }
        }
        __syncthreads();
    }

    TESSERA_PDL_GO();
    if (tid == 0u) {
        u32 ov = sm_overflow;
        scan_buf[0] = ov ? 0u : sm_total;
        scan_buf[1] = ov;
        scan_buf[2] = 0u;
        scan_buf[3] = 0u;
    }
}

#endif
