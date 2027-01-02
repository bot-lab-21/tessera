// Planar MXFP4 BF16 TC + SIMT gate+up+SwiGLU grouped decode helpers.
#if defined(TESSERA_CUDA) && defined(PMX4_PLANAR) && PMX4_PLANAR == 1 && \
    defined(PMX4_BF16_TC) && PMX4_BF16_TC == 1 && (!defined(PMX4_KIND) || PMX4_KIND == 3)

struct Pmx4GrpCtx {
    const mma::x_t* x; const u8 *wg, *wu; mma::y_t* out; const u32 *csg_p, *csu_p;
    u32 my_xrow, my_rid, n, k, e, count, stride, offset, col_cta, nr, tid, warp, lane;
    float lim;
};

#if defined(PMX4_K32) && PMX4_K32 == 1
// Sequential 2-col/warp wg->wu SIMT pass for nr<=2.
template <u32 NR, bool DIRECT_X>
static __device__ __forceinline__ void pmx4_b16_simt_2col(
    u32* sm_0, u32* sm_1, const u16 (*sm_x)[5120], const u64 x_off[NR], const u32 rid[NR],
    const Pmx4PlanarBase& bg, const Pmx4PlanarBase& bu, const Pmx4CsView& csg, const Pmx4CsView& csu,
    u32 row0, u32 k_blks, const Pmx4GrpCtx& c) {
    u64 q_rb = bg.q_rb, s_rb = bg.s_rb;
    bool sc_act = (c.lane < 16u), sc_hi = (c.lane >= 8u);
    u32 lb = c.lane >> 2u, n_cw = k_blks >> 5u, pt0 = 3u, pt1 = 0u, d_me = 3u, w0_all = 0u, w1_all = 0u;
    bool on_g = pmx4_cs_on(csg), on_u = pmx4_cs_on(csu), hoist = (n_cw <= 4u) && (on_g || on_u);
    auto pf_pair = [&](u32 pi, u32 b0, uint4& p0, uint4& p1, u32& t0, u32& t1) {
        bool is_up = (pi >> 1u) != 0u;
        u32 p = pi & 1u, r0 = row0 + (p << 3u), c0 = c.col_cta + (p << 3u) + (c.warp << 1u);
        const u8* qp = (is_up ? bu.q : bg.q) + (p ? (q_rb << 3u) : 0ull);
        const u8* sp = (is_up ? bu.s : bg.s) + (p ? (s_rb << 3u) : 0ull);
        u64 bo = u64(b0 + c.lane) << 4u;
        p0 = (c0 < c.n) ? pmx4_ld4(qp + bo) : make_uint4(0u, 0u, 0u, 0u);
        p1 = (c0 + 1u < c.n) ? pmx4_ld4(qp + q_rb + bo) : make_uint4(0u, 0u, 0u, 0u);
        t0 = 3u; t1 = 0u;
        if (!(hoist && (is_up ? on_u : on_g)) && sc_act && (sc_hi ? (c0 + 1u) : c0) < c.n)
            pmx4_cs_pf32(is_up ? csu : csg, sp + (sc_hi ? s_rb : 0ull), c.e, r0 + u32(sc_hi), c.stride, b0, k_blks, c.lane & 7u, t0, t1);
    };
    uint4 p0, p1; float g_save = 0.0f;
    pf_pair(0u, 0u, p0, p1, pt0, pt1);
#if defined(PMX4_CS) && PMX4_CS == 1
    if (hoist) {
        bool is_u_l = (c.lane >= 16u);
        u32 p_l = (c.lane >> 3u) & 1u, hi_l = (c.lane >> 2u) & 1u, cw_l = c.lane & 3u, d_loc = 3u;
        u32 col_l = c.col_cta + (p_l << 3u) + (c.warp << 1u) + hi_l, row_l = row0 + (p_l << 3u) + hi_l;
        const Pmx4CsView& cs_l = is_u_l ? csu : csg;
        bool v_l = (is_u_l ? on_u : on_g) && (col_l < c.n);
        if (v_l) {
            const u32* rp = pmx4_cs_rp<true>(cs_l, c.e, row_l, c.stride, k_blks);
            if (cw_l == 0u) d_loc = __ldg(rp);
            if (cw_l < n_cw) w0_all = __ldg(rp + 1u + u64(cw_l));
        }
        d_me = __shfl_sync(0xFFFFFFFFu, d_loc, c.lane & ~3u);
        if (v_l && (d_me & 3u) == 2u && cw_l < n_cw) w1_all = pmx4_cs_ovf_w(cs_l, d_me, c.stride, cw_l, k_blks);
    }
#endif
#pragma unroll 1
    for (u32 pi = 0u; pi < 4u; pi++) {
        bool is_up = (pi >> 1u) != 0u, on = is_up ? on_u : on_g;
        u32 p = pi & 1u, col0 = c.col_cta + (p << 3u) + (c.warp << 1u);
        const u8* sp = (is_up ? bu.s : bg.s) + (p ? (s_rb << 3u) : 0ull) + (sc_hi ? s_rb : 0ull);
        const Pmx4CsView& cs = is_up ? csu : csg;
        float a0[NR] = {}, a1[NR] = {};
#pragma unroll 1
        for (u32 b0 = 0u; b0 < k_blks; b0 += 32u) {
            *reinterpret_cast<uint4*>(sm_0 + (c.lane << 2u)) = p0; *reinterpret_cast<uint4*>(sm_1 + (c.lane << 2u)) = p1;
            u32 cur_pt = 0u;
#if defined(PMX4_CS) && PMX4_CS == 1
            if (hoist && on) {
                u32 cw = b0 >> 5u, grp = (pi << 3u) | (u32(sc_hi) << 2u), d = __shfl_sync(0xFFFFFFFFu, d_me, grp);
                u32 w0 = __shfl_sync(0xFFFFFFFFu, w0_all, grp + cw), w1 = __shfl_sync(0xFFFFFFFFu, w1_all, grp + cw);
                if (sc_act && (sc_hi ? (col0 + 1u) : col0) < c.n) {
                    u32 m = d & 3u, ll = c.lane & 7u, b4 = ((d >> 2u) & 0xFFu) * 0x01010101u;
                    cur_pt = (m == 3u) ? pmx4_ld1(sp + u64(b0 + (ll << 2u))) : (m == 0u) ? b4 : pmx4_cs_unpack4(b4, w0 >> (ll << 2u), w1 >> (ll << 2u));
                }
            } else
#endif
            if (sc_act) cur_pt = pmx4_cs_fin32(cs, pt0, pt1, sp, c.stride, b0, k_blks, c.lane & 7u);
            __syncwarp();
            if (b0 + 32u < k_blks) pf_pair(pi, b0 + 32u, p0, p1, pt0, pt1);
            else if (pi + 1u < 4u) pf_pair(pi + 1u, 0u, p0, p1, pt0, pt1);
#pragma unroll
            for (u32 step = 0u; step < 4u; step++) {
                u32 bi = (step << 3u) + lb, sh = (bi & 3u) << 3u, xcol = ((b0 + (step << 3u)) << 5u) + (c.lane << 3u);
                float sc0 = pmx4_e8m0((__shfl_sync(0xFFFFFFFFu, cur_pt, bi >> 2u) >> sh) & 0xFFu);
                float sc1 = pmx4_e8m0((__shfl_sync(0xFFFFFFFFu, cur_pt, 8u + (bi >> 2u)) >> sh) & 0xFFu);
                float4 xa[NR], xb[NR], w0, w1;
#pragma unroll
                for (u32 r = 0u; r < NR; r++) {
                    if constexpr (DIRECT_X) pmx4_ldg_x8(c.x + x_off[r] + xcol, xa[r], xb[r]); else pmx4_ld_x8_sm_bf16(&sm_x[r][xcol], xa[r], xb[r]);
                }
                pmx4_decode8_raw(sm_0[(step << 5u) + c.lane], w0, w1);
#pragma unroll
                for (u32 r = 0u; r < NR; r++) a0[r] = fmaf(sc0, pmx4_dot8(w0, w1, xa[r], xb[r]), a0[r]);
                pmx4_decode8_raw(sm_1[(step << 5u) + c.lane], w0, w1);
#pragma unroll
                for (u32 r = 0u; r < NR; r++) a1[r] = fmaf(sc1, pmx4_dot8(w0, w1, xa[r], xb[r]), a1[r]);
            }
            __syncwarp();
        }
#pragma unroll
        for (u32 r = 0u; r < NR; r++) {
            float v0 = pmx4_warp_sum(a0[r]), v1 = pmx4_warp_sum(a1[r]); u32 sidx = (r << 2u) + (p << 1u);
            if (!is_up) { if (c.lane == sidx) g_save = v0; if (c.lane == sidx + 1u) g_save = v1; } else {
                float g0 = __shfl_sync(0xFFFFFFFFu, g_save, sidx), g1 = __shfl_sync(0xFFFFFFFFu, g_save, sidx + 1u);
                if (c.lane == 0u) {
                    if (pi == 3u && r + 1u == NR) TESSERA_PDL_GO();
                    if (col0 < c.n) mma::store_y(c.out, u64(rid[r]) * u64(c.n) + u64(col0), pmx4_swiglu(g0, v0, c.lim));
                    if (col0 + 1u < c.n) mma::store_y(c.out, u64(rid[r]) * u64(c.n) + u64(col0 + 1u), pmx4_swiglu(g1, v1, c.lim));
                }
            }
        }
    }
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_grp_simt_b16(u16 (*sm_x)[5120], u32* sm_g, u32* sm_u, const Pmx4GrpCtx& c) {
    u32 k_blks = c.k >> 5u, k8 = c.k >> 3u, rid[NR];
    u64 x_off[NR];
    constexpr bool DIRECT_X = (NR == 1u);
#pragma unroll
    for (u32 r = 0u; r < NR; r++) {
        x_off[r] = u64(__shfl_sync(0xFFFFFFFFu, c.my_xrow, r)) * u64(c.k); rid[r] = __shfl_sync(0xFFFFFFFFu, c.my_rid, r);
        if constexpr (!DIRECT_X) {
#if !defined(X_BF16)
#pragma unroll 1
#endif
            for (u32 idx = c.tid; idx < k8; idx += PMX4_THREADS) pmx4_cp_x8_bf16(&sm_x[r][idx << 3u], c.x + x_off[r] + (idx << 3u));
        }
    }
    if constexpr (!DIRECT_X) prim::block_sync();
    u32 row0 = c.offset + c.col_cta + (c.warp << 1u);
    Pmx4PlanarBase bg = pmx4_planar_base(c.wg, c.e, row0, c.stride, k_blks), bu = pmx4_planar_base(c.wu, c.e, row0, c.stride, k_blks);
    Pmx4CsView csg = pmx4_cs_view(c.csg_p, c.count, c.stride, k_blks), csu = pmx4_cs_view(c.csu_p, c.count, c.stride, k_blks);
    pmx4_b16_simt_2col<NR, DIRECT_X>(sm_g, sm_u, sm_x, x_off, rid, bg, bu, csg, csu, row0, k_blks, c);
}
#endif

template <bool GT22 = false>
static __device__ __forceinline__ uint4 pmx4_grp_tc_ld_sc(
    const Pmx4GrpCtx& c, bool is_up, u32 d_sc, u32 b0, u32 w0_pre = 0u, bool has_w0 = false) {
    u32 k_blks = c.k >> 5u, r_sc = c.offset + c.col_cta + (c.lane >> 1u);
    Pmx4PlanarBase pb = pmx4_planar_base(is_up ? c.wu : c.wg, c.e, r_sc, c.stride, k_blks);
    return pmx4_cs_ld16_d<GT22>(pmx4_cs_view(is_up ? c.csu_p : c.csg_p, c.count, c.stride, k_blks), d_sc, pb.s, c.e, r_sc, c.stride, b0, c.lane & 1u, k_blks, w0_pre, has_w0);
}
struct Pmx4GrpTcW { const u8* q_ld; u32 d_sc; };
static __device__ __forceinline__ Pmx4GrpTcW pmx4_grp_tc_w_sel(const Pmx4GrpCtx& c, bool is_up, u32 r_q, uint4& sc4) {
    u32 k_blks = c.k >> 5u, r_sc = c.offset + c.col_cta + (c.lane >> 1u), d_sc, w0_0;
    Pmx4CsView cs = pmx4_cs_view(is_up ? c.csu_p : c.csg_p, c.count, c.stride, k_blks);
    pmx4_cs_ld_dw0(cs, c.e, r_sc, c.stride, k_blks, c.lane & 1u, d_sc, w0_0);
    sc4 = pmx4_grp_tc_ld_sc<false>(c, is_up, d_sc, 0u, w0_0, k_blks > 22u);
    return {pmx4_planar_base(is_up ? c.wu : c.wg, c.e, c.offset + c.col_cta + r_q, c.stride, k_blks).q, d_sc};
}
template <u32 X_STRIDE>
static __device__ __forceinline__ void pmx4_grp_ld_x(u16 (*sm_x)[X_STRIDE], const Pmx4GrpCtx& c, u32 k0, u32 sh) {
    u32 mask = (1u << sh) - 1u, n_chunks = c.nr << sh;
#if !defined(X_BF16)
#pragma unroll 1
#endif
    for (u32 idx = c.tid; idx < n_chunks; idx += PMX4_THREADS) {
        u32 r = idx >> sh, c8 = (idx & mask) << 3u, xrow = __shfl_sync(0xFFFFFFFFu, c.my_xrow, r);
        pmx4_cp_x8_bf16(&sm_x[r][c8 ^ ((r & 7u) << 3u)], c.x + u64(xrow) * u64(c.k) + k0 + c8);
    }
}
static __device__ __forceinline__ void pmx4_grp_tc_sc_next(
    const Pmx4GrpCtx& c, bool is_up, u32 d_sc, uint4& sc4, u32 q_idx, u32 nxt, u32& sw0, u32& sw1) {
    sw0 = (q_idx & 1u) ? sc4.z : sc4.x; sw1 = (q_idx & 1u) ? sc4.w : sc4.y;
    if ((nxt & 31u) == 0u && nxt < (c.k >> 5u)) sc4 = pmx4_grp_tc_ld_sc<true>(c, is_up, d_sc, nxt);
}
template <u32 NT>
static __device__ __forceinline__ void pmx4_grp_emit_sk2(
    float (*sm_out)[2][8][16], u32 is_up, u32 slot, u32 g, u32 t, const Pmx4GrpCtx& c, const float acc[NT][4]) {
    u32 t0 = t << 1u, rr = c.tid >> 4u, cc = c.tid & 15u;
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 base_r = ti << 3u, r_end = (c.nr > base_r) ? min(8u, c.nr - base_r) : 0u;
        if (r_end == 0u) break;
        sm_out[is_up][slot][t0][g] = acc[ti][0]; sm_out[is_up][slot][t0 + 1u][g] = acc[ti][1];
        sm_out[is_up][slot][t0][g + 8u] = acc[ti][2]; sm_out[is_up][slot][t0 + 1u][g + 8u] = acc[ti][3];
        prim::block_sync();
        if (base_r + 8u >= c.nr) TESSERA_PDL_GO();
        u32 rid = __shfl_sync(0xFFFFFFFFu, c.my_rid, base_r + min(rr, r_end - 1u));
        if (rr < r_end) {
            float gv = sm_out[0][0][rr][cc] + sm_out[0][1][rr][cc], uv = sm_out[1][0][rr][cc] + sm_out[1][1][rr][cc];
            mma::store_y(c.out, u64(rid) * u64(c.n) + u64(c.col_cta + cc), pmx4_swiglu(gv, uv, c.lim));
        }
        if (base_r + 8u < c.nr) prim::block_sync();
    }
}

template <u32 NT>
static __device__ __forceinline__ void pmx4_b16_sk2_tc(
    u16 (*sm_x)[512], uint4 (*sm_q)[8], float (*sm_out)[2][8][16], const Pmx4GrpCtx& c) {
    u32 g = c.lane >> 2u, t = c.lane & 3u, r_ld = c.lane >> 3u, b_ld = c.lane & 7u;
    u32 k_half = c.warp >> 1u, is_up = c.warp & 1u, kh8 = k_half << 3u, k_blks = c.k >> 5u;
    uint4 sc4;
    Pmx4GrpTcW w = pmx4_grp_tc_w_sel(c, is_up != 0u, r_ld, sc4);
    float acc[NT][4] = {};
    Pmx4Q8Pf pf{};
    if (kh8 < k_blks) pmx4_ld_q8(w.q_ld, u64(k_blks) << 6u, kh8 + b_ld, pf);
#pragma unroll 1
    for (u32 b0 = 0u; b0 < k_blks; b0 += 16u) {
#if defined(PMX4_K32) && PMX4_K32 == 1
        constexpr u32 nb_iter = 16u; constexpr bool active_k = true;
#else
        u32 nb_iter = min(16u, k_blks - b0); bool active_k = (kh8 < nb_iter);
#endif
        pmx4_grp_ld_x(sm_x, c, b0 << 5u, (nb_iter == 16u) ? 6u : 5u);
        if (active_k) pmx4_st_q8_swiz<true>(sm_q, r_ld, b_ld, pf);
        prim::block_sync();
        if (active_k) {
            u32 q_idx = ((b0 + kh8) >> 3u) & 3u, sw0, sw1;
            pmx4_grp_tc_sc_next(c, is_up != 0u, w.d_sc, sc4, q_idx, b0 + 16u, sw0, sw1);
            if (b0 + 16u + kh8 < k_blks) pmx4_ld_q8(w.q_ld, u64(k_blks) << 6u, b0 + 16u + kh8 + b_ld, pf);
            pmx4_run_k8_sw<NT, 512u, true>(sm_q, sm_x, k_half << 8u, sw0, sw1, q_idx >> 1u, 8u, g, t, c.nr, acc);
        }
        prim::block_sync();
    }
    pmx4_grp_emit_sk2<NT>(sm_out, is_up, k_half, g, t, c, acc);
}

#if defined(PMX4_K32) && PMX4_K32 == 1
static __device__ __forceinline__ void pmx4_b16_sk4_seq(
    u16 (*sm_x)[1024], uint4 (*sm_q)[8], float (*sm_out4)[4][8][16], const Pmx4GrpCtx& c) {
    u32 g = c.lane >> 2u, t = c.lane & 3u, r_ld = c.lane >> 3u, b_ld = c.lane & 7u, kq = c.warp, kq8 = kq << 3u, k_blks = c.k >> 5u;
    float acc_g[1][4] = {}, acc_u[1][4] = {};
    auto run_pass = [&](bool is_up, float acc[1][4]) {
        uint4 sc4;
        Pmx4GrpTcW w = pmx4_grp_tc_w_sel(c, is_up, r_ld, sc4);
        Pmx4Q8Pf pf{};
        pmx4_ld_q8(w.q_ld, u64(k_blks) << 6u, kq8 + b_ld, pf);
#pragma unroll 1
        for (u32 b0 = 0u; b0 < k_blks; b0 += 32u) {
            pmx4_grp_ld_x(sm_x, c, b0 << 5u, 7u);
            pmx4_st_q8_swiz<true>(sm_q, r_ld, b_ld, pf);
            prim::block_sync();
            u32 sw0, sw1;
            pmx4_grp_tc_sc_next(c, is_up, w.d_sc, sc4, kq, b0 + 32u, sw0, sw1);
            if (b0 + 32u < k_blks) pmx4_ld_q8(w.q_ld, u64(k_blks) << 6u, b0 + 32u + kq8 + b_ld, pf);
            pmx4_run_k8_sw<1u, 1024u, true>(sm_q, sm_x, kq << 8u, sw0, sw1, kq >> 1u, 8u, g, t, c.nr, acc);
            prim::block_sync();
        }
    };
    run_pass(false, acc_g); run_pass(true, acc_u);
    u32 t0 = t << 1u, rr = c.tid >> 4u, cc = c.tid & 15u;
    auto st = [&](u32 p, const float a[4]) {
        sm_out4[p][kq][t0][g] = a[0]; sm_out4[p][kq][t0 + 1u][g] = a[1];
        sm_out4[p][kq][t0][g + 8u] = a[2]; sm_out4[p][kq][t0 + 1u][g + 8u] = a[3];
    };
    st(0u, acc_g[0]); st(1u, acc_u[0]);
    prim::block_sync();
    TESSERA_PDL_GO();
    u32 rid = __shfl_sync(0xFFFFFFFFu, c.my_rid, min(rr, c.nr - 1u));
    if (rr < c.nr) {
        float gv = sm_out4[0][0][rr][cc] + sm_out4[0][1][rr][cc] + sm_out4[0][2][rr][cc] + sm_out4[0][3][rr][cc];
        float uv = sm_out4[1][0][rr][cc] + sm_out4[1][1][rr][cc] + sm_out4[1][2][rr][cc] + sm_out4[1][3][rr][cc];
        mma::store_y(c.out, u64(rid) * u64(c.n) + u64(c.col_cta + cc), pmx4_swiglu(gv, uv, c.lim));
    }
}
#endif

template <u32 NT>
static __device__ __forceinline__ void pmx4_b16_msp_sk2(
    u16 (*sm_x)[256], uint4 (*sm_q)[16][8], float (*sm_out)[2][8][16], const Pmx4GrpCtx& c) {
    u32 g = c.lane >> 2u, t = c.lane & 3u, k_half = c.warp >> 1u, is_up = c.warp & 1u, k_blks = c.k >> 5u;
    u32 r0 = (k_half << 3u) + (c.lane >> 3u), b_ld = c.lane & 7u;
    uint4 sc4;
    Pmx4GrpTcW w = pmx4_grp_tc_w_sel(c, is_up != 0u, r0, sc4);
    uint4 pf0 = pmx4_planar_ld_q(w.q_ld, b_ld), pf1 = pmx4_planar_ld_q(w.q_ld + (u64(k_blks) << 6u), b_ld);
    float acc[NT][4] = {};
#pragma unroll 1
    for (u32 b0 = 0u; b0 < k_blks; b0 += 8u) {
        pmx4_grp_ld_x(sm_x, c, b0 << 5u, 5u);
        sm_q[is_up][r0][b_ld ^ (r0 & 7u)] = pmx4_xpose4x4(pf0);
        sm_q[is_up][r0 + 4u][b_ld ^ ((r0 + 4u) & 7u)] = pmx4_xpose4x4(pf1);
        prim::block_sync();
        u32 nxt = b0 + 8u, q_idx = (b0 >> 3u) & 3u, hbit = q_idx >> 1u;
        u32 sw = (q_idx & 1u) ? (k_half ? sc4.w : sc4.z) : (k_half ? sc4.y : sc4.x);
        u32 sc0_w = __shfl_sync(0xFFFFFFFFu, sw, (g << 1u) | hbit), sc8_w = __shfl_sync(0xFFFFFFFFu, sw, ((g + 8u) << 1u) | hbit);
        if ((nxt & 31u) == 0u && nxt < k_blks) sc4 = pmx4_grp_tc_ld_sc<true>(c, is_up != 0u, w.d_sc, nxt);
        if (nxt < k_blks) {
            pf0 = pmx4_planar_ld_q(w.q_ld, nxt + b_ld);
            pf1 = pmx4_planar_ld_q(w.q_ld + (u64(k_blks) << 6u), nxt + b_ld);
        }
#pragma unroll 1
        for (u32 s = 0u; s < 4u; s++) {
            u32 k4 = (k_half << 2u) + s, c_sw = k4 ^ (g & 7u);
            pmx4_bf16_mma_u32<NT, 256u, true>(
                reinterpret_cast<const u32*>(&sm_q[is_up][g][c_sw])[t], reinterpret_cast<const u32*>(&sm_q[is_up][g + 8u][c_sw])[t],
                pmx4_e8m0((sc0_w >> (s << 3u)) & 0xFFu), pmx4_e8m0((sc8_w >> (s << 3u)) & 0xFFu), sm_x, k4 << 5u, g, t, c.nr, acc);
        }
        prim::block_sync();
    }
    pmx4_grp_emit_sk2<NT>(sm_out, is_up, k_half, g, t, c, acc);
}

static __device__ __forceinline__ void pmx4_grp_bf16_tc_dispatch(
    u16 (*sm_x_tc)[512], uint4 (*sm_q)[8], u16 (*sm_x_sk4)[1024], u16 (*sm_x_msp)[256], uint4 (*sm_q_msp)[16][8],
    u16 (*sm_x_s)[5120], u32* sm_g, u32* sm_u, float (*sm_out)[2][8][16], float (*sm_out4)[4][8][16], const Pmx4GrpCtx& c) {
#if defined(PMX4_K32) && PMX4_K32 == 1
    if (c.nr <= 2u && (c.k >> 5u) <= 160u) {
        if (c.nr == 1u) pmx4_grp_simt_b16<1u>(sm_x_s, sm_g, sm_u, c); else pmx4_grp_simt_b16<2u>(sm_x_s, sm_g, sm_u, c);
        return;
    }
    if (c.nr <= 8u) { pmx4_b16_sk4_seq(sm_x_sk4, sm_q, sm_out4, c); return; }
#else
    (void)sm_x_s; (void)sm_g; (void)sm_u; (void)sm_x_sk4; (void)sm_out4;
#endif
    if (c.nr <= 8u) pmx4_b16_sk2_tc<1u>(sm_x_tc, sm_q, sm_out, c);
    else if (c.nr <= 16u) pmx4_b16_sk2_tc<2u>(sm_x_tc, sm_q, sm_out, c);
    else if (c.nr <= 24u) pmx4_b16_msp_sk2<3u>(sm_x_msp, sm_q_msp, sm_out, c);
    else pmx4_b16_msp_sk2<4u>(sm_x_msp, sm_q_msp, sm_out, c);
}
#endif
