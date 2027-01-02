// Per-expert planar MXFP4 decode helpers for Pmx4Gu.
#if defined(TESSERA_CUDA) && defined(PMX4_PLANAR) && PMX4_PLANAR == 1

namespace {
static __device__ __forceinline__ void pmx4_decode8_raw(u32 q, float4& w0, float4& w1);
static __device__ __forceinline__ void pmx4_ld_x8(const mma::x_t* p, float4& a, float4& b);
static __device__ __forceinline__ void pmx4_ldg_x8(const mma::x_t* p, float4& a, float4& b);
static __device__ __forceinline__ float pmx4_dot8(float4 w0, float4 w1, float4 xa, float4 xb);
static __device__ __forceinline__ float pmx4_warp_sum(float v);
}

struct Pmx4PlanarBase { const u8 *q, *s; u64 q_rb, s_rb; };

static __device__ __forceinline__ Pmx4PlanarBase pmx4_planar_base(const u8* w, u32 e, u32 row, u32 stride, u32 k_blks) {
    u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks), exp_off = u64(e) * u64(stride) * (q_rb + s_rb);
    return {w + exp_off + u64(row) * q_rb, w + exp_off + u64(stride) * q_rb + u64(row) * s_rb, q_rb, s_rb};
}

static __device__ __forceinline__ uint4 pmx4_planar_ld_q(const u8* q_row, u32 b) {
    const u8* p = q_row + (u64(b) << 4u);
#if defined(PMX4_ALIGN16) && PMX4_ALIGN16 == 1
    return pmx4_ld4(p);
#else
    if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) return pmx4_ld4(p);
    return make_uint4(pmx4_ld_u32_ua(p), pmx4_ld_u32_ua(p + 4u), pmx4_ld_u32_ua(p + 8u), pmx4_ld_u32_ua(p + 12u));
#endif
}

struct Pmx4PlanarPf { uint4 pg, pu; u32 pd, pw0; };

static __device__ __forceinline__ void pmx4_planar_prefetch(
    const u8* qg, const u8* qu, const u8* s_me, u32 b0, u32 k_blks, u32 lane, Pmx4PlanarPf& pf, const Pmx4CsView& cs_me, u32 e, u32 row, u32 stride) {
#if defined(PMX4_K32) && PMX4_K32 == 1
    pf.pg = pmx4_ld4(qg + (u64(b0 + lane) << 4u)); pf.pu = pmx4_ld4(qu + (u64(b0 + lane) << 4u));
#else
    u32 b = b0 + lane;
    pf.pg = (b < k_blks) ? pmx4_planar_ld_q(qg, b) : make_uint4(0u, 0u, 0u, 0u);
    pf.pu = (b < k_blks) ? pmx4_planar_ld_q(qu, b) : make_uint4(0u, 0u, 0u, 0u);
#endif
    pf.pd = 3u; pf.pw0 = 0u;
    if (lane < 16u) pmx4_cs_pf32(cs_me, s_me, e, row, stride, b0, k_blks, lane & 7u, pf.pd, pf.pw0);
}
static __device__ __forceinline__ void pmx4_planar_stage(
    u32* sm_g, u32* sm_u, u32 lane, const Pmx4PlanarPf& pf, const Pmx4CsView& cs_me, const u8* s_me, u32 stride, u32 b0, u32 k_blks) {
    *reinterpret_cast<uint4*>(sm_g + (lane << 2u)) = pf.pg; *reinterpret_cast<uint4*>(sm_u + (lane << 2u)) = pf.pu;
    if (lane < 16u) {
        u32 sc = pmx4_cs_fin32(cs_me, pf.pd, pf.pw0, s_me, stride, b0, k_blks, lane & 7u);
        if (lane < 8u) sm_g[128u + lane] = sc; else sm_u[120u + lane] = sc;
    }
}

template <u32 NR, typename LoadXFn>
static __device__ __forceinline__ void pmx4_planar_accum_pair(
    float acc0[NR], float acc1[NR], u32 q0, u32 q1, float sc0, float sc1, u32 col, LoadXFn&& load_x) {
    float4 w0, w1;
    if constexpr (NR == 1u) {
        float4 xa, xb; load_x(0u, col, xa, xb);
        pmx4_decode8_raw(q0, w0, w1); acc0[0] = fmaf(sc0, pmx4_dot8(w0, w1, xa, xb), acc0[0]);
        pmx4_decode8_raw(q1, w0, w1); acc1[0] = fmaf(sc1, pmx4_dot8(w0, w1, xa, xb), acc1[0]);
    } else {
        pmx4_decode8_raw(q0, w0, w1);
#pragma unroll
        for (u32 r = 0u; r < NR; r++) { float4 xa, xb; load_x(r, col, xa, xb); acc0[r] = fmaf(sc0, pmx4_dot8(w0, w1, xa, xb), acc0[r]); }
        pmx4_decode8_raw(q1, w0, w1);
#pragma unroll
        for (u32 r = 0u; r < NR; r++) { float4 xa, xb; load_x(r, col, xa, xb); acc1[r] = fmaf(sc1, pmx4_dot8(w0, w1, xa, xb), acc1[r]); }
    }
}

template <u32 NR, bool ALIGNED, bool UNROLL>
static __device__ __forceinline__ void pmx4_planar_steps(
    float acc_g[NR], float acc_u[NR], const u32* sm_g, const u32* sm_u, const mma::x_t* x, const u64* x_off, u32 b0, u32 nb, u32 lane) {
    const u8 *s8_g = reinterpret_cast<const u8*>(sm_g + 128u), *s8_u = reinterpret_cast<const u8*>(sm_u + 128u);
    u32 lb = lane >> 2u;
    if constexpr (ALIGNED) (void)nb;
    pmx4_for<4u, UNROLL>([&](u32 step) {
        u32 bi = (step << 3u) + lb;
        if constexpr (!ALIGNED) { if (bi >= nb) return; }
        u32 col = ((b0 + (step << 3u)) << 5u) + (lane << 3u);
        pmx4_planar_accum_pair<NR>(acc_g, acc_u, sm_g[(step << 5u) + lane], sm_u[(step << 5u) + lane],
            pmx4_e8m0(s8_g[bi]), pmx4_e8m0(s8_u[bi]), col,
            [&](u32 r, u32 c, float4& xa, float4& xb) { pmx4_ldg_x8(x + x_off[r] + c, xa, xb); });
    });
}

template <u32 NR, bool GROUPED>
static __device__ __forceinline__ void pmx4_planar_row(
    float acc_g[NR], float acc_u[NR], u32* sm_g, u32* sm_u, const mma::x_t* x, const u64* x_off, const u8* qg, const u8* qu,
    const u8* s_me, u64 q_rb, u64 s_rb, bool has_next, u32 k_blks, u32 lane, Pmx4PlanarPf& pf, const Pmx4CsView& cs_me, u32 e, u32 row, u32 stride) {
#pragma unroll
    for (u32 r = 0u; r < NR; r++) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }
#if defined(PMX4_K32) && PMX4_K32 == 1
    constexpr bool ALIGNED = true;
#else
    constexpr bool ALIGNED = false;
#endif
#pragma unroll 1
    for (u32 b0 = 0u; b0 < k_blks; b0 += 32u) {
        pmx4_planar_stage(sm_g, sm_u, lane, pf, cs_me, s_me, stride, b0, k_blks);
        __syncwarp();
        bool next_b = (b0 + 32u < k_blks);
        if constexpr (!GROUPED) {
            (void)q_rb; (void)s_rb; (void)has_next;
            if (next_b) pmx4_planar_prefetch(qg, qu, s_me, b0 + 32u, k_blks, lane, pf, cs_me, e, row, stride);
        } else if (next_b || has_next) {
            pmx4_planar_prefetch(next_b ? qg : (qg + q_rb), next_b ? qu : (qu + q_rb), next_b ? s_me : (s_me + s_rb),
                next_b ? (b0 + 32u) : 0u, k_blks, lane, pf, cs_me, e, next_b ? row : (row + 1u), stride);
        }
        pmx4_planar_steps<NR, ALIGNED, (!GROUPED || NR == 1u)>(acc_g, acc_u, sm_g, sm_u, x, x_off, b0, ALIGNED ? 32u : min(32u, k_blks - b0), lane);
        __syncwarp();
    }
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_gu_accum_planar(
    float acc_g[NR], float acc_u[NR], u32* sm_g, u32* sm_u, const mma::x_t* x, const u64 x_off[NR], const u8* wg, const u8* wu,
    u32 e, u32 row, u32 count, u32 stride, u32 k, u32 lane, const u32* csg_p, const u32* csu_p) {
    u32 k_blks = k >> 5u;
    Pmx4PlanarBase bg = pmx4_planar_base(wg, e, row, stride, k_blks), bu = pmx4_planar_base(wu, e, row, stride, k_blks);
    const u8* s_me = (lane < 8u) ? bg.s : bu.s;
    Pmx4CsView cs_me = pmx4_cs_view((lane < 8u) ? csg_p : csu_p, count, stride, k_blks);
#if defined(PMX4_K32) && PMX4_K32 == 1 && defined(PMX4_CS) && PMX4_CS == 1
    u32 n_cw = k_blks >> 5u;
    if (n_cw <= 8u && (csg_p != nullptr || csu_p != nullptr)) {
#pragma unroll
        for (u32 r = 0u; r < NR; r++) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }
        bool is_u = (lane >= 8u), on = pmx4_cs_on(cs_me);
        u32 ll = lane & 7u, d_loc = 3u, w0_all = 0u, w1_all = 0u;
        uint4 pg = pmx4_ld4(bg.q + (u64(lane) << 4u)), pu = pmx4_ld4(bu.q + (u64(lane) << 4u));
        if (lane < 16u && on) {
            const u32* rp = pmx4_cs_rp<true>(cs_me, e, row, stride, k_blks);
            if (ll == 0u) d_loc = __ldg(rp);
            if (ll < n_cw) w0_all = __ldg(rp + 1u + u64(ll));
        }
        u32 d_me = __shfl_sync(0xFFFFFFFFu, d_loc, is_u ? 8u : 0u);
        if (lane < 16u && on && (d_me & 3u) == 2u && ll < n_cw) w1_all = pmx4_cs_ovf_w(cs_me, d_me, stride, ll, k_blks);
#pragma unroll 1
        for (u32 b0 = 0u; b0 < k_blks; b0 += 32u) {
            u32 cw = b0 >> 5u;
            *reinterpret_cast<uint4*>(sm_g + (lane << 2u)) = pg; *reinterpret_cast<uint4*>(sm_u + (lane << 2u)) = pu;
            u32 w0 = __shfl_sync(0xFFFFFFFFu, w0_all, (is_u ? 8u : 0u) + cw), w1 = __shfl_sync(0xFFFFFFFFu, w1_all, (is_u ? 8u : 0u) + cw);
            if (lane < 16u) {
                u32 mode = d_me & 3u, sc = (!on || mode == 3u) ? pmx4_ld1(s_me + u64(b0 + (ll << 2u)))
                    : (mode == 0u) ? (((d_me >> 2u) & 0xFFu) * 0x01010101u)
                    : pmx4_cs_unpack4(((d_me >> 2u) & 0xFFu) * 0x01010101u, w0 >> (ll << 2u), w1 >> (ll << 2u));
                if (!is_u) sm_g[128u + ll] = sc; else sm_u[128u + ll] = sc;
            }
            __syncwarp();
            if (b0 + 32u < k_blks) { pg = pmx4_ld4(bg.q + (u64(b0 + 32u + lane) << 4u)); pu = pmx4_ld4(bu.q + (u64(b0 + 32u + lane) << 4u)); }
            pmx4_planar_steps<NR, true, true>(acc_g, acc_u, sm_g, sm_u, x, x_off, b0, 32u, lane);
            __syncwarp();
        }
        return;
    }
#endif
    Pmx4PlanarPf pf{};
    pmx4_planar_prefetch(bg.q, bu.q, s_me, 0u, k_blks, lane, pf, cs_me, e, row, stride);
    pmx4_planar_row<NR, false>(acc_g, acc_u, sm_g, sm_u, x, x_off, bg.q, bu.q, s_me, bg.q_rb, bg.s_rb, false, k_blks, lane, pf, cs_me, e, row, stride);
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_grp_finish_planar(
    u32* sm_g, u32* sm_u, float (*sm_out)[16], const u64* sm_xoff, const mma::x_t* x, const u8* wg, const u8* wu,
    u32 k, u32 e, u32 row0, u32 count, u32 stride, float lim, u32 nc, u32 warp, u32 lane, const u32* csg_p, const u32* csu_p) {
    u32 k_blks = k >> 5u;
    Pmx4PlanarBase bg = pmx4_planar_base(wg, e, row0, stride, k_blks), bu = pmx4_planar_base(wu, e, row0, stride, k_blks);
    const u8 *qg = bg.q, *qu = bu.q, *s_me = (lane < 8u) ? bg.s : bu.s;
    u64 q_rb = bg.q_rb, s_rb = bg.s_rb;
    Pmx4PlanarPf pf{};
    Pmx4CsView cs_me = pmx4_cs_view((lane < 8u) ? csg_p : csu_p, count, stride, k_blks);
    pmx4_planar_prefetch(qg, qu, s_me, 0u, k_blks, lane, pf, cs_me, e, row0, stride);
#pragma unroll 1
    for (u32 c = 0u; c < nc; c++) {
        float acc_g[NR], acc_u[NR];
        pmx4_planar_row<NR, true>(acc_g, acc_u, sm_g, sm_u, x, sm_xoff, qg, qu, s_me, q_rb, s_rb, c + 1u < nc, k_blks, lane, pf, cs_me, e, row0 + c, stride);
        qg += q_rb; qu += q_rb; s_me += s_rb;
        u32 oc = (warp << 2u) + c;
#pragma unroll
        for (u32 r = 0u; r < NR; r++) {
            float g = pmx4_warp_sum(acc_g[r]), u = pmx4_warp_sum(acc_u[r]);
            if (lane == 0u) sm_out[r][oc] = pmx4_swiglu(g, u, lim);
        }
    }
}

struct Pmx4PairPf { uint4 q0, q1; u32 sc; };

static __device__ __forceinline__ void pmx4_planar_ld_pair_d(
    const u8* q_ptr, const u8* s_ptr, u32 k_blks, u32 lane, Pmx4PairPf& pf, const Pmx4CsView& cs,
    u32 d0, u32 d1) {
    u32 n_q = k_blks << 1u, n_s = k_blks >> 1u;
    pf.q0 = (lane < n_q) ? pmx4_ld4(q_ptr + (u64(lane) << 4u)) : make_uint4(0u, 0u, 0u, 0u);
    pf.q1 = (lane + 32u < n_q) ? pmx4_ld4(q_ptr + (u64(lane + 32u) << 4u)) : make_uint4(0u, 0u, 0u, 0u);
    if (pmx4_cs_on(cs)) {
        pf.sc = (lane < k_blks) ? (pmx4_cs_byte(cs, d0, s_ptr, lane) | (pmx4_cs_byte(cs, d1, s_ptr + k_blks, lane) << 8u)) : 0u;
        return;
    }
    u32 sw = (lane < n_s) ? pmx4_ld1(s_ptr + (u64(lane) << 2u)) : 0u, j1 = k_blks + lane;
    u32 b0 = (__shfl_sync(0xFFFFFFFFu, sw, lane >> 2u) >> ((lane & 3u) << 3u)) & 0xFFu;
    u32 b1 = (__shfl_sync(0xFFFFFFFFu, sw, j1 >> 2u) >> ((j1 & 3u) << 3u)) & 0xFFu;
    pf.sc = (lane < k_blks) ? (b0 | (b1 << 8u)) : 0u;
}

static __device__ __forceinline__ void pmx4_planar_ld_pair(
    const u8* q_ptr, const u8* s_ptr, u32 k_blks, u32 lane, Pmx4PairPf& pf, const Pmx4CsView& cs,
    u32 e, u32 row, u32 stride) {
    u32 d0 = pmx4_cs_desc_in(cs, e, row, stride), d1 = pmx4_cs_desc_in(cs, e, row + 1u, stride);
    pmx4_planar_ld_pair_d(q_ptr, s_ptr, k_blks, lane, pf, cs, d0, d1);
}

static __device__ __forceinline__ void pmx4_planar_st_pair(u32* sm, u32 k_blks, u32 lane, const Pmx4PairPf& pf) {
    *reinterpret_cast<uint4*>(sm + (lane << 2u)) = pf.q0;
    if (lane + 32u < (k_blks << 1u)) *reinterpret_cast<uint4*>(sm + ((lane + 32u) << 2u)) = pf.q1;
}

template <u32 NR, bool UNROLL, typename LoadXFn>
static __device__ __forceinline__ void pmx4_planar_dot_pair(
    float acc0[NR], float acc1[NR], const u32* sm, u32 sc_reg, u32 k_blks, u32 lane, LoadXFn&& load_x) {
    u32 lb = lane >> 2u, q_str = k_blks << 2u;
    pmx4_for<2u, UNROLL>([&](u32 step) {
        u32 bi = (step << 3u) + lb;
        u32 scp = __shfl_sync(0xFFFFFFFFu, sc_reg, bi);
        if (bi >= k_blks) return;
        u32 qi = (step << 5u) + lane, col = (step << 8u) + (lane << 3u);
        pmx4_planar_accum_pair<NR>(acc0, acc1, sm[qi], sm[q_str + qi], pmx4_e8m0(scp & 0xFFu),
                                   pmx4_e8m0(scp >> 8u), col, load_x);
    });
    if (k_blks > 16u) {
        u32 bi = 16u + ((lane & 7u) >> 2u);
        u32 scp = __shfl_sync(0xFFFFFFFFu, sc_reg, bi);
        if (lane < 16u && bi < k_blks) {
            u32 is_r1 = lane >> 3u, sub = lane & 3u, col = (bi << 5u) + (sub << 3u);
            float sc = pmx4_e8m0(is_r1 ? (scp >> 8u) : (scp & 0xFFu));
            float4 wa, wb;
            pmx4_decode8_raw(sm[(is_r1 ? q_str : 0u) + (bi << 2u) + sub], wa, wb);
#pragma unroll
            for (u32 r = 0u; r < NR; r++) {
                float4 xa, xb; load_x(r, col, xa, xb);
                float d = sc * pmx4_dot8(wa, wb, xa, xb);
                if (is_r1) acc1[r] += d; else acc0[r] += d;
            }
        }
    }
}

#if defined(PMX4_K64) && PMX4_K64 == 1
#if defined(PMX4_CS) && PMX4_CS == 1
static __device__ __forceinline__ void pmx4_k64_pf_cs(
    const u32* cs_p, u32 count, u32 stride, u32 k_blks, u32 e, u32 row0, u32 n_rows, u32 lane,
    u32& d, u32& b0_w, u32& b1_w) {
    (void)count; d = 3u; b0_w = 0u; b1_w = 0u;
    if (cs_p == nullptr || lane >= n_rows) return;
    u32 nw = pmx4_cs_nw(k_blks), rw = (k_blks <= 22u) ? 1u : (1u + nw);
    const u32* rp = cs_p + (u64(e) * u64(stride) + u64(row0 + lane)) * u64(rw);
    d = __ldg(rp);
    if (k_blks > 22u) { b0_w = __ldg(rp + 1u); if (nw > 1u) b1_w = __ldg(rp + 2u); }
}

static __device__ __forceinline__ void pmx4_k64_unpack_cs(
    u8* sm_s, u32 row_st, const u8* sp, u32 n_rows, u32 k_blks, u32 lane, const u32* cs_p,
    u32 count, u32 stride, u32 d, u32 b0_w, u32 b1_w) {
    u32 o0 = 0u, o1 = 0u;
    if (lane < n_rows) {
        u32 mode = d & 3u;
        if (mode == 0u) { b0_w = 0u; b1_w = 0u; }
        else if (k_blks <= 22u) {
            if (mode == 1u) { b0_w = d >> 10u; b1_w = 0u; }
            else if (mode == 2u) { uint2 ov = pmx4_cs_ovf2(cs_p, count, stride, d); b0_w = ov.x; o0 = ov.y; }
        } else if (mode == 2u) {
            u32 nw = pmx4_cs_nw(k_blks);
            const u32* op = pmx4_cs_ovf_p(cs_p, count, stride, 1u + nw) + u64(d >> 10u) * u64(nw);
            o0 = __ldg(op); if (nw > 1u) o1 = __ldg(op + 1ull);
        }
    }
    u32 n4 = (k_blks + 3u) >> 2u, j = lane & 15u;
#pragma unroll 1
    for (u32 r0 = 0u; r0 < n_rows; r0 += 2u) {
        u32 r = r0 + (lane >> 4u);
        u32 dr = __shfl_sync(0xFFFFFFFFu, d, r), b0r = __shfl_sync(0xFFFFFFFFu, b0_w, r);
        u32 b1r = __shfl_sync(0xFFFFFFFFu, b1_w, r), o0r = __shfl_sync(0xFFFFFFFFu, o0, r);
        u32 o1r = __shfl_sync(0xFFFFFFFFu, o1, r);
        if (r < n_rows && j < n4) {
            u32 v = ((dr & 3u) == 3u)
                        ? pmx4_cs_ld4_tail(sp + u64(r) * u64(k_blks), j << 2u, k_blks, 0u)
                        : pmx4_cs_unpack4(((dr >> 2u) & 0xFFu) * 0x01010101u,
                                          ((j < 8u) ? b0r : b1r) >> ((j & 7u) << 2u),
                                          ((j < 8u) ? o0r : o1r) >> ((j & 7u) << 2u));
            *reinterpret_cast<u32*>(sm_s + r * row_st + (j << 2u)) = v;
        }
    }
    __syncwarp();
}
#endif

static __device__ __forceinline__ void pmx4_k64_stage_raw(u8* sm_s, u32 row_st, const u8* sp, u32 n_rows, u32 k_blks, u32 lane) {
    u32 n4 = (k_blks + 3u) >> 2u;
#pragma unroll 1
    for (u32 r0 = 0u; r0 < n_rows; r0 += 2u) {
        u32 r = r0 + (lane >> 4u), j = lane & 15u;
        if (r < n_rows && j < n4) *reinterpret_cast<u32*>(sm_s + r * row_st + (j << 2u)) = pmx4_cs_ld4_tail(sp + u64(r) * u64(k_blks), j << 2u, k_blks, 0u);
    }
    __syncwarp();
}

template <u32 NR, bool UNROLL, typename LoadXFn>
static __device__ __forceinline__ void pmx4_planar_pair_k64(
    float acc0[NR], float acc1[NR], u32* sm, const u8* s0, const u8* s1, const u8* qp, const u8* qp_next, u64 q_rb, u32 k_blks, u32 lane, uint4& pf_q, LoadXFn&& load_x) {
    u32 lb = lane >> 2u;
#pragma unroll 1
    for (u32 b0 = 0u; b0 < k_blks; b0 += 16u) {
        u32 nb = min(16u, k_blks - b0);
        *reinterpret_cast<uint4*>(sm + (lane << 2u)) = pf_q;
        __syncwarp();
        bool next_b = (b0 + 16u < k_blks);
        if (next_b || qp_next != nullptr) {
            u32 nb0 = next_b ? (b0 + 16u) : 0u, nnb = min(16u, k_blks - nb0), bi = lane & 15u;
            const u8* nqp = next_b ? qp : qp_next;
            pf_q = (bi < nnb) ? pmx4_planar_ld_q((lane >> 4u) ? (nqp + q_rb) : nqp, nb0 + bi) : make_uint4(0u, 0u, 0u, 0u);
        }
        pmx4_for<2u, UNROLL>([&](u32 step) {
            u32 bi = (step << 3u) + lb;
            if (bi >= nb) return;
            u32 qi = (step << 5u) + lane, col = ((b0 + (step << 3u)) << 5u) + (lane << 3u);
            pmx4_planar_accum_pair<NR>(acc0, acc1, sm[qi], sm[64u + qi], pmx4_e8m0(s0[b0 + bi]), pmx4_e8m0(s1[b0 + bi]), col, load_x);
        });
        __syncwarp();
    }
}
#elif !defined(PMX4_K18) || PMX4_K18 == 0
struct Pmx4PairTilePf { uint4 q; u32 s; };
static __device__ __forceinline__ void pmx4_pair_tile_pf(
    const u8* qp, const u8* s_me, u64 q_rb, u32 b0, u32 nb, u32 k_blks, u32 lane, Pmx4PairTilePf& pf, const u32* cs_p, u32 count, u32 e, u32 row_me, u32 stride) {
    u32 bi = lane & 15u;
    pf.q = (bi < nb) ? pmx4_planar_ld_q((lane >> 4u) ? (qp + q_rb) : qp, b0 + bi) : make_uint4(0u, 0u, 0u, 0u);
    pf.s = (lane < 8u) ? pmx4_cs_ld32(pmx4_cs_view(cs_p, count, stride, k_blks), s_me, e, row_me, stride, b0 & ~31u, k_blks, ((b0 & 16u) >> 2u) + (lane & 3u)) : 0u;
}
template <u32 NR, bool UNROLL, typename LoadXFn>
static __device__ __forceinline__ void pmx4_planar_pair_tiled(
    float acc0[NR], float acc1[NR], u32* sm, const u8* qp, const u8* s_me, u64 q_rb, u64 s_rb, bool has_next, u32 k_blks, u32 lane,
    Pmx4PairTilePf& pf, LoadXFn&& load_x, const u32* cs_p, u32 count, u32 e, u32 row_me, u32 stride) {
    const u8* s8 = reinterpret_cast<const u8*>(sm + 144u);
    u32 lb = lane >> 2u;
#pragma unroll 1
    for (u32 b0 = 0u; b0 < k_blks; b0 += 16u) {
        u32 nb = min(16u, k_blks - b0);
        *reinterpret_cast<uint4*>(sm + (lane << 2u)) = pf.q;
        if (lane < 8u) sm[144u + lane] = pf.s;
        __syncwarp();
        bool next_b = (b0 + 16u < k_blks);
        if (next_b || has_next) {
            u32 nb0 = next_b ? (b0 + 16u) : 0u, nrow = next_b ? row_me : (row_me + 2u);
            pmx4_pair_tile_pf(next_b ? qp : (qp + (q_rb << 1u)), next_b ? s_me : (s_me + (s_rb << 1u)), q_rb, nb0, min(16u, k_blks - nb0), k_blks, lane, pf, cs_p, count, e, nrow, stride);
        }
        pmx4_for<2u, UNROLL>([&](u32 step) {
            u32 bi = (step << 3u) + lb;
            if (bi >= nb) return;
            u32 qi = (step << 5u) + lane, col = ((b0 + (step << 3u)) << 5u) + (lane << 3u);
            pmx4_planar_accum_pair<NR>(acc0, acc1, sm[qi], sm[64u + qi], pmx4_e8m0(s8[bi]), pmx4_e8m0(s8[16u + bi]), col, load_x);
        });
        __syncwarp();
    }
}
#endif

template <u32 NR>
static __device__ __forceinline__ void pmx4_dgrp_pair_out(
    const float acc0[NR], const float acc1[NR], float (*sm_out)[64], const float* sm_gw,
    u32 warp, u32 p, u32 lane) {
#pragma unroll
    for (u32 r = 0u; r < NR; r++) {
        float s0 = pmx4_warp_sum(acc0[r]), s1 = pmx4_warp_sum(acc1[r]);
        if (lane == 0u) { u32 oc = (warp << 4u) + (p << 1u); sm_out[r][oc] = s0 * sm_gw[r]; sm_out[r][oc + 1u] = s1 * sm_gw[r]; }
    }
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_dgrp_planar(
    u32* sm, u8* sm_s, const mma::x_t (*sm_x)[576], float (*sm_out)[64], const float* sm_gw,
    const u64* sm_xoff, const mma::x_t* x, const u8* w, u32 k, u32 e, u32 row0, u32 count,
    u32 stride, u32 k_blks, u32 np, u32 warp, u32 lane, const u32* cs_p) {
    if (np == 0u) return;
    u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks), exp_off = u64(e) * u64(stride) * (q_rb + s_rb);
    const u8 *qp = w + exp_off + u64(row0) * q_rb, *sp = w + exp_off + u64(stride) * q_rb + u64(row0) * s_rb;
#if defined(PMX4_K18) && PMX4_K18 == 1
    (void)sm_s; (void)sm_xoff; (void)x; (void)k;
    Pmx4CsView cs = pmx4_cs_view(cs_p, count, stride, k_blks);
    Pmx4PairPf pf{};
    pmx4_planar_ld_pair(qp, sp, k_blks, lane, pf, cs, e, row0, stride);
#pragma unroll 1
    for (u32 p = 0u; p < np; p++) {
        pmx4_planar_st_pair(sm, k_blks, lane, pf);
        u32 cur_sc = pf.sc;
        __syncwarp();
        if (p + 1u < np) pmx4_planar_ld_pair(qp + (q_rb << 1u), sp + (s_rb << 1u), k_blks, lane, pf, cs, e, row0 + ((p + 1u) << 1u), stride);
        qp += q_rb << 1u; sp += s_rb << 1u;
        float acc0[NR] = {}, acc1[NR] = {};
        pmx4_planar_dot_pair<NR, (NR == 1u)>(acc0, acc1, sm, cur_sc, k_blks, lane, [&](u32 r, u32 col, float4& xa, float4& xb) { pmx4_ld_x8(&sm_x[r][col], xa, xb); });
        pmx4_dgrp_pair_out<NR>(acc0, acc1, sm_out, sm_gw, warp, p, lane);
        __syncwarp();
    }
#elif defined(PMX4_K64) && PMX4_K64 == 1
    (void)sm_x; (void)k;
    u32 n_rows = np << 1u, bi = lane & 15u, nb0 = min(16u, k_blks);
    uint4 pf_q = (bi < nb0) ? pmx4_planar_ld_q((lane >> 4u) ? (qp + q_rb) : qp, bi) : make_uint4(0u, 0u, 0u, 0u);
#if defined(PMX4_CS) && PMX4_CS == 1
    if (cs_p != nullptr) {
        u32 d_w = 3u, b0_w = 0u, b1_w = 0u;
        pmx4_k64_pf_cs(cs_p, count, stride, k_blks, e, row0, n_rows, lane, d_w, b0_w, b1_w);
        pmx4_k64_unpack_cs(sm_s, 68u, sp, n_rows, k_blks, lane, cs_p, count, stride, d_w, b0_w, b1_w);
    } else
#else
    (void)cs_p; (void)count;
#endif
    { pmx4_k64_stage_raw(sm_s, 68u, sp, n_rows, k_blks, lane); }
#pragma unroll 1
    for (u32 p = 0u; p < np; p++) {
        float acc0[NR] = {}, acc1[NR] = {};
        const u8 *s0 = sm_s + (p << 1u) * 68u, *nqp = (p + 1u < np) ? (qp + (q_rb << 1u)) : nullptr;
        pmx4_planar_pair_k64<NR, (NR == 1u)>(
            acc0, acc1, sm, s0, s0 + 68u, qp, nqp, q_rb, k_blks, lane, pf_q,
            [&](u32 r, u32 col, float4& xa, float4& xb) { pmx4_ldg_x8(x + sm_xoff[r] + col, xa, xb); });
        qp += q_rb << 1u;
        pmx4_dgrp_pair_out<NR>(acc0, acc1, sm_out, sm_gw, warp, p, lane);
    }
#else
    (void)sm_s; (void)sm_x; (void)k;
    bool s_r1 = (lane & 4u) != 0u;
    u32 row_me = row0 + u32(s_r1);
    const u8* s_me = sp + (s_r1 ? s_rb : 0ull);
    Pmx4PairTilePf pf{};
    pmx4_pair_tile_pf(qp, s_me, q_rb, 0u, min(16u, k_blks), k_blks, lane, pf, cs_p, count, e, row_me, stride);
#pragma unroll 1
    for (u32 p = 0u; p < np; p++) {
        float acc0[NR] = {}, acc1[NR] = {};
        pmx4_planar_pair_tiled<NR, (NR == 1u)>(
            acc0, acc1, sm, qp, s_me, q_rb, s_rb, p + 1u < np, k_blks, lane, pf,
            [&](u32 r, u32 col, float4& xa, float4& xb) { pmx4_ldg_x8(x + sm_xoff[r] + col, xa, xb); },
            cs_p, count, e, row_me, stride);
        qp += q_rb << 1u; s_me += s_rb << 1u; row_me += 2u;
        pmx4_dgrp_pair_out<NR>(acc0, acc1, sm_out, sm_gw, warp, p, lane);
    }
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
static __device__ __forceinline__ void pmx4_red_bf16_v4(u16* dst, u32 p0, u32 p1, u32 p2, u32 p3) {
    if ((reinterpret_cast<u64>(dst) & 15ull) == 0ull) {
        asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1,%2,%3,%4};" :: "l"(dst), "r"(p0), "r"(p1), "r"(p2), "r"(p3) : "memory");
    } else {
        asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst), "r"(p0) : "memory"); asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + 2u), "r"(p1) : "memory");
        asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + 4u), "r"(p2) : "memory"); asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + 6u), "r"(p3) : "memory");
    }
}
static __device__ __forceinline__ void pmx4_red_f32_v4(float* dst, float v0, float v1, float v2, float v3) {
    if ((reinterpret_cast<u64>(dst) & 15ull) == 0ull) {
        asm volatile("red.global.v4.f32.add [%0], {%1,%2,%3,%4};" :: "l"(dst), "f"(v0), "f"(v1), "f"(v2), "f"(v3) : "memory");
    } else {
        asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst), "f"(v0) : "memory"); asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst + 1u), "f"(v1) : "memory");
        asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst + 2u), "f"(v2) : "memory"); asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst + 3u), "f"(v3) : "memory");
    }
}
#endif

static __device__ __forceinline__ void pmx4_red16(mma::y_t* out, u64 base, float v, u32 nc, u32 lane) {
    u32 c = lane >> 1u;
#if defined(Y_BF16)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    u32 p0 = mma::f32x2_to_bf16x2(v, __shfl_down_sync(0xFFFFFFFFu, v, 2u));
    u32 p1 = __shfl_down_sync(0xFFFFFFFFu, p0, 4u), p2 = __shfl_down_sync(0xFFFFFFFFu, p0, 8u), p3 = __shfl_down_sync(0xFFFFFFFFu, p1, 8u);
    if ((lane & 15u) == 0u && c < nc) pmx4_red_bf16_v4(reinterpret_cast<u16*>(out) + base + u64(c), p0, p1, p2, p3);
#else
    if ((lane & 1u) == 0u && c < nc) mma::store_y(out, base + u64(c), v);
#endif
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float v1 = __shfl_down_sync(0xFFFFFFFFu, v, 2u), v2 = __shfl_down_sync(0xFFFFFFFFu, v, 4u), v3 = __shfl_down_sync(0xFFFFFFFFu, v, 6u);
    if ((lane & 7u) == 0u && c < nc) pmx4_red_f32_v4(reinterpret_cast<float*>(out) + base + u64(c), v, v1, v2, v3);
#else
    if ((lane & 1u) == 0u && c < nc) asm volatile("red.global.add.f32 [%0], %1;" :: "l"(reinterpret_cast<float*>(out) + base + u64(c)), "f"(v) : "memory");
#endif
}

static __device__ __forceinline__ uint4 pmx4_xpose4x4(uint4 v) {
    u32 t0 = __byte_perm(v.x, v.y, 0x5140u), t1 = __byte_perm(v.x, v.y, 0x7362u);
    u32 t2 = __byte_perm(v.z, v.w, 0x5140u), t3 = __byte_perm(v.z, v.w, 0x7362u);
    return make_uint4(__byte_perm(t0, t2, 0x5410u), __byte_perm(t0, t2, 0x7632u),
                      __byte_perm(t1, t3, 0x5410u), __byte_perm(t1, t3, 0x7632u));
}

template <bool XPOSE = false>
static __device__ __forceinline__ void pmx4_dgrp_ld_w(
    uint4* sm_q, u8* sm_s, const u8* w, u32 k_blks, u32 e, u32 row0, u32 count, u32 stride, u32 nc, u32 lane, const u32* cs_p) {
    Pmx4PlanarBase bw = pmx4_planar_base(w, e, row0, stride, k_blks);
    u32 n_qv4 = nc * k_blks, n_sv4 = n_qv4 >> 4u;
    Pmx4CsView cs = pmx4_cs_view(cs_p, count, stride, k_blks);
    u32 d = (pmx4_cs_on(cs) && lane < nc) ? pmx4_cs_desc_in(cs, e, row0 + lane, stride) : 0u;
    uint4 sv = (!pmx4_cs_on(cs) && lane < n_sv4) ? pmx4_planar_ld_q(bw.s, lane) : make_uint4(0u, 0u, 0u, 0u);
    auto put_s = [&]() {
        if (pmx4_cs_on(cs)) { if (lane < nc) pmx4_cs_row(cs, d, bw.s + u64(lane) * u64(k_blks), sm_s + lane * k_blks, k_blks); }
        else if (lane < n_sv4) *reinterpret_cast<uint4*>(sm_s + (lane << 4u)) = sv;
    };
    auto st = [&](u32 idx, uint4 v) { sm_q[idx] = XPOSE ? pmx4_xpose4x4(v) : v; };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
    if (nc == 16u && k_blks == 18u) {
        uint4 v[9];
        pmx4_for<9u, true>([&](u32 j) { v[j] = pmx4_planar_ld_q(bw.q, lane + (j << 5u)); });
        put_s();
        pmx4_for<9u, true>([&](u32 j) { st(lane + (j << 5u), v[j]); });
    } else {
        u32 i = lane;
#pragma unroll 1
        for (; i + 64u < n_qv4; i += 96u) {
            uint4 v0 = pmx4_planar_ld_q(bw.q, i), v1 = pmx4_planar_ld_q(bw.q, i + 32u), v2 = pmx4_planar_ld_q(bw.q, i + 64u);
            st(i, v0); st(i + 32u, v1); st(i + 64u, v2);
        }
        for (; i < n_qv4; i += 32u) st(i, pmx4_planar_ld_q(bw.q, i));
        put_s();
    }
#else
    {
        u32 i = lane;
#pragma unroll 1
        for (; i + 64u < n_qv4; i += 96u) {
            uint4 v0 = pmx4_planar_ld_q(bw.q, i), v1 = pmx4_planar_ld_q(bw.q, i + 32u), v2 = pmx4_planar_ld_q(bw.q, i + 64u);
            st(i, v0); st(i + 32u, v1); st(i + 64u, v2);
        }
        for (; i < n_qv4; i += 32u) st(i, pmx4_planar_ld_q(bw.q, i));
        put_s();
    }
#endif
    __syncwarp();
}

template <u32 NR, typename LoadXFn>
static __device__ __forceinline__ void pmx4_dgrp_simt_blk(uint4 qv, float sc, u32 bi, u32 half, float acc[NR], LoadXFn&& load_x) {
    if (half) { u32 t0 = qv.x; qv.x = qv.z; qv.z = t0; u32 t1 = qv.y; qv.y = qv.w; qv.w = t1; }
    float bsum[NR] = {};
    auto do_sub = [&](u32 q, u32 sub) {
        float4 w0, w1; pmx4_decode8_raw(q, w0, w1);
        u32 col = (bi << 5u) + ((sub ^ (half << 1u)) << 3u);
#pragma unroll
        for (u32 r = 0u; r < NR; r++) { float4 xa, xb; load_x(r, col, xa, xb); bsum[r] += pmx4_dot8(w0, w1, xa, xb); }
    };
    do_sub(qv.x, 0u); do_sub(qv.y, 1u); do_sub(qv.z, 2u); do_sub(qv.w, 3u);
#pragma unroll
    for (u32 r = 0u; r < NR; r++) acc[r] = fmaf(sc, bsum[r], acc[r]);
}

template <u32 NR, typename LoadXFn>
static __device__ __forceinline__ void pmx4_dgrp_simt(
    const uint4* sm_q, const u8* sm_s, const u32* sm_tok, const float* sm_gw, mma::y_t* out, u32 n, u32 k_blks, u32 col_w, u32 nc, u32 lane, LoadXFn&& load_x) {
    u32 c = lane >> 1u, half = lane & 1u, row_blk = ((c < nc) ? c : 0u) * k_blks;
    float acc[NR] = {};
#pragma unroll 1
    for (u32 step = 0u; step < (k_blks >> 1u); step++) {
        u32 bi = (step << 1u) + half, bidx = row_blk + bi;
        pmx4_dgrp_simt_blk<NR>(sm_q[bidx], pmx4_e8m0(sm_s[bidx]), bi, half, acc, load_x);
    }
#pragma unroll
    for (u32 r = 0u; r < NR; r++) {
        float v = (acc[r] + __shfl_xor_sync(0xFFFFFFFFu, acc[r], 1u)) * sm_gw[r];
        pmx4_red16(out, u64(sm_tok[r]) * u64(n) + u64(col_w), v, nc, lane);
    }
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_dgrp_bn128(
    u32* sm_q, u8* sm_s, const mma::x_t (*sm_x)[576], const u32* sm_tok, const float* sm_gw, const u8* w, mma::y_t* out,
    u32 n, u32 k_blks, u32 e, u32 row0, u32 count, u32 stride, u32 col_w, u32 lane, const u32* cs_p) {
    if (col_w >= n) return;
    u32 nc = min(16u, n - col_w);
    uint4* q4 = reinterpret_cast<uint4*>(sm_q);
    pmx4_dgrp_ld_w(q4, sm_s, w, k_blks, e, row0, count, stride, nc, lane, cs_p);
    pmx4_dgrp_simt<NR>(q4, sm_s, sm_tok, sm_gw, out, n, k_blks, col_w, nc, lane,
                       [&](u32 r, u32 col, float4& xa, float4& xb) { pmx4_ld_x8(&sm_x[r][col], xa, xb); });
}

static __device__ __forceinline__ void pmx4_dmix_planar(
    u32* sm, const mma::x_t* x, const u8* w, const u32* ids, const void* gates, u32 tok, u32 k,
    u32 count, u32 stride, u32 row0, u32 top_k, u32 first, u32 g_bf16, u32 lane, float& tot0,
    float& tot1, const u32* cs_p) {
    auto next_k = [&](u32 from) -> u32 {
        for (u32 j = from; j < top_k; j++) {
            u32 r = __ldg(ids + tok * top_k + j);
            if (r >= first && (r - first) < count) return j;
        }
        return top_k;
    };
    u32 ki = next_k(0u);
    if (ki >= top_k) return;
    u32 k_blks = k >> 5u;
    u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks);
    u64 q_exp = u64(stride) * q_rb, eb = u64(stride) * (q_rb + s_rb);
    u64 rq = u64(row0) * q_rb, rs = q_exp + u64(row0) * s_rb;
    u32 p_idx = tok * top_k + ki, e = __ldg(ids + p_idx) - first;
#if defined(PMX4_K18) && PMX4_K18 == 1
    Pmx4CsView cs = pmx4_cs_view(cs_p, count, stride, k_blks);
    Pmx4PairPf pf{};
    pmx4_planar_ld_pair(w + u64(e) * eb + rq, w + u64(e) * eb + rs, k_blks, lane, pf, cs, e, row0, stride);
#elif defined(PMX4_K64) && PMX4_K64 == 1
    u8* sm_s = reinterpret_cast<u8*>(sm + 128u);
    u32 bi = lane & 15u, nb0 = min(16u, k_blks);
    const u8* qp = w + u64(e) * eb + rq;
    uint4 pf_q = (bi < nb0) ? pmx4_planar_ld_q((lane >> 4u) ? (qp + q_rb) : qp, bi) : make_uint4(0u, 0u, 0u, 0u);
#if defined(PMX4_CS) && PMX4_CS == 1
    u32 d_cur = 3u, b0_cur = 0u, b1_cur = 0u;
    pmx4_k64_pf_cs(cs_p, count, stride, k_blks, e, row0, 2u, lane, d_cur, b0_cur, b1_cur);
#else
    (void)cs_p;
#endif
#else
    bool s_r1 = (lane & 4u) != 0u;
    u32 row_me = row0 + u32(s_r1); u64 rs_me = rs + (s_r1 ? s_rb : 0ull);
#endif
#pragma unroll 1
    while (ki < top_k) {
        u32 nki = next_k(ki + 1u), np_idx = tok * top_k + nki;
        u32 ne = (nki < top_k) ? (__ldg(ids + np_idx) - first) : 0u;
        const mma::x_t* xp = x + u64(p_idx) * u64(k);
        auto ld_x = [&](u32, u32 col, float4& xa, float4& xb) { pmx4_ldg_x8(xp + col, xa, xb); };
        float acc0[1] = {}, acc1[1] = {};
#if defined(PMX4_K18) && PMX4_K18 == 1
        pmx4_planar_st_pair(sm, k_blks, lane, pf);
        u32 cur_sc = pf.sc;
        __syncwarp();
        if (nki < top_k) pmx4_planar_ld_pair(w + u64(ne) * eb + rq, w + u64(ne) * eb + rs, k_blks, lane, pf, cs, ne, row0, stride);
        float gw = pmx4_ld_gate(gates, p_idx, g_bf16);
        pmx4_planar_dot_pair<1u, true>(acc0, acc1, sm, cur_sc, k_blks, lane, ld_x);
        __syncwarp();
#elif defined(PMX4_K64) && PMX4_K64 == 1
        const u8* nqp = (nki < top_k) ? (w + u64(ne) * eb + rq) : nullptr;
#if defined(PMX4_CS) && PMX4_CS == 1
        if (cs_p != nullptr) {
            pmx4_k64_unpack_cs(sm_s, 64u, w + u64(e) * eb + rs, 2u, k_blks, lane, cs_p, count, stride, d_cur, b0_cur, b1_cur);
            if (nki < top_k) pmx4_k64_pf_cs(cs_p, count, stride, k_blks, ne, row0, 2u, lane, d_cur, b0_cur, b1_cur);
        } else
#endif
        { pmx4_k64_stage_raw(sm_s, 64u, w + u64(e) * eb + rs, 2u, k_blks, lane); }
        float gw = pmx4_ld_gate(gates, p_idx, g_bf16);
        pmx4_planar_pair_k64<1u, true>(acc0, acc1, sm, sm_s, sm_s + 64u, qp, nqp, q_rb, k_blks, lane, pf_q, ld_x);
        qp = nqp;
#else
        u64 eo = u64(e) * eb;
        float gw = pmx4_ld_gate(gates, p_idx, g_bf16);
        Pmx4PairTilePf pf{};
        pmx4_pair_tile_pf(w + eo + rq, w + eo + rs_me, q_rb, 0u, min(16u, k_blks), k_blks, lane, pf,
                          cs_p, count, e, row_me, stride);
        pmx4_planar_pair_tiled<1u, true>(acc0, acc1, sm, w + eo + rq, w + eo + rs_me, q_rb, s_rb, false, k_blks, lane, pf,
            ld_x, cs_p, count, e, row_me, stride);
#endif
        tot0 = fmaf(gw, acc0[0], tot0); tot1 = fmaf(gw, acc1[0], tot1);
        ki = nki; p_idx = np_idx; e = ne;
    }
}

#if defined(PMX4_BF16_TC) && PMX4_BF16_TC == 1
static __device__ __forceinline__ void pmx4_e2m1x8_bf16(u32 q, u32& b0, u32& b1, u32& b2, u32& b3) {
#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)
    auto cvt = [](u32 h) -> u32 {
        u32 t = (h & 0x80008000u) | ((h >> 3u) & 0x0FFF0FFFu), r;
        asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(t), "r"(0x77807780u));
        return r;
    };
    u32 h0, h1, h2, h3; pmx4_e2m1_h4(q, h0, h1, h2, h3);
    b0 = cvt(h0); b1 = cvt(h1); b2 = cvt(h2); b3 = cvt(h3);
#else
    auto cvt2 = [](u32 byte) -> u32 { return mma::f32x2_to_bf16x2(prim::from_e2m1(byte & 0xFu), prim::from_e2m1((byte >> 4u) & 0xFu)); };
    b0 = cvt2(q & 0xFFu); b1 = cvt2((q >> 8u) & 0xFFu); b2 = cvt2((q >> 16u) & 0xFFu); b3 = cvt2(q >> 24u);
#endif
}
static __device__ __forceinline__ void pmx4_cp_x8_bf16(u16* dst, const mma::x_t* src) {
#if defined(X_BF16)
    *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
#else
    float4 a = __ldg(reinterpret_cast<const float4*>(src));
    *reinterpret_cast<uint2*>(dst) = make_uint2(mma::f32x2_to_bf16x2(a.x, a.y), mma::f32x2_to_bf16x2(a.z, a.w));
    float4 b = __ldg(reinterpret_cast<const float4*>(src + 4u));
    *reinterpret_cast<uint2*>(dst + 4u) = make_uint2(mma::f32x2_to_bf16x2(b.x, b.y), mma::f32x2_to_bf16x2(b.z, b.w));
#endif
}

struct Pmx4Q8Pf {
    uint4 r0, r1, r2, r3;
};

static __device__ __forceinline__ void pmx4_ld_q8(const u8* q_ld, u64 q_rb4, u32 b, Pmx4Q8Pf& pf) {
    pf.r0 = pmx4_planar_ld_q(q_ld, b); pf.r1 = pmx4_planar_ld_q(q_ld + q_rb4, b);
    pf.r2 = pmx4_planar_ld_q(q_ld + (q_rb4 << 1u), b); pf.r3 = pmx4_planar_ld_q(q_ld + q_rb4 * 3ull, b);
}

template <bool XPOSE = false>
static __device__ __forceinline__ void pmx4_st_q8_swiz(uint4 (*sm_q)[8], u32 r_ld, u32 b_ld, const Pmx4Q8Pf& pf) {
    u32 r0 = r_ld, r1 = r_ld + 4u, r2 = r_ld + 8u, r3 = r_ld + 12u;
    sm_q[r0][b_ld ^ (r0 & 7u)] = XPOSE ? pmx4_xpose4x4(pf.r0) : pf.r0;
    sm_q[r1][b_ld ^ (r1 & 7u)] = XPOSE ? pmx4_xpose4x4(pf.r1) : pf.r1;
    sm_q[r2][b_ld ^ (r2 & 7u)] = XPOSE ? pmx4_xpose4x4(pf.r2) : pf.r2;
    sm_q[r3][b_ld ^ (r3 & 7u)] = XPOSE ? pmx4_xpose4x4(pf.r3) : pf.r3;
}

static __device__ __forceinline__ void pmx4_ld_x8_sm_bf16(const u16* p, float4& a, float4& b) {
    pmx4_unpack_bf16x8(*reinterpret_cast<const uint4*>(p), a, b);
}

template <u32 NT, u32 X_STRIDE, bool SWIZ = false>
static __device__ __forceinline__ void pmx4_bf16_mma_core(
    const u32 a0[4], const u32 a1[4], float sc0, float sc8, const u16 (*sm_x)[X_STRIDE],
    u32 x_k0, u32 g, u32 t, u32 nr, float acc[NT][4]) {
    u32 t2 = t << 1u, lane = (g << 2u) | t, lr = lane & 7u, lq = lane & 24u;
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        u32 tr = (ti << 3u) + ((NT >= 2u) ? lr : g);
        if (tr >= nr) tr = 0u;
        u32 sw = SWIZ ? ((tr & 7u) << 3u) : 0u;
        if constexpr (NT >= 3u) {
            u32 b[2];
            mma::ldmatrix_x2(b, &sm_x[tr][(x_k0 + (lane & 8u)) ^ sw]);
            mma::mma_bf16_m16n8k16(p, a0, b);
            mma::ldmatrix_x2(b, &sm_x[tr][(x_k0 + 16u + (lane & 8u)) ^ sw]);
            mma::mma_bf16_m16n8k16(p, a1, b);
        } else if constexpr (NT == 2u) {
            u32 b[4];
            mma::ldmatrix_x4(b, &sm_x[tr][(x_k0 + lq) ^ sw]);
            mma::mma_bf16_m16n8k16(p, a0, b);
            mma::mma_bf16_m16n8k16(p, a1, b + 2u);
        } else {
            u32 b0[2] = {*reinterpret_cast<const u32*>(&sm_x[tr][(x_k0 ^ sw) + t2]),
                         *reinterpret_cast<const u32*>(&sm_x[tr][((x_k0 + 8u) ^ sw) + t2])};
            mma::mma_bf16_m16n8k16(p, a0, b0);
            u32 b1[2] = {*reinterpret_cast<const u32*>(&sm_x[tr][((x_k0 + 16u) ^ sw) + t2]),
                         *reinterpret_cast<const u32*>(&sm_x[tr][((x_k0 + 24u) ^ sw) + t2])};
            mma::mma_bf16_m16n8k16(p, a1, b1);
        }
        acc[ti][0] = fmaf(sc0, p[0], acc[ti][0]); acc[ti][1] = fmaf(sc0, p[1], acc[ti][1]);
        acc[ti][2] = fmaf(sc8, p[2], acc[ti][2]); acc[ti][3] = fmaf(sc8, p[3], acc[ti][3]);
    }
}

template <u32 NT, u32 X_STRIDE, bool SWIZ = false>
static __device__ __forceinline__ void pmx4_bf16_mma_words(
    uint4 w0, uint4 w8, float sc0, float sc8, const u16 (*sm_x)[X_STRIDE], u32 x_k0, u32 g, u32 t,
    u32 nr, float acc[NT][4]) {
    u32 sel = t | ((t + 4u) << 4u), a0[4], a1[4];
    u32 p0 = __byte_perm(w0.x, w8.x, sel), p1 = __byte_perm(w0.y, w8.y, sel);
    u32 p2 = __byte_perm(w0.z, w8.z, sel), p3 = __byte_perm(w0.w, w8.w, sel);
    pmx4_e2m1x8_bf16(__byte_perm(p0, p1, 0x5410u), a0[0], a0[1], a0[2], a0[3]);
    pmx4_e2m1x8_bf16(__byte_perm(p2, p3, 0x5410u), a1[0], a1[1], a1[2], a1[3]);
    pmx4_bf16_mma_core<NT, X_STRIDE, SWIZ>(a0, a1, sc0, sc8, sm_x, x_k0, g, t, nr, acc);
}

template <u32 NT, u32 X_STRIDE, bool SWIZ = true>
static __device__ __forceinline__ void pmx4_bf16_mma_u32(
    u32 q0, u32 q8, float sc0, float sc8, const u16 (*sm_x)[X_STRIDE], u32 x_k0, u32 g, u32 t,
    u32 nr, float acc[NT][4]) {
    u32 a0[4], a1[4];
    pmx4_e2m1x8_bf16(q0, a0[0], a0[2], a1[0], a1[2]);
    pmx4_e2m1x8_bf16(q8, a0[1], a0[3], a1[1], a1[3]);
    pmx4_bf16_mma_core<NT, X_STRIDE, SWIZ>(a0, a1, sc0, sc8, sm_x, x_k0, g, t, nr, acc);
}

template <u32 NT, u32 X_STRIDE, bool FULL8 = true>
static __device__ __forceinline__ void pmx4_run_k8_sw(
    const uint4 (*sm_q)[8], const u16 (*sm_x)[X_STRIDE], u32 x_base_k, u32 sw0, u32 sw1, u32 hbit,
    u32 nb, u32 g, u32 t, u32 nr, float acc[NT][4]) {
    u32 src0 = (g << 1u) | hbit, src8 = ((g + 8u) << 1u) | hbit, sw_pair[2] = {sw0, sw1};
    if constexpr (FULL8) (void)nb;
#pragma unroll
    for (u32 wi = 0u; wi < 2u; wi++) {
        u32 sc0_w = __shfl_sync(0xFFFFFFFFu, sw_pair[wi], src0), sc8_w = __shfl_sync(0xFFFFFFFFu, sw_pair[wi], src8);
#pragma unroll 1
        for (u32 s = 0u; s < 4u; s++) {
            u32 k4 = (wi << 2u) + s, c_sw = k4 ^ (g & 7u);
            if constexpr (!FULL8) { if (k4 >= nb) break; }
            pmx4_bf16_mma_u32<NT, X_STRIDE, true>(
                reinterpret_cast<const u32*>(&sm_q[g][c_sw])[t], reinterpret_cast<const u32*>(&sm_q[g + 8u][c_sw])[t],
                pmx4_e8m0((sc0_w >> (s << 3u)) & 0xFFu), pmx4_e8m0((sc8_w >> (s << 3u)) & 0xFFu),
                sm_x, x_base_k + (k4 << 5u), g, t, nr, acc);
        }
    }
}

#if !defined(PMX4_KIND) || PMX4_KIND == 5
static __device__ __forceinline__ void pmx4_tc_red8(mma::y_t* out, u64 base, float v, u32 g, bool active) {
#if defined(Y_BF16)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    u32 p0 = mma::f32x2_to_bf16x2(v, __shfl_down_sync(0xFFFFFFFFu, v, 4u));
    u32 p1 = __shfl_down_sync(0xFFFFFFFFu, p0, 8u), p2 = __shfl_down_sync(0xFFFFFFFFu, p0, 16u), p3 = __shfl_down_sync(0xFFFFFFFFu, p1, 16u);
    if (g == 0u && active) pmx4_red_bf16_v4(reinterpret_cast<u16*>(out) + base, p0, p1, p2, p3);
#else
#error "pmx4_tc_red8 with Y_BF16 requires sm_90+"
#endif
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float v1 = __shfl_down_sync(0xFFFFFFFFu, v, 4u), v2 = __shfl_down_sync(0xFFFFFFFFu, v, 8u), v3 = __shfl_down_sync(0xFFFFFFFFu, v, 12u);
    if ((g == 0u || g == 4u) && active) pmx4_red_f32_v4(reinterpret_cast<float*>(out) + base + u64(g), v, v1, v2, v3);
#else
    if (active) asm volatile("red.global.add.f32 [%0], %1;" :: "l"(reinterpret_cast<float*>(out) + base + u64(g)), "f"(v) : "memory");
#endif
}

struct Pmx4DgrpCtx {
    const u32 *sm_tok, *order, *cs_p;
    const float* sm_gw;
    const mma::x_t* x;
    const u8* w;
    mma::y_t* out;
    u32 start, n, k, k_blks, e, row0, count, stride, col_w, nr, tid, lane;
};

template <u32 NT>
static __device__ __forceinline__ void pmx4_dgrp_tc_emit(
    const Pmx4DgrpCtx& c, const float acc[NT][4], u32 g, u32 t) {
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tok0 = (ti << 3u) + (t << 1u), tok1 = tok0 + 1u;
        bool a0 = tok0 < c.nr, a1 = tok1 < c.nr;
        float gw0 = a0 ? c.sm_gw[tok0] : 0.0f, gw1 = a1 ? c.sm_gw[tok1] : 0.0f;
        u64 b0 = a0 ? (u64(c.sm_tok[tok0]) * u64(c.n) + u64(c.col_w)) : 0ull;
        u64 b1 = a1 ? (u64(c.sm_tok[tok1]) * u64(c.n) + u64(c.col_w)) : 0ull;
        pmx4_tc_red8(c.out, b0, acc[ti][0] * gw0, g, a0); pmx4_tc_red8(c.out, b0 + 8ull, acc[ti][2] * gw0, g, a0);
        pmx4_tc_red8(c.out, b1, acc[ti][1] * gw1, g, a1); pmx4_tc_red8(c.out, b1 + 8ull, acc[ti][3] * gw1, g, a1);
    }
}

template <bool SWIZ, bool XPOSE = false, typename ComputeFn>
static __device__ __forceinline__ void pmx4_dgrp_k8_loop(
    u16 (*sm_x)[256], uint4 (*sm_q)[8], const Pmx4DgrpCtx& c, ComputeFn&& compute) {
    u32 r_ld = c.lane >> 3u, b_ld = c.lane & 7u, s_row = c.lane >> 1u, s_half = c.lane & 1u, warp = c.tid >> 5u;
    u64 q_rb = u64(c.k_blks) << 4u, s_rb = u64(c.k_blks), q_rb4 = q_rb << 2u;
    const u8* w_exp = c.w + u64(c.e) * u64(c.stride) * (q_rb + s_rb);
    const u8 *q_ld = w_exp + u64(c.row0 + r_ld) * q_rb, *s_ld = w_exp + u64(c.stride) * q_rb + u64(c.row0 + s_row) * s_rb;
    Pmx4CsView cs = pmx4_cs_view(c.cs_p, c.count, c.stride, c.k_blks);
    auto ld_x = [&](u32 kb0, u32 nb) {
        u32 ch8 = nb << 2u;
        if (c.lane < ch8) {
            u32 c8 = c.lane << 3u;
            for (u32 r = warp; r < c.nr; r += 8u)
                pmx4_cp_x8_bf16(&sm_x[r][SWIZ ? (c8 ^ ((r & 7u) << 3u)) : c8],
                                c.x + u64(__ldg(c.order + c.start + r)) * u64(c.k) + (kb0 << 5u) + c8);
        }
    };
    u32 d_sc = 3u, w0_0 = 0u;
    if (c.col_w < c.n) pmx4_cs_ld_dw0(cs, c.e, c.row0 + s_row, c.stride, c.k_blks, s_half, d_sc, w0_0);
    ld_x(0u, min(8u, c.k_blks));
    Pmx4Q8Pf pf{};
    uint4 sc4 = make_uint4(0u, 0u, 0u, 0u);
    if (c.col_w < c.n) {
        if (b_ld < c.k_blks) pmx4_ld_q8(q_ld, q_rb4, b_ld, pf);
        sc4 = pmx4_cs_ld16_d(cs, d_sc, s_ld, c.e, c.row0 + s_row, c.stride, 0u, s_half, c.k_blks, w0_0, c.k_blks > 22u);
    }
    prim::block_sync();
#pragma unroll 1
    for (u32 kb0 = 0u; kb0 < c.k_blks; kb0 += 8u) {
        u32 nb = min(8u, c.k_blks - kb0), nxt = kb0 + 8u;
        if (c.col_w < c.n) {
            pmx4_st_q8_swiz<XPOSE>(sm_q, r_ld, b_ld, pf);
            __syncwarp();
            if (nxt < c.k_blks && nxt + b_ld < c.k_blks) pmx4_ld_q8(q_ld, q_rb4, nxt + b_ld, pf);
            u32 q_idx = (kb0 >> 3u) & 3u, sw0 = (q_idx & 1u) ? sc4.z : sc4.x, sw1 = (q_idx & 1u) ? sc4.w : sc4.y;
#if !defined(PMX4_K18) || PMX4_K18 == 0
            if (nxt < c.k_blks && (nxt & 31u) == 0u)
                sc4 = pmx4_cs_ld16_d<true>(cs, d_sc, s_ld, c.e, c.row0 + s_row, c.stride, nxt, s_half, c.k_blks);
#endif
            compute(sw0, sw1, q_idx >> 1u, nb);
        }
        if (nxt < c.k_blks) { prim::block_sync(); ld_x(nxt, min(8u, c.k_blks - nxt)); prim::block_sync(); }
    }
}

template <u32 NT>
static __device__ __forceinline__ void pmx4_dgrp_k8_tc(u16 (*sm_x)[256], uint4 (*sm_q)[8], const Pmx4DgrpCtx& c) {
    u32 g = c.lane >> 2u, t = c.lane & 3u;
    float acc[NT][4] = {};
    pmx4_dgrp_k8_loop<true, true>(sm_x, sm_q, c, [&](u32 sw0, u32 sw1, u32 hbit, u32 nb) {
        pmx4_run_k8_sw<NT, 256u, false>(sm_q, sm_x, 0u, sw0, sw1, hbit, nb, g, t, c.nr, acc);
    });
    if (c.col_w < c.n) pmx4_dgrp_tc_emit<NT>(c, acc, g, t);
}

#if defined(PMX4_K18) && PMX4_K18 == 1
static __device__ __forceinline__ void pmx4_dgrp_k18_nr1(
    uint4* sm_q, u8* sm_s, const Pmx4DgrpCtx& c, const void* gates, u32 top_k, u32 g_bf16) {
    if (c.col_w >= c.n) return;
    pmx4_dgrp_ld_w(sm_q, sm_s, c.w, c.k_blks, c.e, c.row0, c.count, c.stride, 16u, c.lane, c.cs_p);
    u32 p_idx = __ldg(c.order + c.start), tok[1] = {p_idx / top_k};
    float gw[1] = {pmx4_ld_gate(gates, p_idx, g_bf16)};
    const mma::x_t* xp = c.x + u64(p_idx) * u64(c.k);
    pmx4_dgrp_simt<1u>(sm_q, sm_s, tok, gw, c.out, c.n, c.k_blks, c.col_w, 16u, c.lane,
                       [&](u32, u32 col, float4& xa, float4& xb) { pmx4_ldg_x8(xp + col, xa, xb); });
}

static __device__ __forceinline__ void pmx4_dgrp_k18_all(u16 (*sm_x)[584], uint4* sm_q, u8* sm_s, const Pmx4DgrpCtx& c) {
    u32 ch8 = c.k_blks << 2u;
    auto ld_x = [&](u32 r0, u32 nr_sub) {
        for (u32 idx = c.tid; idx < nr_sub * ch8; idx += 256u) {
            u32 r = idx / ch8, c8 = (idx - r * ch8) << 3u;
            pmx4_cp_x8_bf16(&sm_x[r][c8], c.x + u64(__ldg(c.order + c.start + r0 + r)) * u64(c.k) + c8);
        }
    };
    ld_x(0u, min(8u, c.nr));
    prim::block_sync();
    if (c.nr == 2u) {
        if (c.col_w >= c.n) return;
        pmx4_dgrp_ld_w<false>(sm_q, sm_s, c.w, c.k_blks, c.e, c.row0, c.count, c.stride, 16u, c.lane, c.cs_p);
        pmx4_dgrp_simt<2u>(sm_q, sm_s, c.sm_tok, c.sm_gw, c.out, c.n, c.k_blks, c.col_w, 16u, c.lane,
                           [&](u32 r, u32 col, float4& xa, float4& xb) { pmx4_ld_x8_sm_bf16(&sm_x[r][col], xa, xb); });
        return;
    }
    if (c.col_w < c.n) pmx4_dgrp_ld_w<true>(sm_q, sm_s, c.w, c.k_blks, c.e, c.row0, c.count, c.stride, 16u, c.lane, c.cs_p);
    u32 g = c.lane >> 2u, t = c.lane & 3u, row_g = g * c.k_blks, row_g8 = (g + 8u) * c.k_blks;
#pragma unroll 1
    for (u32 r0 = 0u; r0 < c.nr; r0 += 8u) {
        u32 nr_sub = min(8u, c.nr - r0);
        if (r0 > 0u) { ld_x(r0, nr_sub); prim::block_sync(); }
        if (c.col_w < c.n) {
            float acc[1][4] = {};
#pragma unroll 1
            for (u32 kb = 0u; kb < c.k_blks; kb++) {
                pmx4_bf16_mma_u32<1u, 584u, false>(
                    reinterpret_cast<const u32*>(&sm_q[row_g + kb])[t],
                    reinterpret_cast<const u32*>(&sm_q[row_g8 + kb])[t],
                    pmx4_e8m0(sm_s[row_g + kb]), pmx4_e8m0(sm_s[row_g8 + kb]),
                    sm_x, kb << 5u, g, t, nr_sub, acc);
            }
            Pmx4DgrpCtx sub = c;
            sub.sm_tok += r0; sub.sm_gw += r0; sub.nr = nr_sub;
            if (r0 + 8u >= c.nr) TESSERA_PDL_GO();
            pmx4_dgrp_tc_emit<1u>(sub, acc, g, t);
        }
        if (r0 + 8u < c.nr) prim::block_sync();
    }
}
#else
template <u32 NR>
static __device__ __forceinline__ void pmx4_dgrp_k8_simt(u16 (*sm_x)[256], uint4 (*sm_q)[8], const Pmx4DgrpCtx& c) {
    u32 col = c.lane >> 1u, half = c.lane & 1u;
    float acc[NR] = {};
    auto ld_bf16 = [&](u32 r, u32 kcol, float4& xa, float4& xb) { pmx4_ld_x8_sm_bf16(&sm_x[r][kcol], xa, xb); };
    pmx4_dgrp_k8_loop<false, false>(sm_x, sm_q, c, [&](u32 sw0, u32 sw1, u32 hbit, u32 nb) {
        u32 src = (col << 1u) | hbit;
        u32 sc_lo = __shfl_sync(0xFFFFFFFFu, sw0, src), sc_hi = __shfl_sync(0xFFFFFFFFu, sw1, src);
#pragma unroll 1
        for (u32 step = 0u; step < (nb >> 1u); step++) {
            u32 bi = (step << 1u) + half;
            float sc = pmx4_e8m0((((bi < 4u) ? sc_lo : sc_hi) >> ((bi & 3u) << 3u)) & 0xFFu);
            pmx4_dgrp_simt_blk<NR>(sm_q[col][bi ^ (col & 7u)], sc, bi, half, acc, ld_bf16);
        }
    });
    if (c.col_w < c.n) {
        TESSERA_PDL_GO();
#pragma unroll
        for (u32 r = 0u; r < NR; r++) {
            float v = (acc[r] + __shfl_xor_sync(0xFFFFFFFFu, acc[r], 1u)) * c.sm_gw[r];
            pmx4_red16(c.out, u64(c.sm_tok[r]) * u64(c.n) + u64(c.col_w), v, 16u, c.lane);
        }
    }
}
#endif
#endif
#endif
#endif
