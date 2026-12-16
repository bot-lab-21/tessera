// 512-thread 32-head single-KV-load lossless INT4 MLA (< 48 KiB static SMEM).
struct alignas(16) mla32_smem {
    u16 kv[2][16][576];
    float red[4][16][32];
    u32 p16[2][16][20];
    float m[32], l[32], corr[32];
    u32 tile_ids[32];
    u32 stop, valid_mask;
};

static __device__ __forceinline__ void mla_attend_32_int4_body(const mla_args& a, mla32_smem& sm) {
    constexpr u32 NT = 8u;
    constexpr u32 OUT_W = 512u;
    constexpr u32 OUT_STRIDE = 516u;
    constexpr u32 K_DIM = 576u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 hg = warp >> 3u, lwarp = warp & 7u, wg = lwarp >> 2u, wl = lwarp & 3u;
    u32 split = blockIdx.x;
    u32 q_reg[K_DIM >> 6u][4];
    float o[NT][4];
    mla_window win;
    if (!mla_attend_init<5u, MLA32_THREADS, OUT_W, true, NT, K_DIM>(
            a, sm, hg << 4u, wl, g, t, q_reg, o, win))
        return;
    mla_stage st = mla_stage_for(a);
    u32 row = win.row, h0 = win.h0, slot = win.slot;
    u32 from = win.from, to = win.to, p_begin = win.p_begin, p_end = win.p_end;
    const u8 *kv_u8 = static_cast<const u8*>(a.kv), *kv_host_u8 = static_cast<const u8*>(a.kv_host);
    u32 tk = tid >> 4u, l16 = tid & 15u, d_base = lwarp * (NT * 8u);
    u32 krow = wg * 8u + (lane & 7u), kcol8 = (lane >> 3u) & 1u, vrow = lane & 15u, vcol8 = lane >> 4u;
    u32 cb = wg * 8u, h = (tid & 255u) >> 4u, c = tid & 15u;
    constexpr float LOG2E = 1.4426950408889634074f, LN2 = 0.69314718055994530942f;
    float scale2 = a.scale * LOG2E;
    if (a.has_sinks != 0u && split == 0u && tid < 32u && sm.m[tid] > attn_neg_inf()) sm.m[tid] *= LOG2E;
    mla_pref_state pref;
    if (a.from_list != 0u) {
        mla_load_ids(a.ids, st.ids, row, a.picks, from, to, p_begin, p_end, tid, sm.tile_ids, &sm.valid_mask);
        prim::block_sync();
    }
    u32 j_init = mla_tile_id(a.from_list, sm.tile_ids, tk, p_begin + tk, p_end);
    mla_prefetch_row<3u, K_DIM>(kv_u8, kv_host_u8, st.kv, a.page_table, slot, j_init, a.context, a.page_shift, l16, pref);
    for (u32 p0 = p_begin; p0 < p_end; p0 += 32u) {
        bool has_next = (p0 + 32u < p_end);
        u32 vmask = (a.from_list != 0u) ? sm.valid_mask
            : ((p0 + 32u <= p_end) ? 0xFFFFFFFFu : ((1u << (p_end - p0)) - 1u));
        bool do_lo = (vmask & 0xFFFFu) != 0u;
        bool do_hi = (vmask >> 16u) != 0u;
        mla_unpack_row<3u, K_DIM>(pref, l16, tk & 15u, reinterpret_cast<u32*>(sm.kv[tk >> 4u][tk & 15u]));
        prim::block_sync();
        if (vmask == 0u) {
            if (has_next) {
                if (a.from_list != 0u) {
                    mla_load_ids(a.ids, st.ids, row, a.picks, from, to, p0 + 32u, p_end, tid, sm.tile_ids, &sm.valid_mask);
                    prim::block_sync();
                }
                u32 nj = mla_tile_id(a.from_list, sm.tile_ids, tk, p0 + 32u + tk, p_end);
                mla_prefetch_row<3u, K_DIM>(kv_u8, kv_host_u8, st.kv, a.page_table, slot, nj, a.context, a.page_shift, l16, pref);
            }
            continue;
        }
        float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
        if (do_lo) mla_qk_half_swz<true, K_DIM>(sm.kv[0], q_reg, krow, kcol8, wl, s0);
        if (do_hi) mla_qk_half_swz<true, K_DIM>(sm.kv[1], q_reg, krow, kcol8, wl, s1);
        if (has_next && a.from_list != 0u)
            mla_load_ids(a.ids, st.ids, row, a.picks, from, to, p0 + 32u, p_end, tid, sm.tile_ids, &sm.valid_mask);
        u32 rsw_g = mla_red_swz(g), rc0 = (cb + t * 2u) ^ rsw_g, rc1 = (16u + cb + t * 2u) ^ rsw_g;
        u32 rsw_h = mla_red_swz(h), sc0 = c ^ rsw_h, sc1 = (c + 16u) ^ rsw_h;
        bool ok0 = ((vmask >> c) & 1u) != 0u, ok1 = ((vmask >> (c + 16u)) & 1u) != 0u;
#pragma unroll
        for (u32 gp = 0u; gp < 2u; gp++) {
            if (hg == gp) {
                *reinterpret_cast<float2*>(&sm.red[wl][g][rc0]) = make_float2(s0[0], s0[1]);
                *reinterpret_cast<float2*>(&sm.red[wl][g + 8u][rc0]) = make_float2(s0[2], s0[3]);
                if (do_hi) {
                    *reinterpret_cast<float2*>(&sm.red[wl][g][rc1]) = make_float2(s1[0], s1[1]);
                    *reinterpret_cast<float2*>(&sm.red[wl][g + 8u][rc1]) = make_float2(s1[2], s1[3]);
                }
            }
            prim::block_sync();
            if (gp == 0u && has_next) {
                u32 nj = mla_tile_id(a.from_list, sm.tile_ids, tk, p0 + 32u + tk, p_end);
                mla_prefetch_row<3u, K_DIM>(kv_u8, kv_host_u8, st.kv, a.page_table, slot, nj, a.context, a.page_shift, l16, pref);
            }
            if (hg == gp) {
                u32 gh = (gp << 4u) + h;
                float v0 = ok0 ? (sm.red[0][h][sc0] + sm.red[1][h][sc0] + sm.red[2][h][sc0] + sm.red[3][h][sc0]) * scale2 : attn_neg_inf();
                float v1 = ok1 ? (sm.red[0][h][sc1] + sm.red[1][h][sc1] + sm.red[2][h][sc1] + sm.red[3][h][sc1]) * scale2 : attn_neg_inf();
                float tmax = fmaxf(v0, v1);
                for (u32 m = 1u; m < 16u; m <<= 1u) tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, m));
                float om = sm.m[gh], ol = sm.l[gh], nm = (om > tmax) ? om : tmax;
                float cv = (ol > 0.0f) ? ((nm > om) ? attn_exp2(om - nm) : 1.0f) : 0.0f;
                float pv0 = ok0 ? attn_exp2(v0 - nm) : 0.0f, pv1 = ok1 ? attn_exp2(v1 - nm) : 0.0f;
                float pv0n = __shfl_xor_sync(0xFFFFFFFFu, pv0, 1u), pv1n = __shfl_xor_sync(0xFFFFFFFFu, pv1, 1u);
                if ((c & 1u) == 0u) {
                    sm.p16[gp][h][c >> 1u] = attn_pack2<true>(pv0, pv0n);
                    sm.p16[gp][h][8u + (c >> 1u)] = attn_pack2<true>(pv1, pv1n);
                }
                float ps = pv0 + pv1;
                for (u32 m = 1u; m < 16u; m <<= 1u) ps += __shfl_xor_sync(0xFFFFFFFFu, ps, m);
                if (c == 0u) { sm.m[gh] = nm; sm.l[gh] = ol * cv + ps; sm.corr[gh] = cv; }
            }
            prim::block_sync();
        }
        mla_rescale<NT>(o, sm.corr + (hg << 4u), g);
        if (do_lo) mla_pv_half<true, NT, 576u, 20u, true>(sm.kv[0], sm.p16[hg], 0u, d_base, vrow, vcol8, g, t, o);
        if (do_hi) mla_pv_half<true, NT, 576u, 20u, true>(sm.kv[1], sm.p16[hg], 8u, d_base, vrow, vcol8, g, t, o);
        if (has_next) prim::block_sync();
    }
    if (a.splits > 1u && tid < 32u && sm.m[tid] > attn_neg_inf()) sm.m[tid] *= LN2;
    if (a.splits > 1u) prim::block_sync();
#if defined(MLA_ROT_OUT)
    if (a.splits == 1u) {
        float* s_out = reinterpret_cast<float*>(sm.kv);
#pragma unroll
        for (u32 gp = 0u; gp < 2u; gp++) {
            prim::block_sync();
            u32 ph0 = h0 + (gp << 4u);
            u32 pnh = (ph0 < a.heads) ? min(16u, a.heads - ph0) : 0u;
            if (pnh == 0u) continue;
            if (hg == gp) {
                const float* l_gp = sm.l + (gp << 4u);
#pragma unroll
                for (u32 hi = 0u; hi < 2u; hi++) {
                    u32 gh = g + (hi << 3u);
                    float sc = (gh < pnh && l_gp[gh] > 0.0f) ? (1.0f / l_gp[gh]) : 0.0f;
                    float v[8][2];
#pragma unroll
                    for (u32 nt = 0u; nt < 8u; nt++) { v[nt][0] = o[nt][hi * 2u]; v[nt][1] = o[nt][hi * 2u + 1u]; }
                    mma::wht64_o2(v, t, sc);
                    if (gh < pnh) {
                        float* dst = s_out + gh * 512u + d_base;
#pragma unroll
                        for (u32 nt = 0u; nt < 8u; nt++)
                            *reinterpret_cast<float2*>(dst + nt * 8u + (t << 1)) = make_float2(v[nt][0], v[nt][1]);
                    }
                }
            }
            prim::block_sync();
            mma::wht128_emit(s_out, a.part, row, a.heads, ph0, pnh, tid, MLA32_THREADS);
        }
        return;
    }
#endif
    u32 h_base = h0 + (hg << 4u);
    u32 nh = (h_base < a.heads) ? min(16u, a.heads - h_base) : 0u;
    if (nh > 0u) {
        attn_store_partials<NT, OUT_W, OUT_STRIDE>(
            a.part, o, sm.m + (hg << 4u), sm.l + (hg << 4u), row, a.heads, h_base, nh,
            split, a.splits, d_base, g, t, tid & 255u);
    }
}

extern "C" __global__ __launch_bounds__(MLA32_THREADS, 1) void tessera_mla_attend_32_512_int4(
    MLA_PARAMS(u8)) {
    __shared__ mla32_smem sm;
    mla_attend_32_int4_body(MLA_PACK_ARGS, sm);
}
