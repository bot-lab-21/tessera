// Cooperative 4-stream mHC epilogue helpers for fused ARX collectives.

#ifndef TESSERA_ARX_MHC_EPILOGUE_CUH
#define TESSERA_ARX_MHC_EPILOGUE_CUH

#if defined(TESSERA_CUDA)

namespace arx {
using namespace tessera;

struct MhcArgs {
    u64 send_p;
    u64 recv_p;
    u64 flag_p;
    u64 ctl_p;
    u64 state_p;
    u64 blocks_p;
    u64 from_p;
    u64 hyper_p;
    u64 post_p;
    u64 comb_p;
    u64 w_p;
    u64 scale_p;
    u64 base_p;
    u64 pre_sc_p;
    u64 pre_gain_p;
    u64 out_pre_p;
    u64 out_proj_p;
    u64 out_hyper_p;
    u64 mhc_sc_p;
    u64 timeout;
    u32 rows;
    u32 dim;
    u32 step_rows;
    u32 sc_tiles;
    u32 scale_post;
    u32 fused;
    u32 sh_iters;
    u32 sh_eps;
    u32 sh_stride;
    u32 sh_off;
    u32 rms_eps;
    u32 pre_hc_eps;
    u32 pre_norm_eps;
    u32 pre_stride;
    u32 mask;
    u32 me;
    u32 nr;
    u32 lanes;
};

template <bool PreMix>
TESSERA_FN void am_init_tile(const MhcArgs& a, u32 r0, u32 r_end, u32 tid,
                             float (&sm_c)[16][16], float (&sm_p)[16][4],
                             float (&sm_pre)[PreMix ? 16 : 1][4]) {
    u32 pb = (a.mask >> 2u) & 1u;
    u32 cb = (a.mask >> 3u) & 1u;
    pr_init_tables<16u, 256u>(
        reinterpret_cast<const void*>(a.post_p),
        reinterpret_cast<const void*>(a.comb_p),
        r0,
        r_end,
        prim::from_bits(a.scale_post),
        a.fused,
        a.sh_iters,
        prim::from_bits(a.sh_eps),
        a.sh_stride,
        a.sh_off,
        pb,
        cb,
        tid,
        sm_c,
        sm_p);
    if constexpr (PreMix) {
        pr_init_pre_sm<16u>(
            reinterpret_cast<const void*>(a.pre_sc_p),
            r0,
            r_end,
            a.pre_stride,
            prim::from_bits(a.pre_hc_eps),
            (a.mask >> 7u) & 1u,
            tid,
            sm_pre);
    }
}

template <bool W_F32>
TESSERA_FN void am_sw8(u32 (&sw)[8][24][32], const void* wp, u32 k, u32 dim, u32 kb, u32 tid) {
    u32 sl = tid >> 5u;
    u32 st = sl >> 1u;
    u32 half = sl & 1u;
    u32 t_l = tid & 31u;
    u64 col_base = u64(st) * u64(dim) + u64(kb) + u64(half << 6u);
#pragma unroll
    for (u32 i = 0u; i < 6u; i++) {
        u32 idx = t_l + (i << 5u);
        u32 wr = idx >> 3u;
        u32 wc4 = idx & 7u;
        u32 swz = (wc4 ^ (wr & 7u)) << 2u;
        u64 off = u64(wr) * u64(k) + col_base + u64(wc4 << 3u);
        if constexpr (W_F32) {
            const float* fp = static_cast<const float*>(wp) + off;
            uint2 lo = mhc_f4_u2(mhc_ld_nc4(fp));
            uint2 hi = mhc_f4_u2(mhc_ld_nc4(fp + 4u));
            *reinterpret_cast<uint4*>(&sw[sl][wr][swz]) = make_uint4(lo.x, lo.y, hi.x, hi.y);
        } else {
            matmul::cp16(&sw[sl][wr][swz], static_cast<const u16*>(wp) + off, true);
        }
    }
    if constexpr (!W_F32) {
        matmul::cp_commit();
    }
}

template <bool WithSx, bool PreMix>
TESSERA_FN uint4 am_mix8(uint4 yu, uint4 h0, uint4 h1, uint4 h2, uint4 h3, u16* op, u64 dim,
                         const float* sc, const float* sp, u32* sx_slot, const float* sp_pre,
                         u16* opp, bool st_pre, float& hss, float& pss) {
    float4 yl = mhc_u2_f4(yu.x, yu.y);
    float4 yh = mhc_u2_f4(yu.z, yu.w);
    float4 pl = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 ph = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 h0l = mhc_u2_f4(h0.x, h0.y);
    float4 h1l = mhc_u2_f4(h1.x, h1.y);
    float4 h2l = mhc_u2_f4(h2.x, h2.y);
    float4 h3l = mhc_u2_f4(h3.x, h3.y);
    uint2 lo_s[4];
#pragma unroll
    for (u32 s = 0u; s < 4u; s++) {
        float pi = sp[s];
        float4 ol = mhc_lin4(h0l, h1l, h2l, h3l, sc[s * 4u], sc[s * 4u + 1u], sc[s * 4u + 2u],
                             sc[s * 4u + 3u]);
        float4 fl = make_float4(
            fmaf(pi, yl.x, ol.x),
            fmaf(pi, yl.y, ol.y),
            fmaf(pi, yl.z, ol.z),
            fmaf(pi, yl.w, ol.w));
        uint2 lo = mhc_f4_u2(fl);
        lo_s[s] = lo;
        if constexpr (WithSx) {
            float4 ml = mhc_u2_f4(lo.x, lo.y);
            hss = fmaf(ml.x, ml.x, fmaf(ml.y, ml.y, fmaf(ml.z, ml.z, fmaf(ml.w, ml.w, hss))));
            if constexpr (PreMix) {
                float pw = sp_pre[s];
                pl = make_float4(
                    fmaf(pw, ml.x, pl.x),
                    fmaf(pw, ml.y, pl.y),
                    fmaf(pw, ml.z, pl.z),
                    fmaf(pw, ml.w, pl.w));
            }
        }
    }
    float4 h0h = mhc_u2_f4(h0.z, h0.w);
    float4 h1h = mhc_u2_f4(h1.z, h1.w);
    float4 h2h = mhc_u2_f4(h2.z, h2.w);
    float4 h3h = mhc_u2_f4(h3.z, h3.w);
#pragma unroll
    for (u32 s = 0u; s < 4u; s++) {
        float pi = sp[s];
        float4 oh = mhc_lin4(h0h, h1h, h2h, h3h, sc[s * 4u], sc[s * 4u + 1u], sc[s * 4u + 2u],
                             sc[s * 4u + 3u]);
        float4 fh = make_float4(
            fmaf(pi, yh.x, oh.x),
            fmaf(pi, yh.y, oh.y),
            fmaf(pi, yh.z, oh.z),
            fmaf(pi, yh.w, oh.w));
        uint2 hi = mhc_f4_u2(fh);
        uint4 ov = make_uint4(lo_s[s].x, lo_s[s].y, hi.x, hi.y);
        *reinterpret_cast<uint4*>(op + u64(s) * dim) = ov;
        if constexpr (WithSx) {
            *reinterpret_cast<uint4*>(sx_slot + s * 1024u) = ov;
            float4 mh = mhc_u2_f4(hi.x, hi.y);
            hss = fmaf(mh.x, mh.x, fmaf(mh.y, mh.y, fmaf(mh.z, mh.z, fmaf(mh.w, mh.w, hss))));
            if constexpr (PreMix) {
                float pw = sp_pre[s];
                ph = make_float4(
                    fmaf(pw, mh.x, ph.x),
                    fmaf(pw, mh.y, ph.y),
                    fmaf(pw, mh.z, ph.z),
                    fmaf(pw, mh.w, ph.w));
            }
        }
    }
    if constexpr (PreMix) {
        uint2 plo = mhc_f4_u2(pl);
        uint2 phi = mhc_f4_u2(ph);
        uint4 pre_u4 = make_uint4(plo.x, plo.y, phi.x, phi.y);
        if (st_pre) {
            *reinterpret_cast<uint4*>(opp) = pre_u4;
        }
        pss = fmaf(
            pl.x,
            pl.x,
            fmaf(
                pl.y,
                pl.y,
                fmaf(
                    pl.z,
                    pl.z,
                    fmaf(
                        pl.w,
                        pl.w,
                        fmaf(
                            ph.x,
                            ph.x,
                            fmaf(ph.y, ph.y, fmaf(ph.z, ph.z, fmaf(ph.w, ph.w, pss))))))));
        return pre_u4;
    }
    return make_uint4(0u, 0u, 0u, 0u);
}

TESSERA_FN void am_p2_pre(u16* opp, const void* gain, u32 gr, u32 p_r1, u32 dim, u32 c0, u32 c1,
                          u32 c_lane, u32 gb, float inv0, bool keep_pre, uint4 saved_pre) {
    if (gr >= p_r1) return;
    u64 row_off = u64(gr) * u64(dim);
    if (keep_pre) {
        u32 col = (c0 << 7u) + (c_lane << 3u);
        float4 gl, gh;
        pr_load_gain8(gain, col, gb, gl, gh);
        pr_norm_write(opp + row_off + u64(col), saved_pre, gl, gh, inv0);
        return;
    }
    for (u32 ci = c1; ci-- > c0;) {
        u32 col = (ci << 7u) + (c_lane << 3u);
        u16* dst = opp + row_off + u64(col);
        float4 gl, gh;
        pr_load_gain8(gain, col, gb, gl, gh);
        pr_norm_write(dst, *reinterpret_cast<const uint4*>(dst), gl, gh, inv0);
    }
}

struct MhcScratch {
    float* part;
    float* inv;
    u32* cnt;
    u32* gcnt;
    u64* done;
    u64* ggen;
};

TESSERA_FN MhcScratch am_scratch(u64 base, u32 cap) {
    u64 off_inv = u64(cap) * 2ull * 448ull * 4ull;
    u64 off_cnt = off_inv + u64(cap) * 2ull * 16ull * 4ull;
    u64 off_done = (off_cnt + u64(cap) * 2ull * 4ull + 15ull) & ~15ull;
    u64 off_g = off_done + u64(cap) * 2ull * 8ull;
    return {
        reinterpret_cast<float*>(base),
        reinterpret_cast<float*>(base + off_inv),
        reinterpret_cast<u32*>(base + off_cnt),
        reinterpret_cast<u32*>(base + off_g),
        reinterpret_cast<u64*>(base + off_done),
        reinterpret_cast<u64*>(base + off_g + 8ull),
    };
}

template <bool PreMix, bool W_F32>
TESSERA_FN bool am_rms_preload(const MhcArgs& a, u32 p_r0, u32 p_r1, float (&sm_c)[16][16],
                               float (&sm_p)[16][4], float (&sm_pre)[PreMix ? 16 : 1][4],
                               u32 (&sw)[8][24][32]) {
    u32 p_tiles = (p_r1 - p_r0 + 15u) >> 4u;
    u32 active_tiles = min(p_tiles, gridDim.x);
    u32 total = a.dim >> 7u;
    u32 ks = (p_tiles < gridDim.x) ? min(total, gridDim.x / active_tiles) : 1u;
    if (blockIdx.x >= active_tiles * ks) return false;
    u32 tile_idx = (ks > 1u) ? (blockIdx.x / ks) : blockIdx.x;
    u32 sp = (ks > 1u) ? (blockIdx.x - tile_idx * ks) : 0u;
    u32 kb = ((ks > 1u) ? ((total * sp) / ks) : 0u) << 7u;
    am_init_tile<PreMix>(a, p_r0 + (tile_idx << 4u), p_r1, threadIdx.x, sm_c, sm_p, sm_pre);
    am_sw8<W_F32>(sw, reinterpret_cast<const void*>(a.w_p), a.dim << 2u, a.dim, kb, threadIdx.x);
    return true;
}

template <bool PreMix, bool W_F32, typename LoadY>
TESSERA_FN void am_rms_piece(const MhcArgs& a, u32 p_r0, u32 p_r1, u64 wslot, u64 tag,
                             bool preloaded, LoadY&& load_y,
                             float (&sm_c)[16][16], float (&sm_p)[16][4],
                             float (&sm_pre)[PreMix ? 16 : 1][4], float (&sm_inv_h)[16],
                             float (&sm_inv_p)[PreMix ? 16 : 1], u32 (&sx)[8][16][32],
                             u32 (&sw)[8][24][32]) {
    u32 p_rows = p_r1 - p_r0;
    u32 p_tiles = (p_rows + 15u) >> 4u;
    u32 active_tiles = min(p_tiles, gridDim.x);
    u32 total = a.dim >> 7u;
    u32 ks = (p_tiles < gridDim.x) ? min(total, gridDim.x / active_tiles) : 1u;
    if (blockIdx.x >= active_tiles * ks) return;
    u32 tile_idx = (ks > 1u) ? (blockIdx.x / ks) : blockIdx.x;
    u32 sp = (ks > 1u) ? (blockIdx.x - tile_idx * ks) : 0u;
    u32 c0 = (ks > 1u) ? ((total * sp) / ks) : 0u;
    u32 c1 = (ks > 1u) ? ((total * (sp + 1u)) / ks) : total;
    bool keep_pre = PreMix && (c1 - c0 == 1u);
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 g = lane >> 2u;
    u32 tg = lane & 3u;
    u32 r_l = tid >> 4u;
    u32 c_lane = tid & 15u;
    u32 half = c_lane >> 3u;
    u32 swz_x = ((c_lane & 7u) ^ (r_l & 7u)) << 2u;
    u32 k = a.dim << 2u;
    u32 sc_b = (a.mask >> 4u) & 1u;
    u32 bs_b = (a.mask >> 5u) & 1u;
    u32 ob = (a.mask >> 6u) & 1u;
    u32 gb = (a.mask >> 8u) & 1u;
    const u16* hp = reinterpret_cast<const u16*>(a.hyper_p);
    const void* wp = reinterpret_cast<const void*>(a.w_p);
    const void* scale = reinterpret_cast<const void*>(a.scale_p);
    const void* base = reinterpret_cast<const void*>(a.base_p);
    const void* gain = reinterpret_cast<const void*>(a.pre_gain_p);
    u16* ohp = reinterpret_cast<u16*>(a.out_hyper_p);
    u16* opp = reinterpret_cast<u16*>(a.out_pre_p);
    void* out_proj = reinterpret_cast<void*>(a.out_proj_p);
    float rms_eps = prim::from_bits(a.rms_eps);
    float pre_eps = prim::from_bits(a.pre_norm_eps);
    __shared__ u32 is_last;

    for (u32 r_tile = tile_idx; r_tile < p_tiles; r_tile += active_tiles) {
        u32 r0 = p_r0 + (r_tile << 4u);
        u32 gr = r0 + r_l;
        bool use_pre = preloaded && (r_tile == tile_idx);
        if (!use_pre) {
            am_init_tile<PreMix>(a, r0, p_r1, tid, sm_c, sm_p, sm_pre);
            __syncthreads();
        }
        float acc[3][4] = {};
        float pss0 = 0.0f;
        float hss0 = 0.0f;
        uint4 saved_pre = make_uint4(0u, 0u, 0u, 0u);
        for (u32 ci = c0; ci < c1; ci++) {
            u32 kb = ci << 7u;
            u32 col = kb + (c_lane << 3u);
            if (!(use_pre && ci == c0)) {
                am_sw8<W_F32>(sw, wp, k, a.dim, kb, tid);
            }
            uint4 yu = load_y(gr, col, gr < p_r1);
            if (gr < p_r1) {
                const u16* hr = hp + u64(gr) * 4ull * u64(a.dim) + u64(col);
                u16* dst_h = ohp + u64(gr) * 4ull * u64(a.dim) + u64(col);
                u16* dst_p = PreMix ? (opp + u64(gr) * u64(a.dim) + u64(col)) : nullptr;
                const float* pre_row = PreMix ? sm_pre[PreMix ? r_l : 0u] : nullptr;
                saved_pre = am_mix8<true, PreMix>(
                    yu,
                    *reinterpret_cast<const uint4*>(hr),
                    *reinterpret_cast<const uint4*>(hr + a.dim),
                    *reinterpret_cast<const uint4*>(hr + 2ull * u64(a.dim)),
                    *reinterpret_cast<const uint4*>(hr + 3ull * u64(a.dim)),
                    dst_h,
                    u64(a.dim),
                    sm_c[r_l],
                    sm_p[r_l],
                    &sx[half][r_l][swz_x],
                    pre_row,
                    dst_p,
                    !keep_pre,
                    hss0,
                    pss0);
            } else {
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (u32 s = 0u; s < 4u; s++) {
                    *reinterpret_cast<uint4*>(&sx[(s << 1u) | half][r_l][swz_x]) = z;
                }
            }
            if constexpr (!W_F32) {
                matmul::cp_wait0();
            }
            __syncthreads();
            mhc_mma_ldm<false, 16u>(sx[warp], 0u, sw[warp], lane, acc);
            if (ci + 1u < c1) {
                __syncthreads();
            }
        }
        for (u32 o = 1u; o < 16u; o <<= 1u) {
            if constexpr (PreMix) {
                pss0 += __shfl_xor_sync(0xFFFFFFFFu, pss0, o);
            }
            hss0 += __shfl_xor_sync(0xFFFFFFFFu, hss0, o);
        }
        if (warp != 0u) {
            mhc_stash_a12(reinterpret_cast<float*>(&sx[warp][0][0]), lane, acc);
        }
        __syncthreads();

        if (ks == 1u) {
            if (c_lane == 0u) {
                sm_inv_h[r_l] = rsqrtf(hss0 / float(k) + rms_eps);
                if constexpr (PreMix) {
                    sm_inv_p[r_l] = rsqrtf(pss0 / float(a.dim) + pre_eps);
                }
            }
            __syncthreads();
            if (warp == 0u) {
#pragma unroll
                for (u32 wi = 1u; wi < 8u; wi++) {
                    mhc_add_a12(reinterpret_cast<const float*>(&sx[wi][0][0]), lane, acc);
                }
                u32 gr_lo = r0 + g;
                u32 gr_hi = r0 + g + 8u;
                float inv_lo = sm_inv_h[g];
                float inv_hi = sm_inv_h[g + 8u];
#pragma unroll
                for (u32 nt = 0u; nt < 3u; nt++) {
                    u32 cc0 = nt * 8u + (tg << 1u);
                    u32 cc1 = cc0 + 1u;
                    u32 si = (cc0 < 4u) ? 0u : ((cc0 < 8u) ? 1u : 2u);
                    float sv = mhc_load_f(scale, u64(si), sc_b);
                    float b0 = mhc_load_f(base, u64(cc0), bs_b);
                    float b1 = mhc_load_f(base, u64(cc1), bs_b);
                    if (gr_lo < p_r1) {
                        u64 row_lo = u64(gr_lo) * 24ull;
                        mhc_store_f(out_proj, row_lo + cc0, fmaf(acc[nt][0] * inv_lo, sv, b0), ob);
                        mhc_store_f(out_proj, row_lo + cc1, fmaf(acc[nt][1] * inv_lo, sv, b1), ob);
                    }
                    if (gr_hi < p_r1) {
                        u64 row_hi = u64(gr_hi) * 24ull;
                        mhc_store_f(out_proj, row_hi + cc0, fmaf(acc[nt][2] * inv_hi, sv, b0), ob);
                        mhc_store_f(out_proj, row_hi + cc1, fmaf(acc[nt][3] * inv_hi, sv, b1), ob);
                    }
                }
            }
            if constexpr (PreMix) {
                am_p2_pre(opp, gain, gr, p_r1, a.dim, c0, c1, c_lane, gb, sm_inv_p[r_l], keep_pre,
                          saved_pre);
            }
            if (r_tile + active_tiles < p_tiles) {
                __syncthreads();
            }
            continue;
        }

        MhcScratch sc = am_scratch(a.mhc_sc_p, a.sc_tiles);
        u64 slot = wslot * u64(a.sc_tiles) + u64(tile_idx);
        u64 tbase = (wslot * u64(a.sc_tiles) + u64(tile_idx) * u64(ks)) * 448ull;
        u64 bp = tbase + u64(sp) * 448ull;
        if (warp == 0u) {
#pragma unroll
            for (u32 wi = 1u; wi < 8u; wi++) {
                mhc_add_a12(reinterpret_cast<const float*>(&sx[wi][0][0]), lane, acc);
            }
#pragma unroll
            for (u32 nt = 0u; nt < 3u; nt++) {
                u32 cc0 = nt * 8u + (tg << 1u);
                sc.part[bp + u64(g * 28u + cc0)] = acc[nt][0];
                sc.part[bp + u64(g * 28u + cc0 + 1u)] = acc[nt][1];
                sc.part[bp + u64((g + 8u) * 28u + cc0)] = acc[nt][2];
                sc.part[bp + u64((g + 8u) * 28u + cc0 + 1u)] = acc[nt][3];
            }
        }
        if (c_lane == 0u) {
            sc.part[bp + u64(r_l * 28u + 24u)] = pss0;
            sc.part[bp + u64(r_l * 28u + 25u)] = hss0;
            sc.part[bp + u64(r_l * 28u + 26u)] = 0.0f;
            sc.part[bp + u64(r_l * 28u + 27u)] = 0.0f;
        }
        __threadfence();
        __syncthreads();
        if (tid == 0u) {
            is_last = (prim::fetch_add_gpu(sc.cnt + slot, 1u) + 1u == ks) ? 1u : 0u;
            if (is_last) {
                prim::store_relaxed_gpu(sc.cnt + slot, 0u);
            }
        }
        __syncthreads();
        u32 tile_rows = min(16u, p_r1 - r0);
        if (is_last) {
            float4* sm_red = reinterpret_cast<float4*>(&sx[0][0][0]);
            mhc_red_f4<256u>(sc.part + tbase, ks, 112u, tile_rows * 7u, tid, sm_red);
            const float* tot = reinterpret_cast<const float*>(sm_red);
            if (tid < tile_rows) {
                if constexpr (PreMix) {
                    float ivp = rsqrtf(tot[tid * 28u + 24u] / float(a.dim) + pre_eps);
                    sc.inv[slot * 16ull + u64(tid)] = ivp;
                    sm_inv_p[tid] = ivp;
                }
                sm_inv_h[tid] = rsqrtf(tot[tid * 28u + 25u] / float(k) + rms_eps);
            }
            if constexpr (PreMix) {
                __threadfence();
            }
            __syncthreads();
            for (u32 idx = tid; idx < tile_rows * 24u; idx += 256u) {
                u32 rl = idx / 24u;
                u32 col = idx - rl * 24u;
                u32 si = (col < 4u) ? 0u : ((col < 8u) ? 1u : 2u);
                float sv = mhc_load_f(scale, u64(si), sc_b);
                float bv = mhc_load_f(base, u64(col), bs_b);
                float out_v = fmaf(tot[rl * 28u + col] * sm_inv_h[rl], sv, bv);
                mhc_store_f(out_proj, u64(r0 + rl) * 24ull + col, out_v, ob);
            }
            if (tid == 0u) {
                __threadfence();
                prim::store_release_gpu64(sc.done + slot, tag);
            }
        } else {
            if (tid == 0u) {
                for (u32 s = 1u; prim::load_acquire_gpu64(sc.done + slot) < tag; s++) {
                    if (s >= 4096u) prim::pause();
                }
            }
            __syncthreads();
            if constexpr (PreMix) {
                if (tid < tile_rows) {
                    sm_inv_p[tid] = __ldcg(sc.inv + slot * 16ull + u64(tid));
                }
            }
        }
        if constexpr (PreMix) {
            __syncthreads();
            float inv0 = (r_l < tile_rows) ? sm_inv_p[r_l] : 0.0f;
            am_p2_pre(opp, gain, gr, p_r1, a.dim, c0, c1, c_lane, gb, inv0, keep_pre, saved_pre);
        }
    }
}

TESSERA_FN void am_init_row(const MhcArgs& a, u32 row, u32 tid,
                            float (&sm_c)[16], float (&sm_p)[4]) {
    if (tid >= 32u) return;
    u32 pb = (a.mask >> 2u) & 1u;
    u32 cb = (a.mask >> 3u) & 1u;
    const void* comb = reinterpret_cast<const void*>(a.comb_p);
    const void* post = reinterpret_cast<const void*>(a.post_p);
    if (a.sh_iters > 0u) {
        u64 off = u64(row) * u64(a.sh_stride) + u64(a.sh_off) + tid;
        float raw = (tid < 16u) ? mhc_load_f(comb, off, cb) : 0.0f;
        float v = mhc_sinkhorn_16(raw, a.sh_iters, prim::from_bits(a.sh_eps));
        if (tid < 16u) {
            sm_c[(tid & 3u) * 4u + (tid >> 2u)] = v;
        }
    } else if (tid < 16u) {
        sm_c[tid] = mhc_load_f(comb, u64(row) * 16ull + tid, cb);
    }
    if (tid >= 16u && tid < 20u) {
        u32 pi = tid - 16u;
        u64 p_base = a.fused ? (u64(row) * 24ull + 4ull) : (u64(row) * 4ull);
        float pv = mhc_load_f(post, p_base + pi, pb);
        sm_p[pi] = a.fused ? (prim::from_bits(a.scale_post) * mhc_sig(pv)) : pv;
    }
}

TESSERA_FN void am_grid_barrier(const MhcArgs& a, u64 seq) {
    if (gridDim.x <= 1u || a.mhc_sc_p == 0ull) return;
    MhcScratch sc = am_scratch(a.mhc_sc_p, a.sc_tiles);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0u) {
        if (prim::fetch_add_gpu(sc.gcnt, 1u) + 1u == gridDim.x) {
            prim::store_relaxed_gpu(sc.gcnt, 0u);
            prim::store_release_gpu64(sc.ggen, seq);
        } else {
            for (u32 s = 1u; prim::load_acquire_gpu64(sc.ggen) < seq; s++) {
                if (s >= 4096u) prim::pause();
            }
        }
    }
    __syncthreads();
}

TESSERA_FN u32 am_rms_group(u32 cr, u32 n_p) {
    if (n_p <= 1u) return 1u;
    u32 pr = cr / n_p;
    u32 g = 1u;
    while (g < n_p) {
        u32 br = g * pr;
        if (br >= 64u && ((br & 15u) == 0u || (cr & 15u) != 0u)) {
            break;
        }
        g <<= 1u;
    }
    return g;
}

TESSERA_FN uint4 am_fp8_pair(uint4 lo, uint4 hi, bool odd) {
    uint4 sh = make_uint4(
        __shfl_xor_sync(0xFFFFFFFFu, hi.x, 1u),
        __shfl_xor_sync(0xFFFFFFFFu, hi.y, 1u),
        __shfl_xor_sync(0xFFFFFFFFu, hi.z, 1u),
        __shfl_xor_sync(0xFFFFFFFFu, hi.w, 1u));
    return odd ? sh : lo;
}

template <typename LoadY>
TESSERA_FN void am_post_piece(const MhcArgs& a, u32 p_r0, u32 p_r1, bool preloaded,
                              LoadY&& load_y, float (&sm_c)[16], float (&sm_p)[4]) {
    u32 p_rows = p_r1 - p_r0;
    u32 cnt = a.dim >> 3u;
    u32 tid = threadIdx.x;
    u32 bpr = (p_rows < gridDim.x) ? min((cnt + 255u) >> 8u, gridDim.x / p_rows) : 1u;
    u32 row_step = min(p_rows, gridDim.x / bpr);
    if (blockIdx.x >= row_step * bpr) return;
    u32 row_idx = blockIdx.x / bpr;
    u32 blk = blockIdx.x - row_idx * bpr;
    u32 iters = (cnt + bpr * 256u - 1u) / (bpr * 256u);
    const u16* hp = reinterpret_cast<const u16*>(a.hyper_p);
    u16* ohp = reinterpret_cast<u16*>(a.out_hyper_p);
    float dummy = 0.0f;
    for (u32 r = row_idx; r < p_rows; r += row_step) {
        u32 row = p_r0 + r;
        if (!(preloaded && r == row_idx)) {
            am_init_row(a, row, tid, sm_c, sm_p);
            __syncthreads();
        }
        for (u32 it = 0u; it < iters; it++) {
            u32 j = (it * bpr + blk) * 256u + tid;
            bool ok = j < cnt;
            u32 col = ok ? (j << 3u) : 0u;
            uint4 yu = load_y(row, col, ok);
            if (ok) {
                const u16* hr = hp + u64(row) * 4ull * u64(a.dim) + u64(col);
                u16* dst_h = ohp + u64(row) * 4ull * u64(a.dim) + u64(col);
                am_mix8<false, false>(
                    yu,
                    *reinterpret_cast<const uint4*>(hr),
                    *reinterpret_cast<const uint4*>(hr + a.dim),
                    *reinterpret_cast<const uint4*>(hr + 2ull * u64(a.dim)),
                    *reinterpret_cast<const uint4*>(hr + 3ull * u64(a.dim)),
                    dst_h,
                    u64(a.dim),
                    sm_c,
                    sm_p,
                    nullptr,
                    nullptr,
                    nullptr,
                    false,
                    dummy,
                    dummy);
            }
        }
        if (r + row_step < p_rows) {
            __syncthreads();
        }
    }
}

}  // namespace arx

#endif
#endif
