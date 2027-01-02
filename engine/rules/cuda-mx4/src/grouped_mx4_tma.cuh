// Warp-specialized 3D TMA MXFP4 grouped gate+up+SwiGLU kernel.
#if defined(TESSERA_CUDA) && !defined(DS41_MX4_NO_TMA)

struct alignas(64) Mx4TmaDesc {
    unsigned long long opaque[16];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

constexpr u32 DS41_MX4_TMA_THR = 416u;
constexpr u32 DS41_MX4_TMA_BLK = 1u;
constexpr u32 MX4_TMA_SA = 49152u;
constexpr u32 MX4_TMA_SWS = 81920u;
constexpr u32 MX4_TMA_SXS = 88064u;
constexpr u32 MX4_TMA_TID = 92672u;
constexpr u32 MX4_TMA_FULL = 92680u;
constexpr u32 MX4_TMA_EMPTY = 92696u;
constexpr u32 MX4_TMA_TINFO = 92768u;

struct Mx4TmaCfg {
    const u32* offsets;
    const u32* tile_meta;
    u8* oq;
    u8* os;
    u32 n, k_steps, n_tiles, total_m;
    float lim;
};

struct alignas(1024) Mx4TmaSmem {
    u8 sw[2][2][96][128];
    u8 sa[2][128][128];
    u32 sws[2][2][96][4];
    u32 sxs[2][128][4];
    int rows[128];
    u32 tile_id[2];
    u64 full[2];
    u64 empty[2];
    Mx4TmaCfg cfg;
    u32 tile_info[2][4];
};
static_assert(sizeof(Mx4TmaSmem) <= 93184u, "guq_tma smem");
static_assert(sizeof(Mx4TmaCfg) == 56u && MX4_TMA_EMPTY + 16u + sizeof(Mx4TmaCfg) == MX4_TMA_TINFO,
              "guq_tma tinfo");

static __device__ __forceinline__ u32 tma_smem(const void* p) {
    return static_cast<u32>(__cvta_generic_to_shared(p));
}
static __device__ __forceinline__ u32 tma_ld_s32(u32 addr) {
    u32 v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr));
    return v;
}
static __device__ __forceinline__ void tma_ldm_x4(u32 d[4], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
}
static __device__ __forceinline__ void tma_ldm_b4(u32 d[4], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n16.x4.shared.b8x16.b4x16_p64 {%0,%1,%2,%3}, [%4];"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
}
static __device__ __forceinline__ void tma_mbar_init(u64* bar, u32 n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tma_smem(bar)), "r"(n));
}
static __device__ __forceinline__ void tma_mbar_tx(u64* bar, u32 bytes) {
    asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], %1;\n"
                 :: "r"(tma_smem(bar)), "r"(bytes) : "memory");
}
static __device__ __forceinline__ bool tma_elect() {
    u32 pred;
    asm volatile("{\n .reg .pred p;\n elect.sync _|p, 0xFFFFFFFF;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(pred));
    return pred != 0u;
}
static __device__ __forceinline__ void tma_mbar_arr(u64* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(tma_smem(bar)) : "memory");
}
static __device__ __forceinline__ void tma_mbar_arr32(u32 addr) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(addr) : "memory");
}
static __device__ __forceinline__ void tma_mbar_wait(u64* bar, u32 phase) {
    asm volatile("{.reg .pred p; TM_W0: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;"
                 " @!p bra TM_W0;}\n" :: "r"(tma_smem(bar)), "r"(phase) : "memory");
}
static __device__ __forceinline__ void tma_mbar_wait32(u32 addr, u32 phase) {
    asm volatile("{.reg .pred p; TM_W1: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;"
                 " @!p bra TM_W1;}\n" :: "r"(addr), "r"(phase) : "memory");
}
static __device__ __forceinline__ void tma_cp_3d(
    void* dst, const Mx4TmaDesc* desc, u32 c0, u32 c1, u32 c2, u64* bar) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3, %4}], [%5];\n"
        :: "r"(tma_smem(dst)), "l"(desc), "r"(c0), "r"(c1), "r"(c2), "r"(tma_smem(bar))
        : "memory");
}
static __device__ __forceinline__ void tma_cp_3dh(
    void* dst, const Mx4TmaDesc* desc, u32 c0, u32 c1, u32 c2, u64* bar, u64 pol) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
        ".L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
        :: "r"(tma_smem(dst)), "l"(desc), "r"(c0), "r"(c1), "r"(c2), "r"(tma_smem(bar)), "l"(pol)
        : "memory");
}
static __device__ __forceinline__ void tma_pf_3d(
    const Mx4TmaDesc* desc, u32 c0, u32 c1, u32 c2) {
    asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0, {%1, %2, %3}];\n"
                 :: "l"(desc), "r"(c0), "r"(c1), "r"(c2));
}
static __device__ __forceinline__ void tma_cp_g4h(
    void* dst, const Mx4TmaDesc* desc, u32 col, int r0, int r1, int r2, int r3, u64* bar,
    u64 pol) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
        ".mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;\n"
        :: "r"(tma_smem(dst)), "l"(desc), "r"(col), "r"(r0), "r"(r1), "r"(r2), "r"(r3),
           "r"(tma_smem(bar)), "l"(pol) : "memory");
}

// Register-only 3-shuffle SwiGLU MXFP8 row epilogue.
static __device__ __forceinline__ void tma_epi_row(
    float g0, float g1, float g2, float g3, float g4, float g5, float g6, float g7,
    float u0, float u1, float u2, float u3, float u4, float u5, float u6, float u7,
    float lim, u8* oq, u8* os, u64 s_row, u32 col_blk, u32 n, u32 t4, bool ok, u64 ef) {
    float s0 = mx4_swiglu(g0, u0, lim), s1 = mx4_swiglu(g1, u1, lim);
    float s2 = mx4_swiglu(g2, u2, lim), s3 = mx4_swiglu(g3, u3, lim);
    float s4 = mx4_swiglu(g4, u4, lim), s5 = mx4_swiglu(g5, u5, lim);
    float s6 = mx4_swiglu(g6, u6, lim), s7 = mx4_swiglu(g7, u7, lim);
    u32 uam = max(mx4_u4(make_float4(s0, s1, s2, s3)), mx4_u4(make_float4(s4, s5, s6, s7)));
    uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
    uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 2u));
    float inv = 1.0f;
    u32 sc = (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
    u32 w0 = u32(mma::f2_e4m3x2(s0 * inv, s1 * inv))
        | (u32(mma::f2_e4m3x2(s2 * inv, s3 * inv)) << 16u);
    u32 w1 = u32(mma::f2_e4m3x2(s4 * inv, s5 * inv))
        | (u32(mma::f2_e4m3x2(s6 * inv, s7 * inv)) << 16u);
    u32 x0 = __shfl_xor_sync(0xFFFFFFFFu, w0, 1u);
    u32 x1 = __shfl_xor_sync(0xFFFFFFFFu, w1, 1u);
    bool odd = (t4 & 1u) != 0u;
    u32 sel = odd ? 0x7632u : 0x5410u;
    u32 v_lo = __byte_perm(odd ? x0 : w0, odd ? w0 : x0, sel);
    u32 v_hi = __byte_perm(odd ? x1 : w1, odd ? w1 : x1, sel);
    bool hi2 = (t4 & 2u) != 0u;
    u32 mine = hi2 ? v_hi : v_lo;
    u32 peer = __shfl_xor_sync(0xFFFFFFFFu, hi2 ? v_lo : v_hi, 2u);
    u32 out_lo = hi2 ? peer : mine, out_hi = hi2 ? mine : peer;
    if (ok) {
        u32 col = (col_blk << 5u) + (t4 << 3u);
        asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                     :: "l"(oq + s_row * u64(n) + u64(col)), "r"(out_lo), "r"(out_hi), "l"(ef)
                     : "memory");
        if (t4 == 0u) os[s_row * u64(n >> 5u) + u64(col_blk)] = static_cast<u8>(sc);
    }
}

static __device__ __forceinline__ void tma_decode(
    u32 lin, u32 total_m, u32 n_tiles, const u32* offsets, const u32* tile_meta,
    u32& e, u32& m0, u32& n0, u32& start, u32& n_tok) {
    constexpr u32 GM = DS41_MX4_GM;
    u32 mg = lin / (GM * n_tiles), rem = lin - mg * (GM * n_tiles);
    u32 gm_size = min(total_m - mg * GM, GM);
    u32 n_tile = rem / gm_size, m_tile = mg * GM + (rem - n_tile * gm_size);
    e = tile_meta[1u + 2u * m_tile];
    m0 = tile_meta[2u + 2u * m_tile];
    n0 = n_tile * 96u;
    start = offsets[e];
    n_tok = offsets[e + 1u] - start;
}

// Shifts unpacked FP4 weights and issues paired block-scaled MMAs.
template <u32 NMI, u32 CI>
static __device__ __forceinline__ void tma_mma2(
    float acc[2][8][4], const u32 af[NMI][4], u32 b[4], const u32 sa[NMI], u32 sb0, u32 sb1, u16 bid) {
    b[0] <<= 2u; b[1] <<= 2u; b[2] <<= 2u; b[3] <<= 2u;
    u32 wa[2] = {b[0], b[1]}, wb[2] = {b[2], b[3]};
#pragma unroll
    for (u32 mi = 0u; mi < NMI; mi++) {
        mx4_mma_bid(acc[mi][CI], af[mi], wa, sa[mi], sb0, bid);
        mx4_mma_bid(acc[mi][CI + 1u], af[mi], wb, sa[mi], sb1, bid);
    }
}

// Fused Gate+Up compute step reusing loaded A fragments.
template <u32 NMI, u32 ST>
static __device__ __forceinline__ void tma_comp_f(
    u32 sm_root, u32 sc_slot, u32 sp4, u32 c_geo, u32 off_bg, float acc[2][8][4]) {
    u32 a_r0 = c_geo & 127u, sa_r0 = (c_geo >> 7u) & 127u, wn_g = (c_geo >> 14u) & 127u;
    u32 a_half = (c_geo >> 21u) & 1u, w_half = (c_geo >> 22u) & 1u, w_sw0 = (c_geo >> 25u) & 7u;
    u32 sa[NMI];
    {
        u32 sxs_a = sm_root + MX4_TMA_SXS + (sc_slot << 11u) + (sa_r0 << 4u) + (sp4 << 2u);
#pragma unroll
        for (u32 i = 0u; i < NMI; i++) sa[i] = tma_ld_s32(sxs_a + (i << 8u));
    }
    u32 swg_a = sm_root + MX4_TMA_SWS + sc_slot * 3072u + (wn_g << 4u) + (sp4 << 2u);
    u32 sa_base = sm_root + MX4_TMA_SA + (ST << 14u) + (a_r0 << 7u);
    u32 sw_base = sm_root + ST * 24576u + off_bg;
    u32 s0 = tma_ld_s32(swg_a), s1 = tma_ld_s32(swg_a + 128u);
    u32 s2 = tma_ld_s32(swg_a + 256u), s3 = tma_ld_s32(swg_a + 384u);
    u32 s4 = tma_ld_s32(swg_a + 1536u), s5 = tma_ld_s32(swg_a + 1664u);
    u32 a_sw0 = a_r0 & 7u;
    u32 b0[4], b1[4];
    tma_ldm_b4(b0, sw_base + ((w_half ^ w_sw0) << 4u));
#pragma unroll
    for (u32 sb = 0u; sb < 4u; sb++) {
        u32 a_addr = sa_base + ((((sb << 1u) | a_half) ^ a_sw0) << 4u);
        u32 wg_addr = sw_base + ((((sb << 1u) | w_half) ^ w_sw0) << 4u);
        u32 af[NMI][4];
#pragma unroll
        for (u32 mi = 0u; mi < NMI; mi++) tma_ldm_x4(af[mi], a_addr + (mi << 11u));
        tma_ldm_b4(b1, wg_addr + 2048u);
        tma_mma2<NMI, 0u>(acc, af, b0, sa, s0, s1, u16(sb));
        tma_ldm_b4(b0, wg_addr + 12288u);
        tma_mma2<NMI, 2u>(acc, af, b1, sa, s2, s3, u16(sb));
        tma_ldm_b4(b1, wg_addr + 14336u);
        tma_mma2<NMI, 4u>(acc, af, b0, sa, s4, s5, u16(sb));
        if (sb + 1u < 4u) {
            tma_ldm_b4(b0, sw_base + (((((sb + 1u) << 1u) | w_half) ^ w_sw0) << 4u));
        }
        u32 s6 = tma_ld_s32(swg_a + 1792u), s7 = tma_ld_s32(swg_a + 1920u);
        tma_mma2<NMI, 6u>(acc, af, b1, sa, s6, s7, u16(sb));
        __syncwarp();
    }
}

// Producer warp claiming tiles dynamically via atomic counter.
static __device__ __forceinline__ void tma_produce(
    Mx4TmaSmem& sm, const u8* x_s, const u32* offsets, const u32* perm, const u32* tile_meta,
    u32 n, u32 k, u32 repeat, u32 count, u32 lane,
    const Mx4TmaDesc* wg_map, const Mx4TmaDesc* wgs_map, const Mx4TmaDesc* wu_map,
    const Mx4TmaDesc* wus_map, const Mx4TmaDesc* xq_map) {
    u32* d_ctr = const_cast<u32*>(offsets) + count + 1u;
    u32 total_m = tile_meta[0], k_blks = k >> 5u, k_steps = k >> 7u;
    u32 n_tiles = n / 96u, total_tiles = total_m * n_tiles;
    u64 xs_str = mx4_xs_stride(k_blks);
    u64 pol_ev = mx4_evict_pol(), pol_norm = mx4_norm_pol();
    u32 p_sc = 1u, p_t = 0u;
    for (;;) {
        u32 tile_id = 0xFFFFFFFFu;
        if (lane == 0u) {
            u32 got = atomicAdd(d_ctr, 1u);
            if (got == total_tiles + gridDim.x - 1u) *d_ctr = 0u;
            tile_id = (got < total_tiles) ? got : 0xFFFFFFFFu;
        }
        tile_id = __shfl_sync(0xFFFFFFFFu, tile_id, 0);
        if (tile_id == 0xFFFFFFFFu) {
            tma_mbar_wait(&sm.empty[0], 1u);
            if (lane == 0u) {
                sm.tile_id[p_t & 1u] = 0xFFFFFFFFu;
                tma_mbar_arr(&sm.full[0]);
            }
            break;
        }
        u32 e, m0, n0, start, n_tok;
        tma_decode(tile_id, total_m, n_tiles, offsets, tile_meta, e, m0, n0, start, n_tok);
        u32 rem_tok = (n_tok > m0) ? min(128u, n_tok - m0) : 0u;
        if (rem_tok == 0u) continue;
        u32 g4_cnt = (rem_tok + 3u) >> 2u;
        bool single_m = (n_tok <= 128u);
        if (m0 == 0u && tma_elect()) {
            tma_pf_3d(wg_map, 0u, n0, e);
            tma_pf_3d(wu_map, 0u, n0, e);
            if (k_steps > 1u) {
                tma_pf_3d(wg_map, 128u, n0, e);
                tma_pf_3d(wu_map, 128u, n0, e);
            }
        }
        int my_r[4];
        uint4 sv_cur[4];
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            u32 r = (j << 5u) + lane;
            int sr = (r < rem_tok)
                ? static_cast<int>(mx4_div_tk(__ldg(perm + start + m0 + r), repeat))
                : -1;
            my_r[j] = sr;
            sm.rows[r] = sr;
            sv_cur[j] = (sr >= 0 && k_steps > 0u)
                ? mx4_ld_ev256_4(x_s + u64(sr) * xs_str, pol_norm)
                : make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        }
        __syncwarp();
        u64 a_pol = (n0 + 96u < n) ? pol_norm : pol_ev;
#pragma unroll 1
        for (u32 ks = 0u; ks < k_steps; ks++) {
            u32 st = ks & 1u, eph = ((ks >> 1u) & 1u) ^ 1u;
            bool load_sc = (ks & 3u) == 0u;
            if (load_sc) p_sc ^= 1u;
            u64 wpol = (single_m && ((ks & 3u) == 3u)) ? pol_ev : pol_norm;
            u32 k_elem = ks << 7u;
            tma_mbar_wait(&sm.empty[st], eph);
            if (load_sc) {
#pragma unroll
                for (u32 j = 0u; j < 4u; j++) {
                    *reinterpret_cast<uint4*>(&sm.sxs[p_sc][(j << 5u) + lane][0]) = sv_cur[j];
                }
                __syncwarp();
            }
            if (tma_elect()) {
                if (ks == 0u) {
                    u32 ts = p_t & 1u;
                    sm.tile_id[ts] = tile_id;
                    sm.tile_info[ts][0] = m0;
                    sm.tile_info[ts][1] = n0;
                    sm.tile_info[ts][2] = start;
                    sm.tile_info[ts][3] = n_tok;
                }
                u32 tx = 2u * 96u * 64u + g4_cnt * 512u + (load_sc ? (2u * 96u * 16u) : 0u);
                tma_mbar_tx(&sm.full[st], tx);
                tma_cp_3dh(&sm.sw[st][0][0][0], wg_map, k_elem, n0, e, &sm.full[st], wpol);
                tma_cp_3dh(&sm.sw[st][1][0][0], wu_map, k_elem, n0, e, &sm.full[st], wpol);
                if (load_sc) {
                    u32 ks_col = ks << 2u;
                    tma_cp_3d(&sm.sws[p_sc][0][0][0], wgs_map, ks_col, n0, e, &sm.full[st]);
                    tma_cp_3d(&sm.sws[p_sc][1][0][0], wus_map, ks_col, n0, e, &sm.full[st]);
                }
                if (g4_cnt == 32u) {
#pragma unroll 1
                    for (u32 g0 = 0u; g0 < 32u; g0 += 8u) {
                        int4 rv[8];
#pragma unroll
                        for (u32 i = 0u; i < 8u; i++) {
                            rv[i] = *reinterpret_cast<const int4*>(&sm.rows[(g0 + i) << 2u]);
                        }
#pragma unroll
                        for (u32 i = 0u; i < 8u; i++) {
                            u32 r = (g0 + i) << 2u;
                            tma_cp_g4h(&sm.sa[st][r][0], xq_map, k_elem,
                                       rv[i].x, rv[i].y, rv[i].z, rv[i].w, &sm.full[st], a_pol);
                        }
                    }
                } else {
#pragma unroll 1
                    for (u32 g0 = 0u; g0 < g4_cnt; g0 += 4u) {
                        int4 rv[4];
#pragma unroll
                        for (u32 i = 0u; i < 4u; i++) {
                            rv[i] = *reinterpret_cast<const int4*>(&sm.rows[(g0 + i) << 2u]);
                        }
#pragma unroll
                        for (u32 i = 0u; i < 4u; i++) {
                            if (g0 + i < g4_cnt) {
                                u32 r = (g0 + i) << 2u;
                                tma_cp_g4h(&sm.sa[st][r][0], xq_map, k_elem,
                                           rv[i].x, rv[i].y, rv[i].z, rv[i].w, &sm.full[st], a_pol);
                            }
                        }
                    }
                }
                tma_mbar_arr(&sm.full[st]);
                if (m0 == 0u && ks + 2u < k_steps) {
                    u32 pk = (ks + 2u) << 7u;
                    tma_pf_3d(wg_map, pk, n0, e);
                    tma_pf_3d(wu_map, pk, n0, e);
                }
            }
            if ((ks & 3u) == 1u && ks + 3u < k_steps) {
                u32 ks_off = (ks + 3u) << 2u;
#pragma unroll
                for (u32 j = 0u; j < 4u; j++) {
                    int sr = my_r[j];
                    sv_cur[j] = (sr >= 0)
                        ? __ldg(reinterpret_cast<const uint4*>(x_s + u64(sr) * xs_str + ks_off))
                        : make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
                }
            }
        }
        p_t++;
    }
}

static __device__ __forceinline__ void tma_run(
    const u8* x_s, const u32* offsets, const u32* perm, const u32* tile_meta,
    u8* oq, u8* os, u32 n, u32 k, u32 repeat, u32 count, float lim,
    const Mx4TmaDesc* wg_map, const Mx4TmaDesc* wgs_map, const Mx4TmaDesc* wu_map,
    const Mx4TmaDesc* wus_map, const Mx4TmaDesc* xq_map) {
    extern __shared__ __align__(1024) u8 raw_smem[];
    auto& sm = *reinterpret_cast<Mx4TmaSmem*>(raw_smem);
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    if (tid == 0u) {
        tma_mbar_init(&sm.full[0], 1u);
        tma_mbar_init(&sm.full[1], 1u);
        tma_mbar_init(&sm.empty[0], 12u);
        tma_mbar_init(&sm.empty[1], 12u);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    TESSERA_PDL_WAIT();
    if (tile_meta[0] == 0u) return;
    if (tid == 0u) {
        sm.cfg = {offsets, tile_meta, oq, os, n, k >> 7u, n / 96u, tile_meta[0], lim};
    }
    prim::block_sync();
    if (warp == 12u) {
        tma_produce(sm, x_s, offsets, perm, tile_meta, n, k, repeat, count, lane,
                    wg_map, wgs_map, wu_map, wus_map, xq_map);
        return;
    }
    u32 sm_root = tma_smem(raw_smem), c_st = 2u;
    const volatile Mx4TmaCfg* vcfg = &sm.cfg;
    for (;;) {
        tma_mbar_wait32(sm_root + MX4_TMA_FULL, 0u);
        u32 tile_id = tma_ld_s32(sm_root + MX4_TMA_TID + ((c_st & 1u) << 2u));
        if (tile_id == 0xFFFFFFFFu) break;
        u32 c_geo, off_bg, e_row0, e_pack;
        {
            u32 ti = sm_root + MX4_TMA_TINFO + ((c_st & 1u) << 4u);
            u32 m0 = tma_ld_s32(ti), n0 = tma_ld_s32(ti + 4u);
            u32 start = tma_ld_s32(ti + 8u), n_tok = tma_ld_s32(ti + 12u);
            u32 rem_tok = (n_tok > m0) ? min(128u, n_tok - m0) : 0u;
            u32 tot_mi = (rem_tok + 15u) >> 4u;
            u32 ct = mx4_fresh_tid(), cw = ct >> 5u, cl = ct & 31u;
            u32 wm = cw / 3u, wn = cw - wm * 3u;
            u32 b = tot_mi >> 2u, ex = tot_mi & 3u;
            u32 my_nmi = b + u32(wm < ex), my_mi0 = wm * b + min(wm, ex);
            u32 a_r0 = (my_mi0 << 4u) + (cl & 15u);
            u32 sa_r0 = (my_mi0 << 4u) + (cl >> 2u) + ((cl & 1u) << 3u);
            u32 wn_base = wn << 5u, wn_g = wn_base + (cl >> 2u), w_sw0 = cl & 7u;
            c_geo = a_r0 | (sa_r0 << 7u) | (wn_g << 14u) | ((cl >> 4u) << 21u)
                | (((cl >> 3u) & 1u) << 22u) | (my_nmi << 23u) | (w_sw0 << 25u);
            off_bg = (wn_base + ((cl >> 4u) << 3u) + w_sw0) << 7u;
            u32 lr_base = (my_mi0 << 4u) + (cl >> 2u);
            u32 e_rem = (rem_tok > lr_base) ? (rem_tok - lr_base) : 0u;
            e_row0 = start + m0 + lr_base;
            e_pack = e_rem | (((n0 >> 5u) + wn) << 8u);
        }
        float acc[2][8][4] = {};
        u32 my_nmi = (c_geo >> 23u) & 3u, k_steps = vcfg->k_steps;
        if (my_nmi == 2u) {
#pragma unroll 1
            for (u32 ks = 0u; ks < k_steps; ks += 2u) {
                u32 ph = (ks >> 1u) & 1u, sp4 = ks & 3u;
                if (sp4 == 0u) c_st ^= 2u;
                u32 sc = (c_st >> 1u) & 1u;
                if (ks != 0u) tma_mbar_wait32(sm_root + MX4_TMA_FULL, ph);
                tma_comp_f<2u, 0u>(sm_root, sc, sp4, c_geo, off_bg, acc);
                __syncwarp();
                if (tma_elect()) tma_mbar_arr32(sm_root + MX4_TMA_EMPTY);
                tma_mbar_wait32(sm_root + MX4_TMA_FULL + 8u, ph);
                tma_comp_f<2u, 1u>(sm_root, sc, sp4 + 1u, c_geo, off_bg, acc);
                __syncwarp();
                if (tma_elect()) tma_mbar_arr32(sm_root + MX4_TMA_EMPTY + 8u);
            }
        } else {
#pragma unroll 1
            for (u32 ks = 0u; ks < k_steps; ks += 2u) {
                u32 ph = (ks >> 1u) & 1u, sp4 = ks & 3u;
                if (sp4 == 0u) c_st ^= 2u;
                u32 sc = (c_st >> 1u) & 1u;
                if (ks != 0u) tma_mbar_wait32(sm_root + MX4_TMA_FULL, ph);
                if (my_nmi == 1u) tma_comp_f<1u, 0u>(sm_root, sc, sp4, c_geo, off_bg, acc);
                __syncwarp();
                if (tma_elect()) tma_mbar_arr32(sm_root + MX4_TMA_EMPTY);
                tma_mbar_wait32(sm_root + MX4_TMA_FULL + 8u, ph);
                if (my_nmi == 1u) tma_comp_f<1u, 1u>(sm_root, sc, sp4 + 1u, c_geo, off_bg, acc);
                __syncwarp();
                if (tma_elect()) tma_mbar_arr32(sm_root + MX4_TMA_EMPTY + 8u);
            }
        }
        u32 et4 = mx4_fresh_tid() & 3u, en = vcfg->n;
        u8 *eoq = vcfg->oq, *eos = vcfg->os;
        float elim = vcfg->lim;
        u32 e_rem = e_pack & 0xFFu, col_blk = e_pack >> 8u;
        bool col_ok = (col_blk << 5u) < en;
        u64 ef = mx4_evict_pol();
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
            if (mi < my_nmi) {
                u32 mr = mi << 4u;
                tma_epi_row(
                    acc[mi][0][0], acc[mi][0][1], acc[mi][1][0], acc[mi][1][1],
                    acc[mi][2][0], acc[mi][2][1], acc[mi][3][0], acc[mi][3][1],
                    acc[mi][4][0], acc[mi][4][1], acc[mi][5][0], acc[mi][5][1],
                    acc[mi][6][0], acc[mi][6][1], acc[mi][7][0], acc[mi][7][1],
                    elim, eoq, eos, u64(e_row0 + mr), col_blk, en, et4,
                    col_ok && (mr < e_rem), ef);
                tma_epi_row(
                    acc[mi][0][2], acc[mi][0][3], acc[mi][1][2], acc[mi][1][3],
                    acc[mi][2][2], acc[mi][2][3], acc[mi][3][2], acc[mi][3][3],
                    acc[mi][4][2], acc[mi][4][3], acc[mi][5][2], acc[mi][5][3],
                    acc[mi][6][2], acc[mi][6][3], acc[mi][7][2], acc[mi][7][3],
                    elim, eoq, eos, u64(e_row0 + mr + 8u), col_blk, en, et4,
                    col_ok && (mr + 8u < e_rem), ef);
            }
        }
        c_st ^= 1u;
    }
}

extern "C" __global__ __launch_bounds__(DS41_MX4_TMA_THR, DS41_MX4_TMA_BLK) void ds41_mx4_guq_tma(
    const u8*, const u8* x_s, const u8*, const u8*, const u32* offsets, const u32* perm,
    const u32* tile_meta, u8* oq, u8* os, u32 n, u32 k, u32, u32 repeat, float lim, u32 count,
    u32, u32, const __grid_constant__ Mx4TmaDesc wg_map,
    const __grid_constant__ Mx4TmaDesc wgs_map, const __grid_constant__ Mx4TmaDesc wu_map,
    const __grid_constant__ Mx4TmaDesc wus_map, const __grid_constant__ Mx4TmaDesc xq_map) {
    tma_run(x_s, offsets, perm, tile_meta, oq, os, n, k, repeat, count, lim,
            &wg_map, &wgs_map, &wu_map, &wus_map, &xq_map);
}

#else
extern "C" __global__ void ds41_mx4_guq_tma(
    const u8*, const u8*, const u8*, const u8*, const u32*, const u32*, const u32*, u8*, u8*,
    u32, u32, u32, u32, float, u32, u32, u32, const __grid_constant__ Mx4TmaDesc,
    const __grid_constant__ Mx4TmaDesc, const __grid_constant__ Mx4TmaDesc,
    const __grid_constant__ Mx4TmaDesc, const __grid_constant__ Mx4TmaDesc) {}
#endif

#endif
