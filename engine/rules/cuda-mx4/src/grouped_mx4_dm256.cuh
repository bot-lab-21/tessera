// Resident-weight BN=128/256 down_proj kernel with BM=64/128 tiling.
#if defined(TESSERA_CUDA)
constexpr u32 DS41_MX4_DMR_CAP = 1024u;
#endif
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#ifndef DS41_MX4_DMIX_EVICT
#define DS41_MX4_DMIX_EVICT 0u
#endif
#ifndef DS41_MX4_DMR_BM
#define DS41_MX4_DMR_BM 128u
#endif
#ifndef DS41_MX4_DMHQ_SPLIT
#define DS41_MX4_DMHQ_SPLIT 0u
#endif
#ifndef DS41_MX4_DMR_MCHUNK
#define DS41_MX4_DMR_MCHUNK 0u
#endif
constexpr u32 DS41_MX4_THR_R256 = 512u;
constexpr u32 DS41_MX4_THR_R128 = 256u;
constexpr u32 DS41_MX4_HQ_MB64 = 2u;

static __device__ __forceinline__ void mx4_dmr_cp16_hint(void* dst, const void* src, u64 pol) {
    u32 smem_addr = static_cast<u32>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                 :: "r"(smem_addr), "l"(src), "l"(pol) : "memory");
}
static __device__ __forceinline__ void mx4_dmr_cp16_ev(void* dst, const void* src, u32 ev_x) {
    if constexpr (DS41_MX4_DMIX_EVICT >= 1u) {
        if (ev_x) mx4_dmr_cp16_hint(dst, src, mx4_evict_pol());
        else mx4_dmr_cp16_hint(dst, src, mx4_norm_pol());
    } else matmul::cp16(dst, src, true);
}
static __device__ __forceinline__ void mx4_dmr_red_v4(u16* dst, uint4 pk) {
    asm volatile("red.relaxed.gpu.global.add.noftz.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst), "r"(pk.x), "r"(pk.y), "r"(pk.z), "r"(pk.w) : "memory");
}
static __device__ __forceinline__ void mx4_dmr_half_sync(u32 wm_e) {
    if (wm_e == 0u) asm volatile("bar.sync 1, 256;" ::: "memory");
    else asm volatile("bar.sync 2, 256;" ::: "memory");
}

template <u32 BM, bool SORTED_X>
static __device__ __forceinline__ void mx4_fill_rows(
    u32 (&rows)[BM], const u32* perm, u32 start, u32 n_tok, u32 m0, u32 repeat, u32 shift) {
    if (threadIdx.x < BM) {
        u32 t = m0 + threadIdx.x, r = 0xFFFFFFFFu;
        if (t < n_tok) {
            if constexpr (SORTED_X) r = start + t;
            else { u32 p = perm[start + t]; r = shift < 32u ? (p >> shift) : (p / repeat); }
        }
        rows[threadIdx.x] = r;
    }
    prim::block_sync();
}

static __device__ __forceinline__ u32 mx4_dmr_swiz(u32 wr, u32 kb) { return (kb ^ ((wr >> 2u) & 1u)) << 2u; }
static __device__ __forceinline__ u32 mx4_swiz8(u32 r, u32 c16) { return (c16 ^ ((r >> 2u) & 1u)) << 2u; }

// Repacks a 16B K-block for `ldmatrix.m8n8.x4` B-fragment unpack.
static __device__ __forceinline__ uint4 mx4_dmr_pack_ldsm(uint4 q) {
    return make_uint4(
        __byte_perm(q.x, q.z, 0x5410u), __byte_perm(q.x, q.z, 0x7632u),
        __byte_perm(q.y, q.w, 0x5410u), __byte_perm(q.y, q.w, 0x7632u));
}

// Unpacks one `ldmatrix_x4` word into MXFP4 MMA B-fragment pair.
static __device__ __forceinline__ void mx4_dmr_b_frag(u32 q, u32 b[2]) {
    u32 s_lo = (q << 2u) & 0x3C3C3C3Cu, s_hi = (q >> 2u) & 0x3C3C3C3Cu;
    b[0] = __byte_perm(s_lo, s_hi, 0x5140u);
    b[1] = __byte_perm(s_lo, s_hi, 0x7362u);
}

// Repacks 16B K-block nibbles for shift-mask B-fragment unpack.
static __device__ __forceinline__ uint4 mx4_dmr_pack_nib(uint4 q) {
    u32 ax = (q.x & 0x0F0F0F0Fu) | ((q.z << 4u) & 0xF0F0F0F0u);
    u32 bx = ((q.x >> 4u) & 0x0F0F0F0Fu) | (q.z & 0xF0F0F0F0u);
    u32 ay = (q.y & 0x0F0F0F0Fu) | ((q.w << 4u) & 0xF0F0F0F0u);
    u32 by = ((q.y >> 4u) & 0x0F0F0F0Fu) | (q.w & 0xF0F0F0F0u);
    return make_uint4(
        __byte_perm(ax, bx, 0x5140u), __byte_perm(ax, bx, 0x7362u),
        __byte_perm(ay, by, 0x5140u), __byte_perm(ay, by, 0x7362u));
}

// Unpacks one nibble-packed `ldmatrix_x4` word into MMA B-fragment pair.
static __device__ __forceinline__ void mx4_dmr_b_frag_nib(u32 q, u32 b[2]) {
    b[0] = (q << 2u) & 0x3C3C3C3Cu;
    b[1] = (q >> 2u) & 0x3C3C3C3Cu;
}

struct alignas(16) Mx4DmrMeta {
    const u8 *x_q, *x_s; const void* gates; const u32* perm; void* out_ptr;
    u32 start, n_tok, n0, n, k, k_blks, repeat, shift, g_bf16, top_k, ev_x, tok_lo;
};

template <u32 BN>
struct alignas(16) mx4_smem_dmr {
    static constexpr u32 BM = u32(DS41_MX4_DMR_BM);
    static constexpr u32 BK_BLKS = (BM == 64u || BN == 256u) ? 2u : 1u;
    union {
        u32 w_raw[BN * 77u];
        struct {
            u32 w_q[BN][72];
            u8 w_s[BN][18];
        };
    };
    union {
        struct {
            u32 a_q[2][BM][8u * BK_BLKS];
            union {
                u16 a_s[2][BM];
                u8 a_s8[2][BM][2];
                u16 a_s_k[(BM == 64u || BN == 256u) ? BM : 1u][9];
            };
        };
        u16 ep_bf16[32][BN + 8u];
        float ep_f32[16][BN + 4u];
    };
    u32 rows[BM];
    float ep_g[BM];
    Mx4DmrMeta meta;
};
static_assert(sizeof(mx4_smem_dmr<256u>) <= 99328u, "dmr256 smem");
static_assert(sizeof(mx4_smem_dmr<128u>) <= 49408u, "dmr128 smem");

template <u32 BM>
static __device__ __forceinline__ void mx4_dmr_load_ep_meta(
    u32 (&rows)[BM], float (&ep_g)[BM], const u32* perm, const void* gates,
    u32 start, u32 m0, u32 n_tok, u32 top_k, u32 g_bf16, u32 tid, u32 tok_lo = 0u) {
    if (tid < BM) {
        u32 tr = m0 + tid;
        if (tr < n_tok) {
            u32 p = __ldg(perm + start + tr);
            u32 tok = mx4_div_tk(p, top_k);
            if constexpr (DS41_MX4_DMR_MCHUNK != 0u) tok -= tok_lo;
            rows[tid] = tok; ep_g[tid] = mx4_ld_g(gates, p, g_bf16);
        } else { rows[tid] = 0u; ep_g[tid] = 0.0f; }
    }
}

template <u32 BM, u32 BN, typename SrcRowFn>
static __device__ __forceinline__ void mx4_dmr_load_ask(
    u16 (&a_s_k)[(BM == 64u || BN == 256u) ? BM : 1u][9], const u8* x_s, u32 k_blks,
    u32 tid, SrcRowFn src_row) {
    constexpr u32 AS_SH = (BM == 64u && BN == 256u) ? 3u : 2u, AS_ST = 1u << AS_SH;
    u32 lr = tid >> AS_SH, sr = src_row(lr);
    const u8* xs_row = (sr != 0xFFFFFFFFu) ? (x_s + u64(sr) * k_blks) : nullptr;
    for (u32 p = tid & (AS_ST - 1u); p < (k_blks >> 1u); p += AS_ST) {
        a_s_k[lr][p] = xs_row ? __ldg(reinterpret_cast<const u16*>(xs_row + (p << 1u))) : u16(0x7F7Fu);
    }
}

// Loads packed MXFP4 tile and unpacks to planar layout.
template <u32 BN>
static __device__ __forceinline__ void mx4_dmr_unpack(
    mx4_smem_dmr<BN>& sm, const u8* wb0, u32 k_blks, u32 rb, u64 w_pol) {
    constexpr u32 THR = BN << 1u;
    u32 tid = threadIdx.x, rem0 = static_cast<u32>(reinterpret_cast<u64>(wb0) & 15ull);
    u32 tot_b = rem0 + BN * rb, n_v4 = (tot_b + 15u) >> 4u;
    const u8* base_a = wb0 - rem0;
    for (u32 i = tid; i + 1u < n_v4; i += THR)
        *reinterpret_cast<uint4*>(&sm.w_raw[i << 2u]) = mx4_ld_ev256_4(base_a + (u64(i) << 4u), w_pol);
    if (tid == 0u) {
        u32 last = n_v4 - 1u, nb = tot_b - (last << 4u);
        u8* dst = reinterpret_cast<u8*>(&sm.w_raw[last << 2u]);
        for (u32 j = 0u; j < nb; j++) dst[j] = __ldg(base_a + (u64(last) << 4u) + j);
    }
    prim::block_sync();
    const u8* w8 = reinterpret_cast<const u8*>(sm.w_raw);
    uint4 qv[9];
    u8 sv[9];
    u32 d_wr = THR / k_blks, d_kb = THR - d_wr * k_blks;
    u32 wr0 = tid / k_blks, kb0 = tid - wr0 * k_blks;
    auto step_bk = [&](u32& wr, u32& kb) {
        kb += d_kb;
        if (kb >= k_blks) { kb -= k_blks; wr++; }
        wr += d_wr;
    };
    u32 wr = wr0, kb = kb0;
#pragma unroll
    for (u32 j = 0u; j < 9u; j++) {
        if (wr < BN) {
            u32 bo = rem0 + wr * rb + kb * DS41_MX4_BLK_B, p0 = bo + 1u, wi = p0 >> 2u, sh = (p0 & 3u) << 3u;
            u32 r0 = sm.w_raw[wi], r1 = sm.w_raw[wi + 1u], r2 = sm.w_raw[wi + 2u], r3 = sm.w_raw[wi + 3u];
            sv[j] = w8[bo];
            qv[j] = sh ? make_uint4(__funnelshift_r(r0, r1, sh), __funnelshift_r(r1, r2, sh),
                                    __funnelshift_r(r2, r3, sh), __funnelshift_r(r3, sm.w_raw[wi + 4u], sh))
                       : make_uint4(r0, r1, r2, r3);
        }
        step_bk(wr, kb);
    }
    prim::block_sync();
    wr = wr0;
    kb = kb0;
#pragma unroll
    for (u32 j = 0u; j < 9u; j++) {
        if (wr < BN) {
            *reinterpret_cast<uint4*>(&sm.w_q[wr][mx4_dmr_swiz(wr, kb)]) = mx4_dmr_pack_nib(qv[j]);
            sm.w_s[wr][kb] = sv[j];
        }
        step_bk(wr, kb);
    }
    prim::block_sync();
}

// Loads planar MXFP4 tile directly into swizzled shared layout.
template <u32 BN, bool WAIT_A0 = false>
static __device__ __forceinline__ void mx4_dmr_load_planar(
    mx4_smem_dmr<BN>& sm, const u8* wq0, const u8* ws0, u32 k_blks, u64 w_pol) {
    constexpr u32 THR = BN << 1u, THR_SH = (BN == 256u) ? 9u : 8u;
    u32 tid = threadIdx.x;
    if (k_blks == 18u && (reinterpret_cast<u64>(ws0) & 15ull) == 0ull) {
        constexpr u32 WS_V4 = (BN * 18u) >> 4u;
        constexpr u32 STEP_W = (BN == 256u) ? 28u : 14u, STEP_K = (BN == 256u) ? 8u : 4u;
        uint4 ws_v = (tid < WS_V4) ? mx4_ld_ev256_4(ws0 + (u64(tid) << 4u), w_pol)
                                   : make_uint4(0u, 0u, 0u, 0u);
        u32 wr = tid / 18u, kb = tid - wr * 18u;
        auto step18 = [&](u32& w, u32& k) {
            k += STEP_K;
            if (k >= 18u) { k -= 18u; w++; }
            w += STEP_W;
        };
#pragma unroll
        for (u32 g = 0u; g < 3u; g++) {
            u32 i0 = tid + ((g * 3u) << THR_SH), i1 = i0 + THR, i2 = i0 + (THR << 1u);
            uint4 q0 = mx4_ld_ev256_4(wq0 + (u64(i0) << 4u), w_pol);
            uint4 q1 = mx4_ld_ev256_4(wq0 + (u64(i1) << 4u), w_pol);
            uint4 q2 = mx4_ld_ev256_4(wq0 + (u64(i2) << 4u), w_pol);
            *reinterpret_cast<uint4*>(&sm.w_q[wr][mx4_dmr_swiz(wr, kb)]) = mx4_dmr_pack_nib(q0);
            step18(wr, kb);
            *reinterpret_cast<uint4*>(&sm.w_q[wr][mx4_dmr_swiz(wr, kb)]) = mx4_dmr_pack_nib(q1);
            step18(wr, kb);
            *reinterpret_cast<uint4*>(&sm.w_q[wr][mx4_dmr_swiz(wr, kb)]) = mx4_dmr_pack_nib(q2);
            step18(wr, kb);
        }
        if (tid < WS_V4) *reinterpret_cast<uint4*>(&sm.w_s[0][0] + (tid << 4u)) = ws_v;
        if constexpr (WAIT_A0) matmul::cp_wait0();
        prim::block_sync();
        return;
    }
    u32 d_wr = THR / k_blks, d_kb = THR - d_wr * k_blks;
    u32 wr = tid / k_blks, kb = tid - wr * k_blks;
#pragma unroll
    for (u32 j = 0u; j < 9u; j++) {
        if (wr < BN) {
            u32 i = tid + (j << THR_SH);
            *reinterpret_cast<uint4*>(&sm.w_q[wr][mx4_dmr_swiz(wr, kb)]) =
                mx4_dmr_pack_nib(mx4_ld_ev256_4(wq0 + (u64(i) << 4u), w_pol));
            sm.w_s[wr][kb] = __ldg(ws0 + i);
        }
        kb += d_kb;
        if (kb >= k_blks) { kb -= k_blks; wr++; }
        wr += d_wr;
    }
    if constexpr (WAIT_A0) matmul::cp_wait0();
    prim::block_sync();
}

static __device__ __forceinline__ void mx4_dm_mma_n4(
    float acc[4][4], const u32 af[4], const u32 bw[4][2], u32 sa, const u32 sw[4], u16 id) {
#pragma unroll
    for (u32 ni = 0u; ni < 4u; ni++) mma::mma_mx8_mx4(acc[ni], af, bw[ni], sa, sw[ni], id, id);
}

template <bool FULL, u32 A_STRIDE>
static __device__ __forceinline__ void mx4_dm128_mma_rows(
    const u32 (*a_q)[A_STRIDE], const u32 bw[4][2], const u32 sa[4], const u32 sw[4],
    u32 wm, u32 a_ld_r, u32 half_c, u32 m_mask, u32 sub, float acc[4][4][4]) {
    auto ld_a = [&](u32 dst[4], u32 mi) {
        u32 r0 = (((wm << 2u) + mi) << 4u) + a_ld_r;
        u32 ac = (A_STRIDE == 16u) ? mx4_swiz16(r0, (sub << 1u) | half_c) : mx4_swiz8(r0, half_c);
        mma::ldmatrix_x4(dst, &a_q[r0][ac]);
    };
    u32 af[2][4];
    if constexpr (FULL) {
        ld_a(af[0], 0u);
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++) {
            if (mi + 1u < 4u) ld_a(af[(mi + 1u) & 1u], mi + 1u);
            mx4_dm_mma_n4(acc[mi], af[mi & 1u], bw, sa[mi], sw, u16(sub));
        }
    } else {
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++) {
            if ((m_mask >> mi) & 1u) {
                ld_a(af[0], mi);
                mx4_dm_mma_n4(acc[mi], af[0], bw, sa[mi], sw, u16(sub));
            }
        }
    }
}

template <bool FULL>
static __device__ __forceinline__ void mx4_dm128_mma_pair(
    const u32 (*a_q)[16], const u16 (*a_s_k)[9], const u32 (*w_q)[72], const u8 (*w_s)[18],
    u32 wm, u32 wn, u32 g, u32 a_ld_r, u32 half_c, u32 sa_off, u32 wr_ld, u32 m_mask, u32 kb,
    bool has_nxt, u32 (&wq)[4], float acc[4][4][4]) {
    u32 p = kb >> 1u, sa[4], sw[4];
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        sa[i] = (FULL || ((m_mask >> i) & 1u)) ? u32(a_s_k[(((wm << 2u) + i) << 4u) + sa_off][p]) : 0x7F7Fu;
        sw[i] = *reinterpret_cast<const u16*>(&w_s[(wn << 5u) + (i << 3u) + g][kb]);
    }
#pragma unroll
    for (u32 sub = 0u; sub < 2u; sub++) {
        u32 bw[4][2];
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) mx4_dmr_b_frag_nib(wq[ni], bw[ni]);
        if (sub == 0u) mma::ldmatrix_x4(wq, &w_q[wr_ld][mx4_dmr_swiz(wr_ld, kb + 1u)]);
        else if (has_nxt) mma::ldmatrix_x4(wq, &w_q[wr_ld][mx4_dmr_swiz(wr_ld, kb + 2u)]);
        mx4_dm128_mma_rows<FULL, 16u>(a_q, bw, sa, sw, wm, a_ld_r, half_c, m_mask, sub, acc);
    }
}

template <bool FULL>
static __device__ __forceinline__ void mx4_dm64_mma_pair(
    const u32 (*a_q)[16], const u16 (*a_s_k)[9], const u32 (*w_q)[72], const u8 (*w_s)[18],
    u32 wm, u32 wn, u32 g, u32 a_ld_r, u32 half_c, u32 sa_off, u32 wr_ld, u32 m_mask, u32 kb,
    bool has_nxt, u32 (&wq)[4], float acc[2][4][4]) {
    u32 p = kb >> 1u, sw[4];
    u32 sa0 = (FULL || (m_mask & 1u)) ? u32(a_s_k[(wm << 5u) + sa_off][p]) : 0x7F7Fu;
    u32 sa1 = (FULL || ((m_mask >> 1u) & 1u)) ? u32(a_s_k[(wm << 5u) + 16u + sa_off][p]) : 0x7F7Fu;
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) sw[i] = *reinterpret_cast<const u16*>(&w_s[(wn << 5u) + (i << 3u) + g][kb]);
#pragma unroll
    for (u32 sub = 0u; sub < 2u; sub++) {
        u32 bw[4][2], af0[4], af1[4];
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) mx4_dmr_b_frag_nib(wq[ni], bw[ni]);
        if (sub == 0u) mma::ldmatrix_x4(wq, &w_q[wr_ld][mx4_dmr_swiz(wr_ld, kb + 1u)]);
        else if (has_nxt) mma::ldmatrix_x4(wq, &w_q[wr_ld][mx4_dmr_swiz(wr_ld, kb + 2u)]);
        u32 r0 = (wm << 5u) + a_ld_r;
        if (FULL || (m_mask & 1u)) mma::ldmatrix_x4(af0, &a_q[r0][mx4_swiz16(r0, (sub << 1u) | half_c)]);
        if (FULL || ((m_mask >> 1u) & 1u)) mma::ldmatrix_x4(af1, &a_q[r0 + 16u][mx4_swiz16(r0 + 16u, (sub << 1u) | half_c)]);
        if (FULL || (m_mask & 1u)) mx4_dm_mma_n4(acc[0], af0, bw, sa0, sw, u16(sub));
        if (FULL || ((m_mask >> 1u) & 1u)) mx4_dm_mma_n4(acc[1], af1, bw, sa1, sw, u16(sub));
    }
}

template <u32 EP_STRIDE, bool GUARD>
static __device__ __forceinline__ void mx4_dmr_st_ep_mi(
    u16 (*ep)[EP_STRIDE], const float acc_mi[4][4], u32 lr0, float g0, float g1,
    u32 wn, u32 t4, bool ok0, bool ok1) {
#pragma unroll
    for (u32 ni = 0u; ni < 4u; ni++) {
        u32 c = (wn << 5u) + (ni << 3u) + (t4 << 1u);
        if (!GUARD || ok0) *reinterpret_cast<u32*>(&ep[lr0][c]) = mma::f32x2_to_bf16x2(acc_mi[ni][0] * g0, acc_mi[ni][1] * g0);
        if (!GUARD || ok1) *reinterpret_cast<u32*>(&ep[lr0 + 8u][c]) = mma::f32x2_to_bf16x2(acc_mi[ni][2] * g1, acc_mi[ni][3] * g1);
    }
}

// Writes scaled BF16 epilogue tiles with global bf16x2 reductions.
template <u32 BN, u32 BM, u32 MI>
static __device__ __forceinline__ void mx4_dmr_emit_ep(
    u16 (&ep_bf16)[32][BN + 8u], const u32 (&rows)[BM], const float (&ep_g)[BM],
    const float acc[MI][4][4], u16* out_ptr, u32 m0, u32 n0, u32 n, u32 n_tok,
    u32 m_mask, bool more_iters) {
    constexpr u32 WN_SH = (BN == 256u) ? 3u : 2u, WN_MSK = (1u << WN_SH) - 1u;
    u32 te = mx4_fresh_tid(), warp = te >> 5u, lane = te & 31u;
    u32 wm_e = warp >> WN_SH, wn = warp & WN_MSK, g = lane >> 2u, t4 = lane & 3u;
    bool v4_ok = (reinterpret_cast<u64>(out_ptr) & 15ull) == 0ull;
#pragma unroll
    for (u32 mi = 0u; mi < MI; mi++) {
        if (m0 + (mi << 4u) >= n_tok) break;
        if ((m_mask >> mi) & 1u) {
            u32 lr0 = (wm_e << 4u) + g, lm = (((wm_e * MI) + mi) << 4u) + g, t_r0 = m0 + lm;
            mx4_dmr_st_ep_mi<BN + 8u, true>(
                ep_bf16, acc[mi], lr0, ep_g[lm], ep_g[lm + 8u], wn, t4, t_r0 < n_tok, t_r0 + 8u < n_tok);
        }
        if constexpr (BN == 256u) {
            if (v4_ok) {
                mx4_dmr_half_sync(wm_e);
                u32 c8 = lane << 3u;
#pragma unroll
                for (u32 h = 0u; h < 2u; h++) {
                    u32 rr = (wm_e << 4u) + (h << 3u) + wn;
                    u32 l = (((wm_e * MI) + mi) << 4u) + (h << 3u) + wn;
                    if (m0 + l >= n_tok) continue;
                    mx4_dmr_red_v4(out_ptr + u64(rows[l]) * u64(n) + u64(n0) + c8,
                                   *reinterpret_cast<const uint4*>(&ep_bf16[rr][c8]));
                }
                if (mi + 1u < MI) mx4_dmr_half_sync(wm_e);
                else if (more_iters) prim::block_sync();
            } else {
                prim::block_sync();
                mx4_red_ep_bf16<BN, MI, true>(ep_bf16, out_ptr, nullptr, rows, 0u, n_tok,
                                              m0, n0, n, 1u, warp, lane, mi, false);
                if (mi + 1u < MI || more_iters) prim::block_sync();
            }
        } else {
            prim::block_sync();
            mx4_red_ep_bf16<BN, MI, true>(ep_bf16, out_ptr, nullptr, rows, 0u, n_tok,
                                          m0, n0, n, 1u, warp, lane, mi, v4_ok);
            if (mi + 1u < MI || more_iters) prim::block_sync();
        }
    }
}

template <u32 BN, bool SORTED_X, bool PRE_A0 = false, bool OUT_F32 = false>
static __device__ __forceinline__ void mx4_dmr_loop(mx4_smem_dmr<BN>& sm) {
    constexpr u32 BM = u32(DS41_MX4_DMR_BM), MI = BM >> 5u, WM_SH = (BM == 128u) ? 6u : 5u;
    constexpr u32 BK_BLKS = (BM == 64u || BN == 256u) ? 2u : 1u;
    constexpr u32 A_THR = (BM == 64u) ? 256u : ((BN == 256u) ? 512u : 256u);
    constexpr u32 WN_SH = (BN == 256u) ? 3u : 2u, WN_MSK = (1u << WN_SH) - 1u;
    const volatile Mx4DmrMeta* mp = &sm.meta;
    u32 tid = threadIdx.x;
    auto a_dst = [&](u32 st) -> u32* {
        u32 lr = (BK_BLKS == 2u) ? (tid >> 2u) : (tid >> 1u);
        u32 c16 = (BK_BLKS == 2u) ? (tid & 3u) : (tid & 1u);
        return &sm.a_q[st][lr][(BK_BLKS == 2u) ? mx4_swiz16(lr, c16) : mx4_swiz8(lr, c16)];
    };
    constexpr bool USE_PREF = (BM == 128u && BN == 256u);
    bool next_a0_inflight = PRE_A0;
    for (u32 m0 = 0u; m0 < mp->n_tok; m0 += BM) {
        if constexpr (!SORTED_X) {
            mx4_fill_rows<BM, false>(
                sm.rows, mp->perm, mp->start, mp->n_tok, m0, mp->repeat, mp->shift);
        }
        u32 wm = (tid >> 5u) >> WN_SH, e_ntok = mp->n_tok;
        u32 wm0 = m0 + (wm << WM_SH), m_mask = 0u;
#pragma unroll
        for (u32 mi = 0u; mi < MI; mi++) {
            if (wm0 + (mi << 4u) < e_ntok) m_mask |= (1u << mi);
        }
        auto src_row = [&](u32 lr) -> u32 {
            if constexpr (SORTED_X) return (m0 + lr < mp->n_tok) ? (mp->start + m0 + lr) : 0xFFFFFFFFu;
            else return sm.rows[lr];
        };
        const u8* a_base = nullptr;
        {
            u32 ta = mx4_fresh_tid();
            if (ta < A_THR) {
                u32 lr = (BK_BLKS == 2u) ? (ta >> 2u) : (ta >> 1u);
                u32 c16 = (BK_BLKS == 2u) ? (ta & 3u) : (ta & 1u);
                u32 sr = src_row(lr);
                if (sr != 0xFFFFFFFFu) a_base = mp->x_q + u64(sr) * mp->k + (c16 << 4u);
            }
        }
        float acc[MI][4][4] = {};
        u32 wq_pipe[4];
        auto pre_wq = [&]() {
            if (m_mask == 0u) return;
            u32 wr_ld = (((tid >> 5u) & WN_MSK) << 5u) + (tid & 31u);
            mma::ldmatrix_x4(wq_pipe, &sm.w_q[wr_ld][mx4_dmr_swiz(wr_ld, 0u)]);
        };
        auto run_mma = [&](u32 kb, u32 st, bool has_nxt) {
            if (m_mask == 0u) return;
            u32 warp = tid >> 5u, lane = tid & 31u, wm = warp >> WN_SH, wn = warp & WN_MSK;
            u32 g = lane >> 2u, t4 = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
            u32 sa_off = g + ((t4 & 1u) << 3u), wr_ld = (wn << 5u) + lane;
            if constexpr (BM == 128u && BK_BLKS == 2u) {
                if (m_mask == 0xFu) mx4_dm128_mma_pair<true>(sm.a_q[st], sm.a_s_k, sm.w_q, sm.w_s, wm, wn, g, a_ld_r, half_c, sa_off, wr_ld, m_mask, kb, has_nxt, wq_pipe, acc);
                else mx4_dm128_mma_pair<false>(sm.a_q[st], sm.a_s_k, sm.w_q, sm.w_s, wm, wn, g, a_ld_r, half_c, sa_off, wr_ld, m_mask, kb, has_nxt, wq_pipe, acc);
            } else if constexpr (BM == 64u) {
                if (m_mask == 3u) mx4_dm64_mma_pair<true>(sm.a_q[st], sm.a_s_k, sm.w_q, sm.w_s, wm, wn, g, a_ld_r, half_c, sa_off, wr_ld, m_mask, kb, has_nxt, wq_pipe, acc);
                else mx4_dm64_mma_pair<false>(sm.a_q[st], sm.a_s_k, sm.w_q, sm.w_s, wm, wn, g, a_ld_r, half_c, sa_off, wr_ld, m_mask, kb, has_nxt, wq_pipe, acc);
            } else {
                u32 wq_raw[4], bw[4][2], sa[4], sw[4];
                mma::ldmatrix_x4(wq_raw, &sm.w_q[wr_ld][mx4_dmr_swiz(wr_ld, kb)]);
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) {
                    mx4_dmr_b_frag_nib(wq_raw[i], bw[i]);
                    sa[i] = ((m_mask >> i) & 1u) ? u32(sm.a_s8[st][(((wm << 2u) + i) << 4u) + sa_off][0]) : 0x7Fu;
                    sw[i] = u32(sm.w_s[(wn << 5u) + (i << 3u) + g][kb]);
                }
                if (m_mask == 0xFu) mx4_dm128_mma_rows<true, 8u>(sm.a_q[st], bw, sa, sw, wm, a_ld_r, half_c, m_mask, 0u, acc);
                else mx4_dm128_mma_rows<false, 8u>(sm.a_q[st], bw, sa, sw, wm, a_ld_r, half_c, m_mask, 0u, acc);
            }
        };
        u32 k_blks = mp->k_blks;
        if constexpr (BM == 64u) {
            u64 x_pol = mp->ev_x ? mx4_evict_pol() : mx4_norm_pol();
            uint4 rx = make_uint4(0u, 0u, 0u, 0u);
            if (!(PRE_A0 && m0 == 0u) && k_blks > 0u) {
                if (tid < A_THR && a_base) rx = mx4_ld_evict4(a_base, x_pol);
                mx4_dmr_load_ask<BM, BN>(sm.a_s_k, mp->x_s, k_blks, tid, src_row);
                if constexpr (SORTED_X) {
                    mx4_dmr_load_ep_meta<BM>(sm.rows, sm.ep_g, mp->perm, mp->gates,
                                             mp->start, m0, e_ntok, mp->top_k, mp->g_bf16, tid, mp->tok_lo);
                }
                if (tid < A_THR) *reinterpret_cast<uint4*>(a_dst(0u)) = rx;
                prim::block_sync();
            }
            if (k_blks > 0u) pre_wq();
            for (u32 kb = 0u, st = 0u; kb < k_blks; kb += 2u, st ^= 1u) {
                bool has_nxt = (kb + 2u) < k_blks;
                if (has_nxt && tid < A_THR) {
                    rx = a_base ? mx4_ld_evict4(a_base + (u64(kb + 2u) << 5u), x_pol)
                                : make_uint4(0u, 0u, 0u, 0u);
                }
                run_mma(kb, st, has_nxt);
                if (has_nxt) {
                    if (tid < A_THR) *reinterpret_cast<uint4*>(a_dst(st ^ 1u)) = rx;
                    prim::block_sync();
                }
            }
        } else {
            u32 ev_x_l = mp->ev_x;
            auto load_a = [&](u32 kb, u32 st) {
                if (A_THR == (BN << 1u) || tid < A_THR) {
                    if (a_base) mx4_dmr_cp16_ev(a_dst(st), a_base + (u64(kb) << 5u), ev_x_l);
                    matmul::cp_commit();
                }
                if constexpr (!(BM == 128u && BN == 256u)) {
                    if (tid < BM) {
                        u32 sr = src_row(tid);
                        sm.a_s[st][tid] = (sr != 0xFFFFFFFFu)
                            ? u16(__ldg(mp->x_s + u64(sr) * mp->k_blks + kb)) : u16(0x007Fu);
                    }
                }
            };
            bool preloaded = PRE_A0 && (m0 == 0u);
            if (!preloaded) {
                bool a0_in = next_a0_inflight;
                next_a0_inflight = false;
                if (tid < A_THR && !a_base) {
                    *reinterpret_cast<uint4*>(a_dst(0u)) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(a_dst(1u)) = make_uint4(0u, 0u, 0u, 0u);
                }
                if (!a0_in && k_blks > 0u) load_a(0u, 0u);
                if constexpr (BM == 128u && BN == 256u) {
                    mx4_dmr_load_ask<BM, BN>(sm.a_s_k, mp->x_s, k_blks, tid, src_row);
                }
                if constexpr (SORTED_X) {
                    mx4_dmr_load_ep_meta<BM>(sm.rows, sm.ep_g, mp->perm, mp->gates,
                                             mp->start, m0, e_ntok, mp->top_k, mp->g_bf16, tid, mp->tok_lo);
                }
                if (k_blks > 0u) {
                    if constexpr (BM == 128u && BK_BLKS == 2u) pre_wq();
                    if (A_THR == (BN << 1u) || tid < A_THR) matmul::cp_wait0();
                    prim::block_sync();
                }
            } else {
                next_a0_inflight = false;
                if constexpr (BM == 128u && BK_BLKS == 2u) { if (k_blks > 0u) pre_wq(); }
            }
#pragma unroll 1
            for (u32 kb = 0u; kb < k_blks; kb += BK_BLKS) {
                u32 st = (BK_BLKS == 2u) ? ((kb >> 1u) & 1u) : (kb & 1u);
                bool has_nxt = (kb + BK_BLKS) < k_blks;
                if (has_nxt) load_a(kb + BK_BLKS, st ^ 1u);
                if constexpr (USE_PREF) {
                    if (a_base && ((kb & 3u) == 0u) && (kb + 4u) < k_blks && (tid & 3u) == 0u) {
                        asm volatile("prefetch.global.L2 [%0];" :: "l"(a_base + (u64(kb + 4u) << 5u)));
                    }
                }
                run_mma(kb, st, has_nxt);
                if (has_nxt) {
                    if (A_THR == (BN << 1u) || tid < A_THR) matmul::cp_wait0();
                    prim::block_sync();
                }
            }
        }
        u32 te = mx4_fresh_tid(), n_tok = mp->n_tok;
        if constexpr (!SORTED_X) {
            u32 tok_r = 0u;
            float g_r = 0.0f;
            if (te < BM && m0 + te < n_tok) {
                u32 p = __ldg(mp->perm + mp->start + m0 + te);
                tok_r = mx4_div_tk(p, mp->top_k);
                if constexpr (DS41_MX4_DMR_MCHUNK != 0u) tok_r -= mp->tok_lo;
                g_r = mx4_ld_g(mp->gates, p, mp->g_bf16);
            }
            prim::block_sync();
            if (te < BM) { sm.rows[te] = tok_r; sm.ep_g[te] = g_r; }
            prim::block_sync();
        } else {
            prim::block_sync();
        }
        if constexpr (BN == 256u && !OUT_F32) {
            u16* out_ptr = static_cast<u16*>(mp->out_ptr);
            u32 n0 = mp->n0, n = mp->n, warp = te >> 5u, lane = te & 31u;
            u32 wm_e = warp >> 3u, wn_e = warp & 7u, g_e = lane >> 2u, t4_e = lane & 3u;
            if (m0 + BM >= n_tok) {
                auto ep_full = reinterpret_cast<u16 (*)[264]>(sm.w_q);
#pragma unroll
                for (u32 mi = 0u; mi < MI; mi++) {
                    if ((m_mask >> mi) & 1u) {
                        u32 lm = (((wm_e * MI) + mi) << 4u) + g_e, t_r0 = m0 + lm;
                        mx4_dmr_st_ep_mi<264u, true>(ep_full, acc[mi], lm, sm.ep_g[lm], sm.ep_g[lm + 8u],
                                                     wn_e, t4_e, t_r0 < n_tok, t_r0 + 8u < n_tok);
                    }
                }
                prim::block_sync();
                if ((reinterpret_cast<u64>(out_ptr) & 15ull) == 0ull) {
                    u32 c8 = lane << 3u;
#pragma unroll
                    for (u32 rr = warp; rr < BM; rr += 16u) {
                        if (m0 + rr >= n_tok) break;
                        mx4_dmr_red_v4(out_ptr + u64(sm.rows[rr]) * u64(n) + u64(n0) + c8,
                                       *reinterpret_cast<const uint4*>(&ep_full[rr][c8]));
                    }
                } else {
                    for (u32 rr = warp; rr < BM; rr += 16u) {
                        if (m0 + rr >= n_tok) break;
                        u64 rbo = u64(sm.rows[rr]) * u64(n) + u64(n0);
                        for (u32 h = 0u; h < 4u; h++) {
                            u32 c2 = (h << 6u) + (lane << 1u);
                            u32 pk = *reinterpret_cast<const u32*>(&ep_full[rr][c2]);
                            asm volatile("red.global.add.noftz.bf16x2 [%0], %1;"
                                         :: "l"(out_ptr + rbo + c2), "r"(pk) : "memory");
                        }
                    }
                }
                break;
            }
            if constexpr (BM == 128u && SORTED_X) {
                if ((reinterpret_cast<u64>(out_ptr) & 15ull) == 0ull) {
                    u32 c8 = lane << 3u;
#pragma unroll
                    for (u32 mi = 0u; mi < 4u; mi++) {
                        u32 lr0 = (wm_e << 4u) + g_e, lm = (((wm_e << 2u) + mi) << 4u) + g_e;
                        mx4_dmr_st_ep_mi<264u, false>(
                            sm.ep_bf16, acc[mi], lr0, sm.ep_g[lm], sm.ep_g[lm + 8u], wn_e, t4_e, true, true);
                        mx4_dmr_half_sync(wm_e);
                        u32 rr0 = (wm_e << 4u) + wn_e, l0 = (((wm_e << 2u) + mi) << 4u) + wn_e;
                        u64 rbo0 = u64(sm.rows[l0]) * u64(n) + u64(n0) + c8;
                        u64 rbo1 = u64(sm.rows[l0 + 8u]) * u64(n) + u64(n0) + c8;
                        uint4 pk0 = *reinterpret_cast<const uint4*>(&sm.ep_bf16[rr0][c8]);
                        uint4 pk1 = *reinterpret_cast<const uint4*>(&sm.ep_bf16[rr0 + 8u][c8]);
                        if (mi == 3u && k_blks > 0u) {
                            prim::block_sync();
                            u32 lrn = te >> 2u, c16n = te & 3u, m_nxt = m0 + 128u;
                            if (m_nxt + lrn < n_tok) {
                                const u8* src = mp->x_q + u64(mp->start + m_nxt + lrn) * mp->k + (c16n << 4u);
                                mx4_dmr_cp16_ev(&sm.a_q[0][lrn][mx4_swiz16(lrn, c16n)], src, mp->ev_x);
                            }
                            matmul::cp_commit();
                            next_a0_inflight = true;
                        }
                        mx4_dmr_red_v4(out_ptr + rbo0, pk0);
                        mx4_dmr_red_v4(out_ptr + rbo1, pk1);
                        if (mi < 3u) mx4_dmr_half_sync(wm_e);
                    }
                    continue;
                }
            }
        }
        if constexpr (OUT_F32) {
            mx4_dmr_emit_ep_f32<BN, BM, MI>(sm.ep_f32, sm.rows, sm.ep_g, acc, static_cast<float*>(mp->out_ptr),
                                            m0, mp->n0, mp->n, n_tok, m_mask, m0 + BM < n_tok);
        } else {
            mx4_dmr_emit_ep<BN, BM, MI>(sm.ep_bf16, sm.rows, sm.ep_g, acc, static_cast<u16*>(mp->out_ptr),
                                        m0, mp->n0, mp->n, n_tok, m_mask, m0 + BM < n_tok);
        }
    }
}

template <u32 BN, bool SORTED_X, bool PLANAR = false, bool OUT_F32 = false>
static __device__ __forceinline__ void mx4_dmr_body(
    const u8* x_q, const u8* x_s, const u8* w0, const void* gates, const u32* offsets,
    const u32* perm, const u32* tile_meta, void* out_ptr, u32 n, u32 k, u32 stride, u32 w_off,
    u32 repeat, u32 g_bf16, u32 top_k, const void* bias, u32 bias_mode,
    u32 tok_lo, u32 tok_hi, u32 out_rows, mx4_smem_dmr<BN>& sm) {
    if (repeat == 0u) { mx4_init_out<OUT_F32>(out_ptr, bias, bias_mode, k, n); return; }
    if (repeat == 2u || repeat == 3u) {
        mx4_flush_slab<OUT_F32>(const_cast<u8*>(x_q), out_ptr, bias, bias_mode, k, n, stride, w_off, tok_lo, tok_hi, repeat == 2u);
        return;
    }
    u32 total_m = tile_meta[0];
    if (blockIdx.y >= total_m) return;
    u32 n_tiles = gridDim.x, linear = blockIdx.y * n_tiles + blockIdx.x;
    constexpr u32 DEF_GN = (BN == 128u) ? 4u : 2u;
    u32 gn = (DS41_MX4_DMIX_GN > 0u) ? u32(DS41_MX4_DMIX_GN)
                                     : ((total_m <= 512u) ? DEF_GN : (DEF_GN >> 1u));
    u32 ng = linear / (gn * total_m), rem = linear - ng * (gn * total_m);
    u32 gn_size = min(n_tiles - ng * gn, gn), mt = rem / gn_size, in_g = rem - mt * gn_size;
    u32 n_tile = ng * gn + in_g, e = tile_meta[1u + 2u * mt], m_base = tile_meta[2u + 2u * mt];
    u32 start0 = offsets[e], e_tok = offsets[e + 1u] - start0;
    if (m_base >= e_tok) return;
    u32 sub_start = start0 + m_base, n_tok_cap = min(e_tok - m_base, DS41_MX4_DMR_CAP);
    if constexpr (DS41_MX4_DMR_MCHUNK != 0u) {
        u32 lo = 0u, hi = e_tok;
        mx4_perm_range(perm, start0, e_tok, tok_lo, tok_hi, out_rows, top_k, lo, hi);
        u32 sub_lo = lo + m_base;
        if (sub_lo >= hi) return;
        u32 sub_hi = min(sub_lo + DS41_MX4_DMR_CAP, hi);
        sub_start = start0 + sub_lo;
        n_tok_cap = sub_hi - sub_lo;
    }
    constexpr u32 N_SH = (BN == 256u) ? 8u : 7u;
    u32 n0 = n_tile << N_SH, k_blks = k >> 5u;
    u32 shift = SORTED_X ? 0u : (((repeat & (repeat - 1u)) == 0u) ? static_cast<u32>(__ffs(repeat) - 1) : 32u);
    u32 ev_x = (DS41_MX4_DMIX_EVICT >= 2u
                || (DS41_MX4_DMIX_EVICT >= 1u && in_g + 1u >= gn_size)) ? 1u : 0u;
    if (threadIdx.x == 0u) {
        sm.meta = {x_q, x_s, gates, perm, out_ptr, sub_start, n_tok_cap,
                   n0, n, k, k_blks, repeat, shift, g_bf16, top_k, ev_x,
                   (DS41_MX4_DMR_MCHUNK != 0u) ? tok_lo : 0u};
    }
    constexpr u32 BM = u32(DS41_MX4_DMR_BM);
    constexpr bool PRE_A0 = PLANAR && SORTED_X;
    if constexpr (PRE_A0) {
        constexpr u32 BK_BLKS = (BM == 64u || BN == 256u) ? 2u : 1u;
        constexpr u32 A_THR = (BM == 64u) ? 256u : ((BN == 256u) ? 512u : 256u);
        u32 tid = threadIdx.x;
        if (k_blks > 0u) {
            if (tid < A_THR) {
                u32 lr = (BK_BLKS == 2u) ? (tid >> 2u) : (tid >> 1u);
                u32 c16 = (BK_BLKS == 2u) ? (tid & 3u) : (tid & 1u);
                u32 sw = (BK_BLKS == 2u) ? mx4_swiz16(lr, c16) : mx4_swiz8(lr, c16);
                if (lr < n_tok_cap) {
                    const u8* src = x_q + u64(sub_start + lr) * k + (c16 << 4u);
                    mx4_dmr_cp16_ev(&sm.a_q[0][lr][sw], src, ev_x);
                } else {
                    *reinterpret_cast<uint4*>(&sm.a_q[0][lr][sw]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&sm.a_q[1][lr][sw]) = make_uint4(0u, 0u, 0u, 0u);
                }
                matmul::cp_commit();
            }
            if constexpr (BM == 64u || BN == 256u) {
                mx4_dmr_load_ask<BM, BN>(sm.a_s_k, x_s, k_blks, tid, [&](u32 lr) -> u32 {
                    return (lr < n_tok_cap) ? (sub_start + lr) : 0xFFFFFFFFu;
                });
            } else if (tid < BM) {
                sm.a_s[0][tid] = (tid < n_tok_cap)
                    ? u16(__ldg(x_s + u64(sub_start + tid) * k_blks)) : u16(0x007Fu);
            }
            mx4_dmr_load_ep_meta<BM>(sm.rows, sm.ep_g, perm, gates,
                                     sub_start, 0u, n_tok_cap, top_k, g_bf16, tid, tok_lo);
        }
    }
    {
        constexpr bool EV_W = (DS41_MX4_DMIX_EVICT >= 2u);
        u64 w_pol = (!EV_W && gn > 1u && m_base + DS41_MX4_DMR_CAP < e_tok) ? mx4_norm_pol() : mx4_evict_pol();
        if constexpr (PLANAR) {
            u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks), r0 = u64(w_off + n0);
            u64 exp_off = u64(e) * u64(stride) * (q_rb + s_rb);
            mx4_dmr_load_planar<BN, PRE_A0>(
                sm, w0 + exp_off + r0 * q_rb, w0 + exp_off + u64(stride) * q_rb + r0 * s_rb, k_blks, w_pol);
        } else {
            u32 rb = k_blks * DS41_MX4_BLK_B;
            mx4_dmr_unpack<BN>(sm, w0 + (u64(e) * stride + w_off + n0) * u64(rb), k_blks, rb, w_pol);
        }
    }
    mx4_dmr_loop<BN, SORTED_X, PRE_A0, OUT_F32>(sm);
}

struct alignas(16) Mx4HqMeta {
    const u8* wq_exp;
    const u8* ws_exp;
    u16* out_ptr;
    u64 w_pol, q_rb, s_rb;
    u32 n_base, n_end, n, k_blks, w_off, m0, n_tok, m_mask;
};

template <u32 BM, u32 BN_SUB>
struct alignas(16) mx4_smem_dmhq {
    u32 a_q[BM][144];
    u8 a_s[BM][20];
    union {
        struct {
            u32 w_q[2][BN_SUB][8];
            u8 w_s[2][BN_SUB][2];
        };
        u16 ep_bf16[32][BN_SUB + 8u];
    };
    u32 rows[BM];
    float ep_g[BM];
    Mx4HqMeta meta;
};
static_assert(sizeof(mx4_smem_dmhq<64u, 128u>) <= 48128u, "dmhq64 smem");

// Runs a 2-block K-pair MMA step with u16 scales.
static __device__ __forceinline__ void mx4_dmhq64_mma_pair(
    const u32 (*a_q)[144], const u8 (*a_s)[20], const u32 (*w_q)[8], const u8 (*w_s)[2],
    u32 wm, u32 wn, u32 g, u32 a_ld_r, u32 half_c, u32 sa_off, u32 wr_ld, u32 kb,
    float acc[2][4][4]) {
    u32 pair_off = (kb >> 1u) << 4u, sw_v[4];
    u32 sa0 = *reinterpret_cast<const u16*>(&a_s[(wm << 5u) + sa_off][kb]);
    u32 sa1 = *reinterpret_cast<const u16*>(&a_s[(wm << 5u) + 16u + sa_off][kb]);
#pragma unroll
    for (u32 ni = 0u; ni < 4u; ni++) sw_v[ni] = *reinterpret_cast<const u16*>(&w_s[(wn << 5u) + (ni << 3u) + g][0]);
#pragma unroll
    for (u32 sub = 0u; sub < 2u; sub++) {
        u32 wq_raw[4], b_w[4][2], af0[4], af1[4];
        mma::ldmatrix_x4(wq_raw, &w_q[wr_ld][mx4_dmr_swiz(wr_ld, sub)]);
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) mx4_dmr_b_frag_nib(wq_raw[ni], b_w[ni]);
        u32 r0 = (wm << 5u) + a_ld_r, r1 = r0 + 16u;
        mma::ldmatrix_x4(af0, &a_q[r0][pair_off | mx4_swiz16(r0, (sub << 1u) | half_c)]);
        mma::ldmatrix_x4(af1, &a_q[r1][pair_off | mx4_swiz16(r1, (sub << 1u) | half_c)]);
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) {
            mma::mma_mx8_mx4(acc[0][ni], af0, b_w[ni], sa0, sw_v[ni], u16(sub), u16(sub));
            mma::mma_mx8_mx4(acc[1][ni], af1, b_w[ni], sa1, sw_v[ni], u16(sub), u16(sub));
        }
    }
}

// H_q-resident planar down_proj streaming W across N-panels.
template <u32 BM, u32 BN_SUB, bool SORTED_X>
static __device__ __forceinline__ void mx4_dmhq_body(
    const u8* x_q, const u8* x_s, const u8* w0, const void* gates, const u32* offsets,
    const u32* perm, const u32* tile_meta, void* out_ptr, u32 n, u32 k, u32 stride, u32 w_off,
    u32 repeat, u32 g_bf16, u32 top_k, const void* bias, u32 bias_mode,
    mx4_smem_dmhq<BM, BN_SUB>& sm) {
    if (repeat == 0u) { mx4_init_out<false>(out_ptr, bias, bias_mode, k, n); return; }
    constexpr u32 M_SPLIT = (BM == 64u && DS41_MX4_DMHQ_SPLIT != 0u) ? 2u : 1u;
    u32 total_m = tile_meta[0] * M_SPLIT;
    if (blockIdx.y >= total_m) return;
    u32 n_stripes = gridDim.x, linear = blockIdx.y * n_stripes + blockIdx.x;
    constexpr u32 DEF_GN = (M_SPLIT == 2u) ? 5u : 10u;
    u32 gn = (DS41_MX4_DMIX_GN > 0u) ? min(u32(DS41_MX4_DMIX_GN), n_stripes) : min(DEF_GN, n_stripes);
    u32 ng = linear / (gn * total_m), rem = linear - ng * (gn * total_m);
    u32 gn_size = min(n_stripes - ng * gn, gn), mt = rem / gn_size, in_g = rem - mt * gn_size;
    u32 stripe = ng * gn + in_g, raw_m = (M_SPLIT == 2u) ? (mt >> 1u) : mt;
    u32 sub_m = (M_SPLIT == 2u) ? ((mt & 1u) << 6u) : 0u;
    u32 e = tile_meta[1u + 2u * raw_m], m0 = tile_meta[2u + 2u * raw_m] + sub_m;
    u32 start = offsets[e], n_tok = offsets[e + 1u] - start;
    if (m0 >= n_tok) return;
    u32 stripe_cols = (((n + n_stripes - 1u) / n_stripes) + BN_SUB - 1u) & ~(BN_SUB - 1u);
    u32 n_base = stripe * stripe_cols, n_end = min(n_base + stripe_cols, n);
    if (n_base >= n_end) return;

    u32 shift = SORTED_X ? 0u : (((repeat & (repeat - 1u)) == 0u) ? static_cast<u32>(__ffs(repeat) - 1) : 32u);
    if constexpr (!SORTED_X) mx4_fill_rows<BM, false>(sm.rows, perm, start, n_tok, m0, repeat, shift);
    u32 tid = threadIdx.x, k_blks = k >> 5u, k_pairs = k_blks >> 1u;
    u32 lr = tid >> 2u, c16 = tid & 3u;
    u32 sr = SORTED_X ? ((m0 + lr < n_tok) ? (start + m0 + lr) : 0xFFFFFFFFu) : sm.rows[lr];
    bool r_ok = (sr != 0xFFFFFFFFu);
    const u8* a_base = r_ok ? (x_q + u64(sr) * u64(k) + (u64(c16) << 4u)) : x_q;
    u32 a_sw = mx4_swiz16(lr, c16);
    for (u32 pair = 0u; pair < k_pairs; pair++) {
        matmul::cp16(&sm.a_q[lr][(pair << 4u) | a_sw], a_base + (u64(pair) << 6u), r_ok);
    }
    matmul::cp_commit();
    const u8* xs_row = r_ok ? (x_s + u64(sr) * u64(k_blks)) : nullptr;
    for (u32 c = c16; c < k_blks; c += 4u) sm.a_s[lr][c] = xs_row ? __ldg(xs_row + c) : 127u;
    if constexpr (!SORTED_X) prim::block_sync();
    mx4_dmr_load_ep_meta<BM>(sm.rows, sm.ep_g, perm, gates, start, m0, n_tok, top_k, g_bf16, tid);
    u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks);
    u64 exp_off = u64(e) * u64(stride) * (q_rb + s_rb);
    bool share_w = (DS41_MX4_DMIX_EVICT < 2u) && (m0 + BM < n_tok);
    u64 w_pol = share_w ? mx4_norm_pol() : mx4_evict_pol();
    const u8 *wq_e = w0 + exp_off, *ws_e = wq_e + u64(stride) * q_rb;
    if (tid == 0u) {
        sm.meta = {wq_e, ws_e, static_cast<u16*>(out_ptr),
                   w_pol, q_rb, s_rb, n_base, n_end, n, k_blks, w_off, m0, n_tok, 0u};
    }
    uint4 rw_a = make_uint4(0u, 0u, 0u, 0u);
    u16 rs_a = 0x7F7Fu;
    if (k_blks > 0u) {
        u32 wr0 = tid >> 1u, wc0 = tid & 1u;
        const u8* wq0 = wq_e + u64(w_off + n_base + wr0) * q_rb + (u64(wc0) << 4u);
        const u8* ws0 = (tid < BN_SUB) ? (ws_e + u64(w_off + n_base + tid) * s_rb) : nullptr;
        uint4 rw0 = mx4_ld_evict4(wq0, w_pol);
        u16 rs0 = ws0 ? __ldg(reinterpret_cast<const u16*>(ws0)) : u16(0x7F7Fu);
        if (k_blks > 2u) {
            rw_a = mx4_ld_evict4(wq0 + 32u, w_pol);
            if (ws0) rs_a = __ldg(reinterpret_cast<const u16*>(ws0 + 2u));
        }
        *reinterpret_cast<uint4*>(&sm.w_q[0][wr0][mx4_dmr_swiz(wr0, wc0)]) = mx4_dmr_pack_nib(rw0);
        if (ws0) *reinterpret_cast<u16*>(&sm.w_s[0][tid][0]) = rs0;
    }
    matmul::cp_wait0();
    prim::block_sync();

    constexpr u32 MI = BM >> 5u, WM_SH = (BM == 128u) ? 6u : 5u;
    constexpr u32 WN_SH = (BN_SUB == 256u) ? 3u : 2u, WN_MSK = (1u << WN_SH) - 1u;
    const volatile Mx4HqMeta* mp = &sm.meta;
    u32 n_lim = mp->n_end;
    for (u32 n0 = mp->n_base; n0 < n_lim; n0 += BN_SUB) {
        u32 t = mx4_fresh_tid(), wr = t >> 1u, wc = t & 1u;
        u32 kb_tot = mp->k_blks, w_sw = mx4_dmr_swiz(wr, wc);
        u64 q_rb = mp->q_rb, s_rb = mp->s_rb, w_pol = mp->w_pol;
        const u8* wq_row = mp->wq_exp + u64(mp->w_off + n0 + wr) * q_rb + (u64(wc) << 4u);
        const u8* ws_row = (t < BN_SUB) ? (mp->ws_exp + u64(mp->w_off + n0 + t) * s_rb) : nullptr;
        auto ld_w = [&](u32 kb, uint4& rw, u16& rs) {
            rw = mx4_ld_evict4(wq_row + (u64(kb) << 4u), w_pol);
            if (ws_row) rs = __ldg(reinterpret_cast<const u16*>(ws_row + kb));
        };
        auto st_w = [&](u32 st, uint4 rw, u16 rs) {
            *reinterpret_cast<uint4*>(&sm.w_q[st][wr][w_sw]) = mx4_dmr_pack_nib(rw);
            if (ws_row) *reinterpret_cast<u16*>(&sm.w_s[st][t][0]) = rs;
        };
        u32 warp = t >> 5u, lane = t & 31u, wm = warp >> WN_SH, wn = warp & WN_MSK;
        u32 wm0 = mp->m0 + (wm << WM_SH), e_ntok = mp->n_tok, m_mask = 0u;
#pragma unroll
        for (u32 mi = 0u; mi < MI; mi++) { if (wm0 + (mi << 4u) < e_ntok) m_mask |= (1u << mi); }
        float acc[MI][4][4] = {};
        uint4 rw_b = make_uint4(0u, 0u, 0u, 0u);
        u16 rs_b = 0x7F7Fu;
        u32 g = lane >> 2u, t4 = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
        u32 sa_off = g + ((t4 & 1u) << 3u), wr_ld = (wn << 5u) + lane;
#pragma unroll 1
        for (u32 kb = 0u, st = 0u; kb < kb_tot; kb += 2u, st ^= 1u) {
            bool has_nxt = (kb + 2u) < kb_tot;
            if (kb + 4u < kb_tot) ld_w(kb + 4u, rw_b, rs_b);
            if (m_mask != 0u) {
                mx4_dmhq64_mma_pair(sm.a_q, sm.a_s, sm.w_q[st], sm.w_s[st], wm, wn, g, a_ld_r,
                                    half_c, sa_off, wr_ld, kb, acc);
            }
            if (has_nxt) {
                st_w(st ^ 1u, rw_a, rs_a);
                rw_a = rw_b;
                rs_a = rs_b;
                prim::block_sync();
            }
        }
        bool has_nxt_n = (n0 + BN_SUB) < n_lim;
        uint4 rw_n0 = make_uint4(0u, 0u, 0u, 0u);
        u16 rs_n0 = 0x7F7Fu;
        if (has_nxt_n && kb_tot > 0u) {
            const u8* wqn = wq_row + u64(BN_SUB) * q_rb;
            const u8* wsn = ws_row ? (ws_row + u64(BN_SUB) * s_rb) : nullptr;
            rw_n0 = mx4_ld_evict4(wqn, w_pol);
            if (wsn) rs_n0 = __ldg(reinterpret_cast<const u16*>(wsn));
            if (kb_tot > 2u) {
                rw_a = mx4_ld_evict4(wqn + 32u, w_pol);
                if (wsn) rs_a = __ldg(reinterpret_cast<const u16*>(wsn + 2u));
            }
        }
        prim::block_sync();
        if (!has_nxt_n) TESSERA_PDL_GO();
        mx4_dmr_emit_ep<BN_SUB, BM, MI>(sm.ep_bf16, sm.rows, sm.ep_g, acc, mp->out_ptr, mp->m0, n0,
                                        mp->n, mp->n_tok, m_mask, has_nxt_n);
        if (has_nxt_n && kb_tot > 0u) {
            st_w(0u, rw_n0, rs_n0);
            prim::block_sync();
        }
    }
}
#endif
