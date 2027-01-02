// Blackwell 16-column TC path for stacked MXFP8 matmul.

#if defined(TESSERA_CUDA)

using namespace tessera;

#ifndef DS41_SMX8_TC16_BLK
#define DS41_SMX8_TC16_BLK 4
#endif
#ifndef DS41_SMX8_TC64K_BLK
#define DS41_SMX8_TC64K_BLK 3
#endif
#ifndef DS41_SMX8_TC32P_BLK
#define DS41_SMX8_TC32P_BLK 2
#endif
#ifndef DS41_SMX8_EARLY
#define DS41_SMX8_EARLY 0
#endif
#ifndef DS41_SMX8_ONE_CHUNK
#define DS41_SMX8_ONE_CHUNK 0
#endif
#define DS41_SMX8_CAT2(a, b) a##b
#define DS41_SMX8_CAT(a, b) DS41_SMX8_CAT2(a, b)
#if defined(DS41_SMX8_PLANAR)
#define DS41_SMX8_NAME(s) DS41_SMX8_CAT(ds41_stacked_mx8p_, s)
#else
#define DS41_SMX8_NAME(s) DS41_SMX8_CAT(ds41_stacked_mx8_, s)
#endif
#if defined(DS41_SMX8_X_MX8)
#define DS41_SMX8_TC16_NAME(s) DS41_SMX8_NAME(DS41_SMX8_CAT(s, _xmx8))
#define DS41_SMX8_TC32P_NAME(s) DS41_SMX8_NAME(DS41_SMX8_CAT(s, _xmx8_prep))
#else
#define DS41_SMX8_TC16_NAME(s) DS41_SMX8_NAME(s)
#define DS41_SMX8_TC32P_NAME(s) DS41_SMX8_NAME(DS41_SMX8_CAT(s, _prep))
#endif
constexpr u32 DS41_SMX8_WARPS = 8u;
constexpr u32 DS41_SMX8_THREADS = 256u;
constexpr u32 DS41_SMX8_TC32_THREADS = 128u;
#ifndef DS41_SMX8_TC128_BLK
#define DS41_SMX8_TC128_BLK 2
#endif

static __device__ __forceinline__ uint4 smx8_ld_v4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 d[4];
    mma::ld_nc_v4<true>(static_cast<const u8*>(p), d);
    return make_uint4(d[0], d[1], d[2], d[3]);
#else
    return __ldg(reinterpret_cast<const uint4*>(p));
#endif
}
static __device__ __forceinline__ uint4 smx8_ld_cs4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 d0, d1, d2, d3;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) : "l"(p));
    return make_uint4(d0, d1, d2, d3);
#else
    return smx8_ld_v4(p);
#endif
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
static __device__ __forceinline__ u32 smx8_swiz16(u32 r, u32 c16) { return (c16 ^ ((r >> 1u) & 3u)) << 2u; }
static __device__ __forceinline__ u32 smx8_bmax_nan(u32 a, u32 b) {
    u32 r;
    asm("max.NaN.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
static __device__ __forceinline__ u32 smx8_bf4_e4m3(u32 a, u32 b, float inv) {
    u16 q0 = mma::f2_e4m3x2(__uint_as_float(a << 16u) * inv, __uint_as_float(a & 0xFFFF0000u) * inv);
    u16 q1 = mma::f2_e4m3x2(__uint_as_float(b << 16u) * inv, __uint_as_float(b & 0xFFFF0000u) * inv);
    return u32(q0) | (u32(q1) << 16u);
}
static __device__ __forceinline__ u64 smx8_ev_pol() {
    u64 pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
static __device__ __forceinline__ uint4 smx8_ld_ev4(const void* p, u64 pol) {
    uint4 v;
    asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}

template <u32 NT, u32 BLK>
static __device__ __forceinline__ void smx8_tc16_blk(
    const u32* sw0, const u32* sw1, u32 sa_in, u32 warp, const void* x_g, const u8* xs_g,
    u64 x_rs8, u32 rows, u32 ch_blk, u32 g, float acc[NT][4]) {
    u32 fa[4];
#if defined(DS41_SMX8_PLANAR)
    u32 w0 = (((warp << 2u) + BLK) << 3u) + (threadIdx.x & 3u);
    fa[0] = sw0[w0]; fa[1] = sw1[w0]; fa[2] = sw0[w0 + 4u]; fa[3] = sw1[w0 + 4u];
    u32 sa = sa_in;
#else
    (void)sa_in;
    constexpr u32 OFF = BLK * 33u, SH = ((OFF + 1u) & 3u) << 3u, W_ADD = (OFF + 1u) >> 2u;
    u32 bo = warp * 132u + OFF, t = threadIdx.x & 3u;
    u32 sa = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1 : sw0)[bo]);
    matmul::mx8_load_fa<SH>(sw0, sw1, warp * 33u + W_ADD + t, fa);
#endif
#if defined(DS41_SMX8_X_MX8)
    u32 kb = ch_blk + (warp << 2u) + BLK;
    const u8* xqk = static_cast<const u8*>(x_g) + (u64(kb) << 5u);
    const u8* xsk = xs_g + u64(kb);
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 mr = (ti << 3u) + g, fb[2] = {0u, 0u}, sb = 127u;
        if (mr < rows) {
            const u8* xp = xqk + ti * x_rs8;
            fb[0] = __ldg(reinterpret_cast<const u32*>(xp));
            fb[1] = __ldg(reinterpret_cast<const u32*>(xp + 16u));
            sb = u32(__ldg(xsk + ti * x_rs8));
        }
#if defined(DS41_SMX8_PLANAR)
        mma::mma_mx8(acc[ti], fa, fb, sa, sb, u16(BLK));
#else
        mma::mma_mx8(acc[ti], fa, fb, sa, sb);
#endif
    }
#else
    (void)xs_g;
    const mma::x_t* xk = static_cast<const mma::x_t*>(x_g) + ((ch_blk + (warp << 2u) + BLK) << 5u);
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 mr = (ti << 3u) + g;
#if defined(X_BF16)
        uint2 h0 = make_uint2(0u, 0u), h1 = h0;
        if (mr < rows) {
            const u16* xp = reinterpret_cast<const u16*>(xk + ti * x_rs8);
            h0 = *reinterpret_cast<const uint2*>(xp);
            h1 = *reinterpret_cast<const uint2*>(xp + 16u);
        }
        u32 m2 = smx8_bmax_nan(smx8_bmax_nan(h0.x & 0x7FFF7FFFu, h0.y & 0x7FFF7FFFu),
                               smx8_bmax_nan(h1.x & 0x7FFF7FFFu, h1.y & 0x7FFF7FFFu));
        u32 uam = max(m2 & 0xFFFFu, m2 >> 16u);
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u, 4));
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 2u, 4));
        float inv = 1.0f;
        u32 sb = (uam == 0u) ? 127u : ((uam > 0x7F80u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam << 16u), inv));
        u32 fb[2] = {smx8_bf4_e4m3(h0.x, h0.y, inv), smx8_bf4_e4m3(h1.x, h1.y, inv)};
#else
        float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0;
        if (mr < rows) {
            const mma::x_t* xp = xk + ti * x_rs8;
            v0 = mma::load_x4(xp);
            v1 = mma::load_x4(xp + 16u);
        }
        u32 uam = max(mma::umax4(v0), mma::umax4(v1));
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u, 4));
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 2u, 4));
        float inv = 1.0f;
        u32 sb = (uam == 0u) ? 127u : ((uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv));
        u32 fb[2] = {mma::e4m3x4(v0, inv), mma::e4m3x4(v1, inv)};
#endif
#if defined(DS41_SMX8_PLANAR)
        mma::mma_mx8(acc[ti], fa, fb, sa, sb, u16(BLK));
#else
        mma::mma_mx8(acc[ti], fa, fb, sa, sb);
#endif
    }
#endif
}

static __device__ __forceinline__ void smx8_tc16_xptr(
    const mma::x_t* x, u32 batch, u32 r0, u32 x_bs, u32 x_rs, u32 g, u32 t,
    const void*& x_g, const u8*& xs_g, u64& x_rs8) {
#if defined(DS41_SMX8_X_MX8)
    u32 x_row_b = x_rs + (x_rs >> 5u);
    const u8* xb = reinterpret_cast<const u8*>(x) + u64(r0) * x_row_b;
    x_g = xb + u64(g) * x_row_b + u64(batch) * x_bs + u64(t << 2u);
    xs_g = xb + u64(g) * x_row_b + u64(x_rs) + u64(batch) * (x_bs >> 5u);
    x_rs8 = u64(x_row_b) << 3u;
#else
    x_g = x + u64(batch) * x_bs + u64(r0 + g) * x_rs + u64(t << 2u);
    xs_g = nullptr;
    x_rs8 = u64(x_rs) << 3u;
#endif
}

#if defined(DS41_SMX8_PLANAR)
static __device__ __forceinline__ void smx8_tc16_load_p(
    const u8* wp, const u8* wsp, u32 step, u32 s_step, u64 l16, u32 lane, u64 pol, uint4 cur[5]) {
#pragma unroll
    for (u32 r = 0u; r < 4u; r++) cur[r] = smx8_ld_ev4(wp + u64(r) * step + l16, pol);
    if (lane < 4u) cur[4] = smx8_ld_ev4(wsp + u64(lane) * s_step, pol);
}

template <u32 W_ROWS>
static __device__ __forceinline__ void smx8_tc16_store_p(
    u32 (&sw)[W_ROWS][132], u32 (&sws)[W_ROWS][4], u32 r_base, u32 lane, const uint4 cur[5]) {
#pragma unroll
    for (u32 r = 0u; r < 4u; r++) *reinterpret_cast<uint4*>(&sw[r_base + r][lane << 2u]) = cur[r];
    if (lane < 4u) *reinterpret_cast<uint4*>(&sws[r_base + lane][0]) = cur[4];
}
#else
static __device__ __forceinline__ void smx8_tc16_load(
    const u8* wp, u32 step, u64 l16, u32 lane, u64 pol, uint4 cur[5]) {
#pragma unroll
    for (u32 r = 0u; r < 4u; r++) cur[r] = smx8_ld_ev4(wp + u64(r) * step + l16, pol);
    if (lane < 4u) cur[4] = smx8_ld_ev4(wp + u64(lane) * step + 512ull, pol);
}

static __device__ __forceinline__ void smx8_tc16_store(
    u32 (&sw)[16][140], u32 r_base, u32 lane, const uint4 cur[5]) {
#pragma unroll
    for (u32 r = 0u; r < 4u; r++) *reinterpret_cast<uint4*>(&sw[r_base + r][lane << 2u]) = cur[r];
    if (lane < 4u) *reinterpret_cast<uint4*>(&sw[r_base + lane][128u]) = cur[4];
}
#endif

template <u32 NT, u32 W_ROWS, u32 W_COLS>
static __device__ __forceinline__ void smx8_tc16_kloop(
    u32 (&sw)[2][W_ROWS][W_COLS],
#if defined(DS41_SMX8_PLANAR)
    u32 (&sws)[2][W_ROWS][4], const u8* ws_base, u32 s_step,
#endif
    const u8* w_base, u32 step, u64 l16, u32 lane, u32 r_base, u32 nh, u32 kw, u32 g, u32 t,
    u32 ch0, u32 ch1, const void* x_g, const u8* xs_g, u64 x_rs8, u32 nr, float acc[NT][4]) {
    u64 pol = smx8_ev_pol();
    uint4 cur[5];
    if (!DS41_SMX8_EARLY) TESSERA_PDL();
    if (ch0 < ch1) {
#if defined(DS41_SMX8_PLANAR)
        smx8_tc16_load_p(w_base + (u64(ch0) << 9u), ws_base + (u64(ch0) << 4u),
                         step, s_step, l16, lane, pol, cur);
#else
        smx8_tc16_load(w_base + u64(ch0) * 528ull, step, l16, lane, pol, cur);
#endif
    }
    if (DS41_SMX8_EARLY) TESSERA_PDL();
#pragma unroll 1
    for (u32 ch = ch0; ch < ch1; ch++) {
        u32 buf = (ch - ch0) & 1u;
        u32 w_off = (nh << 4u) + g;
#if defined(DS41_SMX8_PLANAR)
        smx8_tc16_store_p(sw[buf], sws[buf], r_base, lane, cur);
        prim::block_sync();
        u32 sa = sws[buf][(nh << 4u) + ((t & 1u) ? (g + 8u) : g)][kw];
        const u8* wn = w_base + (u64(ch + 1u) << 9u);
        const u8* wsn = ws_base + (u64(ch + 1u) << 4u);
#else
        (void)t;
        smx8_tc16_store(sw[buf], r_base, lane, cur);
        prim::block_sync();
        u32 sa = 0u;
        const u8* wn = w_base + u64(ch + 1u) * 528ull;
#endif
        const u32 *sw0 = sw[buf][w_off], *sw1 = sw[buf][w_off + 8u];
        u32 ch_blk = ch << 4u;
        bool has_n = (ch + 1u < ch1);
        if (has_n) cur[0] = smx8_ld_ev4(wn + l16, pol);
        smx8_tc16_blk<NT, 0u>(sw0, sw1, sa, kw, x_g, xs_g, x_rs8, nr, ch_blk, g, acc);
        if (has_n) cur[1] = smx8_ld_ev4(wn + step + l16, pol);
        smx8_tc16_blk<NT, 1u>(sw0, sw1, sa, kw, x_g, xs_g, x_rs8, nr, ch_blk, g, acc);
        if (has_n) cur[2] = smx8_ld_ev4(wn + 2ull * step + l16, pol);
        smx8_tc16_blk<NT, 2u>(sw0, sw1, sa, kw, x_g, xs_g, x_rs8, nr, ch_blk, g, acc);
        if (has_n) {
            cur[3] = smx8_ld_ev4(wn + 3ull * step + l16, pol);
#if defined(DS41_SMX8_PLANAR)
            if (lane < 4u) cur[4] = smx8_ld_ev4(wsn + u64(lane) * s_step, pol);
#else
            if (lane < 4u) cur[4] = smx8_ld_ev4(wn + u64(lane) * step + 512ull, pol);
#endif
        }
        smx8_tc16_blk<NT, 3u>(sw0, sw1, sa, kw, x_g, xs_g, x_rs8, nr, ch_blk, g, acc);
    }
}

template <u32 NT, bool SPLIT>
static __device__ __forceinline__ void smx8_tc16_run(
    const mma::x_t* x, const u8* w, mma::y_t* out, u32 batches, u32 rows, u32 n, u32 k, u32 block,
    u32 first, u32 step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs,
    u32 ks, float* part, u32* cnt) {
    constexpr u32 M_PAD = NT * 8u;
    constexpr bool ONE_CH = SPLIT && (DS41_SMX8_ONE_CHUNK != 0);
    union alignas(16) sm_t {
#if defined(DS41_SMX8_PLANAR)
        struct { u32 sw[ONE_CH ? 1 : 2][16][132]; u32 sws[ONE_CH ? 1 : 2][16][4]; } p;
#else
        u32 sw[ONE_CH ? 1 : 2][16][140];
#endif
        float red[4][M_PAD][17];
    };
    __shared__ sm_t sm;
    __shared__ u32 is_last;
    u32 batch = blockIdx.y;
    if (batch >= batches) return;
    u32 nb = n >> 4u, ob_n = SPLIT ? (blockIdx.x % nb) : blockIdx.x;
    u32 p = SPLIT ? (blockIdx.x / nb) : 0u, n0 = ob_n << 4u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = lane >> 2u, t = lane & 3u, r_base = warp << 2u;
    const void* x_g;
    const u8* xs_g;
    u64 x_rs8;
    smx8_tc16_xptr(x, batch, 0u, x_bs, x_rs, g, t, x_g, xs_g, x_rs8);
#if defined(DS41_SMX8_PLANAR)
    u64 row0 = u64(batch) * block + first + u64(n0 + r_base);
    u32 s_step = step >> 5u;
    const u8* w_base = w + 128ull + row0 * step;
    const u8* ws_base = w + 128ull + __ldg(reinterpret_cast<const unsigned long long*>(w)) + row0 * s_step;
#else
    const u8* w_base = w + u64(batch) * block + first + u64(n0 + r_base) * step;
#endif
    mma::y_t* ob = out + u64(batch) * o_bs;
    float acc[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    u64 pol = smx8_ev_pol(), l16 = u64(lane) << 4u;
    uint4 cur[5];
    if constexpr (ONE_CH) {
        (void)k;
        if (!DS41_SMX8_EARLY) TESSERA_PDL();
#if defined(DS41_SMX8_PLANAR)
        smx8_tc16_load_p(w_base + (u64(p) << 9u), ws_base + (u64(p) << 4u), step, s_step, l16, lane, pol, cur);
        if (DS41_SMX8_EARLY) TESSERA_PDL();
        smx8_tc16_store_p(sm.p.sw[0], sm.p.sws[0], r_base, lane, cur);
        prim::block_sync();
        const u32 *sw0 = sm.p.sw[0][g], *sw1 = sm.p.sw[0][g + 8u];
        u32 sa = sm.p.sws[0][(t & 1u) ? (g + 8u) : g][warp];
#else
        smx8_tc16_load(w_base + u64(p) * 528ull, step, l16, lane, pol, cur);
        if (DS41_SMX8_EARLY) TESSERA_PDL();
        smx8_tc16_store(sm.sw[0], r_base, lane, cur);
        prim::block_sync();
        const u32 *sw0 = sm.sw[0][g], *sw1 = sm.sw[0][g + 8u];
        u32 sa = 0u;
#endif
        u32 ch_blk = p << 4u;
        smx8_tc16_blk<NT, 0u>(sw0, sw1, sa, warp, x_g, xs_g, x_rs8, rows, ch_blk, g, acc);
        smx8_tc16_blk<NT, 1u>(sw0, sw1, sa, warp, x_g, xs_g, x_rs8, rows, ch_blk, g, acc);
        smx8_tc16_blk<NT, 2u>(sw0, sw1, sa, warp, x_g, xs_g, x_rs8, rows, ch_blk, g, acc);
        smx8_tc16_blk<NT, 3u>(sw0, sw1, sa, warp, x_g, xs_g, x_rs8, rows, ch_blk, g, acc);
    } else {
        u32 nchunks = k >> 9u;
        u32 ch0 = SPLIT ? u32((u64(p) * u64(nchunks)) / u64(ks)) : 0u;
        u32 ch1 = SPLIT ? u32((u64(p + 1u) * u64(nchunks)) / u64(ks)) : nchunks;
        (void)pol; (void)cur;
#if defined(DS41_SMX8_PLANAR)
        smx8_tc16_kloop<NT, 16u, 132u>(sm.p.sw, sm.p.sws, ws_base, s_step, w_base, step, l16, lane,
                                       r_base, 0u, warp, g, t, ch0, ch1, x_g, xs_g, x_rs8, rows, acc);
#else
        smx8_tc16_kloop<NT, 16u, 140u>(sm.sw, w_base, step, l16, lane,
                                       r_base, 0u, warp, g, t, ch0, ch1, x_g, xs_g, x_rs8, rows, acc);
#endif
    }
    prim::block_sync();
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tr = (ti << 3u) + (t << 1u);
        sm.red[warp][tr][g] = acc[ti][0]; sm.red[warp][tr + 1u][g] = acc[ti][1];
        sm.red[warp][tr][g + 8u] = acc[ti][2]; sm.red[warp][tr + 1u][g + 8u] = acc[ti][3];
    }
    prim::block_sync();
    u32 col = tid & 15u, tr0 = tid >> 4u;
    if constexpr (!SPLIT) {
        (void)ks; (void)part; (void)cnt; (void)is_last;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            u32 tr = tr0 + (ti << 3u);
            if (tr < rows) {
                float v = sm.red[0][tr][col] + sm.red[1][tr][col]
                    + sm.red[2][tr][col] + sm.red[3][tr][col];
                mma::store_y(ob, u64(tr) * o_rs + n0 + col, v);
            }
        }
    } else {
        u32 cidx = batch * nb + ob_n;
        u64 te = u64(rows) << 4u, base = u64(cidx) * u64(ks) * te, pb = base + u64(p) * te;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            u32 tr = tr0 + (ti << 3u);
            if (tr < rows) {
                part[pb + (u64(tr) << 4u) + u64(col)] = sm.red[0][tr][col]
                    + sm.red[1][tr][col] + sm.red[2][tr][col] + sm.red[3][tr][col];
            }
        }
        prim::block_sync();
        if (tid == 0u) {
            u32 done = prim::fetch_add_gpu(cnt + cidx, 1u) + 1u;
            is_last = (done == ks) ? 1u : 0u;
            if (is_last) prim::store_relaxed_gpu(cnt + cidx, 0u);
        }
        prim::block_sync();
        if (!is_last) return;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            u32 tr = tr0 + (ti << 3u);
            if (tr < rows) {
                const float* rp = part + base + (u64(tr) << 4u) + u64(col);
                float s = 0.0f;
                for (u32 sp = 0u; sp < ks; sp++) s += __ldcg(rp + u64(sp) * te);
                mma::store_y(ob, u64(tr) * o_rs + n0 + col, s);
            }
        }
    }
}

#define DS41_SMX8_TC16_DEF(NAME, NT, BLK)                                                          \
    extern "C" __global__ __launch_bounds__(DS41_SMX8_TC32_THREADS, BLK) void NAME(                \
        const mma::x_t* x, const u8* w, mma::y_t* out, u32 batches, u32 rows, u32 n, u32 k,        \
        u32 block, u32 first, u32 step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs) {                  \
        smx8_tc16_run<NT, false>(x, w, out, batches, rows, n, k, block, first, step, x_bs, x_rs,   \
                                 o_bs, o_rs, 1u, nullptr, nullptr);                                \
    }
#define DS41_SMX8_SK_DEF(NAME, NT, BLK)                                                            \
    extern "C" __global__ __launch_bounds__(DS41_SMX8_TC32_THREADS, BLK) void NAME(                \
        const mma::x_t* x, const u8* w, mma::y_t* out, u32 batches, u32 rows, u32 n, u32 k,        \
        u32 block, u32 first, u32 step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs, u32 ks,            \
        float* part, u32* cnt) {                                                                   \
        smx8_tc16_run<NT, true>(x, w, out, batches, rows, n, k, block, first, step, x_bs, x_rs,    \
                                o_bs, o_rs, ks, part, cnt);                                        \
    }

DS41_SMX8_TC16_DEF(DS41_SMX8_TC16_NAME(tc8), 1u, DS41_SMX8_TC16_BLK)
DS41_SMX8_TC16_DEF(DS41_SMX8_TC16_NAME(tc16), 2u, DS41_SMX8_TC16_BLK)
DS41_SMX8_TC16_DEF(DS41_SMX8_TC16_NAME(tc32k), 4u, DS41_SMX8_TC16_BLK)
DS41_SMX8_TC16_DEF(DS41_SMX8_TC16_NAME(tc64k), 8u, DS41_SMX8_TC64K_BLK)
DS41_SMX8_SK_DEF(DS41_SMX8_TC16_NAME(sk8), 1u, DS41_SMX8_TC16_BLK)
DS41_SMX8_SK_DEF(DS41_SMX8_TC16_NAME(sk16), 2u, DS41_SMX8_TC16_BLK)
DS41_SMX8_SK_DEF(DS41_SMX8_TC16_NAME(sk32), 4u, DS41_SMX8_TC16_BLK)
DS41_SMX8_SK_DEF(DS41_SMX8_TC16_NAME(sk64), 8u, DS41_SMX8_TC64K_BLK)
#undef DS41_SMX8_TC16_DEF
#undef DS41_SMX8_SK_DEF

#if defined(DS41_SMX8_PLANAR) && defined(DS41_SMX8_PREP)
// Zero-scratch BN=32 BM=64 planar kernel emitting TMA-swizzled MXFP8.
template <u32 NT>
static __device__ __forceinline__ void smx8_tc32p_prep_run(
    const mma::x_t* x, const u8* w, mma::y_t* out, u32 batches, u32 rows, u32 n, u32 k, u32 block,
    u32 first, u32 step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs) {
    (void)o_bs;
    constexpr u32 M_PAD = NT * 8u;
    union alignas(16) sm32p_t {
        struct { u32 sw[2][32][132]; u32 sws[2][32][4]; } p;
        float red[4][M_PAD][33];
    };
    __shared__ sm32p_t sm;
    u32 rtiles = (rows + 63u) >> 6u, batch = blockIdx.y / rtiles;
    if (batch >= batches) return;
    u32 r0 = (blockIdx.y % rtiles) << 6u, n0 = blockIdx.x << 5u;
    u32 nr_cta = (rows > r0) ? min(64u, rows - r0) : 0u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 nh = warp >> 2u, kw = warp & 3u, g = lane >> 2u, t = lane & 3u, r_base = warp << 2u;
    const void* x_g;
    const u8* xs_g;
    u64 x_rs8;
    smx8_tc16_xptr(x, batch, r0, x_bs, x_rs, g, t, x_g, xs_g, x_rs8);
    u64 row0 = u64(batch) * block + first + u64(n0 + r_base);
    u32 s_step = step >> 5u;
    const u8* w_base = w + 128ull + row0 * step;
    const u8* ws_base = w + 128ull + __ldg(reinterpret_cast<const unsigned long long*>(w)) + row0 * s_step;
    float acc[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    smx8_tc16_kloop<NT, 32u, 132u>(sm.p.sw, sm.p.sws, ws_base, s_step, w_base, step, u64(lane) << 4u,
                                   lane, r_base, nh, kw, g, t, 0u, k >> 9u, x_g, xs_g, x_rs8, nr_cta, acc);
    prim::block_sync();
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tr = (ti << 3u) + (t << 1u), c0 = (nh << 4u) + g, c1 = c0 + 8u;
        sm.red[kw][tr][c0] = acc[ti][0]; sm.red[kw][tr + 1u][c0] = acc[ti][1];
        sm.red[kw][tr][c1] = acc[ti][2]; sm.red[kw][tr + 1u][c1] = acc[ti][3];
    }
    prim::block_sync();
    u32 g_col = batch * n + n0, by = r0 >> 7u, ns = o_rs >> 6u;
    u32 s = g_col >> 6u, epair = g_col >> 7u, b_idx = (g_col >> 5u) & 3u;
    u32* dst_tile = reinterpret_cast<u32*>(out) + (u64(by) * ns + s) * 2048ull;
    u8* xs_b = reinterpret_cast<u8*>(out) + u64((rows + 127u) & ~127u) * u64(o_rs)
        + (u64(by) * (o_rs >> 7u) + epair) * 512ull;
    u32 sub = tid & 1u, c16 = ((g_col >> 4u) & 2u) | sub;
    if (tid < 128u) {
        u32 lr = tid >> 1u, r_in_128 = (r0 & 64u) + lr;
        bool ok = lr < nr_cta;
        float4 v[4] = {};
        if (ok) {
            u32 col0 = sub << 4u;
#pragma unroll
            for (u32 q = 0u; q < 4u; q++) {
                u32 c = col0 + (q << 2u);
                v[q] = make_float4(
                    sm.red[0][lr][c] + sm.red[1][lr][c] + sm.red[2][lr][c] + sm.red[3][lr][c],
                    sm.red[0][lr][c + 1u] + sm.red[1][lr][c + 1u] + sm.red[2][lr][c + 1u] + sm.red[3][lr][c + 1u],
                    sm.red[0][lr][c + 2u] + sm.red[1][lr][c + 2u] + sm.red[2][lr][c + 2u] + sm.red[3][lr][c + 2u],
                    sm.red[0][lr][c + 3u] + sm.red[1][lr][c + 3u] + sm.red[2][lr][c + 3u] + sm.red[3][lr][c + 3u]);
            }
        }
        u32 uam = max(max(mma::umax4(v[0]), mma::umax4(v[1])),
                      max(mma::umax4(v[2]), mma::umax4(v[3])));
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
        u32 e = 127u;
        uint4 q4 = make_uint4(0u, 0u, 0u, 0u);
        if (ok) {
            float inv = 1.0f;
            e = (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
            q4 = make_uint4(mma::e4m3x4(v[0], inv), mma::e4m3x4(v[1], inv),
                            mma::e4m3x4(v[2], inv), mma::e4m3x4(v[3], inv));
        }
        *reinterpret_cast<uint4*>(&dst_tile[(r_in_128 << 4u) + smx8_swiz16(r_in_128, c16)]) = q4;
        if (sub == 0u) xs_b[(u64(r_in_128) << 2u) + b_idx] = static_cast<u8>(e);
    } else if ((r0 & 64u) == 0u && r0 + 64u >= rows) {
        u32 r_in_128 = 64u + ((tid - 128u) >> 1u);
        *reinterpret_cast<uint4*>(&dst_tile[(r_in_128 << 4u) + smx8_swiz16(r_in_128, c16)]) =
            make_uint4(0u, 0u, 0u, 0u);
        if (sub == 0u) xs_b[(u64(r_in_128) << 2u) + b_idx] = static_cast<u8>(127u);
    }
}

#define DS41_SMX8_TC32P_DEF(NAME, NT)                                                              \
    extern "C" __global__ __launch_bounds__(DS41_SMX8_THREADS, DS41_SMX8_TC32P_BLK) void NAME(     \
        const mma::x_t* x, const u8* w, mma::y_t* out, u32 batches, u32 rows, u32 n, u32 k,        \
        u32 block, u32 first, u32 step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs) {                  \
        smx8_tc32p_prep_run<NT>(x, w, out, batches, rows, n, k, block, first, step, x_bs, x_rs,    \
                                o_bs, o_rs);                                                       \
    }

DS41_SMX8_TC32P_DEF(DS41_SMX8_TC32P_NAME(tc32p), 4u)
DS41_SMX8_TC32P_DEF(DS41_SMX8_TC32P_NAME(tc64p), 8u)
#undef DS41_SMX8_TC32P_DEF
#endif

#endif
#endif
