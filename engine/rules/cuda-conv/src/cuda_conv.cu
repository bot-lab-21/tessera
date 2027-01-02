// Vectorized CUDA ragged causal convolution kernels.
#include <tessera/1/core>
using namespace tessera;
#if defined(TESSERA_CUDA)
#ifndef CC_VEC8
#define CC_VEC8 0
#endif
#ifndef CC_FAST_MATH
#define CC_FAST_MATH 1
#endif
#ifndef CC_SPAN_WARPS
#define CC_SPAN_WARPS 2
#endif
#ifndef CC_SPAN_RTILE
#define CC_SPAN_RTILE 16
#endif
#ifndef CC_TRI_RTILE
#define CC_TRI_RTILE 8
#endif
#ifndef CC_TRI_V8
#define CC_TRI_V8 0
#endif
#ifndef CC_SPAN_BLK
#define CC_SPAN_BLK 8
#endif
#ifndef CC_ROWS_BLK
#define CC_ROWS_BLK 8
#endif
#ifndef CC_SPAN_CUSTOM
#define CC_SPAN_CUSTOM 0
#endif
#ifndef CC_IO_ABI
#define CC_IO_ABI 0
#endif
#ifndef CC_POST_RMS
#define CC_POST_RMS 0
#endif
#define CC_CAT2_I(a, b) a##b
#define CC_CAT2(a, b) CC_CAT2_I(a, b)
#define CC_CAT_I(a, b, c) a##_w##b##_r##c
#define CC_CAT(a, b, c) CC_CAT_I(a, b, c)
#if CC_IO_ABI
#define CC_IO_NAME(b) CC_CAT2(b, _io)
#else
#define CC_IO_NAME(b) b
#endif
#if CC_POST_RMS
#define CC_RMS_NAME(b) CC_CAT2(b, _rms)
#else
#define CC_RMS_NAME(b) b
#endif
#if CC_VEC8
#define CC_V8_NAME(b) CC_CAT2(b, _v8)
#else
#define CC_V8_NAME(b) b
#endif
#if CC_SPAN_CUSTOM
#define CC_SPAN_NAME(b) CC_IO_NAME(CC_RMS_NAME(CC_V8_NAME(CC_CAT(b, CC_SPAN_WARPS, CC_SPAN_RTILE))))
#else
#define CC_SPAN_NAME(b) CC_IO_NAME(CC_RMS_NAME(CC_V8_NAME(b)))
#endif
namespace {
constexpr u32 CC_THREADS = u32(CC_SPAN_WARPS) * 32u, CC_ROWS_THREADS = 32u, CC_ROWS_MAX = 64u, CC_RTILE = u32(CC_SPAN_RTILE), CC_TRI_RT = u32(CC_TRI_RTILE), CC_PEEK_RT = 4u, CC_MAX_HIST = 16u, CC_TRI_MAX_Y = 16u;
constexpr u32 CC_KZ = ~0u, CC_KS2 = ~1u, CC_KS1 = ~2u, CC_KS0 = ~3u;
static_assert(CC_THREADS * u32(CC_SPAN_BLK) <= 1024u, "conv_span exceeds SM thread cap");
TESSERA_FN float4 cc_z4() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }
TESSERA_FN float4 cc_ld_f4(const float* p) { return *reinterpret_cast<const float4*>(p); }
TESSERA_FN void cc_st_f4(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }
TESSERA_FN uint2 cc_ld_bf4_raw(const float* p, u64 off) { return *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(p) + off); }
TESSERA_FN float4 cc_unpack_bf4(uint2 r) { return make_float4(__uint_as_float(r.x << 16u), __uint_as_float(r.x & 0xffff0000u), __uint_as_float(r.y << 16u), __uint_as_float(r.y & 0xffff0000u)); }
TESSERA_FN float4 cc_ld_bf4(const float* p, u64 off) { return cc_unpack_bf4(cc_ld_bf4_raw(p, off)); }
TESSERA_FN void cc_st_bf4(float* p, u64 off, float4 v) { *reinterpret_cast<uint2*>(reinterpret_cast<u16*>(p) + off) = make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w)); }
TESSERA_FN float4 cc_ld4(const float* p, u64 off, bool bf) { return bf ? cc_ld_bf4(p, off) : *reinterpret_cast<const float4*>(p + off); }
TESSERA_FN void cc_st4(float* p, u64 off, float4 v, bool bf) { if (bf) cc_st_bf4(p, off, v); else *reinterpret_cast<float4*>(p + off) = v; }
TESSERA_FN float4 cc_ld_hist(int idx, const float* x, const float* st, u64 base, u32 width, u32 c, bool x_bf, bool ok_s = true) { return (idx >= 0) ? cc_ld4(x, u64(idx) * width + c, x_bf) : ((idx <= -2 && ok_s) ? cc_ld_f4(st + base + u64(-2 - idx) * width) : cc_z4()); }
TESSERA_FN void cc_ld_st3(const float* st, u64 base, u32 width, bool ok, float4& h0, float4& h1, float4& h2) { h0 = ok ? cc_ld_f4(st + base) : cc_z4(); h1 = ok ? cc_ld_f4(st + base + width) : cc_z4(); h2 = ok ? cc_ld_f4(st + base + 2ull * width) : cc_z4(); }
TESSERA_FN uint4 cc_ld_bf8(const float* p, u64 off) { return *reinterpret_cast<const uint4*>(reinterpret_cast<const u16*>(p) + off); }
TESSERA_FN uint4 cc_ld_bf8_cs(const float* p, u64 off) { return __ldcs(reinterpret_cast<const uint4*>(reinterpret_cast<const u16*>(p) + off)); }
TESSERA_FN void cc_st_bf8(float* p, u64 off, uint4 v) { *reinterpret_cast<uint4*>(reinterpret_cast<u16*>(p) + off) = v; }
TESSERA_FN void cc_st_bf8_cs(float* p, u64 off, uint4 v) { __stcs(reinterpret_cast<uint4*>(reinterpret_cast<u16*>(p) + off), v); }
TESSERA_FN void cc_st_st3(float* keep, u64 base, u32 width, float4 k0, float4 k1, float4 k2) { cc_st_f4(keep + base, k0); cc_st_f4(keep + base + width, k1); cc_st_f4(keep + base + 2ull * width, k2); }
TESSERA_FN void cc_st_st3_cs(float* keep, u64 base, u32 width, float4 k0, float4 k1, float4 k2) { __stcs(reinterpret_cast<float4*>(keep + base), k0); __stcs(reinterpret_cast<float4*>(keep + base + width), k1); __stcs(reinterpret_cast<float4*>(keep + base + 2ull * width), k2); }
template <bool W_BF16> TESSERA_FN float cc_ld_w(const u8* w, u64 off) { if constexpr (W_BF16) return prim::from_bf16(reinterpret_cast<const u16*>(w)[off]); return reinterpret_cast<const float*>(w)[off]; }
template <bool W_BF16> TESSERA_FN float4 cc_ld_wt(const u8* w, u64 wc, u32 taps, u32 j) { return make_float4(cc_ld_w<W_BF16>(w, wc * taps + j), cc_ld_w<W_BF16>(w, (wc + 1u) * taps + j), cc_ld_w<W_BF16>(w, (wc + 2u) * taps + j), cc_ld_w<W_BF16>(w, (wc + 3u) * taps + j)); }
template <bool W_BF16> TESSERA_FN void cc_ld_w4(const u8* w, u64 c_off, float4& w0, float4& w1, float4& w2, float4& w3) {
    if constexpr (W_BF16) {
        const u32* p = reinterpret_cast<const u32*>(w + (c_off << 3u)); uint4 a = __ldg(reinterpret_cast<const uint4*>(p)), b = __ldg(reinterpret_cast<const uint4*>(p + 4u));
        auto lo = [](u32 u) { return __uint_as_float(u << 16u); }; auto hi = [](u32 u) { return __uint_as_float(u & 0xffff0000u); };
        w0 = make_float4(lo(a.x), lo(a.z), lo(b.x), lo(b.z)); w1 = make_float4(hi(a.x), hi(a.z), hi(b.x), hi(b.z)); w2 = make_float4(lo(a.y), lo(a.w), lo(b.y), lo(b.w)); w3 = make_float4(hi(a.y), hi(a.w), hi(b.y), hi(b.w));
    } else {
        const float* p = reinterpret_cast<const float*>(w) + (c_off << 2u); float4 r0 = __ldg(reinterpret_cast<const float4*>(p)), r1 = __ldg(reinterpret_cast<const float4*>(p + 4u)), r2 = __ldg(reinterpret_cast<const float4*>(p + 8u)), r3 = __ldg(reinterpret_cast<const float4*>(p + 12u));
        w0 = make_float4(r0.x, r1.x, r2.x, r3.x); w1 = make_float4(r0.y, r1.y, r2.y, r3.y); w2 = make_float4(r0.z, r1.z, r2.z, r3.z); w3 = make_float4(r0.w, r1.w, r2.w, r3.w);
    }
}
TESSERA_FN float4 cc_fma4(float4 a, float4 b, float4 c) { return make_float4(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y), fmaf(a.z, b.z, c.z), fmaf(a.w, b.w, c.w)); }
TESSERA_FN float4 cc_tap4(float4 h0, float4 h1, float4 h2, float4 cur, float4 w0, float4 w1, float4 w2, float4 w3) { return cc_fma4(cur, w3, cc_fma4(h2, w2, cc_fma4(h1, w1, cc_fma4(h0, w0, cc_z4())))); }
template <bool W_BF16> struct CcTap4;
template <> struct CcTap4<true> {
    uint4 q0, q1;
    TESSERA_FN void load(const u8* w, u64 c_off) { const uint4* p = reinterpret_cast<const uint4*>(w + (c_off << 3u)); q0 = __ldg(p); q1 = __ldg(p + 1u); }
    TESSERA_FN float4 sum(float4 h0, float4 h1, float4 h2, float4 cur) const { return make_float4(prim::dot4_bf16_u2(q0.x, q0.y, h0.x, h1.x, h2.x, cur.x), prim::dot4_bf16_u2(q0.z, q0.w, h0.y, h1.y, h2.y, cur.y), prim::dot4_bf16_u2(q1.x, q1.y, h0.z, h1.z, h2.z, cur.z), prim::dot4_bf16_u2(q1.z, q1.w, h0.w, h1.w, h2.w, cur.w)); }
};
template <> struct CcTap4<false> {
    float4 w0, w1, w2, w3;
    TESSERA_FN void load(const u8* w, u64 c_off) { cc_ld_w4<false>(w, c_off, w0, w1, w2, w3); }
    TESSERA_FN float4 sum(float4 h0, float4 h1, float4 h2, float4 cur) const { return cc_tap4(h0, h1, h2, cur, w0, w1, w2, w3); }
};
struct CcTap8 {
    uint4 q0, q1, q2, q3;
    TESSERA_FN void load(const u8* w, u64 c_off) { const uint4* p = reinterpret_cast<const uint4*>(w + (c_off << 3u)); q0 = __ldg(p); q1 = __ldg(p + 1u); q2 = __ldg(p + 2u); q3 = __ldg(p + 3u); }
    TESSERA_FN float4 sum_a(float4 h0, float4 h1, float4 h2, float4 cur) const { return make_float4(prim::dot4_bf16_u2(q0.x, q0.y, h0.x, h1.x, h2.x, cur.x), prim::dot4_bf16_u2(q0.z, q0.w, h0.y, h1.y, h2.y, cur.y), prim::dot4_bf16_u2(q1.x, q1.y, h0.z, h1.z, h2.z, cur.z), prim::dot4_bf16_u2(q1.z, q1.w, h0.w, h1.w, h2.w, cur.w)); }
    TESSERA_FN float4 sum_b(float4 h0, float4 h1, float4 h2, float4 cur) const { return make_float4(prim::dot4_bf16_u2(q2.x, q2.y, h0.x, h1.x, h2.x, cur.x), prim::dot4_bf16_u2(q2.z, q2.w, h0.y, h1.y, h2.y, cur.y), prim::dot4_bf16_u2(q3.x, q3.y, h0.z, h1.z, h2.z, cur.z), prim::dot4_bf16_u2(q3.z, q3.w, h0.w, h1.w, h2.w, cur.w)); }
};
TESSERA_FN float cc_inv_dim(u32 d) { return (d != 0u) ? __uint_as_float((254u << 23u) - __float_as_uint(float(d))) : 0.0f; }
TESSERA_FN float4 cc_rnd4(float4 v) { return cc_unpack_bf4(make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w))); }
TESSERA_FN float cc_rsqrt(float v) {
#if CC_FAST_MATH && defined(TESSERA_CUDA)
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v));
    return r;
#else
    return rsqrtf(v);
#endif
}
TESSERA_FN float cc_silu(float v) {
#if CC_FAST_MATH && defined(TESSERA_CUDA)
    float e, r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-v * 1.4426950408889634f));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
    return __fmul_rn(v, r);
#elif CC_FAST_MATH
    return __fmul_rn(v, __frcp_rn(1.0f + __expf(-v)));
#else
    return v / (1.0f + expf(-v));
#endif
}
TESSERA_FN float4 cc_silu4(float4 v) { return make_float4(cc_silu(v.x), cc_silu(v.y), cc_silu(v.z), cc_silu(v.w)); }
TESSERA_FN float4 cc_add4(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
TESSERA_FN float4 cc_post_cur(float4 sum, float4 xv, const float* __restrict__ res, u64 off, float scale, u32 post, u32 io) {
    if (post == 0u) return sum; if ((io & 8u) != 0u) sum = cc_rnd4(sum); if (post == 4u) return cc_silu4(sum);
    float4 rv = (post == 2u || post == 3u) ? cc_ld4(res, off, (io & 2u) != 0u) : cc_z4();
    if (post == 3u) { sum = cc_silu4(sum); return cc_add4(((io & 16u) != 0u) ? cc_rnd4(sum) : sum, rv); }
    sum = cc_add4(xv, sum); if ((io & 16u) != 0u) sum = cc_rnd4(sum); sum = make_float4(sum.x * scale, sum.y * scale, sum.z * scale, sum.w * scale);
    return (post == 2u) ? cc_add4(((io & 32u) != 0u) ? cc_rnd4(sum) : sum, rv) : sum;
}
TESSERA_FN float4 cc_post4(float4 sum, const float* __restrict__ x, const float* __restrict__ res, u64 off, float scale, u32 post, u32 io) { return (post == 0u) ? sum : cc_post_cur(sum, (post == 3u || post == 4u) ? cc_z4() : cc_ld4(x, off, (io & 1u) != 0u), res, off, scale, post, io); }
TESSERA_FN float4 cc_silu_rms4(float4 sum, float eps, float scale, float inv_dim, u32 rms_dim, u32 io) {
    float4 y = cc_silu4(((io & 8u) != 0u) ? cc_rnd4(sum) : sum); if (rms_dim == 0u) return y; if ((io & 16u) != 0u) y = cc_rnd4(y);
    float ss = fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w)));
    if (rms_dim >= 8u) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
    if (rms_dim >= 16u) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
    if (rms_dim >= 32u) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 4);
    if (rms_dim >= 64u) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 8);
    if (rms_dim >= 128u) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 16);
    float inv = cc_rsqrt(fmaf(ss, inv_dim, eps)); y = make_float4(__fmul_rn(y.x, inv), __fmul_rn(y.y, inv), __fmul_rn(y.z, inv), __fmul_rn(y.w, inv));
    if ((io & 32u) != 0u) y = cc_rnd4(y);
    return (scale != 1.0f) ? make_float4(__fmul_rn(y.x, scale), __fmul_rn(y.y, scale), __fmul_rn(y.z, scale), __fmul_rn(y.w, scale)) : y;
}
TESSERA_FN void cc_rms8(float4 sa, float4 sb, float eps, float scale, float inv_dim, u32 rms_dim, u32 io, float4& ya, float4& yb) {
    if ((io & 8u) != 0u) { sa = cc_rnd4(sa); sb = cc_rnd4(sb); }
    ya = cc_silu4(sa); yb = cc_silu4(sb);
    if (rms_dim == 0u) return;
    if ((io & 16u) != 0u) { ya = cc_rnd4(ya); yb = cc_rnd4(yb); }
    float ss0 = fmaf(ya.x, ya.x, fmaf(ya.y, ya.y, fmaf(ya.z, ya.z, ya.w * ya.w)));
    float ss1 = fmaf(yb.x, yb.x, fmaf(yb.y, yb.y, fmaf(yb.z, yb.z, yb.w * yb.w)));
    float inv0, inv1;
    if (rms_dim == 4u) {
        inv0 = cc_rsqrt(fmaf(ss0, inv_dim, eps));
        inv1 = cc_rsqrt(fmaf(ss1, inv_dim, eps));
    } else {
        float ss = ss0 + ss1;
        if (rms_dim >= 16u) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
        if (rms_dim >= 32u) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
        if (rms_dim >= 64u) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 4);
        if (rms_dim >= 128u) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 8);
        inv0 = inv1 = cc_rsqrt(fmaf(ss, inv_dim, eps));
    }
    ya = make_float4(__fmul_rn(ya.x, inv0), __fmul_rn(ya.y, inv0), __fmul_rn(ya.z, inv0), __fmul_rn(ya.w, inv0));
    yb = make_float4(__fmul_rn(yb.x, inv1), __fmul_rn(yb.y, inv1), __fmul_rn(yb.z, inv1), __fmul_rn(yb.w, inv1));
    if ((io & 32u) != 0u) { ya = cc_rnd4(ya); yb = cc_rnd4(yb); }
    if (scale != 1.0f) {
        ya = make_float4(__fmul_rn(ya.x, scale), __fmul_rn(ya.y, scale), __fmul_rn(ya.z, scale), __fmul_rn(ya.w, scale));
        yb = make_float4(__fmul_rn(yb.x, scale), __fmul_rn(yb.y, scale), __fmul_rn(yb.z, scale), __fmul_rn(yb.w, scale));
    }
}
template <bool HAS_RMS> TESSERA_FN float4 cc_fin_cur(float4 sum, float4 cur, const float* __restrict__ res, u64 off, float eps, float scale, float inv_dim, u32 post, u32 rms_dim, u32 io) { if constexpr (HAS_RMS) if (post == 5u) return cc_silu_rms4(sum, eps, scale, inv_dim, rms_dim, io); return cc_post_cur(sum, cur, res, off, scale, post, io); }
TESSERA_FN u32 cc_wmin(u32 v) { for (int o = 16; o > 0; o >>= 1) { u32 x = __shfl_xor_sync(0xFFFFFFFFu, v, o); v = (x < v) ? x : v; } return v; }
TESSERA_FN u32 cc_wmax(u32 v) { for (int o = 16; o > 0; o >>= 1) { u32 x = __shfl_xor_sync(0xFFFFFFFFu, v, o); v = (x > v) ? x : v; } return v; }
TESSERA_FN bool cc_step_back(u32 i, u32 p, u32 hist_len, int* dst, u32& m, u32& have, u32& cand, u32& cpos, u32& fresh) {
    if (!have) { have = 1u; cand = i; cpos = p; return false; } if (p == cpos) { cand = i; return false; }
    dst[m] = int(cand); if (cpos == 0u || m == hist_len) { fresh = 1u; have = 0u; return true; } m++; cand = i; cpos = p; return false;
}
TESSERA_FN void cc_scan_back(const u32* __restrict__ slots, const u32* __restrict__ pos, u32 limit, u32 s, u32 hist_len, u32 init_have, u32 init_cand, u32 init_cpos, u32 init_m, u32 tid, int sm_st[CC_MAX_HIST + 1u], u32 sm_mask[CC_SPAN_WARPS], u32& sm_done, u32& sm_flag) {
    u32 warp = tid >> 5u, lane = tid & 31u, m = init_m, have = init_have, cand = init_cand, cpos = init_cpos, fresh = 0u;
    if (tid == 0u) { for (u32 l = 0u; l <= hist_len; l++) sm_st[l] = -1; sm_done = 0u; } prim::block_sync();
    for (u32 rem = limit; rem > 0u;) {
        u32 chunk = (rem >= CC_THREADS) ? CC_THREADS : rem, b_row = rem - chunk; rem = b_row;
        u32 mask = __ballot_sync(0xFFFFFFFFu, (tid < chunk) && (slots[b_row + tid] == s));
        if (lane == 0u) sm_mask[warp] = mask; prim::block_sync();
        if (tid == 0u) {
            u32 any = 0u; for (u32 w = 0u; w < CC_SPAN_WARPS; w++) any |= sm_mask[w];
            if (any != 0u) {
                for (int w = int(CC_SPAN_WARPS) - 1; w >= 0 && !fresh; w--) for (u32 wm = sm_mask[w]; wm != 0u;) { u32 bit = 31u - u32(__clz(wm)), i = b_row + (u32(w) << 5u) + bit; wm &= ~(1u << bit); if (cc_step_back(i, pos[i], hist_len, sm_st, m, have, cand, cpos, fresh)) break; }
                if (fresh) sm_done = 1u;
            }
        }
        prim::block_sync(); if (sm_done != 0u) break;
    }
    if (tid == 0u) { if (have) { sm_st[m] = int(cand); if (cpos == 0u || m == hist_len) fresh = 1u; } u32 touched = (have != 0u || m > init_m || fresh != 0u) ? 1u : 0u; if (touched && !fresh) for (u32 l = m + 1u; l <= hist_len; l++) sm_st[l] = -2 - int(hist_len + m - l); sm_flag = touched; }
    prim::block_sync();
}
TESSERA_FN void cc_resolve_row(const u32* __restrict__ slots, const u32* __restrict__ pos, u32 r, u32 hist_len, int lag[CC_MAX_HIST + 1u], u32& trow, u32& out_s) {
    u32 s = slots[r], m = 0u, have = 0u, cand = 0u, cpos = 0u, fresh = 0u; out_s = s; for (u32 l = 0u; l <= hist_len; l++) lag[l] = -1;
    for (u32 back = 0u; back <= r; back++) if (slots[r - back] == s && cc_step_back(r - back, pos[r - back], hist_len, lag, m, have, cand, cpos, fresh)) break;
    if (have) { lag[m] = int(cand); if (cpos == 0u || m == hist_len) fresh = 1u; }
    trow = (lag[0] >= 0) ? u32(lag[0]) : r; if (!fresh) for (u32 l = m + 1u; l <= hist_len; l++) lag[l] = -2 - int(hist_len + m - l);
}
TESSERA_FN void cc_state_body(const float* __restrict__ x, const u32* __restrict__ slots, const u32* __restrict__ pos, const float* st, float* keep, u32 rows, u32 seqs, u32 width, u32 hist_len, bool x_bf, u32 cb, u32 s, int sm_st[CC_MAX_HIST + 1u], u32 sm_mask[CC_SPAN_WARPS], u32& sm_done, u32& sm_have) {
    TESSERA_PDL_WAIT();
    if (s >= seqs) { TESSERA_PDL_GO(); return; } u32 tid = threadIdx.x, c = (cb * CC_THREADS + tid) << 2u; u64 base = (u64(s) * hist_len) * width + c; bool fast_ok = false;
    if (rows > hist_len && slots[rows - 1u] == s && pos[rows - 1u] >= hist_len) { u32 pl = pos[rows - 1u], idx = rows - 1u - tid; fast_ok = (tid > hist_len) || (slots[idx] == s && pos[idx] == pl - tid); }
    if (__syncthreads_and(fast_ok)) { TESSERA_PDL_GO(); if (c < width) for (u32 k = 0u; k < hist_len; k++) cc_st_f4(keep + base + u64(k) * width, cc_ld4(x, u64(rows - hist_len + k) * width + c, x_bf)); return; }
    bool hit = false;
    if ((reinterpret_cast<u64>(slots) & 15ull) == 0ull) { u32 vn = rows & ~3u; for (u32 i = tid << 2u; i < vn; i += CC_THREADS << 2u) { uint4 sv = *reinterpret_cast<const uint4*>(slots + i); if (sv.x == s || sv.y == s || sv.z == s || sv.w == s) hit = true; } if (vn + tid < rows && slots[vn + tid] == s) hit = true; }
    else for (u32 i = tid; i < rows; i += CC_THREADS) if (slots[i] == s) hit = true;
    if (!__syncthreads_or(hit)) { TESSERA_PDL_GO(); return; } cc_scan_back(slots, pos, rows, s, hist_len, 0u, 0u, 0u, 1u, tid, sm_st, sm_mask, sm_done, sm_have);
    TESSERA_PDL_GO();
    if (sm_have && c < width) for (u32 k = 0u; k < hist_len; k++) cc_st_f4(keep + base + u64(k) * width, cc_ld_hist(sm_st[hist_len - k], x, st, base, width, c, x_bf));
}
template <bool W_BF16, bool DYNAMIC, bool HAS_RMS>
TESSERA_FN void cc_span_body(const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ slots, const u32* __restrict__ pos, const float* __restrict__ res, const float* st, float* __restrict__ out, float* keep, float scale, u32 rows, u32 seqs, u32 width, u32 taps, u32 dil, u32 post, u32 phase, float eps, u32 cb, u32 rb) {
    bool early = ((post >> 24u) & 1u) != 0u; u32 io = (post >> 8u) & 0xffu, rms_dim = HAS_RMS ? ((post >> 16u) & 0xffu) : 0u; post &= 0xffu; bool x_bf = (io & 1u) != 0u, out_bf = (io & 4u) != 0u;
    __shared__ int sm_lag[CC_RTILE][CC_MAX_HIST + 1u]; __shared__ u32 sm_trow[CC_RTILE], sm_slot[CC_RTILE], sm_mask[CC_SPAN_WARPS], sm_flag;
    u32 hist_len = (taps - 1u) * dil; if (phase != 0u) { cc_state_body(x, slots, pos, st, keep, rows, seqs, width, hist_len, x_bf, cb, rb, sm_lag[0], sm_mask, sm_slot[0], sm_flag); return; }
    u32 r0 = rb * CC_RTILE; if (r0 >= rows) { TESSERA_PDL_WAIT(); TESSERA_PDL_GO(); return; } u32 rn = (rows - r0 < CC_RTILE) ? (rows - r0) : CC_RTILE, tid = threadIdx.x, c = (cb * CC_THREADS + tid) << 2u;
    CcTap4<W_BF16> t4{}; bool pre_w = (!DYNAMIC && early && taps == 4u && c < width);
    if constexpr (!DYNAMIC) if (pre_w) t4.load(w, u64(c));
    float inv_dim = HAS_RMS ? cc_inv_dim(rms_dim) : 0.0f;
    TESSERA_PDL_WAIT();
    u32 s0 = slots[r0], p0 = pos[r0];
    bool ok_tile = (s0 < seqs) && (0xFFFFFFFFu - p0 >= rn - 1u); if (ok_tile) for (u32 i = tid; i < rn; i += CC_THREADS) if (slots[r0 + i] != s0 || pos[r0 + i] != p0 + i) ok_tile = false;
    bool ok_prev = ok_tile && (r0 >= hist_len) && (p0 >= hist_len);
    if (ok_prev) { u32 br = r0 - hist_len, bp = p0 - hist_len; for (u32 i = tid; i < hist_len; i += CC_THREADS) if (slots[br + i] != s0 || pos[br + i] != bp + i) ok_prev = false; if (tid == 0u && br > 0u) ok_prev = ok_prev && (slots[br - 1u] == s0) && (pos[br - 1u] != bp); }
    bool contig = (__syncthreads_and(ok_prev) != 0), contig_tile = false;
    if (!contig) {
        contig_tile = (__syncthreads_and(ok_tile) != 0);
        if (contig_tile) {
            if (r0 == 0u) { if (tid == 0u) { sm_lag[0][0] = 0; for (u32 l = 1u; l <= hist_len; l++) sm_lag[0][l] = (p0 == 0u) ? -1 : (-2 - int(hist_len - l)); } prim::block_sync(); }
            else { cc_scan_back(slots, pos, r0, s0, hist_len, 1u, r0, p0, 0u, tid, sm_lag[0], sm_mask, sm_slot[0], sm_flag); if (sm_lag[0][0] != int(r0)) contig_tile = false; prim::block_sync(); }
        }
        if (!contig_tile) { for (u32 i = tid; i < rn; i += CC_THREADS) cc_resolve_row(slots, pos, r0 + i, hist_len, sm_lag[i], sm_trow[i], sm_slot[i]); prim::block_sync(); }
    }
    if (c >= width) { TESSERA_PDL_GO(); return; }
    if ((contig || contig_tile) && taps == 4u && dil == 1u) {
        u64 stb = (u64(s0) * 3ull) * width + c;
        float4 h0 = contig ? cc_ld4(x, u64(r0 - 3u) * width + c, x_bf) : cc_ld_hist(sm_lag[0][3], x, st, stb, width, c, x_bf), h1 = contig ? cc_ld4(x, u64(r0 - 2u) * width + c, x_bf) : cc_ld_hist(sm_lag[0][2], x, st, stb, width, c, x_bf), h2 = contig ? cc_ld4(x, u64(r0 - 1u) * width + c, x_bf) : cc_ld_hist(sm_lag[0][1], x, st, stb, width, c, x_bf);
        if constexpr (!DYNAMIC) {
            if (!pre_w) t4.load(w, u64(c)); u64 off = u64(r0) * width + c;
            if (x_bf && out_bf && (post == 4u || post == 5u)) {
                uint2 cpk = cc_ld_bf4_raw(x, off);
                if constexpr (HAS_RMS) if (post == 5u) { for (u32 rt = 0u; rt < rn; rt++) { u64 noff = off + width; uint2 npk = (rt + 1u < rn) ? cc_ld_bf4_raw(x, noff) : cpk; float4 cur = cc_unpack_bf4(cpk), y = cc_silu_rms4(t4.sum(h0, h1, h2, cur), eps, scale, inv_dim, rms_dim, io); if (rt + 1u == rn) TESSERA_PDL_GO(); cc_st_bf4(out, off, y); h0 = h1; h1 = h2; h2 = cur; cpk = npk; off = noff; } return; }
                bool mb = (io & 8u) != 0u; for (u32 rt = 0u; rt < rn; rt++) { u64 noff = off + width; uint2 npk = (rt + 1u < rn) ? cc_ld_bf4_raw(x, noff) : cpk; float4 cur = cc_unpack_bf4(cpk), sum = t4.sum(h0, h1, h2, cur), y = cc_silu4(mb ? cc_rnd4(sum) : sum); if (rt + 1u == rn) TESSERA_PDL_GO(); cc_st_bf4(out, off, y); h0 = h1; h1 = h2; h2 = cur; cpk = npk; off = noff; } return;
            }
            for (u32 rt = 0u; rt < rn; rt++, off += width) { float4 cur = cc_ld4(x, off, x_bf), y = cc_fin_cur<HAS_RMS>(t4.sum(h0, h1, h2, cur), cur, res, off, eps, scale, inv_dim, post, rms_dim, io); if (rt + 1u == rn) TESSERA_PDL_GO(); cc_st4(out, off, y, out_bf); h0 = h1; h1 = h2; h2 = cur; } return;
        }
        float4 w0, w1, w2, w3; for (u32 rt = 0u; rt < rn; rt++) { u64 off = u64(r0 + rt) * width + c; float4 cur = cc_ld4(x, off, x_bf); cc_ld_w4<W_BF16>(w, off, w0, w1, w2, w3); float4 y = cc_fin_cur<HAS_RMS>(cc_tap4(h0, h1, h2, cur, w0, w1, w2, w3), cur, res, off, eps, scale, inv_dim, post, rms_dim, io); if (rt + 1u == rn) TESSERA_PDL_GO(); cc_st4(out, off, y, out_bf); h0 = h1; h1 = h2; h2 = cur; } return;
    }
    if constexpr (!DYNAMIC) if ((contig || contig_tile) && taps == 4u) {
        if (!pre_w) t4.load(w, u64(c)); u64 stb = (u64(s0) * hist_len) * width + c;
        auto ld = [&](u32 rt, u32 l) { return (contig || rt >= l) ? cc_ld4(x, u64(r0 + rt - l) * width + c, x_bf) : cc_ld_hist(sm_lag[0][l - rt], x, st, stb, width, c, x_bf); };
        for (u32 rt = 0u; rt < rn; rt++) { u64 off = u64(r0 + rt) * width + c; float4 cur = cc_ld4(x, off, x_bf), y = cc_fin_cur<HAS_RMS>(t4.sum(ld(rt, 3u * dil), ld(rt, 2u * dil), ld(rt, dil), cur), cur, res, off, eps, scale, inv_dim, post, rms_dim, io); if (rt + 1u == rn) TESSERA_PDL_GO(); cc_st4(out, off, y, out_bf); }
        return;
    }
    for (u32 rt = 0u; rt < rn; rt++) {
        u32 r = r0 + rt, s = (contig || contig_tile) ? s0 : sm_slot[rt]; u64 off = u64(r) * width + c, stb = (u64(s) * hist_len) * width + c, wc = DYNAMIC ? (u64((contig || contig_tile) ? r : sm_trow[rt]) * width + c) : u64(c); float4 sum = cc_z4();
        for (u32 j = 0u; j < taps; j++) { u32 l = (taps - 1u - j) * dil; float4 xv = (contig || (contig_tile && rt >= l)) ? cc_ld4(x, u64(r - l) * width + c, x_bf) : (contig_tile ? cc_ld_hist(sm_lag[0][l - rt], x, st, stb, width, c, x_bf) : cc_ld_hist(sm_lag[rt][l], x, st, stb, width, c, x_bf, s < seqs)); sum = cc_fma4(xv, cc_ld_wt<W_BF16>(w, wc, taps, j), sum); }
        float4 y = (HAS_RMS && post == 5u) ? cc_silu_rms4(sum, eps, scale, inv_dim, rms_dim, io) : cc_post4(sum, x, res, off, scale, post, io);
        if (rt + 1u == rn) TESSERA_PDL_GO();
        cc_st4(out, off, y, out_bf);
    }
}
TESSERA_FN u32 cc_scan_rows(const u32* __restrict__ slots, const u32* __restrict__ pos, u32 rows, u32 s, u32 tid, u32 sm_r[CC_ROWS_MAX], u32 sm_p[CC_ROWS_MAX]) {
    bool h0 = (tid < rows) && (slots[tid] == s), h1 = (rows > 32u) && (tid + 32u < rows) && (slots[tid + 32u] == s);
    u32 m0 = __ballot_sync(0xFFFFFFFFu, h0), m1 = (rows > 32u) ? __ballot_sync(0xFFFFFFFFu, h1) : 0u; if ((m0 | m1) == 0u) return 0u;
    u32 p0 = h0 ? pos[tid] : 0u, p1 = h1 ? pos[tid + 32u] : 0u, c0 = __popc(m0), n = c0 + __popc(m1), lm = (1u << tid) - 1u;
    if (h0) { u32 i = __popc(m0 & lm); sm_r[i] = tid; sm_p[i] = p0; } if (h1) { u32 i = c0 + __popc(m1 & lm); sm_r[i] = tid + 32u; sm_p[i] = p1; }
    __syncwarp(); return n;
}
TESSERA_FN bool cc_row1_loc(const u32* __restrict__ slots, u32 seqs, u32 width, u32 cb_n, u32 tid, u32& s, u32& c) { u32 cb = (gridDim.x == cb_n) ? blockIdx.x : (blockIdx.x % cb_n); s = slots[0]; if (s >= seqs || (gridDim.x != cb_n && (blockIdx.x / cb_n) != s)) return false; c = (cb * CC_ROWS_THREADS + tid) << 2u; return c < width; }
TESSERA_FN void cc_commit_core(const float* __restrict__ x, const float* st, float* keep, u32 n_hit, u32 tid, u32 s, u32 c, u32 width, u32 hist_len, bool x_bf, const u32* sm_r, const u32* sm_p, int* sm_h) {
    if (tid == 0u) {
        for (u32 k = 0u; k < hist_len; k++) sm_h[k] = -1; u32 got = 0u, cand = sm_r[n_hit - 1u], cpos = sm_p[n_hit - 1u]; bool fresh = false;
        for (int i = int(n_hit) - 2; i >= 0; i--) { u32 p = sm_p[i]; if (p == cpos) cand = sm_r[i]; else { sm_h[hist_len - 1u - got++] = int(cand); if (cpos == 0u || got == hist_len) { fresh = true; break; } cand = sm_r[i]; cpos = p; } }
        if (!fresh) { sm_h[hist_len - 1u - got++] = int(cand); fresh = (cpos == 0u || got == hist_len); } if (!fresh) for (u32 k = 0u; k < hist_len - got; k++) sm_h[k] = -2 - int(k + got);
    }
    __syncwarp(); TESSERA_PDL_GO(); if (c >= width) return; u64 base = (u64(s) * hist_len) * width + c;
    if (hist_len == 3u) cc_st_st3(keep, base, width, cc_ld_hist(sm_h[0], x, st, base, width, c, x_bf), cc_ld_hist(sm_h[1], x, st, base, width, c, x_bf), cc_ld_hist(sm_h[2], x, st, base, width, c, x_bf));
    else for (u32 k = 0u; k < hist_len; k++) cc_st_f4(keep + base + u64(k) * width, cc_ld_hist(sm_h[k], x, st, base, width, c, x_bf));
}
TESSERA_FN void cc_commit_body(const float* __restrict__ x, const u32* __restrict__ slots, const u32* __restrict__ pos, const float* st, float* keep, u32 rows, u32 seqs, u32 width, u32 hist_len) {
    TESSERA_PDL_WAIT();
    bool x_bf = ((hist_len >> 8u) & 1u) != 0u; hist_len &= 0xffu; if (rows == 0u) { TESSERA_PDL_GO(); return; } u32 cb_n = (width + 127u) >> 7u, tid = threadIdx.x;
    if (rows == 1u) {
        u32 s, c; if (!cc_row1_loc(slots, seqs, width, cb_n, tid, s, c)) { TESSERA_PDL_GO(); return; } u32 p0 = pos[0]; u64 base = (u64(s) * hist_len) * width + c; float4 cur = cc_ld4(x, u64(c), x_bf);
        TESSERA_PDL_GO();
        if (hist_len == 3u) { cc_st_st3(keep, base, width, p0 ? cc_ld_f4(st + base + width) : cc_z4(), p0 ? cc_ld_f4(st + base + 2ull * width) : cc_z4(), cur); return; }
        for (u32 k = 0u; k + 1u < hist_len; k++) cc_st_f4(keep + base + u64(k) * width, p0 ? cc_ld_f4(st + base + u64(k + 1u) * width) : cc_z4()); cc_st_f4(keep + base + u64(hist_len - 1u) * width, cur); return;
    }
    u32 cb = blockIdx.x % cb_n, s = blockIdx.x / cb_n; if (s >= seqs) { TESSERA_PDL_GO(); return; } __shared__ u32 sm_r[CC_ROWS_MAX], sm_p[CC_ROWS_MAX]; __shared__ int sm_h[CC_MAX_HIST];
    u32 n_hit = cc_scan_rows(slots, pos, rows, s, tid, sm_r, sm_p); if (n_hit != 0u) cc_commit_core(x, st, keep, n_hit, tid, s, (cb * CC_ROWS_THREADS + tid) << 2u, width, hist_len, x_bf, sm_r, sm_p, sm_h); else TESSERA_PDL_GO();
}
template <bool W_BF16, bool DYNAMIC>
TESSERA_FN void cc_rows_body(const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ slots, const u32* __restrict__ pos, const float* __restrict__ res, const float* st, float* __restrict__ out, float* keep, float scale, u32 rows, u32 seqs, u32 width, u32 taps, u32 dil, u32 post, u32 mode) {
    bool early = ((post >> 24u) & 1u) != 0u; u32 io = (post >> 8u) & 0xffu; post &= 0xffu;
    if (rows == 0u) { TESSERA_PDL_WAIT(); TESSERA_PDL_GO(); return; } bool x_bf = (io & 1u) != 0u, out_bf = (io & 4u) != 0u; u32 cb_n = (width + 127u) >> 7u, tid = threadIdx.x, hist_len = (taps - 1u) * dil;
    u32 c_pre = ((blockIdx.x % cb_n) * CC_ROWS_THREADS + tid) << 2u; float4 w0, w1, w2, w3;
    bool pre_w = (!DYNAMIC && early && mode != 2u && taps == 4u && dil == 1u && c_pre < width);
    if constexpr (!DYNAMIC) if (pre_w) cc_ld_w4<W_BF16>(w, u64(c_pre), w0, w1, w2, w3);
    TESSERA_PDL_WAIT();
    if (rows == 1u && mode != 2u && taps == 4u && dil == 1u) {
        u32 s, c; if (!cc_row1_loc(slots, seqs, width, cb_n, tid, s, c)) { TESSERA_PDL_GO(); return; } u64 base = (u64(s) * 3ull) * width + c; float4 h0, h1, h2, cur = cc_ld4(x, u64(c), x_bf);
        if (!pre_w) cc_ld_w4<W_BF16>(w, u64(c), w0, w1, w2, w3); cc_ld_st3(st, base, width, pos[0] != 0u, h0, h1, h2);
        float4 y = cc_post_cur(cc_tap4(h0, h1, h2, cur, w0, w1, w2, w3), cur, res, u64(c), scale, post, io);
        TESSERA_PDL_GO(); cc_st4(out, u64(c), y, out_bf); if (mode == 0u) cc_st_st3(keep, base, width, h1, h2, cur); return;
    }
    bool c1 = (gridDim.x == cb_n && rows == 1u); u32 cb = c1 ? blockIdx.x : (blockIdx.x % cb_n), s = c1 ? slots[0] : (blockIdx.x / cb_n); if (s >= seqs) { TESSERA_PDL_GO(); return; }
    __shared__ u32 sm_r[CC_ROWS_MAX], sm_p[CC_ROWS_MAX]; __shared__ int sm_h[CC_MAX_HIST];
    u32 n_hit = cc_scan_rows(slots, pos, rows, s, tid, sm_r, sm_p); if (n_hit == 0u) { TESSERA_PDL_GO(); return; } u32 c = (cb * CC_ROWS_THREADS + tid) << 2u;
    if (mode == 2u) { cc_commit_core(x, st, keep, n_hit, tid, s, c, width, hist_len, x_bf, sm_r, sm_p, sm_h); return; }
    u64 base = (u64(s) * hist_len) * width + c;
    if (taps == 4u && dil == 1u) {
        bool fm = (!DYNAMIC && n_hit <= 32u) && __all_sync(0xFFFFFFFFu, (tid >= n_hit) || tid == 0u || (sm_p[tid] != 0u && sm_p[tid] != sm_p[tid - 1u])); if (c >= width) { TESSERA_PDL_GO(); return; }
        float4 h0, h1, h2; if constexpr (!DYNAMIC) if (!pre_w) cc_ld_w4<W_BF16>(w, u64(c), w0, w1, w2, w3); cc_ld_st3(st, base, width, sm_p[0] != 0u, h0, h1, h2);
        if constexpr (!DYNAMIC) if (fm) {
            if (x_bf && out_bf && post == 4u) { bool mb = (io & 8u) != 0u; u64 off = u64(sm_r[0]) * width + c; float4 cur = cc_ld_bf4(x, off); for (u32 i = 0u; i < n_hit; i++) { u64 noff = (i + 1u < n_hit) ? (u64(sm_r[i + 1u]) * width + c) : off; float4 nxt = (i + 1u < n_hit) ? cc_ld_bf4(x, noff) : cur, sum = cc_tap4(h0, h1, h2, cur, w0, w1, w2, w3), y = cc_silu4(mb ? cc_rnd4(sum) : sum); if (i + 1u == n_hit) TESSERA_PDL_GO(); cc_st_bf4(out, off, y); h0 = h1; h1 = h2; h2 = cur; cur = nxt; off = noff; } }
            else for (u32 i = 0u; i < n_hit; i++) { u64 off = u64(sm_r[i]) * width + c; float4 cur = cc_ld4(x, off, x_bf), y = cc_post_cur(cc_tap4(h0, h1, h2, cur, w0, w1, w2, w3), cur, res, off, scale, post, io); if (i + 1u == n_hit) TESSERA_PDL_GO(); cc_st4(out, off, y, out_bf); h0 = h1; h1 = h2; h2 = cur; }
            if (mode == 0u) cc_st_st3(keep, base, width, h0, h1, h2); return;
        }
        u32 prev = 0u; float4 last = cc_z4();
        for (u32 i = 0u; i < n_hit; i++) { u32 r = sm_r[i], p = sm_p[i]; if (i > 0u && p == 0u && prev != 0u) h0 = h1 = h2 = cc_z4(); u64 off = u64(r) * width + c; if (i == 0u || p != prev) { if constexpr (DYNAMIC) cc_ld_w4<W_BF16>(w, off, w0, w1, w2, w3); float4 cur = cc_ld4(x, off, x_bf); last = cc_tap4(h0, h1, h2, cur, w0, w1, w2, w3); h0 = h1; h1 = h2; h2 = cur; prev = p; float4 y = cc_post_cur(last, cur, res, off, scale, post, io); if (i + 1u == n_hit) TESSERA_PDL_GO(); cc_st4(out, off, y, out_bf); } else { float4 y = cc_post4(last, x, res, off, scale, post, io); if (i + 1u == n_hit) TESSERA_PDL_GO(); cc_st4(out, off, y, out_bf); } }
        if (mode == 0u) cc_st_st3(keep, base, width, h0, h1, h2); return;
    }
    u32 prev = 0u; float4 last = cc_z4();
    for (u32 i = 0u; i < n_hit; i++) {
        u32 r = sm_r[i], p = sm_p[i]; if (tid == 0u && (i == 0u || (p == 0u && prev != 0u))) for (u32 k = 0u; k < hist_len; k++) sm_h[k] = (p == 0u) ? -1 : (-2 - int(k)); __syncwarp(); u64 off = u64(r) * width + c;
        if (i == 0u || p != prev) { if (c < width) { u64 wc = DYNAMIC ? off : u64(c); float4 sum = cc_z4(); for (u32 j = 0u; j + 1u < taps; j++) sum = cc_fma4(cc_ld_hist(sm_h[j * dil], x, st, base, width, c, x_bf), cc_ld_wt<W_BF16>(w, wc, taps, j), sum); last = cc_fma4(cc_ld4(x, off, x_bf), cc_ld_wt<W_BF16>(w, wc, taps, taps - 1u), sum); } __syncwarp(); if (tid == 0u) { for (u32 k = 0u; k + 1u < hist_len; k++) sm_h[k] = sm_h[k + 1u]; sm_h[hist_len - 1u] = int(r); } prev = p; }
        if (i + 1u == n_hit) TESSERA_PDL_GO();
        if (c < width) cc_st4(out, off, cc_post4(last, x, res, off, scale, post, io), out_bf);
    }
    if (mode == 0u) { __syncwarp(); if (c < width) for (u32 k = 0u; k < hist_len; k++) cc_st_f4(keep + base + u64(k) * width, cc_ld_hist(sm_h[k], x, st, base, width, c, x_bf)); }
}
// Register-only 4-entry backward warp resolver for causal lag history.
TESSERA_FN bool cc_step4(u32 r, u32 p, u32& k0, u32& k1, u32& k2, u32& k3, u32& got, u32& cand, u32& cpos, bool& have, bool& fresh) {
    if (!have) { have = true; cand = r; cpos = p; return false; } if (p == cpos) { cand = r; return false; }
    if (got == 0u) k3 = cand; else if (got == 1u) k2 = cand; else if (got == 2u) k1 = cand; else k0 = cand;
    got++; if (cpos == 0u || got == 4u) { fresh = true; have = false; return true; } cand = r; cpos = p; return false;
}
TESSERA_FN void cc_scan4(const u32* slp, const u32* psp, u32 limit, u32 s, u32 lane, bool init_have, u32 init_cand, u32 init_cpos, u32& k0, u32& k1, u32& k2, u32& k3) {
    k0 = CC_KZ; k1 = CC_KZ; k2 = CC_KZ; k3 = CC_KZ; u32 got = 0u, cand = init_cand, cpos = init_cpos; bool have = init_have, fresh = false;
    for (u32 rem = limit; rem > 0u && !fresh;) {
        u32 chunk = (rem >= 32u) ? 32u : rem, b = rem - chunk; rem = b; u32 idx = b + lane;
        bool hs = (lane < chunk) && (slp[idx] == s); u32 sm = __ballot_sync(0xFFFFFFFFu, hs); if (sm == 0u) continue;
        u32 pl = hs ? psp[idx] : 0u;
        while (sm != 0u) { u32 bit = 31u - u32(__clz(sm)); sm &= ~(1u << bit); if (cc_step4(b + bit, __shfl_sync(0xFFFFFFFFu, pl, int(bit)), k0, k1, k2, k3, got, cand, cpos, have, fresh)) break; }
    }
    if (!fresh && have) { if (got == 0u) k3 = cand; else if (got == 1u) k2 = cand; else if (got == 2u) k1 = cand; else k0 = cand; got++; fresh = (cpos == 0u || got == 4u); }
    if (!fresh) { if (got == 1u) { k2 = CC_KS2; k1 = CC_KS1; k0 = CC_KS0; } else if (got == 2u) { k1 = CC_KS2; k0 = CC_KS1; } else if (got == 3u) k0 = CC_KS2; }
}
TESSERA_FN float4 cc_ld_tag4(u32 k, const float* x, const float* st, u64 stb, u32 width, u32 c, bool x_bf, bool on, bool oks = true) {
    if (!on || k == CC_KZ) return cc_z4();
    if (k == CC_KS0) return oks ? cc_ld_f4(st + stb) : cc_z4();
    if (k == CC_KS1) return oks ? cc_ld_f4(st + stb + width) : cc_z4();
    if (k == CC_KS2) return oks ? cc_ld_f4(st + stb + 2ull * width) : cc_z4();
    return cc_ld4(x, u64(k) * width + c, x_bf);
}
TESSERA_FN bool cc_step3(u32 r, u32 p, u32& k0, u32& k1, u32& k2, u32& got, u32& cand, u32& cpos, bool& have, bool& fresh) {
    if (!have) { have = true; cand = r; cpos = p; return false; } if (p == cpos) { cand = r; return false; }
    if (got == 0u) k2 = cand; else if (got == 1u) k1 = cand; else k0 = cand;
    got++; if (cpos == 0u || got == 3u) { fresh = true; have = false; return true; } cand = r; cpos = p; return false;
}
TESSERA_FN void cc_fin3(u32& k0, u32& k1, u32& k2, u32 got, u32 cand, u32 cpos, bool have, bool fresh) {
    if (!fresh && have) { if (got == 0u) k2 = cand; else if (got == 1u) k1 = cand; else k0 = cand; got++; fresh = (cpos == 0u || got == 3u); }
    if (!fresh) { if (got == 1u) { k0 = CC_KS1; k1 = CC_KS2; } else if (got == 2u) k0 = CC_KS2; }
}
TESSERA_FN bool cc_scan_exact(const u32* slp, const u32* psp, u32 rows, u32 s, u32 lane, u32& k0, u32& k1, u32& k2) {
    k0 = CC_KZ; k1 = CC_KZ; k2 = CC_KZ; u32 got = 0u, cand = 0u, cpos = 0u; bool have = false, fresh = false;
    for (u32 rem = rows; rem > 0u && !fresh;) {
        u32 chunk = (rem >= 32u) ? 32u : rem, b = rem - chunk; rem = b; u32 idx = b + lane;
        bool hs = (lane < chunk) && (slp[idx] == s); u32 sm = __ballot_sync(0xFFFFFFFFu, hs); if (sm == 0u) continue;
        u32 pl = hs ? psp[idx] : 0u;
        while (sm != 0u) { u32 bit = 31u - u32(__clz(sm)); sm &= ~(1u << bit); if (cc_step3(b + bit, __shfl_sync(0xFFFFFFFFu, pl, int(bit)), k0, k1, k2, got, cand, cpos, have, fresh)) break; }
    }
    if (!have && got == 0u) return false;
    cc_fin3(k0, k1, k2, got, cand, cpos, have, fresh); return true;
}
TESSERA_FN bool cc_scan_bucket(const u32* slp, const u32* psp, u32 rows, u32 seqs, u32 iy, u32 lane, u32 tgt, u32 skip, u32& os, u32& k0, u32& k1, u32& k2, u32& ns) {
    k0 = CC_KZ; k1 = CC_KZ; k2 = CC_KZ; os = tgt; ns = ~0u; u32 got = 0u, cand = 0u, cpos = 0u; bool have = false, fresh = false;
    for (u32 rem = rows; rem > 0u;) {
        u32 chunk = (rem >= 32u) ? 32u : rem, b = rem - chunk; rem = b; u32 idx = b + lane, sl = (lane < chunk) ? slp[idx] : ~0u;
        bool hy = (sl < seqs) && ((sl & (CC_TRI_MAX_Y - 1u)) == iy); u32 bm = __ballot_sync(0xFFFFFFFFu, hy); if (bm == 0u) continue;
        if (os == ~0u) os = __shfl_sync(0xFFFFFFFFu, sl, int(31u - u32(__clz(bm))));
        u32 om = __ballot_sync(0xFFFFFFFFu, hy && (sl != os));
        if (!fresh) {
            u32 sm = bm & ~om;
            if (sm != 0u) {
                u32 pl = ((sm >> lane) & 1u) ? psp[idx] : 0u;
                while (sm != 0u) { u32 bit = 31u - u32(__clz(sm)); sm &= ~(1u << bit); if (cc_step3(b + bit, __shfl_sync(0xFFFFFFFFu, pl, int(bit)), k0, k1, k2, got, cand, cpos, have, fresh)) break; }
            }
        }
        if (om != 0u) { bool io = hy && ((tgt == ~0u) ? (sl != os) : (sl > tgt && sl != skip)); u32 mo = cc_wmin(io ? sl : ~0u); if (mo < ns) ns = mo; }
    }
    if (os == ~0u || (!have && got == 0u)) return false;
    cc_fin3(k0, k1, k2, got, cand, cpos, have, fresh); return true;
}
TESSERA_FN float4 cc_ld_cm4(u32 k, const float* x, const float* st, u64 stb, u32 wd, u32 c, bool x_bf) {
    if (k == CC_KZ) return cc_z4();
    if (k == CC_KS1) return cc_ld_f4(st + stb + wd);
    if (k == CC_KS2) return cc_ld_f4(st + stb + 2ull * wd);
    return cc_ld4(x, u64(k) * wd + c, x_bf);
}
TESSERA_FN void cc_ld_tag8(u32 k, const float* x, const float* st, u64 stb, u32 width, u32 c, bool on, float4& a, float4& b) {
    if (!on || k == CC_KZ) { a = cc_z4(); b = cc_z4(); return; }
    if (k == CC_KS0) { a = cc_ld_f4(st + stb); b = cc_ld_f4(st + stb + 4u); return; }
    if (k == CC_KS1) { a = cc_ld_f4(st + stb + width); b = cc_ld_f4(st + stb + width + 4u); return; }
    if (k == CC_KS2) { a = cc_ld_f4(st + stb + 2ull * width); b = cc_ld_f4(st + stb + 2ull * width + 4u); return; }
    prim::unpack_bf16x8(cc_ld_bf8(x, u64(k) * width + c), a, b);
}
TESSERA_FN void cc_wr_st4(const float* x, float* st, u32 s, u32 c, u32 wd, bool x_bf, u32 k0, u32 k1, u32 k2) {
    if (c >= wd) return; u64 base = (u64(s) * 3ull) * wd + c;
    float4 a0 = cc_ld_cm4(k0, x, st, base, wd, c, x_bf), a1 = cc_ld_cm4(k1, x, st, base, wd, c, x_bf), a2 = cc_ld_cm4(k2, x, st, base, wd, c, x_bf);
    cc_st_st3_cs(st, base, wd, a0, a1, a2);
}
template <bool W_BF16>
TESSERA_FN void cc_tri_tile(const float* __restrict__ x, float* __restrict__ out, const CcTap4<W_BF16>& t4, float4 h0, float4 h1, float4 h2, float eps, float scale, float inv_dim, u32 width, u32 rms_dim, u32 io, u32 r0, u32 rn, u32 c, bool on) {
    bool x_bf = (io & 1u) != 0u, out_bf = (io & 4u) != 0u; u64 off = u64(r0) * width + c;
    if (x_bf && out_bf) {
        uint2 cpk = on ? cc_ld_bf4_raw(x, off) : make_uint2(0u, 0u);
        for (u32 rt = 0u; rt < rn; rt++) {
            u64 noff = off + width; uint2 npk = (rt + 1u < rn && on) ? cc_ld_bf4_raw(x, noff) : cpk;
            float4 cur = on ? cc_unpack_bf4(cpk) : cc_z4(), y = cc_silu_rms4(t4.sum(h0, h1, h2, cur), eps, scale, inv_dim, rms_dim, io);
            if (rt + 1u == rn) TESSERA_PDL_GO(); if (on) cc_st_bf4(out, off, y);
            h0 = h1; h1 = h2; h2 = cur; cpk = npk; off = noff;
        }
        return;
    }
    for (u32 rt = 0u; rt < rn; rt++, off += width) {
        float4 cur = on ? cc_ld4(x, off, x_bf) : cc_z4(), y = cc_silu_rms4(t4.sum(h0, h1, h2, cur), eps, scale, inv_dim, rms_dim, io);
        if (rt + 1u == rn) TESSERA_PDL_GO(); if (on) cc_st4(out, off, y, out_bf);
        h0 = h1; h1 = h2; h2 = cur;
    }
}
TESSERA_FN bool cc_peek_ok(const u32* slp, const u32* psp, u32 r0, u32 rn, u32 seqs, u32 lane, u32& s0, u32& p0, bool& ok_prev) {
    s0 = slp[r0]; p0 = psp[r0]; ok_prev = false;
    bool ok = (s0 < seqs) && (0xFFFFFFFFu - p0 >= rn - 1u);
    if (ok) ok = (__all_sync(0xFFFFFFFFu, (lane >= rn) || (slp[r0 + lane] == s0 && psp[r0 + lane] == p0 + lane)) != 0);
    if (!ok) return false;
    bool op = (r0 >= 3u) && (p0 >= 3u);
    if (op) {
        bool pl = (lane >= 3u) || (slp[r0 - 3u + lane] == s0 && psp[r0 - 3u + lane] == p0 - 3u + lane);
        if (lane == 3u && r0 > 3u) pl = (slp[r0 - 4u] == s0 && psp[r0 - 4u] != p0 - 3u);
        op = (__all_sync(0xFFFFFFFFu, pl) != 0);
    }
    ok_prev = op; return true;
}
// Row-tiled multi-sequence tri-walk peek kernel with zero shared memory.
template <bool W_BF16>
TESSERA_FN void cc_tri_walk_peek(const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ slp, const u32* __restrict__ psp, const float* st, float* __restrict__ out, float eps, float scale, u32 rows, u32 seqs, u32 width, u32 rms_dim, u32 io, bool early, u32 lb) {
    u32 r0 = blockIdx.y * CC_PEEK_RT;
    if (r0 >= rows) { TESSERA_PDL_WAIT(); TESSERA_PDL_GO(); return; }
    u32 rn = (rows - r0 < CC_PEEK_RT) ? (rows - r0) : CC_PEEK_RT, lane = threadIdx.x, c = (lb * CC_ROWS_THREADS + lane) << 2u;
    bool on = (c < width), x_bf = (io & 1u) != 0u, out_bf = (io & 4u) != 0u;
    CcTap4<W_BF16> t4{}; if (early && on) t4.load(w, u64(c));
    TESSERA_PDL_WAIT();
    if (!early && on) t4.load(w, u64(c));
    float inv_dim = cc_inv_dim(rms_dim);
    u32 s0 = 0u, p0 = 0u; bool ok_prev = false;
    if (cc_peek_ok(slp, psp, r0, rn, seqs, lane, s0, p0, ok_prev)) {
        float4 h0, h1, h2; bool run_fast = ok_prev;
        if (ok_prev) {
            h0 = on ? cc_ld4(x, u64(r0 - 3u) * width + c, x_bf) : cc_z4();
            h1 = on ? cc_ld4(x, u64(r0 - 2u) * width + c, x_bf) : cc_z4();
            h2 = on ? cc_ld4(x, u64(r0 - 1u) * width + c, x_bf) : cc_z4();
        } else {
            u32 k0, k1, k2, k3; cc_scan4(slp, psp, r0, s0, lane, true, r0, p0, k0, k1, k2, k3);
            if (k3 == r0) { run_fast = true; u64 stb = (u64(s0) * 3ull) * width + c; h0 = cc_ld_tag4(k0, x, st, stb, width, c, x_bf, on); h1 = cc_ld_tag4(k1, x, st, stb, width, c, x_bf, on); h2 = cc_ld_tag4(k2, x, st, stb, width, c, x_bf, on); }
        }
        if (run_fast) { cc_tri_tile<W_BF16>(x, out, t4, h0, h1, h2, eps, scale, inv_dim, width, rms_dim, io, r0, rn, c, on); return; }
    }
    u32 prev_s = ~0u, prev_p = 0u; float4 ph0 = cc_z4(), ph1 = cc_z4(), ph2 = cc_z4(), py = cc_z4();
    for (u32 rt = 0u; rt < rn; rt++) {
        u32 r = r0 + rt, s = slp[r]; if (s >= seqs) { if (rt + 1u == rn) TESSERA_PDL_GO(); continue; }
        u32 p = psp[r]; u64 off = u64(r) * width + c;
        if (s == prev_s && p == prev_p) { if (rt + 1u == rn) TESSERA_PDL_GO(); if (on) cc_st4(out, off, py, out_bf); continue; }
        if (s == prev_s && p != 0u) {
            float4 cur = on ? cc_ld4(x, off, x_bf) : cc_z4();
            py = cc_silu_rms4(t4.sum(ph0, ph1, ph2, cur), eps, scale, inv_dim, rms_dim, io);
            if (rt + 1u == rn) TESSERA_PDL_GO(); if (on) cc_st4(out, off, py, out_bf);
            ph0 = ph1; ph1 = ph2; ph2 = cur; prev_p = p; continue;
        }
        u32 k0, k1, k2, k3; cc_scan4(slp, psp, r, s, lane, true, r, p, k0, k1, k2, k3);
        u64 stb = (u64(s) * 3ull) * width + c;
        float4 h0 = cc_ld_tag4(k0, x, st, stb, width, c, x_bf, on), h1 = cc_ld_tag4(k1, x, st, stb, width, c, x_bf, on), h2 = cc_ld_tag4(k2, x, st, stb, width, c, x_bf, on), cur = cc_ld_tag4(k3, x, st, stb, width, c, x_bf, on);
        py = cc_silu_rms4(t4.sum(h0, h1, h2, cur), eps, scale, inv_dim, rms_dim, io);
        if (rt + 1u == rn) TESSERA_PDL_GO(); if (on) cc_st4(out, off, py, out_bf);
        ph0 = h1; ph1 = h2; ph2 = cur; prev_s = s; prev_p = p;
    }
}
// 8-channel BF16 tri-walk peek kernel with sliding ragged fallback.
TESSERA_FN void cc_tri_peek_v8(const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ slp, const u32* __restrict__ psp, const float* st, float* __restrict__ out, float eps, float scale, u32 rows, u32 seqs, u32 width, u32 rms_dim, u32 io, bool early, u32 lb) {
    u32 r0 = blockIdx.y * CC_PEEK_RT;
    if (r0 >= rows) { TESSERA_PDL_WAIT(); TESSERA_PDL_GO(); return; }
    u32 rn = (rows - r0 < CC_PEEK_RT) ? (rows - r0) : CC_PEEK_RT, lane = threadIdx.x, c = (lb * CC_ROWS_THREADS + lane) << 3u;
    bool on = (c < width);
    CcTap8 t8{}; if (early && on) t8.load(w, u64(c));
    TESSERA_PDL_WAIT();
    if (!early && on) t8.load(w, u64(c));
    float inv_dim = cc_inv_dim(rms_dim);
    u32 s0 = 0u, p0 = 0u; bool ok_prev = false;
    if (cc_peek_ok(slp, psp, r0, rn, seqs, lane, s0, p0, ok_prev)) {
        float4 h0a = cc_z4(), h0b = cc_z4(), h1a = cc_z4(), h1b = cc_z4(), h2a = cc_z4(), h2b = cc_z4();
        bool run_fast = ok_prev;
        if (ok_prev) {
            if (on) { prim::unpack_bf16x8(cc_ld_bf8(x, u64(r0 - 3u) * width + c), h0a, h0b); prim::unpack_bf16x8(cc_ld_bf8(x, u64(r0 - 2u) * width + c), h1a, h1b); prim::unpack_bf16x8(cc_ld_bf8(x, u64(r0 - 1u) * width + c), h2a, h2b); }
        } else {
            u32 k0, k1, k2, k3; cc_scan4(slp, psp, r0, s0, lane, true, r0, p0, k0, k1, k2, k3);
            if (k3 == r0) { run_fast = true; u64 stb = (u64(s0) * 3ull) * width + c; cc_ld_tag8(k0, x, st, stb, width, c, on, h0a, h0b); cc_ld_tag8(k1, x, st, stb, width, c, on, h1a, h1b); cc_ld_tag8(k2, x, st, stb, width, c, on, h2a, h2b); }
        }
        if (run_fast) {
            u64 off = u64(r0) * width + c; uint4 cpk = on ? cc_ld_bf8(x, off) : make_uint4(0u, 0u, 0u, 0u);
            for (u32 rt = 0u; rt < rn; rt++) {
                u64 noff = off + width; uint4 npk = (rt + 1u < rn && on) ? cc_ld_bf8(x, noff) : cpk;
                float4 ca = cc_z4(), cb = cc_z4(), ya, yb;
                if (on) prim::unpack_bf16x8(cpk, ca, cb);
                cc_rms8(on ? t8.sum_a(h0a, h1a, h2a, ca) : cc_z4(), on ? t8.sum_b(h0b, h1b, h2b, cb) : cc_z4(), eps, scale, inv_dim, rms_dim, io, ya, yb);
                if (rt + 1u == rn) TESSERA_PDL_GO();
                if (on) cc_st_bf8(out, off, prim::pack_bf16x8(ya, yb));
                h0a = h1a; h0b = h1b; h1a = h2a; h1b = h2b; h2a = ca; h2b = cb; cpk = npk; off = noff;
            }
            return;
        }
    }
    u32 prev_s = ~0u, prev_p = 0u; float4 ph0a = cc_z4(), ph0b = cc_z4(), ph1a = cc_z4(), ph1b = cc_z4(), ph2a = cc_z4(), ph2b = cc_z4(); uint4 pypk = make_uint4(0u, 0u, 0u, 0u);
    for (u32 rt = 0u; rt < rn; rt++) {
        u32 r = r0 + rt, s = slp[r]; if (s >= seqs) { if (rt + 1u == rn) TESSERA_PDL_GO(); continue; }
        u32 p = psp[r]; u64 off = u64(r) * width + c;
        if (s == prev_s && p == prev_p) { if (rt + 1u == rn) TESSERA_PDL_GO(); if (on) cc_st_bf8(out, off, pypk); continue; }
        if (s == prev_s && p != 0u) {
            float4 ca = cc_z4(), cb = cc_z4(), ya, yb; if (on) prim::unpack_bf16x8(cc_ld_bf8(x, off), ca, cb);
            cc_rms8(on ? t8.sum_a(ph0a, ph1a, ph2a, ca) : cc_z4(), on ? t8.sum_b(ph0b, ph1b, ph2b, cb) : cc_z4(), eps, scale, inv_dim, rms_dim, io, ya, yb);
            pypk = prim::pack_bf16x8(ya, yb);
            if (rt + 1u == rn) TESSERA_PDL_GO(); if (on) cc_st_bf8(out, off, pypk);
            ph0a = ph1a; ph0b = ph1b; ph1a = ph2a; ph1b = ph2b; ph2a = ca; ph2b = cb; prev_p = p; continue;
        }
        u32 k0, k1, k2, k3; cc_scan4(slp, psp, r, s, lane, true, r, p, k0, k1, k2, k3);
        u64 stb = (u64(s) * 3ull) * width + c;
        float4 h0a, h0b, h1a, h1b, h2a, h2b, ca, cb, ya, yb;
        cc_ld_tag8(k0, x, st, stb, width, c, on, h0a, h0b); cc_ld_tag8(k1, x, st, stb, width, c, on, h1a, h1b);
        cc_ld_tag8(k2, x, st, stb, width, c, on, h2a, h2b); cc_ld_tag8(k3, x, st, stb, width, c, on, ca, cb);
        cc_rms8(on ? t8.sum_a(h0a, h1a, h2a, ca) : cc_z4(), on ? t8.sum_b(h0b, h1b, h2b, cb) : cc_z4(), eps, scale, inv_dim, rms_dim, io, ya, yb);
        pypk = prim::pack_bf16x8(ya, yb);
        if (rt + 1u == rn) TESSERA_PDL_GO(); if (on) cc_st_bf8(out, off, pypk);
        ph0a = h1a; ph0b = h1b; ph1a = h2a; ph1b = h2b; ph2a = ca; ph2b = cb; prev_s = s; prev_p = p;
    }
}
// Single-slot monotonic row detector for tri-walk store split.
TESSERA_FN u32 cc_tri_dense(const u32* slots, const u32* pos, u32 rows, u32 seqs, u32& s0) {
    if (!rows || gridDim.y < 2u) return 0u; s0 = slots[0]; if (s0 >= seqs || slots[rows - 1u] != s0) return 0u;
    u64 st = pos[0], la = pos[rows - 1u]; if (la < st || la - st >= rows) return 0u; u32 cnt = u32(la - st + 1u); if (cnt < 6u) return 0u;
    for (u64 b = 0ull; b < rows; b += CC_ROWS_THREADS) { u64 r = b + threadIdx.x, p = (r < cnt) ? (st + r) : la; if (__ballot_sync(0xFFFFFFFFu, (r < rows) && (slots[r] != s0 || pos[r] != p))) return 0u; } return cnt;
}
// Pipelined per-slot tri-walk store kernel with split PDL.
template <bool W_BF16>
TESSERA_FN void cc_tri_walk_store(const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ slots, const u32* __restrict__ pos, float* st, float* __restrict__ out, float eps, float scale, u32 rows, u32 seqs, u32 width, u32 rms_dim, u32 io, bool early, u32 lb) {
    if (rows == 0u) { TESSERA_PDL_WAIT(); TESSERA_PDL_GO(); return; }
    bool x_bf = (io & 1u) != 0u, out_bf = (io & 4u) != 0u; u32 lane = threadIdx.x, c = (lb * CC_ROWS_THREADS + lane) << 2u; bool on = (c < width);
    CcTap4<W_BF16> t4{}; if (early && on) t4.load(w, u64(c));
    TESSERA_PDL_WAIT();
    float inv_dim = cc_inv_dim(rms_dim);
    u32 s0 = 0u, cnt = cc_tri_dense(slots, pos, rows, seqs, s0);
    if (cnt != 0u) {
        u32 ay = min(gridDim.y, cnt / 3u); if (blockIdx.y >= ay) { TESSERA_PDL_GO(); return; }
        if (!early && on) t4.load(w, u64(c));
        u64 base = (u64(s0) * 3ull) * width + c, first = u64(cnt) * blockIdx.y / ay, end = u64(cnt) * (blockIdx.y + 1u) / ay; u32 p0 = pos[0];
        auto h_ld = [&](u32 j) { return !on ? cc_z4() : (first ? cc_ld4(x, (first - 3ull + j) * width + c, x_bf) : (p0 ? cc_ld_f4(st + base + u64(j) * width) : cc_z4())); };
        float4 h0 = h_ld(0u), h1 = h_ld(1u), h2 = h_ld(2u), y = cc_z4(); u64 off = first * width + c;
        uint2 cpk = (on && x_bf && first < end) ? cc_ld_bf4_raw(x, off) : make_uint2(0u, 0u);
        for (u64 r = first; r < end; r++) {
            u64 noff = off + width; uint2 npk = (r + 1ull < end && on && x_bf) ? cc_ld_bf4_raw(x, noff) : cpk;
            float4 cur = on ? (x_bf ? cc_unpack_bf4(cpk) : cc_ld4(x, off, false)) : cc_z4();
            y = cc_silu_rms4(t4.sum(h0, h1, h2, cur), eps, scale, inv_dim, rms_dim, io);
            if (r + 1ull == end && first != 0ull && end != cnt) TESSERA_PDL_GO();
            if (on) cc_st4(out, off, y, out_bf);
            h0 = h1; h1 = h2; h2 = cur; cpk = npk; off = noff;
        }
        if (end == cnt && on) for (u64 r = end; r < rows; r++) cc_st4(out, r * width + c, y, out_bf);
        if (first == 0ull || end == cnt) TESSERA_PDL_GO();
        if (first == 0ull && on) cc_st_st3_cs(st, base, width, cc_ld4(x, u64(cnt - 3u) * width + c, x_bf), cc_ld4(x, u64(cnt - 2u) * width + c, x_bf), cc_ld4(x, u64(cnt - 1u) * width + c, x_bf));
        return;
    }
    u32 s = blockIdx.y; if (s >= seqs) { TESSERA_PDL_GO(); return; } u64 base = (u64(s) * 3ull) * width + c;
    float4 h0 = cc_z4(), h1 = cc_z4(), h2 = cc_z4(), y = cc_z4(); u32 prev = 0u; bool seen = false;
    for (u64 b = 0ull; b < rows; b += CC_ROWS_THREADS) {
        u64 idx = b + lane; bool hit = (idx < rows) && (slots[idx] == s); u32 mask = __ballot_sync(0xFFFFFFFFu, hit); if (mask == 0u) continue;
        u32 pl = hit ? pos[idx] : 0u, ol = u32(__ffs(mask) - 1); mask &= mask - 1u; u64 r = b + u64(ol), off = r * width + c; u32 p = __shfl_sync(0xFFFFFFFFu, pl, int(ol));
        if (!seen && on) { if (!early) t4.load(w, u64(c)); cc_ld_st3(st, base, width, p != 0u, h0, h1, h2); }
        uint2 cpk = (on && x_bf) ? cc_ld_bf4_raw(x, off) : make_uint2(0u, 0u);
        for (;;) {
            u32 nol = 0u, np = 0u; u64 noff = off; uint2 npk = cpk; bool has_nxt = (mask != 0u);
            if (has_nxt) { nol = u32(__ffs(mask) - 1); mask &= mask - 1u; noff = (b + u64(nol)) * width + c; np = __shfl_sync(0xFFFFFFFFu, pl, int(nol)); if (on && x_bf) npk = cc_ld_bf4_raw(x, noff); }
            if (seen && p == prev) { if (on) cc_st4(out, off, y, out_bf); }
            else { if (p == 0u) h0 = h1 = h2 = cc_z4(); float4 cur = on ? (x_bf ? cc_unpack_bf4(cpk) : cc_ld4(x, off, false)) : cc_z4(); y = cc_silu_rms4(t4.sum(h0, h1, h2, cur), eps, scale, inv_dim, rms_dim, io); if (on) cc_st4(out, off, y, out_bf); h0 = h1; h1 = h2; h2 = cur; prev = p; seen = true; }
            if (!has_nxt) break;
            off = noff; p = np; cpk = npk;
        }
    }
    TESSERA_PDL_GO();
    if (seen && on) cc_st_st3_cs(st, base, width, h0, h1, h2);
}
// Compact-bucket backward commit kernel with split PDL.
TESSERA_FN void cc_tri_commit(const float* __restrict__ x, const u32* __restrict__ slots, const u32* __restrict__ pos, float* st, u32 rows, u32 seqs, u32 width, u32 io, u32 lb, u32 iy) {
    TESSERA_PDL_WAIT();
    if (iy >= seqs || rows == 0u) { TESSERA_PDL_GO(); return; }
    bool x_bf = (io & 1u) != 0u, exact = (seqs <= CC_TRI_MAX_Y);
    u32 lane = threadIdx.x, c = (lb * CC_ROWS_THREADS + lane) << 2u, tgt = exact ? iy : ~0u, fs = ~0u;
    for (u32 pass = 0u;; pass++) {
        u32 os = tgt, ns = ~0u, k0 = CC_KZ, k1 = CC_KZ, k2 = CC_KZ, got = 0u, cand = 0u, cpos = 0u; bool have = false, fresh = false;
        for (u32 rem = rows; rem > 0u;) {
            u32 chunk = (rem >= 32u) ? 32u : rem, b = rem - chunk; rem = b; u32 idx = b + lane, sl = (lane < chunk) ? __ldg(slots + idx) : ~0u;
            bool hy = exact ? (sl == iy) : ((sl < seqs) && ((sl & (CC_TRI_MAX_Y - 1u)) == iy));
            u32 bm = __ballot_sync(0xFFFFFFFFu, hy); if (bm == 0u) continue;
            if (os == ~0u) os = __shfl_sync(0xFFFFFFFFu, sl, int(31u - u32(__clz(bm))));
            u32 om = exact ? 0u : __ballot_sync(0xFFFFFFFFu, hy && (sl != os));
            if (!fresh) {
                u32 sm = bm & ~om;
                if (sm != 0u) {
                    u32 pl = ((sm >> lane) & 1u) ? __ldg(pos + idx) : 0u;
                    while (sm != 0u) { u32 bit = 31u - u32(__clz(sm)); sm &= ~(1u << bit); if (cc_step3(b + bit, __shfl_sync(0xFFFFFFFFu, pl, int(bit)), k0, k1, k2, got, cand, cpos, have, fresh)) break; }
                }
            }
            if (exact) { if (fresh) break; }
            else if (om != 0u) { bool io2 = hy && ((tgt == ~0u) ? (sl != os) : (sl > tgt && sl != fs)); u32 mo = cc_wmin(io2 ? sl : ~0u); if (mo < ns) ns = mo; }
        }
        if (os == ~0u || (!have && got == 0u)) { TESSERA_PDL_GO(); return; }
        cc_fin3(k0, k1, k2, got, cand, cpos, have, fresh);
        if (pass == 0u) fs = os;
        if (ns >= seqs) TESSERA_PDL_GO();
        cc_wr_st4(x, st, os, c, width, x_bf, k0, k1, k2);
        if (ns >= seqs) return;
        tgt = ns;
    }
}
// Pipelined tri-span prefill kernel with fast O(1)/uint4 state phase.
template <bool W_BF16>
TESSERA_FN void cc_tri_span_body(const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ slp, const u32* __restrict__ psp, float* st, float* __restrict__ out, float eps, float scale, u32 rows, u32 seqs, u32 width, u32 rms_dim, u32 io, bool early, u32 ph, u32 lb, u32 rb) {
    bool x_bf = (io & 1u) != 0u, out_bf = (io & 4u) != 0u; u32 tid = threadIdx.x, lane = tid & 31u, c = (lb * CC_THREADS + tid) << 2u; bool on = (c < width);
    if (ph != 0u) {
        TESSERA_PDL_WAIT();
        if (rb >= seqs || rows == 0u) { TESSERA_PDL_GO(); return; }
        auto tail_ok = [&](u32 s) {
            bool ok = false;
            if (rows > 3u && slp[rows - 1u] == s && psp[rows - 1u] >= 3u) { u32 pl = psp[rows - 1u], idx = rows - 1u - tid; ok = (tid > 3u) || (slp[idx] == s && psp[idx] == pl - tid); }
            if (!__syncthreads_and(ok)) return false;
            TESSERA_PDL_GO();
            if (on) cc_st_st3_cs(st, (u64(s) * 3ull) * width + c, width, cc_ld4(x, u64(rows - 3u) * width + c, x_bf), cc_ld4(x, u64(rows - 2u) * width + c, x_bf), cc_ld4(x, u64(rows - 1u) * width + c, x_bf));
            return true;
        };
        bool exact = (seqs <= CC_TRI_MAX_Y);
        if (exact && tail_ok(rb)) return;
        u32 b_min = ~0u, b_max = 0u;
        auto upd = [&](u32 v) { if (exact ? (v == rb) : (v < seqs && (v & (CC_TRI_MAX_Y - 1u)) == rb)) { if (v < b_min) b_min = v; if (v > b_max) b_max = v; } };
        if ((reinterpret_cast<u64>(slp) & 15ull) == 0ull) {
            u32 vn = rows & ~3u;
            for (u32 i = tid << 2u; i < vn; i += CC_THREADS << 2u) { uint4 sv = *reinterpret_cast<const uint4*>(slp + i); upd(sv.x); upd(sv.y); upd(sv.z); upd(sv.w); }
            if (vn + tid < rows) upd(slp[vn + tid]);
        } else {
            for (u32 i = tid; i < rows; i += CC_THREADS) upd(slp[i]);
        }
        if (!__syncthreads_or(b_min != ~0u)) { TESSERA_PDL_GO(); return; }
        __shared__ u32 sm[6];
        u32 gmin = rb, gmax = rb;
        if (!exact) {
            b_min = cc_wmin(b_min); b_max = cc_wmax(b_max);
            if (tid == 0u) { sm[0] = ~0u; sm[1] = 0u; }
            prim::block_sync();
            if (lane == 0u && b_min != ~0u) { atomicMin(&sm[0], b_min); atomicMax(&sm[1], b_max); }
            prim::block_sync();
            gmin = sm[0]; gmax = sm[1];
            prim::block_sync();
        }
        if (gmin == gmax) {
            if (!exact && tail_ok(gmin)) return;
            if (tid < 32u) { u32 k0, k1, k2; bool ok = cc_scan_exact(slp, psp, rows, gmin, lane, k0, k1, k2); if (tid == 0u) { sm[0] = ok ? 1u : 0u; sm[2] = k0; sm[3] = k1; sm[4] = k2; } }
            prim::block_sync(); TESSERA_PDL_GO();
            if (sm[0] != 0u) cc_wr_st4(x, st, gmin, c, width, x_bf, sm[2], sm[3], sm[4]);
            return;
        }
        u32 tgt = ~0u, fs = ~0u;
        for (u32 pass = 0u;; pass++) {
            if (tid < 32u) { u32 os, k0, k1, k2, ns; bool ok = cc_scan_bucket(slp, psp, rows, seqs, rb, lane, tgt, fs, os, k0, k1, k2, ns); if (tid == 0u) { sm[0] = ok ? 1u : 0u; sm[1] = os; sm[2] = k0; sm[3] = k1; sm[4] = k2; sm[5] = ns; } }
            prim::block_sync(); if (sm[0] == 0u) { TESSERA_PDL_GO(); return; }
            if (pass == 0u) fs = sm[1]; if (sm[5] >= seqs) TESSERA_PDL_GO();
            cc_wr_st4(x, st, sm[1], c, width, x_bf, sm[2], sm[3], sm[4]);
            if (sm[5] >= seqs) return; tgt = sm[5]; prim::block_sync();
        }
    }
    u32 r0 = rb * CC_TRI_RT; if (r0 >= rows) { TESSERA_PDL_WAIT(); TESSERA_PDL_GO(); return; }
    u32 rn = (rows - r0 < CC_TRI_RT) ? (rows - r0) : CC_TRI_RT;
    CcTap4<W_BF16> t4{}; if (early && on) t4.load(w, u64(c));
    TESSERA_PDL_WAIT();
    if (!early && on) t4.load(w, u64(c));
    float inv_dim = cc_inv_dim(rms_dim);
    u32 s0 = slp[r0], p0 = psp[r0];
    bool ok_tile = (s0 < seqs) && (0xFFFFFFFFu - p0 >= rn - 1u);
    if (ok_tile) for (u32 i = tid; i < rn; i += CC_THREADS) if (slp[r0 + i] != s0 || psp[r0 + i] != p0 + i) ok_tile = false;
    bool ok_prev = ok_tile && (r0 >= 3u) && (p0 >= 3u);
    if (ok_prev) {
        if (tid < 3u && (slp[r0 - 3u + tid] != s0 || psp[r0 - 3u + tid] != p0 - 3u + tid)) ok_prev = false;
        if (tid == 3u && r0 > 3u && (slp[r0 - 4u] != s0 || psp[r0 - 4u] == p0 - 3u)) ok_prev = false;
    }
    bool contig = (__syncthreads_and(ok_prev) != 0), contig_tile = false;
    __shared__ u32 sm_k[4];
    if (!contig) {
        contig_tile = (__syncthreads_and(ok_tile) != 0);
        if (contig_tile) {
            if (tid < 32u) { u32 k0, k1, k2, k3; cc_scan4(slp, psp, r0, s0, lane, true, r0, p0, k0, k1, k2, k3); if (tid == 0u) { sm_k[0] = k0; sm_k[1] = k1; sm_k[2] = k2; sm_k[3] = k3; } }
            prim::block_sync(); if (sm_k[3] != r0) contig_tile = false;
        }
    }
    if (contig || contig_tile) {
        u64 stb = (u64(s0) * 3ull) * width + c; float4 h0, h1, h2;
        if (contig) { h0 = on ? cc_ld4(x, u64(r0 - 3u) * width + c, x_bf) : cc_z4(); h1 = on ? cc_ld4(x, u64(r0 - 2u) * width + c, x_bf) : cc_z4(); h2 = on ? cc_ld4(x, u64(r0 - 1u) * width + c, x_bf) : cc_z4(); }
        else { h0 = cc_ld_tag4(sm_k[0], x, st, stb, width, c, x_bf, on); h1 = cc_ld_tag4(sm_k[1], x, st, stb, width, c, x_bf, on); h2 = cc_ld_tag4(sm_k[2], x, st, stb, width, c, x_bf, on); }
        cc_tri_tile<W_BF16>(x, out, t4, h0, h1, h2, eps, scale, inv_dim, width, rms_dim, io, r0, rn, c, on);
        return;
    }
    for (u32 rt = 0u; rt < rn; rt++) {
        u32 r = r0 + rt, s = slp[r]; bool oks = (s < seqs);
        if (tid < 32u) { u32 k0, k1, k2, k3; cc_scan4(slp, psp, r, s, lane, true, r, psp[r], k0, k1, k2, k3); if (tid == 0u) { sm_k[0] = k0; sm_k[1] = k1; sm_k[2] = k2; sm_k[3] = k3; } }
        prim::block_sync();
        u64 stb = (u64(s) * 3ull) * width + c, off = u64(r) * width + c;
        float4 h0 = cc_ld_tag4(sm_k[0], x, st, stb, width, c, x_bf, on, oks), h1 = cc_ld_tag4(sm_k[1], x, st, stb, width, c, x_bf, on, oks), h2 = cc_ld_tag4(sm_k[2], x, st, stb, width, c, x_bf, on, oks), cur = cc_ld_tag4(sm_k[3], x, st, stb, width, c, x_bf, on, oks);
        float4 y = cc_silu_rms4(t4.sum(h0, h1, h2, cur), eps, scale, inv_dim, rms_dim, io);
        if (rt + 1u == rn) TESSERA_PDL_GO(); if (on) cc_st4(out, off, y, out_bf);
        prim::block_sync();
    }
}
#if CC_VEC8
// 128-bit BF16 span helpers for 8 channels per thread.
TESSERA_FN uint2 cc_pk4(float4 v) { return make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w)); }
TESSERA_FN void cc_hist8(int idx, const float* x, const float* st, u64 base, u32 width, u32 c, bool on, float4& a, float4& b, bool ok_s = true) {
    if (!on) { a = cc_z4(); b = cc_z4(); return; }
    if (idx >= 0) { prim::unpack_bf16x8(cc_ld_bf8(x, u64(idx) * width + c), a, b); return; }
    if (idx <= -2 && ok_s) { u64 o = base + u64(-2 - idx) * width; a = cc_ld_f4(st + o); b = cc_ld_f4(st + o + 4u); return; }
    a = cc_z4(); b = cc_z4();
}
TESSERA_FN void cc_post8(float4 sa, float4 sb, float4 xa, float4 xb, const float* __restrict__ res, u64 off, float scale, u32 post, u32 io, bool on, float4& ya, float4& yb) {
    if (post == 0u) { ya = sa; yb = sb; return; }
    if ((io & 8u) != 0u) { sa = cc_rnd4(sa); sb = cc_rnd4(sb); }
    if (post == 4u) { ya = cc_silu4(sa); yb = cc_silu4(sb); return; }
    float4 rva = cc_z4(), rvb = cc_z4();
    if (on && (post == 2u || post == 3u)) {
        if ((io & 2u) != 0u) prim::unpack_bf16x8(cc_ld_bf8(res, off), rva, rvb);
        else { rva = cc_ld_f4(res + off); rvb = cc_ld_f4(res + off + 4u); }
    }
    if (post == 3u) {
        sa = cc_silu4(sa); sb = cc_silu4(sb);
        if ((io & 16u) != 0u) { sa = cc_rnd4(sa); sb = cc_rnd4(sb); }
        ya = cc_add4(sa, rva); yb = cc_add4(sb, rvb); return;
    }
    sa = cc_add4(xa, sa); sb = cc_add4(xb, sb);
    if ((io & 16u) != 0u) { sa = cc_rnd4(sa); sb = cc_rnd4(sb); }
    sa = make_float4(sa.x * scale, sa.y * scale, sa.z * scale, sa.w * scale);
    sb = make_float4(sb.x * scale, sb.y * scale, sb.z * scale, sb.w * scale);
    if (post == 2u) {
        if ((io & 32u) != 0u) { sa = cc_rnd4(sa); sb = cc_rnd4(sb); }
        ya = cc_add4(sa, rva); yb = cc_add4(sb, rvb); return;
    }
    ya = sa; yb = sb;
}
template <bool HAS_RMS, int MODE>
TESSERA_FN void cc_v8_run(const float* __restrict__ x, const CcTap8& t8, const float* __restrict__ res, float* __restrict__ out, u32 width, u32 r0, u32 rn, u32 dil, float eps, float scale, float inv_dim, u32 post, u32 rms_dim, u32 io, u32 c, bool on, bool last_chunk) {
    u32 hl = 3u * dil;
    u64 step = u64(dil) * width;
    auto ldx = [&](u64 o, bool in) { return in ? cc_ld_bf8_cs(x, o) : cc_ld_bf8(x, o); };
    for (u32 ph = 0u; ph < dil && ph < rn; ph++) {
        uint4 h0 = on ? cc_ld_bf8(x, u64(r0 + ph - 3u * dil) * width + c) : make_uint4(0u, 0u, 0u, 0u);
        uint4 h1 = on ? cc_ld_bf8(x, u64(r0 + ph - 2u * dil) * width + c) : make_uint4(0u, 0u, 0u, 0u);
        uint4 h2 = on ? cc_ld_bf8(x, u64(r0 + ph - dil) * width + c) : make_uint4(0u, 0u, 0u, 0u);
        u64 off = u64(r0 + ph) * width + c;
        uint4 p0 = on ? ldx(off, ph + hl < rn) : make_uint4(0u, 0u, 0u, 0u);
        uint4 p1 = (on && ph + dil < rn) ? ldx(off + step, ph + dil + hl < rn) : make_uint4(0u, 0u, 0u, 0u);
        bool last_ph = (ph + 1u == dil || ph + 1u == rn);
        for (u32 rt = ph; rt < rn; rt += dil) {
            uint4 p2 = p1;
            if (on && rt + 2u * dil < rn) p2 = ldx(off + 2ull * step, rt + 2u * dil + hl < rn);
            uint4 pk;
            if constexpr (MODE == 0 || MODE == 4) {
                float4 sa = on ? t8.sum_a(cc_unpack_bf4(make_uint2(h0.x, h0.y)), cc_unpack_bf4(make_uint2(h1.x, h1.y)), cc_unpack_bf4(make_uint2(h2.x, h2.y)), cc_unpack_bf4(make_uint2(p0.x, p0.y))) : cc_z4();
                if constexpr (MODE == 4) { if ((io & 8u) != 0u) sa = cc_rnd4(sa); sa = cc_silu4(sa); }
                uint2 lo_pk = cc_pk4(sa);
                float4 sb = on ? t8.sum_b(cc_unpack_bf4(make_uint2(h0.z, h0.w)), cc_unpack_bf4(make_uint2(h1.z, h1.w)), cc_unpack_bf4(make_uint2(h2.z, h2.w)), cc_unpack_bf4(make_uint2(p0.z, p0.w))) : cc_z4();
                if constexpr (MODE == 4) { if ((io & 8u) != 0u) sb = cc_rnd4(sb); sb = cc_silu4(sb); }
                uint2 hi_pk = cc_pk4(sb);
                pk = make_uint4(lo_pk.x, lo_pk.y, hi_pk.x, hi_pk.y);
            } else {
                float4 h0a, h0b, h1a, h1b, h2a, h2b, ca, cb, ya, yb;
                prim::unpack_bf16x8(h0, h0a, h0b); prim::unpack_bf16x8(h1, h1a, h1b);
                prim::unpack_bf16x8(h2, h2a, h2b); prim::unpack_bf16x8(p0, ca, cb);
                float4 sa = on ? t8.sum_a(h0a, h1a, h2a, ca) : cc_z4();
                float4 sb = on ? t8.sum_b(h0b, h1b, h2b, cb) : cc_z4();
                if constexpr (MODE == 5) cc_rms8(sa, sb, eps, scale, inv_dim, rms_dim, io, ya, yb);
                else cc_post8(sa, sb, ca, cb, res, off, scale, post, io, on, ya, yb);
                pk = prim::pack_bf16x8(ya, yb);
            }
            if (last_chunk && last_ph && rt + dil >= rn) TESSERA_PDL_GO();
            if (on) cc_st_bf8_cs(out, off, pk);
            h0 = h1; h1 = h2; h2 = p0; p0 = p1; p1 = p2; off += step;
        }
    }
}
TESSERA_FN void cc_v8_state(const float* __restrict__ x, const u32* __restrict__ slots, const u32* __restrict__ pos, const float* st, float* keep, u32 rows, u32 seqs, u32 width, u32 hist_len, u32 cb, u32 s, int sm_st[CC_MAX_HIST + 1u], u32 sm_mask[CC_SPAN_WARPS], u32& sm_done, u32& sm_have) {
    TESSERA_PDL_WAIT();
    if (s >= seqs) { TESSERA_PDL_GO(); return; }
    u32 tid = threadIdx.x, c = (cb * CC_THREADS + tid) << 3u; u64 base = (u64(s) * hist_len) * width + c; bool fast_ok = false;
    if (rows > hist_len && slots[rows - 1u] == s && pos[rows - 1u] >= hist_len) { u32 pl = pos[rows - 1u], idx = rows - 1u - tid; fast_ok = (tid > hist_len) || (slots[idx] == s && pos[idx] == pl - tid); }
    if (__syncthreads_and(fast_ok)) {
        TESSERA_PDL_GO();
        if (c < width) for (u32 k = 0u; k < hist_len; k++) { float4 a, b; prim::unpack_bf16x8(cc_ld_bf8(x, u64(rows - hist_len + k) * width + c), a, b); cc_st_f4(keep + base + u64(k) * width, a); cc_st_f4(keep + base + u64(k) * width + 4u, b); }
        return;
    }
    bool hit = false;
    if ((reinterpret_cast<u64>(slots) & 15ull) == 0ull) { u32 vn = rows & ~3u; for (u32 i = tid << 2u; i < vn; i += CC_THREADS << 2u) { uint4 sv = *reinterpret_cast<const uint4*>(slots + i); if (sv.x == s || sv.y == s || sv.z == s || sv.w == s) hit = true; } if (vn + tid < rows && slots[vn + tid] == s) hit = true; }
    else for (u32 i = tid; i < rows; i += CC_THREADS) if (slots[i] == s) hit = true;
    if (!__syncthreads_or(hit)) { TESSERA_PDL_GO(); return; }
    cc_scan_back(slots, pos, rows, s, hist_len, 0u, 0u, 0u, 1u, tid, sm_st, sm_mask, sm_done, sm_have);
    TESSERA_PDL_GO();
    if (sm_have && c < width) for (u32 k = 0u; k < hist_len; k++) { float4 a, b; cc_hist8(sm_st[hist_len - k], x, st, base, width, c, true, a, b); cc_st_f4(keep + base + u64(k) * width, a); cc_st_f4(keep + base + u64(k) * width + 4u, b); }
}
template <bool HAS_RMS>
TESSERA_FN void cc_v8_tile(const float* __restrict__ x, const u8* __restrict__ w, const CcTap8& t8, const float* __restrict__ res, const float* st, float* __restrict__ out, float scale, float eps, float inv_dim, u32 r0, u32 rn, u32 seqs, u32 width, u32 taps, u32 dil, u32 hist_len, u32 post, u32 rms_dim, u32 io, u32 c, bool on, bool last_chunk, bool contig, bool contig_tile, u32 s0, int sm_lag[CC_RTILE][CC_MAX_HIST + 1u], u32 sm_slot[CC_RTILE]) {
    if ((contig || contig_tile) && taps == 4u) {
        if (!contig) {
            u64 stb = (u64(s0) * hist_len) * width + c;
            u32 pre = (rn < hist_len) ? rn : hist_len;
            auto hld = [&](u32 rt, u32 l, float4& a, float4& b) {
                if (rt >= l) { if (on) prim::unpack_bf16x8(cc_ld_bf8(x, u64(r0 + rt - l) * width + c), a, b); else { a = cc_z4(); b = cc_z4(); } }
                else cc_hist8(sm_lag[0][l - rt], x, st, stb, width, c, on, a, b);
            };
            for (u32 rt = 0u; rt < pre; rt++) {
                u64 off = u64(r0 + rt) * width + c;
                float4 h0a, h0b, h1a, h1b, h2a, h2b, ca = cc_z4(), cb = cc_z4(), ya, yb;
                hld(rt, 3u * dil, h0a, h0b); hld(rt, 2u * dil, h1a, h1b); hld(rt, dil, h2a, h2b);
                if (on) prim::unpack_bf16x8(cc_ld_bf8(x, off), ca, cb);
                float4 sa = on ? t8.sum_a(h0a, h1a, h2a, ca) : cc_z4(), sb = on ? t8.sum_b(h0b, h1b, h2b, cb) : cc_z4();
                if constexpr (HAS_RMS) { if (post == 5u) cc_rms8(sa, sb, eps, scale, inv_dim, rms_dim, io, ya, yb); else cc_post8(sa, sb, ca, cb, res, off, scale, post, io, on, ya, yb); }
                else cc_post8(sa, sb, ca, cb, res, off, scale, post, io, on, ya, yb);
                if (last_chunk && rt + 1u == rn) TESSERA_PDL_GO();
                if (on) cc_st_bf8_cs(out, off, prim::pack_bf16x8(ya, yb));
            }
            rn -= pre;
            if (rn == 0u) return;
            r0 += pre;
        }
        if constexpr (HAS_RMS) if (post == 5u) { cc_v8_run<true, 5>(x, t8, res, out, width, r0, rn, dil, eps, scale, inv_dim, post, rms_dim, io, c, on, last_chunk); return; }
        if (post == 4u) { cc_v8_run<HAS_RMS, 4>(x, t8, res, out, width, r0, rn, dil, eps, scale, inv_dim, post, rms_dim, io, c, on, last_chunk); return; }
        if (post == 0u) { cc_v8_run<HAS_RMS, 0>(x, t8, res, out, width, r0, rn, dil, eps, scale, inv_dim, post, rms_dim, io, c, on, last_chunk); return; }
        cc_v8_run<HAS_RMS, -1>(x, t8, res, out, width, r0, rn, dil, eps, scale, inv_dim, post, rms_dim, io, c, on, last_chunk);
        return;
    }
    for (u32 rt = 0u; rt < rn; rt++) {
        u32 r = r0 + rt, s = (contig || contig_tile) ? s0 : sm_slot[rt];
        u64 off = u64(r) * width + c, stb = (u64(s) * hist_len) * width + c;
        float4 sa = cc_z4(), sb = cc_z4();
        for (u32 j = 0u; j < taps; j++) {
            u32 l = (taps - 1u - j) * dil;
            float4 xa = cc_z4(), xb = cc_z4();
            if (contig || (contig_tile && rt >= l)) { if (on) prim::unpack_bf16x8(cc_ld_bf8(x, u64(r - l) * width + c), xa, xb); }
            else if (contig_tile) cc_hist8(sm_lag[0][l - rt], x, st, stb, width, c, on, xa, xb);
            else cc_hist8(sm_lag[rt][l], x, st, stb, width, c, on, xa, xb, s < seqs);
            if (on) { sa = cc_fma4(xa, cc_ld_wt<true>(w, u64(c), taps, j), sa); sb = cc_fma4(xb, cc_ld_wt<true>(w, u64(c + 4u), taps, j), sb); }
        }
        float4 ya, yb;
        if constexpr (HAS_RMS) {
            if (post == 5u) cc_rms8(sa, sb, eps, scale, inv_dim, rms_dim, io, ya, yb);
            else { float4 ca = cc_z4(), cb = cc_z4(); if (on && (post == 1u || post == 2u)) prim::unpack_bf16x8(cc_ld_bf8(x, off), ca, cb); cc_post8(sa, sb, ca, cb, res, off, scale, post, io, on, ya, yb); }
        } else {
            float4 ca = cc_z4(), cb = cc_z4(); if (on && (post == 1u || post == 2u)) prim::unpack_bf16x8(cc_ld_bf8(x, off), ca, cb); cc_post8(sa, sb, ca, cb, res, off, scale, post, io, on, ya, yb);
        }
        if (last_chunk && rt + 1u == rn) TESSERA_PDL_GO();
        if (on) cc_st_bf8_cs(out, off, prim::pack_bf16x8(ya, yb));
    }
}
template <bool HAS_RMS>
TESSERA_FN void cc_v8_body(const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ slots, const u32* __restrict__ pos, const float* __restrict__ res, const float* st, float* __restrict__ out, float* keep, float scale, u32 rows, u32 seqs, u32 width, u32 taps, u32 dil, u32 post, u32 phase, float eps, u32 cb, u32 rb) {
    bool early = ((post >> 24u) & 1u) != 0u;
    u32 rmult = ((post >> 25u) & 7u) + 1u, io = (post >> 8u) & 0xffu, rms_dim = HAS_RMS ? ((post >> 16u) & 0xffu) : 0u; post &= 0xffu;
    __shared__ int sm_lag[CC_RTILE][CC_MAX_HIST + 1u]; __shared__ u32 sm_trow[CC_RTILE], sm_slot[CC_RTILE], sm_mask[CC_SPAN_WARPS], sm_flag;
    u32 hist_len = (taps - 1u) * dil;
    if (phase != 0u) { cc_v8_state(x, slots, pos, st, keep, rows, seqs, width, hist_len, cb, rb, sm_lag[0], sm_mask, sm_slot[0], sm_flag); return; }
    u32 r_step = CC_RTILE * rmult, r0 = rb * r_step;
    if (r0 >= rows) { TESSERA_PDL_WAIT(); TESSERA_PDL_GO(); return; }
    u32 rn = (rows - r0 < r_step) ? (rows - r0) : r_step, tid = threadIdx.x, c = (cb * CC_THREADS + tid) << 3u;
    bool on = (c < width);
    CcTap8 t8{}; bool pre_w = (early && taps == 4u && on);
    if (pre_w) t8.load(w, u64(c));
    float inv_dim = HAS_RMS ? cc_inv_dim(rms_dim) : 0.0f;
    TESSERA_PDL_WAIT();
    if (!pre_w && taps == 4u && on) t8.load(w, u64(c));
    auto check_span = [&](u32 tr0, u32 trn, u32& os0, bool& o_contig, bool& o_tile) {
        u32 s0 = slots[tr0], p0 = pos[tr0]; os0 = s0;
        bool ok_tile = (s0 < seqs) && (0xFFFFFFFFu - p0 >= trn - 1u);
        if (ok_tile) for (u32 i = tid; i < trn; i += CC_THREADS) if (slots[tr0 + i] != s0 || pos[tr0 + i] != p0 + i) ok_tile = false;
        bool ok_prev = ok_tile && (tr0 >= hist_len) && (p0 >= hist_len);
        if (ok_prev) { u32 br = tr0 - hist_len, bp = p0 - hist_len; for (u32 i = tid; i < hist_len; i += CC_THREADS) if (slots[br + i] != s0 || pos[br + i] != bp + i) ok_prev = false; if (tid == 0u && br > 0u) ok_prev = ok_prev && (slots[br - 1u] == s0) && (pos[br - 1u] != bp); }
        o_contig = (__syncthreads_and(ok_prev) != 0); o_tile = false;
        if (!o_contig) {
            o_tile = (__syncthreads_and(ok_tile) != 0);
            if (o_tile) {
                if (tr0 == 0u) { if (tid == 0u) { sm_lag[0][0] = 0; for (u32 l = 1u; l <= hist_len; l++) sm_lag[0][l] = (p0 == 0u) ? -1 : (-2 - int(hist_len - l)); } prim::block_sync(); }
                else { cc_scan_back(slots, pos, tr0, s0, hist_len, 1u, tr0, p0, 0u, tid, sm_lag[0], sm_mask, sm_slot[0], sm_flag); if (sm_lag[0][0] != int(tr0)) o_tile = false; prim::block_sync(); }
            }
        }
    };
    u32 s0 = 0u; bool contig = false, contig_tile = false;
    check_span(r0, rn, s0, contig, contig_tile);
    bool whole = contig || contig_tile;
    if (whole && !__any_sync(0xFFFFFFFFu, on)) { TESSERA_PDL_GO(); return; }
    for (u32 sub = 0u; sub < rn;) {
        u32 sr0 = r0 + sub, srn = whole ? rn : ((rn - sub < CC_RTILE) ? (rn - sub) : CC_RTILE);
        bool last_chunk = (sub + srn == rn), sc = contig, st_ok = contig_tile; u32 ss0 = s0;
        if (!whole) {
            if (rmult > 1u) check_span(sr0, srn, ss0, sc, st_ok);
            if (!sc && !st_ok) { for (u32 i = tid; i < srn; i += CC_THREADS) cc_resolve_row(slots, pos, sr0 + i, hist_len, sm_lag[i], sm_trow[i], sm_slot[i]); prim::block_sync(); }
        }
        cc_v8_tile<HAS_RMS>(x, w, t8, res, st, out, scale, eps, inv_dim, sr0, srn, seqs, width, taps, dil, hist_len, post, rms_dim, io, c, on, last_chunk, sc, st_ok, ss0, sm_lag, sm_slot);
        if (whole) return;
        sub += srn;
        if (!last_chunk) prim::block_sync();
    }
}
#endif
}  // namespace
#if CC_VEC8
#if CC_POST_RMS
extern "C" __global__ __launch_bounds__(CC_THREADS, CC_SPAN_BLK) void CC_SPAN_NAME(cc_span64_bf16_s)(const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ sl, const u32* __restrict__ ps, const float* __restrict__ rs, const float* st, float* __restrict__ o, float* kp, float sc, u32 r, u32 sq, u32 wd, u32 tp, u32 dl, u32 po, u32 ph, float ep) { u32 cn = (wd + (CC_THREADS << 3u) - 1u) / (CC_THREADS << 3u); cc_v8_body<true>(x, w, sl, ps, rs, st, o, kp, sc, r, sq, wd, tp, dl, po, ph, ep, blockIdx.x % cn, blockIdx.x / cn); }
#else
extern "C" __global__ __launch_bounds__(CC_THREADS, CC_SPAN_BLK) void CC_SPAN_NAME(cc_span64_bf16_s)(const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ sl, const u32* __restrict__ ps, const float* __restrict__ rs, const float* st, float* __restrict__ o, float* kp, float sc, u32 r, u32 sq, u32 wd, u32 tp, u32 dl, u32 po, u32 ph) { u32 cn = (wd + (CC_THREADS << 3u) - 1u) / (CC_THREADS << 3u); cc_v8_body<false>(x, w, sl, ps, rs, st, o, kp, sc, r, sq, wd, tp, dl, po, ph, 0.0f, blockIdx.x % cn, blockIdx.x / cn); }
#endif
#elif CC_TRI_V8
#define CC_TRI_P const u32* __restrict__ sl, const u32* __restrict__ ps, const float* __restrict__ x0, const u8* __restrict__ w0, float* st0, const float* __restrict__ x1, const u8* __restrict__ w1, float* st1, const float* __restrict__ x2, const u8* __restrict__ w2, float* st2, float* __restrict__ o0, float* __restrict__ o1, float* __restrict__ o2, float e0, float s0, float e1, float s1, float e2, float s2, u32 r, u32 sq, u32 w_0, u32 w_1, u32 w_2, u32 r_0, u32 r_1, u32 r_2, u32 b0, u32 b1, u32 iop
#define CC_TRI_SEL(I) const float* x; const u8* w; float *st, *o; float ep, sc; u32 wd, rm, lb, io; if ((I) < b0) { x = x0; w = w0; st = st0; o = o0; ep = e0; sc = s0; wd = w_0; rm = r_0; lb = (I); io = iop & 0xffu; } else if ((I) < b0 + b1) { x = x1; w = w1; st = st1; o = o1; ep = e1; sc = s1; wd = w_1; rm = r_1; lb = (I) - b0; io = (iop >> 8u) & 0xffu; } else { x = x2; w = w2; st = st2; o = o2; ep = e2; sc = s2; wd = w_2; rm = r_2; lb = (I) - b0 - b1; io = (iop >> 16u) & 0xffu; }
extern "C" __global__ __launch_bounds__(CC_ROWS_THREADS, CC_ROWS_BLK) void cc_tri_walk_bf16_peek(CC_TRI_P) { CC_TRI_SEL(blockIdx.x); cc_tri_peek_v8(x, w, sl, ps, st, o, ep, sc, r, sq, wd, rm, io, (iop & (1u << 24u)) != 0u, lb); }
#else
#if CC_POST_RMS
#define CUDA_CONV_SPAN_ENTRY(N, B, D) extern "C" __global__ __launch_bounds__(CC_THREADS, CC_SPAN_BLK) void CC_SPAN_NAME(N)(const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ sl, const u32* __restrict__ ps, const float* __restrict__ rs, const float* st, float* __restrict__ o, float* kp, float sc, u32 r, u32 sq, u32 wd, u32 tp, u32 dl, u32 po, u32 ph, float ep) { u32 cn = (wd + (CC_THREADS << 2u) - 1u) / (CC_THREADS << 2u); cc_span_body<B, D, true>(x, w, sl, ps, rs, st, o, kp, sc, r, sq, wd, tp, dl, po, ph, ep, blockIdx.x % cn, blockIdx.x / cn); }
#else
#define CUDA_CONV_SPAN_ENTRY(N, B, D) extern "C" __global__ __launch_bounds__(CC_THREADS, CC_SPAN_BLK) void CC_SPAN_NAME(N)(const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ sl, const u32* __restrict__ ps, const float* __restrict__ rs, const float* st, float* __restrict__ o, float* kp, float sc, u32 r, u32 sq, u32 wd, u32 tp, u32 dl, u32 po, u32 ph) { u32 cn = (wd + (CC_THREADS << 2u) - 1u) / (CC_THREADS << 2u); cc_span_body<B, D, false>(x, w, sl, ps, rs, st, o, kp, sc, r, sq, wd, tp, dl, po, ph, 0.0f, blockIdx.x % cn, blockIdx.x / cn); }
#endif
#define CUDA_CONV_ROWS_ENTRY(N, B, D) extern "C" __global__ __launch_bounds__(CC_ROWS_THREADS, CC_ROWS_BLK) void CC_IO_NAME(N)(const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ sl, const u32* __restrict__ ps, const float* __restrict__ rs, const float* st, float* __restrict__ o, float* kp, float sc, u32 r, u32 sq, u32 wd, u32 tp, u32 dl, u32 po, u32 md) { cc_rows_body<B, D>(x, w, sl, ps, rs, st, o, kp, sc, r, sq, wd, tp, dl, po, md); }
extern "C" __global__ __launch_bounds__(CC_ROWS_THREADS, CC_ROWS_BLK) void CC_IO_NAME(cc_commit32)(const float* __restrict__ x, const u32* __restrict__ sl, const u32* __restrict__ ps, const float* st, float* kp, u32 r, u32 sq, u32 wd, u32 hl) { cc_commit_body(x, sl, ps, st, kp, r, sq, wd, hl); }
CUDA_CONV_SPAN_ENTRY(cc_span64_f32_s, false, false)
CUDA_CONV_SPAN_ENTRY(cc_span64_bf16_s, true, false)
CUDA_CONV_SPAN_ENTRY(cc_span64_f32_d, false, true)
CUDA_CONV_SPAN_ENTRY(cc_span64_bf16_d, true, true)
CUDA_CONV_ROWS_ENTRY(cc_rows32_f32_s, false, false)
CUDA_CONV_ROWS_ENTRY(cc_rows32_bf16_s, true, false)
CUDA_CONV_ROWS_ENTRY(cc_rows32_f32_d, false, true)
CUDA_CONV_ROWS_ENTRY(cc_rows32_bf16_d, true, true)
#define CC_TRI_P const u32* __restrict__ sl, const u32* __restrict__ ps, const float* __restrict__ x0, const u8* __restrict__ w0, float* st0, const float* __restrict__ x1, const u8* __restrict__ w1, float* st1, const float* __restrict__ x2, const u8* __restrict__ w2, float* st2, float* __restrict__ o0, float* __restrict__ o1, float* __restrict__ o2, float e0, float s0, float e1, float s1, float e2, float s2, u32 r, u32 sq, u32 w_0, u32 w_1, u32 w_2, u32 r_0, u32 r_1, u32 r_2, u32 b0, u32 b1, u32 iop
#define CC_TRI_SEL(I) const float* x; const u8* w; float *st, *o; float ep, sc; u32 wd, rm, lb, io; if ((I) < b0) { x = x0; w = w0; st = st0; o = o0; ep = e0; sc = s0; wd = w_0; rm = r_0; lb = (I); io = iop & 0xffu; } else if ((I) < b0 + b1) { x = x1; w = w1; st = st1; o = o1; ep = e1; sc = s1; wd = w_1; rm = r_1; lb = (I) - b0; io = (iop >> 8u) & 0xffu; } else { x = x2; w = w2; st = st2; o = o2; ep = e2; sc = s2; wd = w_2; rm = r_2; lb = (I) - b0 - b1; io = (iop >> 16u) & 0xffu; }
#define CC_TRI_WS(N, B) extern "C" __global__ __launch_bounds__(CC_ROWS_THREADS, CC_ROWS_BLK) void N(CC_TRI_P) { CC_TRI_SEL(blockIdx.x); cc_tri_walk_store<B>(x, w, sl, ps, st, o, ep, sc, r, sq, wd, rm, io, (iop & (1u << 24u)) != 0u, lb); }
#define CC_TRI_WP(N, B) extern "C" __global__ __launch_bounds__(CC_ROWS_THREADS, CC_ROWS_BLK) void N(CC_TRI_P) { CC_TRI_SEL(blockIdx.x); cc_tri_walk_peek<B>(x, w, sl, ps, st, o, ep, sc, r, sq, wd, rm, io, (iop & (1u << 24u)) != 0u, lb); }
CC_TRI_WS(cc_tri_walk_f32, false)
CC_TRI_WP(cc_tri_walk_f32_peek, false)
CC_TRI_WS(cc_tri_walk_bf16, true)
CC_TRI_WP(cc_tri_walk_bf16_peek, true)
extern "C" __global__ __launch_bounds__(CC_ROWS_THREADS, CC_ROWS_BLK) void cc_tri_walk_commit(const u32* __restrict__ sl, const u32* __restrict__ ps, const float* __restrict__ x0, float* st0, const float* __restrict__ x1, float* st1, const float* __restrict__ x2, float* st2, u32 r, u32 sq, u32 w_0, u32 w_1, u32 w_2, u32 b0, u32 b1, u32 iop) { u32 b = blockIdx.x, wd, lb, io; const float* x; float* st; if (b < b0) { x = x0; st = st0; wd = w_0; lb = b; io = iop & 0xffu; } else if (b < b0 + b1) { x = x1; st = st1; wd = w_1; lb = b - b0; io = (iop >> 8u) & 0xffu; } else { x = x2; st = st2; wd = w_2; lb = b - b0 - b1; io = (iop >> 16u) & 0xffu; } cc_tri_commit(x, sl, ps, st, r, sq, wd, io, lb, blockIdx.y); }
#define CC_TRI_S(N, B) extern "C" __global__ __launch_bounds__(CC_THREADS, CC_SPAN_BLK) void N(CC_TRI_P, u32 bt, u32 ph) { u32 a = gridDim.x / bt, n0 = a * b0, n1 = a * b1, g = blockIdx.x, lb, rb, wd, rm, io; const float* x; const u8* w; float *st, *o; float ep, sc; if (g < n0) { x = x0; w = w0; st = st0; o = o0; ep = e0; sc = s0; wd = w_0; rm = r_0; io = iop & 0xffu; lb = g % b0; rb = g / b0; } else if (g < n0 + n1) { u32 t = g - n0; x = x1; w = w1; st = st1; o = o1; ep = e1; sc = s1; wd = w_1; rm = r_1; io = (iop >> 8u) & 0xffu; lb = t % b1; rb = t / b1; } else { u32 t = g - n0 - n1, b2 = bt - b0 - b1; x = x2; w = w2; st = st2; o = o2; ep = e2; sc = s2; wd = w_2; rm = r_2; io = (iop >> 16u) & 0xffu; lb = t % b2; rb = t / b2; } cc_tri_span_body<B>(x, w, sl, ps, st, o, ep, sc, r, sq, wd, rm, io, (iop & (1u << 24u)) != 0u, ph, lb, rb); }
CC_TRI_S(cc_tri_span_f32, false)
CC_TRI_S(cc_tri_span_bf16, true)
#endif
#endif
