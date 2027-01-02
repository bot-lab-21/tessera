// Shared Blackwell NVFP4 load, store, barrier, and epilogue helpers.
#ifndef TESSERA_NVFP4_COMMON_CUH
#define TESSERA_NVFP4_COMMON_CUH

#if defined(TESSERA_CUDA)
using namespace tessera;

namespace {

TESSERA_FN u32 nv4_sm_ptr(const void* p) {
    return static_cast<u32>(__cvta_generic_to_shared(p));
}

TESSERA_FN float4 nv4_load_f32x4(const float* p) {
    if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) {
        return __ldg(reinterpret_cast<const float4*>(p));
    }
    return make_float4(__ldg(p), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
}

TESSERA_FN uint4 nv4_load_u16x8(const u8* p) {
    if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) {
        return __ldg(reinterpret_cast<const uint4*>(p));
    }
    const u16* h = reinterpret_cast<const u16*>(p);
    return make_uint4(
        u32(__ldg(h)) | (u32(__ldg(h + 1)) << 16u),
        u32(__ldg(h + 2)) | (u32(__ldg(h + 3)) << 16u),
        u32(__ldg(h + 4)) | (u32(__ldg(h + 5)) << 16u),
        u32(__ldg(h + 6)) | (u32(__ldg(h + 7)) << 16u));
}

TESSERA_FN float4 nv4_ld_cs_f4(const float* p) {
    float4 v;
    asm("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

TESSERA_FN uint2 nv4_ld_cs_u2(const u32* p) {
    uint2 v;
    asm("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

TESSERA_FN void nv4_st_cs_u32(u32* p, u32 v) {
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(p), "r"(v));
}

TESSERA_FN void nv4_st_cs_f2(float2* p, float2 v) {
    asm volatile("st.global.cs.v2.f32 [%0], {%1,%2};" :: "l"(p), "f"(v.x), "f"(v.y));
}

TESSERA_FN void nv4_st_cs_u4(uint4* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

TESSERA_FN uint4 nv4_ld_cs_u4_safe(const u8* p) {
    if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) {
        uint4 v;
        asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
        return v;
    }
    return nv4_load_u16x8(p);
}

TESSERA_FN float4 nv4_ld_cs_f4_safe(const float* p) {
    if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) return nv4_ld_cs_f4(p);
    return make_float4(__ldg(p), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
}

TESSERA_FN uint2 nv4_ld_cs_u2_safe(const u8* p) {
    if ((reinterpret_cast<u64>(p) & 7ull) == 0ull) {
        return nv4_ld_cs_u2(reinterpret_cast<const u32*>(p));
    }
    const u16* h = reinterpret_cast<const u16*>(p);
    return make_uint2(
        u32(__ldg(h)) | (u32(__ldg(h + 1)) << 16u),
        u32(__ldg(h + 2)) | (u32(__ldg(h + 3)) << 16u));
}

TESSERA_FN uint4 nv4_ld_u4_safe(const u8* p, const u8* w_lo, const u8* w_hi) {
    if (p >= w_lo && p + 16ull <= w_hi) return __ldg(reinterpret_cast<const uint4*>(p));
    u32 t[4];
#pragma unroll
    for (u32 z = 0u; z < 4u; z++) {
        const u8* p4 = p + z * 4u;
        t[z] = (p4 >= w_lo && p4 + 4ull <= w_hi) ? __ldg(reinterpret_cast<const u32*>(p4)) : 0u;
    }
    return make_uint4(t[0], t[1], t[2], t[3]);
}

TESSERA_FN uint4 nv4_ld_evict4(const u8* p, u64 pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(reinterpret_cast<const uint4*>(p));
#endif
}

TESSERA_FN uint4 nv4_ld_evict4_safe(const u8* p, const u8* w_lo, const u8* w_hi, u64 pol) {
    if (p >= w_lo && p + 16ull <= w_hi) return nv4_ld_evict4(p, pol);
    u32 t[4];
#pragma unroll
    for (u32 z = 0u; z < 4u; z++) {
        const u8* p4 = p + z * 4u;
        t[z] = (p4 >= w_lo && p4 + 4ull <= w_hi) ? __ldg(reinterpret_cast<const u32*>(p4)) : 0u;
    }
    return make_uint4(t[0], t[1], t[2], t[3]);
}

TESSERA_FN void nv4_store_one(u8* y, u64 idx, float val, u32 flags) {
    if (flags & 2u) reinterpret_cast<u16*>(y)[idx] = tessera::mma::f32_to_bf16(val);
    else reinterpret_cast<float*>(y)[idx] = val;
}

template <bool USE_CS>
TESSERA_FN void nv4_store_pair(u8* y, u64 off, float v0, float v1, bool has_hi, u32 flags) {
    if (has_hi) {
        if (flags & 2u) {
            u16* yp = reinterpret_cast<u16*>(y) + off;
            if ((reinterpret_cast<u64>(yp) & 3ull) == 0ull) {
                u32 pk = tessera::prim::to_bf16x2(v0, v1);
                if constexpr (USE_CS) nv4_st_cs_u32(reinterpret_cast<u32*>(yp), pk);
                else *reinterpret_cast<u32*>(yp) = pk;
            } else {
                nv4_store_one(y, off, v0, flags);
                nv4_store_one(y, off + 1u, v1, flags);
            }
        } else {
            float* yp = reinterpret_cast<float*>(y) + off;
            if ((reinterpret_cast<u64>(yp) & 7ull) == 0ull) {
                if constexpr (USE_CS) {
                    nv4_st_cs_f2(reinterpret_cast<float2*>(yp), make_float2(v0, v1));
                } else {
                    *reinterpret_cast<float2*>(yp) = make_float2(v0, v1);
                }
            } else {
                nv4_store_one(y, off, v0, flags);
                nv4_store_one(y, off + 1u, v1, flags);
            }
        }
    } else {
        nv4_store_one(y, off, v0, flags);
    }
}

TESSERA_FN void nv4_swizzle_lin(u32 nb, u32 mb, u32 lin, u32& bx, u32& by, u32 sw) {
    u32 grp_sz = sw * mb;
    u32 gid = lin / grp_sz;
    u32 rem = lin - gid * grp_sz;
    u32 first_n = gid * sw;
    u32 width = min(sw, nb - first_n);
    by = rem / width;
    bx = first_n + (rem - by * width);
}

TESSERA_FN void nv4_swizzle(u32 nb, u32 mb, u32 ob_in, u32 by_in, u32& bx, u32& by, u32 sw) {
    nv4_swizzle_lin(nb, mb, by_in * nb + ob_in, bx, by, sw);
}

TESSERA_FN float nv4_block_sum8(float sq, float* sm, u32 warp, u32 lane) {
#pragma unroll
    for (u32 o = 16u; o > 0u; o >>= 1u) {
        sq += __shfl_xor_sync(0xffffffffu, sq, o);
    }
    if (lane == 0u) sm[warp] = sq;
    tessera::prim::block_sync();
    float tot = (lane < 8u) ? sm[lane] : 0.0f;
    tot += __shfl_xor_sync(0xffffffffu, tot, 4u);
    tot += __shfl_xor_sync(0xffffffffu, tot, 2u);
    tot += __shfl_xor_sync(0xffffffffu, tot, 1u);
    return __shfl_sync(0xffffffffu, tot, 0u);
}

TESSERA_FN float nv4_block_max8(float mx, float* sm, u32 warp, u32 lane) {
#pragma unroll
    for (u32 o = 16u; o > 0u; o >>= 1u) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    if (lane == 0u) sm[warp] = mx;
    tessera::prim::block_sync();
    float rmx = (lane < 8u) ? sm[lane] : 0.0f;
    rmx = fmaxf(rmx, __shfl_xor_sync(0xffffffffu, rmx, 4u));
    rmx = fmaxf(rmx, __shfl_xor_sync(0xffffffffu, rmx, 2u));
    rmx = fmaxf(rmx, __shfl_xor_sync(0xffffffffu, rmx, 1u));
    return __shfl_sync(0xffffffffu, rmx, 0u);
}

TESSERA_FN bool nv4_safe_b(
    const u8* wp, const u8* wend, u32 n_cols, u64 n0, u64 bn,
    u64 row_bytes, u32 n_stages, u64 stage_bytes, u64 extra) {
    u64 max_rp = reinterpret_cast<u64>(wp + 4ull) + (n0 + bn - 1ull) * row_bytes
               + u64(n_stages > 0u ? n_stages - 1u : 0u) * stage_bytes;
    return (n0 + bn <= n_cols)
        && (((reinterpret_cast<u64>(wp + 4ull) + n0 * row_bytes) & ~15ull)
            >= reinterpret_cast<u64>(wp))
        && (((max_rp & ~15ull) + extra) <= reinterpret_cast<u64>(wend));
}

TESSERA_FN const u8* nv4_row_aln(
    const u8* wp, u64 gn, u32 n_cols, u64 row_bytes, u32& unaligned) {
    u64 rp = reinterpret_cast<u64>(wp + 4ull + (gn < n_cols ? gn : 0ull) * row_bytes);
    unaligned = (rp & 15ull) ? 1u : 0u;
    return reinterpret_cast<const u8*>(rp & ~15ull);
}

TESSERA_FN uint4 nv4_ld_b_row(
    bool safe_b, bool in_bounds, const u8* p, const u8* w, const u8* w_end, u64 pol) {
    if (safe_b) return nv4_ld_evict4(p, pol);
    return in_bounds ? nv4_ld_evict4_safe(p, w, w_end, pol) : make_uint4(0u, 0u, 0u, 0u);
}

struct Nv4BStage288 {
    const u8* w;
    const u8* w_end;
    const u8* aln_a;
    const u8* aln_b;
    const u8* aln_t;
    u64 gn_a;
    u64 gn_b;
    u64 gn_t;
    u64 pol;
    u32 n;
    u32 row_base;
    u32 hl;
    u32 hc;
    u32 tr;
    u32 tc;
    u32 need_t;
    bool safe_b;

    TESSERA_FN void init(
        const u8* wp, const u8* wend, u32 n_cols, u64 n0, u64 row_bytes,
        u32 n_stages, u64 cache_pol, u32 warp, u32 lane) {
        w = wp;
        w_end = wend;
        n = n_cols;
        pol = cache_pol;
        safe_b = nv4_safe_b(wp, wend, n_cols, n0, 32ull, row_bytes, n_stages, 288ull, 304ull);
        row_base = warp * 4u;
        hl = lane >> 4u;
        hc = lane & 15u;
        tr = lane >> 2u;
        tc = lane & 3u;
        gn_a = n0 + row_base + hl;
        gn_b = n0 + row_base + 2u + hl;
        gn_t = n0 + row_base + (tr < 4u ? tr : 0u);
        u32 dummy = 0u, unal = 0u;
        aln_a = nv4_row_aln(wp, gn_a, n_cols, row_bytes, dummy);
        aln_b = nv4_row_aln(wp, gn_b, n_cols, row_bytes, dummy);
        aln_t = nv4_row_aln(wp, gn_t, n_cols, row_bytes, unal);
        need_t = 18u + unal;
    }

    TESSERA_FN void prefetch(u32 s, uint4& v0, uint4& v1, uint4& v2) const {
        u64 s_off = u64(s) * 288ull;
        v0 = nv4_ld_b_row(safe_b, gn_a < n, aln_a + s_off + (u64(hc) << 4u), w, w_end, pol);
        v1 = nv4_ld_b_row(safe_b, gn_b < n, aln_b + s_off + (u64(hc) << 4u), w, w_end, pol);
        if (tr < 4u && tc < 3u && 16u + tc < need_t) {
            v2 = nv4_ld_b_row(safe_b, gn_t < n, aln_t + s_off + (u64(16u + tc) << 4u), w, w_end, pol);
        } else if (!safe_b) {
            v2 = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    TESSERA_FN void store(u32 (*sm_b)[76], const uint4& v0, const uint4& v1, const uint4& v2) const {
        *reinterpret_cast<uint4*>(&sm_b[row_base + hl][hc << 2u]) = v0;
        *reinterpret_cast<uint4*>(&sm_b[row_base + 2u + hl][hc << 2u]) = v1;
        if (tr < 4u && tc < 3u) {
            *reinterpret_cast<uint4*>(&sm_b[row_base + tr][(16u + tc) << 2u]) = v2;
        }
    }
};

struct Nv4BStage576 {
    const u8* w;
    const u8* w_end;
    const u8* aln;
    u64 gn;
    u64 pol;
    u32 n;
    u32 row_idx;
    u32 hc;
    u32 need;
    bool safe_b;

    TESSERA_FN void init(
        const u8* wp, const u8* wend, u32 n_cols, u64 n0, u64 row_bytes,
        u32 n_stages, u64 cache_pol, u32 warp, u32 lane) {
        w = wp;
        w_end = wend;
        n = n_cols;
        pol = cache_pol;
        safe_b = nv4_safe_b(wp, wend, n_cols, n0, 16ull, row_bytes, n_stages, 576ull, 592ull);
        row_idx = (warp << 1u) + (lane >> 4u);
        hc = lane & 15u;
        gn = n0 + row_idx;
        u32 unal = 0u;
        aln = nv4_row_aln(wp, gn, n_cols, row_bytes, unal);
        need = 36u + unal;
    }

    TESSERA_FN void prefetch(u32 s, uint4& v0, uint4& v1, uint4& v2) const {
        u64 s_off = u64(s) * 576ull;
        bool ok = gn < n;
        v0 = nv4_ld_b_row(safe_b, ok, aln + s_off + (u64(hc) << 4u), w, w_end, pol);
        v1 = nv4_ld_b_row(safe_b, ok, aln + s_off + (u64(16u + hc) << 4u), w, w_end, pol);
        if (hc < 5u && 32u + hc < need) {
            v2 = nv4_ld_b_row(safe_b, ok, aln + s_off + (u64(32u + hc) << 4u), w, w_end, pol);
        } else if (!safe_b) {
            v2 = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    TESSERA_FN void store(u32 (*sm_b)[148], const uint4& v0, const uint4& v1, const uint4& v2) const {
        *reinterpret_cast<uint4*>(&sm_b[row_idx][hc << 2u]) = v0;
        *reinterpret_cast<uint4*>(&sm_b[row_idx][(16u + hc) << 2u]) = v1;
        if (hc < 5u) *reinterpret_cast<uint4*>(&sm_b[row_idx][(32u + hc) << 2u]) = v2;
    }
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
struct Nv4Bar {
    TESSERA_FN static void fence_init() {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }

    TESSERA_FN static void init(u64* bar, u32 count) {
        u32 addr = nv4_sm_ptr(bar);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count));
    }

    TESSERA_FN static void arrive(u64* bar) {
        u32 addr = nv4_sm_ptr(bar);
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(addr) : "memory");
    }

    TESSERA_FN static void expect_tx(u64* bar, u32 bytes) {
        u32 addr = nv4_sm_ptr(bar);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                     :: "r"(addr), "r"(bytes) : "memory");
    }

    TESSERA_FN static void wait(u64* bar, u32 phase) {
        u32 addr = nv4_sm_ptr(bar);
        asm volatile("{.reg .pred p; NV4_MW_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra NV4_MW_%=;}\n"
                     :: "r"(addr), "r"(phase) : "memory");
    }

    TESSERA_FN static void wait_sleep(u64* bar, u32 phase) {
        u32 addr = nv4_sm_ptr(bar);
        asm volatile("{.reg .pred p; NV4LM_MW_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 0x989680; @!p bra NV4LM_MW_%=;}\n"
                     :: "r"(addr), "r"(phase) : "memory");
    }

    TESSERA_FN static void tma_1d(void* smem, const void* gmem, u32 bytes, u64* bar) {
        u32 dst = nv4_sm_ptr(smem);
        u32 b_addr = nv4_sm_ptr(bar);
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                     :: "r"(dst), "l"(gmem), "r"(bytes), "r"(b_addr) : "memory");
    }
};
#endif

#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
TESSERA_FN u32 nv4_encode(float x, float y) {
    u16 pair;
    asm("{.reg .b8 e; cvt.rn.satfinite.e2m1x2.f32 e,%1,%2; cvt.u16.u8 %0,e;}"
        : "=h"(pair) : "f"(y), "f"(x));
    return pair;
}

TESSERA_FN u32 nv4_encode4(float v0, float v1, float v2, float v3) {
    u16 out;
    asm("{.reg .b8 q0, q1;"
        " cvt.rn.satfinite.e2m1x2.f32 q0, %2, %1;"
        " cvt.rn.satfinite.e2m1x2.f32 q1, %4, %3;"
        " mov.b16 %0, {q0, q1};}"
        : "=h"(out) : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
    return out;
}

TESSERA_FN u32 nv4_encode8(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7) {
    u32 out;
    asm("{.reg .b8 q0, q1, q2, q3;"
        " cvt.rn.satfinite.e2m1x2.f32 q0, %2, %1;"
        " cvt.rn.satfinite.e2m1x2.f32 q1, %4, %3;"
        " cvt.rn.satfinite.e2m1x2.f32 q2, %6, %5;"
        " cvt.rn.satfinite.e2m1x2.f32 q3, %8, %7;"
        " mov.b32 %0, {q0, q1, q2, q3};}"
        : "=r"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3),
          "f"(v4), "f"(v5), "f"(v6), "f"(v7));
    return out;
}

TESSERA_FN u32 nv4_scales(u32 mask, u32 s) {
    s |= __shfl_xor_sync(mask, s, 1, 4) << 8;
    return s | (__shfl_xor_sync(mask, s, 2, 4) << 16);
}

TESSERA_FN u32 nv4_swiz16(u32 r, u32 c16) {
    return (c16 ^ ((r >> 1u) & 3u)) << 2u;
}

TESSERA_FN void nv4_mma_nvf4(float d[4], const u32 a[4], u32 b0, u32 b1, u32 sa, u32 sb) {
    asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

// Conflict-free 3-LDS shared-memory 9-word weight unpack into FP4 MMA fragments.
TESSERA_FN void nv4_unpack_b_bl(const u32* bp, u32 q, u32& b0, u32& b1, u32& sb) {
    u32 u0 = bp[q];
    u32 h0 = bp[q + 4u];
    u32 h1 = bp[q + 5u];
    u32 u_nxt = __shfl_down_sync(0xffffffffu, u0, 1, 4);
    u32 h0_0 = __shfl_sync(0xffffffffu, h0, 0, 4);
    u32 u1 = (q == 3u) ? h0_0 : u_nxt;
    u32 sh0 = (q < 2u) ? 8u : 16u;
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(b0) : "r"(u0), "r"(u1), "r"(sh0));
    u32 b1_lo;
    asm("shf.r.clamp.b32 %0, %1, %2, 24;" : "=r"(b1_lo) : "r"(h0), "r"(h1));
    b1 = (q < 2u) ? b1_lo : h1;
    u32 sp = __byte_perm(u0, h0, (q == 0u) ? 0x0060u : 0x0071u);
    u32 peer = __shfl_down_sync(0xffffffffu, sp, 2, 4);
    sb = __byte_perm(sp, peer, 0x5140u);
}

TESSERA_FN void nv4_zero_fp4_row(
    u32* out_u32, u64 c_tiles, float* row_scales, bool dyn,
    u32 by0, u32 lr, u32 ns, u32 row, u32 tid, u32 warp, u32 lane) {
    if (dyn && tid == 0u) row_scales[row] = 0.0f;
    for (u32 s = warp; s < ns; s += 8u) {
        u64 tile = u64(by0) * ns + s;
        if (lane < 16u) nv4_st_cs_u32(out_u32 + tile * 2048ull + lr * 16u + lane, 0u);
        if (lane < 2u) nv4_st_cs_u32(out_u32 + c_tiles + tile * 256ull + lr * 2u + lane, 0u);
    }
}

TESSERA_FN void nv4_emit_fp4_tile(
    float4 a, float scale, float inv6s,
    u32* out_u32, u64 c_off, u64 s_off, u32 lr, u32 lane) {
    float mx = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2, 4));
    u32 sc = (scale > 0.0f && mx > 0.0f)
        ? (tessera::mma::f2_e4m3x2(fminf(448.0f, mx * inv6s), 0.0f) & 0xFFu)
        : 0u;
    float den = scale * tessera::mma::e4m3_to_f32(sc);
    u32 c2 = 0u;
    if (sc && den > 0.0f) {
        float inv = 1.0f / den;
        c2 = nv4_encode4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
    }
    u32 w32 = c2 | (__shfl_down_sync(0xffffffffu, c2, 1, 4) << 16u);
    u32 my_w = __shfl_sync(0xffffffffu, w32, (lane & 15u) << 1u);
    if (lane < 16u) {
        nv4_st_cs_u32(out_u32 + c_off + nv4_swiz16(lr, lane >> 2u) + (lane & 3u), my_w);
    }
    u32 gs = __shfl_sync(0xffffffffu, sc, (lane & 7u) << 2u);
    u32 sw = nv4_scales(0xffffffffu, gs);
    u32 s_out = __shfl_sync(0xffffffffu, sw, (lane & 1u) << 2u);
    if (lane < 2u) nv4_st_cs_u32(out_u32 + s_off + lane, s_out);
}
#endif

TESSERA_FN uint4 nv4_bf16_shfl_x4(u32 p0, u32 p1, u32 p2, u32 p3, u32 q) {
    u32 s01 = __shfl_xor_sync(0xffffffffu, (q & 1u) ? p0 : p1, 1u, 4);
    u32 s23 = __shfl_xor_sync(0xffffffffu, (q & 1u) ? p2 : p3, 1u, 4);
    u32 lo0 = (q & 1u) ? s01 : p0;
    u32 lo1 = (q & 1u) ? p1  : s01;
    u32 hi0 = (q & 1u) ? s23 : p2;
    u32 hi1 = (q & 1u) ? p3  : s23;
    u32 x0 = __shfl_xor_sync(0xffffffffu, (q & 2u) ? lo0 : hi0, 2u, 4);
    u32 x1 = __shfl_xor_sync(0xffffffffu, (q & 2u) ? lo1 : hi1, 2u, 4);
    return make_uint4(
        (q & 2u) ? x0  : lo0,
        (q & 2u) ? x1  : lo1,
        (q & 2u) ? hi0 : x0,
        (q & 2u) ? hi1 : x1);
}

// Zero-SMEM vectorized BF16 epilogue using 4-shuffle quad transpose.
template <u32 MI, bool FULL_TILE, u32 DYN_MODE>
TESSERA_FN void nv4_epi_bf16_shfl(
    const float (&acc)[MI][4][4], u16* y16,
    u64 r0_base, u64 c0_base, u32 m, u32 nt,
    float w_head, float static_head, bool dyn_sc, const float* row_scales,
    u32 r, u32 q) {
    u64 cc = c0_base + (u64(q) << 3u);
    bool c_ok = FULL_TILE || (cc + 7u < nt);
#pragma unroll
    for (u32 j = 0u; j < MI; j++) {
        u64 r_a = r0_base + j * 16u + r;
        float h0, h1;
        if constexpr (DYN_MODE == 0u) {
            h0 = static_head;
            h1 = static_head;
        } else if constexpr (DYN_MODE == 1u) {
            if constexpr (FULL_TILE) {
                h0 = w_head * __ldg(row_scales + r_a);
                h1 = w_head * __ldg(row_scales + r_a + 8u);
            } else {
                h0 = w_head * ((r_a < m) ? __ldg(row_scales + r_a) : 0.0f);
                h1 = w_head * ((r_a + 8u < m) ? __ldg(row_scales + r_a + 8u) : 0.0f);
            }
        } else {
            h0 = dyn_sc ? (w_head * ((r_a < m) ? __ldg(row_scales + r_a) : 0.0f)) : static_head;
            h1 = dyn_sc ? (w_head * ((r_a + 8u < m) ? __ldg(row_scales + r_a + 8u) : 0.0f)) : static_head;
        }
        uint4 v0 = nv4_bf16_shfl_x4(
            tessera::prim::to_bf16x2(acc[j][0][0] * h0, acc[j][0][1] * h0),
            tessera::prim::to_bf16x2(acc[j][1][0] * h0, acc[j][1][1] * h0),
            tessera::prim::to_bf16x2(acc[j][2][0] * h0, acc[j][2][1] * h0),
            tessera::prim::to_bf16x2(acc[j][3][0] * h0, acc[j][3][1] * h0), q);
        if (FULL_TILE || (r_a < m && c_ok)) {
            nv4_st_cs_u4(reinterpret_cast<uint4*>(y16 + r_a * nt + cc), v0);
        }
        uint4 v1 = nv4_bf16_shfl_x4(
            tessera::prim::to_bf16x2(acc[j][0][2] * h1, acc[j][0][3] * h1),
            tessera::prim::to_bf16x2(acc[j][1][2] * h1, acc[j][1][3] * h1),
            tessera::prim::to_bf16x2(acc[j][2][2] * h1, acc[j][2][3] * h1),
            tessera::prim::to_bf16x2(acc[j][3][2] * h1, acc[j][3][3] * h1), q);
        if (FULL_TILE || (r_a + 8u < m && c_ok)) {
            nv4_st_cs_u4(reinterpret_cast<uint4*>(y16 + (r_a + 8u) * nt + cc), v1);
        }
    }
}

// DYN_MODE: 0 static, 1 dynamic, 2 runtime.
template <u32 MI, u32 EPI_STRIDE, bool FULL_TILE, u32 DYN_MODE, bool DUAL_ROW>
TESSERA_FN void nv4_epi_bf16_vec(
    const float (&acc)[MI][4][4], u16* y16, u32 (*my_epi)[EPI_STRIDE],
    u64 r0_base, u64 c0_base, u32 m, u32 nt,
    float w_head, float static_head, bool dyn_sc, const float* row_scales,
    u32 r, u32 q, u32 lane) {
    u32 er = lane >> 2u;
    u32 ec = lane & 3u;
#pragma unroll
    for (u32 j = 0u; j < MI; j++) {
        u64 r_a = r0_base + j * 16u + r;
        float h0, h1;
        if constexpr (DYN_MODE == 0u) {
            h0 = static_head;
            h1 = static_head;
        } else if constexpr (DYN_MODE == 1u) {
            if constexpr (FULL_TILE) {
                h0 = w_head * __ldg(row_scales + r_a);
                h1 = w_head * __ldg(row_scales + r_a + 8u);
            } else {
                h0 = w_head * ((r_a < m) ? __ldg(row_scales + r_a) : 0.0f);
                h1 = w_head * ((r_a + 8u < m) ? __ldg(row_scales + r_a + 8u) : 0.0f);
            }
        } else {
            h0 = dyn_sc ? (w_head * ((r_a < m) ? __ldg(row_scales + r_a) : 0.0f)) : static_head;
            h1 = dyn_sc ? (w_head * ((r_a + 8u < m) ? __ldg(row_scales + r_a + 8u) : 0.0f)) : static_head;
        }
        u64 rr0 = r0_base + j * 16u + er;
        u64 cc = c0_base + (ec << 3u);
        if constexpr (DUAL_ROW) {
#pragma unroll
            for (u32 nt_i = 0u; nt_i < 4u; nt_i++) {
                u32 lc = nt_i * 4u + q;
                my_epi[r][lc]      = tessera::prim::to_bf16x2(acc[j][nt_i][0] * h0, acc[j][nt_i][1] * h0);
                my_epi[r + 8u][lc] = tessera::prim::to_bf16x2(acc[j][nt_i][2] * h1, acc[j][nt_i][3] * h1);
            }
            __syncwarp();
            if (FULL_TILE || (rr0 < m && cc + 7u < nt)) {
                nv4_st_cs_u4(reinterpret_cast<uint4*>(y16 + rr0 * nt + cc),
                             *reinterpret_cast<const uint4*>(&my_epi[er][ec << 2u]));
            }
            if (FULL_TILE || (rr0 + 8u < m && cc + 7u < nt)) {
                nv4_st_cs_u4(reinterpret_cast<uint4*>(y16 + (rr0 + 8u) * nt + cc),
                             *reinterpret_cast<const uint4*>(&my_epi[er + 8u][ec << 2u]));
            }
            __syncwarp();
        } else {
#pragma unroll
            for (u32 nt_i = 0u; nt_i < 4u; nt_i++) {
                my_epi[r][nt_i * 4u + q] = tessera::prim::to_bf16x2(
                    acc[j][nt_i][0] * h0, acc[j][nt_i][1] * h0);
            }
            __syncwarp();
            if (FULL_TILE || (rr0 < m && cc + 7u < nt)) {
                nv4_st_cs_u4(reinterpret_cast<uint4*>(y16 + rr0 * nt + cc),
                             *reinterpret_cast<const uint4*>(&my_epi[er][ec << 2u]));
            }
            __syncwarp();
#pragma unroll
            for (u32 nt_i = 0u; nt_i < 4u; nt_i++) {
                my_epi[r][nt_i * 4u + q] = tessera::prim::to_bf16x2(
                    acc[j][nt_i][2] * h1, acc[j][nt_i][3] * h1);
            }
            __syncwarp();
            if (FULL_TILE || (rr0 + 8u < m && cc + 7u < nt)) {
                nv4_st_cs_u4(reinterpret_cast<uint4*>(y16 + (rr0 + 8u) * nt + cc),
                             *reinterpret_cast<const uint4*>(&my_epi[er][ec << 2u]));
            }
            __syncwarp();
        }
    }
}

template <u32 MI>
TESSERA_FN void nv4_epi_scalar(
    const float (&acc)[MI][4][4], u8* yt, u64 r0_base, u64 c0_base,
    u32 m, u32 nt, u32 flags, float w_head, float static_head,
    bool dyn_sc, const float* row_scales, u32 r, u32 q) {
#pragma unroll
    for (u32 j = 0u; j < MI; j++) {
        u64 r_a = r0_base + j * 16u + r;
        float h0 = dyn_sc ? (w_head * ((r_a < m) ? __ldg(row_scales + r_a) : 0.0f)) : static_head;
        float h1 = dyn_sc ? (w_head * ((r_a + 8u < m) ? __ldg(row_scales + r_a + 8u) : 0.0f)) : static_head;
#pragma unroll
        for (u32 nt_i = 0u; nt_i < 4u; nt_i++) {
            u64 cc = c0_base + nt_i * 8u + q * 2u;
            if (cc >= nt) continue;
            if (r_a < m) {
                nv4_store_pair<true>(yt, r_a * nt + cc,
                                     acc[j][nt_i][0] * h0, acc[j][nt_i][1] * h0,
                                     cc + 1u < nt, flags);
            }
            if (r_a + 8u < m) {
                nv4_store_pair<true>(yt, (r_a + 8u) * nt + cc,
                                     acc[j][nt_i][2] * h1, acc[j][nt_i][3] * h1,
                                     cc + 1u < nt, flags);
            }
        }
    }
}

} // namespace

#endif
#endif
