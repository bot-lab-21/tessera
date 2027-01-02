// Blackwell 64-head/CTA MXFP8 DualAttend kernels for NVFP4 KV.
#if defined(TESSERA_CUDA)

namespace {

constexpr u32 DA64_THREADS = DA_THREADS;
constexpr u32 DA64_SMEM_B = 71u * 1024u;
constexpr u32 DA64_W16_THREADS = 512u;
constexpr u32 DA64_W16_SMEM_B = 92u * 1024u;
#ifndef DA64_MIN_BLOCKS
#define DA64_MIN_BLOCKS 1
#endif

struct alignas(128) DaMx8Smem64 {
    u8 q[64u][DA_D];
    u8 nope[1u][32u][DA_D];
    u32 raw[2u][32u][76u];
    u16 p8[4u][16u][16u];
    float red[4u][16u][2u];
    alignas(16) u8 kv_sc[16u];
    u8 q_sc[64u][16u];
    u8 valid_b[2u][32u];
};
static_assert(sizeof(DaMx8Smem64) <= DA64_SMEM_B, "da64 smem");

struct alignas(128) DaMx8Smem64W16 {
    u8 q[64u][DA_D];
    u8 nope[2u][32u][DA_D];
    u32 raw[64u][76u];
    u16 p8[4u][16u][32u];
    alignas(16) float red[4u][16u][4u];
    alignas(16) u8 kv_sc[2u][16u];
    u8 q_sc[64u][16u];
    u8 valid_b[2u][64u];
    alignas(16) u64 rp_next[64u];
    alignas(16) u32 ids_buf[64u];
};
static_assert(sizeof(DaMx8Smem64W16) <= DA64_W16_SMEM_B, "da64 w16 smem");

struct DaRopeArgs {
    const void *cos_buf, *sin_buf;
    u32 flags, cos_off;
};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

TESSERA_FN float da64_ld_cs1(const void* p, u64 off, u32 bf16) {
    return bf16 ? __uint_as_float(u32(static_cast<const u16*>(p)[off]) << 16u)
                : static_cast<const float*>(p)[off];
}

TESSERA_FN void da64_ldm4(u32 d[4], u32 addr, u32 off) {
    if (off == 0u) attn_ldm_x4_s<0u>(d, addr);
    else if (off == 128u) attn_ldm_x4_s<128u>(d, addr);
    else if (off == 256u) attn_ldm_x4_s<256u>(d, addr);
    else asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4+384];"
                      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
}

TESSERA_FN float2 da64_ld_cs2(const void* p, u64 off, u32 bf16) {
    if (bf16 != 0u) {
        u32 raw = *reinterpret_cast<const u32*>(static_cast<const u16*>(p) + off);
        return make_float2(__uint_as_float(raw << 16u), __uint_as_float(raw & 0xFFFF0000u));
    }
    return *reinterpret_cast<const float2*>(static_cast<const float*>(p) + off);
}

TESSERA_FN float4 da64_rot4(float4 v, float2 c, float2 s, float sign) {
    return make_float4(
        fmaf(sign * s.x, v.y, v.x * c.x), fmaf(-sign * s.x, v.x, v.y * c.x),
        fmaf(sign * s.y, v.w, v.z * c.y), fmaf(-sign * s.y, v.z, v.w * c.y));
}

TESSERA_FN void da64_ldm_b8t(u32 d[4], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8 {%0,%1,%2,%3}, [%4];"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
}
TESSERA_FN float4 da64_rot_o4(
    const DaRopeArgs& rp, u64 cs_row, u32 po, u32 c_b, u32 s_b, float4 v) {
    float2 co = make_float2(da64_ld_cs1(rp.cos_buf, cs_row + po, c_b),
                            da64_ld_cs1(rp.cos_buf, cs_row + po + 4u, c_b));
    float2 so = make_float2(da64_ld_cs1(rp.sin_buf, cs_row + po, s_b),
                            da64_ld_cs1(rp.sin_buf, cs_row + po + 4u, s_b));
    return da64_rot4(v, co, so, 1.0f);
}
TESSERA_FN void da64_st_bf4(void* out, u64 base, u32 d0, u32 t, float4 v) {
    u32 p0 = mma::f32x2_to_bf16x2(v.x, v.y), p1 = mma::f32x2_to_bf16x2(v.z, v.w);
    u32 peer = __shfl_xor_sync(0xFFFFFFFFu, (t & 1u) ? p0 : p1, 1u, 4);
    u32 off = ((t & 1u) << 3u) | ((t & 2u) << 1u);
    *reinterpret_cast<uint2*>(static_cast<u16*>(out) + base + d0 + off) =
        (t & 1u) ? make_uint2(peer, p1) : make_uint2(p0, peer);
}
TESSERA_FN u32 da64_bmax2(u32 a, u32 b) {
    u32 r;
    asm("max.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
TESSERA_FN float da64_bf16_max(uint4 rw) {
    u32 m0 = da64_bmax2(rw.x & 0x7FFF7FFFu, rw.y & 0x7FFF7FFFu);
    u32 m1 = da64_bmax2(rw.z & 0x7FFF7FFFu, rw.w & 0x7FFF7FFFu);
    u32 m2 = da64_bmax2(m0, m1);
    return fmaxf(__uint_as_float(m2 << 16u), __uint_as_float(m2 & 0xFFFF0000u));
}
TESSERA_FN float da64_f4_max(float4 a, float4 b) {
    float m0 = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
    float m1 = fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w)));
    return fmaxf(m0, m1);
}
TESSERA_FN u32 da64_quad_scale(float mx, float& inv) {
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1u, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2u, 4));
    return mma::mx_scale(mx, inv);
}
TESSERA_FN void da64_st_fp8x2(u8* dst, u32 d0, u32 t, float4 va, float4 vb, float qi, u64 o_pol) {
    u32 pa0 = mma::f2_e4m3x2(va.x * qi, va.y * qi), pa1 = mma::f2_e4m3x2(va.z * qi, va.w * qi);
    u32 pb0 = mma::f2_e4m3x2(vb.x * qi, vb.y * qi), pb1 = mma::f2_e4m3x2(vb.z * qi, vb.w * qi);
    bool odd = (t & 1u) != 0u;
    u32 pea = __shfl_xor_sync(0xFFFFFFFFu, odd ? pa0 : pa1, 1u, 4);
    u32 peb = __shfl_xor_sync(0xFFFFFFFFu, odd ? pb0 : pb1, 1u, 4);
    u32 wa = odd ? (pea | (pa1 << 16u)) : (pa0 | (pea << 16u));
    u32 wb = odd ? (peb | (pb1 << 16u)) : (pb0 | (peb << 16u));
    bool hi2 = (t & 2u) != 0u;
    u32 peer = __shfl_xor_sync(0xFFFFFFFFu, hi2 ? wa : wb, 2u, 4);
    u32 v0 = hi2 ? peer : wa, v1 = hi2 ? wb : peer;
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                 :: "l"(dst + d0 + (t << 3u)), "r"(v0), "r"(v1), "l"(o_pol) : "memory");
}

template <u32 HPW, typename Smem>
TESSERA_FN void da64_quant_q(
    const DaArgs& a, const DaRopeArgs& rp, Smem& sm, u32 row, u32 h0,
    u32 warp, u32 g, u32 t) {
    u64 qb = u64(row) * a.heads * u64(DA_D);
    bool fuse_q = (rp.flags & 1u) != 0u, q_bf16 = (a.q_fmt == 1u);
    u32 c_bf16 = (rp.flags >> 2u) & 1u, s_bf16 = (rp.flags >> 3u) & 1u;
    u64 cs_row = u64(rp.cos_off + row) * 32ull;
    float2 q_ca = make_float2(1.0f, 1.0f), q_sa = make_float2(0.0f, 0.0f);
    float2 q_cb = q_ca, q_sb = q_sa;
    if (fuse_q && g >= 6u) {
        u32 pa = ((g - 6u) << 4u) + (t << 2u);
        q_ca = da64_ld_cs2(rp.cos_buf, cs_row + pa, c_bf16); q_sa = da64_ld_cs2(rp.sin_buf, cs_row + pa, s_bf16);
        q_cb = da64_ld_cs2(rp.cos_buf, cs_row + pa + 2u, c_bf16); q_sb = da64_ld_cs2(rp.sin_buf, cs_row + pa + 2u, s_bf16);
    }
    const u16* q_u16 = static_cast<const u16*>(a.q);
    if constexpr (HPW <= 4u) {
        if (q_bf16) {
            u64 q_pol;
            asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(q_pol));
            auto ld_q4_ev = [&](const void* p) -> uint4 {
                uint4 v;
                asm("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                    : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(q_pol));
                return v;
            };
            uint4 rw[HPW][2];
            u32 off0 = (g << 5u) + (t << 3u), off1 = ((8u + g) << 5u) + (t << 3u);
#pragma unroll
            for (u32 hi = 0u; hi < HPW; hi++) {
                u64 qr = qb + u64(h0 + warp * HPW + hi) * u64(DA_D);
                rw[hi][0] = ld_q4_ev(q_u16 + qr + off0);
                rw[hi][1] = ld_q4_ev(q_u16 + qr + off1);
            }
            bool rot1 = fuse_q && (g >= 6u);
#pragma unroll
            for (u32 hi = 0u; hi < HPW; hi++) {
                u32 lh = warp * HPW + hi, h7 = lh & 7u;
#pragma unroll
                for (u32 half = 0u; half < 2u; half++) {
                    u32 st = (half << 3u) + g, ch0 = st << 1u;
                    uint4 r = rw[hi][half];
                    float4 va = make_float4(__uint_as_float(r.x << 16u), __uint_as_float(r.x & 0xFFFF0000u),
                                            __uint_as_float(r.y << 16u), __uint_as_float(r.y & 0xFFFF0000u));
                    float4 vb = make_float4(__uint_as_float(r.z << 16u), __uint_as_float(r.z & 0xFFFF0000u),
                                            __uint_as_float(r.w << 16u), __uint_as_float(r.w & 0xFFFF0000u));
                    float mx;
                    if (half == 1u && rot1) {
                        va = da64_rot4(va, q_ca, q_sa, -1.0f); vb = da64_rot4(vb, q_cb, q_sb, -1.0f);
                        mx = da64_f4_max(va, vb);
                    } else {
                        mx = da64_bf16_max(r);
                    }
                    float inv;
                    u32 sc = da64_quad_scale(mx, inv);
                    u32 dst_o = (((ch0 | (t >> 1u)) ^ h7) << 4u) + ((t & 1u) << 3u);
                    *reinterpret_cast<uint2*>(&sm.q[lh][dst_o]) = make_uint2(mla_pack4_fp8(va, inv), mla_pack4_fp8(vb, inv));
                    if (t == 0u) sm.q_sc[lh][st] = u8(sc);
                }
            }
            attn_cp_wait0();
            prim::block_sync();
            return;
        }
    }
#pragma unroll
    for (u32 hi = 0u; hi < HPW; hi++) {
        u32 lh = warp * HPW + hi, h7 = lh & 7u;
        u64 qr = qb + u64(h0 + lh) * u64(DA_D);
#pragma unroll
        for (u32 half = 0u; half < 2u; half++) {
            u32 st = (half << 3u) + g, off = (st << 5u) + (t << 3u), ch0 = st << 1u;
            float4 va, vb;
            float mx;
            if (q_bf16) {
                uint4 rw = *reinterpret_cast<const uint4*>(q_u16 + qr + off);
                va = make_float4(__uint_as_float(rw.x << 16u), __uint_as_float(rw.x & 0xFFFF0000u),
                                 __uint_as_float(rw.y << 16u), __uint_as_float(rw.y & 0xFFFF0000u));
                vb = make_float4(__uint_as_float(rw.z << 16u), __uint_as_float(rw.z & 0xFFFF0000u),
                                 __uint_as_float(rw.w << 16u), __uint_as_float(rw.w & 0xFFFF0000u));
                if (fuse_q && half == 1u && g >= 6u) {
                    va = da64_rot4(va, q_ca, q_sa, -1.0f); vb = da64_rot4(vb, q_cb, q_sb, -1.0f);
                    mx = da64_f4_max(va, vb);
                } else {
                    mx = da64_bf16_max(rw);
                }
            } else {
                va = da_ld_q4(a.q, qr + off, a.q_fmt); vb = da_ld_q4(a.q, qr + off + 4u, a.q_fmt);
                if (fuse_q && half == 1u && g >= 6u) {
                    va = da64_rot4(va, q_ca, q_sa, -1.0f); vb = da64_rot4(vb, q_cb, q_sb, -1.0f);
                }
                mx = da64_f4_max(va, vb);
            }
            float inv;
            u32 sc = da64_quad_scale(mx, inv);
            u32 dst_o = (((ch0 | (t >> 1u)) ^ h7) << 4u) + ((t & 1u) << 3u);
            *reinterpret_cast<uint2*>(&sm.q[lh][dst_o]) = make_uint2(mla_pack4_fp8(va, inv), mla_pack4_fp8(vb, inv));
            if (t == 0u) sm.q_sc[lh][st] = u8(sc);
        }
    }
    if constexpr (HPW <= 4u) attn_cp_wait0();
    prim::block_sync();
}

template <u32 NT_LIM>
TESSERA_FN void da64_rescale_o(float (&o)[NT_LIM][4], float c0, float c1) {
    if (__any_sync(0xFFFFFFFFu, c0 != 1.0f || c1 != 1.0f)) {
#pragma unroll
        for (u32 nt = 0u; nt < NT_LIM; nt++) {
            o[nt][0] *= c0; o[nt][1] *= c0; o[nt][2] *= c1; o[nt][3] *= c1;
        }
    }
}

template <u32 NT_LIM, u32 OFF>
TESSERA_FN void da64_rescale_o_half(float (&o)[NT_LIM][4], float c) {
    if (__any_sync(0xFFFFFFFFu, c != 1.0f)) {
#pragma unroll
        for (u32 nt = 0u; nt < NT_LIM; nt++) {
            o[nt][OFF] *= c; o[nt][OFF + 1u] *= c;
        }
    }
}

TESSERA_FN u32 da64_kv_sc4(const DaMx8Smem64& sm, u32, u32 idx) { return *reinterpret_cast<const u32*>(&sm.kv_sc[idx]); }
TESSERA_FN u32 da64_kv_sc4(const DaMx8Smem64W16& sm, u32 half, u32 idx) { return *reinterpret_cast<const u32*>(&sm.kv_sc[half][idx]); }

template <u32 NT_LIM, u32 P_OFF, u32 HALF, typename Smem>
TESSERA_FN void da64_pv_mma_k32(
    const Smem& sm, float (&o)[NT_LIM][4], u32 hg, u32 g, u32 t,
    u32 sb0, u32 vr7_16, u32 v_base_d, u32 sa, bool sb_hi2 = false) {
    u32 pa[4] = {
        *reinterpret_cast<const u32*>(&sm.p8[hg][g][P_OFF + (t << 1u)]),
        *reinterpret_cast<const u32*>(&sm.p8[hg][g + 8u][P_OFF + (t << 1u)]),
        *reinterpret_cast<const u32*>(&sm.p8[hg][g][P_OFF + 8u + (t << 1u)]),
        *reinterpret_cast<const u32*>(&sm.p8[hg][g + 8u][P_OFF + 8u + (t << 1u)]),
    };
    u32 vb_lo = da64_kv_sc4(sm, HALF, sb0);
    if constexpr (NT_LIM == 8u) { if (sb_hi2) vb_lo >>= 16u; }
    u32 vb_hi = (NT_LIM > 16u) ? da64_kv_sc4(sm, HALF, sb0 + 4u) : 0u;
    u32 raw[4], raw_n[4];
    da64_ldm_b8t(raw, v_base_d + vr7_16);
#pragma unroll
    for (u32 nt = 0u; nt < NT_LIM; nt += 2u) {
        if (nt + 2u < NT_LIM) {
            u32 nxt = nt + 2u, addr = v_base_d + ((nxt & 16u) << 3u) + (((nxt & 14u) << 3u) ^ vr7_16);
            da64_ldm_b8t(raw_n, addr);
        }
        u32 vb = (nt < 16u) ? vb_lo : vb_hi;
        u32 b0[2] = {raw[0], raw[2]}, b1[2] = {raw[1], raw[3]};
        mma::mma_mx8(o[nt], pa, b0, sa, vb, u16(HALF), u16((nt >> 2u) & 3u));
        mma::mma_mx8(o[nt + 1u], pa, b1, sa, vb, u16(HALF), u16((nt >> 2u) & 3u));
        if (nt + 2u < NT_LIM) { raw[0] = raw_n[0]; raw[1] = raw_n[1]; raw[2] = raw_n[2]; raw[3] = raw_n[3]; }
    }
}

template <u32 NT_LIM>
TESSERA_FN void da64_store_o(
    const DaArgs& a, const DaRopeArgs& rp, const float (&o)[NT_LIM][4], u32 row, u32 h0,
    u32 gh0, u32 g, u32 t, u32 sw, u32 sp, u32 d_base, float old_m0, float old_m1,
    float tot_l0, float tot_l1) {
    TESSERA_PDL_GO();
    u32 ofmt = (a.splits == 1u) ? a.out_fmt : 0u;
    u64 l0 = u64(row) * a.heads + h0 + gh0 + g, l1 = l0 + 8u;
    if (a.splits > 1u && sw == 0u && t == 0u) {
        u64 pb0 = (l0 * a.splits + sp) * u64(DA_STRIDE), pb1 = (l1 * a.splits + sp) * u64(DA_STRIDE);
        da_st_f(a.out, pb0 + DA_D, old_m0, 0u); da_st_f(a.out, pb0 + DA_D + 1u, tot_l0, 0u);
        da_st_f(a.out, pb1 + DA_D, old_m1, 0u); da_st_f(a.out, pb1 + DA_D + 1u, tot_l1, 0u);
    }
    float inv0 = (a.splits == 1u && da_live(tot_l0)) ? (1.0f / tot_l0) : 1.0f;
    float inv1 = (a.splits == 1u && da_live(tot_l1)) ? (1.0f / tot_l1) : 1.0f;
    u64 ob0 = (a.splits == 1u) ? (l0 * DA_D) : ((l0 * a.splits + sp) * DA_STRIDE);
    u64 ob1 = (a.splits == 1u) ? (l1 * DA_D) : ((l1 * a.splits + sp) * DA_STRIDE);
    bool fuse_o = (rp.flags & 2u) != 0u;
    u32 c_bf16 = (rp.flags >> 2u) & 1u, s_bf16 = (rp.flags >> 3u) & 1u;
    u64 cs_row = u64(rp.cos_off + row) * 32ull;
#pragma unroll
    for (u32 nt = 0u; nt < NT_LIM; nt += 2u) {
        u32 d0 = d_base + nt * 8u, c0 = d0 + (t << 1u);
        float4 vo0 = make_float4(o[nt][0] * inv0, o[nt][1] * inv0, o[nt + 1u][0] * inv0, o[nt + 1u][1] * inv0);
        float4 vo1 = make_float4(o[nt][2] * inv1, o[nt][3] * inv1, o[nt + 1u][2] * inv1, o[nt + 1u][3] * inv1);
        if (fuse_o && d0 >= 448u) {
            u32 po = ((d0 - 448u) >> 1u) + t;
            vo0 = da64_rot_o4(rp, cs_row, po, c_bf16, s_bf16, vo0);
            vo1 = da64_rot_o4(rp, cs_row, po, c_bf16, s_bf16, vo1);
        }
        if (ofmt == 1u) { da64_st_bf4(a.out, ob0, d0, t, vo0); da64_st_bf4(a.out, ob1, d0, t, vo1); }
        else {
            da_st2(a.out, ob0 + c0, vo0.x, vo0.y, ofmt); da_st2(a.out, ob0 + c0 + 8u, vo0.z, vo0.w, ofmt);
            da_st2(a.out, ob1 + c0, vo1.x, vo1.y, ofmt); da_st2(a.out, ob1 + c0 + 8u, vo1.z, vo1.w, ofmt);
        }
    }
}

template <u32 NTH, u32 HEADS = 64u>
TESSERA_FN void da64_zero_mx8(const DaArgs& a, u32 row, u32 h0, u32 tid) {
    u8* row_p = static_cast<u8*>(a.out) + u64(row) * u64(a.heads) * 528ull;
    u32* d_p = reinterpret_cast<u32*>(row_p + u64(h0) * 512ull);
    for (u32 i = tid; i < HEADS * 128u; i += NTH) d_p[i] = 0u;
    u32* s_p = reinterpret_cast<u32*>(row_p + u64(a.heads) * 512ull + u64(h0) * 16ull);
    for (u32 i = tid; i < HEADS * 4u; i += NTH) s_p[i] = 0x7F7F7F7Fu;
}

template <u32 NT_LIM>
TESSERA_FN void da64_store_o_mx8(
    const DaArgs& a, const DaRopeArgs& rp, const float (&o)[NT_LIM][4], u32 row, u32 h0,
    u32 gh0, u32 g, u32 t, u32 sw, u32 d_base, float tot_l0, float tot_l1) {
    TESSERA_PDL_GO();
    float inv0 = da_live(tot_l0) ? (1.0f / tot_l0) : 1.0f;
    float inv1 = da_live(tot_l1) ? (1.0f / tot_l1) : 1.0f;
    u8* row_p = static_cast<u8*>(a.out) + u64(row) * u64(a.heads) * 528ull;
    u32 lh0 = h0 + gh0 + g, lh1 = lh0 + 8u;
    u8 *d0_p = row_p + u64(lh0) * 512ull, *d1_p = row_p + u64(lh1) * 512ull;
    bool fuse_o = (rp.flags & 2u) != 0u;
    u32 c_bf16 = (rp.flags >> 2u) & 1u, s_bf16 = (rp.flags >> 3u) & 1u;
    u64 cs_row = u64(rp.cos_off + row) * 32ull;
    u64 o_pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(o_pol));
    constexpr u32 SC_WORDS = (NT_LIM >= 16u) ? (NT_LIM >> 4u) : 1u;
    u32 sc0_pk[SC_WORDS] = {}, sc1_pk[SC_WORDS] = {};
#pragma unroll
    for (u32 bi = 0u; bi < (NT_LIM >> 2u); bi++) {
        u32 nt = bi << 2u, d0 = d_base + nt * 8u;
        bool do_rot = fuse_o && (d0 >= 448u);
        float2 ca = make_float2(1.0f, 1.0f), sa = make_float2(0.0f, 0.0f);
        float2 cb = ca, sb = sa;
        if (do_rot) {
            u32 po = ((d0 - 448u) >> 1u) + t;
            ca = make_float2(da64_ld_cs1(rp.cos_buf, cs_row + po, c_bf16),
                             da64_ld_cs1(rp.cos_buf, cs_row + po + 4u, c_bf16));
            sa = make_float2(da64_ld_cs1(rp.sin_buf, cs_row + po, s_bf16),
                             da64_ld_cs1(rp.sin_buf, cs_row + po + 4u, s_bf16));
            cb = make_float2(da64_ld_cs1(rp.cos_buf, cs_row + po + 8u, c_bf16),
                             da64_ld_cs1(rp.cos_buf, cs_row + po + 12u, c_bf16));
            sb = make_float2(da64_ld_cs1(rp.sin_buf, cs_row + po + 8u, s_bf16),
                             da64_ld_cs1(rp.sin_buf, cs_row + po + 12u, s_bf16));
        }
        auto rot_st = [&](u8* dp, float4 va, float4 vb) -> u32 {
            if (do_rot) {
                va = da64_rot4(va, ca, sa, 1.0f);
                vb = da64_rot4(vb, cb, sb, 1.0f);
            }
            float qi;
            u32 s = mla_max4_scale(va, vb, qi) & 0xFFu;
            da64_st_fp8x2(dp, d0, t, va, vb, qi, o_pol);
            return s;
        };
        u32 s0 = rot_st(
            d0_p, make_float4(o[nt][0] * inv0, o[nt][1] * inv0, o[nt + 1u][0] * inv0, o[nt + 1u][1] * inv0),
            make_float4(o[nt + 2u][0] * inv0, o[nt + 2u][1] * inv0, o[nt + 3u][0] * inv0, o[nt + 3u][1] * inv0));
        u32 s1 = rot_st(
            d1_p, make_float4(o[nt][2] * inv1, o[nt][3] * inv1, o[nt + 1u][2] * inv1, o[nt + 1u][3] * inv1),
            make_float4(o[nt + 2u][2] * inv1, o[nt + 2u][3] * inv1, o[nt + 3u][2] * inv1, o[nt + 3u][3] * inv1));
        sc0_pk[bi >> 2u] |= s0 << ((bi & 3u) << 3u);
        sc1_pk[bi >> 2u] |= s1 << ((bi & 3u) << 3u);
    }
    if (t == 0u) {
        u8* s0_b = row_p + u64(a.heads) * 512ull + u64(lh0) * 16ull;
        u8* s1_b = row_p + u64(a.heads) * 512ull + u64(lh1) * 16ull;
        if constexpr (NT_LIM == 8u) {
            u32 off = sw << 1u;
            asm volatile("st.global.L2::cache_hint.u16 [%0], %1, %2;"
                         :: "l"(s0_b + off), "h"(u16(sc0_pk[0])), "l"(o_pol) : "memory");
            asm volatile("st.global.L2::cache_hint.u16 [%0], %1, %2;"
                         :: "l"(s1_b + off), "h"(u16(sc1_pk[0])), "l"(o_pol) : "memory");
        } else {
            u32 *s0_p = reinterpret_cast<u32*>(s0_b), *s1_p = reinterpret_cast<u32*>(s1_b);
            u32 sw_w = sw * (NT_LIM >> 4u);
#pragma unroll
            for (u32 w = 0u; w < (NT_LIM >> 4u); w++) {
                asm volatile("st.global.L2::cache_hint.u32 [%0], %1, %2;"
                             :: "l"(s0_p + sw_w + w), "r"(sc0_pk[w]), "l"(o_pol) : "memory");
                asm volatile("st.global.L2::cache_hint.u32 [%0], %1, %2;"
                             :: "l"(s1_p + sw_w + w), "r"(sc1_pk[w]), "l"(o_pol) : "memory");
            }
        }
    }
}

TESSERA_FN void da_bar64(u32 hg) { asm volatile("bar.sync %0, 64;" :: "r"(hg + 1u) : "memory"); }
TESSERA_FN void da_bar128(u32 hg) { asm volatile("bar.sync %0, 128;" :: "r"(hg + 1u) : "memory"); }

struct Da64State {
    u32 sp, h0, row, s, lo, n_swa, klen, ks, ke;
    u32 q_sa[4], q_base_s, v_base_s, has_o;
    float old_m0, old_m1, old_l0, old_l1;
};

template <u32 HB_SHIFT = 6u>
TESSERA_FN bool da64_init_row(const DaArgs& a, Da64State& st, bool& in_bounds) {
    u32 hb_cnt = a.heads >> HB_SHIFT;
    st.sp = blockIdx.x % a.splits;
    u32 rh = blockIdx.x / a.splits;
    st.h0 = (rh % hb_cnt) << HB_SHIFT;
    st.row = rh / hb_cnt;
    u32 limit = (a.ragged != 0u) ? a.rows : (a.seqs * a.live_ctx);
    in_bounds = (st.row < limit);
    if (!in_bounds) return false;
    st.s = (a.ragged != 0u) ? a.slots[st.row] : (st.row / a.live_ctx);
    u32 p = (a.ragged != 0u) ? a.positions[st.row] : (st.row % a.live_ctx);
    bool valid_row = (a.ragged == 0u) || (st.s < a.seqs && p < a.live_ctx);
    st.lo = (valid_row && p + 1u > a.window) ? (p + 1u - a.window) : 0u;
    st.n_swa = valid_row ? (p + 1u - st.lo) : 0u;
    st.klen = valid_row ? ((p + 1u) / a.ratio) : 0u;
    u32 eff_topk = (st.klen == 0u) ? 0u : ((a.packed_ids != 0u) ? min(a.topk, st.klen) : a.topk);
    st.ks = 0u; st.ke = 0u;
    da_span(valid_row ? (st.n_swa + eff_topk) : 0u, a.splits, st.sp, st.ks, st.ke);
    return valid_row && (st.ks < st.ke);
}

template <u32 HPW, typename Smem>
TESSERA_FN void da64_prep_q_sinks(
    const DaArgs& a, const DaRopeArgs& rp, Smem& sm, Da64State& st,
    u32 gh0, u32 warp, u32 lane, u32 g, u32 t, u32 sw) {
    da64_quant_q<HPW>(a, rp, sm, st.row, st.h0, warp, g, t);
    const u32* qsc_p = reinterpret_cast<const u32*>(&sm.q_sc[gh0 + g + ((lane & 1u) << 3u)][0]);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) st.q_sa[i] = qsc_p[i];
    float sv0 = (a.splits == 1u) ? a.sinks[st.h0 + gh0 + g] : attn_neg_inf();
    float sv1 = (a.splits == 1u) ? a.sinks[st.h0 + gh0 + g + 8u] : attn_neg_inf();
    bool h0 = (a.splits == 1u) && !da_ninf(sv0);
    bool h1 = (a.splits == 1u) && !da_ninf(sv1);
    st.has_o = (h0 ? 1u : 0u) | (h1 ? 2u : 0u);
    st.old_m0 = h0 ? (sv0 * DA_LOG2E) : attn_neg_inf();
    st.old_m1 = h1 ? (sv1 * DA_LOG2E) : attn_neg_inf();
    st.old_l0 = (sw == 0u && h0) ? 1.0f : 0.0f;
    st.old_l1 = (sw == 0u && h1) ? 1.0f : 0.0f;
    st.q_base_s = u32(__cvta_generic_to_shared(&sm.q[gh0 + (lane & 15u)][0]));
    st.v_base_s = u32(__cvta_generic_to_shared(&sm.nope[0][lane][0]));
}

TESSERA_FN void da64_softmax_rescale(
    float mx0, float mx1, Da64State& st,
    float& c0, float& c1, float& pinv0, float& pinv1, u32& psc0, u32& psc1) {
    float nm0 = fmaxf(st.old_m0, mx0), nm1 = fmaxf(st.old_m1, mx1);
    c0 = (st.has_o & 1u) ? ((nm0 > st.old_m0) ? attn_exp2(st.old_m0 - nm0) : 1.0f) : 0.0f;
    c1 = (st.has_o & 2u) ? ((nm1 > st.old_m1) ? attn_exp2(st.old_m1 - nm1) : 1.0f) : 0.0f;
    st.has_o |= ((mx0 > attn_neg_inf()) ? 1u : 0u) | ((mx1 > attn_neg_inf()) ? 2u : 0u);
    st.old_m0 = nm0; st.old_m1 = nm1;
    psc0 = mma::mx_scale((mx0 >= nm0) ? 1.0f : attn_exp2(mx0 - nm0), pinv0);
    psc1 = mma::mx_scale((mx1 >= nm1) ? 1.0f : attn_exp2(mx1 - nm1), pinv1);
}

TESSERA_FN void da64_cp_async4(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 a = u32(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(a), "l"(src) : "memory");
#else
    *reinterpret_cast<u32*>(dst) = *reinterpret_cast<const u32*>(src);
#endif
}

template <u32 BK = 64u, typename Smem>
TESSERA_FN void da64_prefetch_ids_w16(
    Smem& sm, const DaArgs& a, const Da64State& st, u32 k0, u32 warp, u32 lane) {
    if (warp != 0u || k0 >= st.ke || k0 + BK <= st.n_swa) return;
    u64 id_base = u64(st.row) * u64(a.id_stride);
    if (k0 >= st.n_swa && k0 + BK <= st.ke) {
        const u32* p0 = a.ids + id_base + u64(k0 - st.n_swa);
        if ((reinterpret_cast<u64>(p0) & 15ull) == 0ull) {
            if (lane < (BK >> 2u)) attn_cp_async16(&sm.ids_buf[lane << 2u], p0 + (lane << 2u), 16u);
        } else {
            da64_cp_async4(&sm.ids_buf[lane], p0 + lane);
            if constexpr (BK == 64u) da64_cp_async4(&sm.ids_buf[32u + lane], p0 + 32u + lane);
        }
        return;
    }
    u32 k_lo = k0 + lane;
    if (k_lo >= st.n_swa && k_lo < st.ke) {
        da64_cp_async4(&sm.ids_buf[lane], a.ids + id_base + u64(k_lo - st.n_swa));
    }
    if constexpr (BK == 64u) {
        u32 k_hi = k0 + 32u + lane;
        if (k_hi >= st.n_swa && k_hi < st.ke) {
            da64_cp_async4(&sm.ids_buf[32u + lane], a.ids + id_base + u64(k_hi - st.n_swa));
        }
    }
}

TESSERA_FN u64 da64_swa_sr(const DaArgs& a, const Da64State& st, u32 t) {
    if (a.ragged == 0u) return u64(st.s) * u64(a.live_ctx) + u64(t);
    if (a.swa_mode == 0u) {
        u32 tm = (t < a.swa_stride) ? t : (t % a.swa_stride);
        return u64(st.s) * u64(a.swa_stride) + u64(tm);
    }
    if (a.swa_mode == 1u) return u64(t) * u64(a.seqs) + u64(st.s);
    if (a.swa_pshift == 0u) return u64(st.s) * u64(a.swa_stride) + u64(t);
    if (a.swa_pshift == 32u) {
        u32 tm = (t < a.swa_stride) ? t : (t % a.swa_stride);
        return u64(st.s) * u64(a.swa_stride) + u64(tm);
    }
    return kv_row_at(a.swa_pt, st.s, t, a.swa_stride, a.swa_pshift);
}

TESSERA_FN u64 da64_comp_cr(const DaArgs& a, const Da64State& st, u32 j) {
    u32 jr = j * a.ratio;
    if (a.ragged == 0u) return u64(st.s) * u64(a.live_ctx) + u64(jr + a.ratio - 1u);
    if (a.comp_pshift == 0u) return u64(st.s) * u64(a.comp_ctx) + u64(jr);
    if (a.comp_pshift == 32u) {
        u32 jm = (jr < a.comp_ctx) ? jr : (jr % a.comp_ctx);
        return u64(st.s) * u64(a.comp_ctx) + u64(jm);
    }
    u32 pe = __ldg(&a.comp_pt[u64(st.s) * u64(a.comp_ctx) + u64(jr >> a.comp_pshift)]);
    return (u64(pe & 0x3FFFFFFFu) << a.comp_pshift) | u64(jr & ((1u << a.comp_pshift) - 1u));
}

template <bool USE_SMEM_IDS, u32 BK = 64u, typename Smem>
TESSERA_FN void da64_resolve_w16_bk64(
    Smem& sm, const DaArgs& a, const Da64State& st,
    u32 k0, u32 warp, u32 lane, u32 vbuf) {
    u32 kt = (k0 < st.ke) ? min(st.ke - k0, BK) : 0u;
    if (lane >= 4u) return;
    u32 idx = (warp << 2u) + lane;
    if (kt == BK && k0 + BK <= st.n_swa) {
        u64 swa_rb = (u64(a.dim) >> 4u) * 9ull;
        u32 t0 = st.lo + k0;
        u64 sr;
        if (a.ragged != 0u && a.swa_stride >= BK
            && (a.swa_mode == 0u || (a.swa_mode >= 2u && a.swa_pshift == 32u))) {
            u32 t0_m = (t0 < a.swa_stride) ? t0 : (t0 % a.swa_stride);
            u32 tm = t0_m + idx;
            if (tm >= a.swa_stride) tm -= a.swa_stride;
            sr = u64(st.s) * u64(a.swa_stride) + u64(tm);
        } else {
            sr = da64_swa_sr(a, st, t0 + idx);
        }
        sm.valid_b[vbuf][idx] = 1u;
        sm.rp_next[idx] = reinterpret_cast<u64>(a.swa + sr * swa_rb);
        return;
    }
    if (kt == BK && k0 >= st.n_swa) {
        u32 j = USE_SMEM_IDS
            ? sm.ids_buf[idx]
            : __ldg(&a.ids[u64(st.row) * u64(a.id_stride) + u64(k0 - st.n_swa + idx)]);
        bool ok = j < st.klen;
        u64 rp = 0ull;
        if (ok) {
            u64 comp_rb = (u64((a.ragged != 0u) ? a.cd : a.dim) >> 4u) * 9ull;
            rp = reinterpret_cast<u64>(a.comp + da64_comp_cr(a, st, j) * comp_rb);
        }
        sm.valid_b[vbuf][idx] = ok ? 1u : 0u;
        sm.rp_next[idx] = rp;
        return;
    }
    bool ok = false;
    u64 rp = 0ull;
    if (idx < kt) {
        u32 k = k0 + idx;
        if (k < st.n_swa) {
            u64 swa_rb = (u64(a.dim) >> 4u) * 9ull;
            rp = reinterpret_cast<u64>(a.swa + da64_swa_sr(a, st, st.lo + k) * swa_rb);
            ok = true;
        } else {
            u32 j = USE_SMEM_IDS
                ? sm.ids_buf[idx]
                : __ldg(&a.ids[u64(st.row) * u64(a.id_stride) + u64(k - st.n_swa)]);
            if (j < st.klen) {
                u64 comp_rb = (u64((a.ragged != 0u) ? a.cd : a.dim) >> 4u) * 9ull;
                rp = reinterpret_cast<u64>(a.comp + da64_comp_cr(a, st, j) * comp_rb);
                ok = true;
            }
        }
    }
    sm.valid_b[vbuf][idx] = ok ? 1u : 0u;
    sm.rp_next[idx] = rp;
}

template <u32 BK = 64u, typename Smem>
TESSERA_FN void da64_issue_w16_bk64(
    Smem& sm, const DaArgs& a, const Da64State& st,
    u32 k_pref_ids, u32 warp, u32 lane) {
    u32 base_r = warp << 2u;
    if ((((u32(reinterpret_cast<u64>(a.swa)) | u32(reinterpret_cast<u64>(a.comp))) & 15u)
         | (a.cd & 255u)) == 0u) {
        u32 j0 = (lane >= 18u) ? 1u : 0u, c0 = (lane >= 18u) ? (lane - 18u) : lane;
        u32 j1 = (lane < 4u) ? 1u : ((lane < 22u) ? 2u : 3u);
        u32 c1 = (lane < 4u) ? (lane + 14u) : ((lane < 22u) ? (lane - 4u) : (lane - 22u));
        const u8* r0 = reinterpret_cast<const u8*>(sm.rp_next[base_r + j0]);
        const u8* r1 = reinterpret_cast<const u8*>(sm.rp_next[base_r + j1]);
        const u8* r2 = (lane < 8u) ? reinterpret_cast<const u8*>(sm.rp_next[base_r + 3u]) : nullptr;
        attn_cp_async16(&sm.raw[base_r + j0][c0 << 2u], r0 ? (r0 + (c0 << 4u)) : a.swa, r0 ? 16u : 0u);
        attn_cp_async16(&sm.raw[base_r + j1][c1 << 2u], r1 ? (r1 + (c1 << 4u)) : a.swa, r1 ? 16u : 0u);
        if (lane < 8u) {
            u32 c2 = lane + 10u;
            attn_cp_async16(&sm.raw[base_r + 3u][c2 << 2u], r2 ? (r2 + (c2 << 4u)) : a.swa, r2 ? 16u : 0u);
        }
    } else {
#pragma unroll 1
        for (u32 j = 0u; j < 4u; j++) {
            const u8* rj = reinterpret_cast<const u8*>(sm.rp_next[base_r + j]);
            u32* dst = sm.raw[base_r + j];
            if (!rj) {
                if (lane < 18u) attn_cp_async16(&dst[lane << 2u], a.swa, 0u);
            } else if ((reinterpret_cast<u64>(rj) & 15ull) == 0ull) {
                if (lane < 18u) attn_cp_async16(&dst[lane << 2u], rj + (lane << 4u), 16u);
            } else {
                u8* out_b = reinterpret_cast<u8*>(dst) + lane * 9u;
                const u8* in_b = rj + lane * 9u;
#pragma unroll 1
                for (u32 b = 0u; b < 9u; b++) out_b[b] = __ldg(in_b + b);
            }
        }
    }
    da64_prefetch_ids_w16<BK>(sm, a, st, k_pref_ids, warp, lane);
    attn_cp_commit();
}

template <u32 BK = 64u, typename Smem>
TESSERA_FN void da64_stage_w16_bk64(
    Smem& sm, const DaArgs& a, const Da64State& st,
    u32 k0, u32 warp, u32 lane, u32 vbuf) {
    da64_resolve_w16_bk64<false, BK>(sm, a, st, k0, warp, lane, vbuf);
    __syncwarp();
    da64_issue_w16_bk64<BK>(sm, a, st, k0 + BK, warp, lane);
}

template <typename Smem>
TESSERA_FN void da64_unpack_nv4_db(
    Smem& sm, u32 db, u32 lane, u32 half) {
    u32 r = (half << 5u) + lane, bo0 = db * 18u, wi = bo0 >> 2u;
    bool odd = (db & 1u) != 0u;
    const u32* rw = sm.raw[r];
    u32 wi2 = wi & ~1u;
    uint2 v0 = *reinterpret_cast<const uint2*>(rw + wi2);
    uint2 v1 = *reinterpret_cast<const uint2*>(rw + wi2 + 2u);
    uint2 v2 = *reinterpret_cast<const uint2*>(rw + wi2 + 4u);
    bool wi_odd = (wi & 1u) != 0u;
    u32 w0 = wi_odd ? v0.y : v0.x;
    u32 w1 = wi_odd ? v1.x : v0.y;
    u32 w2 = wi_odd ? v1.y : v1.x;
    u32 w3 = wi_odd ? v2.x : v1.y;
    u32 w4 = wi_odd ? v2.y : v2.x;
    u32 s0 = (w0 >> (odd ? 16u : 0u)) & 0xFFu;
    u32 s1 = (w2 >> (odd ? 24u : 8u)) & 0xFFu;
    u32 sp = s0 | (s1 << 8u);
    u32 mx = max((s0 < 0x7Fu) ? s0 : 0u, (s1 < 0x7Fu) ? s1 : 0u);
    u32 sh0 = odd ? 24u : 8u, sel1 = odd ? 0x7654u : 0x5432u;
    u32 lo0 = __funnelshift_r(w0, w1, sh0);
    u32 hi0 = __funnelshift_r(w1, w2, sh0);
    u32 lo1 = __byte_perm(w2, w3, sel1);
    u32 hi1 = __byte_perm(w3, w4, sel1);
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(mx) : "r"(mx));
#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)
    u32 sc_b = (mx >= 8u) ? (((mx + 6u) >> 3u) + 114u) : (112u + ((0x3332210Fu >> (mx << 2u)) & 0xFu));
    u32 inv_h2 = (142u - sc_b) * 0x04000400u;
    if (lane == 0u) sm.kv_sc[half][db] = u8(sc_b);
    u32 sc_h2 = mma::e4m3x2_to_f16x2(u16(sp)), se_h2;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(se_h2) : "r"(sc_h2), "r"(inv_h2));
    u32 se0 = __byte_perm(se_h2, 0u, 0x1010u);
    u32 se1 = __byte_perm(se_h2, 0u, 0x3232u);
    float s0f = 0.0f, s1f = 0.0f;
#else
    float inv;
    u32 sc_b = mma::mx_scale(6.0f * mma::e4m3_to_f32(mx), inv);
    if (lane == 0u) sm.kv_sc[half][db] = u8(sc_b);
    float2 sc2 = mma::e4m3x2_to_f32x2(sp);
    float s0f = sc2.x * inv, s1f = sc2.y * inv;
    u32 se0 = 0u, se1 = 0u;
#endif
    u32 ch0 = db << 1u, r7 = lane & 7u;
    u32 off0 = (ch0 ^ r7) << 4u, off1 = ((ch0 | 1u) ^ r7) << 4u;
    uint2 p00 = da_pack8_e2m1(lo0, se0, s0f);
    uint2 p01 = da_pack8_e2m1(hi0, se0, s0f);
    uint2 p10 = da_pack8_e2m1(lo1, se1, s1f);
    uint2 p11 = da_pack8_e2m1(hi1, se1, s1f);
    *reinterpret_cast<uint4*>(&sm.nope[half][lane][off0]) = make_uint4(p00.x, p00.y, p01.x, p01.y);
    *reinterpret_cast<uint4*>(&sm.nope[half][lane][off1]) = make_uint4(p10.x, p10.y, p11.x, p11.y);
}

template <typename Smem>
TESSERA_FN void da64_unpack_nv4_half(Smem& sm, u32 warp, u32 lane, u32 half) {
    da64_unpack_nv4_db(sm, warp, lane, half);
}

template <u32 K_BEG = 0u, u32 K_END = 16u, typename Smem>
TESSERA_FN void da64_qk_k16(
    const u32 q_sa[4], const Smem& sm, u32 k_half, u32 q_base_s, u32 k_base_s,
    u32 gh0, u32 k_row, u32 lane, float s0[4], float s1[4]) {
    u32 q_ch = lane >> 4u, qr7 = (gh0 + (lane & 15u)) & 7u;
    u32 k_ch = (lane >> 3u) & 1u, kr7 = k_row & 7u;
    u32 qa_p0 = q_base_s + ((q_ch ^ qr7) << 4u), ka_p0 = k_base_s + ((k_ch ^ kr7) << 4u);
    u32 qa[4], qan[4], kw[4], kwn[4], kv_sc = 0u;
    constexpr u32 OFF0 = (K_BEG >> 2u) << 7u, X0 = (K_BEG & 3u) << 5u;
    da64_ldm4(qa, qa_p0 ^ X0, OFF0);
    da64_ldm4(kw, ka_p0 ^ X0, OFF0);
#pragma unroll
    for (u32 kst = K_BEG; kst < K_END; kst++) {
        if ((kst & 3u) == 0u) kv_sc = da64_kv_sc4(sm, k_half, kst);
        if (kst + 1u < K_END) {
            u32 nst = kst + 1u, off = (nst >> 2u) << 7u, x = (nst & 3u) << 5u;
            da64_ldm4(qan, qa_p0 ^ x, off);
            da64_ldm4(kwn, ka_p0 ^ x, off);
        }
        u32 b0[2] = {kw[0], kw[1]}, b1[2] = {kw[2], kw[3]};
        mma::mma_mx8(s0, qa, b0, q_sa[kst >> 2u], kv_sc, u16(kst & 3u), u16(kst & 3u));
        mma::mma_mx8(s1, qa, b1, q_sa[kst >> 2u], kv_sc, u16(kst & 3u), u16(kst & 3u));
        if (kst + 1u < K_END) {
            qa[0] = qan[0]; qa[1] = qan[1]; qa[2] = qan[2]; qa[3] = qan[3];
            kw[0] = kwn[0]; kw[1] = kwn[1]; kw[2] = kwn[2]; kw[3] = kwn[3];
        }
    }
}

TESSERA_FN void da64_scores_m16(
    const float s0[4], const float s1[4], float scale2, u32 m16, u32 t,
    float x0[4], float x1[4], float& mx0, float& mx1) {
    x0[0] = s0[0] * scale2; x0[1] = s0[1] * scale2;
    x1[0] = s0[2] * scale2; x1[1] = s0[3] * scale2;
    x0[2] = s1[0] * scale2; x0[3] = s1[1] * scale2;
    x1[2] = s1[2] * scale2; x1[3] = s1[3] * scale2;
    if (m16 != 0xFFFFu) {
        if (!((m16 >> (t << 1u)) & 1u)) { x0[0] = attn_neg_inf(); x1[0] = attn_neg_inf(); }
        if (!((m16 >> ((t << 1u) + 1u)) & 1u)) { x0[1] = attn_neg_inf(); x1[1] = attn_neg_inf(); }
        if (!((m16 >> (8u + (t << 1u))) & 1u)) { x0[2] = attn_neg_inf(); x1[2] = attn_neg_inf(); }
        if (!((m16 >> (9u + (t << 1u))) & 1u)) { x0[3] = attn_neg_inf(); x1[3] = attn_neg_inf(); }
    }
    mx0 = fmaxf(fmaxf(x0[0], x0[1]), fmaxf(x0[2], x0[3]));
    mx1 = fmaxf(fmaxf(x1[0], x1[1]), fmaxf(x1[2], x1[3]));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1u, 4));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2u, 4));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1u, 4));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2u, 4));
}

template <typename Smem>
TESSERA_FN void da64_pack_p8(
    Smem& sm, const float x0[4], const float x1[4],
    float m0, float m1, float pinv0, float pinv1,
    u32 hg, u32 g, u32 sw, u32 t, float& ps0, float& ps1) {
    float m0_s = da_ninf(m0) ? 0.0f : m0, m1_s = da_ninf(m1) ? 0.0f : m1;
    float p00 = attn_exp2(x0[0] - m0_s), p01 = attn_exp2(x0[1] - m0_s);
    float p02 = attn_exp2(x0[2] - m0_s), p03 = attn_exp2(x0[3] - m0_s);
    float p10 = attn_exp2(x1[0] - m1_s), p11 = attn_exp2(x1[1] - m1_s);
    float p12 = attn_exp2(x1[2] - m1_s), p13 = attn_exp2(x1[3] - m1_s);
    u32 pb = sw << 3u;
    sm.p8[hg][g][pb + t] = mma::f2_e4m3x2(p00 * pinv0, p01 * pinv0);
    sm.p8[hg][g][pb + 4u + t] = mma::f2_e4m3x2(p02 * pinv0, p03 * pinv0);
    sm.p8[hg][g + 8u][pb + t] = mma::f2_e4m3x2(p10 * pinv1, p11 * pinv1);
    sm.p8[hg][g + 8u][pb + 4u + t] = mma::f2_e4m3x2(p12 * pinv1, p13 * pinv1);
    ps0 = (p00 + p01) + (p02 + p03); ps1 = (p10 + p11) + (p12 + p13);
    ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1u, 4); ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2u, 4);
    ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1u, 4); ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2u, 4);
}

template <u32 NTH, bool OUT_MX8, u32 HB_SHIFT = 6u>
TESSERA_FN bool da64_start(const DaArgs& a, Da64State& st, u32 tid) {
    bool in_bounds = false;
    if (da64_init_row<HB_SHIFT>(a, st, in_bounds)) return true;
    if (in_bounds) {
        if constexpr (OUT_MX8) da64_zero_mx8<NTH, 1u << HB_SHIFT>(a, st.row, st.h0, tid);
        else if (tid < DA_THREADS) da_mx8_zero<1u << HB_SHIFT>(a, st.row, st.h0, st.sp, tid);
    }
    return false;
}

template <u32 NTH, bool OUT_MX8, u32 SW_BITS, u32 Q_ROWS, typename Smem>
TESSERA_FN bool da64_init(
    const DaArgs& a, const DaRopeArgs& rp, Smem& sm, Da64State& st, u32 warp, u32 lane) {
    if (!da64_start<NTH, OUT_MX8>(a, st, threadIdx.x)) return false;
    if constexpr (SW_BITS == 1u) {
        u64 id_base = u64(st.row) * u64(a.id_stride);
        da_mx8_stage<4u>(sm, a, st.s, st.lo, st.n_swa, st.klen, id_base, st.ks, st.ke, warp, lane, 0u);
    } else {
        da64_stage_w16_bk64(sm, a, st, st.ks, warp, lane, 0u);
    }
    u32 sw = warp & ((1u << SW_BITS) - 1u), gh0 = (warp >> SW_BITS) << 4u;
    da64_prep_q_sinks<Q_ROWS>(a, rp, sm, st, gh0, warp, lane, lane >> 2u, lane & 3u, sw);
    return true;
}

template <bool OUT_MX8 = false>
TESSERA_FN void da_tc512_mx8_64(const DaArgs& a, const DaRopeArgs& rp, DaMx8Smem64& sm) {
    Da64State st;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    if (!da64_init<DA64_THREADS, OUT_MX8, 1u, 8u>(a, rp, sm, st, warp, lane)) return;
    u64 id_base = u64(st.row) * u64(a.id_stride);
    u32 g = lane >> 2u, t = lane & 3u;
    u32 hg = warp >> 1u, sw = warp & 1u, gh0 = hg << 4u;

    float o[32][4] = {};
    float scale2 = a.scale * DA_LOG2E;
    u32 k_row = (sw << 4u) + ((lane >> 4u) << 3u) + (lane & 7u);
    u32 d_base = sw << 8u, sb0 = sw << 3u, vr7_16 = (lane & 7u) << 4u;
    u32 k_base_s = u32(__cvta_generic_to_shared(&sm.nope[0][k_row][0]));
    u32 v_base_d = st.v_base_s + d_base;

    u32 bi = 0u;
    for (u32 k0 = st.ks; k0 < st.ke; k0 += 32u, bi++) {
        u32 vcur = bi & 1u;
        attn_cp_wait0();
        prim::block_sync();
        u32 mask = __ballot_sync(0xFFFFFFFFu, sm.valid_b[vcur][lane] != 0u);
        if (k0 + 32u < st.ke) {
            da_mx8_stage<4u>(
                sm, a, st.s, st.lo, st.n_swa, st.klen, id_base, k0 + 32u, st.ke, warp, lane,
                vcur ^ 1u);
        }
        if (mask == 0u) continue;
        da_mx8_unpack_nv4(sm, tid, mask, vcur);
        prim::block_sync();

        float s0[4] = {}, s1[4] = {};
        u32 m16 = (mask >> (sw << 4u)) & 0xFFFFu;
        da64_qk_k16(st.q_sa, sm, 0u, st.q_base_s, k_base_s, gh0, k_row, lane, s0, s1);
        float x0[4], x1[4], mx0, mx1;
        da64_scores_m16(s0, s1, scale2, m16, t, x0, x1, mx0, mx1);
        if (t == 0u) {
            sm.red[hg][g][sw] = mx0;
            sm.red[hg][g + 8u][sw] = mx1;
        }
        da_bar64(hg);
        mx0 = fmaxf(mx0, sm.red[hg][g][sw ^ 1u]);
        mx1 = fmaxf(mx1, sm.red[hg][g + 8u][sw ^ 1u]);

        float c0, c1, pinv0, pinv1, ps0, ps1;
        u32 psc0, psc1;
        da64_softmax_rescale(mx0, mx1, st, c0, c1, pinv0, pinv1, psc0, psc1);
        da64_pack_p8(sm, x0, x1, st.old_m0, st.old_m1, pinv0, pinv1, hg, g, sw, t, ps0, ps1);
        st.old_l0 = st.old_l0 * c0 + ps0;
        st.old_l1 = st.old_l1 * c1 + ps1;

        da_bar64(hg);
        da64_rescale_o<32u>(o, c0, c1);
        da64_pv_mma_k32<32u, 0u, 0u>(
            sm, o, hg, g, t, sb0, vr7_16, v_base_d, (lane & 1u) ? psc1 : psc0);
    }

    if (t == 0u) { sm.red[hg][g][sw] = st.old_l0; sm.red[hg][g + 8u][sw] = st.old_l1; }
    da_bar64(hg);
    float tot_l0 = sm.red[hg][g][0] + sm.red[hg][g][1], tot_l1 = sm.red[hg][g + 8u][0] + sm.red[hg][g + 8u][1];
    if constexpr (OUT_MX8) da64_store_o_mx8<32u>(a, rp, o, st.row, st.h0, gh0, g, t, sw, d_base, tot_l0, tot_l1);
    else da64_store_o<32u>(a, rp, o, st.row, st.h0, gh0, g, t, sw, st.sp, d_base, st.old_m0, st.old_m1, tot_l0, tot_l1);
}

template <typename Smem>
TESSERA_FN void da64_softmax_bk64(
    Smem& sm, Da64State& st, const float x0[4], const float x1[4],
    u32 hg, u32 g, u32 sw4, u32 k_half, u32 t, float& c_t, u32& psc_pair) {
    float4 r0 = *reinterpret_cast<const float4*>(&sm.red[hg][g][0]);
    float4 r1 = *reinterpret_cast<const float4*>(&sm.red[hg][g + 8u][0]);
    float mx0_lo = fmaxf(r0.x, r0.y), mx0_hi = fmaxf(r0.z, r0.w);
    float mx1_lo = fmaxf(r1.x, r1.y), mx1_hi = fmaxf(r1.z, r1.w);
    // Split 32-key softmax updates 1-per-lane across each 4-lane quad.
    float nm0_lo = fmaxf(st.old_m0, mx0_lo), nm1_lo = fmaxf(st.old_m1, mx1_lo);
    float nm0_hi = fmaxf(nm0_lo, mx0_hi), nm1_hi = fmaxf(nm1_lo, mx1_hi);
    u32 has_mid = st.has_o | ((mx0_lo > attn_neg_inf()) ? 1u : 0u) | ((mx1_lo > attn_neg_inf()) ? 2u : 0u);
    bool h1 = (t & 1u) != 0u, hi = (t & 2u) != 0u;
    float om_t = hi ? (h1 ? nm1_lo : nm0_lo) : (h1 ? st.old_m1 : st.old_m0);
    float nm_t = hi ? (h1 ? nm1_hi : nm0_hi) : (h1 ? nm1_lo : nm0_lo);
    float mx_t = hi ? (h1 ? mx1_hi : mx0_hi) : (h1 ? mx1_lo : mx0_lo);
    bool has_t = (((hi ? has_mid : st.has_o) >> (t & 1u)) & 1u) != 0u;
    float m_use0 = (k_half == 0u) ? nm0_lo : nm0_hi;
    float m_use1 = (k_half == 0u) ? nm1_lo : nm1_hi;
    st.has_o = has_mid | ((mx0_hi > attn_neg_inf()) ? 1u : 0u) | ((mx1_hi > attn_neg_inf()) ? 2u : 0u);
    st.old_m0 = nm0_hi; st.old_m1 = nm1_hi;
    c_t = has_t ? ((nm_t > om_t) ? attn_exp2(om_t - nm_t) : 1.0f) : 0.0f;
    float pinv_t;
    u32 psc_t = mma::mx_scale((mx_t >= nm_t) ? 1.0f : attn_exp2(mx_t - nm_t), pinv_t);
    u32 psc_p2 = __shfl_xor_sync(0xFFFFFFFFu, psc_t, 2u, 4);
    psc_pair = (hi ? psc_p2 : psc_t) | ((hi ? psc_t : psc_p2) << 8u);
    float pinv0 = __shfl_sync(0xFFFFFFFFu, pinv_t, int(k_half << 1u), 4);
    float pinv1 = __shfl_sync(0xFFFFFFFFu, pinv_t, int((k_half << 1u) | 1u), 4);
    float ps0, ps1;
    da64_pack_p8(sm, x0, x1, m_use0, m_use1, pinv0, pinv1, hg, g, sw4, t, ps0, ps1);
    float c0_lo = __shfl_sync(0xFFFFFFFFu, c_t, 0, 4), c1_lo = __shfl_sync(0xFFFFFFFFu, c_t, 1, 4);
    float c0_hi = __shfl_sync(0xFFFFFFFFu, c_t, 2, 4), c1_hi = __shfl_sync(0xFFFFFFFFu, c_t, 3, 4);
    if (k_half == 0u) {
        st.old_l0 = (st.old_l0 * c0_lo + ps0) * c0_hi;
        st.old_l1 = (st.old_l1 * c1_lo + ps1) * c1_hi;
    } else {
        st.old_l0 = st.old_l0 * (c0_lo * c0_hi) + ps0;
        st.old_l1 = st.old_l1 * (c1_lo * c1_hi) + ps1;
    }
}

template <bool OUT_MX8 = false>
TESSERA_FN void da_tc512_mx8_64_w16(const DaArgs& a, const DaRopeArgs& rp, DaMx8Smem64W16& sm) {
    Da64State st;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    if (!da64_init<DA64_W16_THREADS, OUT_MX8, 2u, 4u>(a, rp, sm, st, warp, lane)) return;
    u32 sw = warp & 3u, hg = warp >> 2u, gh0 = hg << 4u, k_half = sw >> 1u;
    u32 g = lane >> 2u, t = lane & 3u, vr7 = lane & 7u;
    u32 k_row = ((sw & 1u) << 4u) + ((lane >> 4u) << 3u) + vr7;
    u32 d_base = sw << 7u, sb0 = sw << 2u;
    u32 k_base_s = u32(__cvta_generic_to_shared(&sm.nope[k_half][k_row][0]));
    u32 v_base_d0 = st.v_base_s + d_base;
    float o[16][4] = {};
    float scale2 = a.scale * DA_LOG2E;

    u32 bi = 0u;
    for (u32 k0 = st.ks; k0 < st.ke; k0 += 64u, bi++) {
        u32 vcur = bi & 1u;
        bool has_next = (k0 + 64u) < st.ke;
        if (bi != 0u) {
            attn_cp_wait0();
            prim::block_sync();
        }
        if (has_next) da64_resolve_w16_bk64<true>(sm, a, st, k0 + 64u, warp, lane, vcur ^ 1u);
        u32 mask_lo = __ballot_sync(0xFFFFFFFFu, sm.valid_b[vcur][lane] != 0u);
        u32 mask_hi = __ballot_sync(0xFFFFFFFFu, sm.valid_b[vcur][32u + lane] != 0u);
        bool any_v = (mask_lo | mask_hi) != 0u;
        if (any_v) {
            if (mask_lo != 0u) da64_unpack_nv4_half(sm, warp, lane, 0u);
            if (mask_hi != 0u) da64_unpack_nv4_half(sm, warp, lane, 1u);
        }
        prim::block_sync();
        if (has_next) da64_issue_w16_bk64(sm, a, st, k0 + 128u, warp, lane);
        if (!any_v) continue;

        float s0[4] = {}, s1[4] = {};
        u32 m16 = (((k_half == 0u) ? mask_lo : mask_hi) >> ((sw & 1u) << 4u)) & 0xFFFFu;
        if (m16 != 0u) {
            da64_qk_k16(st.q_sa, sm, k_half, st.q_base_s, k_base_s, gh0, k_row, lane, s0, s1);
        }
        float x0[4], x1[4], mx0, mx1;
        da64_scores_m16(s0, s1, scale2, m16, t, x0, x1, mx0, mx1);
        if (t == 0u) {
            sm.red[hg][g][sw] = mx0;
            sm.red[hg][g + 8u][sw] = mx1;
        }
        da_bar128(hg);
        float c_t;
        u32 psc_pair;
        da64_softmax_bk64(sm, st, x0, x1, hg, g, sw, k_half, t, c_t, psc_pair);

        da_bar128(hg);
        da64_rescale_o_half<16u, 0u>(o, __shfl_sync(0xFFFFFFFFu, c_t, 0, 4));
        da64_rescale_o_half<16u, 2u>(o, __shfl_sync(0xFFFFFFFFu, c_t, 1, 4));
        if (mask_lo != 0u) da64_pv_mma_k32<16u, 0u, 0u>(sm, o, hg, g, t, sb0, vr7 << 4u, v_base_d0, psc_pair);
        da64_rescale_o_half<16u, 0u>(o, __shfl_sync(0xFFFFFFFFu, c_t, 2, 4));
        da64_rescale_o_half<16u, 2u>(o, __shfl_sync(0xFFFFFFFFu, c_t, 3, 4));
        if (mask_hi != 0u) da64_pv_mma_k32<16u, 16u, 1u>(sm, o, hg, g, t, sb0, vr7 << 4u, v_base_d0 + 16384u, psc_pair);
    }

    if (t == 0u) { sm.red[hg][g][sw] = st.old_l0; sm.red[hg][g + 8u][sw] = st.old_l1; }
    da_bar128(hg);
    float4 l0 = *reinterpret_cast<const float4*>(&sm.red[hg][g][0]);
    float4 l1 = *reinterpret_cast<const float4*>(&sm.red[hg][g + 8u][0]);
    float tot_l0 = (l0.x + l0.y) + (l0.z + l0.w), tot_l1 = (l1.x + l1.y) + (l1.z + l1.w);
    // An opaque block index frees row/h0 registers in the loop.
    u32 block = blockIdx.x;
    asm volatile("" : "+r"(block));
    u32 rh = block / a.splits, hb_cnt = a.heads >> 6u;
    if constexpr (OUT_MX8) da64_store_o_mx8<16u>(a, rp, o, rh / hb_cnt, (rh % hb_cnt) << 6u, gh0, g, t, sw, d_base, tot_l0, tot_l1);
    else da64_store_o<16u>(a, rp, o, rh / hb_cnt, (rh % hb_cnt) << 6u, gh0, g, t, sw, block % a.splits, d_base, st.old_m0, st.old_m1, tot_l0, tot_l1);
}

#else

template <bool OUT_MX8 = false>
TESSERA_FN void da_tc512_mx8_64(const DaArgs&, const DaRopeArgs&, DaMx8Smem64&) {}
template <bool OUT_MX8 = false>
TESSERA_FN void da_tc512_mx8_64_w16(const DaArgs&, const DaRopeArgs&, DaMx8Smem64W16&) {}

#endif

}  // namespace

#endif
