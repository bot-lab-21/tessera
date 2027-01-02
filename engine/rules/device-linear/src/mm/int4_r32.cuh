#if MM_I4_FORM == 0
union alignas(16) i4_r32_smem {
    struct {
        u32 sw[64][148];
        u32 sx[2][32][32];
    } k;
    float out[4][32][68];
};

static __device__ __forceinline__ void i4_r32_load_x(
    u32 (*sx_st)[32], const mma::x_t* x, u32 r0, u32 k_sub, u32 m, u32 k, u32 r0_t, u32 col16) {
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (r0 + r0_t < m) {
        const mma::x_t* xp = x + u64(r0 + r0_t) * k + k_sub + (col16 << 3u);
#if defined(X_BF16)
        uint4 b = __ldg(reinterpret_cast<const uint4*>(xp));
        v = make_uint4(
            mma::f32x2_to_f16x2(__uint_as_float(b.x << 16u), __uint_as_float(b.x & 0xFFFF0000u)),
            mma::f32x2_to_f16x2(__uint_as_float(b.y << 16u), __uint_as_float(b.y & 0xFFFF0000u)),
            mma::f32x2_to_f16x2(__uint_as_float(b.z << 16u), __uint_as_float(b.z & 0xFFFF0000u)),
            mma::f32x2_to_f16x2(__uint_as_float(b.w << 16u), __uint_as_float(b.w & 0xFFFF0000u)));
#else
        float4 x0 = mma::load_x4(xp);
        float4 x1 = mma::load_x4(xp + 4u);
        v = make_uint4(mma::f32x2_to_f16x2(x0.x, x0.y), mma::f32x2_to_f16x2(x0.z, x0.w),
                       mma::f32x2_to_f16x2(x1.x, x1.y), mma::f32x2_to_f16x2(x1.z, x1.w));
#endif
    }
    *reinterpret_cast<uint4*>(&sx_st[r0_t][(col16 ^ (r0_t & 7u)) << 2u]) = v;
}

static __device__ __forceinline__ void i4_r32_mma_sub(
    const u32 (*sw)[148], const u32 (*sx_st)[32], float acc[2][4][4],
    u32 sub, u32 n_base, u32 g, u32 bl, u32 ks_i, u32 wk, u32 mr0, u32 mr2, u32 lb_half, u32 t) {
    const u8* sb0[2] = {reinterpret_cast<const u8*>(sw[n_base + g]),
                        reinterpret_cast<const u8*>(sw[n_base + 16u + g])};
    const u8* sb1[2] = {reinterpret_cast<const u8*>(sw[n_base + g + 8u]),
                        reinterpret_cast<const u8*>(sw[n_base + 24u + g])};
    u32 b_off = ((sub << 1u) + bl) * I4G_BLK_B, sc0_h[2], sc1_h[2];
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 s0 = *reinterpret_cast<const u16*>(sb0[ni] + b_off);
        u32 s1 = *reinterpret_cast<const u16*>(sb1[ni] + b_off);
        sc0_h[ni] = s0 | (s0 << 16u);
        sc1_h[ni] = s1 | (s1 << 16u);
    }
    u32 fb[4][2], tmp[4];
    i4_ldm4(tmp, &sx_st[mr0][(((wk << 1u) | lb_half) ^ (mr0 & 7u)) << 2u]);
    fb[0][0] = tmp[0]; fb[0][1] = tmp[1]; fb[1][0] = tmp[2]; fb[1][1] = tmp[3];
    i4_ldm4(tmp, &sx_st[mr2][(((wk << 1u) | lb_half) ^ (mr2 & 7u)) << 2u]);
    fb[2][0] = tmp[0]; fb[2][1] = tmp[1]; fb[3][0] = tmp[2]; fb[3][1] = tmp[3];
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 q_off = b_off + 2u + (ks_i << 3u) + t;
        u32 a[4] = {i4_dec_s(sb0[ni][q_off], sc0_h[ni]), i4_dec_s(sb1[ni][q_off], sc1_h[ni]),
                    i4_dec_s(sb0[ni][q_off + 4u], sc0_h[ni]), i4_dec_s(sb1[ni][q_off + 4u], sc1_h[ni])};
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++) mma::mma_m16n8k16(acc[ni][mi], a, fb[mi]);
    }
}

template <bool SPLIT>
static __device__ __forceinline__ void fg_int4_r32(
    const mma::x_t* x, const u8* w, const mma::o_t* other, const u8* bias_p,
    mma::y_t* out, u32 m, u32 n, u32 k, u32 mode, u32 ks, i4_r32_smem& sm) {
    (void)ks;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = lane >> 2u, t = lane & 3u, wn = warp & 1u, wk = warp >> 1u;
    u32 bl = wk >> 1u, ks_i = wk & 1u;
    u32 nb = (n + 63u) >> 6u, mb = (m + 31u) >> 5u;
    u32 bx, by;
    matmul::swizzle(nb, mb, blockIdx.x, blockIdx.y, bx, by);
    u32 n0 = bx << 6u, r0 = by << 5u, chunks = k >> 8u;
    u64 row_bytes = u64(k >> 5u) * u64(I4G_BLK_B);
    u32 r0_t = tid >> 3u, col16 = tid & 7u, w_row0 = warp << 3u, n_base = wn << 5u;
    u32 lb_row = ((lane >> 4u) << 3u) | (lane & 7u), lb_half = (lane >> 3u) & 1u;
    u32 mr0 = lb_row, mr2 = 16u + lb_row;
    float acc[2][4][4];
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++)
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++)
            acc[ni][mi][0] = acc[ni][mi][1] = acc[ni][mi][2] = acc[ni][mi][3] = 0.0f;

    u64 w_pol = MM_I4_R64_EVICT ? i4_r64_pol(mb == 1u) : 0ull;
    const u8* w_warp = w + u64(n0 + w_row0) * row_bytes;

    for (u32 ch = 0u; ch < chunks; ch += 4u) {
        u32 rem = min(4u, chunks - ch), k_base = ch << 8u;
        if (ch > 0u) prim::block_sync();
        if (rem == 4u) {
#pragma unroll
            for (u32 h = 0u; h < 2u; h++) {
                uint4 c0[4];
#pragma unroll
                for (u32 lr = 0u; lr < 4u; lr++) {
                    u32 rr = (h << 2u) + lr;
                    c0[lr] = (n0 + w_row0 + rr < n)
                        ? i4_r64_ld4(w_warp + u64(rr) * row_bytes + u64(lane << 4u), w_pol)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
#pragma unroll
                for (u32 lr = 0u; lr < 4u; lr++) {
                    *reinterpret_cast<uint4*>(&sm.k.sw[w_row0 + (h << 2u) + lr][lane << 2u]) = c0[lr];
                }
                if (lane < 4u) {
                    uint4 c1[4];
#pragma unroll
                    for (u32 lr = 0u; lr < 4u; lr++) {
                        u32 rr = (h << 2u) + lr;
                        c1[lr] = (n0 + w_row0 + rr < n)
                            ? i4_r64_ld4(w_warp + u64(rr) * row_bytes + 512ull + u64(lane << 4u), w_pol)
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
#pragma unroll
                    for (u32 lr = 0u; lr < 4u; lr++) {
                        *reinterpret_cast<uint4*>(&sm.k.sw[w_row0 + (h << 2u) + lr][128u + (lane << 2u)]) = c1[lr];
                    }
                }
            }
            i4_r32_load_x(sm.k.sx[0], x, r0, k_base, m, k, r0_t, col16);
            prim::block_sync();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            if (ch + 8u <= chunks) {
                u32 pf_r = lane >> 2u, pf_c = lane & 3u;
                if (n0 + w_row0 + pf_r < n) {
                    const u8* pf_p = w_warp + u64(pf_r) * row_bytes + u64(I4G_CH1024_B) + u64(pf_c << 7u);
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(pf_p));
                    if (pf_c == 3u) asm volatile("prefetch.global.L2 [%0];" :: "l"(pf_p + 128u));
                }
            }
#endif
#pragma unroll
            for (u32 sub = 0u; sub < 16u; sub += 2u) {
                i4_r32_mma_sub(sm.k.sw, sm.k.sx[0], acc, sub, n_base, g, bl, ks_i, wk, mr0, mr2, lb_half, t);
                i4_r32_load_x(sm.k.sx[1], x, r0, k_base + ((sub + 1u) << 6u), m, k, r0_t, col16);
                prim::block_sync();
                i4_r32_mma_sub(sm.k.sw, sm.k.sx[1], acc, sub + 1u, n_base, g, bl, ks_i, wk, mr0, mr2, lb_half, t);
                if (sub + 2u < 16u) {
                    i4_r32_load_x(sm.k.sx[0], x, r0, k_base + ((sub + 2u) << 6u), m, k, r0_t, col16);
                    prim::block_sync();
                }
            }
        } else {
            u32 v4_row = rem * 9u, n_subs = rem << 2u;
            for (u32 rr = 0u; rr < 8u; rr++) {
                if (lane < v4_row) {
                    const u8* rp = w_warp + u64(rr) * row_bytes + u64(lane << 4u);
                    *reinterpret_cast<uint4*>(&sm.k.sw[w_row0 + rr][lane << 2u]) =
                        (n0 + w_row0 + rr < n) ? i4_r64_ld4(rp, w_pol) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
            i4_r32_load_x(sm.k.sx[0], x, r0, k_base, m, k, r0_t, col16);
            prim::block_sync();
#pragma unroll 1
            for (u32 sub = 0u; sub < n_subs; sub += 2u) {
                i4_r32_mma_sub(sm.k.sw, sm.k.sx[0], acc, sub, n_base, g, bl, ks_i, wk, mr0, mr2, lb_half, t);
                i4_r32_load_x(sm.k.sx[1], x, r0, k_base + ((sub + 1u) << 6u), m, k, r0_t, col16);
                prim::block_sync();
                i4_r32_mma_sub(sm.k.sw, sm.k.sx[1], acc, sub + 1u, n_base, g, bl, ks_i, wk, mr0, mr2, lb_half, t);
                if (sub + 2u < n_subs) {
                    i4_r32_load_x(sm.k.sx[0], x, r0, k_base + ((sub + 2u) << 6u), m, k, r0_t, col16);
                    prim::block_sync();
                }
            }
        }
        w_warp += u64(I4G_CH1024_B);
    }
    prim::block_sync();
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 c0 = n_base + (ni << 4u) + g;
        for (u32 mi = 0u; mi < 4u; mi++) {
            u32 lr = (mi << 3u) + (t << 1u);
            sm.out[wk][lr][c0] = acc[ni][mi][0]; sm.out[wk][lr][c0 + 8u] = acc[ni][mi][2];
            sm.out[wk][lr + 1u][c0] = acc[ni][mi][1]; sm.out[wk][lr + 1u][c0 + 8u] = acc[ni][mi][3];
        }
    }
    prim::block_sync();
#if !defined(Y_BF16) && !defined(Y_F16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    u64 ef_pol = MM_I4_R64_EVICT ? i4_r64_pol(true) : 0ull;
#endif
    u32 sr = tid >> 4u, sc4 = (tid & 15u) << 2u, col = n0 + sc4;
    for (u32 dr = 0u; dr < 32u; dr += 16u) {
        u32 row = r0 + sr + dr;
        if (row >= m || col >= n) continue;
        float4 v0 = *reinterpret_cast<const float4*>(&sm.out[0][sr + dr][sc4]);
        float4 v1 = *reinterpret_cast<const float4*>(&sm.out[1][sr + dr][sc4]);
        float4 v2 = *reinterpret_cast<const float4*>(&sm.out[2][sr + dr][sc4]);
        float4 v3 = *reinterpret_cast<const float4*>(&sm.out[3][sr + dr][sc4]);
        float4 v = make_float4(v0.x + v1.x + v2.x + v3.x, v0.y + v1.y + v2.y + v3.y,
                               v0.z + v1.z + v2.z + v3.z, v0.w + v1.w + v2.w + v3.w);
        u64 off = u64(row) * n + col;
        if (!SPLIT && mode != 0u) {
            v.x = matmul::epilogue(v.x, other, off, col, mode, bias_p);
            v.y = matmul::epilogue(v.y, other, off + 1u, col + 1u, mode, bias_p);
            v.z = matmul::epilogue(v.z, other, off + 2u, col + 2u, mode, bias_p);
            v.w = matmul::epilogue(v.w, other, off + 3u, col + 3u, mode, bias_p);
        }
#if !defined(Y_BF16) && !defined(Y_F16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (MM_I4_R64_EVICT && nb >= 128u && (reinterpret_cast<u64>(out + off) & 15ull) == 0ull) {
            i4_r64_st_ef4(out + off, v, ef_pol);
        } else
#endif
        {
            mma::store_y4(out + off, v);
        }
    }
}
#endif
