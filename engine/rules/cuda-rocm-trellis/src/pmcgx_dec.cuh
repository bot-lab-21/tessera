#pragma once
#define DTR_IN_MMA_CU 1
#ifndef DTR_PRE_ROT
#define DTR_PRE_ROT 0
#endif
#ifndef DTR_EARLY_PDL
#define DTR_EARLY_PDL 0
#endif
#ifndef DTR_DEC_EVICT
#define DTR_DEC_EVICT 1
#endif
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

namespace pmcgx_dec {

using namespace tessera;

template <u32 NT>
union alignas(16) smem {
    struct {
        u32 btab[NT * 2048u];
    } k;
    float out[8u * NT][128];
};

template <typename S>
struct is_smem {
    static constexpr bool value = false;
};
template <u32 NT>
struct is_smem<smem<NT>> {
    static constexpr bool value = true;
};

template <u32 NT, typename Fallback>
struct pick_smem {
    using type = Fallback;
};
template <typename Fallback>
struct pick_smem<1u, Fallback> {
    using type = smem<1u>;
};
template <typename Fallback>
struct pick_smem<2u, Fallback> {
    using type = smem<2u>;
};

static __device__ __forceinline__ u64 evict_pol() {
    u64 pol = 0ull;
#if DTR_DEC_EVICT
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return pol;
}

static __device__ __forceinline__ u32 ld_k4(const u8* p, u64 pol) {
#if DTR_DEC_EVICT
    u32 out;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(out)
                 : "l"(p), "l"(pol));
    return out;
#else
    (void)pol;
    return trellis::ld_nc_u32(p);
#endif
}

template <u32 NT, u32 U>
static __device__ __forceinline__ void dir_step(
    const u8* wg, const u8* wg_nxt, bool has_nxt, u64 pol,
    u32 ba, u32 bstep, u32 raw[4], u32 i0, float acc[NT][4]) {
    u32 b = raw[U & 3u];
    if constexpr (U < 4u) {
        raw[U] = ld_k4(wg + ((U + 4u) << 10u), pol);
    } else if (has_nxt) {
        raw[U - 4u] = ld_k4(wg_nxt + ((U - 4u) << 10u), pol);
    }
    u32 a = __shfl_sync(0xFFFFFFFFu, b, i0);
    u32 hi = trellis::shf_l(b, a, 20u);
    u32 fa[4];
    fa[0] = trellis::decode_pmcgx(hi >> 12u);
    fa[2] = trellis::decode_pmcgx((hi >> 4u) & 0xFFFFFu);
    fa[1] = trellis::decode_pmcgx((b >> 8u) & 0xFFFFFu);
    fa[3] = trellis::decode_pmcgx(b & 0xFFFFFu);
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        uint2 b2 = matmul::lds_v2_u32<U * 256u>(ba + ti * bstep);
        u32 fb[2] = {b2.x, b2.y};
        trellis::mma_m16n8k16(acc[ti], fa, fb);
    }
    if constexpr (U < 7u) {
        dir_step<NT, U + 1u>(wg, wg_nxt, has_nxt, pol, ba, bstep, raw, i0, acc);
    }
}

static __device__ __forceinline__ void st_cg4(float* dst, const float v[4]) {
    asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3])
                 : "memory");
}

template <typename EpiFn>
static __device__ __forceinline__ void finish_row(
    float v[4], const float* svh, const trellis::o_t* other, const u8* bias_p,
    trellis::y_t* out, u32 r, u32 n, u32 base, u32 mode, EpiFn&& apply_epi) {
    trellis::wht128(v, trellis::INV_SQRT128);
    float sc[4];
    trellis::load4(svh + base, sc);
    v[0] *= sc[0];
    v[1] *= sc[1];
    v[2] *= sc[2];
    v[3] *= sc[3];
    float4 y = apply_epi(other, bias_p, r, n, base, mode, make_float4(v[0], v[1], v[2], v[3]));
    trellis::store_y4(out + u64(r) * n + base, y);
}

// Shuffle-transposes accumulators to coalesced 16B split-K stores.
template <u32 NT>
static __device__ __forceinline__ void store_split(
    const float acc[NT][4], float* __restrict__ part,
    u32 ob, u32 m, u32 r0, u32 nr, u32 ks, u32 p, u32 j, u32 lane) {
    u32 sl = lane;
    asm("" : "+r"(sl));
    u32 b2 = (sl >> 2u) & 1u, b3 = (sl >> 3u) & 1u;
    u32 src = ((sl & 1u) << 4u) | (((sl >> 1u) & 1u) << 3u) | (sl & 4u) | (sl >> 3u);
    u32 r_loc = sl >> 2u, col_off = (j << 4u) + ((sl & 3u) << 2u);
    u64 base_off = (u64(ob) * m + (r0 + r_loc)) * ks * 128u + u64(p) * 128u + col_off;
    u64 tile_stride = 8ull * u64(ks) * 128ull;
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        float r0v = acc[ti][0], r1v = acc[ti][1], r2v = acc[ti][2], r3v = acc[ti][3];
        float u0 = __shfl_xor_sync(0xFFFFFFFFu, b2 ? r0v : r1v, 4);
        float u1 = __shfl_xor_sync(0xFFFFFFFFu, b2 ? r2v : r3v, 4);
        float t0 = b2 ? u0 : r0v, t1 = b2 ? r1v : u0;
        float t2 = b2 ? u1 : r2v, t3 = b2 ? r3v : u1;
        float u2 = __shfl_xor_sync(0xFFFFFFFFu, b3 ? t0 : t2, 8);
        float u3 = __shfl_xor_sync(0xFFFFFFFFu, b3 ? t1 : t3, 8);
        float v0 = b3 ? u2 : t0, v1 = b3 ? u3 : t1;
        float v2 = b3 ? t2 : u2, v3 = b3 ? t3 : u3;
        float out4[4] = {
            __shfl_sync(0xFFFFFFFFu, v0, src),
            __shfl_sync(0xFFFFFFFFu, v1, src),
            __shfl_sync(0xFFFFFFFFu, v2, src),
            __shfl_sync(0xFFFFFFFFu, v3, src),
        };
        if ((ti << 3u) + r_loc < nr) {
            st_cg4(part + base_off + u64(ti) * tile_stride, out4);
        }
    }
}

template <u32 NT, typename S>
static __device__ __forceinline__ void mma_tile(
    const trellis::x_t* __restrict__ x, const u8* __restrict__ w,
    const u8* __restrict__ mat, const float* __restrict__ suh,
    u32 ib0, u32 blk_per, u32 ob, u32 n, u32 k, u32 r0, u32 nr,
    u32 j, u32 lane, S& sm, float acc[NT][4]) {
    constexpr u32 CHUNK = 4u;
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        acc[ti][0] = 0.0f;
        acc[ti][1] = 0.0f;
        acc[ti][2] = 0.0f;
        acc[ti][3] = 0.0f;
    }
    if (blk_per == 0u) {
#if DTR_EARLY_PDL
        TESSERA_PDL_WAIT();
#endif
        return;
    }
    bool input_side = (trellis::word(w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 local = input_side ? (u64(ib0) * (n >> 1u) + u64(ob) * 64u)
                           : (u64(ob) * (k >> 1u) + u64(ib0) * 64u);
    const u8* wg = mat + local * 128ull + (j << 7u) + (lane << 2u);
    u64 sG = (input_side ? u64(n >> 1u) : 64ull) * 128ull;
    u64 pol = evict_pol();
    u32 raw[4];
#pragma unroll
    for (u32 u = 0u; u < 4u; u++) raw[u] = ld_k4(wg + (u << 10u), pol);
#if DTR_EARLY_PDL
    TESSERA_PDL_WAIT();
#endif
    u32 i0 = (lane + 31u) & 31u;
    for (u32 c0 = 0u; c0 < blk_per; c0 += CHUNK) {
        u32 nb = min(CHUNK, blk_per - c0);
        if (c0 > 0u) prim::block_sync();
        u32 wpb = (nb <= 2u) ? (8u / nb) : 2u;
        u32 b = j / wpb, r_base = j - b * wpb;
        if (b < nb && r_base < nr) {
            u32 col = ((ib0 + c0 + b) << 7u) + (lane << 2u);
            float sc[4];
            trellis::load4(suh + col, sc);
            u32 r = r_base;
            if constexpr (NT == 2u) {
                for (; r + wpb < nr; r += 2u * wpb) {
                    float v0[4], v1[4];
                    u32 r2 = r + wpb;
                    trellis::load_x4(x + u64(r0 + r) * k + col, v0);
                    trellis::load_x4(x + u64(r0 + r2) * k + col, v1);
#pragma unroll
                    for (u32 i = 0u; i < 4u; i++) {
                        v0[i] *= sc[i];
                        v1[i] *= sc[i];
                    }
                    if constexpr (!DTR_PRE_ROT) {
                        trellis::wht128(v0, trellis::INV_SQRT128);
                        trellis::wht128(v1, trellis::INV_SQRT128);
                    }
                    trellis::store_bfrag(sm.k.btab + ((r >> 3u) * nb + b) * 512u, r & 7u, lane, v0);
                    trellis::store_bfrag(sm.k.btab + ((r2 >> 3u) * nb + b) * 512u, r2 & 7u, lane, v1);
                }
            }
            for (; r < nr; r += wpb) {
                u32* bdst = sm.k.btab + ((r >> 3u) * nb + b) * 512u;
                trellis::stage_row<true, !DTR_PRE_ROT>(
                    x + u64(r0 + r) * k + col, sc, bdst, r & 7u, lane);
            }
        }
        prim::block_sync();
        const u32* xb = sm.k.btab + (lane << 1u);
        u32 xts = nb * 512u, bstep = xts << 2u;
        for (u32 g = 0u; g < nb; g++) {
            bool has_nxt = (c0 + g + 1u) < blk_per;
            const u8* wg_nxt = wg + sG;
            u32 ba = matmul::smem_addr(xb + g * 512u);
            dir_step<NT, 0u>(wg, wg_nxt, has_nxt, pol, ba, bstep, raw, i0, acc);
            wg = wg_nxt;
        }
    }
}

template <typename S, typename EpiFn>
static __device__ __forceinline__ void reduce_split(
    const float* __restrict__ part, const float* __restrict__ svh,
    const trellis::o_t* __restrict__ other, const u8* __restrict__ bias_p,
    trellis::y_t* __restrict__ out, u32 ob, u32 r0, u32 nr, u32 m, u32 n,
    u32 ks, u32 mode, u32 j, u32 lane, S& sm, EpiFn&& apply_epi) {
    u32 base = (ob << 7u) + (lane << 2u);
    if (ks >= 3u && nr <= 4u) {
        u32 sh_w = (nr == 1u) ? 3u : ((nr == 2u) ? 2u : 1u);
        u32 wp_r = 1u << sh_w, my_dr = j >> sh_w, sub = j & (wp_r - 1u);
        u32 n_sub = min(wp_r, ks);
        if (my_dr < nr && sub < ks) {
            const float* pb = part + (u64(ob) * m + (r0 + my_dr)) * ks * 128u + (lane << 2u);
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
            for (u32 q = sub; q < ks; q += wp_r) {
                float4 w4 = trellis::ld_cg_f4(pb + u64(q) * 128u);
                v[0] += w4.x;
                v[1] += w4.y;
                v[2] += w4.z;
                v[3] += w4.w;
            }
            *reinterpret_cast<float4*>(&sm.out[j][lane << 2u]) =
                make_float4(v[0], v[1], v[2], v[3]);
        }
        prim::block_sync();
        if (j < nr) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            u32 row_base = j << sh_w;
            for (u32 ksub = 0u; ksub < n_sub; ksub++) {
                float t[4];
                trellis::load4(&sm.out[row_base + ksub][lane << 2u], t);
                s[0] += t[0];
                s[1] += t[1];
                s[2] += t[2];
                s[3] += t[3];
            }
            finish_row(s, svh, other, bias_p, out, r0 + j, n, base, mode, apply_epi);
        }
        return;
    }
    for (u32 dr = j; dr < nr; dr += 8u) {
        u32 r = r0 + dr;
        const float* pb = part + (u64(ob) * m + r) * ks * 128u + (lane << 2u);
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
        for (u32 q = 0u; q < ks; q++) {
            float4 w4 = trellis::ld_cg_f4(pb + u64(q) * 128u);
            v[0] += w4.x;
            v[1] += w4.y;
            v[2] += w4.z;
            v[3] += w4.w;
        }
        finish_row(v, svh, other, bias_p, out, r, n, base, mode, apply_epi);
    }
}

template <u32 NT, bool SPLIT, typename S, typename EpiFn, typename StageFn>
static __device__ __forceinline__ void run(
    const trellis::x_t* __restrict__ x, const u8* __restrict__ w,
    const float* __restrict__ suh, const float* __restrict__ svh,
    trellis::y_t* __restrict__ out, float* __restrict__ part, u32* __restrict__ cnt,
    const trellis::o_t* __restrict__ other, const u8* __restrict__ bias_p,
    u32 mode, u32 m, u32 n, u32 k, u32 ks, S& sm, EpiFn&& apply_epi, StageFn&& stage) {
    u32 nblk = n >> 7u;
    u32 ob = SPLIT ? (blockIdx.x % nblk) : blockIdx.x;
    u32 p = SPLIT ? (blockIdx.x / nblk) : 0u;
    u32 r0 = blockIdx.y * (8u * NT);
    if (ob >= nblk || p >= ks || r0 >= m) return;
    u32 nr = min(8u * NT, m - r0), tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u32 blk_per = SPLIT ? ((k >> 7u) / ks) : (k >> 7u), ib0 = SPLIT ? (p * blk_per) : 0u, ek;
    const u8* mat = trellis::expert_mat_b(w, n, k, 8u, trellis::BOOK_PMCGX, 0u, ek);
    float acc[NT][4];
    mma_tile<NT>(x, w, mat, suh, ib0, blk_per, ob, n, k, r0, nr, j, lane, sm, acc);
    if constexpr (SPLIT) {
        (void)stage;
        store_split<NT>(acc, part, ob, m, r0, nr, ks, p, j, lane);
        prim::block_sync();
        static_assert(NT * 1024u * sizeof(u32) >= sizeof(sm.out) &&
                          NT * 1024u < sizeof(sm.k.btab) / sizeof(u32),
                      "sm_last overlaps sm.out");
        // Sits past sm.out, avoiding a WAR race.
        u32& sm_last = sm.k.btab[NT * 1024u];
        if (tid == 0u) {
            u32 cidx = blockIdx.y * nblk + ob;
            u32 done = prim::fetch_add_gpu(cnt + cidx, 1u) + 1u;
            sm_last = (done == ks) ? 1u : 0u;
            if (sm_last) prim::store_relaxed_gpu(cnt + cidx, 0u);
        }
        prim::block_sync();
        if (!sm_last) return;
        TESSERA_PDL_GO();
        reduce_split(part, svh, other, bias_p, out, ob, r0, nr, m, n, ks, mode, j, lane, sm, apply_epi);
    } else {
        (void)part;
        (void)cnt;
        TESSERA_PDL_GO();
        stage(acc, nr, (j << 4u) + (lane >> 2u), lane & 3u, sm.out);
        u32 base = (ob << 7u) + (lane << 2u);
        for (u32 dr = j; dr < nr; dr += 8u) {
            float v[4];
            trellis::load4(&sm.out[dr][lane << 2u], v);
            finish_row(v, svh, other, bias_p, out, r0 + dr, n, base, mode, apply_epi);
        }
    }
}

}  // namespace pmcgx_dec

#endif
