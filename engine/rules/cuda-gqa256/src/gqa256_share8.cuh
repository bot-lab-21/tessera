// Shared-KV FP8 attend for groups of eight rows.

#include "gqa256_share_group.cuh"

#if defined(TESSERA_CUDA)

#ifndef GQA256_FP8_SHARE8_MIN_BLOCKS
#define GQA256_FP8_SHARE8_MIN_BLOCKS 2
#endif

// Byte matrices of 16x16 need a Blackwell tile load.
#ifndef GQA256_FP8_SHARE8_LDM16
#if defined(__CUDA_ARCH__)
#define GQA256_FP8_SHARE8_LDM16 (__CUDA_ARCH__ >= 1200)
#else
#define GQA256_FP8_SHARE8_LDM16 0
#endif
#endif

namespace {

constexpr u32 GQA_SHARE8_THREADS = 128u;
constexpr float GQA_SHARE8_TOP = 8.0f; // log2 of the largest weight

// Warp w owns row pair w, all heads and keys.
struct alignas(256) gqa256_fp8_share8_smem {
    u8 kv[2][2][32][256]; // keys or values, tile parity
    union {
        u64 blk[4][8]; // byte offset | host << 4 | attended keys
        uint2 ent[32];
    } blk_ent[2];
    union {
        u32 row_mask[4][8];
        u32 pte[32];
    } mask_pte[2];
    u32 slot[8], r_base, h0, nh, kv_head, n_blks, t_begin, split_tiles;
};

static_assert(sizeof(gqa256_fp8_share8_smem) <= 33792u, "share8 smem exceeds budget");

struct share8_args {
    const u8 *k, *v, *k_host, *v_host;
    const u32 *prep, *page_table;
    u32 kv_heads, context, page_shift, entries_off, group_cap;
};

// One row pair: the queries, and the running softmax.
struct share8_state {
    u32 q[8][4];         // A operands of eight 32-column steps
    float scale[2];      // per-row FP8 query scale
    float acc[16][2][4]; // 16-column piece, row
    float m[2], l[2];
};

static __device__ __forceinline__ u32 share8_addr(const void* p) {
    return u32(__cvta_generic_to_shared(p));
}

template <u32 SIZE>
static __device__ __forceinline__ void share8_copy(u32 dst, const void* src, u32 bytes) {
#if GQA_ARCH_FP8_MMA
    if constexpr (SIZE == 16u) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
    } else if constexpr (SIZE == 8u) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
    }
#endif
}

// Loads 16 columns of 32 keys as one A operand.
static __device__ __forceinline__ void share8_load_v(u32 v[4], u32 at) {
#if GQA256_FP8_SHARE8_LDM16
    asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(at));
#else
    u32 x[4];
    attn_ldm_x4_ts(x, at);
    v[0] = __byte_perm(x[0], x[1], 0x6420u);
    v[1] = __byte_perm(x[0], x[1], 0x7531u);
    v[2] = __byte_perm(x[2], x[3], 0x6420u);
    v[3] = __byte_perm(x[2], x[3], 0x7531u);
#endif
}

// Spreads every matrix load over all shared memory banks.
static __device__ __forceinline__ u32 share8_swizzle(u32 key) {
    return ((key & 7u) ^ ((key >> 1u) & 4u)) << 4u;
}

// Quantizes this lane's query columns, one scale per row.
static __device__ __forceinline__ void share8_load_q(
    const mma::x_t* q, u32 rows, u32 heads, float scale, share8_state& s,
    const gqa256_fp8_share8_smem& sm) {
    u32 tid = threadIdx.x, g = (tid >> 2u) & 7u, row = sm.r_base + ((tid >> 5u) << 1u);
    float4 f[2][16] = {};
#pragma unroll
    for (u32 r = 0u; r < 2u; r++) {
        if (row + r >= rows || g >= sm.nh) continue;
        const mma::x_t* src = q + u64((row + r) * heads + sm.h0 + g) * 256ull + ((tid & 3u) << 2u);
#pragma unroll
        for (u32 i = 0u; i < 16u; i++) f[r][i] = gqa_load_q4_f32(src + (i << 4u));
    }
#pragma unroll
    for (u32 r = 0u; r < 2u; r++) {
        float most = 0.0f;
#pragma unroll
        for (u32 i = 0u; i < 16u; i++) most = fmaxf(most, gqa_max4(f[r][i]));
        most = fmaxf(most, __shfl_xor_sync(0xFFFFFFFFu, most, 1u));
        most = fmaxf(most, __shfl_xor_sync(0xFFFFFFFFu, most, 2u));
        float inv = (most > 0.0f) ? (448.0f / most) : 0.0f;
        s.scale[r] = ((most > 0.0f) ? (most * (1.0f / 448.0f)) : 1.0f) * scale;
#pragma unroll
        for (u32 i = 0u; i < 16u; i++) {
            s.q[i >> 1u][((i & 1u) << 1u) + r] = gqa_pack_e4m3x4(f[r][i], inv);
        }
    }
}

static __device__ __forceinline__ const uint2* share8_entries(
    const share8_args& a, const gqa256_fp8_share8_smem& sm) {
    return reinterpret_cast<const uint2*>(a.prep + a.entries_off) + u64(sm.r_base >> 3u) * u64(a.group_cap);
}

static __device__ __forceinline__ bool share8_paged(const share8_args& a) {
    return a.page_shift != 0u && a.page_shift != 32u;
}

static __device__ __forceinline__ const u32* share8_pte(
    const share8_args& a, uint2 e, const gqa256_fp8_share8_smem& sm) {
    return a.page_table + u64(sm.slot[e.x >> 29u]) * a.context + (((e.x & 0x1FFFFFFFu) << 2u) >> a.page_shift);
}

// Stores where 32 entries live, and who attends them.
static __device__ __forceinline__ void share8_place_batch(
    const share8_args& a, u32 batch, uint2 e, u32 pte, gqa256_fp8_share8_smem& sm) {
    u32 lane = threadIdx.x & 31u, sh = a.page_shift, pos = (e.x & 0x1FFFFFFFu) << 2u, m = e.y;
    bool paged = share8_paged(a);
    u64 row = paged ? ((u64(pte & 0x3FFFFFFFu) << sh) | u64(pos & ((1u << sh) - 1u)))
                    : kv_row_at(a.page_table, sm.slot[e.x >> 29u], pos, a.context, sh);
    u32 bi = lane & 7u, half = batch & 1u, at = lane >> 3u, used = m | (m >> 16u);
    used |= used >> 8u;
    used |= used >> 4u;
    u32 host = (paged && (pte >> 30u) != 0u) ? 16u : 0u;
    sm.blk_ent[half].blk[at][bi] = ((row * a.kv_heads + sm.kv_head) << 8u) | u64((used & 15u) | host);
    // Transposes 8x8 nibbles: lane = block becomes lane = row.
#pragma unroll
    for (u32 o = 4u; o > 0u; o >>= 1u) {
        u32 low = (o == 4u) ? 0x0000FFFFu : (o == 2u) ? 0x00FF00FFu : 0x0F0F0F0Fu;
        u32 x = __shfl_xor_sync(0xFFFFFFFFu, m, o);
        m = ((bi & o) != 0u) ? ((m & ~low) | ((x & ~low) >> (o << 2u))) : ((m & low) | ((x & low) << (o << 2u)));
    }
    sm.mask_pte[half].row_mask[at][bi] = m;
}

// Resolves tiles 4 * batch onwards at once, before the walk.
static __device__ __forceinline__ void share8_lookup(const share8_args& a, u32 batch, gqa256_fp8_share8_smem& sm) {
    u32 i = ((sm.t_begin + (batch << 2u)) << 3u) + (threadIdx.x & 31u);
    uint2 e = (i < sm.n_blks) ? share8_entries(a, sm)[i] : make_uint2(0u, 0u);
    u32 pte = share8_paged(a) ? *share8_pte(a, e, sm) : 0u;
    share8_place_batch(a, batch, e, pte, sm);
}

// The same in three steps, so copies overlap the walk.
template <u32 STEP>
static __device__ __forceinline__ void share8_lookup_step(
    const share8_args& a, u32 batch, gqa256_fp8_share8_smem& sm) {
    u32 lane = threadIdx.x & 31u, half = batch & 1u;
    if constexpr (STEP == 0u) {
        u32 i = ((sm.t_begin + (batch << 2u)) << 3u) + lane;
        bool ok = i < sm.n_blks;
        share8_copy<8u>(share8_addr(&sm.blk_ent[half].ent[lane]), share8_entries(a, sm) + (ok ? i : 0u), ok ? 8u : 0u);
    } else if constexpr (STEP == 1u) {
        if (share8_paged(a)) {
            share8_copy<4u>(share8_addr(&sm.mask_pte[half].pte[lane]), share8_pte(a, sm.blk_ent[half].ent[lane], sm), 4u);
        }
    } else {
        uint2 e = sm.blk_ent[half].ent[lane];
        u32 pte = share8_paged(a) ? sm.mask_pte[half].pte[lane] : 0u;
        share8_place_batch(a, batch, e, pte, sm);
    }
}

// The same when a block lives in host pages.
static __device__ __forceinline__ void share8_fetch_paged(
    const share8_args& a, u32 values, u32 to, uint4 b, u64 x, u64 y, gqa256_fp8_share8_smem& sm) {
    const u8 *dev = (values != 0u) ? a.v : a.k, *host = (values != 0u) ? a.v_host : a.k_host;
    u8* base = reinterpret_cast<u8*>(sm.kv) - share8_addr(sm.kv);
#pragma unroll 1
    for (u32 i = 0u; i < 4u; i++) {
        u32 bits = (i < 2u) ? b.x : b.z, sub = ((i & 1u) << 1u) + ((threadIdx.x >> 4u) & 1u);
        u32 at = (to ^ (i << 5u)) + (i << 9u);
        u64 off = ((i < 2u) ? x : y) + u64((i & 1u) * (a.kv_heads << 9u));
        bool used = ((bits >> sub) & 1u) != 0u;
        if (used && (bits & 16u) != 0u) {
            *reinterpret_cast<uint4*>(base + at) = *reinterpret_cast<const uint4*>(host + off);
        } else {
            share8_copy<16u>(at, dev + off, used ? 16u : 0u);
        }
    }
}

// Starts copying one K and V tile together.
static __device__ __forceinline__ void share8_fetch_kv(
    const share8_args& a, u32 tile, u32 par, gqa256_fp8_share8_smem& sm) {
    u32 tid = threadIdx.x, odd = (tid >> 4u) & 1u, piece = (tid & 15u) << 4u;
    u32 key = ((tid >> 5u) << 3u) + odd, stride = a.kv_heads << 8u;
    u32 to_k = share8_addr(sm.kv) + (par << 14u) + (key << 8u) + (share8_swizzle(key) ^ piece);
    u32 to_v = to_k + 8192u;
    uint4 b = *reinterpret_cast<const uint4*>(&sm.blk_ent[(tile >> 2u) & 1u].blk[tile & 3u][(tid >> 5u) << 1u]);
    u64 first = u64(odd * stride + piece);
    u64 x = ((u64(b.y) << 32u) | (b.x & ~255u)) + first, y = ((u64(b.w) << 32u) | (b.z & ~255u)) + first;
    if (__builtin_expect(((b.x | b.z) & 16u) != 0u, 0)) {
        share8_fetch_paged(a, 0u, to_k, b, x, y, sm);
        share8_fetch_paged(a, 1u, to_v, b, x, y, sm);
        return;
    }
    u32 m = b.x >> odd, n = b.z >> odd;
    u32 b0 = (m & 1u) << 4u, b1 = (m & 4u) << 2u, b2 = (n & 1u) << 4u, b3 = (n & 4u) << 2u;
    u64 x2 = x + (stride << 1u), y2 = y + (stride << 1u);
    share8_copy<16u>(to_k, a.k + x, b0);
    share8_copy<16u>((to_k ^ 32u) + 512u, a.k + x2, b1);
    share8_copy<16u>((to_k ^ 64u) + 1024u, a.k + y, b2);
    share8_copy<16u>((to_k ^ 96u) + 1536u, a.k + y2, b3);
    share8_copy<16u>(to_v, a.v + x, b0);
    share8_copy<16u>((to_v ^ 32u) + 512u, a.v + x2, b1);
    share8_copy<16u>((to_v ^ 64u) + 1024u, a.v + y, b2);
    share8_copy<16u>((to_v ^ 96u) + 1536u, a.v + y2, b3);
}

// Base-2 logits: s[h] holds keys 8h + 2t and the next.
static __device__ __forceinline__ void share8_score(
    u32 par, const share8_state& st, float s[4][4], const gqa256_fp8_share8_smem& sm) {
    u32 lane = threadIdx.x & 31u, r7 = lane & 7u;
    u32 ka = share8_addr(sm.kv) + (par << 14u) + (r7 << 8u) + (((lane >> 3u) ^ r7) << 4u);
#pragma unroll
    for (u32 h = 0u; h < 4u; h++) s[h][0] = s[h][1] = s[h][2] = s[h][3] = 0.0f;
#pragma unroll
    for (u32 w = 0u; w < 4u; w++) {
        u32 kf[4][4];
#pragma unroll
        for (u32 h = 0u; h < 4u; h++) attn_ldm_x4_s(kf[h], (ka ^ ((w ^ (h & 1u)) << 6u)) + (h << 11u));
#pragma unroll
        for (u32 h = 0u; h < 4u; h++) gqa_mma_fp8(s[h], st.q[w << 1u], kf[h]);
#pragma unroll
        for (u32 h = 0u; h < 4u; h++) gqa_mma_fp8(s[h], st.q[(w << 1u) + 1u], kf[h] + 2u);
    }
#pragma unroll
    for (u32 h = 0u; h < 4u; h++) {
        s[h][0] *= st.scale[0];
        s[h][1] *= st.scale[0];
        s[h][2] *= st.scale[1];
        s[h][3] *= st.scale[1];
    }
}

// Heads 2t and 2t + 1 of one value per head.
static __device__ __forceinline__ float2 share8_heads(float x) {
    u32 at = (threadIdx.x & 3u) << 3u;
    return make_float2(__shfl_sync(0xFFFFFFFFu, x, at), __shfl_sync(0xFFFFFFFFu, x, at + 4u));
}

// Turns logits into FP8 weights, two words per row.
static __device__ __forceinline__ void share8_weigh(
    uint2 on, float s[4][4], share8_state& st, u32 p[2][2]) {
    u32 t = threadIdx.x & 3u;
    float most0, most1;
    if (__builtin_expect((on.x & on.y) == 0xFFFFFFFFu, 1)) {
        float a0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
        float b0 = fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1]));
        most0 = fmaxf(a0, b0);
        float a1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
        float b1 = fmaxf(fmaxf(s[2][2], s[2][3]), fmaxf(s[3][2], s[3][3]));
        most1 = fmaxf(a1, b1);
    } else {
        u32 b0 = on.x >> (t << 1u), b1 = on.y >> (t << 1u);
        float t0[4], t1[4];
#pragma unroll
        for (u32 h = 0u; h < 4u; h++) {
            if ((b0 & (1u << (h << 3u))) == 0u) s[h][0] = attn_neg_inf();
            if ((b0 & (2u << (h << 3u))) == 0u) s[h][1] = attn_neg_inf();
            if ((b1 & (1u << (h << 3u))) == 0u) s[h][2] = attn_neg_inf();
            if ((b1 & (2u << (h << 3u))) == 0u) s[h][3] = attn_neg_inf();
            t0[h] = fmaxf(s[h][0], s[h][1]);
            t1[h] = fmaxf(s[h][2], s[h][3]);
        }
        most0 = fmaxf(fmaxf(t0[0], t0[1]), fmaxf(t0[2], t0[3]));
        most1 = fmaxf(fmaxf(t1[0], t1[1]), fmaxf(t1[2], t1[3]));
    }
    most0 = fmaxf(most0, __shfl_xor_sync(0xFFFFFFFFu, most0, 1u));
    most0 = fmaxf(most0, __shfl_xor_sync(0xFFFFFFFFu, most0, 2u));
    most1 = fmaxf(most1, __shfl_xor_sync(0xFFFFFFFFu, most1, 1u));
    most1 = fmaxf(most1, __shfl_xor_sync(0xFFFFFFFFu, most1, 2u));
    bool r0 = most0 > st.m[0], r1 = most1 > st.m[1];
    if (__any_sync(0xFFFFFFFFu, r0)) {
        float c = 1.0f;
        if (r0) {
            c = gqa_exp2(st.m[0] - most0);
            st.m[0] = most0;
        }
        st.l[0] *= c;
        float2 by = share8_heads(c);
#pragma unroll
        for (u32 i = 0u; i < 16u; i++) {
            st.acc[i][0][0] *= by.x;
            st.acc[i][0][1] *= by.y;
            st.acc[i][0][2] *= by.x;
            st.acc[i][0][3] *= by.y;
        }
    }
    if (__any_sync(0xFFFFFFFFu, r1)) {
        float c = 1.0f;
        if (r1) {
            c = gqa_exp2(st.m[1] - most1);
            st.m[1] = most1;
        }
        st.l[1] *= c;
        float2 by = share8_heads(c);
#pragma unroll
        for (u32 i = 0u; i < 16u; i++) {
            st.acc[i][1][0] *= by.x;
            st.acc[i][1][1] *= by.y;
            st.acc[i][1][2] *= by.x;
            st.acc[i][1][3] *= by.y;
        }
    }
    float up0 = GQA_SHARE8_TOP - st.m[0], up1 = GQA_SHARE8_TOP - st.m[1];
    u32 h0[4], h1[4];
#pragma unroll
    for (u32 h = 0u; h < 4u; h++) {
        float x0 = gqa_exp2(s[h][0] + up0), y0 = gqa_exp2(s[h][1] + up0);
        float x1 = gqa_exp2(s[h][2] + up1), y1 = gqa_exp2(s[h][3] + up1);
        st.l[0] += x0 + y0;
        st.l[1] += x1 + y1;
        h0[h] = u32(gqa_e4m3x2(x0, y0));
        h1[h] = u32(gqa_e4m3x2(x1, y1));
    }
    p[0][0] = h0[0] | (h0[1] << 16u);
    p[0][1] = h0[2] | (h0[3] << 16u);
    p[1][0] = h1[0] | (h1[1] << 16u);
    p[1][1] = h1[2] | (h1[3] << 16u);
}

// Byte mask of the keys this lane weighs, two words.
static __device__ __forceinline__ void share8_keep(u32 mask, u32 keep[2]) {
    mask >>= (threadIdx.x & 3u) << 1u;
#pragma unroll
    for (u32 i = 0u; i < 2u; i++) {
        u32 b = mask >> (i << 4u);
        keep[i] = ((b & 1u) | ((b & 2u) << 7u) | ((b & 0x100u) << 8u) | ((b & 0x200u) << 15u)) * 255u;
    }
}

// Adds one tile. LISTED keeps NaN to its own rows.
template <bool LISTED>
static __device__ __forceinline__ void share8_sum(
    u32 par, uint2 on, const u32 p[2][2], share8_state& st, const gqa256_fp8_share8_smem& sm) {
    u32 lane = threadIdx.x & 31u;
#if GQA256_FP8_SHARE8_LDM16
    u32 key = (lane & 17u) | ((lane & 2u) << 2u) | ((lane & 12u) >> 1u);
#else
    u32 key = lane;
#endif
    u32 va = share8_addr(sm.kv) + 8192u + (par << 14u) + (key << 8u) + share8_swizzle(key);
    u32 keep[2][2];
    if constexpr (LISTED) {
        share8_keep(on.x, keep[0]);
        share8_keep(on.y, keep[1]);
    }
#pragma unroll
    for (u32 i = 0u; i < 16u; i++) {
        u32 v[4];
        share8_load_v(v, va ^ (i << 4u));
#pragma unroll
        for (u32 r = 0u; r < 2u; r++) {
            if constexpr (LISTED) {
                u32 x[4] = {v[0] & keep[r][0], v[1] & keep[r][0], v[2] & keep[r][1], v[3] & keep[r][1]};
                gqa_mma_fp8(st.acc[i][r], x, p[r]);
            } else {
                gqa_mma_fp8(st.acc[i][r], v, p[r]);
            }
        }
    }
}

// Runs one tile with fused prefetch and single barrier.
template <bool LISTED, u32 PAR>
static __device__ __forceinline__ bool share8_step(
    const share8_args& a, u32 n, u32 tiles, share8_state& st, gqa256_fp8_share8_smem& sm) {
    u32 warp = threadIdx.x >> 5u, batch = (n >> 2u) + 1u;
    if (warp == 0u && batch > 1u && (batch << 2u) < tiles) {
        if constexpr (PAR == 0u) {
            if ((n & 2u) == 0u) share8_lookup_step<0u>(a, batch, sm);
            else share8_lookup_step<2u>(a, batch, sm);
        } else {
            if ((n & 2u) == 0u) share8_lookup_step<1u>(a, batch, sm);
        }
    }
    if (n + 1u < tiles) share8_fetch_kv(a, n + 1u, PAR ^ 1u, sm);
    attn_cp_commit();
    uint2 on = *reinterpret_cast<const uint2*>(&sm.mask_pte[(n >> 2u) & 1u].row_mask[n & 3u][warp << 1u]);
    if ((on.x | on.y) != 0u) {
        float s[4][4];
        u32 p[2][2];
        share8_score(PAR, st, s, sm);
        share8_weigh(on, s, st, p);
        share8_sum<LISTED>(PAR, on, p, st, sm);
    }
    if (n + 1u == tiles) return true;
    attn_cp_wait0();
    prim::block_sync();
    return false;
}

// Scores and sums each tile with one barrier per tile.
template <bool LISTED>
static __device__ __forceinline__ void share8_walk(
    const share8_args& a, share8_state& st, gqa256_fp8_share8_smem& sm) {
#pragma unroll
    for (u32 i = 0u; i < 16u; i++) {
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) st.acc[i][0][j] = st.acc[i][1][j] = 0.0f;
    }
    st.m[0] = st.m[1] = -3.402823466e38f;
    st.l[0] = st.l[1] = 0.0f;
    u32 warp = threadIdx.x >> 5u, tiles = sm.split_tiles;
    if (warp < 2u && (warp << 2u) < tiles) share8_lookup(a, warp, sm);
    prim::block_sync();
    share8_fetch_kv(a, 0u, 0u, sm);
    attn_cp_commit();
    attn_cp_wait0();
    prim::block_sync();
    if constexpr (!LISTED) {
#pragma unroll 1
        for (u32 n = 0u;; n += 2u) {
            if (share8_step<false, 0u>(a, n, tiles, st, sm)) break;
            if (share8_step<false, 1u>(a, n + 1u, tiles, st, sm)) break;
        }
    } else {
#pragma unroll 1
        for (u32 n = 0u;; n++) {
            u32 batch = (n >> 2u) + 1u, part = n & 3u;
            if (warp == 0u && batch > 1u && (batch << 2u) < tiles) {
                if (part == 0u) share8_lookup_step<0u>(a, batch, sm);
                if (part == 1u) share8_lookup_step<1u>(a, batch, sm);
                if (part == 2u) share8_lookup_step<2u>(a, batch, sm);
            }
            if (n + 1u < tiles) share8_fetch_kv(a, n + 1u, (n + 1u) & 1u, sm);
            attn_cp_commit();
            uint2 on = *reinterpret_cast<const uint2*>(&sm.mask_pte[(n >> 2u) & 1u].row_mask[n & 3u][warp << 1u]);
            if ((on.x | on.y) != 0u) {
                float s[4][4];
                u32 p[2][2];
                share8_score(n & 1u, st, s, sm);
                share8_weigh(on, s, st, p);
                share8_sum<true>(n & 1u, on, p, st, sm);
            }
            if (n + 1u == tiles) break;
            attn_cp_wait0();
            prim::block_sync();
        }
    }
    attn_cp_wait0();
}

static __device__ __forceinline__ bool share8_has_nan(const share8_state& st) {
    float x = 0.0f;
#pragma unroll
    for (u32 i = 0u; i < 16u; i++) {
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) x += st.acc[i][0][j] + st.acc[i][1][j];
    }
    return isnan(x);
}

static __device__ __forceinline__ void share8_store(
    mma::y_t* out, u32 rows, u32 heads, u32 splits, const share8_state& st, const gqa256_fp8_share8_smem& sm) {
    constexpr float LN2 = 0.6931471805599453f;
    u32 tid = threadIdx.x, g = (tid >> 2u) & 7u, t = tid & 3u;
#if GQA256_FP8_SHARE8_LDM16
    u32 d0 = g, d1 = g + 8u;
#else
    u32 d0 = g << 1u, d1 = d0 + 1u;
#endif
#pragma unroll
    for (u32 r = 0u; r < 2u; r++) {
        u32 row = sm.r_base + ((tid >> 5u) << 1u) + r;
        float l = st.l[r];
        l += __shfl_xor_sync(0xFFFFFFFFu, l, 1u);
        l += __shfl_xor_sync(0xFFFFFFFFu, l, 2u);
        float2 sc = share8_heads((splits > 1u) ? (1.0f / 256.0f) : ((l > 0.0f) ? (1.0f / l) : 0.0f));
        if (row >= rows) continue;
        u64 first = u64(row * heads + sm.h0), step = (splits > 1u) ? splits * 260ull : 256ull;
        mma::y_t* base = out + first * step + ((splits > 1u) ? blockIdx.x * 260ull : 0ull);
#pragma unroll
        for (u32 j = 0u; j < 2u; j++) {
            u32 head = (t << 1u) + j;
            if (head >= sm.nh) continue;
            mma::y_t* to = base + head * step;
            float c = (j == 0u) ? sc.x : sc.y;
#pragma unroll
            for (u32 i = 0u; i < 16u; i++) {
                mma::store_y(to, (i << 4u) + d0, st.acc[i][r][j] * c);
                mma::store_y(to, (i << 4u) + d1, st.acc[i][r][j + 2u] * c);
            }
        }
        if (splits > 1u && t == 0u && g < sm.nh) {
            mma::store_y(base + g * step, 256u, (l == 0.0f) ? attn_neg_inf() : st.m[r] * LN2);
            mma::store_y(base + g * step, 257u, l * (1.0f / 256.0f));
        }
    }
}

static __device__ __forceinline__ void gqa256_fp8_share8_body(
    const mma::x_t* q, const u32* slots, mma::y_t* out, float scale, u32 rows, u32 queries, u32 keys,
    u32 heads, u32 ragged, u32 splits, const share8_args& a, gqa256_fp8_share8_smem& sm) {
    constexpr float LOG2E = 1.4426950408889634f;
    if (!gqa_share_place<8u, GQA_SHARE8_THREADS>(
            a.prep, slots, out, rows, queries, keys, heads, a.kv_heads, ragged, splits, threadIdx.x, sm)) {
        return;
    }
    prim::block_sync();
    share8_state st;
    share8_load_q(q, rows, heads, scale * LOG2E, st, sm);
    share8_walk<false>(a, st, sm);
    if (__builtin_expect(__syncthreads_or(share8_has_nan(st)) != 0, 0)) share8_walk<true>(a, st, sm);
    TESSERA_PDL_GO();
    share8_store(out, rows, heads, splits, st, sm);
}

} // namespace

#endif
