// tessera:safe_math
#include <metal_stdlib>

using namespace metal;

// Expert buckets that fit in threadgroup memory.
constant uint TM_GROUP_BUCKETS = 1025u;

// Pass index for ORDER, or 4 when empty.
template <uint ORDER>
static inline uint tm_grp_pass(uint c) {
    if (c == 0u) return 4u;
    if constexpr (ORDER >= 5u) {
        return (c > 32u) ? 0u : ((c > 16u) ? 1u : ((c >= 4u) ? 2u : 3u));
    } else if constexpr (ORDER >= 3u) {
        return (c > 32u) ? 0u : ((c > 16u) ? 1u : ((c >= 5u) ? 2u : 3u));
    } else if constexpr (ORDER == 2u) {
        return (c > 16u) ? 0u : ((c >= 4u) ? 1u : 2u);
    } else if constexpr (ORDER == 1u) {
        return (c > 4u) ? 0u : 1u;
    } else {
        return 0u;
    }
}

// Writes tile descriptors for one expert bucket.
template <uint ORDER>
static inline void tm_grp_put_tiles(
    device uint *tiles, uint b, uint cur, uint t0, uint c, uint mtc, uint bm) {
    if constexpr (ORDER >= 3u) {
        uint q = c / mtc, rem = c % mtc, off = 0u;
        for (uint ti = 0u; ti < mtc; ti++) {
            uint sz = q + uint(ti < rem);
            tiles[3u * t0] = b; tiles[3u * t0 + 1u] = cur + off;
            tiles[3u * t0 + 2u] = sz; off += sz; t0++;
        }
    } else {
        for (uint off = 0u; off < c; off += bm) {
            tiles[3u * t0] = b; tiles[3u * t0 + 1u] = cur + off;
            tiles[3u * t0 + 2u] = min(bm, c - off); t0++;
        }
    }
}

// Single-sweep multi-pass prefix scan when buckets <= 512.
template <uint ORDER>
static inline uint tm_pick_group_fast(
    device const uint *ids, device uint *meta, threadgroup atomic_uint *counts,
    threadgroup atomic_uint *cursor, uint rows, uint count, uint first, uint bm, uint tid,
    threadgroup uint *sg_c, threadgroup uint *sg_t, thread uint &t_nax) {
    uint buckets = count + 1u, b0 = tid, b1 = tid + 256u;
    if (b0 < buckets) atomic_store_explicit(&counts[b0], 0u, memory_order_relaxed);
    if (b1 < buckets) atomic_store_explicit(&counts[b1], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = tid; r < rows; r += 256u) {
        uint raw_id = ids[r];
        uint b = (raw_id >= first && raw_id - first < count) ? (raw_id - first) : count;
        atomic_fetch_add_explicit(&counts[b], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint max_tiles = min(rows, (rows / bm) + buckets);
    device uint *tiles = meta + 1u;
    device uint *order = meta + 1u + 3u * max_tiles;
    uint c0 = (b0 < buckets) ? atomic_load_explicit(&counts[b0], memory_order_relaxed) : 0u;
    uint c1 = (b1 < buckets) ? atomic_load_explicit(&counts[b1], memory_order_relaxed) : 0u;
    uint p0 = tm_grp_pass<ORDER>(c0), p1 = tm_grp_pass<ORDER>(c1);
    uint eb0 = ((ORDER == 4u || ORDER == 6u) && max_tiles == rows && c0 > 32u && bm > 16u) ? 16u : bm;
    uint eb1 = ((ORDER == 4u || ORDER == 6u) && max_tiles == rows && c1 > 32u && bm > 16u) ? 16u : bm;
    uint tc0 = (c0 > 0u) ? ((c0 + eb0 - 1u) / eb0) : 0u;
    uint tc1 = (c1 > 0u) ? ((c1 + eb1 - 1u) / eb1) : 0u;
    uint simd = tid >> 5u, lane = tid & 31u;
    constexpr uint PASSES = (ORDER >= 3u) ? 4u : ((ORDER == 2u) ? 3u : ((ORDER == 1u) ? 2u : 1u));
    uint ce0 = 0u, te0 = 0u, ce1 = 0u, te1 = 0u;
    #pragma unroll
    for (uint p = 0u; p < PASSES; p++) {
        uint mc0 = (p0 == p) ? c0 : 0u, mt0 = (p0 == p) ? tc0 : 0u;
        uint e0 = simd_prefix_exclusive_sum(mc0), et0 = simd_prefix_exclusive_sum(mt0);
        if (p0 == p) { ce0 = e0; te0 = et0; }
        if (lane == 31u) { sg_c[p * 16u + simd] = e0 + mc0; sg_t[p * 16u + simd] = et0 + mt0; }
        uint mc1 = (p1 == p) ? c1 : 0u, mt1 = (p1 == p) ? tc1 : 0u;
        uint e1 = simd_prefix_exclusive_sum(mc1), et1 = simd_prefix_exclusive_sum(mt1);
        if (p1 == p) { ce1 = e1; te1 = et1; }
        if (lane == 31u) {
            sg_c[p * 16u + 8u + simd] = e1 + mc1;
            sg_t[p * 16u + 8u + simd] = et1 + mt1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        constexpr uint SLOTS = PASSES * 16u;
        uint vc0 = (lane < SLOTS) ? sg_c[lane] : 0u;
        uint vt0 = (lane < SLOTS) ? sg_t[lane] : 0u;
        uint pc0 = simd_prefix_exclusive_sum(vc0), pt0 = simd_prefix_exclusive_sum(vt0);
        if (lane < SLOTS) { sg_c[lane] = pc0; sg_t[lane] = pt0; }
        uint half_c = simd_broadcast(pc0 + vc0, ushort(31u));
        uint half_t = simd_broadcast(pt0 + vt0, ushort(31u));
        uint tot_t = half_t;
        if constexpr (PASSES > 2u) {
            uint idx = 32u + lane;
            uint vc1 = (idx < SLOTS) ? sg_c[idx] : 0u;
            uint vt1 = (idx < SLOTS) ? sg_t[idx] : 0u;
            uint pc1 = simd_prefix_exclusive_sum(vc1) + half_c;
            uint pt1 = simd_prefix_exclusive_sum(vt1) + half_t;
            if (idx < SLOTS) { sg_c[idx] = pc1; sg_t[idx] = pt1; }
            tot_t = simd_broadcast(pt1 + vt1, ushort(31u));
            if constexpr (ORDER >= 5u) {
                if (lane == 15u) sg_t[65] = pt1 + vt1;
            }
        }
        if (lane == 0u) sg_t[64] = tot_t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p0 < PASSES) {
        uint cur = sg_c[p0 * 16u + simd] + ce0, t0 = sg_t[p0 * 16u + simd] + te0;
        atomic_store_explicit(&cursor[b0], cur, memory_order_relaxed);
        tm_grp_put_tiles<ORDER>(tiles, b0, cur, t0, c0, tc0, bm);
    }
    if (p1 < PASSES) {
        uint cur = sg_c[p1 * 16u + 8u + simd] + ce1, t0 = sg_t[p1 * 16u + 8u + simd] + te1;
        atomic_store_explicit(&cursor[b1], cur, memory_order_relaxed);
        tm_grp_put_tiles<ORDER>(tiles, b1, cur, t0, c1, tc1, bm);
    }
    uint carry_t = sg_t[64];
    if constexpr (ORDER >= 5u) t_nax = sg_t[65];
    if (tid == 0u) meta[0] = carry_t;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = tid; r < rows; r += 256u) {
        uint raw_id = ids[r];
        uint b = (raw_id >= first && raw_id - first < count) ? (raw_id - first) : count;
        uint pos = atomic_fetch_add_explicit(&cursor[b], 1u, memory_order_relaxed);
        order[pos] = r;
    }
    return carry_t;
}

// Groups routed rows by expert into fixed-size work tiles.
template <typename C, uint FLAGS, uint ORDER = 0u>
static inline uint tm_pick_group_run(
    device const uint *ids, device uint *meta, C counts, C cursor,
    uint rows, uint count, uint first, uint bm, uint tid,
    threadgroup uint *sg_c, threadgroup uint *sg_t, thread uint &t_nax) {
    constexpr mem_flags F = mem_flags(FLAGS);
    uint buckets = count + 1u;
    for (uint e = tid; e < buckets; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(F);
    for (uint r = tid; r < rows; r += 256u) {
        uint raw_id = ids[r];
        uint b = (raw_id >= first && raw_id - first < count) ? (raw_id - first) : count;
        atomic_fetch_add_explicit(&counts[b], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(F);
    uint max_tiles = min(rows, (rows / bm) + buckets);
    device uint *tiles = meta + 1u;
    device uint *order = meta + 1u + 3u * max_tiles;
    uint simd = tid >> 5u, lane = tid & 31u, carry_c = 0u, carry_t = 0u;
    constexpr uint PASSES = (ORDER >= 3u) ? 4u : ((ORDER == 2u) ? 3u : ((ORDER == 1u) ? 2u : 1u));
    for (uint pass = 0u; pass < PASSES; pass++) {
        for (uint base = 0u; base < buckets; base += 256u) {
            uint b = base + tid;
            uint c = (b < buckets) ? atomic_load_explicit(&counts[b], memory_order_relaxed) : 0u;
            bool take;
            if constexpr (ORDER >= 5u) {
                take = (pass == 0u) ? (c > 32u)
                    : ((pass == 1u) ? (c > 16u && c <= 32u)
                    : ((pass == 2u) ? (c >= 4u && c <= 16u) : (c >= 1u && c <= 3u)));
            } else if constexpr (ORDER >= 3u) {
                take = (pass == 0u) ? (c > 32u)
                    : ((pass == 1u) ? (c > 16u && c <= 32u)
                    : ((pass == 2u) ? (c >= 5u && c <= 16u) : (c >= 1u && c <= 4u)));
            } else if constexpr (ORDER == 2u) {
                take = (pass == 0u) ? (c > 16u)
                    : ((pass == 1u) ? (c >= 4u && c <= 16u) : (c >= 1u && c < 4u));
            } else if constexpr (ORDER == 1u) {
                take = (pass == 0u) ? (c > 4u) : (c >= 1u && c <= 4u);
            } else {
                take = (c > 0u);
            }
            uint eff_bm = ((ORDER == 4u || ORDER == 6u) && max_tiles == rows && c > 32u && bm > 16u)
                ? 16u : bm;
            uint mc = take ? c : 0u;
            uint mtc = take ? ((c + eff_bm - 1u) / eff_bm) : 0u;
            uint ce = simd_prefix_exclusive_sum(mc), te = simd_prefix_exclusive_sum(mtc);
            if (lane == 31u) { sg_c[simd] = ce + mc; sg_t[simd] = te + mtc; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0u) {
                uint vc = (lane < 8u) ? sg_c[lane] : 0u, vt = (lane < 8u) ? sg_t[lane] : 0u;
                uint pc = simd_prefix_exclusive_sum(vc), pt = simd_prefix_exclusive_sum(vt);
                if (lane < 8u) { sg_c[lane] = pc; sg_t[lane] = pt; }
                if (lane == 7u) { sg_c[8] = pc + vc; sg_t[8] = pt + vt; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (b < buckets && take) {
                uint cur = carry_c + sg_c[simd] + ce, t0 = carry_t + sg_t[simd] + te;
                atomic_store_explicit(&cursor[b], cur, memory_order_relaxed);
                tm_grp_put_tiles<ORDER>(tiles, b, cur, t0, c, mtc, bm);
            }
            carry_c += sg_c[8]; carry_t += sg_t[8];
            threadgroup_barrier(F);
        }
        if constexpr (ORDER >= 5u) {
            if (pass == 2u) t_nax = carry_t;
        }
    }
    if (tid == 0u) meta[0] = carry_t;
    threadgroup_barrier(F);
    for (uint r = tid; r < rows; r += 256u) {
        uint raw_id = ids[r];
        uint b = (raw_id >= first && raw_id - first < count) ? (raw_id - first) : count;
        uint pos = atomic_fetch_add_explicit(&cursor[b], 1u, memory_order_relaxed);
        order[pos] = r;
    }
    return carry_t;
}

// Dispatches counts to threadgroup memory or device `meta`.
template <uint ORDER>
static inline uint tm_pick_group_disp(
    device const uint *ids, device uint *meta,
    threadgroup atomic_uint *tg_counts, threadgroup atomic_uint *tg_cursor,
    threadgroup uint *sg_c, threadgroup uint *sg_t,
    uint rows, uint count, uint first, uint bm, uint tid, thread uint &t_nax) {
    uint buckets = count + 1u;
    if (buckets <= 512u) {
        return tm_pick_group_fast<ORDER>(
            ids, meta, tg_counts, tg_cursor, rows, count, first, bm, tid, sg_c, sg_t, t_nax);
    }
    if (buckets <= TM_GROUP_BUCKETS) {
        constexpr uint F = uint(mem_flags::mem_threadgroup);
        return tm_pick_group_run<threadgroup atomic_uint *, F, ORDER>(
            ids, meta, tg_counts, tg_cursor, rows, count, first, bm, tid, sg_c, sg_t, t_nax);
    }
    uint max_tiles = min(rows, (rows / bm) + buckets);
    device atomic_uint *counts = (device atomic_uint *)(meta + 1u + 3u * max_tiles + rows);
    constexpr uint F = uint(mem_flags::mem_threadgroup) | uint(mem_flags::mem_device);
    return tm_pick_group_run<device atomic_uint *, F, ORDER>(
        ids, meta, counts, counts + buckets, rows, count, first, bm, tid, sg_c, sg_t, t_nax);
}

static inline uint tm_group_tail_base(uint rows, uint count, uint bm) {
    uint buckets = count + 1u;
    uint max_tiles = min(rows, (rows / bm) + buckets);
    return 1u + 3u * max_tiles + rows + 2u * buckets;
}

#define TM_GROUP_BASE_ARGS                                                                       \
    device const uint *ids [[buffer(0)]], device uint *meta [[buffer(1)]],                       \
    constant uint &rows [[buffer(2)]], constant uint &count [[buffer(3)]],                       \
    constant uint &first [[buffer(4)]], constant uint &bm [[buffer(5)]]

#define TM_GROUP_RUN_DISPATCH(ORDER)                                                             \
    threadgroup atomic_uint tg_counts[TM_GROUP_BUCKETS];                                         \
    threadgroup atomic_uint tg_cursor[TM_GROUP_BUCKETS];                                         \
    threadgroup uint sg_c[72], sg_t[72];                                                         \
    uint t_nax = 0u;                                                                             \
    uint total = tm_pick_group_disp<ORDER>(                                                      \
        ids, meta, tg_counts, tg_cursor, sg_c, sg_t, rows, count, first, bm, tid, t_nax)

#define TM_GROUP_KERNEL(NAME, ORDER)                                                             \
    kernel void NAME(TM_GROUP_BASE_ARGS, uint tid [[thread_index_in_threadgroup]]) {             \
        TM_GROUP_RUN_DISPATCH(ORDER);                                                            \
        (void)total;                                                                             \
        if constexpr ((ORDER) >= 5u) {                                                           \
            if (tid == 0u) {                                                                     \
                uint base = tm_group_tail_base(rows, count, bm);                                 \
                meta[base] = 0u;                                                                 \
                meta[base + 1u] = t_nax;                                                         \
            }                                                                                    \
        }                                                                                        \
    }

static inline void tm_group_put_ind(device uint *meta, uint base, uint slot, uint gx, uint gy) {
    uint o = base + slot * 3u;
    meta[o] = gx;
    meta[o + 1u] = gy;
    meta[o + 2u] = 1u;
}

#define TM_GROUP_IND_KERNEL(NAME, ORDER)                                                         \
    kernel void NAME(                                                                            \
        TM_GROUP_BASE_ARGS,                                                                      \
        constant uint &grid_x [[buffer(6)]], constant uint &swap [[buffer(7)]],                  \
        constant uint &turn_x [[buffer(8)]], constant uint &grid_x2 [[buffer(9)]],               \
        constant uint &grid_x3 [[buffer(10)]],                                                   \
        uint tid [[thread_index_in_threadgroup]]) {                                              \
        TM_GROUP_RUN_DISPATCH(ORDER);                                                            \
        if (tid == 0u) {                                                                         \
            uint base = tm_group_tail_base(rows, count, bm);                                     \
            uint primary = ((ORDER) >= 5u) ? t_nax : total;                                      \
            uint gx0 = ((ORDER) < 5u && swap != 0u) ? total : grid_x;                            \
            uint gy0 = ((ORDER) < 5u && swap != 0u) ? grid_x : primary;                          \
            tm_group_put_ind(meta, base, 0u, gx0, gy0);                                          \
            if (turn_x > 0u) tm_group_put_ind(meta, base, 1u, turn_x, total);                    \
            if (grid_x2 > 0u) tm_group_put_ind(meta, base, 2u, grid_x2, primary);                \
            if (grid_x3 > 0u) tm_group_put_ind(meta, base, 3u, grid_x3, total);                  \
            if constexpr ((ORDER) >= 5u) {                                                       \
                uint t_swiz = total - t_nax;                                                     \
                tm_group_put_ind(meta, base, 4u, grid_x, t_swiz);                                \
                if (grid_x2 > 0u) tm_group_put_ind(meta, base, 5u, grid_x2, t_swiz);             \
            }                                                                                    \
        }                                                                                        \
    }

TM_GROUP_KERNEL(tm_pick_group, 0u)
TM_GROUP_KERNEL(tm_pick_group_hf, 1u)
TM_GROUP_KERNEL(tm_pick_group_lpt, 2u)
TM_GROUP_KERNEL(tm_pick_group_lpt4, 3u)
TM_GROUP_KERNEL(tm_pick_group_lpts, 4u)
TM_GROUP_KERNEL(tm_pick_group_sn, 5u)
TM_GROUP_KERNEL(tm_pick_group_sns, 6u)
TM_GROUP_IND_KERNEL(tm_pick_group_ind, 0u)
TM_GROUP_IND_KERNEL(tm_pick_group_ihf, 1u)
TM_GROUP_IND_KERNEL(tm_pick_group_ilpt, 2u)
TM_GROUP_IND_KERNEL(tm_pick_group_ilpt4, 3u)
TM_GROUP_IND_KERNEL(tm_pick_group_ilpts, 4u)
TM_GROUP_IND_KERNEL(tm_pick_group_isn, 5u)
TM_GROUP_IND_KERNEL(tm_pick_group_isns, 6u)
