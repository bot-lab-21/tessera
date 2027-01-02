// Coalesced CUDA multi-Householder Gated DeltaProduct decode kernels.

#include <tessera/1/core>
#include "delta_hh_co_common.cuh"

using namespace tessera;

#if defined(TESSERA_CUDA)

#ifndef CDH_CO_WARPS
#define CDH_CO_WARPS 4
#endif
#ifndef CDH_CO_GROUPS
#define CDH_CO_GROUPS 4
#endif
#define CDH_CO_THREADS (CDH_CO_WARPS * 32)
#define CDH_CO_MAX_GRP(COMMIT)                                                                    \
    (65536 / CDH_CO_THREADS /                                                                     \
     (CDH_CO_WARPS == 2                                                                           \
          ? (CDH_CO_HH == 0 ? 160 : 128)                                                          \
          : ((CDH_CO_HH == 0 || !CDH_CO_LDS4 || (!(COMMIT) && CDH_CO_IO_MASK != 63)) ? 128 : 96)))
#define CDH_CO_RES(COMMIT)                                                                        \
    ((CDH_CO_GROUPS) < CDH_CO_MAX_GRP(COMMIT) ? (CDH_CO_GROUPS) : CDH_CO_MAX_GRP(COMMIT))
static_assert(CDH_CO_WARPS == 2 || CDH_CO_WARPS == 4, "CDH_CO_WARPS");

#ifndef CDH_CO_HH
#define CDH_CO_HH 0
#endif
static_assert(CDH_CO_HH == 0 || (CDH_CO_HH >= 2 && CDH_CO_HH <= 4), "CDH_CO_HH");

#ifndef CDH_CO_IO_MASK
#define CDH_CO_IO_MASK 0
#endif
#ifndef CDH_CO_FAST_EXP
#define CDH_CO_FAST_EXP 0
#endif
#ifndef CDH_CO_EVICT
#define CDH_CO_EVICT 0
#endif
#ifndef CDH_CO_LDS4
#define CDH_CO_LDS4 0
#endif
#ifndef CDH_CO_STATE_FMT
#define CDH_CO_STATE_FMT 0
#endif
static_assert(CDH_CO_STATE_FMT >= 0 && CDH_CO_STATE_FMT <= 2, "CDH_CO_STATE_FMT");

namespace {

constexpr u32 CO_K_SLOTS = (CDH_CO_HH > 0) ? u32(CDH_CO_HH) : 4u;

static_assert(
    sizeof(CoSmem<CDH_CO_WARPS, CO_K_SLOTS, false>) == 384u * CDH_CO_WARPS + (CO_K_SLOTS + 1u) * 512u &&
        sizeof(CoSmem<CDH_CO_WARPS, CO_K_SLOTS, true>) == 256u * CDH_CO_WARPS + CO_K_SLOTS * 512u,
    "CoSmem size");

struct ActiveSlot {
    u32 slot, mask, pos_lane, base;
};

TESSERA_FN bool co_nth_bit(u32 bits, u32 n, u32& lane_out) {
#if defined(__CUDA_ARCH__)
    if (n >= 32u) return false;
    u32 pos;
    asm("fns.b32 %0, %1, 0, %2;" : "=r"(pos) : "r"(bits), "r"(n + 1u));
    if (pos == 0xFFFFFFFFu) return false;
    lane_out = pos;
    return true;
#else
    if (n >= u32(__popc(bits))) return false;
    while (n-- > 0u) bits &= bits - 1u;
    lane_out = u32(__ffs(bits) - 1);
    return true;
#endif
}

// Selects unique active slot `rank` and its first row mask.
TESSERA_FN bool co_pick_slot(
    const u32* slots, const u32* positions, u32 rows, u32 seqs, u32 rank, u32 lane, ActiveSlot& out) {
    if (rows == 1u) {
        u32 s0 = slots[0];
        if (rank != 0u || s0 >= seqs) return false;
        out = {s0, 1u, positions[0], 0u};
        return true;
    }
    if (rows <= 32u) {
        u32 sl = (lane < rows) ? slots[lane] : 0xFFFFFFFFu;
        u32 same = __match_any_sync(0xFFFFFFFFu, sl);
        u32 uniq = __ballot_sync(0xFFFFFFFFu, lane < rows && sl < seqs && (same & ((1u << lane) - 1u)) == 0u);
        u32 pick = 0u;
        if (!co_nth_bit(uniq, rank, pick)) return false;
        out = {__shfl_sync(0xFFFFFFFFu, sl, pick), __shfl_sync(0xFFFFFFFFu, same, pick),
               (lane < rows) ? positions[lane] : 0u, 0u};
        return true;
    }
    u32 target = rank, start_b = 0u;
    if (seqs > rows) {
        u32 left = rank;
        bool found = false;
        for (u32 b = 0u; b < rows && !found; b += 32u) {
            u32 r = b + lane, sl = (r < rows) ? slots[r] : 0xFFFFFFFFu;
            bool fresh = (r < rows) && (sl < seqs);
            if (fresh) {
                for (u32 i = 0u; i < b; i++) {
                    if (slots[i] == sl) { fresh = false; break; }
                }
            }
            u32 same = __match_any_sync(0xFFFFFFFFu, sl);
            u32 uniq = __ballot_sync(0xFFFFFFFFu, fresh && (same & ((1u << lane) - 1u)) == 0u);
            u32 pick = 0u;
            if (co_nth_bit(uniq, left, pick)) {
                target = __shfl_sync(0xFFFFFFFFu, sl, pick);
                start_b = b;
                found = true;
            } else {
                left -= u32(__popc(uniq));
            }
        }
        if (!found) return false;
    } else if (rank >= seqs) {
        return false;
    }
    for (u32 b = start_b; b < rows; b += 32u) {
        u32 r = b + lane;
        u32 mask = __ballot_sync(0xFFFFFFFFu, r < rows && slots[r] == target);
        if (mask != 0u) {
            out = {target, mask, (r < rows) ? positions[r] : 0u, b};
            return true;
        }
    }
    return false;
}

template <u32 WARPS, u32 FIXED_HH, bool COMMIT, u32 IO_MASK>
TESSERA_FN void co_run(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ decay, const float* __restrict__ rate,
    const u32* __restrict__ slots, const u32* __restrict__ positions,
    const float* state, float* __restrict__ out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store) {
    constexpr u32 I_PER = 32u / WARPS;
    constexpr bool BF_Q = (IO_MASK & 1u) != 0u, BF_K = (IO_MASK & 2u) != 0u, BF_V = (IO_MASK & 4u) != 0u;
    constexpr bool BF_DEC = (IO_MASK & 8u) != 0u, BF_B = (IO_MASK & 16u) != 0u, BF_OUT = (IO_MASK & 32u) != 0u;
    if (rows == 0u) return;
    u32 j_tiles = width >> 5u;
    if (j_tiles == 0u) return;
    u32 tmp = blockIdx.x, j_tile = tmp % j_tiles;
    tmp /= j_tiles;
    u32 h = tmp % heads, rank = tmp / heads, tid = threadIdx.x, sg = tid >> 5u, lane = tid & 31u;
    u32 j_sub = lane & 7u, i_sub = lane >> 3u, i_part = (sg << 2u) | i_sub;
    u32 i_base = i_part * I_PER, j_col = (j_tile << 5u) + (j_sub << 2u);
    u32 kh = (heads == kv_heads) ? h : (h / (heads / kv_heads));
    u32 hh = (FIXED_HH > 0u) ? FIXED_HH : (store >> 8u);
    CdhStateStream<CDH_CO_STATE_FMT, CDH_CO_EVICT> stream;
    TESSERA_PDL_WAIT();
    ActiveSlot act;
    if (!co_pick_slot(slots, positions, rows, seqs, rank, lane, act)) return;
    co_run_slot<WARPS, FIXED_HH, COMMIT, CDH_CO_LDS4 != 0, CDH_CO_FAST_EXP != 0, CDH_CO_STATE_FMT, CDH_CO_EVICT>(
        stream, q, k, v, decay, rate, slots, positions, state, out, keep,
        scale, heads, kv_heads, width, rows, store,
        act.slot, h, kh, hh, act.mask, act.pos_lane, act.base,
        tid, sg, lane, j_sub, i_sub, i_part, i_base, j_col,
        BF_Q, BF_K, BF_V, BF_DEC, BF_B, BF_OUT);
}

}  // namespace

#define CO_ENTRY(SYM, COMMIT)                                                                     \
    extern "C" __global__ __launch_bounds__(CDH_CO_THREADS, CDH_CO_RES(COMMIT)) void SYM(         \
        const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,    \
        const float* __restrict__ g, const float* __restrict__ b,                                 \
        const u32* __restrict__ sl, const u32* __restrict__ pos,                                  \
        const float* st, float* __restrict__ y, float* keep,                                      \
        float sc, u32 nseq, u32 nh, u32 nkv, u32 dv, u32 nr, u32 flags) {                         \
        co_run<CDH_CO_WARPS, CDH_CO_HH, COMMIT, CDH_CO_IO_MASK>(                                  \
            q, k, v, g, b, sl, pos, st, y, keep, sc, nseq, nh, nkv, dv, nr, flags);               \
    }

#if CDH_CO_WARPS == 2
#if CDH_CO_IO_MASK != 0
CO_ENTRY(cuda_delta_hh_co128_w2_bf16, false)
CO_ENTRY(cuda_delta_hh_co128_w2_commit_bf16, true)
#else
CO_ENTRY(cuda_delta_hh_co128_w2, false)
CO_ENTRY(cuda_delta_hh_co128_w2_commit, true)
#endif
#else
#if CDH_CO_IO_MASK != 0
CO_ENTRY(cuda_delta_hh_co128_bf16, false)
CO_ENTRY(cuda_delta_hh_co128_commit_bf16, true)
#else
CO_ENTRY(cuda_delta_hh_co128, false)
CO_ENTRY(cuda_delta_hh_co128_commit, true)
#endif
#endif

#endif  // defined(TESSERA_CUDA)
