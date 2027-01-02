// Fused P2P collective and 4-stream mHC epilogue CUDA kernels.

#include <tessera/1/core>
#include <tessera/1/mma>
#include <tessera/1/matmul>
#include "mhc_common.cuh"
#include "arx_mhc_epilogue.cuh"

#if defined(TESSERA_CUDA)

#ifndef P2P_SHM
#define P2P_SHM false
#endif

#ifndef P2P_MHC_THREADS
#define P2P_MHC_THREADS 256
#endif
#ifndef P2P_MHC_MIN_BLOCKS
#define P2P_MHC_MIN_BLOCKS 1
#endif

#define P2P_MHC_BOUNDS __launch_bounds__(P2P_MHC_THREADS, P2P_MHC_MIN_BLOCKS)

namespace p2p_mhc {
using namespace tessera;
using arx::MhcArgs;

enum class Wire : u32 { Bf16 = 0u, F32 = 1u, Fp8 = 2u };

static constexpr u32 MAX_RANKS = 8u;
#ifndef P2P_MAX_BYTES
#define P2P_MAX_BYTES ((4ull << 20) * 4ull)
#endif
static constexpr u64 MAX_BYTES = P2P_MAX_BYTES;
static constexpr u64 SLOT_BYTES = MAX_BYTES + 4096ull;
static constexpr u32 RING = 4u;
static constexpr u32 CNT_STRIDE = MAX_RANKS + 2u;
static constexpr u64 FP8_CHUNK_BYTES = 1152ull;
static constexpr u64 FP8_SCALE_OFF = 1024ull;
static constexpr u32 TIMEOUT = 1u;

TESSERA_FN u64 slot_off(u64 seq, u32 src, u32 nr) {
    return ((seq & 1ull) * u64(nr) + u64(src)) * SLOT_BYTES;
}

TESSERA_FN u64* tail_of(u64 area, u64 seq, u32 src, u32 nr) {
    return reinterpret_cast<u64*>(area + slot_off(seq, src, nr) + MAX_BYTES);
}

TESSERA_FN u64* ack_of(u64 area, u32 nr, u32 peer) {
    return reinterpret_cast<u64*>(area + 2ull * u64(nr) * SLOT_BYTES) + peer;
}

TESSERA_FN u64* bar_gen(u32* counters, u64 seq, u32 k) {
    u64* base = reinterpret_cast<u64*>(counters + RING * CNT_STRIDE);
    return base + u32(seq & (RING - 1u)) * (2u * MAX_RANKS) + k;
}

TESSERA_FN u32 peer_of(u32 me, u32 k, u32 nr, bool pow2) {
    return pow2 ? (me ^ k) : ((me + k) % nr);
}

TESSERA_FN void st_u4(u64 addr, u32 idx, uint4 v) {
    u32* p = reinterpret_cast<u32*>(addr) + (idx << 2u);
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

TESSERA_FN void st_f4(u64 addr, u32 idx, float4 v) {
    float* p = reinterpret_cast<float*>(addr) + (idx << 2u);
    asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

TESSERA_FN void st_u16(u64 addr, u32 idx, u16 v) {
    u16* p = reinterpret_cast<u16*>(addr) + idx;
    asm volatile("st.global.u16 [%0], %1;" :: "l"(p), "h"(v) : "memory");
}

TESSERA_FN uint4 ld_cv_u4(u64 addr, u32 idx) {
    const u32* p = reinterpret_cast<const u32*>(addr) + (idx << 2u);
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

TESSERA_FN uint4 ld_bf16x8(u64 ptr, u32 idx8, bool aligned) {
    if (aligned) return reinterpret_cast<const uint4*>(ptr)[idx8];
    const u16* q = reinterpret_cast<const u16*>(ptr) + (u64(idx8) << 3u);
    u32 w0 = u32(q[0]) | (u32(q[1]) << 16u);
    u32 w1 = u32(q[2]) | (u32(q[3]) << 16u);
    u32 w2 = u32(q[4]) | (u32(q[5]) << 16u);
    u32 w3 = u32(q[6]) | (u32(q[7]) << 16u);
    return make_uint4(w0, w1, w2, w3);
}

TESSERA_FN prim::Fp8Blk pack_src_fp8(u64 src, u32 b, bool aligned) {
    float4 v0, v1, v2, v3;
    prim::unpack_bf16x8(ld_bf16x8(src, b << 1u, aligned), v0, v1);
    prim::unpack_bf16x8(ld_bf16x8(src, (b << 1u) + 1u, aligned), v2, v3);
    return prim::pack_fp8_blk(v0, v1, v2, v3);
}

TESSERA_FN void st_fp8_peer(u64 slot, u32 b, prim::Fp8Blk blk) {
    u64 p = slot + (u64(b >> 6u) * FP8_CHUNK_BYTES);
    u32 i = b & 63u;
    st_u4(p, i, blk.q);
    st_u16(p + FP8_SCALE_OFF, i, blk.s);
}

TESSERA_FN void st_fp8_loc(u64 slot, u32 b, prim::Fp8Blk blk) {
    u64 p = slot + (u64(b >> 6u) * FP8_CHUNK_BYTES);
    u32 i = b & 63u;
    reinterpret_cast<uint4*>(p)[i] = blk.q;
    reinterpret_cast<u16*>(p + FP8_SCALE_OFF)[i] = blk.s;
}

TESSERA_FN prim::Fp8Blk ld_fp8_peer(u64 slot, u32 b) {
    u64 p = slot + (u64(b >> 6u) * FP8_CHUNK_BYTES);
    u32 i = b & 63u;
    return {ld_cv_u4(p, i), prim::load_fresh(reinterpret_cast<const u16*>(p + FP8_SCALE_OFF) + i)};
}

TESSERA_FN prim::Fp8Blk ld_fp8_loc(u64 slot, u32 b) {
    u64 p = slot + (u64(b >> 6u) * FP8_CHUNK_BYTES);
    u32 i = b & 63u;
    return {reinterpret_cast<const uint4*>(p)[i], reinterpret_cast<const u16*>(p + FP8_SCALE_OFF)[i]};
}

TESSERA_FN bool pm_begin(u32* fault, u64* seq_ptr, u64 timeout, u64& seq, u64& deadline,
                         prim::Timing*& tm) {
    __shared__ int stop;
    __shared__ u64 seq_s;
    deadline = 0ull;
    if (prim::leader_thread()) {
        stop = (*static_cast<volatile u32*>(fault) != 0u) ? 1 : 0;
        seq_s = prim::load_acquire_gpu64(seq_ptr);
        if (timeout != 0ull) deadline = prim::clock_ticks() + timeout;
    }
    prim::block_sync();
    if (stop != 0) return false;
    seq = seq_s;
    tm = reinterpret_cast<prim::Timing*>(seq_ptr + 1);
    if (prim::leader()) prim::timing_begin(tm);
    return true;
}

template <bool TAILS>
TESSERA_FN bool pm_spin(u64 mine, u64 seq, u32 me, u32 nr, u64 want, bool with_self,
                        u64 deadline, u32* fault, int* stop) {
    if (prim::leader_thread()) {
        for (u32 k = 1u; k < nr; k++) {
            u32 peer = TAILS ? (me + nr - k) % nr : (me + k) % nr;
            const u64* p = TAILS ? tail_of(mine, seq, peer, nr) : ack_of(mine, nr, peer);
            for (u32 spin = 1u; prim::load_acquire_sys(p) < want; spin++) {
                if (*static_cast<volatile u32*>(fault) != 0u) { *stop = 1; break; }
                if ((spin & 255u) == 0u && deadline != 0ull && prim::clock_ticks() > deadline) {
                    prim::cas(fault, 0u, TIMEOUT); *stop = 1; break;
                }
                if (spin >= 4096u) prim::pause();
            }
            if (*stop != 0) break;
        }
        if constexpr (TAILS) {
            if (*stop == 0 && with_self) {
                const u64* sp = tail_of(mine, seq, me, nr);
                for (u32 spin = 1u; prim::load_acquire_gpu64(sp) < want; spin++) {
                    if (*static_cast<volatile u32*>(fault) != 0u) { *stop = 1; break; }
                    if ((spin & 255u) == 0u && deadline != 0ull && prim::clock_ticks() > deadline) {
                        prim::cas(fault, 0u, TIMEOUT); *stop = 1; break;
                    }
                    if (spin >= 4096u) prim::pause();
                }
            }
        }
    }
    prim::block_sync();
    return *stop == 0;
}

template <bool SYS>
TESSERA_FN bool pm_last_cta(u32* cnt, u32 nblocks) {
    if constexpr (SYS) prim::fence_sys();
    else __threadfence();
    prim::block_sync();
    if (nblocks <= 1u) return true;
    __shared__ int is_last;
    if (prim::leader_thread()) {
        u32 prev = prim::fetch_add_gpu(cnt, 1u);
        is_last = (prev + 1u == nblocks) ? 1 : 0;
        if (is_last) {
            prim::store_relaxed_gpu(cnt, 0u);
            if constexpr (SYS) prim::fence_sys();
            else __threadfence();
        }
    }
    prim::block_sync();
    return is_last != 0;
}

TESSERA_FN void pm_grid_bar(u32* bar, u64* gen, u64 seq, u32 nblocks) {
    prim::block_sync();
    if (nblocks <= 1u) return;
    if (prim::leader_thread()) {
        u32 prev = prim::fetch_add_gpu(bar, 1u);
        if (prev + 1u == nblocks) {
            prim::store_relaxed_gpu(bar, 0u);
            prim::store_release_gpu64(gen, seq);
        } else {
            for (u32 spin = 1u; prim::load_acquire_gpu64(gen) < seq; spin++) {
                if (spin >= 4096u) prim::pause();
            }
        }
    }
    prim::block_sync();
}

TESSERA_FN void pm_finish(const u64* areas, u32* ci, u64* seq_ptr, u64 seq, u32 me, u32 nr,
                          bool is_last) {
    if (pm_last_cta<P2P_SHM>(ci + 1, gridDim.x) && prim::leader_thread()) {
        if (is_last) {
            prim::timing_end(reinterpret_cast<prim::Timing*>(seq_ptr + 1));
            prim::store_release_gpu64(seq_ptr, seq + 1ull);
            TESSERA_PDL_GO();
        }
        for (u32 k = 1u; k < nr; k++) {
            u32 peer = (me + k) % nr;
            prim::store_release_sys(ack_of(areas[peer], nr, me), seq);
        }
    }
}

TESSERA_FN void cta_range(u32 total, u32 nblocks, u32 al, u32& lo, u32& hi) {
    u32 per = (((total + nblocks - 1u) / nblocks) + (al - 1u)) & ~(al - 1u);
    lo = min(blockIdx.x * per, total);
    hi = min(lo + per, total);
}

template <Wire W>
TESSERA_FN void write_one(u64 rem, u64 self_slot, bool cache, u64 src, u32 n, u32 cblocks,
                          bool al_src) {
    u32 tid = threadIdx.x;
    if constexpr (W == Wire::Fp8) {
        u32 nb = n >> 4u, b0, b1;
        cta_range(nb, cblocks, (nb >= cblocks * 256u) ? 64u : 1u, b0, b1);
        for (u32 b = b0 + tid; b < b1; b += 256u) {
            prim::Fp8Blk blk = pack_src_fp8(src, b, al_src);
            st_fp8_peer(rem, b, blk);
            if (cache) st_fp8_loc(self_slot, b, blk);
        }
    } else if constexpr (W == Wire::Bf16) {
        u32 nq = n >> 3u, q0, q1;
        cta_range(nq, cblocks, 1u, q0, q1);
        for (u32 q = q0 + tid; q < q1; q += 256u) {
            uint4 pk = ld_bf16x8(src, q, al_src);
            st_u4(rem, q, pk);
            if (cache) reinterpret_cast<uint4*>(self_slot)[q] = pk;
        }
    } else {
        u32 nq = n >> 3u, q0, q1;
        cta_range(nq, cblocks, 1u, q0, q1);
        for (u32 q = q0 + tid; q < q1; q += 256u) {
            float4 v0, v1;
            prim::unpack_bf16x8(ld_bf16x8(src, q, al_src), v0, v1);
            st_f4(rem, q << 1u, v0);
            st_f4(rem, (q << 1u) + 1u, v1);
            if (cache) {
                reinterpret_cast<float4*>(self_slot)[q << 1u] = v0;
                reinterpret_cast<float4*>(self_slot)[(q << 1u) + 1u] = v1;
            }
        }
    }
}

template <Wire W>
TESSERA_FN void write_cached(u64 rem, u64 self_slot, u32 n, u32 cblocks) {
    u32 tid = threadIdx.x;
    if constexpr (W == Wire::Fp8) {
        u32 nb = n >> 4u, b0, b1;
        cta_range(nb, cblocks, (nb >= cblocks * 256u) ? 64u : 1u, b0, b1);
        for (u32 b = b0 + tid; b < b1; b += 256u) {
            st_fp8_peer(rem, b, ld_fp8_loc(self_slot, b));
        }
    } else if constexpr (W == Wire::Bf16) {
        u32 nq = n >> 3u, q0, q1;
        cta_range(nq, cblocks, 1u, q0, q1);
        for (u32 q = q0 + tid; q < q1; q += 256u) {
            st_u4(rem, q, reinterpret_cast<const uint4*>(self_slot)[q]);
        }
    } else {
        u32 nq = n >> 3u, q0, q1;
        cta_range(nq, cblocks, 1u, q0, q1);
        for (u32 q = q0 + tid; q < q1; q += 256u) {
            u32 j = q << 1u;
            st_f4(rem, j, reinterpret_cast<const float4*>(self_slot)[j]);
            st_f4(rem, j + 1u, reinterpret_cast<const float4*>(self_slot)[j + 1u]);
        }
    }
}

template <Wire W>
TESSERA_FN bool pm_push_one(const u64* areas, u32* counters, u32* ci, u64 mine, u64 seq, u32 me,
                            u32 nr, u64 src, u32 n, u32 cblocks, bool self_cached,
                            bool need_self_wait, u64 deadline, u32* fault, int* stop) {
    if (blockIdx.x >= cblocks) return true;
    if (!pm_spin<false>(mine, seq, me, nr, seq - 2ull, false, deadline, fault, stop)) return false;
    u64 self_slot = mine + slot_off(seq, me, nr);
    bool al_src = (src & 15ull) == 0ull;
    if (cblocks == 1u && !(nr >= 5u && n >= 3072u)) {
        __shared__ u64 rem[MAX_RANKS];
        u32 tid = threadIdx.x;
        if (tid >= 1u && tid < nr) rem[tid] = areas[(me + tid) % nr] + slot_off(seq, me, nr);
        prim::block_sync();
        if constexpr (W == Wire::Fp8) {
            for (u32 b = tid; b < (n >> 4u); b += 256u) {
                prim::Fp8Blk blk = pack_src_fp8(src, b, al_src);
                if (self_cached) st_fp8_loc(self_slot, b, blk);
                for (u32 k = 1u; k < nr; k++) st_fp8_peer(rem[k], b, blk);
            }
        } else if constexpr (W == Wire::Bf16) {
            for (u32 q = tid; q < (n >> 3u); q += 256u) {
                uint4 pk = ld_bf16x8(src, q, al_src);
                if (self_cached) reinterpret_cast<uint4*>(self_slot)[q] = pk;
                for (u32 k = 1u; k < nr; k++) st_u4(rem[k], q, pk);
            }
        } else {
            for (u32 q = tid; q < (n >> 3u); q += 256u) {
                float4 v0, v1;
                prim::unpack_bf16x8(ld_bf16x8(src, q, al_src), v0, v1);
                if (self_cached) {
                    reinterpret_cast<float4*>(self_slot)[q << 1u] = v0;
                    reinterpret_cast<float4*>(self_slot)[(q << 1u) + 1u] = v1;
                }
                for (u32 k = 1u; k < nr; k++) {
                    st_f4(rem[k], q << 1u, v0);
                    st_f4(rem[k], (q << 1u) + 1u, v1);
                }
            }
        }
    } else {
        bool pow2 = (nr & (nr - 1u)) == 0u;
        for (u32 k = nr - 1u; k >= 1u; k--) {
            u32 dst_r = peer_of(me, k, nr, pow2);
            u64 rem = areas[dst_r] + slot_off(seq, me, nr);
            if (k == nr - 1u || !self_cached) {
                write_one<W>(rem, self_slot, self_cached && (k == nr - 1u), src, n, cblocks, al_src);
            } else {
                write_cached<W>(rem, self_slot, n, cblocks);
            }
            if (k > 1u) pm_grid_bar(ci + 2u + k, bar_gen(counters, seq, k), seq, cblocks);
        }
    }
    if (pm_last_cta<true>(ci + 0, cblocks) && prim::leader_thread()) {
        for (u32 k = 1u; k < nr; k++) {
            prim::store_release_sys(tail_of(areas[(me + k) % nr], seq, me, nr), seq);
        }
        if (need_self_wait) prim::store_release_gpu64(tail_of(mine, seq, me, nr), seq);
    }
    return true;
}

template <Wire W>
TESSERA_FN bool pm_push_rs(const u64* areas, u32* counters, u32* ci, u64 mine, u64 seq, u32 me,
                           u32 nr, u64 base_src, u32 len, u32 n, u32 cblocks, u64 deadline,
                           u32* fault, int* stop) {
    if (blockIdx.x >= cblocks) return true;
    if (!pm_spin<false>(mine, seq, me, nr, seq - 2ull, false, deadline, fault, stop)) return false;
    bool pow2 = (nr & (nr - 1u)) == 0u;
    for (u32 k = nr - 1u; k >= 1u; k--) {
        u32 dst_r = peer_of(me, k, nr, pow2);
        u64 ps = base_src + u64(dst_r) * u64(len) * 2ull;
        u64 rem = areas[dst_r] + slot_off(seq, me, nr);
        write_one<W>(rem, 0ull, false, ps, n, cblocks, (ps & 15ull) == 0ull);
        if (k > 1u) pm_grid_bar(ci + 2u + k, bar_gen(counters, seq, k), seq, cblocks);
    }
    if (pm_last_cta<true>(ci + 0, cblocks) && prim::leader_thread()) {
        for (u32 k = nr - 1u; k >= 1u; k--) {
            u32 dst_r = peer_of(me, k, nr, pow2);
            prim::store_release_sys(tail_of(areas[dst_r], seq, me, nr), seq);
        }
    }
    return true;
}

template <Wire W>
TESSERA_FN uint4 pm_load_y(u64 mine, u64 self_slot, u64 own_src, bool self_cached, bool al_own,
                           u64 seq, u32 elem, u32 me, u32 nr, bool valid) {
    if constexpr (W == Wire::Fp8) {
        bool odd = (threadIdx.x & 1u) != 0u;
        uint4 lo = make_uint4(0u, 0u, 0u, 0u);
        uint4 hi = make_uint4(0u, 0u, 0u, 0u);
        if (valid && !odd) {
            u32 b = elem >> 4u;
            float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 a1 = a0, a2 = a0, a3 = a0;
            for (u32 r = 0u; r < nr; r++) {
                prim::Fp8Blk blk = (r == me)
                    ? (self_cached ? ld_fp8_loc(self_slot, b) : pack_src_fp8(own_src, b, al_own))
                    : ld_fp8_peer(mine + slot_off(seq, r, nr), b);
                float4 v0, v1, v2, v3;
                prim::unpack_fp8_blk(blk, v0, v1, v2, v3);
                a0 = prim::add4(a0, v0);
                a1 = prim::add4(a1, v1);
                a2 = prim::add4(a2, v2);
                a3 = prim::add4(a3, v3);
            }
            lo = prim::pack_bf16x8(a0, a1);
            hi = prim::pack_bf16x8(a2, a3);
        }
        uint4 got = arx::am_fp8_pair(lo, hi, odd);
        return valid ? got : make_uint4(0u, 0u, 0u, 0u);
    } else if constexpr (W == Wire::Bf16) {
        if (!valid) return make_uint4(0u, 0u, 0u, 0u);
        u32 q = elem >> 3u;
        float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 a1 = a0;
        for (u32 r = 0u; r < nr; r++) {
            uint4 pk = (r == me)
                ? (self_cached ? reinterpret_cast<const uint4*>(self_slot)[q]
                               : ld_bf16x8(own_src, q, al_own))
                : ld_cv_u4(mine + slot_off(seq, r, nr), q);
            float4 v0, v1;
            prim::unpack_bf16x8(pk, v0, v1);
            a0 = prim::add4(a0, v0);
            a1 = prim::add4(a1, v1);
        }
        return prim::pack_bf16x8(a0, a1);
    } else {
        if (!valid) return make_uint4(0u, 0u, 0u, 0u);
        u32 q = elem >> 3u;
        u32 j = q << 1u;
        float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 a1 = a0;
        for (u32 r = 0u; r < nr; r++) {
            float4 v0, v1;
            if (r == me) {
                if (self_cached) {
                    v0 = reinterpret_cast<const float4*>(self_slot)[j];
                    v1 = reinterpret_cast<const float4*>(self_slot)[j + 1u];
                } else {
                    prim::unpack_bf16x8(ld_bf16x8(own_src, q, al_own), v0, v1);
                }
            } else {
                const float* p = reinterpret_cast<const float*>(mine + slot_off(seq, r, nr));
                v0 = prim::load_fresh4(p + u64(j) * 4ull);
                v1 = prim::load_fresh4(p + u64(j + 1u) * 4ull);
            }
            a0 = prim::add4(a0, v0);
            a1 = prim::add4(a1, v1);
        }
        return prim::pack_bf16x8(a0, a1);
    }
}

template <Wire W, typename OnPre, typename OnPiece, typename OnAbort>
TESSERA_FN void one_driver(const MhcArgs& a, OnPre&& on_pre, OnPiece&& on_piece,
                           OnAbort&& on_abort) {
    const u64* areas = reinterpret_cast<const u64*>(a.send_p);
    u32* counters = reinterpret_cast<u32*>(a.recv_p);
    u32* fault = reinterpret_cast<u32*>(a.flag_p);
    u64* seq_ptr = reinterpret_cast<u64*>(a.ctl_p);
    __shared__ int stop;
    if (prim::leader_thread()) stop = 0;
    u64 seq = 0ull, deadline = 0ull;
    prim::Timing* tm = nullptr;
    if (!pm_begin(fault, seq_ptr, a.timeout, seq, deadline, tm)) return;
    u64 mine = areas[a.me];
    u32* ci = counters + u32(seq & (RING - 1u)) * CNT_STRIDE;
    u32 cblocks = a.lanes & 0xFFFFu;
    bool staged = (a.lanes >> 16u) != 0u;
    bool self_cached = staged || (cblocks > 1u && W == Wire::Fp8 && !P2P_SHM);
    bool self_wait = self_cached && (gridDim.x > 1u);
    if (!pm_push_one<W>(areas, counters, ci, mine, seq, a.me, a.nr, a.from_p, a.rows * a.dim,
                        cblocks, self_cached, self_wait, deadline, fault, &stop))
        return;
    bool pre = on_pre(0u, a.rows);
    if (!pm_spin<true>(mine, seq, a.me, a.nr, seq, self_wait, deadline, fault, &stop)) {
        if (pre) on_abort();
        return;
    }
    if (prim::leader()) prim::timing_mark(tm);
    u64 self_slot = mine + slot_off(seq, a.me, a.nr);
    bool al_own = (a.from_p & 15ull) == 0ull;
    on_piece(mine, self_slot, a.from_p, self_cached, al_own, 0u, a.rows, seq, pre);
    pm_finish(areas, ci, seq_ptr, seq, a.me, a.nr, true);
}

template <Wire W, typename OnPre, typename OnPiece, typename OnAbort>
TESSERA_FN void rs_driver(const MhcArgs& a, OnPre&& on_pre, OnPiece&& on_piece,
                          OnAbort&& on_abort) {
    const u64* areas = reinterpret_cast<const u64*>(a.send_p);
    u32* counters = reinterpret_cast<u32*>(a.recv_p);
    u32* fault = reinterpret_cast<u32*>(a.flag_p);
    u64* seq_ptr = reinterpret_cast<u64*>(a.ctl_p);
    __shared__ int stop;
    if (prim::leader_thread()) stop = 0;
    u64 seq = 0ull, deadline = 0ull;
    prim::Timing* tm = nullptr;
    if (!pm_begin(fault, seq_ptr, a.timeout, seq, deadline, tm)) return;
    u64 mine = areas[a.me];
    u32 len = a.rows * a.dim;
    u32 cblocks = a.lanes & 0xFFFFu;
    for (u32 r_off = 0u; r_off < a.rows; seq++) {
        u32 cr = min(a.rows - r_off, a.step_rows);
        u32* ci = counters + u32(seq & (RING - 1u)) * CNT_STRIDE;
        u64 base_src = a.from_p + u64(r_off) * u64(a.dim) * 2ull;
        if (!pm_push_rs<W>(areas, counters, ci, mine, seq, a.me, a.nr, base_src, len, cr * a.dim,
                           cblocks, deadline, fault, &stop))
            return;
        bool pre = on_pre(r_off, cr);
        if (!pm_spin<true>(mine, seq, a.me, a.nr, seq, false, deadline, fault, &stop)) {
            if (pre) on_abort();
            return;
        }
        if (r_off == 0u && prim::leader()) prim::timing_mark(tm);
        u64 own_src = base_src + u64(a.me) * u64(len) * 2ull;
        bool al_own = (own_src & 15ull) == 0ull;
        on_piece(mine, 0ull, own_src, false, al_own, r_off, cr, seq, pre);
        bool last = (r_off + cr >= a.rows);
        pm_finish(areas, ci, seq_ptr, seq, a.me, a.nr, last);
        if (last) break;
        r_off += cr;
    }
}

template <Wire W, bool IsRs, bool PreMix, bool W_F32>
TESSERA_FN void rms_body(const MhcArgs& a) {
    __shared__ alignas(16) float sm_c[16][16];
    __shared__ alignas(16) float sm_p[16][4];
    __shared__ alignas(16) float sm_pre[PreMix ? 16 : 1][4];
    __shared__ alignas(16) float sm_inv_h[16];
    __shared__ alignas(16) float sm_inv_p[PreMix ? 16 : 1];
    __shared__ alignas(16) u32 sx[8][16][32];
    __shared__ alignas(16) u32 sw[8][24][32];
    auto on_pre = [&](u32 r0, u32 cr) {
        return arx::am_rms_preload<PreMix, W_F32>(a, r0, r0 + cr, sm_c, sm_p, sm_pre, sw);
    };
    auto on_pc = [&](u64 mine, u64 sslot, u64 own, bool cached, bool al, u32 r0, u32 cr, u64 seq,
                     bool pre) {
        auto load_y = [&](u32 gr, u32 col, bool v) {
            u32 idx = v ? ((IsRs ? (gr - r0) : gr) * a.dim + col) : 0u;
            return pm_load_y<W>(mine, sslot, own, cached, al, seq, idx, a.me, a.nr, v);
        };
        arx::am_rms_piece<PreMix, W_F32>(a, r0, r0 + cr, seq & 1ull, (seq << 16) | 1ull, pre,
                                         load_y, sm_c, sm_p, sm_pre, sm_inv_h, sm_inv_p, sx, sw);
    };
    auto on_ab = [&]() {
        if constexpr (!W_F32) matmul::cp_wait0();
    };
    if constexpr (IsRs) rs_driver<W>(a, on_pre, on_pc, on_ab);
    else one_driver<W>(a, on_pre, on_pc, on_ab);
}

template <Wire W, bool IsRs>
TESSERA_FN void post_body(const MhcArgs& a) {
    __shared__ float sm_c[16];
    __shared__ float sm_p[4];
    auto on_pre = [&](u32 r0, u32 cr) {
        u32 cnt = a.dim >> 3u;
        u32 bpr = (cr < gridDim.x) ? min((cnt + 255u) >> 8u, gridDim.x / cr) : 1u;
        bool pre = blockIdx.x < min(cr, gridDim.x / bpr) * bpr;
        if (pre) arx::am_init_row(a, r0 + blockIdx.x / bpr, threadIdx.x, sm_c, sm_p);
        return pre;
    };
    auto on_pc = [&](u64 mine, u64 sslot, u64 own, bool cached, bool al, u32 r0, u32 cr, u64 seq,
                     bool pre) {
        auto load_y = [&](u32 row, u32 col, bool v) {
            u32 idx = v ? ((IsRs ? (row - r0) : row) * a.dim + col) : 0u;
            return pm_load_y<W>(mine, sslot, own, cached, al, seq, idx, a.me, a.nr, v);
        };
        arx::am_post_piece(a, r0, r0 + cr, pre, load_y, sm_c, sm_p);
    };
    auto on_ab = [&]() {};
    if constexpr (IsRs) rs_driver<W>(a, on_pre, on_pc, on_ab);
    else one_driver<W>(a, on_pre, on_pc, on_ab);
}

}  // namespace p2p_mhc

#if defined(P2P_MHC_SINGLE)
extern "C" __global__ P2P_MHC_BOUNDS void P2P_MHC_SINGLE_NAME(arx::MhcArgs a) {
    TESSERA_PDL_WAIT();
    P2P_MHC_SINGLE_CALL(a);
}
#else
#define PM_DEF(NAME, CALL)                                                      \
    extern "C" __global__ P2P_MHC_BOUNDS void NAME(arx::MhcArgs a) {            \
        TESSERA_PDL_WAIT();                                                     \
        CALL(a);                                                                \
    }
#define PM_W3(P, FN, ...)                                                       \
    PM_DEF(P##_bf16, (p2p_mhc::FN<p2p_mhc::Wire::Bf16, ##__VA_ARGS__>))         \
    PM_DEF(P##_f32, (p2p_mhc::FN<p2p_mhc::Wire::F32, ##__VA_ARGS__>))           \
    PM_DEF(P##_fp8, (p2p_mhc::FN<p2p_mhc::Wire::Fp8, ##__VA_ARGS__>))
#define PM_RMS_SET(P, FN, RS)                                                   \
    PM_W3(P##_rms, FN, RS, false, false)                                        \
    PM_W3(P##_rms_wf32, FN, RS, false, true)                                    \
    PM_W3(P##_pre, FN, RS, true, false)                                         \
    PM_W3(P##_pre_wf32, FN, RS, true, true)

PM_W3(tessera_p2p_mhc_one_post, post_body, false)
PM_W3(tessera_p2p_mhc_rs_post, post_body, true)
PM_RMS_SET(tessera_p2p_mhc_one, rms_body, false)
PM_RMS_SET(tessera_p2p_mhc_rs, rms_body, true)
#endif
#endif
