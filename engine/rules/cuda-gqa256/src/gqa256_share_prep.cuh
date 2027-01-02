// Single-pass hash and windowed prep for shared-KV GQA-256.

#if defined(TESSERA_CUDA)

namespace {

constexpr u32 GQA_SHARE_THREADS = 256u;
constexpr u32 GQA_PREP_WORDS = 8192u;
constexpr u32 GQA_PREP_HT_CAP = 4096u;
constexpr u32 GQA_PREP_HT_MASK = GQA_PREP_HT_CAP - 1u;
constexpr u32 GQA_PREP_HT_SHIFT = 20u;
constexpr u32 GQA_PREP_HASH = 2654435761u;
constexpr u32 GQA_PREP_EMPTY = 0xFFFFFFFFu;
constexpr u32 GQA_PREP_MAX_PROBE = 256u;
constexpr u32 GQA_PREP_OCC_WORDS = 16u;

struct alignas(16) gqa256_share_prep_smem {
    union {
        u32 masks[GQA_PREP_WORDS];
        struct {
            u32 key[GQA_PREP_HT_CAP];
            u32 val[GQA_PREP_HT_CAP];
        } ht;
    } buf;
    union {
        struct {
            u16 wcnt[2][2][8];
            u32 occ[GQA_PREP_OCC_WORDS];
        } win;
        struct {
            u16 bucket[16];
            union {
                u32 hist[32];
                u8 chunk[8][16];
            };
        } rs;
    } scratch;
    u32 from[8];
    u32 to[8];
    u32 min_blk;
    u32 max_blk;
    u32 overflow;
    u32 n_lslots;
    u8 lslot[8];
};

static_assert(sizeof(gqa256_share_prep_smem) <= 33024u, "prep smem exceeds budget");

template <u32 R>
static __device__ __forceinline__ void prep_or_mask(u32* masks, u32 rel, u32 bits) {
    if constexpr (R <= 2u) {
        atomicOr(&masks[rel >> 2u], bits << ((rel & 3u) << 3u));
    } else if constexpr (R <= 4u) {
        atomicOr(&masks[rel >> 1u], bits << ((rel & 1u) << 4u));
    } else {
        atomicOr(&masks[rel], bits);
    }
}

template <u32 R>
static __device__ __forceinline__ u32 prep_load_mask(const u32* masks, u32 rel) {
    if constexpr (R <= 2u) {
        return (masks[rel >> 2u] >> ((rel & 3u) << 3u)) & 0xFFu;
    } else if constexpr (R <= 4u) {
        return (masks[rel >> 1u] >> ((rel & 1u) << 4u)) & 0xFFFFu;
    } else {
        return masks[rel];
    }
}

// Visits in-range picks with 4-key block coalescing.
template <u32 R, typename Emit>
static __device__ __forceinline__ void prep_visit_rows(
    const u32* ids, u32 r_base, u32 picks, u32 p_vec, u32 ls, u32 key_lo, u32 key_hi,
    u32 tid, const gqa256_share_prep_smem& sm, Emit emit) {
#pragma unroll 1
    for (u32 ri = 0u; ri < R; ri++) {
        if (sm.lslot[ri] != ls) continue;
        u32 fr = sm.from[ri], t_end = sm.to[ri];
        u32 c_lo = (fr > key_lo) ? fr : key_lo;
        u32 c_hi = (t_end < key_hi) ? t_end : key_hi;
        if (c_lo >= c_hi) continue;
        u32 c_len = c_hi - c_lo;
        const u32* rp = ids + u64(r_base + ri) * picks;
        u32 r_shift = ri << 2u;
        for (u32 p = tid << 2u; p < p_vec; p += GQA_SHARE_THREADS << 2u) {
            u32 c0 = __ldg(rp + p);
            u32 c1 = __ldg(rp + p + 1u);
            u32 c2 = __ldg(rp + p + 2u);
            u32 c3 = __ldg(rp + p + 3u);
            bool in0 = (c0 - c_lo) < c_len;
            bool in1 = (c1 - c_lo) < c_len;
            bool in2 = (c2 - c_lo) < c_len;
            bool in3 = (c3 - c_lo) < c_len;
            if (in0 || in1 || in2 || in3) {
                u32 b0 = c0 >> 2u;
                if (in0 && in1 && in2 && in3 &&
                    (c1 >> 2u) == b0 && (c2 >> 2u) == b0 && (c3 >> 2u) == b0) {
                    u32 sub = (1u << (c0 & 3u)) | (1u << (c1 & 3u)) |
                              (1u << (c2 & 3u)) | (1u << (c3 & 3u));
                    emit(b0, sub << r_shift);
                } else {
                    if (in0) emit(b0, 1u << (r_shift | (c0 & 3u)));
                    if (in1) emit(c1 >> 2u, 1u << (r_shift | (c1 & 3u)));
                    if (in2) emit(c2 >> 2u, 1u << (r_shift | (c2 & 3u)));
                    if (in3) emit(c3 >> 2u, 1u << (r_shift | (c3 & 3u)));
                }
            }
        }
        if (tid < (picks & 3u)) {
            u32 c = __ldg(rp + p_vec + tid);
            if ((c - c_lo) < c_len) emit(c >> 2u, 1u << (r_shift | (c & 3u)));
        }
    }
}

// Compacts active entries into dst with warp ballots.
template <typename Load>
static __device__ __forceinline__ u32 prep_emit_range(
    gqa256_share_prep_smem& sm, uint2* dst, u32 out_cnt, u32 count,
    u32 tid, u32 warp, u32 lane, Load load) {
    u32 emitted = 0u;
    u32 buf_idx = 0u;
    u32 lane_lt = (1u << lane) - 1u;
    for (u32 b = 0u; b < count; b += GQA_SHARE_THREADS * 2u) {
        u32 i0 = b + tid, k0 = 0u, v0 = 0u;
        bool ok0 = (i0 < count) && load(i0, k0, v0);
        u32 ball0 = __ballot_sync(0xFFFFFFFFu, ok0);
        if (lane == 0u) sm.scratch.win.wcnt[buf_idx][0][warp] = u16(__popc(ball0));
        u32 i1 = i0 + GQA_SHARE_THREADS, k1 = 0u, v1 = 0u;
        bool ok1 = (i1 < count) && load(i1, k1, v1);
        u32 ball1 = __ballot_sync(0xFFFFFFFFu, ok1);
        if (lane == 0u) sm.scratch.win.wcnt[buf_idx][1][warp] = u16(__popc(ball1));
        u32 ranks = __popc(ball0 & lane_lt) | (__popc(ball1 & lane_lt) << 8u);
        prim::block_sync();
        u32 w_off0 = 0u, blk_tot0 = 0u, w_off1 = 0u, blk_tot1 = 0u;
#pragma unroll
        for (u32 w = 0u; w < 8u; w++) {
            u32 c0 = sm.scratch.win.wcnt[buf_idx][0][w];
            u32 c1 = sm.scratch.win.wcnt[buf_idx][1][w];
            if (w < warp) {
                w_off0 += c0;
                w_off1 += c1;
            }
            blk_tot0 += c0;
            blk_tot1 += c1;
        }
        if (ok0) dst[out_cnt + emitted + w_off0 + (ranks & 31u)] = make_uint2(k0, v0);
        emitted += blk_tot0;
        if (ok1) dst[out_cnt + emitted + w_off1 + (ranks >> 8u)] = make_uint2(k1, v1);
        emitted += blk_tot1;
        buf_idx ^= 1u;
    }
    prim::block_sync();
    return emitted;
}

static __device__ __forceinline__ void prep_ht_insert(
    gqa256_share_prep_smem& sm, u32 blk, u32 bits, u32& t_min, u32& t_max, bool& t_ovf) {
    if (blk < t_min) t_min = blk;
    if (blk > t_max) t_max = blk;
    if (t_ovf) return;
    u32 h = (blk * GQA_PREP_HASH) >> GQA_PREP_HT_SHIFT;
#pragma unroll 1
    for (u32 pr = 0u; pr < GQA_PREP_MAX_PROBE; pr++) {
        u32 prev = atomicCAS(&sm.buf.ht.key[h], GQA_PREP_EMPTY, blk);
        if (prev == GQA_PREP_EMPTY || prev == blk) {
            atomicOr(&sm.buf.ht.val[h], bits);
            return;
        }
        h = (h + 1u) & GQA_PREP_HT_MASK;
    }
    t_ovf = true;
}

// Stable 4-bit radix sort ending in dst_entries.
static __device__ __forceinline__ void prep_radix_sort(
    gqa256_share_prep_smem& sm, uint2* dst, u32 out_cnt, u32 n_uniq, u32 min_blk,
    u32 slot_tag, u32 n_passes, u32 tid, u32 warp, u32 lane) {
    u32 lane_lt = (1u << lane) - 1u;
    for (u32 pass = 0u; pass < n_passes; pass++) {
        u32 shift = pass << 2u;
        bool to_smem = (pass & 1u) == 0u;
        bool last_pass = (pass + 1u) == n_passes;
        if (tid < 16u) sm.scratch.rs.hist[tid] = 0u;
        prim::block_sync();
        for (u32 base = 0u; base < n_uniq; base += GQA_SHARE_THREADS) {
            u32 idx = base + tid;
            bool valid = idx < n_uniq;
            u32 k = valid ? (to_smem ? dst[out_cnt + idx].x : sm.buf.ht.key[idx]) : 0u;
            u32 d = valid ? ((k >> shift) & 15u) : 16u;
            u32 peers = __match_any_sync(0xFFFFFFFFu, d);
            if (valid && __popc(peers & lane_lt) == 0u) {
                atomicAdd(&sm.scratch.rs.hist[d], __popc(peers));
            }
        }
        prim::block_sync();
        if (tid < 16u) {
            u32 x = sm.scratch.rs.hist[tid];
            sm.scratch.rs.hist[tid] = 0u;
            u32 s = x;
#pragma unroll
            for (u32 o = 1u; o < 16u; o <<= 1u) {
                u32 up = __shfl_up_sync(0xFFFFu, s, o, 16);
                if (tid >= o) s += up;
            }
            sm.scratch.rs.bucket[tid] = u16(s - x);
        } else if (tid < 32u) {
            sm.scratch.rs.hist[tid] = 0u;
        }
        prim::block_sync();
        for (u32 base = 0u; base < n_uniq; base += GQA_SHARE_THREADS) {
            u32 idx = base + tid;
            bool valid = idx < n_uniq;
            u32 k = 0u, v = 0u;
            if (valid) {
                if (to_smem) {
                    uint2 e = dst[out_cnt + idx];
                    k = e.x;
                    v = e.y;
                } else {
                    k = sm.buf.ht.key[idx];
                    v = sm.buf.ht.val[idx];
                }
            }
            u32 d = valid ? ((k >> shift) & 15u) : 16u;
            u32 peers = __match_any_sync(0xFFFFFFFFu, d);
            u32 intra = __popc(peers & lane_lt);
            if (valid && intra == 0u) sm.scratch.rs.chunk[warp][d] = u8(__popc(peers));
            prim::block_sync();
            if (valid) {
                u32 pos = u32(sm.scratch.rs.bucket[d]) + intra;
#pragma unroll
                for (u32 w = 0u; w < 8u; w++) {
                    if (w < warp) pos += sm.scratch.rs.chunk[w][d];
                }
                if (to_smem) {
                    sm.buf.ht.key[pos] = k;
                    sm.buf.ht.val[pos] = v;
                } else {
                    u32 out_k = last_pass ? (slot_tag | (min_blk + k)) : k;
                    dst[out_cnt + pos] = make_uint2(out_k, v);
                }
            }
            prim::block_sync();
            if (tid < 16u) {
                u32 s = 0u;
#pragma unroll
                for (u32 w = 0u; w < 8u; w++) {
                    s += sm.scratch.rs.chunk[w][tid];
                    sm.scratch.rs.chunk[w][tid] = 0u;
                }
                sm.scratch.rs.bucket[tid] = u16(sm.scratch.rs.bucket[tid] + s);
            }
            prim::block_sync();
        }
    }
}

// Single-pass hash build and radix sort for wide spans.
template <u32 R>
static __device__ __forceinline__ bool prep_hash_slot(
    const u32* ids, uint2* dst, u32 r_base, u32 picks, u32 p_vec, u32 ls, u32 slot_tag,
    u32 tid, u32 warp, u32 lane, u32& out_cnt, gqa256_share_prep_smem& sm) {
    uint4* key4 = reinterpret_cast<uint4*>(sm.buf.ht.key);
    uint4* val4 = reinterpret_cast<uint4*>(sm.buf.ht.val);
    for (u32 i = tid; i < (GQA_PREP_HT_CAP >> 2u); i += GQA_SHARE_THREADS) {
        key4[i] = make_uint4(GQA_PREP_EMPTY, GQA_PREP_EMPTY, GQA_PREP_EMPTY, GQA_PREP_EMPTY);
        val4[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid == 0u) {
        sm.min_blk = GQA_PREP_EMPTY;
        sm.max_blk = 0u;
        sm.overflow = 0u;
    }
    prim::block_sync();

    u32 t_min = GQA_PREP_EMPTY, t_max = 0u;
    bool t_ovf = false;
    prep_visit_rows<R>(
        ids, r_base, picks, p_vec, ls, 0u, 0xFFFFFFFFu, tid, sm,
        [&](u32 b, u32 bits) { prep_ht_insert(sm, b, bits, t_min, t_max, t_ovf); });

    u32 ovf_w = __any_sync(0xFFFFFFFFu, t_ovf) ? 1u : 0u;
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        u32 o_min = __shfl_down_sync(0xFFFFFFFFu, t_min, off);
        u32 o_max = __shfl_down_sync(0xFFFFFFFFu, t_max, off);
        if (o_min < t_min) t_min = o_min;
        if (o_max > t_max) t_max = o_max;
    }
    if (lane == 0u) {
        if (t_min != GQA_PREP_EMPTY) {
            atomicMin(&sm.min_blk, t_min);
            atomicMax(&sm.max_blk, t_max);
        }
        if (ovf_w != 0u) sm.overflow = 1u;
    }
    prim::block_sync();

    if (sm.overflow != 0u) return false;
    u32 min_blk = sm.min_blk, max_blk = sm.max_blk;
    if (min_blk > max_blk) return true;
    u32 range = max_blk - min_blk;
    u32 bits = (range == 0u) ? 0u : (32u - __clz(range));
    u32 n_passes = (((bits + 3u) >> 2u) + 1u) & ~1u;
    bool write_final = n_passes == 0u;
    u32 n_uniq = prep_emit_range(
        sm, dst, out_cnt, GQA_PREP_HT_CAP, tid, warp, lane,
        [&](u32 i, u32& out_k, u32& out_v) {
            u32 k = sm.buf.ht.key[i];
            if (k == GQA_PREP_EMPTY) return false;
            out_k = write_final ? (slot_tag | k) : (k - min_blk);
            out_v = sm.buf.ht.val[i];
            return true;
        });
    if (!write_final) {
        prep_radix_sort(sm, dst, out_cnt, n_uniq, min_blk, slot_tag, n_passes, tid, warp, lane);
    }
    out_cnt += n_uniq;
    return true;
}

// Direct bitmask scan for one window or hash overflow.
template <u32 R>
static __device__ __forceinline__ void prep_win_scan(
    const u32* ids, uint2* dst, u32 r_base, u32 picks, u32 p_vec, u32 ls, u32 slot_tag,
    u32 win_lo, u32 win_hi, bool multi_win, u32 tid, u32 warp, u32 lane, u32& out_cnt,
    gqa256_share_prep_smem& sm) {
    constexpr u32 BLKS_PER_WORD = (R <= 2u) ? 4u : (R <= 4u) ? 2u : 1u;
    constexpr u32 WIN_BLKS = GQA_PREP_WORDS * BLKS_PER_WORD;
    constexpr u32 WIN_SHIFT = (R <= 2u) ? 15u : (R <= 4u) ? 14u : 13u;
    constexpr u32 OCC_BITS = GQA_PREP_OCC_WORDS * 32u;
    if (multi_win) {
        if (tid < GQA_PREP_OCC_WORDS) sm.scratch.win.occ[tid] = 0u;
        if (tid == 0u) sm.max_blk = win_lo;
        prim::block_sync();
    }
    u32 win_hi_eff = win_hi;
    for (u32 w0 = win_lo; w0 < win_hi_eff; w0 += WIN_BLKS) {
        bool first_win = (w0 == win_lo);
        if (multi_win && !first_win) {
            u32 win_idx = (w0 - win_lo) >> WIN_SHIFT;
            if (win_idx < OCC_BITS &&
                ((sm.scratch.win.occ[win_idx >> 5u] >> (win_idx & 31u)) & 1u) == 0u) {
                continue;
            }
        }
        u32 w_blks = (win_hi_eff - w0 < WIN_BLKS) ? (win_hi_eff - w0) : WIN_BLKS;
        u32 w_words = (w_blks + BLKS_PER_WORD - 1u) / BLKS_PER_WORD;
        u32 w_vec4 = (w_words + 3u) >> 2u;
        uint4* masks4 = reinterpret_cast<uint4*>(sm.buf.masks);
        for (u32 i = tid; i < w_vec4; i += GQA_SHARE_THREADS) masks4[i] = make_uint4(0u, 0u, 0u, 0u);
        prim::block_sync();

        bool track_occ = multi_win && first_win;
        if (track_occ) {
            u32 t_occ_lo = 0u, t_occ_hi = 0u, t_max_blk = win_lo;
            prep_visit_rows<R>(
                ids, r_base, picks, p_vec, ls, 0u, 0xFFFFFFFFu, tid, sm,
                [&](u32 b, u32 bits) {
                    u32 end_b = b + 1u;
                    if (end_b > t_max_blk) t_max_blk = end_b;
                    u32 win_idx = (b - win_lo) >> WIN_SHIFT;
                    if (win_idx < 32u) {
                        t_occ_lo |= (1u << win_idx);
                    } else if (win_idx < 64u) {
                        t_occ_hi |= (1u << (win_idx - 32u));
                    } else if (win_idx < OCC_BITS) {
                        atomicOr(&sm.scratch.win.occ[win_idx >> 5u], 1u << (win_idx & 31u));
                    }
                    if ((b - w0) < w_blks) prep_or_mask<R>(sm.buf.masks, b - w0, bits);
                });
            for (u32 off = 16u; off > 0u; off >>= 1u) {
                t_occ_lo |= __shfl_down_sync(0xFFFFFFFFu, t_occ_lo, off);
                t_occ_hi |= __shfl_down_sync(0xFFFFFFFFu, t_occ_hi, off);
                u32 other_max = __shfl_down_sync(0xFFFFFFFFu, t_max_blk, off);
                if (other_max > t_max_blk) t_max_blk = other_max;
            }
            if (lane == 0u) {
                if (t_occ_lo != 0u) atomicOr(&sm.scratch.win.occ[0], t_occ_lo);
                if (t_occ_hi != 0u) atomicOr(&sm.scratch.win.occ[1], t_occ_hi);
                if (t_max_blk > win_lo) atomicMax(&sm.max_blk, t_max_blk);
            }
        } else {
            u32 w_end = w0 + w_blks;
            u32 w_key_lo = w0 << 2u;
            u32 w_key_hi = (w_end >= 0x40000000u) ? 0xFFFFFFFFu : (w_end << 2u);
            prep_visit_rows<R>(
                ids, r_base, picks, p_vec, ls, w_key_lo, w_key_hi, tid, sm,
                [&](u32 b, u32 bits) { prep_or_mask<R>(sm.buf.masks, b - w0, bits); });
        }
        prim::block_sync();
        if (track_occ) {
            if (sm.max_blk < win_hi_eff) win_hi_eff = sm.max_blk;
            if ((sm.scratch.win.occ[0] & 1u) == 0u) continue;
        }
        out_cnt += prep_emit_range(
            sm, dst, out_cnt, w_blks, tid, warp, lane,
            [&](u32 rel, u32& out_k, u32& out_v) {
                u32 m = prep_load_mask<R>(sm.buf.masks, rel);
                if (m == 0u) return false;
                out_k = slot_tag | (w0 + rel);
                out_v = m;
                return true;
            });
    }
}

template <u32 R>
static __device__ __forceinline__ void gqa256_share_prep_body(
    const u32* ids, const u32* slots, const u32* positions, u32* out,
    u32 rows, u32 queries, u32 keys, u32 picks, u32 ragged, u32 before, u32 after,
    u32 entries_off, u32 group_cap, gqa256_share_prep_smem& sm) {
    constexpr u32 BLKS_PER_WORD = (R <= 2u) ? 4u : (R <= 4u) ? 2u : 1u;
    constexpr u32 WIN_BLKS = GQA_PREP_WORDS * BLKS_PER_WORD;
    u32 group = blockIdx.x;
    u32 n_groups = (rows + R - 1u) / R;
    if (group >= n_groups) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 r_base = group * R;
    TESSERA_PDL_WAIT();

    if (tid == 0u) {
        u32 past = (keys > queries) ? (keys - queries) : 0u;
        u32* tmp_slot = sm.buf.masks;
        u32* tmp_lslot = sm.buf.masks + 8u;
        sm.n_lslots = share_init_slots<R>(slots, r_base, rows, queries, ragged, tmp_slot, tmp_lslot);
#pragma unroll
        for (u32 ri = 0u; ri < R; ri++) {
            sm.lslot[ri] = (tmp_lslot[ri] < R) ? u8(tmp_lslot[ri]) : u8(0xFFu);
            u32 r = r_base + ri;
            if (r < rows) {
                u32 pos = (ragged != 0u) ? positions[r] : (past + (r % queries));
                sm.from[ri] = (pos > before) ? (pos - before) : 0u;
                sm.to[ri] = (after < keys && pos < keys - after) ? (pos + after + 1u) : keys;
            } else {
                sm.from[ri] = 0u;
                sm.to[ri] = 0u;
            }
        }
    }
    prim::block_sync();

    uint2* dst_entries = reinterpret_cast<uint2*>(out + entries_off) + u64(group) * u64(group_cap);
    u32 out_cnt = 0u;
    u32 p_vec = picks & ~3u;
    u32 n_ls = sm.n_lslots;

    for (u32 ls = 0u; ls < n_ls; ls++) {
        u32 win_lo = 0xFFFFFFFFu, win_hi = 0u;
#pragma unroll
        for (u32 ri = 0u; ri < R; ri++) {
            if (sm.lslot[ri] == ls && sm.from[ri] < sm.to[ri]) {
                u32 blo = sm.from[ri] >> 2u;
                u32 bhi = ((sm.to[ri] - 1u) >> 2u) + 1u;
                if (blo < win_lo) win_lo = blo;
                if (bhi > win_hi) win_hi = bhi;
            }
        }
        if (win_lo >= win_hi) continue;
        if (ls > 0u) prim::block_sync();
        u32 slot_tag = ls << ((R <= 4u) ? 30u : 29u);
        bool multi_win = (win_hi - win_lo) > WIN_BLKS;
        if (!multi_win) {
            prep_win_scan<R>(
                ids, dst_entries, r_base, picks, p_vec, ls, slot_tag,
                win_lo, win_hi, false, tid, warp, lane, out_cnt, sm);
        } else if (!prep_hash_slot<R>(
                       ids, dst_entries, r_base, picks, p_vec, ls, slot_tag,
                       tid, warp, lane, out_cnt, sm)) {
            prep_win_scan<R>(
                ids, dst_entries, r_base, picks, p_vec, ls, slot_tag,
                win_lo, win_hi, true, tid, warp, lane, out_cnt, sm);
        }
    }
    TESSERA_PDL_GO();
    if (tid == 0u) out[group] = out_cnt;
}

} // namespace

#endif
