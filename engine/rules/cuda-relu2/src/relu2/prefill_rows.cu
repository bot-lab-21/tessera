// Prefill down projection that reads stored input rows densely.

#include "relu2/prefill.cu"
#include "rowset.cuh"
#if defined(TESSERA_CUDA)

#ifndef R2_ROW_BOOK
#define R2_ROW_BOOK 1
#endif
// Opt-in shared bytes of the `R2_ROW_NT` tile entry.
#ifndef R2_ROW_DYN
#define R2_ROW_DYN (99u * 1024u)
#define R2_ROW_NT 0u
#endif

// A lane's row bytes. `geo` packs width, `off`, `more`.
struct r2p_row_job { u32 own[2], past[2], geo; };

// A warp's tile and first window of block `ob`.
static __device__ __forceinline__ void r2p_row_site(
    const u8* down_w, u32 n, u32 ob, u32 j, u32& tile, u32& win) {
    bool mapped = (trellis::word(down_w, 8u) & R2_ROW_MAP16) != 0u;
    // A warp's sixteen columns share one tile per row.
    tile = mapped ? (j * (n >> 11u) + (ob >> 4u)) : (ob >> 1u);
    win = mapped ? ((ob & 15u) << 1u) : (((ob & 1u) << 4u) + (j << 1u));
}

// A matrix's row starts and widths, in shared memory.
static __device__ __forceinline__ void r2p_row_pattern(r2_row_set set, uint2* pattern, u32 tid) {
    if (tid >= 128u) return;
    uint2 e = make_uint2(trellis::word(set.pattern, tid << 3u),
                         trellis::word(set.pattern, (tid << 3u) + 4u));
    if (e.y < 2u || e.y > 6u) __trap();
    pattern[tid] = e;
}

// A lane's bytes of row `r` in `block`.
static __device__ __forceinline__ r2p_row_job r2p_row_load(
    const u8* block, const uint2* pattern, u32 r, u32 tile, u32 win, u32 half) {
    uint2 e = pattern[r];
    r2_row_span sp = r2_row_span_at(e.y, win, half);
    const u8* tw = block + (e.x + tile * (e.y << 5u));
    uint2 own = *reinterpret_cast<const uint2*>(tw + (sp.at << 3u));
    r2p_row_job job = {{own.x, own.y}, {0u, 0u}, e.y | (sp.off << 3u) | (u32(sp.more) << 10u)};
    if (sp.more) {
        uint2 past = *reinterpret_cast<const uint2*>(tw + (sp.past << 3u));
        job.past[0] = past.x; job.past[1] = past.y;
    }
    return job;
}

// Slots of up to `R2_ROW_SKIP_TI` token tiles skip dead rows.
#if R2_PF_MX8
#define R2P_SKIP(ti) ((ti) <= u32(R2_ROW_SKIP_TI))
#else
#define R2P_SKIP(ti) false
#endif

// As `r2p_row_load`. A dead row asks for nothing.
static __device__ __forceinline__ r2p_row_job r2p_row_load_if(
    bool live, const u8* block, const uint2* pattern, u32 r, u32 tile, u32 win, u32 half) {
    uint2 e = pattern[r];
    r2_row_span sp = r2_row_span_at(e.y, win, half);
    r2p_row_job job = {{0u, 0u}, {0u, 0u}, e.y | (sp.off << 3u) | (u32(sp.more) << 10u)};
    if (live) {
        const u8* tw = block + (e.x + tile * (e.y << 5u));
        uint2 own = *reinterpret_cast<const uint2*>(tw + (sp.at << 3u));
        job.own[0] = own.x; job.own[1] = own.y;
        if (sp.more) {
            uint2 past = *reinterpret_cast<const uint2*>(tw + (sp.past << 3u));
            job.past[0] = past.x; job.past[1] = past.y;
        }
    }
    return job;
}

#if R2_PF_MX8
// The live rows of a chunk, as this warp's bits.
static __device__ __forceinline__ u32 r2p_map_live(
    const u32* tiles, u32 j, u32 lane, u32 active_ti) {
    u32 at = ((((lane >> 3u) << 5u) + ((lane & 7u) << 2u) + (j & 3u)) << 1u) + (j >> 2u);
    u32 any = 0u;
    for (u32 ti = 0u; ti < active_ti; ti++) any |= tiles[ti * R2_PF_TILE + at];
    u32 m = 0u;
#pragma unroll
    for (u32 b = 0u; b < 4u; b++) {
        u32 bal = __ballot_sync(0xFFFFFFFFu, ((any >> (b << 3u)) & 0xFFu) != 0u);
#pragma unroll
        for (u32 p = 0u; p < 4u; p++)
            m |= (((bal >> (p << 3u)) & 0xFFu) != 0u ? 1u : 0u) << ((p << 2u) + b);
    }
    return m;
}
// A lane's rows of each step from those bits.
static __device__ __forceinline__ u32 r2p_map_bits(u32 m, u32 sh) {
    u32 v = m >> sh;
    return (v & 3u) | ((v >> 2u) & 12u) | ((v >> 4u) & 48u) | ((v >> 6u) & 192u);
}
#endif

// A lane's eight code states. Pair lane: `lane ^ mask`.
static __device__ __forceinline__ void r2p_row_states(
    const r2p_row_job& job, u32 mask, u32 half, u32 st[8]) {
    // Four words in a row: the lane's two first.
    u32 w[4] = {job.own[0], job.own[1], __shfl_xor_sync(0xFFFFFFFFu, job.own[0], mask),
                __shfl_xor_sync(0xFFFFFFFFu, job.own[1], mask)};
    if ((job.geo >> 10u) != 0u) { w[2] = job.past[0]; w[3] = job.past[1]; }
    u32 off = (job.geo >> 3u) & 127u, from = (off >> 5u) + (half << 1u);
    bool turn = (from & 2u) != 0u, odd = (from & 1u) != 0u;
    u32 s0 = turn ? w[2] : w[0], s1 = turn ? w[3] : w[1];
    u32 s2 = turn ? w[0] : w[2], s3 = turn ? w[1] : w[3];
    u32 a = odd ? s1 : s0, b = odd ? s2 : s1, c = odd ? s3 : s2;
    r2_row_states_at(trellis::shf_l(b, a, off & 31u), trellis::shf_l(c, b, off & 31u),
                     job.geo & 7u, st);
}

// The activation tiles of the block's token tile.
template <u32 NT>
static __device__ __forceinline__ const u32* r2p_row_slot(
    const float* down_pre_f, u32 chunks, u32 flags, const r2_pf_dn_tile& pt, u64& c_step) {
    c_step = ((flags & R2_DN_SPLIT_HALF) != 0u) ? (2u * R2_PF_SLOT(NT)) : R2_PF_SLOT(NT);
    return reinterpret_cast<const u32*>(down_pre_f) + u64(pt.t) * chunks * c_step
           + (pt.half ? u64(R2_PF_SLOT(NT)) : 0ull);
}

// Activation of channel `ch`, token `tok`, in a tile.
static __device__ __forceinline__ float r2p_row_act(const u32* tile, u32 ch, u32 tok) {
#if R2_PF_MX8
    // Channels sit permuted inside each run of thirty-two.
    u32 c = ch & 31u, ks = ch >> 5u;
    u32 k = (c & 16u) | ((c & 6u) << 1u) | ((c & 8u) >> 2u) | (c & 1u);
    u32 word = tile[((ks << 5u) + (tok << 2u) + ((k >> 2u) & 3u)) * 2u + (k >> 4u)];
    u32 scale = reinterpret_cast<const u8*>(tile + 256u)[(ks << 3u) + tok];
    float a = prim::from_e4m3(u8(word >> ((k & 3u) << 3u)));
    return a * __uint_as_float(scale << 23u);
#else
    u32 kk = ch & 15u;
    u32 pair = tile[(((ch >> 4u) << 5u) + (tok << 2u) + ((kk & 7u) >> 1u)) * 2u + (kk >> 3u)];
    return trellis::half_to_f32((pair >> ((kk & 1u) << 4u)) & 0xFFFFu);
#endif
}

// Adds a tile's exact rows to `acc`. Scratch: `tab`.
template <u32 NT>
static __device__ __forceinline__ void r2p_row_extra(
    const u8* down_w, const u32* slot, u64 c_step, u32 n, const r2_pf_dn_tile& pt, u32 tid,
    float* tab, float acc[NT][4]) {
    constexpr u32 TOKS = NT * 8u, PASS = R2_PF_SLOT(NT) / TOKS;
    r2_row_xs xs = r2_row_exact(down_w, pt.b);
    u32 j = tid >> 5u, lane = tid & 31u;
    u32 col = (pt.ob0 << 7u) + (j << 4u) + (lane >> 2u), tok = (lane & 3u) << 1u;
    for (u32 x0 = xs.from; x0 < xs.to; x0 += PASS) {
        u32 nx = min(PASS, xs.to - x0);
        // Two rows' weights load while the activations do.
        const u16* res = xs.res + u64(x0) * n + col;
        u32 cur0 = res[0], cur1 = res[8], nxt0 = 0u, nxt1 = 0u;
        if (nx > 1u) { nxt0 = res[n]; nxt1 = res[n + 8u]; }
        if (x0 != xs.from) prim::block_sync();
        // Each thread reads one activation for its lanes.
        for (u32 i = tid; i < nx * TOKS; i += R2_THREADS) {
            u32 r = xs.ids[x0 + i / TOKS], ti = (i % TOKS) >> 3u;
            const u32* tile = slot + u64(r >> 7u) * c_step + ti * R2_PF_TILE;
            tab[i] = ti < pt.active_ti ? r2p_row_act(tile, r & 127u, i & 7u) : 0.0f;
        }
        prim::block_sync();
        for (u32 x = 0u; x < nx; x++) {
            float w0 = trellis::half_to_f32(cur0);
            float w1 = trellis::half_to_f32(cur1);
            cur0 = nxt0; cur1 = nxt1;
            if (x + 2u < nx) {
                const u16* ahead = res + u64(x + 2u) * n;
                nxt0 = ahead[0]; nxt1 = ahead[8];
            }
            const float2* row = reinterpret_cast<const float2*>(tab + x * TOKS + tok);
#pragma unroll
            for (u32 ti = 0u; ti < NT; ti++) {
                if (ti >= pt.active_ti) break;
                float2 a = row[ti << 2u];
                acc[ti][0] = fmaf(a.x, w0, acc[ti][0]);
                acc[ti][1] = fmaf(a.y, w0, acc[ti][1]);
                acc[ti][2] = fmaf(a.x, w1, acc[ti][2]);
                acc[ti][3] = fmaf(a.y, w1, acc[ti][3]);
            }
        }
    }
}

#if R2_PF_MX8
// Stages a warp's decoded 32-row step for `ldmatrix`.
template <u32 BOOK>
static __device__ __forceinline__ void r2p_row_stage(
    const r2p_row_job job[2], u32* wst, u32 lane, u32 rows_live = 3u) {
    u32 half = lane >> 4u, pair = lane & 15u, b[2][2];
#pragma unroll
    for (u32 q = 0u; q < 2u; q++) {
        u32 st[8];
        r2p_row_states(job[q], 16u, half, st);
        b[q][0] = trellis::h2x2_e4m3x4(trellis::decode_pair_e4m3_h2<BOOK>(st[0], st[1]),
                                       trellis::decode_pair_e4m3_h2<BOOK>(st[2], st[3]));
        b[q][1] = trellis::h2x2_e4m3x4(trellis::decode_pair_e4m3_h2<BOOK>(st[4], st[5]),
                                       trellis::decode_pair_e4m3_h2<BOOK>(st[6], st[7]));
        if (((rows_live >> q) & 1u) == 0u) { b[q][0] = 0u; b[q][1] = 0u; }
    }
    // Tile permutation. Two rows share each 16-bit field.
    u32 at = ((((pair >> 3u) << 1u) + half) << 3u) + ((pair & 3u) << 1u) + ((pair >> 2u) & 1u);
    *reinterpret_cast<uint4*>(wst + (at << 2u)) = make_uint4(
        trellis::prmt(b[0][0], b[1][0], 0x5140u), trellis::prmt(b[0][0], b[1][0], 0x7362u),
        trellis::prmt(b[0][1], b[1][1], 0x5140u), trellis::prmt(b[0][1], b[1][1], 0x7362u));
}
#endif

// Multiplies one step's staged rows into `NE` token tiles.
template <u32 NT, u32 NE>
static __device__ __forceinline__ void r2p_row_mma(
    const u32* btab, u32 p, u32 lane, const u32 fa[4], const u32* sb4, u32 sa,
    float acc[NT][4]) {
#pragma unroll
    for (u32 t = 0u; t < 4u; t++) {
#pragma unroll
        for (u32 q = 0u; q < ((NE + 3u) >> 2u); q++) {
            u32 ti = (q << 2u) + t;
            if (ti >= NE) continue;
            uint2 b2 = *reinterpret_cast<const uint2*>(
                btab + ti * R2_PF_TILE + p * 64u + (lane << 1u));
            u32 fb[2] = {b2.x, b2.y};
#if R2_PF_MX8
            trellis::mma_mx8_bt(acc[ti], fa, fb, sa, sb4[q], u16(p), u16(t));
#else
            (void)sb4; (void)sa; mma::mma_m16n8k16(acc[ti], fa, fb);
#endif
        }
    }
}

// Multiplies the live tiles, rounded up to a quarter.
template <u32 NT>
static __device__ __forceinline__ void r2p_row_step(
    u32 live, const u32* btab, u32 p, u32 lane, const u32 fa[4], const u32* sb4, u32 sa,
    float acc[NT][4]) {
    constexpr u32 Q = NT / 4u;
    if (live <= Q) r2p_row_mma<NT, Q>(btab, p, lane, fa, sb4, sa, acc);
    else if (live <= 2u * Q) r2p_row_mma<NT, 2u * Q>(btab, p, lane, fa, sb4, sa, acc);
    else if (live <= 3u * Q) r2p_row_mma<NT, 3u * Q>(btab, p, lane, fa, sb4, sa, acc);
    else r2p_row_mma<NT, NT>(btab, p, lane, fa, sb4, sa, acc);
}

// Writes the sums of output block `ob`.
template <u32 NT>
static __device__ __forceinline__ void r2p_row_flush(
    const float acc[NT][4], u32 ob, const u32* meta, const void* down_sv, const void* signs_out,
    void* out, u32 rows, u32 n, u32 count, u32 flags, u32 tid, u32 j, u32 lane,
    r2_pf_dn_smem<1024u, NT>& sm R2P_RUN_P) {
    u32 ob0, t, half, nr;
    bool has1;
    const u32* td;
    const u32* rids;
    r2p_dn_loc<true, NT>(meta, rows, n, count, flags, ob0, has1, t, half, td, nr, rids);
    prim::block_sync();
    if (tid < nr) sm.e.rids[tid] = rids[tid];
    r2p_dn_epi<1024u, NT>(acc, down_sv, signs_out, out, ob, td[0], nr, n, flags, false, j, lane,
                          sm R2P_RUN_A);
}

// `SKIP`: dead rows are not loaded. `ring` holds their masks.
template <u32 BOOK, u32 NT, bool SKIP>
static __device__ __forceinline__ void r2p_row_body(
    const float* down_pre_f, const u32* meta, const u8* down_w, const void* down_sv,
    const void* signs_out, void* out, u32 rows, u32 n, u32 ffn, u32 count, u32 flags,
    const r2_pf_dn_tile& pt, r2_pf_dn_smem<1024u, NT>& sm, uint2* pattern, u32* ring,
    u32 tid R2P_RUN_P) {
    u32 j = tid >> 5u, lane = tid & 31u, chunks = ffn >> 7u;
    u64 c_step;
    const u32* slot = r2p_row_slot<NT>(down_pre_f, chunks, flags, pt, c_step);
    r2_row_set set = r2_row_open(down_w, pt.b);
    r2p_row_pattern(set, pattern, tid);
    u32* wst = sm.k.wtiles[0] + (j << 7u);
    float acc[NT][4] = {};
    const u32* dslot = slot;
#if R2_PF_MX8
    // The lane's live rows, this chunk and the next.
    u32 lv = 0xFFu, lvn = 0xFFu;
    u32 lsrc = (((lane >> 3u) & 1u) << 2u) | (lane & 3u), lsh = ((lane >> 2u) & 1u) << 1u;
    if (SKIP) {
        u32 m0 = r2p_map_live(dslot, j, lane, pt.active_ti);
        if (lane == 0u) ring[j] = m0;
        if (chunks > 1u) {
            u32 m1 = r2p_map_live(dslot + c_step, j, lane, pt.active_ti);
            if (lane == 0u) ring[8u + j] = m1;
        }
    }
#else
    (void)ring;
#endif
    r2p_cp_btab<NT>(sm.k.btab[0], dslot, tid, pt.active_ti);
    prim::block_sync();
    u32 tile, win;
    r2p_row_site(down_w, n, pt.ob0, j, tile, win);
    const u8* block = set.rows;
#if R2_PF_MX8
    // A lane holds two adjacent rows and one window.
    constexpr u32 STEPS = 4u, SA = (BOOK == trellis::BOOK_MUL1_F16) ? 128u : 127u;
    u32 half = lane >> 4u, row0 = (lane & 15u) << 1u;
    r2p_row_job job[2];
    if (SKIP) {
        lv = r2p_map_bits(ring[lsrc], lsh);
        job[0] = r2p_row_load_if((lv & 1u) != 0u, block, pattern, row0, tile, win, half);
        job[1] = r2p_row_load_if((lv & 2u) != 0u, block, pattern, row0 + 1u, tile, win, half);
    } else {
        job[0] = r2p_row_load(block, pattern, row0, tile, win, half);
        job[1] = r2p_row_load(block, pattern, row0 + 1u, tile, win, half);
    }
#else
    constexpr u32 STEPS = 8u, SA = 0u;
    const u32* sb4 = nullptr;
    u32 half = (lane >> 3u) & 1u, row0 = ((lane >> 4u) << 3u) + (lane & 7u);
    r2p_row_job job = r2p_row_load(block, pattern, row0, tile, win, half);
#endif
    for (u32 c = 0u; c < chunks; c++) {
        u32 bs = c & 1u;
        matmul::cp_wait0(); prim::block_sync();
        if (c + 1u < chunks) {
            dslot += c_step; r2p_cp_btab<NT>(sm.k.btab[bs ^ 1u], dslot, tid, pt.active_ti);
        }
        const u32* btab = sm.k.btab[bs];
#if R2_PF_MX8
        u32 sb4[(NT + 3u) >> 2u];
        trellis::load_sb4_mx8<NT, true>(btab, lane, sb4, pt.active_ti);
        if (SKIP) {
            // Probes the chunk after the next for a later sync.
            if (c + 1u < chunks)
                lvn = r2p_map_bits(ring[(((c + 1u) & 3u) << 3u) + lsrc], lsh);
            if (c + 2u < chunks) {
                u32 m2 = r2p_map_live(dslot + c_step, j, lane, pt.active_ti);
                if (lane == 0u) ring[(((c + 2u) & 3u) << 3u) + j] = m2;
            }
        }
#endif
        for (u32 p = 0u; p < STEPS; p++) {
            u32 fa[4];
            // The next rows load while these multiply.
            bool last = p + 1u == STEPS, more = !last || c + 1u < chunks;
            const u8* nb = last ? block + set.block : block;
            u32 next = (last ? 0u : (p + 1u) * (128u / STEPS)) + row0;
#if R2_PF_MX8
            if (SKIP) {
                r2p_row_stage<BOOK>(job, wst, lane, (lv >> (p << 1u)) & 3u);
                if (more) {
                    u32 nl = last ? (lvn & 3u) : ((lv >> ((p + 1u) << 1u)) & 3u);
                    job[0] = r2p_row_load_if((nl & 1u) != 0u, nb, pattern, next, tile, win, half);
                    job[1] = r2p_row_load_if((nl & 2u) != 0u, nb, pattern, next + 1u, tile, win,
                                             half);
                }
            } else {
                r2p_row_stage<BOOK>(job, wst, lane);
                if (more) {
                    job[0] = r2p_row_load(nb, pattern, next, tile, win, half);
                    job[1] = r2p_row_load(nb, pattern, next + 1u, tile, win, half);
                }
            }
#else
            u32 st[8];
            r2p_row_states(job, 8u, half, st);
            *reinterpret_cast<uint4*>(wst + (lane << 2u)) = make_uint4(
                trellis::decode_pair<BOOK, false>(st[0], st[1]),
                trellis::decode_pair<BOOK, false>(st[2], st[3]),
                trellis::decode_pair<BOOK, false>(st[4], st[5]),
                trellis::decode_pair<BOOK, false>(st[6], st[7]));
            if (more) job = r2p_row_load(nb, pattern, next, tile, win, half);
#endif
            // Rows by columns in store, columns by rows in registers.
            mma::ldmatrix_x4_trans(fa, wst + (lane << 2u));
            r2p_row_step<NT>(pt.active_ti, btab, p, lane, fa, sb4, SA, acc);
        }
        block += set.block;
#if R2_PF_MX8
        lv = lvn;
#endif
    }
    trellis::scale_acc<BOOK, NT>(acc);
    // The last chunk leaves the other buffer of tiles free.
    r2p_row_extra<NT>(down_w, slot, c_step, n, pt, tid,
                      reinterpret_cast<float*>(sm.k.btab[chunks & 1u]), acc);
    r2p_row_flush<NT>(acc, pt.ob0, meta, down_sv, signs_out, out, rows, n, count, flags, tid, j,
                      lane, sm R2P_RUN_A);
}

#if R2_PF_MX8
// Plain tile order. One thread block owns each tile.
#define R2P_ST_SLOT 24u
#define R2P_ST_PAIRS (R2P_ST_SLOT >> 1u)
#define R2P_ST_RING (32u * R2P_ST_SLOT + 2u)

// A row's tile offset in bytes, with its width.
static __device__ __forceinline__ void r2p_st_rows(r2_row_set set, u32 ob, u32* rt, u32 t) {
    if (t >= 128u) return;
    u32 at = trellis::word(set.pattern, t << 3u);
    u32 k = trellis::word(set.pattern, (t << 3u) + 4u);
    if (k < 2u || k > 6u || (at & 15u) != 0u) __trap();
    rt[t] = (at + (ob >> 1u) * (k << 5u)) | k;
}

// Tile bit offset of a window's first state.
template <u32 K> static __device__ __forceinline__ u32 r2p_fx_bit(u32 lane) {
    // Sixteen bits before the second code, modulo tile size.
    return (8u * lane + 1u) * K + (lane == 0u ? 256u * K : 0u) - 16u;
}

// Loads a lane's words of one row's tile.
template <u32 K>
static __device__ __forceinline__ void r2p_fx_load_k(const u8* tile, u32 lane, u32 raw[3]) {
    if constexpr (K == 4u) {
        // The lane before holds the word before.
        raw[1] = trellis::word(tile, lane << 2u);
    } else {
        u32 first = r2p_fx_bit<K>(lane) >> 5u;
#pragma unroll
        for (u32 i = 0u; i < 3u; i++) {
            u32 at = first + i;
            if (at >= 8u * K) at -= 8u * K;
            raw[i] = trellis::word(tile, at << 2u);
        }
    }
}

// Decodes a lane's eight weights of one row.
template <u32 K, u32 BOOK>
static __device__ __forceinline__ void r2p_fx_dec_k(const u32 raw[3], u32 lane, u32 b[2]) {
    u32 st[8];
    if constexpr (K == 4u) {
        u32 before = __shfl_sync(0xFFFFFFFFu, raw[1], (lane + 31u) & 31u);
        r2_row_states_at(trellis::shf_l(raw[1], before, 20u), raw[1] << 20u, 4u, st);
    } else {
        u32 sh = r2p_fx_bit<K>(lane) & 31u;
        r2_row_states_at(trellis::shf_l(raw[1], raw[0], sh), trellis::shf_l(raw[2], raw[1], sh), K,
                         st);
    }
    b[0] = trellis::h2x2_e4m3x4(trellis::decode_pair_e4m3_h2<BOOK>(st[0], st[1]),
                                trellis::decode_pair_e4m3_h2<BOOK>(st[2], st[3]));
    b[1] = trellis::h2x2_e4m3x4(trellis::decode_pair_e4m3_h2<BOOK>(st[4], st[5]),
                                trellis::decode_pair_e4m3_h2<BOOK>(st[6], st[7]));
}

// Loads and decodes a lane's eight weights, any width.
template <u32 BOOK>
static __device__ __forceinline__ void r2p_fx_row(const u8* block, u32 v, u32 lane, u32 b[2]) {
    const u8* tile = block + (v & ~15u);
    u32 raw[3];
    switch (v & 7u) {
        case 2u: r2p_fx_load_k<2u>(tile, lane, raw); r2p_fx_dec_k<2u, BOOK>(raw, lane, b); break;
        case 3u: r2p_fx_load_k<3u>(tile, lane, raw); r2p_fx_dec_k<3u, BOOK>(raw, lane, b); break;
        case 4u: r2p_fx_load_k<4u>(tile, lane, raw); r2p_fx_dec_k<4u, BOOK>(raw, lane, b); break;
        case 5u: r2p_fx_load_k<5u>(tile, lane, raw); r2p_fx_dec_k<5u, BOOK>(raw, lane, b); break;
        default: r2p_fx_load_k<6u>(tile, lane, raw); r2p_fx_dec_k<6u, BOOK>(raw, lane, b); break;
    }
}

// Index of a warp's row `i` in a chunk.
static __device__ __forceinline__ u32 r2p_fx_at(u32 warp, u32 i) {
    return ((i >> 1u) << 5u) + (warp << 1u) + (i & 1u);
}

// Next chunk: loads 4-bit rows, prefetches the other rows.
static __device__ __forceinline__ void r2p_fx_next(
    const u8* block, const u32* rt, u32 warp, u32 ks, u32 lane, u32 raw[8]) {
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) {
        u32 v = rt[r2p_fx_at(warp, i)], k = (ks >> (i << 2u)) & 15u;
        if (k == 4u) {
            raw[i] = trellis::word(block, (v & ~15u) + (lane << 2u));
        } else {
            const u8* at = block + (v & ~15u) + ((lane * k) & ~3u);
            asm volatile("prefetch.global.L1 [%0];\n" :: "l"(at));
        }
    }
}

// Stores a lane's two rows, interleaved by column.
static __device__ __forceinline__ void r2p_fx_put(u32* to, const u32 b[2][2]) {
    *reinterpret_cast<uint4*>(to) = make_uint4(
        trellis::prmt(b[0][0], b[1][0], 0x5140u), trellis::prmt(b[0][0], b[1][0], 0x7362u),
        trellis::prmt(b[0][1], b[1][1], 0x5140u), trellis::prmt(b[0][1], b[1][1], 0x7362u));
}

// As `r2p_fx_next`. Width 0 in `kl` leaves a row out.
static __device__ __forceinline__ void r2p_fx_next_live(
    const u8* block, const u32* rt, u32 warp, u32 kl, u32 lane, u32 raw[8]) {
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) {
        u32 v = rt[r2p_fx_at(warp, i)], k = (kl >> (i << 2u)) & 15u;
        if (k == 4u) {
            raw[i] = trellis::word(block, (v & ~15u) + (lane << 2u));
        } else if (k != 0u) {
            const u8* at = block + (v & ~15u) + ((lane * k) & ~3u);
            asm volatile("prefetch.global.L1 [%0];\n" :: "l"(at));
        }
    }
}

// The widths `ks` with 0 for each dead row.
static __device__ __forceinline__ u32 r2p_fx_widths(
    const u32* tiles, u32 warp, u32 lane, u32 active_ti, u32 ks) {
#if R2_PF_MX8
    // A lane: one step and one token.
    u32 at = ((lane >> 3u) << 6u) + ((((lane & 7u) << 2u) + (warp & 3u)) << 1u) + (warp >> 3u);
    u32 any = 0u;
    for (u32 ti = 0u; ti < active_ti; ti++) any |= tiles[ti * R2_PF_TILE + at];
    u32 f = (any >> (((warp >> 2u) & 1u) << 4u)) & 0xFFFFu;
    u32 b0 = __ballot_sync(0xFFFFFFFFu, (f & 0xFFu) != 0u);
    u32 b1 = __ballot_sync(0xFFFFFFFFu, (f >> 8u) != 0u);
    u32 live = 0u;
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) {
        live |= (((b0 >> (p << 3u)) & 0xFFu) != 0u ? 1u : 0u) << (p << 1u);
        live |= (((b1 >> (p << 3u)) & 0xFFu) != 0u ? 2u : 0u) << (p << 1u);
    }
    // A row's bit into its nibble.
    u32 m = (live | (live << 12u)) & 0x000F000Fu;
    m = (m | (m << 6u)) & 0x03030303u;
    m = (m | (m << 3u)) & 0x11111111u;
    return ks & (m * 15u);
#else
    (void)tiles; (void)warp; (void)lane; (void)active_ti;
    return ks;
#endif
}

// `SKIP`: rows dead in the slot are left out.
template <u32 BOOK, u32 NT, bool SKIP>
static __device__ __forceinline__ void r2p_row_body_st(
    const float* down_pre_f, const u32* meta, const u8* down_w, const void* down_sv,
    const void* signs_out, void* out, u32 rows, u32 n, u32 ffn, u32 count, u32 flags,
    const r2_pf_dn_tile& own, r2_pf_dn_smem<1024u, NT>* sm, u32* stage, u32* rt R2P_RUN_P) {
    constexpr u32 SA = (BOOK == trellis::BOOK_MUL1_F16) ? 128u : 127u;
    // Each half of the threads takes one output block.
    u32 o = threadIdx.x >> 8u, tid = threadIdx.x & 255u;
    u32 j = tid >> 5u, lane = tid & 31u, chunks = ffn >> 7u;
    r2_pf_dn_tile pt = own;
    pt.ob0 = own.ob0 + o;
    u64 c_step;
    const u32* slot = r2p_row_slot<NT>(down_pre_f, chunks, flags, pt, c_step);
    r2_row_set set = r2_row_open(down_w, pt.b);
    if ((reinterpret_cast<u64>(set.rows) & 3ull) != 0ull) __trap();
    r2p_st_rows(set, own.ob0, rt, threadIdx.x);
    prim::block_sync();
    float acc[NT][4] = {};
    const u32* dslot = slot;
    const u8* block = set.rows;
    // A warp reads two rows of each step.
    u32 warp = threadIdx.x >> 5u;
    // The idle half's tiles stage two of four steps.
    static_assert(sizeof(sm[1].k.btab) >= 16400u, "staging");
    u32* far = reinterpret_cast<u32*>((reinterpret_cast<u64>(sm[1].k.btab) + 15ull) & ~15ull);
    u32 put = ((((warp >> 3u) << 1u) + (lane & 1u)) << 3u) + ((warp & 3u) << 1u) + ((warp >> 2u) & 1u);
    u32 to = ((lane >> 4u) << 10u) + (((lane & 15u) >> 1u) << 7u) + (put << 2u);
    // The widths of the warp's eight rows, four bits each.
    u32 ks = 0u;
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) ks |= (rt[r2p_fx_at(warp, i)] & 7u) << (i << 2u);
    u32 raw[8];
    u32 kl = ks;
    if (chunks > 0u) {
        if (!SKIP) {
            r2p_fx_next(block, rt, warp, ks, lane, raw);
        } else {
            kl = r2p_fx_widths(dslot, warp, lane, pt.active_ti, ks);
            r2p_fx_next_live(block, rt, warp, kl, lane, raw);
        }
    }
    // One half copies the activation tiles: both halves read them.
    if (o == 0u) r2p_cp_btab_nc<NT>(sm[0].k.btab[0], dslot, tid, pt.active_ti);
    matmul::cp_commit();
    for (u32 c = 0u; c < chunks; c++) {
        const u32* btab = sm[0].k.btab[c & 1u];
        u32 sb4[(NT + 3u) >> 2u];
        bool more = c + 1u < chunks;
#pragma unroll
        for (u32 p = 0u; p < 4u; p++) {
            u32 b[2][2];
#pragma unroll
            for (u32 q = 0u; q < 2u; q++) {
                u32 i = (p << 1u) + q;
                if (((kl >> (i << 2u)) & 15u) == 4u) {
                    u32 w[3] = {0u, raw[i], 0u};
                    r2p_fx_dec_k<4u, BOOK>(w, lane, b[q]);
                } else if (SKIP && ((kl >> (i << 2u)) & 15u) == 0u) {
                    // Dead for every token of the slot: zeros.
                    b[q][0] = 0u;
                    b[q][1] = 0u;
                } else {
                    r2p_fx_row<BOOK>(block, rt[r2p_fx_at(warp, i)], lane, b[q]);
                }
            }
            r2p_fx_put((p < 2u ? stage + (p << 11u) : far + ((p - 2u) << 11u)) + to, b);
        }
        if (more) {
            if (!SKIP) {
                r2p_fx_next(block + set.block, rt, warp, ks, lane, raw);
            } else {
                kl = r2p_fx_widths(dslot + c_step, warp, lane, pt.active_ti, ks);
                r2p_fx_next_live(block + set.block, rt, warp, kl, lane, raw);
            }
        }
        matmul::cp_wait0();
        prim::block_sync();
        if (more) {
            dslot += c_step;
            if (o == 0u) r2p_cp_btab_nc<NT>(sm[0].k.btab[(c & 1u) ^ 1u], dslot, tid, pt.active_ti);
        }
        matmul::cp_commit();
        trellis::load_sb4_mx8<NT, true>(btab, lane, sb4, pt.active_ti);
#pragma unroll
        for (u32 p = 0u; p < 4u; p++) {
            const u32* stg = (p < 2u ? stage + (p << 11u) : far + ((p - 2u) << 11u));
            u32 fa[4];
            mma::ldmatrix_x4_trans(fa, stg + (o << 10u) + (j << 7u) + (lane << 2u));
            r2p_row_step<NT>(pt.active_ti, btab, p, lane, fa, sb4, SA, acc);
        }
        // The staging tiles are free for the next chunk.
        prim::block_sync();
        block += set.block;
    }
    trellis::scale_acc<BOOK, NT>(acc);
    // Each half's free tiles serve its exact rows.
    r2p_row_extra<NT>(down_w, slot, c_step, n, pt, tid,
                      reinterpret_cast<float*>(sm[o].k.btab[chunks & 1u]), acc);
    r2p_row_flush<NT>(acc, pt.ob0, meta, down_sv, signs_out, out, rows, n, count, flags, tid, j,
                      lane, sm[o] R2P_RUN_A);
}
#endif

#if R2_PF_MX8
// After the halves' tiles: two staged steps, row table.
#define R2P_ROW_TAIL (4096u * 4u + 128u * 4u)
#define R2P_ROWS_ST(NT)                                                                            \
    if ((side & R2_ROW_MAP16) == 0u) {                                                             \
        if (R2P_SKIP(pt.active_ti)) {                                                              \
            r2p_row_body_st<R2_ROW_BOOK, NT, true>(down_pre_f, meta, down_w, down_sv, signs_out,   \
                                                   out, rows, n, ffn, count, flags, pt, sm, tail,  \
                                                   tail + 4096u R2P_RUN_A);                        \
        } else {                                                                                   \
            r2p_row_body_st<R2_ROW_BOOK, NT, false>(down_pre_f, meta, down_w, down_sv, signs_out,  \
                                                    out, rows, n, ffn, count, flags, pt, sm, tail, \
                                                    tail + 4096u R2P_RUN_A);                       \
        }                                                                                          \
        return;                                                                                    \
    }
#else
// After the halves' tiles: a pattern for each half.
#define R2P_ROW_TAIL (2u * 128u * 8u)
#define R2P_ROWS_ST(NT)
#endif
// Each thread-block half computes one output block.
#define R2_PF_ROWS(NAME, NT)                                                                       \
    extern "C" __global__ __launch_bounds__(2u * R2_THREADS, 1)                                    \
    void R2_ENTRY(NAME)(R2_PF_DN_ARGS) {                                                           \
        TESSERA_PDL(); (void)dk2; (void)dbook;                                                     \
        if (blockIdx.y >= (meta[0] << (((flags & R2_DN_SPLIT_HALF) != 0u) ? 1u : 0u))) return;     \
        u32 side = trellis::word(down_w, 8u);                                                      \
        if ((side & trellis::SIDE_MASK) != R2_ROW_SIDE || trellis::word(down_w, 0u) != ffn ||      \
            trellis::word(down_w, 4u) != n || (n & 255u) != 0u ||                                  \
            ((side & R2_ROW_MAP16) != 0u && (n & 2047u) != 0u)) {                                  \
            __trap();                                                                              \
        }                                                                                          \
        r2_pf_dn_tile pt;                                                                          \
        u32 status = r2p_dn_start<true, NT>(meta, down_w, rows, n, ffn, count, first, 0u, flags, pt); \
        if (status == 0u) return;                                                                  \
        extern __shared__ __align__(16) u8 dyn[];                                                  \
        typedef r2_pf_dn_smem<1024u, NT> half_t;                                                   \
        static_assert(NT != R2_ROW_NT || 2u * sizeof(half_t) + R2P_ROW_TAIL <= R2_ROW_DYN,         \
                      "shared bytes");                                                             \
        half_t* sm = reinterpret_cast<half_t*>(dyn);                                               \
        u32* tail = reinterpret_cast<u32*>(sm + 2);                                                \
        if (status == 1u) { r2p_dn_zero<true, NT>(pt, out, n, flags, sm[0].e.rids R2P_RUN_A); return; } \
        R2P_ROWS_ST(NT)                                                                            \
        u32 o = threadIdx.x >> 8u;                                                                 \
        pt.ob0 += o;                                                                               \
        if (R2P_SKIP(pt.active_ti)) {                                                              \
            r2p_row_body<R2_ROW_BOOK, NT, true>(down_pre_f, meta, down_w, down_sv, signs_out, out, \
                                                rows, n, ffn, count, flags, pt, sm[o],             \
                                                reinterpret_cast<uint2*>(tail) + (o << 7u),        \
                                                tail + 512u + (o << 5u),                           \
                                                threadIdx.x & 255u R2P_RUN_A);                     \
        } else {                                                                                   \
            r2p_row_body<R2_ROW_BOOK, NT, false>(down_pre_f, meta, down_w, down_sv, signs_out,     \
                                                 out, rows, n, ffn, count, flags, pt, sm[o],       \
                                                 reinterpret_cast<uint2*>(tail) + (o << 7u),       \
                                                 tail + 512u + (o << 5u),                          \
                                                 threadIdx.x & 255u R2P_RUN_A);                    \
        }                                                                                          \
    }
#if R2_PF_MX8
R2_PF_ROWS(r2_pf_dn1_rows_mx8, 8u)
R2_PF_ROWS(r2_pf16_dn1_rows_mx8, 16u)
#else
R2_PF_ROWS(r2_pf_dn1_rows_f16, 8u)
#endif
#undef R2_PF_ROWS

#endif  // TESSERA_CUDA
