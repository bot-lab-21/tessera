// Row-form down projection for decode-sized launches.

#include "relu2/common.cuh"
#include "dispatch.cuh"
#include "shared.cuh"
#if defined(TESSERA_CUDA)

#ifndef R2_ROW_BOOK
#define R2_ROW_BOOK 1
#endif

// Warps that share a tile, each on its own chunks.
#ifndef R2_ROW_PARTS
#define R2_ROW_PARTS 1
#endif

// Rows of a chunk that load at once.
#ifndef R2_ROW_AHEAD
#define R2_ROW_AHEAD 4
#endif

// A lane's words, shift, width and activation of one row.
struct r2_row_job { u32 lw[3], sh, k2; float a; };

// Adds the live rows of chunk `c` into `acc`.
template <u32 BOOK>
static __device__ __forceinline__ void r2_row_chunk(
    r2_row_set set, const u32* rec, u32 c, u32 tile, u32 lane, float acc[8]) {
    const float* act = reinterpret_cast<const float*>(rec);
    u32 m[4] = {rec[128], rec[129], rec[130], rec[131]}, at = 0u;
    auto next = [&]() -> u32 {
        while (at < 4u && m[at] == 0u) at++;
        if (at == 4u) return 128u;
        u32 bit = u32(__ffs(int(m[at]))) - 1u;
        m[at] &= m[at] - 1u;
        return (at << 5u) + bit;
    };
    auto load = [&](u32 r, r2_row_job& job) {
        r2_row_ref g = r2_row_at(set, (c << 7u) + r);
        job.sh = r2_row_words(r2_row_tile(g, tile), g.k2, lane, job.lw);
        job.k2 = g.k2; job.a = act[r];
    };
    // A slot of width zero is empty.
    r2_row_job q[R2_ROW_AHEAD];
#pragma unroll
    for (u32 s = 0u; s < R2_ROW_AHEAD; s++) {
        q[s] = {{0u, 0u, 0u}, 0u, 0u, 0.0f};
        u32 r = next();
        if (r < 128u) load(r, q[s]);
    }
    // Each slot's next row loads while the others decode.
    for (;;) {
#pragma unroll
        for (u32 s = 0u; s < R2_ROW_AHEAD; s++) {
            if (q[s].k2 == 0u) return;
            float v[8];
            r2_row_decode<BOOK>(q[s].lw, q[s].sh, q[s].k2, v);
#pragma unroll
            for (u32 i = 0u; i < 8u; i++) acc[i] = fmaf(q[s].a, v[i], acc[i]);
            u32 r = next();
            if (r < 128u) {
                load(r, q[s]);
            } else {
                q[s].k2 = 0u;
            }
        }
    }
}

// Adds the live exact rows of matrix `b` into `acc`.
static __device__ __forceinline__ void r2_row_extra(
    const u8* w, const u32* bbase, u32 out_dim, u32 b, u32 col, float acc[8]) {
    r2_row_xs xs = r2_row_exact(w, b);
    for (u32 x = xs.from; x < xs.to; x++) {
        u32 r = xs.ids[x], rr = r & 127u;
        const u32* rec = bbase + u64(r >> 7u) * R2_ROW_REC;
        if (((rec[128u + (rr >> 5u)] >> (rr & 31u)) & 1u) == 0u) continue;
        float a = reinterpret_cast<const float*>(rec)[rr], v[8];
        r2_row_res(xs, x, out_dim, col, v);
#pragma unroll
        for (u32 i = 0u; i < 8u; i++) acc[i] = fmaf(a, v[i], acc[i]);
    }
}

// Picks the matrix of `slot`, or zeroes its output.
static __device__ __forceinline__ bool r2_row_setup(
    const u32* meta, const u8* down_w, void* out, u32 total_rows, u32 out_dim, u32 ffn, u32 count,
    u32 first, u32 flags, u32& q, u32& slot, u32& b) {
    u32 tid = threadIdx.x, lane = tid & 31u, w = tid >> 5u, j = w & 7u, n_ob = out_dim >> 7u;
    u32 side = trellis::word(down_w, 8u);
    q = blockIdx.x; slot = blockIdx.y;
    bool mapped = (side & R2_ROW_MAP16) != 0u;
    if ((side & trellis::SIDE_MASK) != R2_ROW_SIDE || (flags & R2_GROUPED) != 0u ||
        trellis::word(down_w, 0u) != ffn || trellis::word(down_w, 4u) != out_dim ||
        (mapped && (out_dim & 2047u) != 0u)) {
        __trap();
    }
    if ((q << 4u) >= n_ob || slot >= total_rows) return false;
    u32 raw = meta[slot], ob = (q << 4u) + (j << 1u);
    if (raw < first || raw - first >= count) {
        bool bf16 = (flags & R2_OUT_BF16) != 0u;
        if (w < 8u && ob < n_ob) {
            r2_dn_zero<true>(out, slot, out_dim, ob, ob + 1u < n_ob, lane, bf16);
        }
        return false;
    }
    b = raw - first;
    return true;
}

template <u32 BOOK>
static __device__ __forceinline__ void r2_row_body(
    const u32* down_btab, const u8* down_w, const void* down_sv, const void* signs_out, void* out,
    u32 out_dim, u32 ffn, u32 flags, u32 q, u32 slot, u32 b,
    float sm_out[R2_ROW_PARTS][16][128]) {
    u32 tid = threadIdx.x, lane = tid & 31u, w = tid >> 5u, j = w & 7u, part = w >> 3u;
    u32 chunks = ffn >> 7u, tiles = out_dim >> 8u, n_ob = out_dim >> 7u;
    bool mapped = (trellis::word(down_w, 8u) & R2_ROW_MAP16) != 0u;
    // A mapped tile spreads over sixteen output blocks.
    u32 tile = mapped ? (j * (out_dim >> 11u) + q) : ((q << 3u) + j);
    const u32* bbase = down_btab + u64(slot) * chunks * R2_ROW_REC;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (tile < tiles) {
        r2_row_set set = r2_row_open(down_w, b);
        for (u32 c = part; c < chunks; c += R2_ROW_PARTS) {
            r2_row_chunk<BOOK>(set, bbase + u64(c) * R2_ROW_REC, c, tile, lane, acc);
        }
        // Block ids come back from the launch, not the loop.
        q = blockIdx.x;
        u32 at = r2_row_col(out_dim, mapped, tile, lane) - (q << 11u);
        if (part == 0u) r2_row_extra(down_w, bbase, out_dim, b, (q << 11u) + at, acc);
#pragma unroll
        for (u32 i = 0u; i < 8u; i++) sm_out[part][at >> 7u][(at & 127u) + i] = acc[i];
    }
    prim::block_sync();
    q = blockIdx.x; slot = blockIdx.y;
    // The first sixteen warps finish the output blocks.
    u32 first = j + ((part & 1u) << 3u), step = (R2_ROW_PARTS == 1) ? 8u : 16u;
    for (u32 ob = first; part < 2u && ob < 16u && (q << 4u) + ob < n_ob; ob += step) {
        float v[4];
        trellis::load4(&sm_out[0][ob][lane << 2u], v);
#pragma unroll
        for (u32 p = 1u; p < R2_ROW_PARTS; p++) {
            float t[4];
            trellis::load4(&sm_out[p][ob][lane << 2u], t);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) v[i] += t[i];
        }
        r2_dn_epi(v, down_sv, signs_out, out, out_dim, flags, slot, (q << 4u) + ob, b, lane);
    }
}

extern "C" __global__ __launch_bounds__(256 * R2_ROW_PARTS) void R2_ENTRY(r2c_row_dn)(
    const u32* down_btab, const u32* meta, const u8* down_w, const void* down_sv,
    const void* signs_out, void* out, u32 total_rows, u32 out_dim, u32 ffn, u32 count, u32 first,
    u32 dk2, u32 dbook, u32 flags) {
    TESSERA_PDL(); (void)dk2; (void)dbook;
    __shared__ float sm_out[R2_ROW_PARTS][16][128];
    u32 q, slot, b;
    if (!r2_row_setup(meta, down_w, out, total_rows, out_dim, ffn, count, first, flags, q, slot,
                      b)) {
        return;
    }
    r2_row_body<R2_ROW_BOOK>(down_btab, down_w, down_sv, signs_out, out, out_dim, ffn, flags, q,
                             slot, b, sm_out);
}

#endif  // TESSERA_CUDA
