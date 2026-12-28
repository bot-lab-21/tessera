// A routed down stored as input rows: layout and decode.

#include <tessera/1/core>
#include <tessera/1/trellis>

#ifndef TESSERA_RELU2_ROWSET_CUH
#define TESSERA_RELU2_ROWSET_CUH

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {
constexpr u32 R2_ROW_SIDE = 3u, R2_ROW_MAP16 = 1u << 16u;
}  // namespace

// One matrix of a row set, and its row pattern.
struct r2_row_set { const u8* rows; const u8* pattern; u32 block; };
// One stored row: its first byte and half-bit width.
struct r2_row_ref { const u8* at; u32 k2; };

// Matrix `b` of the row set `w`.
static __device__ __forceinline__ r2_row_set r2_row_open(const u8* w, u32 b) {
    const u8* e = w + trellis::MIX_TABLE + u64(b) * trellis::MIX_ROW;
    u64 patterns = u64(trellis::MIX_TABLE) + u64(trellis::word(w, 16u)) * trellis::MIX_ROW;
    return {w + *reinterpret_cast<const u64*>(e), w + patterns + (u64(b) << 10u),
            trellis::word(e, 8u)};
}

// Stored row `r` of a matrix.
static __device__ __forceinline__ r2_row_ref r2_row_at(r2_row_set s, u32 r) {
    const u8* e = s.pattern + ((r & 127u) << 3u);
    return {s.rows + u64(r >> 7u) * s.block + trellis::word(e, 0u), trellis::word(e, 4u) << 1u};
}

static __device__ __forceinline__ const u32* r2_row_tile(r2_row_ref g, u32 tile) {
    return reinterpret_cast<const u32*>(g.at + u64(tile) * (16u * g.k2));
}

// The coded column of a lane's first value in `tile`.
static __device__ __forceinline__ u32 r2_row_col(
    u32 out_dim, bool mapped, u32 tile, u32 lane) {
    if (!mapped) return (tile << 8u) + (lane << 3u);
    u32 q = out_dim >> 11u, hi = tile / q;
    return ((((tile - hi * q) << 4u) + (lane >> 1u)) << 7u) + (hi << 4u) + ((lane & 1u) << 3u);
}

// A lane's three words of a tile, and their shift.
static __device__ __forceinline__ u32 r2_row_words(
    const u32* tw, u32 k2, u32 lane, u32 lw[3]) {
    u32 k = k2 >> 1u, n = k << 3u, b0 = (lane * 8u + 1u) * k + 256u * k - 16u;
    u32 i0 = b0 >> 5u;
    if (i0 >= n) i0 -= n;
    u32 i1 = (i0 + 1u == n) ? 0u : i0 + 1u, i2 = (i1 + 1u == n) ? 0u : i1 + 1u;
    lw[0] = tw[i0]; lw[1] = tw[i1]; lw[2] = tw[i2];
    return b0 & 31u;
}

// Eight code states `k` bits apart in `hi`, `lo`.
static __device__ __forceinline__ void r2_row_states_at(u32 hi, u32 lo, u32 k, u32 st[8]) {
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) {
        // The funnel shift clamps at 32 bits.
        u32 n = k * i, w = trellis::shf_l(lo, hi, n);
        if (i >= 6u) w <<= (n > 32u) ? (n - 32u) : 0u;
        st[i] = w >> 16u;
    }
}

// A lane's eight code states, in stream order.
static __device__ __forceinline__ void r2_row_states(
    const u32 lw[3], u32 sh, u32 k2, u32 st[8]) {
    if (k2 < 4u || k2 > 12u || (k2 & 1u) != 0u) __trap();
    // Sixty-four bits from the lane's first state, for every width.
    r2_row_states_at(trellis::shf_l(lw[1], lw[0], sh), trellis::shf_l(lw[2], lw[1], sh),
                     k2 >> 1u, st);
}

// Lane tile read. `off`: bits. `more`: bits end in `past`.
struct r2_row_span { u32 at, past, off; bool more; };

static __device__ __forceinline__ r2_row_span r2_row_span_at(u32 k, u32 win, u32 half) {
    // Sixteen bits before the second code, plus one word.
    u32 words = k << 2u, s = (win * 8u + 1u) * k + 48u, first = s >> 6u, o = s & 63u;
    u32 at = first + half + words - 1u, past = first + 1u;
    if (at >= words) at -= words;
    if (at >= words) at -= words;
    if (past >= words) past -= words;
    return {at, past, o + ((half * k) << 3u), half != 0u && o + 15u * k + 16u > 128u};
}

// A lane's eight values as f16 pairs, in stream order.
template <u32 BOOK>
static __device__ __forceinline__ void r2_row_pairs(
    const u32 lw[3], u32 sh, u32 k2, u32 h[4]) {
    static_assert(BOOK == trellis::BOOK_MUL1 || BOOK == trellis::BOOK_MUL1_F16, "a mul1 book");
    u32 st[8];
    r2_row_states(lw, sh, k2, st);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        h[i] = trellis::decode_pair<BOOK, false>(st[2u * i], st[2u * i + 1u]);
    }
}

// A lane's eight values of those words, in stream order.
template <u32 BOOK>
static __device__ __forceinline__ void r2_row_decode(
    const u32 lw[3], u32 sh, u32 k2, float v[8]) {
    u32 h[4];
    r2_row_pairs<BOOK>(lw, sh, k2, h);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        v[2u * i] = trellis::half_to_f32(h[i] & 0xFFFFu) * trellis::book_scale<BOOK>();
        v[2u * i + 1u] = trellis::half_to_f32(h[i] >> 16u) * trellis::book_scale<BOOK>();
    }
}

// Exact rows of one matrix: ids and f16 residual rows.
struct r2_row_xs { const u32* ids; const u16* res; u32 from, to; };

static __device__ __forceinline__ r2_row_xs r2_row_exact(const u8* w, u32 b) {
    u32 m = trellis::word(w, 16u), n = trellis::word(w, 20u);
    if (n == 0u) return {nullptr, nullptr, 0u, 0u};
    u64 at = u64(trellis::MIX_TABLE) + u64(m) * (trellis::MIX_ROW + 1024u);
    const u32* first = reinterpret_cast<const u32*>(w + at);
    u64 res = (at + 4ull * (u64(m) + 1ull + n) + 15ull) & ~15ull;
    return {first + m + 1u, reinterpret_cast<const u16*>(w + res), first[b], first[b + 1u]};
}

// Eight residual values of exact row `x` from `col`.
static __device__ __forceinline__ void r2_row_res(
    r2_row_xs xs, u32 x, u32 out_dim, u32 col, float v[8]) {
    uint4 h = *reinterpret_cast<const uint4*>(xs.res + u64(x) * out_dim + col);
    const u32 f[4] = {h.x, h.y, h.z, h.w};
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        v[2u * i] = trellis::half_to_f32(f[i] & 0xFFFFu);
        v[2u * i + 1u] = trellis::half_to_f32(f[i] >> 16u);
    }
}

#endif  // TESSERA_CUDA

#endif  // TESSERA_RELU2_ROWSET_CUH
