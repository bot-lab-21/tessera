// Load-time lossless 1-bit/2-bit UE8M0 scale packer for planar mxfp4p.

#define MX4_CS_THREADS 128u
#define MX4_CS_BLK 4u
#define MX4_CS_INLINE_MAX 22u
#define MX4_CS_TILE_ROWS 128u

namespace {

static __device__ __forceinline__ const unsigned char* cs_row_ptr(
    const unsigned char* src, unsigned int e, unsigned int r, unsigned int n, unsigned int kb) {
    unsigned long long q_exp = static_cast<unsigned long long>(n) * (static_cast<unsigned long long>(kb) << 4u);
    unsigned long long s_exp = static_cast<unsigned long long>(n) * static_cast<unsigned long long>(kb);
    return src + static_cast<unsigned long long>(e) * (q_exp + s_exp)
        + q_exp + static_cast<unsigned long long>(r) * static_cast<unsigned long long>(kb);
}

static __device__ __forceinline__ void cs_row_minmax(
    const unsigned char* s_row, unsigned int kb, unsigned int lane, unsigned int& mn,
    unsigned int& mx) {
    mn = 255u;
    mx = 0u;
    for (unsigned int b0 = 0u; b0 < kb; b0 += 32u) {
        unsigned int b = b0 + lane;
        if (b < kb) {
            unsigned int v = static_cast<unsigned int>(s_row[b]);
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
    }
#pragma unroll
    for (unsigned int off = 16u; off > 0u; off >>= 1u) {
        unsigned int om = __shfl_xor_sync(0xFFFFFFFFu, mn, off);
        unsigned int ox = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
        if (om < mn) mn = om;
        if (ox > mx) mx = ox;
    }
}

static __device__ __forceinline__ void cs_zero_bit0(unsigned int* rp, unsigned int w1, unsigned int lane) {
    for (unsigned int w = lane; w < w1; w += 32u) rp[1u + w] = 0u;
}

}  // namespace

// Counts span modes and per-tile overflow rows for mxfp4p scales.
extern "C" __global__ __launch_bounds__(MX4_CS_THREADS, MX4_CS_BLK) void ds41_pmx4_cs_count(
    const unsigned char* __restrict__ src, unsigned int* __restrict__ scratch, unsigned int count,
    unsigned int n, unsigned int k) {
    __shared__ unsigned int sm_c[4][4];
    unsigned int tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    unsigned int tiles_per_exp = (n + MX4_CS_TILE_ROWS - 1u) / MX4_CS_TILE_ROWS;
    unsigned int tile_id = blockIdx.x;
    unsigned int e = tile_id / tiles_per_exp;
    if (e >= count) return;
    unsigned int r0 = (tile_id - e * tiles_per_exp) * MX4_CS_TILE_ROWS;
    unsigned int tile_len = (n - r0 < MX4_CS_TILE_ROWS) ? (n - r0) : MX4_CS_TILE_ROWS;
    unsigned int kb = k >> 5u;
    unsigned int c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
    for (unsigned int r_loc = warp; r_loc < tile_len; r_loc += 4u) {
        unsigned int mn, mx;
        cs_row_minmax(cs_row_ptr(src, e, r0 + r_loc, n, kb), kb, lane, mn, mx);
        if (lane == 0u) {
            unsigned int span = mx - mn;
            if (span == 0u) c0++;
            else if (span == 1u) c1++;
            else if (span <= 3u) c2++;
            else c3++;
        }
    }
    if (lane == 0u) {
        sm_c[0][warp] = c0;
        sm_c[1][warp] = c1;
        sm_c[2][warp] = c2;
        sm_c[3][warp] = c3;
    }
    __syncthreads();
    if (tid < 4u) {
        unsigned int s = sm_c[tid][0] + sm_c[tid][1] + sm_c[tid][2] + sm_c[tid][3];
        if (s != 0u) atomicAdd(&scratch[tid], s);
        if (tid == 2u) scratch[4u + tile_id] = s;
    }
}

// Packs mxfp4p scales with interleaved headers and ordered overflow.
extern "C" __global__ __launch_bounds__(MX4_CS_THREADS, MX4_CS_BLK) void ds41_pmx4_cs_pack(
    const unsigned char* __restrict__ src, unsigned int* __restrict__ dst,
    const unsigned int* __restrict__ tile_ovf, unsigned int count, unsigned int n, unsigned int k,
    unsigned int ovf_cap) {
    __shared__ unsigned int sm_is2[2][4];
    unsigned int warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    unsigned int tiles_per_exp = (n + MX4_CS_TILE_ROWS - 1u) / MX4_CS_TILE_ROWS;
    unsigned int tile_id = blockIdx.x;
    unsigned int e = tile_id / tiles_per_exp;
    if (e >= count) return;
    unsigned int r0 = (tile_id - e * tiles_per_exp) * MX4_CS_TILE_ROWS;
    unsigned int tile_len = (n - r0 < MX4_CS_TILE_ROWS) ? (n - r0) : MX4_CS_TILE_ROWS;
    unsigned int kb = k >> 5u;
    unsigned int w1 = (kb + 31u) >> 5u;
    bool is_inline = kb <= MX4_CS_INLINE_MAX;
    unsigned int row_w = is_inline ? 1u : (1u + w1);
    unsigned long long total_rows =
        static_cast<unsigned long long>(count) * static_cast<unsigned long long>(n);
    unsigned long long hdr_u32 = (total_rows * static_cast<unsigned long long>(row_w) + 3ull) & ~3ull;
    unsigned int* dst_ovf = dst + hdr_u32;
    unsigned int base_ovf = tile_ovf[tile_id];
    for (unsigned int base = 0u, flip = 0u; base < tile_len; base += 4u, flip ^= 1u) {
        unsigned int r_loc = base + warp;
        bool valid = r_loc < tile_len;
        unsigned int r = r0 + r_loc;
        const unsigned char* s_row = valid ? cs_row_ptr(src, e, r, n, kb) : nullptr;
        unsigned int mn = 0u, mx = 0u, span = 0u;
        if (valid) {
            cs_row_minmax(s_row, kb, lane, mn, mx);
            span = mx - mn;
        }
        bool is2 = valid && (span == 2u || span == 3u);
        if (lane == 0u) sm_is2[flip][warp] = is2 ? 1u : 0u;
        __syncthreads();
        unsigned int rank = 0u;
#pragma unroll
        for (unsigned int w = 0u; w < 4u; w++) {
            if (w < warp) rank += sm_is2[flip][w];
        }
        unsigned int idx = base_ovf + rank;
        base_ovf += sm_is2[flip][0] + sm_is2[flip][1] + sm_is2[flip][2] + sm_is2[flip][3];
        if (!valid) continue;
        unsigned long long row_g = static_cast<unsigned long long>(e) * static_cast<unsigned long long>(n) + r;
        unsigned int* rp = dst + row_g * static_cast<unsigned long long>(row_w);
        if (span == 0u) {
            if (lane == 0u) rp[0] = mn << 2u;
            if (!is_inline) cs_zero_bit0(rp, w1, lane);
        } else if (span > 3u || (is2 && idx >= ovf_cap)) {
            if (lane == 0u) rp[0] = 3u;
            if (!is_inline) cs_zero_bit0(rp, w1, lane);
        } else if (span == 1u) {
            if (is_inline) {
                unsigned int d = (lane < kb) ? (static_cast<unsigned int>(s_row[lane]) - mn) : 0u;
                unsigned int m0 = __ballot_sync(0xFFFFFFFFu, (d & 1u) != 0u);
                if (lane == 0u) rp[0] = 1u | (mn << 2u) | (m0 << 10u);
            } else {
                for (unsigned int w = 0u; w < w1; w++) {
                    unsigned int b = (w << 5u) + lane;
                    unsigned int d = (b < kb) ? (static_cast<unsigned int>(s_row[b]) - mn) : 0u;
                    unsigned int m0 = __ballot_sync(0xFFFFFFFFu, (d & 1u) != 0u);
                    if (lane == 0u) rp[1u + w] = m0;
                }
                if (lane == 0u) rp[0] = 1u | (mn << 2u);
            }
        } else if (is_inline) {
            unsigned int d = (lane < kb) ? (static_cast<unsigned int>(s_row[lane]) - mn) : 0u;
            unsigned int m0 = __ballot_sync(0xFFFFFFFFu, (d & 1u) != 0u);
            unsigned int m1 = __ballot_sync(0xFFFFFFFFu, (d & 2u) != 0u);
            if (lane == 0u) {
                dst_ovf[static_cast<unsigned long long>(idx) * 2ull] = m0;
                dst_ovf[static_cast<unsigned long long>(idx) * 2ull + 1ull] = m1;
                rp[0] = 2u | (mn << 2u) | (idx << 10u);
            }
        } else {
            for (unsigned int w = 0u; w < w1; w++) {
                unsigned int b = (w << 5u) + lane;
                unsigned int d = (b < kb) ? (static_cast<unsigned int>(s_row[b]) - mn) : 0u;
                unsigned int m0 = __ballot_sync(0xFFFFFFFFu, (d & 1u) != 0u);
                unsigned int m1 = __ballot_sync(0xFFFFFFFFu, (d & 2u) != 0u);
                if (lane == 0u) {
                    rp[1u + w] = m0;
                    dst_ovf[static_cast<unsigned long long>(idx) * w1 + w] = m1;
                }
            }
            if (lane == 0u) rp[0] = 2u | (mn << 2u) | (idx << 10u);
        }
    }
}
