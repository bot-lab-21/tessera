// Shared recurrence helpers and narrow 8-column WY stage.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700 || __CUDA_ARCH__ >= 800)

namespace {

template <u32 VTILE>
TESSERA_FN void hh_dup_row(
    float* out, u32 dup_r, u32 prev_row, u32 heads, u32 head, u32 width,
    u32 v_base, bool bf_o, u32 tid) {
    if (tid < VTILE && v_base + tid < width) {
        u64 dst_o = (u64(dup_r) * u64(heads) + u64(head)) * u64(width) + u64(v_base + tid);
        u64 src_o = (prev_row != 0xFFFFFFFFu)
            ? ((u64(prev_row) * u64(heads) + u64(head)) * u64(width) + u64(v_base + tid))
            : 0ull;
        hh_copy_row(out, dst_o, src_o, prev_row != 0xFFFFFFFFu, bf_o);
    }
    __syncthreads();
}

template <u32 VTILE>
TESSERA_FN void hh_dup_chunk(
    float* out, const u32* row_idx, u32 cnt, u32 prev_row, u32 heads, u32 head, u32 width,
    u32 v_base, bool bf_o, u32 tid) {
    for (u32 di = 0u; di < cnt; di++) {
        hh_dup_row<VTILE>(out, row_idx[di], prev_row, heads, head, width, v_base, bf_o, tid);
    }
}

template <u32 VTILE, u32 NT>
TESSERA_FN void hh_seq_fallback(
    SeqSmem64T<VTILE>& seq_sm,
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,
    float scale, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store,
    u32 pair, u32 seq, u32 head, u32 kh, u32 v_base, u32 tid, u32 warp, u32 g, u32 t) {
    bool hit = false;
    for (u64 r = tid; r < rows; r += blockDim.x) {
        if (slots[r] == seq) { hit = true; break; }
    }
    if (__syncthreads_or(hit ? 1 : 0) == 0) return;

    u32 io = (store >> 1u) & 63u, hh = store >> 8u;
    bool bf_o = (io & 32u) != 0u, commit = (store & 1u) != 0u;
    u32 kw = warp & 7u;
    u32 v_half = (VTILE == 32u) ? ((warp >> 3u) << 4u) : 0u;
    bool owns_s = (VTILE == 32u) ? (warp < 16u) : (warp < 8u);
    u64 state_base = u64(pair) * u64(HH_DK) * u64(width) + u64(v_base + v_half);
    float s_reg[NT][4];
    hh_zero_s<NT>(s_reg);
    bool loaded = false;
    u32 prev_pos = 0xFFFFFFFFu, prev_row = 0xFFFFFFFFu;

    for (u32 r = 0u; r < rows; r++) {
        if (slots[r] != seq) continue;
        u32 pos = positions[r];
        if (!loaded) {
            loaded = true;
            if (pos == 0u) hh_zero_s<NT>(s_reg);
            else if (owns_s) hh_load_s<VTILE, NT>(s_reg, state, state_base, width, v_base + v_half, kw, g, t);
        } else if (pos == prev_pos) {
            hh_dup_row<VTILE>(out, r, prev_row, heads, head, width, v_base, bf_o, tid);
            continue;
        } else if (pos == 0u) {
            hh_zero_s<NT>(s_reg);
        }
        hh_seq_token<VTILE, NT>(seq_sm, s_reg, q, k, v, decay, rate, out, scale, heads, kv_heads,
                                width, hh, head, kh, v_base, r, io, tid, warp, g, t);
        prev_pos = pos;
        prev_row = r;
    }
    TESSERA_PDL_GO();
    if (loaded && commit && owns_s) {
        hh_store_s<VTILE, NT>(s_reg, keep, state_base, width, v_base + v_half, kw, g, t);
    }
}

TESSERA_FN bool hh_is_wy_chunk(
    const SlimChunkDesc64* descs, const SlimChunkPrep64* preps, u32 c, u32 heads, u32 head) {
    if (c == 0xFFFFFFFFu) return false;
    const SlimChunkDesc64& d = descs[c];
    if (d.dup_r != 0xFFFFFFFFu || d.cnt <= 1u) return false;
    return __ldg(&preps[u64(c) * u64(heads) + u64(head)].bad) == 0u;
}

TESSERA_FN u32 hh_make_k_step(u32 tid, u32 hh) {
    u32 u0_tk, u0_m, st_tk, st_m;
    hh_divmod_small(tid >> 4u, hh, u0_tk, u0_m);
    hh_divmod_small(16u, hh, st_tk, st_m);
    return (u0_tk << 24u) | (u0_m << 16u) | (st_tk << 8u) | st_m;
}

template <u32 VTILE, u32 NT>
TESSERA_FN bool hh_pack_s0_hilo3(
    u32 dst_hi[VTILE][HH_STRIDE_K], u32 dst_lo[VTILE][HH_STRIDE_K],
    u32 (*dst_rem)[HH_STRIDE_K], const float s_reg[NT][4],
    u32 warp, u32 g, u32 t) {
    bool bad = false;
#pragma unroll
    for (u32 ni = 0u; ni < NT; ni++) {
#pragma unroll
        for (u32 half = 0u; half < 2u; half++) {
            float a = s_reg[ni][half << 1u];
            float b = s_reg[ni][(half << 1u) + 1u];
            if (!(fabsf(a) <= HH_LIMIT && fabsf(b) <= HH_LIMIT)) bad = true;
            hh_store_planes(dst_hi, dst_lo, dst_rem, ni * 8u + g,
                            warp * 8u + half * 4u + t, a, b);
        }
    }
    return bad;
}

TESSERA_FN void rec_issue_k_async(
    u32 (&buf_k)[HH_CHUNK][HH_STRIDE_K],
    const u32* row_idx, u32 k_step_pack,
    const float* k, u32 kv_heads, u32 kh,
    u32 hh, u32 L, u32 tid) {
    const uint4* kp4 = reinterpret_cast<const uint4*>(k);
    u32 u0 = tid >> 4u, c4 = tid & 15u;
    u32 sw = (c4 ^ (u0 & 7u)) << 2u;
    u32 tk = k_step_pack >> 24u;
    u32 m = (k_step_pack >> 16u) & 255u;
    u32 step_tk = (k_step_pack >> 8u) & 255u;
    u32 step_m = k_step_pack & 255u;
#pragma unroll
    for (u32 it = 0u; it < 4u; it++) {
        u32 u = u0 + (it << 4u);
        if (u < L) {
            u64 idx4 = ((u64(__ldg(&row_idx[tk])) * u64(kv_heads) + u64(kh)) * u64(hh) + u64(m)) * 16ull + u64(c4);
            hh_cp_async_16(&buf_k[u][sw], kp4 + idx4, true);
        } else {
            hh_cp_async_16(&buf_k[u][sw], nullptr, false);
        }
        m += step_m;
        if (m >= hh) { m -= hh; tk++; }
        tk += step_tk;
    }
    hh_cp_async_commit();
}

TESSERA_FN void rec_issue_q_async(
    u32 (&buf_q)[HH_MAX_TOKS_CAP][HH_STRIDE_K],
    const u32* row_idx, const float* q, u32 kv_heads, u32 kh,
    u32 cnt, u32 tid) {
    const uint4* qp4 = reinterpret_cast<const uint4*>(q);
    u32 u0 = tid >> 4u, c4 = tid & 15u;
    u32 sw = (c4 ^ (u0 & 7u)) << 2u;
    if (u0 < cnt) {
        u64 idx4 = (u64(__ldg(&row_idx[u0])) * u64(kv_heads) + u64(kh)) * 16ull + u64(c4);
        hh_cp_async_16(&buf_q[u0][sw], qp4 + idx4, true);
    } else {
        hh_cp_async_16(&buf_q[u0][sw], nullptr, false);
    }
    if (u0 < 8u) {
        u32 r = u0 + 16u;
        if (r < cnt) {
            u64 idx4 = (u64(__ldg(&row_idx[r])) * u64(kv_heads) + u64(kh)) * 16ull + u64(c4);
            hh_cp_async_16(&buf_q[r][sw], qp4 + idx4, true);
        } else {
            hh_cp_async_16(&buf_q[r][sw], nullptr, false);
        }
    }
    hh_cp_async_commit();
}

TESSERA_FN void rec_load_k_sync(
    u32 (&buf_k)[HH_CHUNK][HH_STRIDE_K],
    const u32* row_idx, const float* k, u32 kv_heads, u32 kh,
    u32 hh, u32 L, bool bf_k, u32 tid) {
    u32 s_tid = tid;
    asm("" : "+r"(s_tid));
    u32 u0s = s_tid >> 6u, cu = s_tid & 63u;
    u32 tk = 0u, m = u0s;
    while (m >= hh) { m -= hh; tk++; }
#pragma unroll 1
    for (u32 it = 0u; it < 16u; it++) {
        u32 u = u0s + (it << 2u);
        float2 kv = make_float2(0.0f, 0.0f);
        if (u < L) {
            u64 off = ((u64(__ldg(&row_idx[tk])) * u64(kv_heads) + u64(kh)) * u64(hh) + u64(m)) * 128ull + u64(cu << 1u);
            kv = hh_ld2(k, off, bf_k);
        }
        buf_k[u][hh_sw64(u, cu)] = hh_pack_bf16(kv.x, kv.y);
        m += 4u;
        while (m >= hh) { m -= hh; tk++; }
    }
}

TESSERA_FN void rec_load_q_sync(
    u32 (&buf_q)[HH_MAX_TOKS_CAP][HH_STRIDE_K],
    const u32* row_idx, const float* q, u32 kv_heads, u32 kh,
    u32 cnt, bool bf_q, u32 tid) {
    u32 s_tid = tid;
    asm("" : "+r"(s_tid));
    u32 u0s = s_tid >> 6u, cu = s_tid & 63u;
#pragma unroll 1
    for (u32 it = 0u; it < 6u; it++) {
        u32 r = u0s + (it << 2u);
        float2 qv = make_float2(0.0f, 0.0f);
        if (r < cnt) {
            u64 off = (u64(__ldg(&row_idx[r])) * u64(kv_heads) + u64(kh)) * 128ull + u64(cu << 1u);
            qv = hh_ld2(q, off, bf_q);
        }
        buf_q[r][hh_sw64(r, cu)] = hh_pack_bf16(qv.x, qv.y);
    }
}

constexpr u32 HH_V8_TILE = 8u;
constexpr u32 HH_V8_NT = 1u;

struct alignas(128) RecSmem64V8 {
    u32 buf_k[2][HH_CHUNK][HH_STRIDE_K];
    union {
        struct {
            u32 buf_q[HH_MAX_TOKS_CAP][HH_STRIDE_K];
            u32 buf_s[3][HH_V8_TILE][HH_STRIDE_K];
            float rhs[HH_CHUNK][HH_V8_TILE];
        } s1;
        struct {
            float t_pack[32][HH_CHUNK];
            u32 pad_t[1024];
            float rhs[HH_CHUNK][HH_V8_TILE];
        } s2;
        struct {
            u32 buf_q[HH_MAX_TOKS_CAP][HH_STRIDE_K];
            union {
                float u_f32[HH_CHUNK][HH_V8_TILE];
                struct {
                    float cq_o[HH_MAX_TOKS_CAP][HH_V8_TILE];
                    float cq_p[HH_MAX_TOKS_CAP][HH_V8_TILE];
                } o;
            } uf;
            u32 u_hilo[3][HH_V8_TILE][HH_STRIDE_U64];
            union {
                float cq_pack[HH_CQ_PACK];
                struct {
                    u32 pad_p[256];
                    float u_peak[HH_CHUNK][HH_V8_TILE];
                } pk;
            } tail;
        } s34;
        SeqSmem64T<HH_V8_TILE> seq;
    } w;
};
static_assert(sizeof(RecSmem64V8) == 47104u, "RecSmem64V8 size");

template <bool CLAMP_A24>
TESSERA_FN void hh_gemm_k128_v8(
    float acc[4], u32 a_base, u32 s_hi_base, u32 s_lo_base, u32 s_rem_base, u32 mb, u32 lane) {
#if __CUDA_ARCH__ == 700
    hh70::gemm_v8<CLAMP_A24>(acc, a_base, s_hi_base, s_lo_base, s_rem_base, mb, lane);
#else
    u32 ar = CLAMP_A24
        ? ((mb == 16u) ? (16u + (lane & 7u)) : (lane & 15u))
        : (mb + (lane & 15u));
    u32 br = lane & 7u;
    u32 ra = a_base + (ar << 8u);
    u32 rb_hi = s_hi_base + (br << 8u);
    u32 rb_lo = s_lo_base + (br << 8u);
    u32 rb_rem = s_rem_base + (br << 8u);
    u32 a_sw = ar & 7u, b_sw = br, a_c0 = lane >> 4u, b_c0 = (lane >> 3u) & 1u;
#pragma unroll 1
    for (u32 step = 0u; step < 8u; step++) {
        u32 fb[2], fa[4];
        u32 a_off = (((step << 1u) | a_c0) ^ a_sw) << 4u;
        u32 b_off = (((step << 1u) | b_c0) ^ b_sw) << 4u;
        hh_ldm4(fa, ra + a_off);
        hh_ldm2(fb, rb_hi + b_off);
        hh_mma(acc, fa, fb);
        hh_ldm2(fb, rb_lo + b_off);
        hh_mma(acc, fa, fb);
        hh_ldm2(fb, rb_rem + b_off);
        hh_mma(acc, fa, fb);
    }
#endif
}

TESSERA_FN void hh_state_upd_v8(
    float s_reg[HH_V8_NT][4], u32 a_k, u32 a_ud_hi, u32 a_ud_lo, u32 a_ud_rem,
    u32 warp, u32 lane, u32 k_steps) {
#if __CUDA_ARCH__ == 700
    hh70::state_upd<HH_V8_NT>(s_reg, a_k, a_ud_hi, a_ud_lo, a_ud_rem, warp, lane, k_steps);
#else
    u32 u_loc = ((lane >> 4u) << 3u) | (lane & 7u);
    u32 k_c4 = (warp << 1u) | ((lane >> 3u) & 1u);
    u32 k_base = a_k + (u_loc << 8u) + ((k_c4 ^ (u_loc & 7u)) << 4u);
    u32 br = lane & 7u, b_sw = br, b_c0 = (lane >> 3u) & 1u;
    u32 rb_hi = a_ud_hi + (br << 7u);
    u32 rb_lo = a_ud_lo + (br << 7u);
    u32 rb_rem = a_ud_rem + (br << 7u);
#pragma unroll 1
    for (u32 step = 0u; step < k_steps; step++) {
        u32 ka[4], ub[2];
        hh_ldm4_trans(ka, k_base + (step << 12u));
        u32 b_off = (((step << 1u) | b_c0) ^ b_sw) << 4u;
        hh_ldm2(ub, rb_hi + b_off);
        hh_mma(s_reg[0], ka, ub);
        hh_ldm2(ub, rb_lo + b_off);
        hh_mma(s_reg[0], ka, ub);
        hh_ldm2(ub, rb_rem + b_off);
        hh_mma(s_reg[0], ka, ub);
    }
#endif
}

template <bool LDG_ROW>
TESSERA_FN void hh_load_v_pair(
    float2& v0, float2& v1, const u32* row_idx, const float* v,
    u32 heads, u32 head, u32 width, u32 v_base, u32 hh, u32 L,
    u32 r0, u32 vc, u32 ts_r01, bool bf_v) {
    bool v_in0 = (v_base + vc < width), v_in1 = (v_base + vc + 1u < width);
    if (r0 < L && v_in0) {
        u32 ts0 = ts_r01 & 0xFFFFu, tk0 = ts0 >> 8u, mm0 = ts0 & 255u;
        u32 row0 = LDG_ROW ? __ldg(&row_idx[tk0]) : row_idx[tk0];
        u64 vr0 = ((u64(row0) * u64(heads) + u64(head)) * u64(hh) + u64(mm0))
            * u64(width) + u64(v_base + vc);
        v0 = v_in1 ? hh_ld2(v, vr0, bf_v) : make_float2(hh_ld1(v, vr0, bf_v), 0.0f);
    }
    if (r0 + 8u < L && v_in0) {
        u32 ts1 = ts_r01 >> 16u, tk1 = ts1 >> 8u, mm1 = ts1 & 255u;
        u32 row1 = LDG_ROW ? __ldg(&row_idx[tk1]) : row_idx[tk1];
        u64 vr1 = ((u64(row1) * u64(heads) + u64(head)) * u64(hh) + u64(mm1))
            * u64(width) + u64(v_base + vc);
        v1 = v_in1 ? hh_ld2(v, vr1, bf_v) : make_float2(hh_ld1(v, vr1, bf_v), 0.0f);
    }
}

template <bool LDG_PREP>
TESSERA_FN bool hh_rhs_compute(
    float rhs[4], float bv[4], u32& proj_exp,
    const float pk[4], float2 v0, float2 v1,
    const float* beta, const float* exp_g,
    u32 r0, u32 ts_r01, u32 L, bool v_in0, bool v_in1) {
    bool bad = false;
#pragma unroll 1
    for (u32 half = 0u; half < 2u; half++) {
        u32 rr = r0 + (half << 3u);
        u32 tk = ((half == 0u) ? (ts_r01 >> 8u) : (ts_r01 >> 24u)) & 255u;
        float pk0 = (half == 0u) ? pk[0] : pk[2], pk1 = (half == 0u) ? pk[1] : pk[3];
        float vx = (half == 0u) ? v0.x : v1.x, vy = (half == 0u) ? v0.y : v1.y;
        float r_x = 0.0f, r_y = 0.0f, bvx = 0.0f, bvy = 0.0f;
        if (rr < L && v_in0) {
            float br = LDG_PREP ? __ldg(&beta[rr]) : beta[rr];
            float eg = LDG_PREP ? __ldg(&exp_g[tk]) : exp_g[tk];
            float be = -br * eg, px = be * pk0;
            bvx = br * vx;
            r_x = fmaf(be, pk0, bvx);
            if (hh_rhs_bad(px, bvx, r_x, proj_exp, half << 1u)) bad = true;
            if (v_in1) {
                float py = be * pk1;
                bvy = br * vy;
                r_y = fmaf(be, pk1, bvy);
                if (hh_rhs_bad(py, bvy, r_y, proj_exp, (half << 1u) | 1u)) bad = true;
            }
        }
        if (half == 0u) { rhs[0] = r_x; rhs[1] = r_y; bv[0] = bvx; bv[1] = bvy; }
        else { rhs[2] = r_x; rhs[3] = r_y; bv[2] = bvx; bv[3] = bvy; }
    }
    return bad;
}

}  // namespace

// Narrow 8-column recurrence for single-stream small-head shapes.
extern "C" __global__ __launch_bounds__(CDH_WY_THREADS, CDH_WY_GROUPS) void cuda_delta_hh_wy_v8_v2(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ decay, const float* __restrict__ rate,
    const u32* __restrict__ slots, const u32* __restrict__ positions,
    const float* state,
    const u32* __restrict__ scan_buf, const SlimChunkPrep64* __restrict__ preps,
    float* __restrict__ out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store) {
    u32 pair = blockIdx.y;
    u32 seq, head;
    hh_divmod_small(pair, heads, seq, head);
    if (seq >= seqs || rows == 0u) return;

    u32 kh = hh_decode_gqa_head(head, heads, kv_heads);

    __shared__ RecSmem64V8 sm;

    TESSERA_PDL_WAIT();
    if (scan_buf[1] != 0u) {
        u32 tf = threadIdx.x;
        u32 wf = tf >> 5u, lf = tf & 31u, gf = lf >> 2u, qf = lf & 3u;
        hh_seq_fallback<HH_V8_TILE, HH_V8_NT>(
            sm.w.seq, q, k, v, decay, rate, slots, positions, state, out, keep,
            scale, heads, kv_heads, width, rows, store, pair, seq, head, kh,
            blockIdx.x * HH_V8_TILE, tf, wf, gf, qf);
        return;
    }

    const u32* seq_head = hh_scan_heads(scan_buf);
    const SlimChunkDesc64* descs = hh_scan_descs(scan_buf, seqs);
    u32 cid = seq_head[seq];
    if (cid == 0xFFFFFFFFu) return;

    u32 ts_r01, k_step_pack;
    {
        u32 hh0 = store >> 8u;
        u32 t0 = threadIdx.x;
        asm("" : "+r"(t0));
        u32 w0 = t0 >> 5u, l0 = t0 & 31u, g0 = l0 >> 2u;
        u32 r0_w = ((w0 & 3u) << 4u) + g0;
        u32 tk0, m0, tk1, m1;
        hh_divmod_small(r0_w, hh0, tk0, m0);
        hh_divmod_small(r0_w + 8u, hh0, tk1, m1);
        if (tk0 >= HH_MAX_TOKS_CAP) tk0 = HH_MAX_TOKS_CAP - 1u;
        if (tk1 >= HH_MAX_TOKS_CAP) tk1 = HH_MAX_TOKS_CAP - 1u;
        ts_r01 = (tk0 << 8u) | m0 | (tk1 << 24u) | (m1 << 16u);
        k_step_pack = hh_make_k_step(t0, hh0);
    }

    float s_reg[HH_V8_NT][4];
    hh_zero_s<HH_V8_NT>(s_reg);
    u32 prev_row = 0xFFFFFFFFu;
    // Flags: stage, qk_ready, s_ready, s_bad, loaded, async, pack_s, prefetch.
#if __CUDA_ARCH__ >= 800
    u32 fl = (((store & 6u) == 6u)
              && ((reinterpret_cast<u64>(k) & 15ull) == 0ull)
              && ((reinterpret_cast<u64>(q) & 15ull) == 0ull)) ? 32u : 0u;
#else
    u32 fl = 0u;
#endif

    if (descs[cid].dup_r == 0xFFFFFFFFu && descs[cid].cnt > 0u && descs[cid].action == 1u) {
        u32 t0 = threadIdx.x;
        asm("" : "+r"(t0));
        u32 w0 = t0 >> 5u, l0 = t0 & 31u, g0 = l0 >> 2u, q0 = l0 & 3u;
        u32 vb0 = blockIdx.x * HH_V8_TILE;
        u64 state_base = u64(pair) * u64(HH_DK) * u64(width) + u64(vb0);
        hh_load_s<HH_V8_TILE, HH_V8_NT>(s_reg, state, state_base, width, vb0, w0, g0, q0);
    }

    while (cid != 0xFFFFFFFFu) {
        u32 cnt = descs[cid].cnt;
        u32 dup_r = descs[cid].dup_r;
        u32 next_cid = descs[cid].next_cid;

        if (dup_r != 0xFFFFFFFFu) {
            u32 td = threadIdx.x;
            asm("" : "+r"(td));
            for (u32 di = 0u; di < cnt; di++) {
                hh_dup_row<HH_V8_TILE>(out, descs[cid].row_idx[di], prev_row, heads, head, width,
                                       blockIdx.x * HH_V8_TILE, (store & 64u) != 0u, td);
            }
            fl &= ~6u;
            cid = next_cid;
            continue;
        }
        if (cnt == 0u) break;

        fl |= 16u;
        prev_row = descs[cid].row_idx[cnt - 1u];
        if (descs[cid].action == 2u) {
            hh_zero_s<HH_V8_NT>(s_reg);
            fl &= ~4u;
        }

        u32 hh = store >> 8u;
        u32 L = cnt * hh;
        bool use_seq = (cnt <= 1u) || (__ldg(&preps[u64(cid) * u64(heads) + u64(head)].bad) != 0u);

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float bv00 = 0.0f, bv01 = 0.0f, bv10 = 0.0f, bv11 = 0.0f;
        u32 proj_exp = 0u;
        fl &= ~192u;

        if (!use_seq) {
            if ((fl & 6u) != 6u) {
                u32 tp = threadIdx.x;
                asm("" : "+r"(tp));
                u32 stg = fl & 1u;
                bool do_async = (fl & 32u) != 0u;
                if ((fl & 2u) == 0u) {
                    if (do_async) {
                        rec_issue_k_async(sm.buf_k[stg], descs[cid].row_idx, k_step_pack,
                                          k, kv_heads, kh, hh, L, tp);
                        rec_issue_q_async(sm.w.s1.buf_q, descs[cid].row_idx, q, kv_heads, kh, cnt, tp);
                    } else {
                        rec_load_k_sync(sm.buf_k[stg], descs[cid].row_idx, k, kv_heads, kh,
                                        hh, L, (store & 4u) != 0u, tp);
                        rec_load_q_sync(sm.w.s1.buf_q, descs[cid].row_idx, q, kv_heads, kh,
                                        cnt, (store & 2u) != 0u, tp);
                    }
                }
                if ((fl & 4u) == 0u) {
                    u32 wp = tp >> 5u, lp = tp & 31u, gp = lp >> 2u, qp = lp & 3u;
                    bool sb = hh_pack_s0_hilo3<HH_V8_TILE, HH_V8_NT>(
                        sm.w.s1.buf_s[0], sm.w.s1.buf_s[1], sm.w.s1.buf_s[2], s_reg, wp, gp, qp);
                    fl = (fl & ~8u) | (sb ? 12u : 4u);
                }
                if ((fl & 2u) == 0u) {
                    if (do_async) hh_cp_async_wait<0>();
                    fl |= 2u;
                }
                __syncthreads();
            }

            if (((fl & 32u) != 0u) && hh_is_wy_chunk(descs, preps, next_cid, heads, head)) {
                fl |= 128u;
                u32 tkp = threadIdx.x;
                asm("" : "+r"(tkp));
                const SlimChunkDesc64& nd = descs[next_cid];
                if (nd.action == 0u) fl |= 64u;
                rec_issue_k_async(sm.buf_k[(fl & 1u) ^ 1u], nd.row_idx, k_step_pack,
                                  k, kv_heads, kh, hh, nd.cnt * hh, tkp);
            }

            bool bad = (fl & 8u) != 0u;
            {
                u32 t1 = threadIdx.x;
                asm("" : "+r"(t1));
                u32 w1 = t1 >> 5u, l1 = t1 & 31u, g1 = l1 >> 2u, q1 = l1 & 3u;
                u32 a_s_hi = hh_smem_addr(&sm.w.s1.buf_s[0][0][0]);
                u32 a_s_lo = hh_smem_addr(&sm.w.s1.buf_s[1][0][0]);
                u32 a_s_rem = hh_smem_addr(&sm.w.s1.buf_s[2][0][0]);
                const SlimChunkPrep64& p1 = preps[u64(cid) * u64(heads) + u64(head)];

                if (w1 < 4u) {
                    u32 vb1 = blockIdx.x * HH_V8_TILE;
                    u32 r0 = (w1 << 4u) + g1, vc = q1 << 1u;
                    bool bf_v = (store & 8u) != 0u;
                    bool vc_in = (vb1 + vc < width);
                    bool vc1_in = (vb1 + vc + 1u < width);

                    float be0 = 0.0f, be1 = 0.0f;
#pragma unroll 1
                    for (u32 half = 0u; half < 2u; half++) {
                        u32 rr = r0 + (half << 3u);
                        u32 ts = (half == 0u) ? (ts_r01 & 0xFFFFu) : (ts_r01 >> 16u);
                        float bva = 0.0f, bvb = 0.0f, be = 0.0f;
                        if (rr < L && vc_in) {
                            u32 tk = ts >> 8u, mm = ts & 255u;
                            float br = __ldg(&p1.beta[rr]);
                            be = -br * __ldg(&p1.exp_g[tk]);
                            u64 v_off = ((u64(__ldg(&descs[cid].row_idx[tk])) * u64(heads) + u64(head)) * u64(hh) + u64(mm)) * u64(width) + u64(vb1 + vc);
                            if (vc1_in) {
                                float2 vv = hh_ld2(v, v_off, bf_v);
                                bva = br * vv.x; bvb = br * vv.y;
                            } else {
                                bva = br * hh_ld1(v, v_off, bf_v);
                            }
                        }
                        if (half == 0u) { bv00 = bva; bv01 = bvb; be0 = be; }
                        else { bv10 = bva; bv11 = bvb; be1 = be; }
                    }

                    if ((w1 << 4u) < L) {
                        hh_gemm_k128_v8<false>(
                            acc, hh_smem_addr(&sm.buf_k[fl & 1u][0][0]),
                            a_s_hi, a_s_lo, a_s_rem, w1 << 4u, l1);
                    }

#pragma unroll 1
                    for (u32 half = 0u; half < 2u; half++) {
                        u32 rr = r0 + (half << 3u);
                        float be = (half == 0u) ? be0 : be1;
                        float bva = (half == 0u) ? bv00 : bv10;
                        float bvb = (half == 0u) ? bv01 : bv11;
                        float pk0 = (half == 0u) ? acc[0] : acc[2];
                        float pk1 = (half == 0u) ? acc[1] : acc[3];
                        float p0 = (rr < L && vc_in) ? (be * pk0) : 0.0f;
                        float rhs0 = (rr < L && vc_in) ? fmaf(be, pk0, bva) : 0.0f;
                        float p1 = (rr < L && vc1_in) ? (be * pk1) : 0.0f;
                        float rhs1 = (rr < L && vc1_in) ? fmaf(be, pk1, bvb) : 0.0f;
                        if (hh_rhs_bad(p0, bva, rhs0, proj_exp, half << 1u)
                            || hh_rhs_bad(p1, bvb, rhs1, proj_exp, (half << 1u) | 1u))
                            bad = true;
                        *reinterpret_cast<float2*>(&sm.w.s1.rhs[rr][vc]) = make_float2(rhs0, rhs1);
                    }
                    acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f; acc[3] = 0.0f;
                } else if (w1 < 6u) {
                    u32 qm = w1 - 4u;
                    if ((qm << 4u) < cnt) {
                        hh_gemm_k128_v8<true>(
                            acc, hh_smem_addr(&sm.w.s1.buf_q[0][0]),
                            a_s_hi, a_s_lo, a_s_rem, qm << 4u, l1);
                        u32 qr0 = (qm << 4u) + g1, qr1 = qr0 + 8u;
                        float e0 = __ldg(&p1.exp_g[qr0]);
                        float e1 = __ldg(&p1.exp_g[qr1]);
                        acc[0] *= e0; acc[1] *= e0;
                        acc[2] *= e1; acc[3] *= e1;
                    }
                }
            }

            if (__syncthreads_or(bad ? 1 : 0) != 0) use_seq = true;
        }

        if (!use_seq) {
            bool bad_u = false;
            u32 t2 = threadIdx.x;
            asm("" : "+r"(t2));
            u32 w2 = t2 >> 5u, l2 = t2 & 31u, g2 = l2 >> 2u, q2 = l2 & 3u;
            const SlimChunkPrep64& p2 = preps[u64(cid) * u64(heads) + u64(head)];

            hh_load_t_pack(sm.w.s2.t_pack, p2.t_pack, t2);
            __syncthreads();
            hh_fp32_t_rhs_pack<HH_V8_TILE>(
                sm.w.s2.t_pack, sm.w.s2.rhs, sm.w.s34.uf.u_f32, sm.w.s34.tail.pk.u_peak, L, t2);

            if ((fl & 128u) != 0u) {
                const SlimChunkDesc64& nd = descs[next_cid];
                rec_issue_q_async(sm.w.s34.buf_q, nd.row_idx, q, kv_heads, kh, nd.cnt, t2);
            }
            if (w2 < 4u) {
                u32 vb2 = blockIdx.x * HH_V8_TILE;
                u32 r0 = (w2 << 4u) + g2, vc = q2 << 1u;
                bad_u = hh_check_pack_u<HH_V8_TILE, true>(
                    sm.w.s34.uf.u_f32, sm.w.s34.tail.pk.u_peak, sm.w.s34.u_hilo,
                    p2.exp_last, r0, vc, g2, q2, ts_r01, proj_exp,
                    bv00, bv01, bv10, bv11, L, vb2 + vc < width, vb2 + vc + 1u < width);
            }
            if (__syncthreads_or(bad_u ? 1 : 0) != 0) use_seq = true;
            if (!use_seq) {
                hh_load_cq_pack(sm.w.s34.tail.cq_pack, p2.cq_pack, t2);
                __syncthreads();
                hh_fp32_cq_u_pack<HH_V8_TILE>(
                    sm.w.s34.tail.cq_pack, sm.w.s34.uf.u_f32,
                    sm.w.s34.uf.o.cq_o, sm.w.s34.uf.o.cq_p, cnt, hh, t2);
                bool bad_o = false;
                if (w2 == 4u || (w2 == 5u && cnt > 16u)) {
                    bad_o = hh_add_cq_check<HH_V8_TILE>(
                        acc, sm.w.s34.uf.o.cq_o, sm.w.s34.uf.o.cq_p,
                        w2 - 4u, g2, q2 << 1u, cnt, blockIdx.x * HH_V8_TILE, width);
                }
                if (__syncthreads_or(bad_o ? 1 : 0) != 0) use_seq = true;
            }
        }

        if (use_seq) {
            if ((fl & 128u) != 0u) {
                hh_cp_async_wait<0>();
                __syncthreads();
            }
            fl &= ~6u;
            u32 stid = threadIdx.x;
            asm("" : "+r"(stid));
            u32 sw = stid >> 5u, sl = stid & 31u, sg = sl >> 2u, st = sl & 3u;
            u32 vbs = blockIdx.x * HH_V8_TILE;
            u32 io = (store >> 1u) & 63u;
#pragma unroll 1
            for (u32 step = 0u; step < cnt; step++) {
                hh_seq_token<HH_V8_TILE, HH_V8_NT>(
                    sm.w.seq, s_reg, q, k, v, decay, rate, out, scale, heads, kv_heads,
                    width, hh, head, kh, vbs, descs[cid].row_idx[step], io, stid, sw, sg, st);
            }
            cid = next_cid;
            continue;
        }

        {
            u32 t3 = threadIdx.x;
            asm("" : "+r"(t3));
            u32 w3 = t3 >> 5u, l3 = t3 & 31u, g3 = l3 >> 2u, q3 = l3 & 3u;

            if ((w3 == 4u || w3 == 5u) && (((w3 - 4u) << 4u) < cnt)) {
                u32 qm = w3 - 4u;
                u32 vb3 = blockIdx.x * HH_V8_TILE;
                u32 qr0 = (qm << 4u) + g3, vc = q3 << 1u;
                bool bf_o = (store & 64u) != 0u;
                if (vb3 + vc < width) {
                    bool vc1_in = (vb3 + vc + 1u < width);
#pragma unroll 1
                    for (u32 half = 0u; half < 2u; half++) {
                        u32 rr = qr0 + (half << 3u);
                        if (rr < cnt) {
                            float o0 = ((half == 0u) ? acc[0] : acc[2]) * scale;
                            float o1 = ((half == 0u) ? acc[1] : acc[3]) * scale;
                            u64 o_off = (u64(__ldg(&descs[cid].row_idx[rr])) * u64(heads) + u64(head)) * u64(width) + u64(vb3 + vc);
                            if (vc1_in) hh_st2(out, o_off, o0, o1, bf_o);
                            else hh_st1(out, o_off, o0, bf_o);
                        }
                    }
                }
            }

            hh_scale_s<HH_V8_NT>(s_reg, __ldg(&preps[u64(cid) * u64(heads) + u64(head)].exp_g[cnt - 1u]));
            hh_state_upd_v8(
                s_reg,
                hh_smem_addr(&sm.buf_k[fl & 1u][0][0]),
                hh_smem_addr(&sm.w.s34.u_hilo[0][0][0]),
                hh_smem_addr(&sm.w.s34.u_hilo[1][0][0]),
                hh_smem_addr(&sm.w.s34.u_hilo[2][0][0]),
                w3, l3, (L + 15u) >> 4u);

            if ((fl & 64u) != 0u) {
                __syncthreads();
                bool sb = hh_pack_s0_hilo3<HH_V8_TILE, HH_V8_NT>(
                    sm.w.s1.buf_s[0], sm.w.s1.buf_s[1], sm.w.s1.buf_s[2], s_reg, w3, g3, q3);
                fl = (fl & ~8u) | (sb ? 12u : 4u);
            } else {
                fl &= ~4u;
            }
        }

        if ((fl & 128u) != 0u) {
            hh_cp_async_wait<0>();
            fl = (fl ^ 1u) | 2u;
        } else {
            fl &= ~2u;
        }
        __syncthreads();

        cid = next_cid;
    }

    TESSERA_PDL_GO();
    if ((fl & 16u) != 0u && (store & 1u) != 0u) {
        u32 te = threadIdx.x;
        asm("" : "+r"(te));
        u32 we = te >> 5u, le = te & 31u, ge = le >> 2u, qe = le & 3u;
        u32 vbe = blockIdx.x * HH_V8_TILE;
        u64 state_base = u64(pair) * u64(HH_DK) * u64(width) + u64(vbe);
        hh_store_s<HH_V8_TILE, HH_V8_NT>(s_reg, keep, state_base, width, vbe, we, ge, qe);
    }
}

#endif
