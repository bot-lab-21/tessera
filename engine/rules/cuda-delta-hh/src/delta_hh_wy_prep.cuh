// Shared helpers, scan, and prep for Householder WY prefill.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700 || __CUDA_ARCH__ >= 800)

#ifndef WY_THREADS
#define WY_THREADS 256
#endif
#define CDH_WY_THREADS 256
#if WY_THREADS == 384
#define HH_PREP_ENTRY cuda_delta_hh_wy_prep_t384
#define HH_V16_ENTRY cuda_delta_hh_wy_v16_t384_v2
#else
#define HH_PREP_ENTRY cuda_delta_hh_wy_prep
#define HH_V16_ENTRY cuda_delta_hh_wy_v16_v2
#endif
static_assert(WY_THREADS == 256 || WY_THREADS == 384);
#if !defined(CDH_WY_GROUPS)
#define CDH_WY_GROUPS 2
#endif
#if !defined(CDH_WY_SCAN_GROUPS)
#define CDH_WY_SCAN_GROUPS 1
#endif
#if !defined(CDH_WY_STATE_FMT)
#define CDH_WY_STATE_FMT 0
#endif

namespace {

constexpr u32 HH_DK = 128u;
constexpr u32 HH_CHUNK = 64u;
constexpr u32 HH_MAX_TOKS_CAP = 24u;
constexpr u32 HH_STRIDE_K = 64u;
constexpr u32 HH_STRIDE_U64 = 32u;
constexpr u32 HH_CQ_PACK = 704u;
constexpr float HH_LIMIT = 0x1p11f;

struct alignas(16) SlimChunkDesc64 {
    u32 row_idx[HH_MAX_TOKS_CAP];
    u32 cnt;
    u32 action;
    u32 dup_r;
    u32 next_cid;
};
static_assert(sizeof(SlimChunkDesc64) == 112u, "SlimChunkDesc64 size");

struct alignas(16) SlimChunkPrep64 {
    float t_pack[32][HH_CHUNK];
    float cq_pack[HH_CQ_PACK];
    float exp_g[32];
    float exp_last[32];
    float beta[HH_CHUNK];
    u32 bad;
    u32 pad[3];
};
static_assert(sizeof(SlimChunkPrep64) == 11536u, "SlimChunkPrep64 size");

template <u32 VTILE>
struct SeqSmem64T {
    float q[HH_DK];
    float k[HH_DK];
    float v[VTILE];
    float pred[8][VTILE];
    float out[8][VTILE];
};

struct alignas(16) PrepSmem64 {
    u32 row_idx[HH_MAX_TOKS_CAP];
    u32 tok_step[HH_CHUNK];
    double g_tok[32];
    float exp_g[32];
    float exp_last[32];
    float beta[HH_CHUNK];
    union {
        u32 buf_k[HH_CHUNK][HH_STRIDE_K];
        float L_mat[HH_CHUNK][HH_CHUNK];
    } kl;
    union {
        u32 buf_q[HH_MAX_TOKS_CAP][HH_STRIDE_K];
        struct {
            float dmat[HH_MAX_TOKS_CAP][32];
            float cq_pack[HH_CQ_PACK];
        } dc;
    } qd;
};
static_assert(sizeof(PrepSmem64) == 23648u, "PrepSmem64 size");

TESSERA_FN u32 hh_descs_off(u32 seqs) {
    return 4u + ((seqs + 3u) & ~3u);
}

TESSERA_FN const u32* hh_scan_heads(const u32* scan_buf) {
    return scan_buf + 4u;
}

TESSERA_FN const SlimChunkDesc64* hh_scan_descs(const u32* scan_buf, u32 seqs) {
    return reinterpret_cast<const SlimChunkDesc64*>(scan_buf + hh_descs_off(seqs));
}

TESSERA_FN float hh_ld1(const float* p, u64 idx, bool bf) {
    return bf ? prim::from_bf16(reinterpret_cast<const u16*>(p)[idx]) : p[idx];
}

TESSERA_FN float2 hh_ld2(const float* p, u64 idx, bool bf) {
    if (!bf) {
        if (((reinterpret_cast<u64>(p) + (idx << 2u)) & 7ull) == 0ull)
            return *reinterpret_cast<const float2*>(p + idx);
        return make_float2(p[idx], p[idx + 1ull]);
    }
    const u16* h = reinterpret_cast<const u16*>(p) + idx;
    if ((reinterpret_cast<u64>(h) & 3ull) == 0ull) {
        u32 bits = *reinterpret_cast<const u32*>(h);
        return make_float2(__uint_as_float(bits << 16u), __uint_as_float(bits & 0xFFFF0000u));
    }
    return make_float2(prim::from_bf16(h[0]), prim::from_bf16(h[1]));
}

TESSERA_FN void hh_st1(float* p, u64 idx, float v, bool bf) {
    if (bf) reinterpret_cast<u16*>(p)[idx] = prim::to_bf16(v);
    else p[idx] = v;
}

template <bool CS = false>
TESSERA_FN void hh_st2(float* p, u64 idx, float v0, float v1, bool bf) {
    if (bf) {
        u16* h = reinterpret_cast<u16*>(p) + idx;
        if ((reinterpret_cast<u64>(h) & 3ull) == 0ull) {
            u32 bits = prim::to_bf16x2(v0, v1);
            if constexpr (CS) __stcs(reinterpret_cast<u32*>(h), bits);
            else *reinterpret_cast<u32*>(h) = bits;
            return;
        }
    } else {
        float* fp = p + idx;
        if ((reinterpret_cast<u64>(fp) & 7ull) == 0ull) {
            float2 fv = make_float2(v0, v1);
            if constexpr (CS) __stcs(reinterpret_cast<float2*>(fp), fv);
            else *reinterpret_cast<float2*>(fp) = fv;
            return;
        }
    }
    hh_st1(p, idx, v0, bf);
    hh_st1(p, idx + 1ull, v1, bf);
}

TESSERA_FN void hh_copy_row(float* out, u64 dst, u64 src, bool has_src, bool bf) {
    if (bf) {
        u16* hp = reinterpret_cast<u16*>(out);
        hp[dst] = has_src ? hp[src] : u16(0u);
    } else {
        out[dst] = has_src ? out[src] : 0.0f;
    }
}

TESSERA_FN void hh_divmod_small(u32 x, u32 d, u32& q, u32& r) {
    u32 qq = __float2uint_rz(float(x) * __frcp_rn(float(d)));
    if (qq * d > x) qq--;
    else if ((qq + 1u) * d <= x) qq++;
    q = qq;
    r = x - qq * d;
}

TESSERA_FN u32 hh_sw64(u32 r, u32 cu) { return cu ^ ((r & 7u) << 2u); }
TESSERA_FN u32 hh_sw64_f(u32 r, u32 c) { return c ^ r; }

TESSERA_FN u32 hh_pack_bf16(float a, float b) {
#if __CUDA_ARCH__ == 700
    return hh70::pack2(a, b);
#else
    u32 r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
#endif
}

TESSERA_FN void hh_pack_hilo3(float a, float b, u32& hi, u32& lo, u32& rem) {
#if __CUDA_ARCH__ == 700
    hh70::pack_hilo3(a, b, hi, lo, rem);
#else
    hi = hh_pack_bf16(a, b);
    float ra = a - prim::from_bf16(u16(hi));
    float rb = b - prim::from_bf16(u16(hi >> 16u));
    lo = hh_pack_bf16(ra, rb);
    rem = hh_pack_bf16(
        ra - prim::from_bf16(u16(lo)),
        rb - prim::from_bf16(u16(lo >> 16u)));
#endif
}

TESSERA_FN u32 hh_pack_f16(float a, float b) {
#if __CUDA_ARCH__ >= 800
    u32 r;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
#else
    u16 lo, hi;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(lo) : "f"(a));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hi) : "f"(b));
    return u32(lo) | (u32(hi) << 16u);
#endif
}

TESSERA_FN bool hh_bf16x2_bad(u32 w, u32 lim) {
    return ((w & 0x7FFFu) > lim) || (((w >> 16u) & 0x7FFFu) > lim);
}

TESSERA_FN bool hh_bf16x8_bad(uint4 v, u32 lim) {
    return hh_bf16x2_bad(v.x, lim) || hh_bf16x2_bad(v.y, lim) ||
           hh_bf16x2_bad(v.z, lim) || hh_bf16x2_bad(v.w, lim);
}

TESSERA_FN bool hh_rhs_bad(float proj, float bv, float rhs, u32& proj_exp, u32 slot) {
    float ap = fabsf(proj), ar = fabsf(rhs);
    if (!(ar <= HH_LIMIT && ap <= HH_LIMIT)) return true;
    float ab = fabsf(bv);
    if (bv != 0.0f && (rhs == proj || ap >= 0x1p22f * ab || ab < 0x1p-116f)) return true;
    if (ar > 0.0f && ar < 0x1p-116f) return true;
    float am = (ap > ar) ? ap : ar;
    if (am > 0.0f) {
        u32 ep = (__float_as_uint(am) >> 23u) & 0xFFu;
        proj_exp |= ep << (slot << 3u);
    }
    return false;
}

TESSERA_FN bool hh_u_bad(u32 proj_exp, u32 slot, float u_val, float peak, float bv) {
    float au = fabsf(u_val);
    if (!(peak <= HH_LIMIT && au <= HH_LIMIT)) return true;
    float ab = fabsf(bv);
    if (ab == 0.0f) return false;
    u32 ep = (proj_exp >> (slot << 3u)) & 0xFFu;
    if (peak > 0.0f) {
        u32 ek = (__float_as_uint(peak) >> 23u) & 0xFFu;
        if (ek > ep) ep = ek;
    }
    u32 eu = (au > 0.0f) ? ((__float_as_uint(au) >> 23u) & 0xFFu) : 0u;
    u32 eb = (__float_as_uint(ab) >> 23u) & 0xFFu;
    return ep >= eb + 14u && ep >= eu + 14u;
}

TESSERA_FN bool hh_o_bad(float o_val, float peak) {
    return !(peak <= HH_LIMIT && fabsf(o_val) <= HH_LIMIT);
}

TESSERA_FN u32 hh_smem_addr(const void* ptr) {
    return static_cast<u32>(__cvta_generic_to_shared(ptr));
}

TESSERA_FN void hh_cp_async_16(void* smem_dst, const void* gmem_src, bool pred) {
#if __CUDA_ARCH__ >= 800
    if (pred) {
        u32 dst = hh_smem_addr(smem_dst);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(dst), "l"(gmem_src) : "memory");
    } else {
        *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
    }
#else
    *reinterpret_cast<uint4*>(smem_dst) =
        pred ? *reinterpret_cast<const uint4*>(gmem_src) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

TESSERA_FN void hh_cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
TESSERA_FN void hh_cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

#if __CUDA_ARCH__ >= 800
TESSERA_FN void hh_ldm4(u32 (&r)[4], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

TESSERA_FN void hh_ldm4_trans(u32 (&r)[4], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

TESSERA_FN void hh_ldm2(u32 (&r)[2], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}

TESSERA_FN void hh_mma(float d[4], const u32 a[4], const u32 b[2]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif

TESSERA_FN float hh_reduce_g(float x) {
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 4);
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 8);
    return x + __shfl_xor_sync(0xFFFFFFFFu, x, 16);
}

template <u32 NT>
TESSERA_FN void hh_zero_s(float s_reg[NT][4]) {
#pragma unroll
    for (u32 ni = 0u; ni < NT; ni++)
        s_reg[ni][0] = s_reg[ni][1] = s_reg[ni][2] = s_reg[ni][3] = 0.0f;
}

template <u32 NT>
TESSERA_FN void hh_scale_s(float s_reg[NT][4], float factor) {
#pragma unroll
    for (u32 ni = 0u; ni < NT; ni++) {
        s_reg[ni][0] *= factor; s_reg[ni][1] *= factor;
        s_reg[ni][2] *= factor; s_reg[ni][3] *= factor;
    }
}

template <u32 VTILE, u32 NT>
TESSERA_FN void hh_seq_token(
    SeqSmem64T<VTILE>& seq, float s_reg[NT][4],
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    float* out, float scale, u32 heads, u32 kv_heads, u32 width, u32 hh,
    u32 h, u32 kh, u32 v_base, u32 row, u32 io, u32 tid, u32 warp, u32 g, u32 t) {
    u64 rh = u64(row) * u64(heads) + u64(h);
    if (hh > 0u) {
        hh_scale_s<NT>(s_reg, expf(hh_ld1(decay, rh, (io & 8u) != 0u)));
    }
    if (tid < HH_DK) {
        seq.q[tid] = hh_ld1(q, (u64(row) * u64(kv_heads) + u64(kh)) * u64(HH_DK) + u64(tid), (io & 1u) != 0u);
    }
    // Extra projection warps participate in barriers, not reductions.
    u32 kw = warp & 7u;
    u32 v_half = (VTILE == 32u) ? ((warp >> 3u) << 4u) : 0u;
    bool owns_s = (VTILE == 32u) ? (warp < 16u) : (warp < 8u);
    u32 d0 = (kw << 4u) + g, d1 = d0 + 8u;
#pragma unroll 1
    for (u32 step = 0u; step < hh; step++) {
        if (tid < HH_DK) {
            u64 k_off = ((u64(row) * u64(kv_heads) + u64(kh)) * u64(hh) + u64(step)) * u64(HH_DK) + u64(tid);
            seq.k[tid] = hh_ld1(k, k_off, (io & 2u) != 0u);
        }
        if (tid < VTILE) {
            seq.v[tid] = (v_base + tid < width)
                ? hh_ld1(v, (rh * u64(hh) + u64(step)) * u64(width) + u64(v_base + tid), (io & 4u) != 0u)
                : 0.0f;
        }
        float bv = hh_ld1(rate, rh * u64(hh) + u64(step), (io & 16u) != 0u);
        __syncthreads();
        float k0 = seq.k[d0], k1 = seq.k[d1];
#pragma unroll
        for (u32 ni = 0u; ni < NT; ni++) {
            u32 vl = v_half + (ni << 3u) + (t << 1u);
            float p0 = hh_reduce_g(fmaf(s_reg[ni][0], k0, s_reg[ni][2] * k1));
            float p1 = hh_reduce_g(fmaf(s_reg[ni][1], k0, s_reg[ni][3] * k1));
            if (owns_s && g == 0u) { seq.pred[kw][vl] = p0; seq.pred[kw][vl + 1u] = p1; }
        }
        __syncthreads();
        bool last_step = (step + 1u == hh);
#pragma unroll
        for (u32 ni = 0u; ni < NT; ni++) {
            u32 vl = v_half + (ni << 3u) + (t << 1u);
            float pr0 = 0.0f, pr1 = 0.0f;
#pragma unroll 1
            for (u32 w = 0u; w < 8u; w++) {
                pr0 += seq.pred[w][vl];
                pr1 += seq.pred[w][vl + 1u];
            }
            float d0v = bv * (seq.v[vl] - pr0);
            float d1v = bv * (seq.v[vl + 1u] - pr1);
            s_reg[ni][0] = fmaf(k0, d0v, s_reg[ni][0]);
            s_reg[ni][1] = fmaf(k0, d1v, s_reg[ni][1]);
            s_reg[ni][2] = fmaf(k1, d0v, s_reg[ni][2]);
            s_reg[ni][3] = fmaf(k1, d1v, s_reg[ni][3]);
            if (last_step) {
                float q0 = seq.q[d0], q1 = seq.q[d1];
                float o0 = hh_reduce_g(fmaf(s_reg[ni][0], q0, s_reg[ni][2] * q1));
                float o1 = hh_reduce_g(fmaf(s_reg[ni][1], q0, s_reg[ni][3] * q1));
                if (owns_s && g == 0u) { seq.out[kw][vl] = o0; seq.out[kw][vl + 1u] = o1; }
            }
        }
        __syncthreads();
        if (last_step && tid < VTILE && v_base + tid < width) {
            float ov = 0.0f;
#pragma unroll 1
            for (u32 w = 0u; w < 8u; w++) ov += seq.out[w][tid];
            hh_st1(out, rh * u64(width) + u64(v_base + tid), ov * scale, (io & 32u) != 0u);
        }
        __syncthreads();
    }
}

template <typename Smem, bool LDG_ROW = false>
TESSERA_FN bool prep_scan_decay_rate_rows(
    Smem& sm, const u32* row_idx, const float* decay, const float* rate, u32 heads, u32 h,
    u32 cnt, u32 hh, u32 L, bool bf_d, bool bf_b, u32 warp, u32 lane) {
    bool bad = false;
    if (warp == 0u) {
        float gv = 0.0f;
        if (lane < cnt) {
            u32 row = LDG_ROW ? __ldg(&row_idx[lane]) : row_idx[lane];
            u64 rh = u64(row) * u64(heads) + u64(h);
            float raw_g = hh_ld1(decay, rh, bf_d);
            if (!(raw_g <= 0.0f && isfinite(raw_g))) bad = true;
            gv = fmaxf(fminf(raw_g, 0.0f), -104.0f);
        }
        double sc = double(gv);
#pragma unroll
        for (u32 off = 1u; off < 32u; off <<= 1u) {
            double up = __shfl_up_sync(0xFFFFFFFFu, sc, off);
            if (lane >= off) sc += up;
        }
        double g_last = __shfl_sync(0xFFFFFFFFu, sc, cnt - 1u);
        double gt = (lane < cnt) ? sc : 0.0;
        float eg = (lane < cnt) ? __expf(float(gt)) : 0.0f;
        float el = (lane < cnt) ? __expf(float(g_last - gt)) : 0.0f;
        sm.g_tok[lane] = gt;
        sm.exp_g[lane] = eg;
        sm.exp_last[lane] = el;
        if (!(fabsf(eg) <= 64.0f && fabsf(el) <= 64.0f)) bad = true;
    }
    if (warp < 2u) {
        u32 u = (warp << 5u) + lane;
        float bv = 0.0f;
        if (u < L) {
            u32 ts = sm.tok_step[u], tk = ts >> 8u, m = ts & 255u;
            u32 row = LDG_ROW ? __ldg(&row_idx[tk]) : row_idx[tk];
            u64 b_idx = (u64(row) * u64(heads) + u64(h)) * u64(hh) + u64(m);
            bv = hh_ld1(rate, b_idx, bf_b);
            if (!(fabsf(bv) <= 16.0f)) bad = true;
        }
        sm.beta[u] = bv;
    }
    return bad;
}

template <typename Smem>
TESSERA_FN bool prep_scan_decay_rate(
    Smem& sm, const float* decay, const float* rate, u32 heads, u32 h,
    u32 cnt, u32 hh, u32 L, bool bf_d, bool bf_b, u32 warp, u32 lane) {
    return prep_scan_decay_rate_rows<Smem, false>(
        sm, sm.row_idx, decay, rate, heads, h, cnt, hh, L, bf_d, bf_b, warp, lane);
}

TESSERA_FN void prep_issue_qk_async(
    u32 (&buf_k)[HH_CHUNK][HH_STRIDE_K], u32 (&buf_q)[HH_MAX_TOKS_CAP][HH_STRIDE_K],
    const u32* row_idx, const u32 (&tok_step)[HH_CHUNK],
    const float* q, const float* k, u32 kv_heads, u32 kh,
    u32 cnt, u32 hh, u32 L, bool k_u4, bool q_u4, u32 tid) {
    u32 u0 = tid >> 4u, c4 = tid & 15u;
    u32 sw = (c4 ^ (u0 & 7u)) << 2u;
    if (k_u4) {
        const uint4* kp4 = reinterpret_cast<const uint4*>(k);
#pragma unroll 1
        for (u32 it = 0u; it < 4u; it++) {
            u32 u = u0 + (it << 4u);
            if (u < L) {
                u32 ts = tok_step[u], tk = ts >> 8u, m = ts & 255u;
                u64 idx4 = ((u64(row_idx[tk]) * u64(kv_heads) + u64(kh)) * u64(hh) + u64(m)) * 16ull + u64(c4);
                hh_cp_async_16(&buf_k[u][sw], kp4 + idx4, true);
            } else {
                hh_cp_async_16(&buf_k[u][sw], nullptr, false);
            }
        }
    }
    if (q_u4) {
        const uint4* qp4 = reinterpret_cast<const uint4*>(q);
        if (u0 < cnt) {
            u64 idx4 = (u64(row_idx[u0]) * u64(kv_heads) + u64(kh)) * 16ull + u64(c4);
            hh_cp_async_16(&buf_q[u0][sw], qp4 + idx4, true);
        } else {
            hh_cp_async_16(&buf_q[u0][sw], nullptr, false);
        }
        if (u0 < 8u) {
            u32 r = u0 + 16u;
            if (r < cnt) {
                u64 idx4 = (u64(row_idx[r]) * u64(kv_heads) + u64(kh)) * 16ull + u64(c4);
                hh_cp_async_16(&buf_q[r][sw], qp4 + idx4, true);
            } else {
                hh_cp_async_16(&buf_q[r][sw], nullptr, false);
            }
        }
    }
    if (k_u4 || q_u4) hh_cp_async_commit();
}

template <u32 THREADS = 256u, bool PACK_F16 = false>
TESSERA_FN bool hh_load_qk_sync(
    u32 (&buf_k)[HH_CHUNK][HH_STRIDE_K], u32 (&buf_q)[HH_MAX_TOKS_CAP][HH_STRIDE_K],
    const u32* row_idx, const u32 (&tok_step)[HH_CHUNK],
    const float* q, const float* k, u32 kv_heads, u32 kh,
    u32 cnt, u32 hh, u32 L, bool bf_q, bool bf_k, bool do_k, bool do_q, u32 tid) {
    if (tid >= THREADS) return false;
    bool bad = false;
    if (do_k) {
        constexpr u32 K_ITERS = (HH_CHUNK * HH_STRIDE_K) / THREADS;
#pragma unroll 1
        for (u32 it = 0u; it < K_ITERS; it++) {
            u32 lin = tid + it * THREADS, u = lin >> 6u, cu = lin & 63u;
            float2 kv = make_float2(0.0f, 0.0f);
            if (u < L) {
                u32 ts = tok_step[u], tk = ts >> 8u, m = ts & 255u;
                u64 off = ((u64(row_idx[tk]) * u64(kv_heads) + u64(kh)) * u64(hh) + u64(m)) * 128ull + u64(cu << 1u);
                kv = hh_ld2(k, off, bf_k);
                bad |= !(fabsf(kv.x) <= 64.0f && fabsf(kv.y) <= 64.0f);
            }
            u32 packed;
            if constexpr (PACK_F16) packed = hh_pack_f16(kv.x, kv.y);
            else packed = hh_pack_bf16(kv.x, kv.y);
            buf_k[u][hh_sw64(u, cu)] = packed;
        }
    }
    if (do_q) {
        constexpr u32 Q_ITERS = (HH_MAX_TOKS_CAP * HH_STRIDE_K) / THREADS;
#pragma unroll 1
        for (u32 it = 0u; it < Q_ITERS; it++) {
            u32 lin = tid + it * THREADS, r = lin >> 6u, cu = lin & 63u;
            float2 qv = make_float2(0.0f, 0.0f);
            if (r < cnt) {
                u64 off = (u64(row_idx[r]) * u64(kv_heads) + u64(kh)) * 128ull + u64(cu << 1u);
                qv = hh_ld2(q, off, bf_q);
                bad |= !(fabsf(qv.x) <= 64.0f && fabsf(qv.y) <= 64.0f);
            }
            u32 packed;
            if constexpr (PACK_F16) packed = hh_pack_f16(qv.x, qv.y);
            else packed = hh_pack_bf16(qv.x, qv.y);
            buf_q[r][hh_sw64(r, cu)] = packed;
        }
    }
    return bad;
}

TESSERA_FN bool hh_check_qk_async(
    const u32 (&buf_k)[HH_CHUNK][HH_STRIDE_K], const u32 (&buf_q)[HH_MAX_TOKS_CAP][HH_STRIDE_K],
    u32 cnt, u32 L, bool k_u4, bool q_u4, u32 tid) {
    if (tid >= 256u) return false;
    bool bad = false;
    constexpr u32 KLIM = 0x4280u;
    u32 u0 = tid >> 4u, c4 = tid & 15u;
    u32 sw = (c4 ^ (u0 & 7u)) << 2u;
    if (k_u4) {
#pragma unroll 1
        for (u32 it = 0u; it < 4u; it++) {
            u32 u = u0 + (it << 4u);
            if (u < L) bad |= hh_bf16x8_bad(*reinterpret_cast<const uint4*>(&buf_k[u][sw]), KLIM);
        }
    }
    if (q_u4) {
        if (u0 < cnt) bad |= hh_bf16x8_bad(*reinterpret_cast<const uint4*>(&buf_q[u0][sw]), KLIM);
        if (u0 < 8u && (u0 + 16u) < cnt)
            bad |= hh_bf16x8_bad(*reinterpret_cast<const uint4*>(&buf_q[u0 + 16u][sw]), KLIM);
    }
    return bad;
}

TESSERA_FN bool prep_finish_qk_bufs(
    u32 (&buf_k)[HH_CHUNK][HH_STRIDE_K], u32 (&buf_q)[HH_MAX_TOKS_CAP][HH_STRIDE_K],
    const u32* row_idx, const u32 (&tok_step)[HH_CHUNK],
    const float* q, const float* k, u32 kv_heads, u32 kh,
    u32 cnt, u32 hh, u32 L, bool bf_q, bool bf_k, bool k_u4, bool q_u4, u32 tid) {
    bool bad = hh_load_qk_sync(
        buf_k, buf_q, row_idx, tok_step, q, k, kv_heads, kh, cnt, hh, L, bf_q, bf_k, !k_u4, !q_u4, tid);
    if (k_u4 || q_u4) {
        hh_cp_async_wait<0>();
        bad |= hh_check_qk_async(buf_k, buf_q, cnt, L, k_u4, q_u4, tid);
    }
    return bad;
}

template <bool DUAL, bool CLAMP_Q = false>
TESSERA_FN void hh_gemm_ab_k128(
    float c0[2][4], float c1[2][4], u32 a0, u32 a1, u32 b_base, u32 mb0, u32 mb1, u32 nb) {
#if __CUDA_ARCH__ == 700
    hh70::gemm_ab<DUAL, CLAMP_Q>(c0, c1, a0, a1, b_base, mb0, mb1, nb);
#else
    u32 lane = threadIdx.x & 31u;
    u32 ar0 = CLAMP_Q ? ((mb0 == 16u) ? (16u + (lane & 7u)) : (lane & 15u)) : (mb0 + (lane & 15u));
    u32 ar1 = CLAMP_Q ? ((mb1 == 16u) ? (16u + (lane & 7u)) : (lane & 15u)) : (mb1 + (lane & 15u));
    u32 br = nb + (((lane >> 4u) << 3u) | (lane & 7u));
    u32 r0 = a0 + (ar0 << 8u), r1 = a1 + (ar1 << 8u), rb = b_base + (br << 8u);
    u32 a_sw = lane & 7u, b_sw = br & 7u, a_c0 = lane >> 4u, b_c0 = (lane >> 3u) & 1u;
#pragma unroll 2
    for (u32 step = 0u; step < 8u; step++) {
        u32 ka[4], kb[4];
        u32 a_off = (((step << 1u) | a_c0) ^ a_sw) << 4u;
        u32 b_off = (((step << 1u) | b_c0) ^ b_sw) << 4u;
        hh_ldm4(kb, rb + b_off);
        hh_ldm4(ka, r0 + a_off);
        hh_mma(c0[0], ka, kb);
        hh_mma(c0[1], ka, kb + 2u);
        if constexpr (DUAL) {
            u32 qa[4];
            hh_ldm4(qa, r1 + a_off);
            hh_mma(c1[0], qa, kb);
            hh_mma(c1[1], qa, kb + 2u);
        }
    }
#endif
}

template <u32 B, u32 V>
TESSERA_FN void hh_invert_merge(float (&L)[HH_CHUNK][HH_CHUNK], u32 cnt, u32 tid) {
    constexpr u32 TP = B * (B / V);
    u32 p = tid / TP, loc = tid % TP;
    u32 cb = p * (B * 2u), rb = cb + B;
    if (rb < cnt) {
        u32 cols_per_row = B / V;
        u32 lr = loc / cols_per_row, lc0 = (loc % cols_per_row) * V;
        float z[V];
#pragma unroll
        for (u32 j = 0u; j < V; j++) z[j] = 0.0f;
        for (u32 kk = 0u; kk <= lr; kk++) {
            float a = L[rb + lr][hh_sw64_f(rb + lr, rb + kk)];
            u32 rkk = rb + kk;
#pragma unroll
            for (u32 j = 0u; j < V; j++) {
                z[j] = fmaf(a, L[rkk][hh_sw64_f(rkk, cb + lc0 + j)], z[j]);
            }
        }
#pragma unroll
        for (u32 j = 0u; j < V; j++) {
            L[cb + lr][hh_sw64_f(cb + lr, rb + lc0 + j)] = -z[j];
        }
    }
    __syncthreads();
    if (rb < cnt) {
        u32 lc = loc & (B - 1u), lr0 = (loc / B) * V;
        float tv[V];
#pragma unroll
        for (u32 j = 0u; j < V; j++) tv[j] = 0.0f;
        for (u32 kk = lc; kk < B; kk++) {
            float b = L[cb + kk][hh_sw64_f(cb + kk, cb + lc)];
#pragma unroll
            for (u32 j = 0u; j < V; j++) {
                tv[j] = fmaf(L[cb + lr0 + j][hh_sw64_f(cb + lr0 + j, rb + kk)], b, tv[j]);
            }
        }
#pragma unroll
        for (u32 j = 0u; j < V; j++) {
            L[rb + lr0 + j][hh_sw64_f(rb + lr0 + j, cb + lc)] = tv[j];
        }
    }
    __syncthreads();
}

template <bool WIDE512 = false>
TESSERA_FN void hh_invert_64x64(
    float (&L)[HH_CHUNK][HH_CHUNK], u32 cnt, u32 tid, u32 warp, u32 lane) {
    const u32 base = warp * 8u;
    if (base < cnt && lane < 8u) {
        const u32 col = base + lane;
#pragma unroll 1
        for (u32 row = base; row < base + 8u; ++row) {
            float a = L[row][hh_sw64_f(row, col)];
            float sum = a;
            for (u32 k = base + 1u; k < row; ++k) {
                float coef = __shfl_sync(0xffu, a, k - base);
                if (k > col) sum = fmaf(coef, L[k][hh_sw64_f(k, col)], sum);
            }
            if (col <= row) L[row][hh_sw64_f(row, col)] = (col == row) ? 1.0f : -sum;
            __syncwarp(0xffu);
        }
    }
    __syncthreads();
    if (cnt <= 8u) return;
    hh_invert_merge<8u, 1u>(L, cnt, tid);
    if (cnt <= 16u) return;
    hh_invert_merge<16u, 2u>(L, cnt, tid);
    if (cnt <= 32u) return;
    hh_invert_merge<32u, WIDE512 ? 2u : 4u>(L, cnt, tid);
}

TESSERA_FN void hh_build_decay_mat(
    float (&dmat)[HH_MAX_TOKS_CAP][32], const double (&g_tok)[32], u32 cnt, u32 tid, u32 nthr) {
#pragma unroll 1
    for (u32 idx = tid; idx < (cnt << 5u); idx += nthr) {
        u32 tr = idx >> 5u, tc = idx & 31u;
        dmat[tr][tc] = (tc <= tr) ? __expf(float(g_tok[tr] - g_tok[tc])) : 0.0f;
    }
}

TESSERA_FN void prep_write_l_block(
    float (&L_mat)[HH_CHUNK][HH_CHUNK], const float (&dmat)[HH_MAX_TOKS_CAP][32],
    const u32 (&tok_step)[HH_CHUNK], const float (&beta)[HH_CHUNK],
    u32 mb, u32 nb, u32 L, u32 g, u32 t, const float kk[2][4], bool& bad) {
    u32 r0 = mb + g, r1 = r0 + 8u;
    u32 tr0 = tok_step[r0] >> 8u, tr1 = tok_step[r1] >> 8u;
    float br0 = beta[r0], br1 = beta[r1];
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 c0 = nb + (ni << 3u) + (t << 1u), c1 = c0 + 1u;
        u32 tc0 = tok_step[c0] >> 8u, tc1 = tok_step[c1] >> 8u;
        float k00 = kk[ni][0], k01 = kk[ni][1], k10 = kk[ni][2], k11 = kk[ni][3];
        if (r0 < L && ((c0 == r0 && !(br0 * k00 >= -1.0f && br0 * k00 <= 2.5f)) ||
                       (c1 == r0 && !(br0 * k01 >= -1.0f && br0 * k01 <= 2.5f)))) bad = true;
        if (r1 < L && ((c0 == r1 && !(br1 * k10 >= -1.0f && br1 * k10 <= 2.5f)) ||
                       (c1 == r1 && !(br1 * k11 >= -1.0f && br1 * k11 <= 2.5f)))) bad = true;
        float l00 = (r0 < L && c0 < r0) ? (br0 * dmat[tr0][tc0] * k00) : 0.0f;
        float l01 = (r0 < L && c1 < r0) ? (br0 * dmat[tr0][tc1] * k01) : 0.0f;
        float l10 = (r1 < L && c0 < r1) ? (br1 * dmat[tr1][tc0] * k10) : 0.0f;
        float l11 = (r1 < L && c1 < r1) ? (br1 * dmat[tr1][tc1] * k11) : 0.0f;
        if (!(fabsf(l00) <= 4.0f && fabsf(l01) <= 4.0f && fabsf(l10) <= 4.0f && fabsf(l11) <= 4.0f))
            bad = true;
        L_mat[r0][hh_sw64_f(r0, c0)] = l00;
        L_mat[r0][hh_sw64_f(r0, c1)] = l01;
        L_mat[r1][hh_sw64_f(r1, c0)] = l10;
        L_mat[r1][hh_sw64_f(r1, c1)] = l11;
    }
}

TESSERA_FN void prep_write_cq_pack(
    float (&cq_pack)[HH_CQ_PACK], const float (&dmat)[HH_MAX_TOKS_CAP][32],
    const u32 (&tok_step)[HH_CHUNK], u32 qm, u32 nb, u32 cnt, u32 hh, u32 L,
    u32 g, u32 t, const float qk[2][4], bool& bad) {
    u32 r0 = qm + g, r1 = r0 + 8u;
    u32 off0 = hh * ((r0 * (r0 + 1u)) >> 1u);
    u32 off1 = hh * ((r1 * (r1 + 1u)) >> 1u);
    u32 lim0 = (r0 + 1u) * hh, lim1 = (r1 + 1u) * hh;
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 c0 = nb + (ni << 3u) + (t << 1u), c1 = c0 + 1u;
        u32 tc0 = tok_step[c0] >> 8u, tc1 = tok_step[c1] >> 8u;
        float p00 = (r0 < cnt && c0 < L && tc0 <= r0) ? (dmat[r0][tc0] * qk[ni][0]) : 0.0f;
        float p01 = (r0 < cnt && c1 < L && tc1 <= r0) ? (dmat[r0][tc1] * qk[ni][1]) : 0.0f;
        float p10 = (r1 < cnt && c0 < L && tc0 <= r1) ? (dmat[r1][tc0] * qk[ni][2]) : 0.0f;
        float p11 = (r1 < cnt && c1 < L && tc1 <= r1) ? (dmat[r1][tc1] * qk[ni][3]) : 0.0f;
        if (!(fabsf(p00) <= 16.0f && fabsf(p01) <= 16.0f &&
              fabsf(p10) <= 16.0f && fabsf(p11) <= 16.0f)) {
            bad = true;
        }
        if (r0 < cnt) {
            if (c0 < lim0) cq_pack[off0 + c0] = p00;
            if (c1 < lim0) cq_pack[off0 + c1] = p01;
        }
        if (r1 < cnt) {
            if (c0 < lim1) cq_pack[off1 + c0] = p10;
            if (c1 < lim1) cq_pack[off1 + c1] = p11;
        }
    }
}

TESSERA_FN u32 hh_decode_gqa_head(u32 head, u32 heads, u32 kv_heads) {
    u32 kh, gqa_grp, tmp;
    hh_divmod_small(heads, kv_heads, gqa_grp, tmp);
    hh_divmod_small(head, gqa_grp, kh, tmp);
    return kh;
}

TESSERA_FN void hh_init_tok_step(u32 (&tok_step)[HH_CHUNK], u32 hh, u32 tid) {
    if (tid < HH_CHUNK) {
        u32 tk, m;
        hh_divmod_small(tid, hh, tk, m);
        if (tk >= HH_MAX_TOKS_CAP) tk = HH_MAX_TOKS_CAP - 1u;
        tok_step[tid] = (tk << 8u) | m;
    }
}

TESSERA_FN u32 hh_pack_ts_r01(u32 r0, u32 hh) {
    u32 tk0, m0, tk1, m1;
    hh_divmod_small(r0, hh, tk0, m0);
    hh_divmod_small(r0 + 8u, hh, tk1, m1);
    if (tk0 >= HH_MAX_TOKS_CAP) tk0 = HH_MAX_TOKS_CAP - 1u;
    if (tk1 >= HH_MAX_TOKS_CAP) tk1 = HH_MAX_TOKS_CAP - 1u;
    return (tk0 << 8u) | m0 | (tk1 << 24u) | (m1 << 16u);
}

template <typename Smem>
TESSERA_FN bool prep_stage_chunk(
    Smem& sm, u32 (&buf_k)[HH_CHUNK][HH_STRIDE_K], u32 (&buf_q)[HH_MAX_TOKS_CAP][HH_STRIDE_K],
    const SlimChunkDesc64& desc, const float* q, const float* k,
    const float* decay, const float* rate, float scale,
    u32 heads, u32 kv_heads, u32 head, u32 kh, u32 cnt, u32 hh, u32 L,
    u32 io, bool k_u4, bool q_u4, u32 tid, u32 warp, u32 lane) {
    if (tid < cnt) sm.row_idx[tid] = desc.row_idx[tid];
    __syncthreads();
    if (tid < CDH_WY_THREADS) {
        prep_issue_qk_async(buf_k, buf_q, sm.row_idx, sm.tok_step,
                            q, k, kv_heads, kh, cnt, hh, L, k_u4, q_u4, tid);
    }
    bool bad = prep_scan_decay_rate(
        sm, decay, rate, heads, head, cnt, hh, L, (io & 8u) != 0u, (io & 16u) != 0u, warp, lane);
    if (tid < CDH_WY_THREADS) {
        bad |= prep_finish_qk_bufs(
            buf_k, buf_q, sm.row_idx, sm.tok_step, q, k, kv_heads, kh, cnt, hh, L,
            (io & 1u) != 0u, (io & 2u) != 0u, k_u4, q_u4, tid);
    }
    return bad || !(fabsf(scale) <= 64.0f);
}

TESSERA_FN bool prep_qk_gemm(
    float qk[2][4], u32& qm, u32& q_nb, u32 a_q, u32 a_k,
    u32 cnt, u32 hh, u32 L, u32 warp, bool active) {
    qm = (warp & 4u) << 2u;
    q_nb = (warp & 3u) << 4u;
    bool has_qk = active && qm < cnt && q_nb < L && q_nb < (qm + 16u) * hh;
    if (has_qk) {
        float dummy[2][4];
        hh_gemm_ab_k128<false, true>(qk, dummy, a_q, 0u, a_k, qm, 0u, q_nb);
    }
    return has_qk;
}

TESSERA_FN void prep_kk_gemm(
    float c0[2][4], float c1[2][4], u32& mb0, u32& nb0, u32 a_k, u32 warp) {
    mb0 = 0u; nb0 = 0u;
    if (warp == 2u || warp == 3u) {
        mb0 = (warp == 3u) ? 0u : 32u;
        hh_gemm_ab_k128<true, false>(c0, c1, a_k, a_k, a_k, mb0, mb0 + 16u, 0u);
    } else if (warp < 8u) {
        switch (warp) {
            case 0u: mb0 = 16u; nb0 = 16u; break;
            case 1u: mb0 = 32u; nb0 = 16u; break;
            case 4u: mb0 = 48u; nb0 = 16u; break;
            case 5u: mb0 = 32u; nb0 = 32u; break;
            case 6u: mb0 = 48u; nb0 = 32u; break;
            default: mb0 = 48u; nb0 = 48u; break;
        }
        hh_gemm_ab_k128<false, false>(c0, c1, a_k, 0u, a_k, mb0, 0u, nb0);
    }
}

}  // namespace

// Parallel chunk prep emitting FP32 T and C_q tables.
extern "C" __global__ __launch_bounds__(WY_THREADS, CDH_WY_GROUPS) void HH_PREP_ENTRY(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ decay, const float* __restrict__ rate,
    const u32* __restrict__ scan_buf,
    SlimChunkPrep64* __restrict__ preps,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 store) {
    u32 cid = blockIdx.x, head = blockIdx.y;
    if (head >= heads) return;
    if (gridDim.x <= 65535u && gridDim.y == heads) {
        u32 lin = head * gridDim.x + cid;
        cid = lin / heads; head = lin - cid * heads;
    }

    u32 io = (store >> 1u) & 63u, hh = store >> 8u;
#if __CUDA_ARCH__ >= 800
    bool k_u4 = ((io & 2u) != 0u) && ((reinterpret_cast<u64>(k) & 15ull) == 0ull);
    bool q_u4 = ((io & 1u) != 0u) && ((reinterpret_cast<u64>(q) & 15ull) == 0ull);
#else
    bool k_u4 = false, q_u4 = false;
#endif
    u32 kh = hh_decode_gqa_head(head, heads, kv_heads);
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;

    __shared__ PrepSmem64 sm;
    hh_init_tok_step(sm.tok_step, hh, tid);
    TESSERA_PDL_WAIT();
    if (cid >= scan_buf[0]) return;

    const SlimChunkDesc64& desc = hh_scan_descs(scan_buf, seqs)[cid];
    u32 cnt = desc.cnt;
    if (desc.dup_r != 0xFFFFFFFFu || cnt <= 1u) return;
    u32 L = cnt * hh;

    SlimChunkPrep64& prep = preps[u64(cid) * u64(heads) + u64(head)];
    bool bad = prep_stage_chunk(
        sm, sm.kl.buf_k, sm.qd.buf_q, desc, q, k, decay, rate, scale,
        heads, kv_heads, head, kh, cnt, hh, L, io, k_u4, q_u4, tid, warp, lane);
    if (__syncthreads_or(bad ? 1 : 0) != 0) { if (tid == 0u) prep.bad = 1u; return; }

    u32 a_k = hh_smem_addr(&sm.kl.buf_k[0][0]), a_q = hh_smem_addr(&sm.qd.buf_q[0][0]);

    // Compute Q@K^T first so qk regs die before K@K^T.
    {
        float qk[2][4] = {{0.0f}};
        u32 qm = 0u, q_nb = 0u;
        bool has_qk = prep_qk_gemm(
            qk, qm, q_nb, a_q, a_k, cnt, hh, L, warp, WY_THREADS == 256 || warp >= 4u);
        __syncthreads();
        hh_build_decay_mat(sm.qd.dc.dmat, sm.g_tok, cnt, tid, WY_THREADS);
        for (u32 i = tid; i < HH_CQ_PACK; i += WY_THREADS) sm.qd.dc.cq_pack[i] = 0.0f;
        __syncthreads();
        if (has_qk) {
            prep_write_cq_pack(sm.qd.dc.cq_pack, sm.qd.dc.dmat, sm.tok_step, qm, q_nb, cnt, hh, L, g, t, qk, bad);
        }
    }

    float c0[2][4] = {{0.0f}}, c1[2][4] = {{0.0f}};
    u32 mb0 = 0u, nb0 = 0u;
    prep_kk_gemm(c0, c1, mb0, nb0, a_k, warp);
    __syncthreads();
    if (tid < (HH_CQ_PACK >> 2u)) {
        reinterpret_cast<float4*>(prep.cq_pack)[tid] = reinterpret_cast<const float4*>(sm.qd.dc.cq_pack)[tid];
    }
    if (warp == 2u || warp == 3u) {
        prep_write_l_block(sm.kl.L_mat, sm.qd.dc.dmat, sm.tok_step, sm.beta, mb0, 0u, L, g, t, c0, bad);
        prep_write_l_block(sm.kl.L_mat, sm.qd.dc.dmat, sm.tok_step, sm.beta, mb0 + 16u, 0u, L, g, t, c1, bad);
    } else if (warp < 8u) {
        prep_write_l_block(sm.kl.L_mat, sm.qd.dc.dmat, sm.tok_step, sm.beta, mb0, nb0, L, g, t, c0, bad);
    }
    if (__syncthreads_or(bad ? 1 : 0) != 0) { if (tid == 0u) prep.bad = 1u; return; }

    // Extra threads skip all merge tiles.
    hh_invert_64x64(sm.kl.L_mat, L, tid, warp, lane);

    float4* t_dst = reinterpret_cast<float4*>(&prep.t_pack[0][0]);
#pragma unroll 1
    for (u32 idx = tid; idx < 512u; idx += WY_THREADS) {
        u32 p = idx >> 4u, c0 = (idx & 15u) << 2u;
        float vals[4];
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            u32 k = c0 + j;
            float v = 0.0f;
            if (p == 0u) {
                if (63u < L && k < 63u) v = sm.kl.L_mat[63u][hh_sw64_f(63u, k)];
            } else if (k < p) {
                if (p < L) v = sm.kl.L_mat[p][hh_sw64_f(p, k)];
            } else if (k < 63u) {
                u32 rh = 63u - p;
                if (rh < L) v = sm.kl.L_mat[rh][hh_sw64_f(rh, k - p)];
            }
            if (!(fabsf(v) <= 16.0f)) bad = true;
            vals[j] = v;
        }
        t_dst[idx] = make_float4(vals[0], vals[1], vals[2], vals[3]);
    }

    TESSERA_PDL_GO();
    if (tid < 32u) {
        prep.exp_g[tid] = sm.exp_g[tid];
        prep.exp_last[tid] = sm.exp_last[tid];
    }
    if (tid < HH_CHUNK) prep.beta[tid] = sm.beta[tid];
    int any_bad = __syncthreads_or(bad ? 1 : 0);
    if (tid == 0u) prep.bad = any_bad ? 1u : 0u;
}

#endif
