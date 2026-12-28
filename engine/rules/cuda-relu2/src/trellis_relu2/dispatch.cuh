#include <tessera/1/core>
#include <tessera/1/trellis>
#if defined(TESSERA_CUDA)
using namespace tessera;

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ trellis::word_map r2_dec_map(u32 lane) {
    if constexpr (trellis::e4m3_pair(BOOK) || BOOK == trellis::BOOK_PMUL1X_F16) {
        return trellis::map_word_pair<K2>(lane);
    } else {
        return trellis::map_word<K2 / 2u>(lane);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
static __device__ __forceinline__ const u32* r2_sm70_bptr(const u32* btab, u32 lane, u32 lim) {
    u32 r = mma::sm70_qp_r(lane), qp = mma::sm70_qp_id(lane);
    u32 br = (r < lim) ? r : 0u;
    return btab + (((br << 2u) | ((qp & 1u) << 1u)) << 1u) + (qp >> 1u);
}

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void r2_sm70_mma1(
    const u32* wt, const u32* xb, u32 j, u32 u_stride, const trellis::word_map& wm,
    mma::Sm70Acc* acc) {
    constexpr u32 TW = 4u * K2;
    u32 lane = threadIdx.x & 31u;
TESSERA_SM70_U1
    for (u32 u = 0u; u < 8u; u++) {
        u32 fa[4], qa[4];
        trellis::decode_tile_k2<K2, BOOK>(wt + (u * 8u + j) * TW, wm, fa);
        mma::sm70_prep_a(fa, qa, lane);
        const u32* bp = xb + u * u_stride;
        u32 qb[2] = {bp[0], bp[2]};
        acc[0].mma_qp(qa, qb);
    }
}

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void r2_sm70_mma2(
    const u32* wt0, const u32* wt1, const u32* xb, u32 j, u32 u_stride,
    const trellis::word_map& wm, mma::Sm70Acc* acc0, mma::Sm70Acc* acc1) {
    constexpr u32 TW = 4u * K2;
    u32 lane = threadIdx.x & 31u;
TESSERA_SM70_U1
    for (u32 u = 0u; u < 8u; u++) {
        const u32* bp = xb + u * u_stride;
        u32 qb[2] = {bp[0], bp[2]}, fa[4], qa[4];
        trellis::decode_tile_k2<K2, BOOK>(wt0 + (u * 8u + j) * TW, wm, fa);
        mma::sm70_prep_a(fa, qa, lane);
        acc0[0].mma_qp(qa, qb);
        trellis::decode_tile_k2<K2, BOOK>(wt1 + (u * 8u + j) * TW, wm, fa);
        mma::sm70_prep_a(fa, qa, lane);
        acc1[0].mma_qp(qa, qb);
    }
}

static __device__ __forceinline__ void r2_sm70_split_v(
    mma::Sm70Acc* acc, const u32 fa[4], uint2 v, u32 u, u32 lane) {
    u32 qa[4], base = (u << 2u) + ((lane & 4u) >> 1u);
    u32 qx0 = __shfl_sync(0xffffffffu, v.x, base), qy0 = __shfl_sync(0xffffffffu, v.y, base);
    u32 qx1 = __shfl_sync(0xffffffffu, v.x, base + 1u), qy1 = __shfl_sync(0xffffffffu, v.y, base + 1u);
    bool hi = (lane & 8u) != 0u;
    u32 qb[2] = {hi ? qy0 : qx0, hi ? qy1 : qx1};
    mma::sm70_prep_a(fa, qa, lane);
    acc[0].mma_qp(qa, qb);
}

#define R2_Q_DECL(Q) mma::Sm70Acc Q[1]; Q[0].zero()
#define R2_Q_DECL_IF(Q, COND) mma::Sm70Acc Q[1]; if (COND) Q[0].zero()
#define R2_Q_ARG(A, Q) (Q)
#define R2_Q_FLUSH(A, Q, LANE) (Q)[0].flush_store((A)[0], (LANE))
#define R2_Q_FLUSH_IF(A, Q, COND, LANE) if (COND) (Q)[0].flush_store((A)[0], (LANE))
#define R2_Q_FLUSH_SCALE(BOOK, A, Q, LANE) (Q)[0].flush_store((A)[0], (LANE)); r2_scale_acc<BOOK>(A)
#define R2_Q_FLUSH_SCALE_IF(BOOK, A, Q, COND, LANE) \
    if (COND) { (Q)[0].flush_store((A)[0], (LANE)); r2_scale_acc<BOOK>(A); }
#define R2_XB(BTAB, LANE, LIM, BLANE) ((void)(BLANE), r2_sm70_bptr((BTAB), (LANE), (LIM)))
#define R2_BLK_XB(BTAB, LANE, NR) r2_sm70_bptr((BTAB), (LANE), (NR))
#define R2_MMA1(K2, BOOK, WT, XB, J, US, WM, ACC) r2_sm70_mma1<K2, BOOK>(WT, XB, J, US, WM, ACC)
#define R2_MMA2(K2, BOOK, W0, W1, XB, J, US, WM, A0, A1) \
    r2_sm70_mma2<K2, BOOK>(W0, W1, XB, J, US, WM, A0, A1)
#define R2_BLK_MMA(K2, BOOK, WT, XB, J, WM, ACC) r2_sm70_mma1<K2, BOOK>(WT, XB, J, 64u, WM, ACC)
#define R2_DN_MMA(K2, BOOK, WT, BTAB, J, LANE, BM, WM, ACC) \
    r2_sm70_mma1<K2, BOOK>(WT, r2_sm70_bptr((BTAB), (LANE), (BM)), J, (BM) << 3u, WM, ACC)
#define R2_SPLIT_STEP(ACC, FA, V, U, LANE) r2_sm70_split_v(ACC, FA, V, U, LANE)
#else
#define R2_Q_DECL(Q)
#define R2_Q_DECL_IF(Q, COND)
#define R2_Q_ARG(A, Q) (A)
#define R2_Q_FLUSH(A, Q, LANE)
#define R2_Q_FLUSH_IF(A, Q, COND, LANE)
#define R2_Q_FLUSH_SCALE(BOOK, A, Q, LANE)
#define R2_Q_FLUSH_SCALE_IF(BOOK, A, Q, COND, LANE)
#define R2_XB(BTAB, LANE, LIM, BLANE) ((BTAB) + ((BLANE) << 1u))
#define R2_BLK_XB(BTAB, LANE, NR) ((BTAB) + ((LANE) << 1u))
#define R2_MMA1(K2, BOOK, WT, XB, J, US, WM, ACC) r2_k2_mma1<K2, BOOK>(WT, XB, J, US, WM, ACC)
#define R2_MMA2(K2, BOOK, W0, W1, XB, J, US, WM, A0, A1) \
    r2_k2_mma2<K2, BOOK>(W0, W1, XB, J, US, WM, A0, A1)
#define R2_BLK_MMA(K2, BOOK, WT, XB, J, WM, ACC) \
    trellis::blk_mma_k2<K2, BOOK, 1u>(WT, XB, 512u, J, WM, ACC)
#define R2_DN_MMA(K2, BOOK, WT, BTAB, J, LANE, BM, WM, ACC) \
    r2_dn_mma<K2, BOOK>(WT, BTAB, J, LANE, BM, WM, ACC)
#define R2_SPLIT_STEP(ACC, FA, V, U, LANE)                                                       \
    do {                                                                                         \
        u32 _src = (U) * 4u + ((LANE) & 3u);                                                     \
        u32 _fb[2] = {__shfl_sync(0xffffffffu, (V).x, _src),                                     \
                      __shfl_sync(0xffffffffu, (V).y, _src)};                                    \
        trellis::mma_m16n8k16((ACC)[0], FA, _fb);                                                \
    } while (0)
#endif
#define R2_UP1_K2_OK(K2) ((K2) <= 6u)

#if defined(R2_DN_SPLIT_N)
#if R2_ONLY_K2 == 4
#define R2_DN_SPLIT_SYM r2c_dec_dn_split_k2
#else
#define R2_DN_SPLIT_SYM r2c_dec_dn_split_k3
#endif
#endif

template <template <u32, u32> class Run, class... A>
static __device__ void r2_dispatch(u32 k2, u32 book, A&&... a) {
    switch ((book << 4u) | k2) {
        case (trellis::BOOK_PMCGX << 4u) | 4u: Run<4u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMCGX << 4u) | 6u: Run<6u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMCGX << 4u) | 8u: Run<8u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X << 4u) | 4u: Run<4u, trellis::BOOK_PMUL1X>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X << 4u) | 6u: Run<6u, trellis::BOOK_PMUL1X>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X << 4u) | 8u: Run<8u, trellis::BOOK_PMUL1X>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MUL1 << 4u) | 4u: Run<4u, trellis::BOOK_MUL1>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MUL1 << 4u) | 6u: Run<6u, trellis::BOOK_MUL1>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MUL1 << 4u) | 8u: Run<8u, trellis::BOOK_MUL1>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MUL1 << 4u) | 10u: Run<10u, trellis::BOOK_MUL1>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MUL1 << 4u) | 12u: Run<12u, trellis::BOOK_MUL1>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MCG << 4u) | 4u: Run<4u, trellis::BOOK_MCG>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MCG << 4u) | 6u: Run<6u, trellis::BOOK_MCG>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MCG << 4u) | 8u: Run<8u, trellis::BOOK_MCG>::run(static_cast<A&&>(a)...); break;
        default: __trap();
    }
}

#if defined(R2_ONLY_K2) && defined(R2_ONLY_BOOK)
constexpr u32 R2_K2_WT = 256u * R2_ONLY_K2;
constexpr bool R2_K2_BATCH = (R2_ONLY_K2 <= 6u);
#define R2_RUN_ATTR __forceinline__
template <template <u32, u32> class Run, class... A>
static __device__ __forceinline__ void r2_k2_dispatch(u32, u32, A&&... a) { Run<R2_ONLY_K2, R2_ONLY_BOOK>::run(static_cast<A&&>(a)...); }
#else
constexpr u32 R2_K2_WT = 2048u;
constexpr bool R2_K2_BATCH = false;
#define R2_RUN_ATTR __noinline__
template <template <u32, u32> class Run, class... A>
static __device__ void r2_k2_dispatch(u32 k2, u32 book, A&&... a) {
    if (book != trellis::BOOK_PMUL1X_F16 && book != trellis::BOOK_MUL1_F16 && !trellis::e4m3_pair(book)) {
        r2_dispatch<Run>(k2, book, static_cast<A&&>(a)...); return;
    }
    switch ((book << 4u) | k2) {
        case (trellis::BOOK_PMUL1X_F16 << 4u) | 3u: Run<3u, trellis::BOOK_PMUL1X_F16>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X_F16 << 4u) | 4u: Run<4u, trellis::BOOK_PMUL1X_F16>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X_F16 << 4u) | 5u: Run<5u, trellis::BOOK_PMUL1X_F16>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X_F16 << 4u) | 6u: Run<6u, trellis::BOOK_PMUL1X_F16>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X_F16 << 4u) | 8u: Run<8u, trellis::BOOK_PMUL1X_F16>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMCGX << 4u) | 3u: Run<3u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMCGX << 4u) | 4u: Run<4u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMCGX << 4u) | 5u: Run<5u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMCGX << 4u) | 6u: Run<6u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X << 4u) | 3u: Run<3u, trellis::BOOK_PMUL1X>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X << 4u) | 4u: Run<4u, trellis::BOOK_PMUL1X>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X << 4u) | 5u: Run<5u, trellis::BOOK_PMUL1X>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X << 4u) | 6u: Run<6u, trellis::BOOK_PMUL1X>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X << 4u) | 8u: Run<8u, trellis::BOOK_PMUL1X>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMCGX << 4u) | 8u: Run<8u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MUL1_F16 << 4u) | 4u: Run<4u, trellis::BOOK_MUL1_F16>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MUL1_F16 << 4u) | 6u: Run<6u, trellis::BOOK_MUL1_F16>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MUL1_F16 << 4u) | 8u: Run<8u, trellis::BOOK_MUL1_F16>::run(static_cast<A&&>(a)...); break;
        default: __trap();
    }
}
#endif

#endif
