// Shared tensor-op fetch helpers for picked-group shaders.

template <bool STATIC, uint KC> struct TmTxB { using Type = TmTxGroup; };
template <uint KC> struct TmTxB<true, KC> {
    using Type = tensor<threadgroup half, extents<int32_t, int32_t(KC), 128>, tensor_inline>;
};

// Fetches one KC=32 k3 chunk from pre-offset pointers.
static inline void tm_tx_k3_fetch(
    device const uint *p0, device const uint *p1, uint off, thread uint *ra, thread uint *rb) {
    ra[0] = p0[off];
    rb[0] = p1[off];
    ra[1] = p0[off + 192u];
    rb[1] = p1[off + 192u];
}
