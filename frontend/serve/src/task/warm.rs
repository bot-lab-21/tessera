//! Startup plan warmup bucket ordering for `generate`.

/// Distinct prefill row buckets warmed at boot.
pub(crate) fn warm_prefill_rows(chunk: usize, fine: bool) -> Vec<usize> {
    if chunk <= 1 {
        return Vec::new();
    }
    let mut rows = vec![chunk];
    for r in [
        12288usize, 8192, 6144, 4096, 3584, 3072, 2560, 2048, 1920, 1792, 1664, 1536, 1408, 1280,
        1152, 1024, 896, 768, 640, 512, 384, 256, 224, 192, 160, 128, 96, 64, 56, 48, 40, 32, 24,
        16,
    ] {
        let fine_only = (384..=1920).contains(&r) && !r.is_multiple_of(256);
        if r < chunk && (fine || !fine_only) && !rows.contains(&r) {
            rows.push(r);
        }
    }
    rows
}

/// Orders warmup buckets from lowest to highest LRU priority.
pub(crate) fn warm_plan_buckets(
    chunk: usize,
    fine: bool,
    decode: &[usize],
) -> Vec<(&'static str, usize, bool, usize)> {
    const HOT_DECODE_MAX: usize = 16;
    let prefill = warm_prefill_rows(chunk, fine);
    let mut out = Vec::with_capacity(prefill.len() + decode.len());
    // Rare large decode buckets first so they evict first.
    let mut large_dec: Vec<usize> = decode
        .iter()
        .copied()
        .filter(|&r| r > HOT_DECODE_MAX)
        .collect();
    large_dec.sort_unstable_by(|a, b| b.cmp(a));
    out.extend(large_dec.into_iter().map(|r| ("decode", r, false, 1)));
    // Small and medium prefill tails in ascending order.
    out.extend(
        prefill
            .iter()
            .copied()
            .filter(|&r| r != chunk)
            .rev()
            .map(|r| ("prefill", r, true, r)),
    );
    // Hot small decode buckets with 1..=8 newest.
    out.extend(
        decode
            .iter()
            .copied()
            .filter(|&r| r <= HOT_DECODE_MAX)
            .rev()
            .map(|r| ("decode", r, false, 1)),
    );
    // Full-chunk prefill last so it stays MRU.
    if prefill.contains(&chunk) {
        out.push(("prefill", chunk, true, chunk));
    }
    out
}
