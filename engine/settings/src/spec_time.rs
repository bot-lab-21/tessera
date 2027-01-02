//! Step time metrics of speculative decoding.

use crate::metrics::{Histogram, Metric};

crate::declare_metric!(
    pub DRAFT_SECONDS = "tessera:spec_draft_seconds",
    "Seconds per drafter forward.",
    1_000_000,
    [250, 500, 1_000, 2_000, 4_000, 8_000, 16_000, 32_000, 64_000, 128_000, 256_000]
);
crate::declare_metric!(
    pub VERIFY_SECONDS = "tessera:spec_verify_seconds",
    "Seconds per target verify step.",
    1_000_000,
    [2_000, 4_000, 8_000, 16_000, 32_000, 64_000, 128_000, 256_000, 512_000, 1_024_000, 2_048_000]
);

/// Adds `ms` to a microsecond total and its histogram.
pub fn add_ms(total: &Metric, each: &Histogram, ms: f64) {
    if ms.is_finite() && ms > 0.0 {
        let us = (ms * 1e3).round() as u64;
        total.add(us);
        each.observe(us);
    }
}
