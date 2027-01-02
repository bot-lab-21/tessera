//! Launch row, context and prompt chunk sizes.

#[cfg(test)]
mod buckets_test;
#[cfg(test)]
mod pad_cut_test;

use crate::EXACT_SPLIT_MIN_PROMPT;

/// Rounds a causal context length up to a power-of-two bucket.
pub fn context_bucket(needed: usize, cap: usize) -> u64 {
    let floor = if cap >= 2048 { 2048 } else { 256 };
    needed.max(floor).next_power_of_two().min(cap) as u64
}

/// Rounds a launch row count up to compact buckets.
pub fn row_bucket(n: usize) -> usize {
    if n <= 9 {
        n.max(1)
    } else if n <= 16 {
        n.div_ceil(4) * 4
    } else if n <= 64 {
        n.div_ceil(8) * 8
    } else if n <= 256 {
        n.div_ceil(32) * 32
    } else if n <= tessera_engine_settings::FAST_MAX_ROWS {
        n.div_ceil(256) * 256
    } else if n <= 4096 {
        n.div_ceil(512) * 512
    } else {
        let p = n.next_power_of_two();
        let mid = p - (p >> 2);
        if n <= mid { mid } else { p }
    }
}

/// Cuts a prompt chunk just above a bucket step.
pub fn pad_cut(n: usize) -> usize {
    if n <= tessera_engine_settings::FAST_MAX_ROWS {
        return n;
    }
    let upper = row_bucket(n);
    let lower = if upper <= 4096 {
        upper - 512
    } else if upper.is_power_of_two() {
        upper - (upper >> 2)
    } else {
        upper / 3 * 2
    };
    if (n - lower) * 2 <= upper - lower {
        lower
    } else {
        n
    }
}

/// Coarse row buckets for 1-layer MTP launches.
pub fn mtp_row_bucket(m: usize) -> usize {
    if m <= 4 {
        m.max(1)
    } else {
        m.checked_next_power_of_two().unwrap_or(m)
    }
}

/// All `mtp_row_bucket` values up to `cap`.
pub fn mtp_buckets(cap: usize) -> Vec<usize> {
    let pows = std::iter::successors(Some(8usize), |p| p.checked_mul(2));
    (1..=4).chain(pows).take_while(|&n| n <= cap).collect()
}

/// Chunks `n` prompt tokens within `chunk`, holding non-greedy finals.
pub fn prefill_len(n: usize, pos: usize, chunk: usize, greedy: bool) -> usize {
    let mut len = (n - pos).min(chunk);
    if !greedy && pos + len == n && len > 1 {
        len = n - 1 - pos;
    }
    len
}

/// Effective tail split for `n` prompt tokens from `start_pos`.
pub fn prompt_tail_split(n: usize, start_pos: usize, tail_split: usize) -> usize {
    if n >= EXACT_SPLIT_MIN_PROMPT && n.saturating_sub(start_pos) < EXACT_SPLIT_MIN_PROMPT {
        0
    } else {
        tail_split
    }
}

/// Cuts chunk `len` at the stateful split before prompt end.
pub fn split_len(n: usize, pos0: usize, len: usize, tail_split: usize) -> usize {
    let off = if n >= EXACT_SPLIT_MIN_PROMPT {
        tail_split
    } else {
        usize::from(n >= 2)
    };
    let target = n.saturating_sub(off);
    if tail_split > 0 && n >= 2 && pos0 < target && pos0 + len > target {
        target - pos0
    } else {
        len
    }
}
