//! YOCO prefill tail-split bucket heuristics.

use crate::{Hooks, prompt_tail_split, row_bucket};

/// Last page boundary before `n` that a stateful store checkpoints.
pub fn store_cut(target: &dyn Hooks, n: usize) -> Option<usize> {
    if !target.stateful() || !target.has_kv_store() {
        return None;
    }
    let page = target.lanes()?.page;
    let cut = n.saturating_sub(1).checked_div(page)? * page;
    (cut > 0).then_some(cut)
}

/// Grows full-depth tail `need` so `store_cut` sees whole rings.
pub fn store_yoco_tail(target: &dyn Hooks, n: usize, need: usize) -> usize {
    let tail = target.yoco_tail();
    match store_cut(target, n) {
        Some(cut) if need > 0 && tail > 1 => need.max(tail + n - cut),
        _ => need,
    }
}

/// Largest `row_bucket` at or below `x`, or `0` below `256`.
fn prev_row_bucket(x: usize) -> usize {
    if x < 256 {
        return 0;
    }
    if x <= tessera_engine_settings::FAST_MAX_ROWS {
        return (x / 256) * 256;
    }
    if x <= 4096 {
        return (x / 512) * 512;
    }
    let p = x.next_power_of_two();
    if x == p {
        return p;
    }
    let mid = p - (p >> 2);
    if x >= mid { mid } else { p >> 1 }
}

/// Full-depth bucket cost and launch count of `r` rows.
fn full_cost(r: usize, chunk: usize) -> (usize, usize) {
    let full = r / chunk;
    let rem = r % chunk;
    let launches = full + usize::from(rem > 0);
    let tail = if rem > 0 { 2 * row_bucket(rem) } else { 0 };
    (full * 2 * row_bucket(chunk) + tail, launches)
}

/// Splits a YOCO prompt before its tail when buckets shrink.
pub fn yoco_tail_split(
    n: usize,
    start: usize,
    pos: usize,
    (chunk, yoco, exact): (usize, usize, usize),
) -> usize {
    const LAUNCH_MARGIN: usize = 1536;
    let cut = n.saturating_sub(yoco);
    let rem = n.saturating_sub(pos);
    let len = rem.min(chunk);
    if yoco > 0 && chunk > 0 && cut > pos && pos + len > cut {
        let early = cut - pos;
        let (base_cost, base_n) = full_cost(rem, chunk);
        let eval = |e: usize| {
            let tail = rem - e;
            let (tc, tn) = full_cost(tail, chunk);
            let extra = (1 + tn).saturating_sub(base_n);
            (row_bucket(e) + tc + extra * LAUNCH_MARGIN, tail)
        };
        let mut best = (base_cost, 0usize);
        let exact_c = eval(early);
        if exact_c.0 < best.0 {
            best = exact_c;
        }
        let ef = prev_row_bucket(early);
        if ef > 0 && ef < early {
            let floor_c = eval(ef);
            if floor_c.0 < best.0 {
                best = floor_c;
            }
        }
        if best.1 > 0 {
            return best.1;
        }
    }
    prompt_tail_split(n, start, exact)
}
