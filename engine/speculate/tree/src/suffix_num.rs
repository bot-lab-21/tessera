//! Tokenizer-free delimited numeric progression and base-10 carry proposer.

use crate::suffix_index::tok_at;

/// Trailing token window inspected for numeric series.
const NUM_SCAN: usize = 48;
/// Maximum digits per numeric record.
const MAX_DIGITS: usize = 12;
/// Maximum separator length scanned by tokenizer-free carry fallback.
const RAW_MAX_DELIM: usize = 4;
/// Maximum delimited records parsed from the trailing window.
const MAX_RECS: usize = 16;

/// Finds the digit zero token ID from observed records.
fn pin_zero(recs: &[&[u32]]) -> Option<u32> {
    let (mut lo, mut hi) = (u32::MAX, 0u32);
    for r in recs {
        for &t in *r {
            (lo, hi) = (lo.min(t), hi.max(t));
        }
    }
    if hi < lo || hi - lo > 9 {
        return None;
    }
    if hi - lo == 9 {
        return Some(lo);
    }
    for w in recs.windows(2) {
        let (a, b) = (w[0], w[1]);
        if a.len() == b.len() && a.len() >= 2 {
            if let Some(j) = (1..a.len()).rev().find(|&k| a[k] != b[k])
                && a[j] > b[j]
                && a[j] - b[j] == 9
                && b[j - 1] == a[j - 1].saturating_add(1)
            {
                return Some(b[j]);
            }
        } else if b.len() == a.len() + 1
            && a.iter().all(|&t| t == a[0])
            && b[1..].iter().all(|&t| t == b[1])
            && a[0] > b[1]
            && a[0] - b[1] == 9
            && b[0] == b[1].saturating_add(1)
        {
            return Some(b[1]);
        }
    }
    None
}

fn decode_base10(digits: &[u32], zero: u32) -> Option<i64> {
    let mut val = 0i64;
    for &t in digits {
        let d = t.checked_sub(zero).filter(|&d| d <= 9)?;
        val = val.checked_mul(10)?.checked_add(i64::from(d))?;
    }
    Some(val)
}

fn encode_base10(mut val: i64, zero: u32, pad: Option<usize>) -> Option<Vec<u32>> {
    if val < 0 {
        return None;
    }
    let mut out = Vec::new();
    if val == 0 {
        out.push(zero);
    } else {
        while val > 0 {
            out.push(zero.checked_add((val % 10) as u32)?);
            val /= 10;
        }
        out.reverse();
    }
    if let Some(w) = pad.filter(|&w| out.len() < w) {
        let mut p = vec![zero; w - out.len()];
        p.extend_from_slice(&out);
        return Some(p);
    }
    Some(out)
}

/// Fits constant `Δ²y` (`>= 4` terms) or `Δy` (`>= 3` terms).
fn fit_poly(vals: &[i64]) -> Option<(i64, i64, i64)> {
    let m = vals.len();
    if m >= 4 {
        let [y0, y1, y2, y3] = [vals[m - 4], vals[m - 3], vals[m - 2], vals[m - 1]];
        let (d1a, d1b, d1c) = (y1 - y0, y2 - y1, y3 - y2);
        let (d2a, d2b) = (d1b - d1a, d1c - d1b);
        if d2a == d2b && d2a != 0 && d2a.abs() <= 1_000 && d1c.abs() <= 10_000 {
            return Some((y3, d1c, d2a));
        }
    }
    if m >= 3 {
        let [y0, y1, y2] = [vals[m - 3], vals[m - 2], vals[m - 1]];
        let (d1a, d1b) = (y1 - y0, y2 - y1);
        if d1a == d1b && d1a != 0 && d1a.abs() <= 10_000 {
            return Some((y2, d1b, 0));
        }
    }
    None
}

fn emit_num(
    (mut y, mut d1, d2): (i64, i64, i64),
    (sep, tail): (&[u32], &[u32]),
    (zero, pad): (u32, Option<usize>),
    budget: impl FnOnce() -> usize,
) -> Option<Vec<u32>> {
    let enc = |v: i64| encode_base10(v, zero, pad);
    let next_d1 = d1.checked_add(d2)?;
    let next_y = y.checked_add(next_d1)?;
    let first_toks = enc(next_y)?;
    if !tail.is_empty() && !first_toks.starts_with(tail) {
        return None;
    }
    let max_out = budget();
    if max_out == 0 {
        return None;
    }
    let (mut out, mut first) = (Vec::with_capacity(max_out), true);
    while out.len() < max_out {
        d1 = d1.checked_add(d2)?;
        y = y.checked_add(d1)?;
        let Some(toks) = enc(y) else {
            break;
        };
        if first && !tail.is_empty() {
            out.extend_from_slice(&toks[tail.len()..]);
        } else {
            out.extend_from_slice(&toks);
        }
        first = false;
        if out.len() < max_out {
            out.extend_from_slice(sep);
        }
    }
    out.truncate(max_out);
    (!out.is_empty()).then_some(out)
}

/// Tokenizer-free delimited `Δy`/`Δ²y` and base-10 carry proposer.
pub fn propose_raw(
    h: &[u32],
    e: &[u32],
    min_len: usize,
    budget: impl FnOnce() -> usize,
) -> Option<Vec<u32>> {
    let (nt, n) = (h.len() + e.len(), (h.len() + e.len()).min(NUM_SCAN));
    if n < min_len.max(6) {
        return None;
    }
    let mut win = [0u32; NUM_SCAN];
    for (i, slot) in win[..n].iter_mut().enumerate() {
        *slot = tok_at(h, e, nt - n + i);
    }
    let buf = &win[..n];
    for tail_len in 0..=MAX_DIGITS.min(n - 1) {
        let (sep_end, tail) = (n - tail_len, &buf[n - tail_len..n]);
        for sep_len in 1..=RAW_MAX_DELIM {
            if sep_end < sep_len + 3 {
                continue;
            }
            let sep = &buf[sep_end - sep_len..sep_end];
            let (mut recs, mut count, mut cur) = ([&[][..]; MAX_RECS], 0usize, sep_end - sep_len);
            while count < MAX_RECS && cur > 0 {
                let lo = cur.saturating_sub(MAX_DIGITS);
                let prev = (lo..cur)
                    .rev()
                    .find(|&p| p >= sep_len && buf[p - sep_len..p] == *sep);
                let Some(start) = prev else {
                    if count >= 2 && cur >= recs[count - 1].len() {
                        let w = recs[count - 1].len();
                        recs[count] = &buf[cur - w..cur];
                        count += 1;
                    }
                    break;
                };
                recs[count] = &buf[start..cur];
                count += 1;
                cur = start - sep_len;
            }
            if count < 3 {
                continue;
            }
            let recs = &mut recs[..count];
            recs.reverse();
            if recs.iter().map(|r| r.len() + sep_len).sum::<usize>() < min_len.max(6) {
                continue;
            }
            if let Some(z) = pin_zero(recs)
                && let Some(vals) = recs
                    .iter()
                    .map(|r| decode_base10(r, z))
                    .collect::<Option<Vec<_>>>()
                && let Some(poly) = fit_poly(&vals)
            {
                let pad = (recs.iter().all(|r| r.len() == recs[0].len())
                    && recs.iter().any(|r| r.len() > 1 && r[0] == z))
                .then_some(recs[0].len());
                return emit_num(poly, (sep, tail), (z, pad), budget);
            }
        }
    }
    None
}
