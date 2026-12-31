//! Zero-GPU delimited arithmetic and quadratic progression proposer.

use std::collections::HashMap;

/// Maximum pure-digit vocabulary entries accepted on wire or host.
const MAX_DIGIT_TOKENS: usize = 4096;
/// Maximum ASCII digits in a single vocabulary token.
const MAX_DIGIT_LEN: usize = 8;
/// Trailing token window inspected per bypass step.
const WINDOW: usize = 48;
/// Maximum decoded ASCII digit bytes across the inspected window.
const MAX_WIN_BYTES: usize = 128;
/// Maximum decimal digits in one parsed integer term.
const MAX_NUM_DIGITS: usize = 12;
/// Maximum tokens allowed in a repeating delimiter sequence.
const MAX_DELIM_TOKS: usize = 8;
/// Maximum numeric spans extracted from the trailing window.
const MAX_SPANS: usize = 24;
/// Upper bound on generated progression values.
const MAX_VALUE: i64 = 999_999_999_999;

/// Stack-stored ASCII digit slice for zero-allocation vocabulary lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SmallDigits {
    buf: [u8; MAX_DIGIT_LEN],
    len: u8,
}

impl SmallDigits {
    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.is_empty() || bytes.len() > MAX_DIGIT_LEN || !bytes.iter().all(u8::is_ascii_digit)
        {
            return None;
        }
        let mut buf = [0u8; MAX_DIGIT_LEN];
        buf[..bytes.len()].copy_from_slice(bytes);
        Some(Self {
            buf,
            len: bytes.len() as u8,
        })
    }

    fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len as usize]
    }
}

/// Read-only pure-digit vocabulary table built once from tokenizer metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgVocab {
    id_to_digits: HashMap<u32, SmallDigits>,
    digits_to_id: HashMap<SmallDigits, u32>,
    single: [Option<u32>; 10],
    max_tok_len: usize,
}

impl ProgVocab {
    /// Builds a read-only digit table from `(token_id, ascii_digits)` pairs.
    pub fn from_digits(digits: &HashMap<u32, String>) -> Option<Self> {
        if digits.is_empty() {
            return None;
        }
        let cap = digits.len().min(MAX_DIGIT_TOKENS);
        let mut id_to_digits = HashMap::with_capacity(cap);
        let mut digits_to_id = HashMap::with_capacity(cap);
        let mut single = [None; 10];
        let mut max_tok_len = 0usize;
        let mut pairs: Vec<(u32, &str)> = digits.iter().map(|(&id, s)| (id, s.as_str())).collect();
        pairs.sort_unstable_by_key(|&(id, _)| id);
        for (id, text) in pairs.into_iter().take(MAX_DIGIT_TOKENS) {
            let Some(sd) = SmallDigits::from_bytes(text.as_bytes()) else {
                continue;
            };
            max_tok_len = max_tok_len.max(sd.len as usize);
            if sd.len == 1 {
                let d = (sd.buf[0] - b'0') as usize;
                single[d].get_or_insert(id);
            }
            id_to_digits.insert(id, sd);
            digits_to_id.entry(sd).or_insert(id);
        }
        if id_to_digits.is_empty() {
            return None;
        }
        Some(Self {
            id_to_digits,
            digits_to_id,
            single,
            max_tok_len,
        })
    }

    /// Number of pure-digit tokens indexed.
    pub fn len(&self) -> usize {
        self.id_to_digits.len()
    }

    /// Whether no pure-digit tokens are indexed.
    pub fn is_empty(&self) -> bool {
        self.id_to_digits.is_empty()
    }

    fn encode_greedy(&self, ascii: &[u8], out: &mut Vec<u32>) -> bool {
        let mut pos = 0usize;
        while pos < ascii.len() {
            let max_l = self.max_tok_len.min(ascii.len() - pos);
            let mut matched = None;
            for l in (1..=max_l).rev() {
                if let Some(key) = SmallDigits::from_bytes(&ascii[pos..pos + l])
                    && let Some(&id) = self.digits_to_id.get(&key)
                {
                    matched = Some((id, l));
                    break;
                }
            }
            let Some((id, l)) = matched else {
                return false;
            };
            out.push(id);
            pos += l;
        }
        true
    }

    fn encode_single(&self, ascii: &[u8], out: &mut Vec<u32>) -> bool {
        for &b in ascii {
            if !b.is_ascii_digit() {
                return false;
            }
            let Some(id) = self.single[(b - b'0') as usize] else {
                return false;
            };
            out.push(id);
        }
        true
    }

    fn encode(&self, ascii: &[u8], greedy: bool, out: &mut Vec<u32>) -> bool {
        if greedy {
            self.encode_greedy(ascii, out)
        } else {
            self.encode_single(ascii, out)
        }
    }

    fn matches_observed(&self, win: &[u32], spans: &[NumSpan], pad_w: usize, greedy: bool) -> bool {
        let mut buf = [0u8; MAX_NUM_DIGITS];
        let mut toks = Vec::with_capacity(MAX_NUM_DIGITS);
        for s in spans {
            let Some(ascii) = format_int(s.value, pad_w, &mut buf) else {
                return false;
            };
            toks.clear();
            if !self.encode(ascii, greedy, &mut toks) || toks != win[s.tok_start..s.tok_end] {
                return false;
            }
        }
        true
    }
}

#[derive(Clone, Copy, Debug)]
struct NumSpan {
    tok_start: usize,
    tok_end: usize,
    value: i64,
    width: u8,
    leading_zero: bool,
}

#[derive(Clone, Copy, Debug)]
enum Rule {
    Arith { cur: i64, diff: i64 },
    Quad { cur: i64, d1: i64, d2: i64 },
}

impl Rule {
    fn next_val(&mut self) -> Option<i64> {
        match self {
            Self::Arith { cur, diff } => {
                let next = cur.checked_add(*diff)?;
                if !(0..=MAX_VALUE).contains(&next) {
                    return None;
                }
                *cur = next;
                Some(next)
            }
            Self::Quad { cur, d1, d2 } => {
                let next_d1 = d1.checked_add(*d2)?;
                let next = cur.checked_add(next_d1)?;
                if !(0..=MAX_VALUE).contains(&next) {
                    return None;
                }
                *d1 = next_d1;
                *cur = next;
                Some(next)
            }
        }
    }

    fn peek_next(&self) -> Option<i64> {
        let mut copy = *self;
        copy.next_val()
    }
}

fn format_int(val: i64, pad_w: usize, buf: &mut [u8; MAX_NUM_DIGITS]) -> Option<&[u8]> {
    if !(0..=MAX_VALUE).contains(&val) {
        return None;
    }
    let mut rev = [0u8; MAX_NUM_DIGITS];
    let mut n = 0usize;
    let mut x = val;
    loop {
        rev[n] = b'0' + (x % 10) as u8;
        n += 1;
        x /= 10;
        if x == 0 {
            break;
        }
    }
    let width = if pad_w > 0 {
        if n > pad_w || pad_w > MAX_NUM_DIGITS {
            return None;
        }
        pad_w
    } else {
        n
    };
    let zeros = width - n;
    buf[..zeros].fill(b'0');
    for i in 0..n {
        buf[zeros + i] = rev[n - 1 - i];
    }
    Some(&buf[..width])
}

fn copy_tail_window(history: &[u32], tail: &[u32], dst: &mut [u32; WINDOW]) -> usize {
    let total = history.len() + tail.len();
    let len = total.min(WINDOW);
    let start = total - len;
    for (i, slot) in dst.iter_mut().enumerate().take(len) {
        let idx = start + i;
        *slot = if idx < history.len() {
            history[idx]
        } else {
            tail[idx - history.len()]
        };
    }
    len
}

fn parse_spans(win: &[u32], vocab: &ProgVocab) -> Option<([NumSpan; MAX_SPANS], usize)> {
    let mut spans = [NumSpan {
        tok_start: 0,
        tok_end: 0,
        value: 0,
        width: 0,
        leading_zero: false,
    }; MAX_SPANS];
    let (mut n_spans, mut total_bytes, mut i) = (0usize, 0usize, 0usize);
    while i < win.len() {
        if !vocab.id_to_digits.contains_key(&win[i]) {
            i += 1;
            continue;
        }
        let tok_start = i;
        let mut val = 0i64;
        let mut width = 0usize;
        let mut first_zero = false;
        while i < win.len()
            && let Some(sd) = vocab.id_to_digits.get(&win[i])
        {
            for &b in sd.as_bytes() {
                if width == 0 && b == b'0' {
                    first_zero = true;
                }
                width += 1;
                total_bytes += 1;
                if width > MAX_NUM_DIGITS || total_bytes > MAX_WIN_BYTES {
                    return None;
                }
                val = val * 10 + i64::from(b - b'0');
            }
            i += 1;
        }
        if n_spans < MAX_SPANS {
            spans[n_spans] = NumSpan {
                tok_start,
                tok_end: i,
                value: val,
                width: width as u8,
                leading_zero: first_zero && width > 1,
            };
            n_spans += 1;
        } else {
            spans.copy_within(1.., 0);
            spans[MAX_SPANS - 1] = NumSpan {
                tok_start,
                tok_end: i,
                value: val,
                width: width as u8,
                leading_zero: first_zero && width > 1,
            };
        }
    }
    (n_spans >= 3).then_some((spans, n_spans))
}

fn detect_rule(run: &[NumSpan]) -> Option<(usize, Rule)> {
    let m = run.len();
    if m < 3 {
        return None;
    }
    let (a0, a1, a2) = (run[m - 3].value, run[m - 2].value, run[m - 1].value);
    let (d0, d1) = (a1.checked_sub(a0)?, a2.checked_sub(a1)?);
    if d0 == d1 && d0 != 0 {
        let mut start = m - 3;
        while start > 0 && run[start].value.checked_sub(run[start - 1].value) == Some(d0) {
            start -= 1;
        }
        return Some((start, Rule::Arith { cur: a2, diff: d0 }));
    }
    if m >= 4 {
        let g0 = run[m - 3].value.checked_sub(run[m - 4].value)?;
        let (dd0, dd1) = (d0.checked_sub(g0)?, d1.checked_sub(d0)?);
        if dd0 == dd1 && dd0 != 0 {
            let mut start = m - 4;
            while start > 0 {
                let Some(gp) = run[start].value.checked_sub(run[start - 1].value) else {
                    break;
                };
                let Some(gn) = run[start + 1].value.checked_sub(run[start].value) else {
                    break;
                };
                if gn.checked_sub(gp) != Some(dd0) {
                    break;
                }
                start -= 1;
            }
            return Some((
                start,
                Rule::Quad {
                    cur: a2,
                    d1,
                    d2: dd0,
                },
            ));
        }
    }
    None
}

/// Proposes zero-GPU progression tokens when the tail matches a series.
pub(super) fn propose(
    history: &[u32],
    tail: &[u32],
    vocab: &ProgVocab,
    budget: impl FnOnce() -> usize,
) -> Option<Vec<u32>> {
    if history.len() + tail.len() < 5 || vocab.is_empty() {
        return None;
    }
    let mut win_buf = [0u32; WINDOW];
    let win_len = copy_tail_window(history, tail, &mut win_buf);
    let win = &win_buf[..win_len];
    let (spans_buf, n_spans) = parse_spans(win, vocab)?;
    let spans = &spans_buf[..n_spans];
    let last = n_spans - 1;
    let delim = &win[spans[last - 1].tok_end..spans[last].tok_start];
    if delim.is_empty() || delim.len() > MAX_DELIM_TOKS {
        return None;
    }
    let trail = &win[spans[last].tok_end..];
    if trail.len() > delim.len() || trail != &delim[..trail.len()] {
        return None;
    }
    let mut run_start = last - 1;
    while run_start > 0 && &win[spans[run_start - 1].tok_end..spans[run_start].tok_start] == delim {
        run_start -= 1;
    }
    let run = &spans[run_start..=last];
    let (match_off, mut rule) = detect_rule(run)?;
    let matched = &run[match_off..];
    let any_zero_pad = matched.iter().any(|s| s.leading_zero);
    let pad_w = if any_zero_pad {
        let w = matched[0].width;
        if matched.iter().any(|s| s.width != w) {
            return None;
        }
        w as usize
    } else {
        0
    };
    let greedy = if vocab.matches_observed(win, matched, pad_w, true) {
        true
    } else if vocab.matches_observed(win, matched, pad_w, false) {
        false
    } else {
        return None;
    };
    let next0 = rule.peek_next()?;
    let mut tmp = [0u8; MAX_NUM_DIGITS];
    format_int(next0, pad_w, &mut tmp)?;
    let k = budget();
    if k == 0 {
        return None;
    }
    let mut out = Vec::with_capacity(k);
    for &t in &delim[trail.len()..] {
        if out.len() >= k {
            break;
        }
        out.push(t);
    }
    let mut num_toks = Vec::with_capacity(MAX_NUM_DIGITS);
    while out.len() < k {
        let Some(val) = rule.next_val() else {
            break;
        };
        let Some(ascii) = format_int(val, pad_w, &mut tmp) else {
            break;
        };
        num_toks.clear();
        if !vocab.encode(ascii, greedy, &mut num_toks) || num_toks.is_empty() {
            break;
        }
        if num_toks.len() > k - out.len() {
            break;
        }
        out.extend_from_slice(&num_toks);
        if out.len() < k
            && rule
                .peek_next()
                .and_then(|v| format_int(v, pad_w, &mut tmp))
                .is_some()
        {
            let dtake = delim.len().min(k - out.len());
            out.extend_from_slice(&delim[..dtake]);
        }
    }
    (!out.is_empty()).then_some(out)
}
