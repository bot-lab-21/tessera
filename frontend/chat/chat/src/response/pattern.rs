//! The literal text inside closer and tag regexes.

use super::closer::{Closer, StreamRule};

/// Literal tag boundaries extracted from a `tags` body regex.
#[derive(Clone, Debug)]
pub(super) struct TagDelims {
    pub key_open: String,
    pub key_close: String,
    pub val_open: String,
    pub val_close: Vec<Closer>,
    pub trim_lead_nl: bool,
    pub trim_trail_nl: bool,
    pub key_nonempty: bool,
    pub key_forbid_nl: bool,
    pub has_type: bool,
    pub key_forbid: Option<char>,
    pub type_forbid: Option<char>,
    pub trim_key_lead: bool,
    pub trim_key_trail: bool,
}

impl TagDelims {
    /// Extracts literal delimiters from an allowlisted `key`/`value` regex.
    pub(super) fn from_pattern(pattern: &str) -> Option<Self> {
        let (rest, dotall) = strip_dotall_flag(pattern);
        let key_at = rest.find("(?P<key>")?;
        let (raw_ko, trim_key_lead) = match rest[..key_at].strip_suffix("\\s*") {
            Some(s) => (s, true),
            None => (&rest[..key_at], false),
        };
        let key_open = unescape_lit(raw_ko)?;
        let key_end = matching_paren(rest, key_at)?;
        let key_body = &rest[key_at + 8..key_end];
        let after_key = &rest[key_end + 1..];
        let val_at = after_key.find("(?P<value>")?;
        let (mid, trim_key_trail) = match after_key[..val_at].strip_prefix("\\s*") {
            Some(s) => (s, true),
            None => (&after_key[..val_at], false),
        };
        let val_end = matching_paren(after_key, val_at)?;
        is_lazy_any(&after_key[val_at + 10..val_end], dotall).then_some(())?;
        let (key_close, val_open, trim_lead_nl, has_type, type_forbid) = if let Some(type_at) =
            mid.find("(?P<type>")
        {
            let type_end = matching_paren(mid, type_at)?;
            let kc = unescape_lit(&mid[..type_at])?;
            let (vo, nl) = strip_opt_nl_end(&mid[type_end + 1..]);
            let vo = unescape_lit(vo)?;
            let (nonempty, tf) = allow_attr_body(&mid[type_at + 9..type_end], &vo)?;
            (!kc.is_empty() && !vo.is_empty() && nonempty).then_some(())?;
            (kc, vo, nl, true, Some(tf))
        } else if let Some((kc, vo)) = mid.split_once("\\s*") {
            let (vo, nl) = strip_opt_nl_end(vo);
            let val_open = unescape_lit(vo)?;
            (!val_open.is_empty() && !val_open.starts_with(char::is_whitespace)).then_some(())?;
            (unescape_lit(kc)?, val_open, nl, false, None)
        } else {
            let (kc, nl) = strip_opt_nl_end(mid);
            (unescape_lit(kc)?, String::new(), nl, false, None)
        };
        let (key_nonempty, key_forbid_nl, key_forbid) = if has_type {
            let (nonempty, kf) = allow_attr_body(key_body, &key_close)?;
            (nonempty, false, Some(kf))
        } else {
            let (nonempty, forbid_nl) = allow_key_body(key_body, &key_close, &val_open, dotall)?;
            (nonempty, forbid_nl, None)
        };
        let after_val = &after_key[val_end + 1..];
        if has_top_level_alt(after_val) {
            return None;
        }
        let (vc, trim_trail_nl) = strip_opt_nl_start(after_val);
        let val_close = parse_literal_closers(vc)?;
        let nl_closer = val_close.iter().any(|c| c.needle.starts_with('\n'));
        if key_open.is_empty()
            || key_close.is_empty()
            || val_close.is_empty()
            || ((trim_lead_nl || trim_trail_nl) && nl_closer)
        {
            return None;
        }
        Some(Self {
            key_open,
            key_close,
            val_open,
            val_close,
            trim_lead_nl,
            trim_trail_nl,
            key_nonempty,
            key_forbid_nl,
            has_type,
            key_forbid,
            type_forbid,
            trim_key_lead,
            trim_key_trail,
        })
    }

    pub(super) fn clean_key<'a>(&self, raw: &'a str) -> &'a str {
        let s = if self.trim_key_lead {
            raw.trim_start()
        } else {
            raw
        };
        if self.trim_key_trail { s.trim_end() } else { s }
    }

    pub(super) fn val_needles(&self) -> Vec<&str> {
        self.val_close.iter().map(|c| c.needle.as_str()).collect()
    }
}

/// Branch starts, branch literals, and whether a start can vary.
pub(super) fn branches(pat: &str) -> (Vec<String>, Vec<String>, bool) {
    let mut needles = Vec::new();
    let mut consuming = Vec::new();
    let mut unanchored = needs_left_context(pat);
    for branch in split_alt(strip_group(pat)) {
        let b = strip_group(branch);
        if let Some(inner) = strip_lookahead(b) {
            let p = literal_prefix(inner);
            if p.is_empty() {
                unanchored = true;
            } else {
                needles.push(p);
            }
        } else if b.starts_with("(?") {
            unanchored = true;
        } else {
            let p = literal_prefix(b);
            if p.is_empty() {
                unanchored = true;
            } else {
                needles.push(p);
            }
            if let Some(lit) = unescape_lit(b)
                && !lit.is_empty()
            {
                consuming.push(lit);
            }
        }
    }
    (needles, consuming, unanchored)
}

/// Parses an alternation of literal and `(?=literal)` closer branches.
pub(super) fn parse_literal_closers(pat: &str) -> Option<Vec<Closer>> {
    let mut out = Vec::new();
    for branch in split_alt(strip_group(pat)) {
        let b = strip_group(branch);
        if let Some(inner) = strip_lookahead(b) {
            let lit = unescape_lit(inner)?;
            if lit.is_empty() {
                return None;
            }
            out.push(Closer::peek(lit));
        } else {
            let lit = unescape_lit(b)?;
            if lit.is_empty() {
                return None;
            }
            out.push(Closer::consume(lit));
        }
    }
    (!out.is_empty()).then_some(out)
}

/// First literal alternative of a lookahead ending `pat`.
pub(super) fn trailing_lookahead_literal(pat: &str) -> Option<String> {
    let start = pat.rfind("(?=")?;
    let end = matching_paren(pat, start)?;
    if end + 1 != pat.len() {
        return None;
    }
    for alt in split_alt(strip_group(&pat[start + 3..end])) {
        if let Some(lit) = unescape_lit(strip_group(alt))
            && !lit.is_empty()
        {
            return Some(lit);
        }
    }
    None
}

/// Splits optional leading `\s*` and `(?:...)?` prefix from `pat`.
pub(super) fn split_opt_prefix(pat: &str) -> (Option<String>, String, bool) {
    if has_top_level_alt(pat) {
        return (None, String::new(), false);
    }
    let (lead_ws, rest) = match pat.strip_prefix("\\s*") {
        Some(r) => (true, r),
        None => (false, pat),
    };
    let prefix = literal_prefix(rest);
    if !prefix.is_empty() {
        return (None, prefix, lead_ws);
    }
    if rest.starts_with("(?:")
        && let Some(end) = matching_paren(rest, 0)
        && rest.as_bytes().get(end + 1) == Some(&b'?')
    {
        let opt = literal_prefix(&rest[3..end]);
        let req = literal_prefix(&rest[end + 2..]);
        return ((!opt.is_empty()).then_some(opt), req, lead_ws);
    }
    (None, String::new(), false)
}

/// Consuming opens and all needles for literal-branch opener alternations.
pub(super) fn opener_branches(pat: &str) -> (Vec<String>, Vec<String>) {
    let Some(list) = parse_literal_closers(pat) else {
        return (Vec::new(), Vec::new());
    };
    let opens = list
        .iter()
        .filter(|c| c.consume)
        .map(|c| c.needle.clone())
        .collect();
    let needles = list.into_iter().map(|c| c.needle).collect();
    (opens, needles)
}

fn strip_group(mut s: &str) -> &str {
    while s.starts_with("(?:") && matching_paren(s, 0) == Some(s.len() - 1) {
        s = &s[3..s.len() - 1];
    }
    s
}

fn strip_lookahead(s: &str) -> Option<&str> {
    if s.starts_with("(?=") && matching_paren(s, 0) == Some(s.len() - 1) {
        Some(&s[3..s.len() - 1])
    } else {
        None
    }
}

/// Whether `s` contains an ungrouped top-level `|` alternative.
pub(super) fn has_top_level_alt(s: &str) -> bool {
    split_alt(s).len() > 1
}

/// Splits `s` on top-level unescaped `|` outside groups and classes.
fn split_alt(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut depth = 0usize;
    let mut in_class = false;
    let mut chars = s.char_indices();
    while let Some((i, ch)) = chars.next() {
        match ch {
            '\\' => {
                let _ = chars.next();
            }
            '[' if !in_class => in_class = true,
            ']' if in_class => in_class = false,
            '(' if !in_class => depth += 1,
            ')' if !in_class => depth = depth.saturating_sub(1),
            '|' if depth == 0 && !in_class => {
                out.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(&s[start..]);
    out
}

/// Byte offset of the `)` matching `(` at `open_at`.
pub(super) fn matching_paren(s: &str, open_at: usize) -> Option<usize> {
    let mut depth = 0usize;
    let mut in_class = false;
    let mut chars = s[open_at..].char_indices();
    while let Some((rel, ch)) = chars.next() {
        match ch {
            '\\' => {
                let _ = chars.next();
            }
            '[' if !in_class => in_class = true,
            ']' if in_class => in_class = false,
            '(' if !in_class => depth += 1,
            ')' if !in_class => {
                depth -= 1;
                if depth == 0 {
                    return Some(open_at + rel);
                }
            }
            _ => {}
        }
    }
    None
}

/// Unescapes a regex fragment containing only literal characters.
pub(super) fn unescape_lit(s: &str) -> Option<String> {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            let next = chars.next()?;
            match next {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                other if other.is_ascii_punctuation() => out.push(other),
                _ => return None,
            }
            continue;
        }
        if matches!(
            c,
            '(' | ')' | '[' | ']' | '{' | '}' | '.' | '*' | '+' | '?' | '|' | '^' | '$'
        ) {
            return None;
        }
        out.push(c);
    }
    Some(out)
}

/// Extracts the leading literal text from a regex pattern.
pub(super) fn literal_prefix(pattern: &str) -> String {
    let mut out = String::new();
    let mut chars = pattern.chars().peekable();
    while let Some(c) = chars.next() {
        let ch = if c == '\\' {
            let Some(&next) = chars.peek() else { break };
            if matches!(
                next,
                'w' | 'W' | 'd' | 'D' | 's' | 'S' | 'b' | 'B' | 'A' | 'z' | 'Z'
            ) {
                break;
            }
            let escaped = match next {
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                other if other.is_ascii_punctuation() => other,
                _ => break,
            };
            chars.next();
            escaped
        } else {
            if matches!(
                c,
                '(' | ')' | '[' | ']' | '{' | '}' | '.' | '*' | '+' | '?' | '|' | '^' | '$'
            ) {
                break;
            }
            c
        };
        if matches!(chars.peek(), Some('?' | '*' | '{')) {
            break;
        }
        out.push(ch);
    }
    out
}

/// Whether `pat` can inspect text before the match start.
fn needs_left_context(pat: &str) -> bool {
    let bytes = pat.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => {
                if i + 1 >= bytes.len()
                    || matches!(
                        bytes[i + 1],
                        b'A' | b'b' | b'B' | b'G' | b'K' | b'k' | b'1'..=b'9'
                    )
                {
                    return true;
                }
                i += 2;
                continue;
            }
            b'[' => {
                let Some(next) = skip_class(bytes, i) else {
                    return true;
                };
                i = next;
                continue;
            }
            b'^' => return true,
            b'(' if i + 1 < bytes.len() && bytes[i + 1] == b'?' => {
                let Some(end) = matching_paren(pat, i) else {
                    return true;
                };
                if i + 3 < bytes.len()
                    && bytes[i + 2] == b'<'
                    && matches!(bytes[i + 3], b'=' | b'!')
                {
                    return true;
                }
                if i + 2 < bytes.len() && matches!(bytes[i + 2], b':' | b'=' | b'!') {
                    i += 3;
                    continue;
                }
                let head = &pat[i + 2..end];
                let flags = head.split_once(':').map_or(head, |(f, _)| f);
                if flags.contains('x') {
                    return true;
                }
                i += 2;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    false
}

/// Determines when a regex closer match settles mid-stream.
pub(super) fn stream_rule(pat: &str) -> StreamRule {
    if let Some(guards) = parse_neg_guards(pat) {
        return StreamRule::NotPrefixes(guards);
    }
    let bytes = pat.as_bytes();
    let mut i = 0;
    let mut max_la = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => {
                if i + 1 >= bytes.len() {
                    return StreamRule::DeferEof;
                }
                match bytes[i + 1] {
                    b'z' | b'Z' | b'1'..=b'9' | b'k' | b'K' | b'G' => {
                        return StreamRule::DeferEof;
                    }
                    b'b' | b'B' => max_la = max_la.max(1),
                    _ => {}
                }
                i += 2;
                continue;
            }
            b'[' => {
                let Some(next) = skip_class(bytes, i) else {
                    return StreamRule::DeferEof;
                };
                i = next;
                continue;
            }
            b'$' | b'|' | b'*' | b'+' | b'?' => return StreamRule::DeferEof,
            b'{' => {
                let Some(next) = parse_fixed_quant(pat, i) else {
                    return StreamRule::DeferEof;
                };
                i = next;
                continue;
            }
            b'(' if i + 1 < bytes.len() && bytes[i + 1] == b'?' => {
                let Some(end) = matching_paren(pat, i) else {
                    return StreamRule::DeferEof;
                };
                if i + 3 < bytes.len()
                    && bytes[i + 2] == b'<'
                    && matches!(bytes[i + 3], b'=' | b'!')
                {
                    if has_forward_assert(&pat[i + 4..end]) {
                        return StreamRule::DeferEof;
                    }
                    i = end + 1;
                    continue;
                }
                if i + 2 < bytes.len() && matches!(bytes[i + 2], b'=' | b'!') {
                    let Some(width) = max_match_chars(&pat[i + 3..end]) else {
                        return StreamRule::DeferEof;
                    };
                    max_la = max_la.max(width);
                    i = end + 1;
                    continue;
                }
                let head = &pat[i + 2..end];
                if let Some((flags, _)) = head.split_once(':') {
                    if flags.contains('x')
                        || !flags.bytes().all(|b| b.is_ascii_alphabetic() || b == b'-')
                    {
                        return StreamRule::DeferEof;
                    }
                    i += 3 + flags.len();
                    continue;
                }
                if head.contains('x') || !head.bytes().all(|b| b.is_ascii_alphabetic() || b == b'-')
                {
                    return StreamRule::DeferEof;
                }
                i = end + 1;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    match max_la {
        0 => StreamRule::AfterEnd,
        n => StreamRule::TrailingChars(n),
    }
}

/// Extracts literal guards from a fixed body plus trailing `(?!...)`.
fn parse_neg_guards(pat: &str) -> Option<Vec<String>> {
    let branches = split_alt(strip_group(pat));
    if branches.len() != 1 {
        return None;
    }
    let b = strip_group(branches[0]);
    let bytes = b.as_bytes();
    let mut i = 0;
    let mut depth = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => {
                i += 2;
                continue;
            }
            b'[' => {
                i = skip_class(bytes, i)?;
                continue;
            }
            b'(' if depth == 0
                && i + 2 < bytes.len()
                && bytes[i + 1] == b'?'
                && bytes[i + 2] == b'!' =>
            {
                let end = matching_paren(b, i)?;
                if end + 1 == b.len() {
                    if !is_fixed_consuming(&b[..i]) {
                        return None;
                    }
                    let mut guards = Vec::new();
                    for alt in split_alt(strip_group(&b[i + 3..end])) {
                        let lit = unescape_lit(strip_group(alt))?;
                        if lit.is_empty() {
                            return None;
                        }
                        guards.push(lit);
                    }
                    return (!guards.is_empty()).then_some(guards);
                }
                return None;
            }
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            _ => {}
        }
        i += 1;
    }
    None
}

/// Whether `body` consumes a fixed length without context assertions.
fn is_fixed_consuming(body: &str) -> bool {
    if body.is_empty() {
        return false;
    }
    let bytes = body.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => {
                if i + 1 >= bytes.len()
                    || matches!(
                        bytes[i + 1],
                        b'b' | b'B' | b'z' | b'Z' | b'A' | b'G' | b'K' | b'k' | b'1'..=b'9'
                    )
                {
                    return false;
                }
                i += 2;
                continue;
            }
            b'[' => {
                let Some(next) = skip_class(bytes, i) else {
                    return false;
                };
                i = next;
                continue;
            }
            b'^' | b'$' | b'|' | b'*' | b'+' | b'?' => return false,
            b'{' => {
                let Some(next) = parse_fixed_quant(body, i) else {
                    return false;
                };
                i = next;
                continue;
            }
            b'(' if i + 1 < bytes.len() && bytes[i + 1] == b'?' => {
                if !(i + 2 < bytes.len() && bytes[i + 2] == b':') {
                    return false;
                }
                i += 3;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    true
}

/// Parses an exact `{n}` or `{n,n}` quantifier.
fn parse_fixed_quant(s: &str, start: usize) -> Option<usize> {
    let close = s[start + 1..].find('}')?;
    let body = &s[start + 1..start + 1 + close];
    match body.split_once(',') {
        Some((lo, hi)) => {
            let a = lo.parse::<usize>().ok()?;
            let b = hi.parse::<usize>().ok()?;
            if a != b {
                return None;
            }
        }
        None => {
            body.parse::<usize>().ok()?;
        }
    }
    Some(start + 2 + close)
}

fn has_forward_assert(pat: &str) -> bool {
    let bytes = pat.as_bytes();
    let mut i = 0;
    let mut in_class = false;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => {
                if !in_class
                    && i + 1 < bytes.len()
                    && matches!(bytes[i + 1], b'z' | b'Z' | b'b' | b'B')
                {
                    return true;
                }
                i += 2;
                continue;
            }
            b'[' if !in_class => in_class = true,
            b']' if in_class => in_class = false,
            b'$' if !in_class => return true,
            b'(' if !in_class
                && i + 2 < bytes.len()
                && bytes[i + 1] == b'?'
                && matches!(bytes[i + 2], b'=' | b'!') =>
            {
                return true;
            }
            _ => {}
        }
        i += 1;
    }
    false
}

/// Max chars matched by `pat`, or `None` if unbounded.
fn max_match_chars(pat: &str) -> Option<usize> {
    let mut best = 0usize;
    for branch in split_alt(pat) {
        best = best.max(branch_max_chars(branch)?);
    }
    Some(best)
}

fn branch_max_chars(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut total = 0usize;
    let mut last: Option<usize> = None;
    while i < bytes.len() {
        match bytes[i] {
            b'*' | b'+' => return None,
            b'?' => {
                last?;
                i += 1;
                if i < bytes.len() && bytes[i] == b'?' {
                    i += 1;
                }
                continue;
            }
            b'{' => {
                let (mult, next) = parse_quant_max(s, i)?;
                last = Some(last?.checked_mul(mult)?);
                i = next;
                if i < bytes.len() && bytes[i] == b'?' {
                    i += 1;
                }
                continue;
            }
            _ => {}
        }
        if let Some(prev) = last.take() {
            total = total.checked_add(prev)?;
        }
        match bytes[i] {
            b'$' => return None,
            b'^' => i += 1,
            b'\\' => {
                let (w, next) = escape_width(s, i)?;
                last = Some(w);
                i = next;
            }
            b'[' => {
                let next = skip_class(bytes, i)?;
                last = Some(1);
                i = next;
            }
            b'(' => {
                let end = matching_paren(s, i)?;
                let inner = &s[i + 1..end];
                let w = group_max_chars(inner)?;
                last = Some(w);
                i = end + 1;
            }
            _ => {
                let ch = s[i..].chars().next()?;
                last = Some(1);
                i += ch.len_utf8();
            }
        }
    }
    if let Some(prev) = last {
        total = total.checked_add(prev)?;
    }
    Some(total)
}

fn group_max_chars(inner: &str) -> Option<usize> {
    let Some(rest) = inner.strip_prefix('?') else {
        return max_match_chars(inner);
    };
    if let Some(body) = rest.strip_prefix(':') {
        return max_match_chars(body);
    }
    if let Some(body) = rest.strip_prefix('=').or_else(|| rest.strip_prefix('!')) {
        return max_match_chars(body);
    }
    if let Some(body) = rest.strip_prefix("<=").or_else(|| rest.strip_prefix("<!")) {
        return (!has_forward_assert(body)).then_some(0);
    }
    if let Some(after) = rest.strip_prefix("P<").or_else(|| rest.strip_prefix('<')) {
        let close = after.find('>')?;
        return max_match_chars(&after[close + 1..]);
    }
    let (flags, body) = match rest.split_once(':') {
        Some((f, b)) => (f, Some(b)),
        None => (rest, None),
    };
    if flags.contains('x') || !flags.bytes().all(|b| b.is_ascii_alphabetic() || b == b'-') {
        return None;
    }
    match body {
        Some(b) => max_match_chars(b),
        None => Some(0),
    }
}

fn escape_width(s: &str, at: usize) -> Option<(usize, usize)> {
    let bytes = s.as_bytes();
    let next = *bytes.get(at + 1)?;
    match next {
        b'z' | b'Z' | b'1'..=b'9' => None,
        b'A' => Some((0, at + 2)),
        b'b' | b'B' => Some((1, at + 2)),
        b'p' | b'P' => {
            if bytes.get(at + 2) == Some(&b'{') {
                let close = s[at + 3..].find('}')?;
                Some((1, at + 4 + close))
            } else {
                Some((1, at + 3))
            }
        }
        b'x' => {
            if bytes.get(at + 2) == Some(&b'{') {
                let close = s[at + 3..].find('}')?;
                Some((1, at + 4 + close))
            } else {
                (at + 4 <= bytes.len()).then_some((1, at + 4))
            }
        }
        b'u' => {
            if bytes.get(at + 2) == Some(&b'{') {
                let close = s[at + 3..].find('}')?;
                Some((1, at + 4 + close))
            } else {
                (at + 6 <= bytes.len()).then_some((1, at + 6))
            }
        }
        _ => {
            let ch = s[at + 1..].chars().next()?;
            Some((1, at + 1 + ch.len_utf8()))
        }
    }
}

fn skip_class(bytes: &[u8], start: usize) -> Option<usize> {
    let mut i = start + 1;
    if i < bytes.len() && bytes[i] == b'^' {
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b']' {
        i += 1;
    }
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i += 2,
            b']' => return Some(i + 1),
            _ => i += 1,
        }
    }
    None
}

fn parse_quant_max(s: &str, start: usize) -> Option<(usize, usize)> {
    let close = s[start + 1..].find('}')?;
    let body = &s[start + 1..start + 1 + close];
    let max = match body.split_once(',') {
        Some((_, "")) => return None,
        Some((_, hi)) => hi.parse::<usize>().ok()?,
        None => body.parse::<usize>().ok()?,
    };
    Some((max, start + 2 + close))
}

fn is_lazy_any(body: &str, dotall: bool) -> bool {
    body == r"[\s\S]*?" || (dotall && body == ".*?")
}

fn allow_attr_body(body: &str, close: &str) -> Option<(bool, char)> {
    let rest = body.strip_prefix("[^")?;
    let (inner, nonempty) = match rest.strip_suffix("]+?").or(rest.strip_suffix("]+")) {
        Some(s) => (s, true),
        None => (rest.strip_suffix("]*?").or(rest.strip_suffix("]*"))?, false),
    };
    let ch = close.chars().next()?;
    if matches!(ch, '\\' | '[' | ']' | '-' | '^' | '\n') {
        return None;
    }
    (inner.len() == ch.len_utf8() && inner.starts_with(ch)).then_some((nonempty, ch))
}

fn allow_key_body(
    body: &str,
    key_close: &str,
    val_open: &str,
    dotall: bool,
) -> Option<(bool, bool)> {
    if is_lazy_any(body, dotall) {
        return Some((false, false));
    }
    if !val_open.is_empty() {
        return None;
    }
    let rest = body.strip_prefix("[^")?;
    let (inner, nonempty) = match rest.strip_suffix("]+?").or(rest.strip_suffix("]+")) {
        Some(s) => (s, true),
        None => (rest.strip_suffix("]*?").or(rest.strip_suffix("]*"))?, false),
    };
    let ch = key_close.chars().next()?;
    if key_close.len() != ch.len_utf8() || matches!(ch, '\\' | '[' | ']' | '-' | '^' | '\n') {
        return None;
    }
    if inner == key_close {
        Some((nonempty, false))
    } else if inner == format!("{ch}\\n") || inner == format!("\\n{ch}") {
        Some((nonempty, true))
    } else {
        None
    }
}

fn strip_dotall_flag(mut s: &str) -> (&str, bool) {
    let mut dotall = false;
    while let Some(rest) = s.strip_prefix("(?s)") {
        s = rest;
        dotall = true;
    }
    (s, dotall)
}

fn strip_opt_nl_end(s: &str) -> (&str, bool) {
    s.strip_suffix("\\n?").map_or((s, false), |r| (r, true))
}

fn strip_opt_nl_start(s: &str) -> (&str, bool) {
    s.strip_prefix("\\n?").map_or((s, false), |r| (r, true))
}
