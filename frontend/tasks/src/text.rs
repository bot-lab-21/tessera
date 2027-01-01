//! Token ids to text, a piece at a time.

/// Sliding decoded text window for O(1) incremental token pushes.
#[derive(Default)]
pub(crate) struct Spool {
    buf: Vec<u32>,
    /// Tokens in `buf` before the unresolved tail.
    anchor: usize,
    /// Prefix of `decode(&self.buf)` already returned.
    sent: String,
}

/// The most pending bytes of one UTF-8 character.
const PENDING: usize = 3;

/// Bytes of the prefix `a` and `b` share.
fn shared(a: &str, b: &str) -> usize {
    let same = a.chars().zip(b.chars()).take_while(|(x, y)| x == y);
    same.map(|(c, _)| c.len_utf8()).sum()
}

fn fresh_tail(safe: &str, sent: &str) -> String {
    match safe.strip_prefix(sent) {
        Some(rest) => rest.to_string(),
        None => safe[shared(safe, sent)..].to_string(),
    }
}

impl Spool {
    /// A spool primed with the prompt's last whole text.
    pub fn after(prompt: &[u32], decode: impl Fn(&[u32]) -> String) -> Self {
        let whole = |text: &str| !text.is_empty() && !text.ends_with('\u{fffd}');
        let primed = |ids: &[u32], sent: String| Self {
            buf: ids.to_vec(),
            anchor: ids.len(),
            sent,
        };
        // A character spans at most `PENDING + 1` byte tokens.
        let mut tries = PENDING + 1;
        for start in (0..prompt.len()).rev() {
            // Skip tokens whose own text is empty, such as specials.
            let own = decode(&prompt[start..=start]);
            if own.is_empty() {
                continue;
            }
            if tries > 0 {
                tries -= 1;
                let text = decode(&prompt[start..]);
                if whole(&text) {
                    return primed(&prompt[start..], text);
                }
            }
            // Suffixes from here end in U+FFFD, so take the token.
            if whole(&own) {
                return primed(&prompt[start..=start], own);
            }
        }
        Self::default()
    }

    /// Adds `id`. Returns the text it completes, if any.
    pub fn push(&mut self, id: u32, decode: impl Fn(&[u32]) -> String) -> String {
        self.buf.push(id);
        let full = decode(&self.buf);
        let trailing = full.ends_with('\u{fffd}');
        let safe = match trailing {
            true => self.settled(&full),
            false => full.as_str(),
        };
        if safe.len() < self.sent.len() {
            return String::new();
        }
        let fresh = fresh_tail(safe, &self.sent);
        if fresh.is_empty() {
            self.compact_idle(id, &full, trailing, &decode);
            return fresh;
        }
        match trailing {
            false => self.compact_clean(full, &decode),
            true => self.compact_trailing(safe, &full[safe.len()..], &decode),
        }
        fresh
    }

    /// `full` less the placeholders its tail can still replace.
    fn settled<'a>(&self, full: &'a str) -> &'a str {
        let all = full.trim_end_matches('\u{fffd}');
        let same = shared(full, &self.sent);
        let unsent = (full.len() - same.max(all.len())) / '\u{fffd}'.len_utf8();
        // Byte fallback also replaces the finished bytes of its run.
        let taken = self.sent.len() - same;
        match unsent.saturating_sub(taken) <= PENDING {
            true => all,
            false => &full[..full.len() - '\u{fffd}'.len_utf8()],
        }
    }

    fn compact_idle(
        &mut self,
        id: u32,
        full: &str,
        trailing: bool,
        decode: &impl Fn(&[u32]) -> String,
    ) {
        if self.buf.len().saturating_sub(self.anchor) < 8 {
            return;
        }
        let keep = self.anchor.max(1);
        if !trailing && full == self.sent {
            if keep < self.buf.len() && decode(&self.buf[..keep]) == self.sent {
                self.buf.truncate(keep);
            }
            return;
        }
        let prev = self.buf.len() - 1;
        if trailing && prev > keep && decode(&[id]).is_empty() && decode(&self.buf[..prev]) == full
        {
            self.buf.pop();
        }
    }

    fn compact_clean(&mut self, full: String, decode: &impl Fn(&[u32]) -> String) {
        if self.anchor == 0 {
            self.anchor = self.buf.len();
            self.sent = full;
            return;
        }
        let tail = decode(&self.buf[self.anchor..]);
        if !tail.is_empty() && !tail.starts_with('\u{fffd}') && !tail.ends_with('\u{fffd}') {
            self.buf.drain(..self.anchor);
            self.anchor = self.buf.len();
            self.sent = tail;
            return;
        }
        if self.buf.len() >= 16 {
            let cut = self.buf.len() - 2;
            let cand = decode(&self.buf[cut..]);
            if !cand.is_empty() && !cand.starts_with('\u{fffd}') && !cand.ends_with('\u{fffd}') {
                self.buf.drain(..cut);
                self.anchor = self.buf.len();
                self.sent = cand;
                return;
            }
        }
        self.anchor = self.buf.len();
        self.sent = full;
    }

    fn compact_trailing(&mut self, safe: &str, held: &str, decode: &impl Fn(&[u32]) -> String) {
        self.sent = safe.to_string();
        if self.anchor == 0 {
            let lo = self.buf.len().saturating_sub(4).max(1);
            for cut in (lo..self.buf.len()).rev() {
                if decode(&self.buf[..cut]) == safe {
                    self.anchor = cut;
                    break;
                }
            }
        }
        if self.buf.len() < 4 {
            return;
        }
        let keep = self.anchor.clamp(1, 4);
        let last = self.buf.len() - 1;
        if keep >= last {
            return;
        }
        let head = decode(&self.buf[..keep]);
        let tail = decode(&self.buf[last..]);
        let mut cand = Vec::with_capacity(keep + 1);
        cand.extend_from_slice(&self.buf[..keep]);
        cand.push(self.buf[last]);
        let combined = decode(&cand);
        if combined.ends_with(held) && combined.strip_prefix(&head) == Some(tail.as_str()) {
            self.buf = cand;
            self.anchor = keep;
            self.sent = combined[..combined.len() - held.len()].to_string();
        }
    }
}

/// Text that stop strings can cut, held until they cannot.
pub(crate) struct Stops {
    stops: Vec<String>,
    text: String,
    /// Bytes of `text` handed out.
    sent: usize,
    /// Characters held back: the longest stop, less one.
    hold: usize,
    /// Held `(token, start, end)` spans in `text`.
    spans: Vec<(usize, usize, usize)>,
}

/// The byte index `n` characters before byte `end`.
fn back(text: &str, end: usize, n: usize) -> usize {
    match n {
        0 => end,
        _ => text[..end]
            .char_indices()
            .rev()
            .nth(n - 1)
            .map_or(0, |(i, _)| i),
    }
}

impl Stops {
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let longest = stops.iter().map(|s| s.chars().count()).max();
        Self {
            stops,
            text: String::new(),
            sent: 0,
            hold: longest.unwrap_or(1) - 1,
            spans: Vec::new(),
        }
    }

    /// Whether stop strings hold characters across token steps.
    pub fn is_buffering(&self) -> bool {
        self.hold > 0
    }

    /// Adds `piece`. Returns safe text, and the stop that cut.
    pub fn push(&mut self, piece: &str) -> (String, Option<String>) {
        let (parts, cut) = self.push_tagged(0, piece);
        let out = parts.into_iter().map(|(_, t)| t).collect();
        (out, cut)
    }

    /// Adds `piece` for `token`, returning safe `(token, text)` chunks.
    pub fn push_tagged(
        &mut self,
        token: usize,
        piece: &str,
    ) -> (Vec<(usize, String)>, Option<String>) {
        let before = self.text.len();
        self.text.push_str(piece);
        self.spans.push((token, before, self.text.len()));
        // Only a match that ends in `piece` is new.
        let from = back(&self.text, before, self.hold);
        let mut cut: Option<(usize, &String)> = None;
        for stop in &self.stops {
            if let Some(at) = self.text[from..].find(stop.as_str())
                && cut.is_none_or(|(c, _)| from + at < c)
            {
                cut = Some((from + at, stop));
            }
        }
        let end = match cut {
            Some((at, _)) => {
                self.text.truncate(at);
                at
            }
            None => back(&self.text, self.text.len(), self.hold).max(self.sent),
        };
        let mut out = Vec::new();
        let mut kept = 0;
        for i in 0..self.spans.len() {
            let (tok, s, e) = self.spans[i];
            if s == e {
                if s < end {
                    out.push((tok, String::new()));
                } else if cut.is_none() {
                    self.spans[kept] = (tok, s, e);
                    kept += 1;
                }
                continue;
            }
            let lo = s.max(self.sent);
            let hi = e.min(end);
            if lo < hi {
                out.push((tok, self.text[lo..hi].to_string()));
            }
            if cut.is_none() && e > end {
                self.spans[kept] = (tok, end.max(s), e);
                kept += 1;
            }
        }
        self.spans.truncate(kept);
        self.sent = end;
        (out, cut.map(|(_, stop)| stop.clone()))
    }

    /// The text still held, once the answer ends.
    pub fn rest(&mut self) -> String {
        self.rest_tagged().into_iter().map(|(_, t)| t).collect()
    }

    /// Held `(token, text)` chunks remaining when generation ends.
    pub fn rest_tagged(&mut self) -> Vec<(usize, String)> {
        let mut out = Vec::new();
        for (tok, s, e) in self.spans.drain(..) {
            if s == e {
                if s >= self.sent {
                    out.push((tok, String::new()));
                }
                continue;
            }
            let lo = s.max(self.sent);
            if lo < e {
                out.push((tok, self.text[lo..e].to_string()));
            }
        }
        self.sent = self.text.len();
        out
    }
}
