//! Compiled block openers: literal strings or regex patterns.

use super::closer::{find_literals_for, tail_hold};
use super::pattern::{
    literal_prefix, opener_branches, split_opt_prefix, trailing_lookahead_literal, unescape_lit,
};
use super::spec::Strings;
use fancy_regex::Regex;
use std::collections::BTreeMap;
use std::error::Error;

#[derive(Clone)]
pub(super) enum Opener {
    /// Any one of these strings.
    Literal(Vec<String>),
    Pattern {
        opt_prefix: Option<String>,
        prefix: String,
        lead_ws: bool,
        alt_opens: Vec<String>,
        alt_needles: Vec<String>,
        regex: Box<Regex>,
        /// `regex` or empty, so searches stop at byte zero.
        at_zero: Option<Box<Regex>>,
        /// Literal after `prefix` and optional whitespace.
        next_lit: Option<String>,
    },
}

impl Opener {
    pub(super) fn compile(
        open: Option<Strings>,
        pattern: Option<String>,
    ) -> Result<Option<Self>, Box<dyn Error + Send + Sync>> {
        if let Some(pat) = pattern {
            let (opt_prefix, prefix, lead_ws) = split_opt_prefix(&pat);
            let (alt_opens, alt_needles) = if prefix.is_empty() && opt_prefix.is_none() {
                opener_branches(&pat)
            } else {
                (Vec::new(), Vec::new())
            };
            let regex = Box::new(Regex::new(&pat)?);
            let at_zero = Regex::new(&format!("(?:{pat})|()")).ok().map(Box::new);
            let next_lit = ws_literal(&pat, &prefix);
            return Ok(Some(Opener::Pattern {
                opt_prefix,
                prefix,
                lead_ws,
                alt_opens,
                alt_needles,
                regex,
                at_zero,
                next_lit,
            }));
        }
        let mut opens = open.map(Strings::list).unwrap_or_default();
        opens.retain(|s| !s.is_empty());
        Ok((!opens.is_empty()).then_some(Opener::Literal(opens)))
    }

    pub(super) fn literal_opens(&self) -> &[String] {
        match self {
            Opener::Literal(opens)
            | Opener::Pattern {
                alt_opens: opens, ..
            } => opens,
        }
    }

    /// The literals, or the pattern's source.
    pub(super) fn source(&self) -> Vec<&str> {
        match self {
            Opener::Literal(opens) => opens.iter().map(String::as_str).collect(),
            Opener::Pattern { regex, .. } => vec![regex.as_str()],
        }
    }

    pub(super) fn triggers(&self) -> Vec<&str> {
        match self {
            Opener::Literal(opens) => opens.iter().map(String::as_str).collect(),
            Opener::Pattern { prefix, .. } if !prefix.is_empty() => vec![prefix.as_str()],
            Opener::Pattern { alt_opens, .. } => alt_opens.iter().map(String::as_str).collect(),
        }
    }

    pub(super) fn find_for(&self, text: &str, eof: bool) -> Option<(usize, usize)> {
        match self {
            Opener::Literal(opens) => find_literals_for(text, opens, eof),
            Opener::Pattern {
                opt_prefix: None,
                prefix,
                next_lit,
                ..
            } if !prefix.is_empty() => {
                // A hit that may still match waits for more text.
                for (at, hit) in self.hits(text) {
                    if next_lit.is_none() || self.strip(&text[at..]).is_some() {
                        return Some((at, 0));
                    }
                    if !eof && !self.dead(&text[hit..]) {
                        return None;
                    }
                }
                None
            }
            Opener::Pattern { regex, .. } => {
                regex.find(text).ok().flatten().map(|m| (m.start(), 0))
            }
        }
    }

    /// At eof, also a literal cut before trailing whitespace.
    pub(super) fn find_cut(&self, text: &str, eof: bool) -> Option<(usize, usize)> {
        let found = self.find_for(text, eof);
        let (Opener::Literal(opens), None, true) = (self, found, eof) else {
            return found;
        };
        let len = opens
            .iter()
            .map(|s| s.trim_end())
            .filter(|h| !h.is_empty() && text.ends_with(h))
            .map(str::len)
            .max()?;
        Some((text.len() - len, len))
    }

    /// Trailing bytes held to match this opener across chunks.
    pub(super) fn hold(&self, buf: &str) -> usize {
        match self {
            Opener::Literal(opens) => {
                let needles: Vec<&str> = opens.iter().map(String::as_str).collect();
                tail_hold(buf, &needles)
            }
            Opener::Pattern {
                opt_prefix,
                prefix,
                lead_ws,
                alt_needles,
                next_lit,
                ..
            } => {
                let mut needles: Vec<&str> = alt_needles.iter().map(String::as_str).collect();
                if !prefix.is_empty() {
                    needles.push(prefix.as_str());
                }
                if let Some(opt) = opt_prefix {
                    needles.push(opt.as_str());
                }
                let mut keep = tail_hold(buf, &needles);
                if next_lit.is_some()
                    && let Some((at, _)) = self.hits(buf).find(|&(_, hit)| !self.dead(&buf[hit..]))
                {
                    keep = keep.max(buf.len() - at);
                }
                if *lead_ws && !prefix.is_empty() {
                    keep = buf.len() - buf[..buf.len() - keep].trim_end().len();
                }
                if let Some(opt) = opt_prefix {
                    if let Some(at) = buf.rfind(opt.as_str()) {
                        keep = keep.max(buf.len() - at);
                    }
                    if !prefix.is_empty()
                        && let Some(at) = buf.rfind(prefix.as_str())
                    {
                        keep = keep.max(buf.len() - at);
                    }
                }
                keep
            }
        }
    }

    /// Earliest byte offset where a block closer can match.
    pub(super) fn min_close_offset(&self, text: &str) -> usize {
        let floor = text.chars().next().map_or(0, char::len_utf8);
        match self {
            Opener::Literal(opens) => opens
                .iter()
                .find(|s| text.starts_with(s.as_str()))
                .map_or(floor, String::len),
            Opener::Pattern {
                opt_prefix: None,
                prefix,
                lead_ws,
                ..
            } if !prefix.is_empty() => {
                let ws = if *lead_ws {
                    text.len() - text.trim_start().len()
                } else {
                    0
                };
                if text[ws..].starts_with(prefix) {
                    ws + prefix.len()
                } else {
                    floor
                }
            }
            Opener::Pattern { .. } => floor,
        }
    }

    /// Literal that satisfies the pattern's trailing lookahead.
    pub(super) fn lookahead_literal(&self) -> Option<String> {
        match self {
            Opener::Pattern { regex, .. } => trailing_lookahead_literal(regex.as_str()),
            _ => None,
        }
    }

    /// Strips the opener at byte zero and returns captures.
    pub(super) fn strip<'a>(&self, block: &'a str) -> Option<(BTreeMap<String, String>, &'a str)> {
        match self {
            Opener::Literal(opens) => {
                let rest = opens.iter().find_map(|s| block.strip_prefix(s.as_str()))?;
                Some((BTreeMap::new(), rest))
            }
            Opener::Pattern { regex, at_zero, .. } => {
                let search = at_zero.as_deref().unwrap_or(regex);
                let caps = search.captures(block).ok()??;
                let whole = caps.get(0)?;
                if whole.start() != 0 || caps.get(regex.captures_len()).is_some() {
                    return None;
                }
                let mut map = BTreeMap::new();
                for name in regex.capture_names().flatten() {
                    if let Some(m) = caps.name(name) {
                        map.insert(name.to_string(), m.as_str().to_string());
                    }
                }
                Some((map, &block[whole.end()..]))
            }
        }
    }

    /// Call start, at each prefix hit when `strict`.
    pub(super) fn call_at(&self, text: &str, eof: bool, strict: bool) -> Option<usize> {
        if strict && let Some((at, _)) = self.hits(text).next() {
            return Some(at);
        }
        self.find_for(text, eof).map(|(at, _)| at)
    }

    /// Literals that start every call, `None` if unknown.
    pub(super) fn heads(&self) -> Option<&[String]> {
        let heads = match self {
            Opener::Literal(opens) => opens.as_slice(),
            Opener::Pattern { prefix, .. } if !prefix.is_empty() => std::slice::from_ref(prefix),
            Opener::Pattern {
                opt_prefix: None,
                alt_needles,
                ..
            } => alt_needles.as_slice(),
            Opener::Pattern { .. } => &[],
        };
        (!heads.is_empty()).then_some(heads)
    }

    /// Prefix hits as `(start, at)`, start before leading whitespace.
    fn hits<'a>(&'a self, text: &'a str) -> impl Iterator<Item = (usize, usize)> + 'a {
        let (prefix, lead_ws) = match self {
            Opener::Pattern {
                opt_prefix: None,
                prefix,
                lead_ws,
                ..
            } => (prefix.as_str(), *lead_ws),
            Opener::Pattern { .. } | Opener::Literal(_) => ("", false),
        };
        let mut from = 0;
        std::iter::from_fn(move || {
            if prefix.is_empty() {
                return None;
            }
            let at = from + text[from..].find(prefix)?;
            from = at + text[at..].chars().next().map_or(1, char::len_utf8);
            let start = if lead_ws {
                text[..at].trim_end().len()
            } else {
                at
            };
            Some((start, at))
        })
    }

    /// Whether the opener cannot match at this prefix hit.
    fn dead(&self, hit: &str) -> bool {
        let Opener::Pattern {
            prefix,
            next_lit: Some(lit),
            ..
        } = self
        else {
            return false;
        };
        let rest = hit[prefix.len()..].trim_start();
        !rest.is_empty() && !rest.starts_with(lit.as_str()) && !lit.starts_with(rest)
    }
}

/// The literal `pat` needs after its prefix and `\s*`.
fn ws_literal(pat: &str, prefix: &str) -> Option<String> {
    let rest = pat.strip_prefix("\\s*").unwrap_or(pat);
    let (head, tail) = rest.split_once("\\s*")?;
    let lit = literal_prefix(tail);
    let fits = unescape_lit(head)? == prefix && !lit.starts_with(char::is_whitespace);
    (fits && !lit.is_empty()).then_some(lit)
}
