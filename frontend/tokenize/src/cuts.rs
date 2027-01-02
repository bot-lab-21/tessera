//! Static cut-safety rules for parallel chunked pre-tokenization.

use tokenizers::SplitDelimiterBehavior;
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::pre_tokenizers::split::SplitPattern;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CutRule {
    pub(crate) space: bool,
    pub(crate) newline: bool,
    pub(crate) nl_no_slash: bool,
}

impl CutRule {
    pub(crate) fn enabled(self) -> bool {
        self.space || self.newline
    }

    pub(crate) fn matches(self, bytes: &[u8], p: usize) -> bool {
        if p == 0 || p >= bytes.len() {
            return false;
        }
        let (prev, cur) = (bytes[p - 1], bytes[p]);
        (self.space
            && p + 1 < bytes.len()
            && prev.is_ascii_graphic()
            && cur == b' '
            && bytes[p + 1].is_ascii_alphabetic())
            || (self.newline
                && prev == b'\n'
                && cur < 0x80
                && !(cur as char).is_whitespace()
                && (!self.nl_no_slash || cur != b'/'))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PreCheck {
    keep_space: bool,
    keep_nl: bool,
    split_space: bool,
    split_nl: bool,
    nl_no_slash: bool,
}

impl PreCheck {
    const PASS: Self = Self {
        keep_space: true,
        keep_nl: true,
        split_space: false,
        split_nl: false,
        nl_no_slash: false,
    };

    fn combine(self, o: Self) -> Self {
        Self {
            keep_space: self.keep_space && o.keep_space,
            keep_nl: self.keep_nl && o.keep_nl,
            split_space: self.split_space || o.split_space,
            split_nl: self.split_nl || o.split_nl,
            nl_no_slash: self.nl_no_slash || o.nl_no_slash,
        }
    }

    fn into_rule(self) -> CutRule {
        CutRule {
            space: self.keep_space && self.split_space,
            newline: self.keep_nl && self.split_nl,
            nl_no_slash: self.nl_no_slash,
        }
    }
}

/// Computes the chunk cut rule for a pre-tokenizer.
pub(crate) fn cut_rule(pre: &PreTokenizerWrapper) -> CutRule {
    pre_check(pre).into_rule()
}

fn safe_ascii_lit(b: u8) -> bool {
    b < 0x80 && !b.is_ascii_alphanumeric() && !matches!(b, b' ' | b'\n' | b'\r')
}

fn remaps_bytes(pre: &PreTokenizerWrapper) -> bool {
    match pre {
        PreTokenizerWrapper::ByteLevel(_) | PreTokenizerWrapper::Metaspace(_) => true,
        PreTokenizerWrapper::Sequence(seq) => seq.as_ref().iter().any(remaps_bytes),
        _ => false,
    }
}

fn pre_check(pre: &PreTokenizerWrapper) -> PreCheck {
    let space_only = |split_space| PreCheck {
        keep_space: true,
        keep_nl: false,
        split_space,
        split_nl: false,
        nl_no_slash: false,
    };
    match pre {
        PreTokenizerWrapper::Sequence(seq) => {
            let (mut acc, mut remapped) = (PreCheck::PASS, false);
            for step in seq.as_ref() {
                if remapped {
                    return PreCheck::default();
                }
                acc = acc.combine(pre_check(step));
                remapped = remaps_bytes(step);
            }
            acc
        }
        PreTokenizerWrapper::ByteLevel(bl) if bl.use_regex => space_only(true),
        PreTokenizerWrapper::ByteLevel(bl) if bl.add_prefix_space => space_only(false),
        PreTokenizerWrapper::ByteLevel(_) | PreTokenizerWrapper::Digits(_) => PreCheck::PASS,
        PreTokenizerWrapper::Metaspace(ms) if ms.split && ms.get_replacement() != ' ' => {
            space_only(true)
        }
        PreTokenizerWrapper::Whitespace(_) | PreTokenizerWrapper::WhitespaceSplit(_) => PreCheck {
            keep_space: true,
            keep_nl: true,
            split_space: true,
            split_nl: true,
            nl_no_slash: false,
        },
        PreTokenizerWrapper::Split(sp) if !sp.invert => match (&sp.pattern, sp.behavior) {
            (
                SplitPattern::String(s),
                SplitDelimiterBehavior::Removed | SplitDelimiterBehavior::Isolated,
            ) if !s.is_empty()
                && (s.bytes().all(|b| b >= 0x80)
                    || (s.len() == 1 && safe_ascii_lit(s.as_bytes()[0]))) =>
            {
                PreCheck::PASS
            }
            (SplitPattern::Regex(pat), SplitDelimiterBehavior::Isolated) => regex_check(pat),
            _ => PreCheck::default(),
        },
        _ => PreCheck::default(),
    }
}

#[derive(Clone, Copy)]
enum Branch {
    Word,
    Punct { slash: bool },
    Newline,
    Ws,
    Other,
}

fn regex_check(pat: &str) -> PreCheck {
    let norm = pat.replace('\r', r"\r").replace('\n', r"\n");
    let Some(alts) = split_alts(&norm) else {
        return PreCheck::default();
    };
    let (mut split_space, mut split_nl, mut keep_nl, mut seen_nl, mut nl_no_slash) =
        (false, false, true, false, false);
    for alt in alts {
        match classify_alt(alt) {
            Some(Branch::Word) => split_space = true,
            Some(Branch::Punct { slash }) => nl_no_slash |= slash,
            Some(Branch::Newline) => {
                split_nl = true;
                seen_nl = true;
            }
            Some(Branch::Ws) => {
                split_space = true;
                if !seen_nl {
                    keep_nl = false;
                }
            }
            Some(Branch::Other) => {}
            None => return PreCheck::default(),
        }
    }
    PreCheck {
        keep_space: true,
        keep_nl,
        split_space,
        split_nl,
        nl_no_slash,
    }
}

/// Splits top-level `|` branches outside brackets and groups.
fn split_alts(pat: &str) -> Option<Vec<&str>> {
    if pat.is_empty() {
        return None;
    }
    let bytes = pat.as_bytes();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    let mut in_class = false;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i += 2,
            b'[' if !in_class => {
                in_class = true;
                i += 1;
            }
            b']' if in_class => {
                in_class = false;
                i += 1;
            }
            b'(' if !in_class => {
                depth += 1;
                i += 1;
            }
            b')' if !in_class => {
                depth = depth.checked_sub(1)?;
                i += 1;
            }
            b'|' if !in_class && depth == 0 => {
                out.push(&pat[start..i]);
                start = i + 1;
                i += 1;
            }
            _ => i += 1,
        }
    }
    if in_class || depth != 0 {
        return None;
    }
    out.push(&pat[start..]);
    Some(out)
}

fn classify_alt(alt: &str) -> Option<Branch> {
    if matches!(alt, r"\s*[\r\n]+" | r"\s*[\r\n]") {
        return Some(Branch::Newline);
    }
    if matches!(alt, r"\s+(?!\S)" | r"\s+") {
        return Some(Branch::Ws);
    }
    if is_word_alt(alt) {
        return Some(Branch::Word);
    }
    if let Some(slash) = punct_alt(alt) {
        return Some(Branch::Punct { slash });
    }
    if is_digit_alt(alt) || is_contraction(alt) || is_punct_alpha(alt) || is_non_ascii(alt) {
        return Some(Branch::Other);
    }
    None
}

fn is_word_alt(alt: &str) -> bool {
    const PREFIXES: &[&str] = &[
        " ?",
        r"[^\r\n\p{L}\p{N}]?+",
        r"[^\r\n\p{L}\p{N}]?",
        r"[^\r\n\p{L}\p{P}\p{S}]?+",
        r"[^\r\n\p{L}\p{P}\p{S}]?",
    ];
    const BODIES: &[&str] = &[
        r"\p{L}+",
        r"[\p{L}\p{M}]+",
        r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
        r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    ];
    const SUFFIXES: &[&str] = &["", r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"];
    for pre in PREFIXES {
        let Some(rest) = alt.strip_prefix(pre) else {
            continue;
        };
        for body in BODIES {
            let Some(tail) = rest.strip_prefix(body) else {
                continue;
            };
            if SUFFIXES.contains(&tail) {
                return true;
            }
        }
    }
    false
}

fn punct_alt(alt: &str) -> Option<bool> {
    let rest = alt.strip_prefix(" ?").unwrap_or(alt);
    const CORES: &[&str] = &[
        r"[\p{P}\p{S}]++",
        r"[\p{P}\p{S}]+",
        r"[^\s\p{L}\p{N}]++",
        r"[^\s\p{L}\p{N}]+",
        r"[^\s\p{L}\p{M}\p{N}]++",
        r"[^\s\p{L}\p{M}\p{N}]+",
    ];
    for core in CORES {
        let Some(tail) = rest.strip_prefix(core) else {
            continue;
        };
        return match tail {
            "" | r"[\r\n]*" => Some(false),
            r"[\r\n/]*" => Some(true),
            _ => None,
        };
    }
    None
}

fn is_digit_alt(alt: &str) -> bool {
    matches!(
        alt,
        r"\p{N}"
            | r"\p{N}+"
            | r"\p{N}{1,2}"
            | r"\p{N}{1,3}"
            | r" ?\p{N}+"
            | r" ?\p{N}{1,3}"
            | r"[0-9]+"
            | r"[0-9]{1,3}"
            | r"(?<=\p{N})\p{N}{3}"
            | r"\p{N}{1,3}(?=(?>(?:\p{N}{3})*)(?!\p{N}))"
            | r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))"
    )
}

fn is_contraction(alt: &str) -> bool {
    matches!(
        alt,
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
            | r"'(?i:[sdmt]|ll|ve|re)"
            | "'s"
            | "'t"
            | "'re"
            | "'ve"
            | "'m"
            | "'ll"
            | "'d"
    )
}

fn is_punct_alpha(alt: &str) -> bool {
    let Some(class) = alt.strip_suffix("][A-Za-z]+") else {
        return false;
    };
    let Some(body) = class.strip_prefix('[') else {
        return false;
    };
    if body.is_empty() || body.starts_with('^') {
        return false;
    }
    let mut chars = body.chars();
    while let Some(c) = chars.next() {
        let lit = if c == '\\' {
            let Some(next) = chars.next() else {
                return false;
            };
            next
        } else {
            c
        };
        if !lit.is_ascii_punctuation() {
            return false;
        }
    }
    true
}

/// Checks whether a regex class matches only non-ASCII characters.
pub(crate) fn is_non_ascii(alt: &str) -> bool {
    let core = alt.strip_suffix('+').unwrap_or(alt);
    let Some(inner) = core.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
        return false;
    };
    if inner.is_empty() || inner.starts_with('^') {
        return false;
    }
    let mut chars = inner.chars().peekable();
    while let Some(c) = chars.next() {
        if c.is_ascii() {
            return false;
        }
        if chars.peek() == Some(&'-') {
            chars.next();
            let Some(hi) = chars.next() else {
                return false;
            };
            if hi.is_ascii() || hi < c {
                return false;
            }
        }
    }
    true
}
