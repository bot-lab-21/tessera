//! Zero-allocation ASCII fast path for byte-level pre-tokenizers.

use super::Error;
use super::cuts::is_non_ascii;
use super::tiktoken;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::OnceLock;
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::pre_tokenizers::split::SplitPattern;
use tokenizers::{
    Model, OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer, SplitDelimiterBehavior,
    Token, Tokenizer,
};

const LOCAL_CACHE_CAP: usize = 4096;
const LOCAL_KEY_MAX: usize = 64;

const DS41_DIGITS: &str = r"\p{N}{1,3}";
const DS41_MAIN: &str = concat!(
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|"##,
    r"[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+|",
    r" ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);
const QWEN2_MAIN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|",
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);
const QWEN35_MAIN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|",
    r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

/// Fast non-cryptographic hasher for per-chunk piece caches.
#[derive(Default)]
struct FastHasher(u64);

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let mut rest = bytes;
        while rest.len() >= 8 {
            let word = u64::from_ne_bytes(rest[..8].try_into().unwrap());
            h = (h.rotate_left(5) ^ word).wrapping_mul(0x517cc1b727220a95);
            rest = &rest[8..];
        }
        if rest.len() >= 4 {
            let word = u32::from_ne_bytes(rest[..4].try_into().unwrap()) as u64;
            h = (h.rotate_left(5) ^ word).wrapping_mul(0x517cc1b727220a95);
            rest = &rest[4..];
        }
        for &b in rest {
            h = (h.rotate_left(5) ^ b as u64).wrapping_mul(0x517cc1b727220a95);
        }
        self.0 = h;
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

enum CachedIds {
    One { id: u32, barrier: bool },
    Many { ids: Vec<u32>, barrier: bool },
}

/// Appends pre-tokenized added tokens and records barriers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_pretoks(
    toks: &[Token],
    byte_pos: usize,
    has_span: bool,
    safe_barriers: &HashMap<u32, usize>,
    track: bool,
    direct: bool,
    ids: &mut Vec<u32>,
    barriers: &mut Vec<(usize, usize)>,
) -> bool {
    for t in toks {
        if track && has_span && safe_barriers.contains_key(&t.id) {
            if !direct || toks.len() > 1 {
                return false;
            }
            barriers.push((byte_pos, ids.len()));
        }
        ids.push(t.id);
    }
    true
}

/// Reusable scratch state per Rayon worker thread.
pub(crate) struct Scratch {
    cache: FastMap<String, CachedIds>,
    bl_buf: String,
}

impl Scratch {
    pub(crate) fn new() -> Self {
        Self {
            cache: FastMap::with_capacity_and_hasher(512, Default::default()),
            bl_buf: String::with_capacity(128),
        }
    }

    /// Emits one piece through the local cache and model.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn emit_piece(
        &mut self,
        model: &tokenizers::ModelWrapper,
        piece: &str,
        byte_level: bool,
        byte_pos: usize,
        has_span: bool,
        safe_barriers: &HashMap<u32, usize>,
        track: bool,
        direct: bool,
        ids: &mut Vec<u32>,
        barriers: &mut Vec<(usize, usize)>,
    ) -> Result<bool, Error> {
        if let Some(hit) = self.cache.get(piece) {
            match hit {
                CachedIds::One { id, barrier } => {
                    if *barrier {
                        if !direct {
                            return Ok(false);
                        }
                        if has_span {
                            barriers.push((byte_pos, ids.len()));
                        }
                    }
                    ids.push(*id);
                }
                CachedIds::Many {
                    ids: hit_ids,
                    barrier,
                } => {
                    if *barrier {
                        return Ok(false);
                    }
                    ids.extend_from_slice(hit_ids);
                }
            }
            return Ok(true);
        }
        let input = if byte_level {
            byte_level_ascii(piece, &mut self.bl_buf)
        } else {
            piece
        };
        let ts = model.tokenize(input)?;
        let barrier = track && ts.iter().any(|t| safe_barriers.contains_key(&t.id));
        if barrier {
            if !direct || ts.len() > 1 {
                return Ok(false);
            }
            if has_span {
                barriers.push((byte_pos, ids.len()));
            }
        }
        if ts.len() == 1 {
            let id = ts[0].id;
            ids.push(id);
            if piece.len() <= LOCAL_KEY_MAX && self.cache.len() < LOCAL_CACHE_CAP {
                self.cache
                    .insert(piece.to_owned(), CachedIds::One { id, barrier });
            }
        } else if piece.len() <= LOCAL_KEY_MAX && self.cache.len() < LOCAL_CACHE_CAP {
            let piece_ids: Vec<u32> = ts.iter().map(|t| t.id).collect();
            ids.extend_from_slice(&piece_ids);
            self.cache.insert(
                piece.to_owned(),
                CachedIds::Many {
                    ids: piece_ids,
                    barrier,
                },
            );
        } else {
            for t in ts {
                ids.push(t.id);
            }
        }
        Ok(true)
    }
}

/// Fast first-byte filter for skipping added-token extraction.
#[derive(Clone, Default)]
pub(crate) enum ByteFilter {
    #[default]
    None,
    One(u8),
    Two(u8, u8),
    Table([u64; 4]),
}

impl ByteFilter {
    pub(crate) fn from_patterns<'a>(pats: impl Iterator<Item = &'a str>) -> Self {
        let mut bits = [0u64; 4];
        let mut unique = [0u8; 3];
        let mut count = 0usize;
        for pat in pats {
            let Some(&b) = pat.as_bytes().first() else {
                continue;
            };
            let mask = 1u64 << (b & 63);
            if bits[(b >> 6) as usize] & mask == 0 {
                bits[(b >> 6) as usize] |= mask;
                if count < unique.len() {
                    unique[count] = b;
                }
                count += 1;
            }
        }
        match count {
            0 => Self::None,
            1 => Self::One(unique[0]),
            2 => Self::Two(unique[0], unique[1]),
            _ => Self::Table(bits),
        }
    }

    #[inline]
    pub(crate) fn any_in(&self, bytes: &[u8]) -> bool {
        match *self {
            Self::None => false,
            Self::One(a) => bytes.contains(&a),
            Self::Two(a, b) => bytes.iter().any(|&x| x == a || x == b),
            Self::Table(ref bits) => bytes
                .iter()
                .any(|&x| (bits[(x >> 6) as usize] & (1u64 << (x & 63))) != 0),
        }
    }
}

/// Recognized byte-level pre-tokenizer pipeline with an ASCII fast path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FastPre {
    DeepSeekV41,
    Qwen2,
}

impl FastPre {
    /// Detects a supported pre-tokenizer pipeline.
    pub(crate) fn detect(pre: &PreTokenizerWrapper) -> Option<Self> {
        let mut flat = Vec::new();
        flatten_pre(pre, &mut flat);
        // Ignore leading non-ASCII removed delimiters.
        let mut rest = flat.as_slice();
        while let Some((first, tail)) = rest.split_first() {
            if is_edge_split(first) {
                rest = tail;
            } else {
                break;
            }
        }
        let (last, head) = rest.split_last()?;
        if !is_byte_level(last) {
            return None;
        }
        match head {
            [a, b, c]
                if split_regex(a).as_deref() == Some(DS41_DIGITS)
                    && split_regex(b).is_some_and(|s| is_non_ascii(&s))
                    && split_regex(c).as_deref() == Some(DS41_MAIN) =>
            {
                Some(Self::DeepSeekV41)
            }
            [a] if matches!(
                split_regex(a).as_deref(),
                Some(QWEN2_MAIN) | Some(QWEN35_MAIN)
            ) =>
            {
                Some(Self::Qwen2)
            }
            _ => None,
        }
    }

    /// Streams raw pieces `(rel_start, piece)` from an ASCII segment.
    #[inline]
    pub(crate) fn split_ascii(self, s: &str, emit: &mut impl FnMut(usize, &str)) {
        match self {
            Self::DeepSeekV41 => split_ds41_ascii(s, emit),
            Self::Qwen2 => split_qwen2_ascii(s, emit),
        }
    }

    /// Tokenizes one non-added segment using the ASCII fast path.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_segment(
        self,
        tok: &Tokenizer,
        seg: &str,
        orig_base: usize,
        safe_barriers: &HashMap<u32, usize>,
        direct_barriers: bool,
        norm_local: bool,
        ids: &mut Vec<u32>,
        barriers: &mut Vec<(usize, usize)>,
        scratch: &mut Scratch,
    ) -> Result<bool, Error> {
        let model = tok.get_model();
        let track = !safe_barriers.is_empty();
        let direct = direct_barriers && !norm_local;
        if seg.is_ascii() {
            return self.encode_ascii(
                model,
                seg,
                orig_base,
                safe_barriers,
                track,
                direct,
                ids,
                barriers,
                scratch,
            );
        }
        // Split mixed text at safe newline boundaries.
        let mut off = 0usize;
        let bytes = seg.as_bytes();
        while off < bytes.len() {
            let mut end = bytes.len();
            let mut i = off + 1;
            while i < bytes.len() {
                if bytes[i - 1] == b'\n' && bytes[i].is_ascii_graphic() {
                    end = i;
                    break;
                }
                i += 1;
            }
            let sub = &seg[off..end];
            let ok = if sub.is_ascii() {
                self.encode_ascii(
                    model,
                    sub,
                    orig_base + off,
                    safe_barriers,
                    track,
                    direct,
                    ids,
                    barriers,
                    scratch,
                )?
            } else {
                encode_unicode(
                    tok,
                    sub,
                    orig_base + off,
                    safe_barriers,
                    track,
                    direct,
                    ids,
                    barriers,
                    scratch,
                )?
            };
            if !ok {
                return Ok(false);
            }
            off = end;
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_ascii(
        self,
        model: &tokenizers::ModelWrapper,
        seg: &str,
        orig_base: usize,
        safe_barriers: &HashMap<u32, usize>,
        track: bool,
        direct: bool,
        ids: &mut Vec<u32>,
        barriers: &mut Vec<(usize, usize)>,
        scratch: &mut Scratch,
    ) -> Result<bool, Error> {
        let mut err: Option<Error> = None;
        let mut fallback = false;
        self.split_ascii(seg, &mut |rel, piece| {
            if err.is_some() || fallback {
                return;
            }
            match scratch.emit_piece(
                model,
                piece,
                true,
                orig_base + rel,
                true,
                safe_barriers,
                track,
                direct,
                ids,
                barriers,
            ) {
                Ok(true) => {}
                Ok(false) => fallback = true,
                Err(e) => err = Some(e),
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
        Ok(!fallback)
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_unicode(
    tok: &Tokenizer,
    sub: &str,
    orig_base: usize,
    safe_barriers: &HashMap<u32, usize>,
    track: bool,
    direct: bool,
    ids: &mut Vec<u32>,
    barriers: &mut Vec<(usize, usize)>,
    scratch: &mut Scratch,
) -> Result<bool, Error> {
    let mut pts = PreTokenizedString::from(sub);
    if let Some(pt) = tok.get_pre_tokenizer() {
        pt.pre_tokenize(&mut pts)?;
    }
    let model = tok.get_model();
    for (piece, orig, toks) in pts.get_splits(OffsetReferential::Original, OffsetType::Byte) {
        if let Some(ts) = toks {
            if !emit_pretoks(
                ts,
                orig_base + orig.0,
                orig.1 > orig.0,
                safe_barriers,
                track,
                direct,
                ids,
                barriers,
            ) {
                return Ok(false);
            }
            continue;
        }
        if !scratch.emit_piece(
            model,
            piece,
            false,
            orig_base + orig.0,
            orig.1 > orig.0,
            safe_barriers,
            track,
            direct,
            ids,
            barriers,
        )? {
            return Ok(false);
        }
    }
    Ok(true)
}

#[inline]
fn byte_level_ascii<'a>(piece: &'a str, buf: &'a mut String) -> &'a str {
    let bytes = piece.as_bytes();
    if bytes.iter().all(|&b| (33..=126).contains(&b)) {
        return piece;
    }
    let table = byte_level_table();
    buf.clear();
    buf.reserve(bytes.len() * 2);
    for &b in bytes {
        buf.push(table[b as usize]);
    }
    buf.as_str()
}

fn byte_level_table() -> &'static [char; 256] {
    static TABLE: OnceLock<[char; 256]> = OnceLock::new();
    TABLE.get_or_init(tiktoken::letters)
}

fn flatten_pre<'a>(pre: &'a PreTokenizerWrapper, out: &mut Vec<&'a PreTokenizerWrapper>) {
    match pre {
        PreTokenizerWrapper::Sequence(seq) => {
            for step in seq.as_ref() {
                flatten_pre(step, out);
            }
        }
        other => out.push(other),
    }
}

fn is_edge_split(pre: &PreTokenizerWrapper) -> bool {
    matches!(
        pre,
        PreTokenizerWrapper::Split(sp)
            if !sp.invert
                && sp.behavior == SplitDelimiterBehavior::Removed
                && matches!(&sp.pattern, SplitPattern::String(s) if !s.is_empty() && s.bytes().all(|b| b >= 0x80))
    )
}

fn is_byte_level(pre: &PreTokenizerWrapper) -> bool {
    matches!(
        pre,
        PreTokenizerWrapper::ByteLevel(bl) if !bl.add_prefix_space && !bl.use_regex
    )
}

fn split_regex(pre: &PreTokenizerWrapper) -> Option<String> {
    let PreTokenizerWrapper::Split(sp) = pre else {
        return None;
    };
    if sp.invert || sp.behavior != SplitDelimiterBehavior::Isolated {
        return None;
    }
    let SplitPattern::Regex(pat) = &sp.pattern else {
        return None;
    };
    Some(pat.replace('\r', r"\r").replace('\n', r"\n"))
}

/// Regex `\s` on ASCII includes vertical tab `0x0B`.
#[inline]
fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r')
}

/// Exact DeepSeek-V4.1 3-split pipeline on pure ASCII.
fn split_ds41_ascii(s: &str, emit: &mut impl FnMut(usize, &str)) {
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut gap_start = 0usize;
    while i < len {
        if bytes[i].is_ascii_digit() {
            if gap_start < i {
                split_ds41_nondigit(s, gap_start, i, emit);
            }
            let end = (i + 3).min(len);
            let mut j = i + 1;
            while j < end && bytes[j].is_ascii_digit() {
                j += 1;
            }
            emit(i, &s[i..j]);
            i = j;
            gap_start = j;
        } else {
            i += 1;
        }
    }
    if gap_start < len {
        split_ds41_nondigit(s, gap_start, len, emit);
    }
}

/// Exact DeepSeek-V4.1 main regex on a pure-ASCII non-digit slice.
fn split_ds41_nondigit(s: &str, start: usize, end: usize, emit: &mut impl FnMut(usize, &str)) {
    let bytes = s.as_bytes();
    let mut i = start;
    let mut unmatched: Option<usize> = None;
    while i < end {
        let b = bytes[i];
        let next_end = if b.is_ascii_alphabetic() {
            let mut j = i + 1;
            while j < end && bytes[j].is_ascii_alphabetic() {
                j += 1;
            }
            Some(j)
        } else if b.is_ascii_punctuation() {
            if i + 1 < end && bytes[i + 1].is_ascii_alphabetic() {
                let mut j = i + 2;
                while j < end && bytes[j].is_ascii_alphabetic() {
                    j += 1;
                }
                Some(j)
            } else {
                let mut j = i + 1;
                while j < end && bytes[j].is_ascii_punctuation() {
                    j += 1;
                }
                while j < end && matches!(bytes[j], b'\r' | b'\n') {
                    j += 1;
                }
                Some(j)
            }
        } else if b == b' ' {
            if i + 1 < end && bytes[i + 1].is_ascii_alphabetic() {
                let mut j = i + 2;
                while j < end && bytes[j].is_ascii_alphabetic() {
                    j += 1;
                }
                Some(j)
            } else if i + 1 < end && bytes[i + 1].is_ascii_punctuation() {
                let mut j = i + 2;
                while j < end && bytes[j].is_ascii_punctuation() {
                    j += 1;
                }
                while j < end && matches!(bytes[j], b'\r' | b'\n') {
                    j += 1;
                }
                Some(j)
            } else {
                Some(scan_ws(bytes, i, end))
            }
        } else if is_ws(b) {
            if !matches!(b, b'\r' | b'\n') && i + 1 < end && bytes[i + 1].is_ascii_alphabetic() {
                let mut j = i + 2;
                while j < end && bytes[j].is_ascii_alphabetic() {
                    j += 1;
                }
                Some(j)
            } else {
                Some(scan_ws(bytes, i, end))
            }
        } else if i + 1 < end && bytes[i + 1].is_ascii_alphabetic() {
            let mut j = i + 2;
            while j < end && bytes[j].is_ascii_alphabetic() {
                j += 1;
            }
            Some(j)
        } else {
            None
        };
        if let Some(j) = next_end {
            if let Some(u) = unmatched.take() {
                emit(u, &s[u..i]);
            }
            emit(i, &s[i..j]);
            i = j;
        } else {
            unmatched.get_or_insert(i);
            i += 1;
        }
    }
    if let Some(u) = unmatched {
        emit(u, &s[u..end]);
    }
}

/// Exact Qwen2 and Qwen3.5 regex on a pure-ASCII slice.
fn split_qwen2_ascii(s: &str, emit: &mut impl FnMut(usize, &str)) {
    let bytes = s.as_bytes();
    let end = bytes.len();
    let mut i = 0usize;
    while i < end {
        let b = bytes[i];
        let j = if b == b'\''
            && let Some(c_end) = contraction_end(bytes, i)
        {
            c_end
        } else if b.is_ascii_alphabetic() {
            let mut j = i + 1;
            while j < end && bytes[j].is_ascii_alphabetic() {
                j += 1;
            }
            j
        } else if b.is_ascii_digit() {
            i + 1
        } else if !matches!(b, b'\r' | b'\n') && i + 1 < end && bytes[i + 1].is_ascii_alphabetic() {
            let mut j = i + 2;
            while j < end && bytes[j].is_ascii_alphabetic() {
                j += 1;
            }
            j
        } else if !is_ws(b) {
            let mut j = i + 1;
            while j < end && !is_ws(bytes[j]) && !bytes[j].is_ascii_alphanumeric() {
                j += 1;
            }
            while j < end && matches!(bytes[j], b'\r' | b'\n') {
                j += 1;
            }
            j
        } else if b == b' '
            && i + 1 < end
            && !is_ws(bytes[i + 1])
            && !bytes[i + 1].is_ascii_alphanumeric()
        {
            let mut j = i + 2;
            while j < end && !is_ws(bytes[j]) && !bytes[j].is_ascii_alphanumeric() {
                j += 1;
            }
            while j < end && matches!(bytes[j], b'\r' | b'\n') {
                j += 1;
            }
            j
        } else {
            scan_ws(bytes, i, end)
        };
        emit(i, &s[i..j]);
        i = j;
    }
}

/// Scans trailing whitespace and newline regex branches.
#[inline]
fn scan_ws(bytes: &[u8], i: usize, end: usize) -> usize {
    let mut j = i;
    let mut last_nl = None;
    while j < end && is_ws(bytes[j]) {
        if matches!(bytes[j], b'\r' | b'\n') {
            last_nl = Some(j + 1);
        }
        j += 1;
    }
    if let Some(nl) = last_nl {
        return nl;
    }
    if j == end || j - i == 1 { j } else { j - 1 }
}

#[inline]
fn contraction_end(bytes: &[u8], i: usize) -> Option<usize> {
    let rem = bytes.len() - i;
    if rem < 2 {
        return None;
    }
    let b1 = bytes[i + 1].to_ascii_lowercase();
    if matches!(b1, b's' | b't' | b'm' | b'd') {
        return Some(i + 2);
    }
    if rem >= 3 {
        let b2 = bytes[i + 2].to_ascii_lowercase();
        if matches!((b1, b2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
            return Some(i + 3);
        }
    }
    None
}
