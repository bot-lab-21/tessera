//! Bit-exact parallel chunked encoding for cold prompts.

use super::Error;
use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use serde_json::Value;
use std::collections::HashMap;
use tokenizers::models::ModelWrapper;
use tokenizers::normalizers::NormalizerWrapper;
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::pre_tokenizers::split::SplitPattern;
use tokenizers::{
    Encoding, Model, NormalizedString, Normalizer, OffsetReferential, OffsetType, PreTokenizer,
    SplitDelimiterBehavior, Tokenizer,
};

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

#[cfg(not(target_arch = "wasm32"))]
const MIN_PARALLEL_BYTES: usize = 8192;
const MIN_CHUNK_BYTES: usize = 2048;
const TARGET_CHUNK_BYTES: usize = 12288;
const LOCAL_CACHE_CAP: usize = 4096;
const LOCAL_KEY_MAX: usize = 64;

type ChunkOut = (Vec<u32>, Vec<(usize, usize)>);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CutRule {
    space: bool,
    newline: bool,
    nl_no_slash: bool,
}

impl CutRule {
    fn enabled(self) -> bool {
        self.space || self.newline
    }

    fn matches(self, bytes: &[u8], p: usize) -> bool {
        if p == 0 || p >= bytes.len() {
            return false;
        }
        let (prev, cur) = (bytes[p - 1], bytes[p]);
        (self.space
            && p + 1 < bytes.len()
            && prev.is_ascii_alphabetic()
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum NormKind {
    Identity,
    LocalAscii { has_replace: bool },
    Unsupported,
}

/// Precomputed boundary and safety metadata for parallel chunking.
#[derive(Default)]
pub(crate) struct Plan {
    cuts: CutRule,
    norm_local: bool,
    raw_ac: Option<AhoCorasick>,
    raw_max: usize,
    norm_ac: Option<AhoCorasick>,
    norm_max: usize,
    any_lstrip: bool,
    any_rstrip: bool,
    direct_barriers: bool,
    special_ok: bool,
    special_prefix: Vec<u32>,
    special_suffix: Vec<u32>,
}

impl Plan {
    pub(crate) fn new(tok: &Tokenizer) -> Self {
        let disabled = Self::default();
        if !model_ok(tok.get_model()) {
            return disabled;
        }
        let norm = tok.get_normalizer().map_or(NormKind::Identity, norm_kind);
        let (norm_local, has_replace) = match norm {
            NormKind::Identity => (false, false),
            NormKind::LocalAscii { has_replace } => (true, has_replace),
            NormKind::Unsupported => return disabled,
        };
        let Some(pre) = tok.get_pre_tokenizer() else {
            return disabled;
        };
        let cuts = pre_check(pre).into_rule();
        if !cuts.enabled() {
            return disabled;
        }
        let Some((special_ok, special_prefix, special_suffix)) = post_bounds(tok) else {
            return disabled;
        };
        let (mut raw_pats, mut norm_pats) = (Vec::new(), Vec::new());
        let (mut raw_max, mut norm_max) = (0usize, 0usize);
        let (mut any_lstrip, mut any_rstrip, mut clean_edges) = (false, false, true);
        for t in tok.get_added_tokens_decoder().values() {
            if t.content.is_empty() {
                continue;
            }
            any_lstrip |= t.lstrip;
            any_rstrip |= t.rstrip;
            clean_edges &= !has_trim_edge(&t.content);
            if t.normalized {
                if has_replace {
                    return disabled;
                }
                let mut ns = NormalizedString::from(t.content.as_str());
                if let Some(n) = tok.get_normalizer()
                    && n.normalize(&mut ns).is_err()
                {
                    return disabled;
                }
                let s = ns.get().to_owned();
                if !s.is_empty() {
                    norm_max = norm_max.max(s.len());
                    norm_pats.push(s);
                }
            } else {
                raw_max = raw_max.max(t.content.len());
                raw_pats.push(t.content.clone());
            }
        }
        let (raw_ac, norm_ac) = (build_ac(&raw_pats), build_ac(&norm_pats));
        if (!raw_pats.is_empty() && raw_ac.is_none())
            || (!norm_pats.is_empty() && norm_ac.is_none())
        {
            return disabled;
        }
        Self {
            cuts,
            norm_local,
            raw_ac,
            raw_max,
            norm_ac,
            norm_max,
            any_lstrip,
            any_rstrip,
            direct_barriers: clean_edges || !post_trims(tok),
            special_ok,
            special_prefix,
            special_suffix,
        }
    }

    #[cfg(test)]
    pub(crate) fn is_enabled(&self) -> bool {
        self.cuts.enabled()
    }

    fn should_parallel(&self, len: usize) -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = len;
            false
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.cuts.enabled()
                && len >= MIN_PARALLEL_BYTES
                && tokenizers::utils::parallelism::get_parallelism()
                && rayon::current_num_threads() > 1
        }
    }

    /// Encodes `text` without post-processor specials, returning ids and barriers.
    pub(crate) fn encode(
        &self,
        tok: &Tokenizer,
        text: &str,
        safe_barriers: &HashMap<u32, usize>,
        byte_base: usize,
        tok_base: usize,
    ) -> Result<ChunkOut, Error> {
        if !self.should_parallel(text.len()) {
            return encode_serial(tok, text, safe_barriers, byte_base, tok_base);
        }
        self.encode_chunks(tok, text, safe_barriers, byte_base, tok_base, None)
    }

    /// Encodes `text` with the tokenizer's post-processor special tokens.
    pub(crate) fn encode_special(&self, tok: &Tokenizer, text: &str) -> Result<Vec<u32>, Error> {
        if !self.special_ok || !self.should_parallel(text.len()) {
            return Ok(tok.encode(text, true)?.get_ids().to_vec());
        }
        let empty = HashMap::new();
        let (mut ids, _) = self.encode_chunks(tok, text, &empty, 0, 0, None)?;
        if self.special_prefix.is_empty() && self.special_suffix.is_empty() {
            return Ok(ids);
        }
        let mut out =
            Vec::with_capacity(self.special_prefix.len() + ids.len() + self.special_suffix.len());
        out.extend_from_slice(&self.special_prefix);
        out.append(&mut ids);
        out.extend_from_slice(&self.special_suffix);
        Ok(out)
    }

    pub(crate) fn encode_chunks(
        &self,
        tok: &Tokenizer,
        text: &str,
        safe_barriers: &HashMap<u32, usize>,
        byte_base: usize,
        tok_base: usize,
        want_chunks: Option<usize>,
    ) -> Result<ChunkOut, Error> {
        let cuts = self.find_cuts(tok, text, want_chunks);
        if cuts.len() <= 2 {
            return encode_serial(tok, text, safe_barriers, byte_base, tok_base);
        }
        let ranges: Vec<(usize, usize)> = cuts.windows(2).map(|w| (w[0], w[1])).collect();
        #[cfg(not(target_arch = "wasm32"))]
        let parts: Vec<ChunkOut> = ranges
            .par_iter()
            .map_init(
                || HashMap::with_capacity(512),
                |cache, &(a, b)| {
                    self.encode_chunk(tok, &text[a..b], safe_barriers, byte_base + a, cache)
                },
            )
            .collect::<Result<Vec<_>, _>>()?;
        #[cfg(target_arch = "wasm32")]
        let parts: Vec<ChunkOut> = {
            let mut cache = HashMap::with_capacity(512);
            ranges
                .iter()
                .map(|&(a, b)| {
                    self.encode_chunk(tok, &text[a..b], safe_barriers, byte_base + a, &mut cache)
                })
                .collect::<Result<Vec<_>, _>>()?
        };
        let total_ids: usize = parts.iter().map(|(ids, _)| ids.len()).sum();
        let total_barriers: usize = parts.iter().map(|(_, b)| b.len()).sum();
        let mut ids = Vec::with_capacity(total_ids);
        let mut barriers = Vec::with_capacity(total_barriers);
        let mut offset = tok_base;
        for (c_ids, c_barriers) in parts {
            for (byte_pos, local_idx) in c_barriers {
                barriers.push((byte_pos, offset + local_idx));
            }
            offset += c_ids.len();
            ids.extend_from_slice(&c_ids);
        }
        Ok((ids, barriers))
    }

    fn encode_chunk(
        &self,
        tok: &Tokenizer,
        chunk: &str,
        safe_barriers: &HashMap<u32, usize>,
        chunk_base: usize,
        cache: &mut HashMap<String, Vec<u32>>,
    ) -> Result<ChunkOut, Error> {
        let mut pts = tok
            .get_added_vocabulary()
            .extract_and_normalize(tok.get_normalizer(), chunk);
        if let Some(pt) = tok.get_pre_tokenizer() {
            pt.pre_tokenize(&mut pts)?;
        }
        let model = tok.get_model();
        let track = !safe_barriers.is_empty();
        let splits = pts.get_splits(OffsetReferential::Original, OffsetType::Byte);
        let mut ids = Vec::with_capacity(splits.len());
        let mut barriers = Vec::new();
        for (piece, orig, toks) in splits {
            if let Some(ts) = toks {
                for t in ts {
                    if track && orig.1 > orig.0 && safe_barriers.contains_key(&t.id) {
                        if !self.direct_barriers || ts.len() > 1 {
                            return encode_serial(tok, chunk, safe_barriers, chunk_base, 0);
                        }
                        barriers.push((chunk_base + orig.0, ids.len()));
                    }
                    ids.push(t.id);
                }
                continue;
            }
            if let Some(hit) = cache.get(piece) {
                if track && hit.iter().any(|id| safe_barriers.contains_key(id)) {
                    if !self.direct_barriers || hit.len() > 1 {
                        return encode_serial(tok, chunk, safe_barriers, chunk_base, 0);
                    }
                    if orig.1 > orig.0 {
                        barriers.push((chunk_base + orig.0, ids.len()));
                    }
                }
                ids.extend_from_slice(hit);
                continue;
            }
            let ts = model.tokenize(piece)?;
            if track && ts.iter().any(|t| safe_barriers.contains_key(&t.id)) {
                if !self.direct_barriers || ts.len() > 1 {
                    return encode_serial(tok, chunk, safe_barriers, chunk_base, 0);
                }
                if orig.1 > orig.0 {
                    barriers.push((chunk_base + orig.0, ids.len()));
                }
            }
            if piece.len() <= LOCAL_KEY_MAX && cache.len() < LOCAL_CACHE_CAP {
                let piece_ids: Vec<u32> = ts.iter().map(|t| t.id).collect();
                ids.extend_from_slice(&piece_ids);
                cache.insert(piece.to_owned(), piece_ids);
            } else {
                for t in ts {
                    ids.push(t.id);
                }
            }
        }
        Ok((ids, barriers))
    }

    pub(crate) fn find_cuts(
        &self,
        tok: &Tokenizer,
        text: &str,
        want_chunks: Option<usize>,
    ) -> Vec<usize> {
        let n = text.len();
        let max_chunks = n / MIN_CHUNK_BYTES;
        if max_chunks < 2 {
            return vec![0, n];
        }
        let target_chunks = match want_chunks {
            Some(c) => c.min(max_chunks),
            None => {
                #[cfg(not(target_arch = "wasm32"))]
                let threads = rayon::current_num_threads();
                #[cfg(target_arch = "wasm32")]
                let threads = 1usize;
                (threads * 4).max(n / TARGET_CHUNK_BYTES).min(max_chunks)
            }
        };
        if target_chunks < 2 {
            return vec![0, n];
        }
        let bytes = text.as_bytes();
        let step = n / target_chunks;
        let radius = (step / 3).min(4096);
        let mut cuts = Vec::with_capacity(target_chunks + 1);
        cuts.push(0);
        for i in 1..target_chunks {
            let target = ((n as u128 * i as u128) / target_chunks as u128) as usize;
            let lo =
                (*cuts.last().unwrap() + MIN_CHUNK_BYTES / 2).max(target.saturating_sub(radius));
            let hi = (n.saturating_sub(MIN_CHUNK_BYTES / 2)).min(target + radius);
            if lo >= hi {
                continue;
            }
            if let Some(p) = self.pick_cut(tok, text, bytes, target, lo, hi) {
                cuts.push(p);
            }
        }
        cuts.push(n);
        cuts
    }

    fn pick_cut(
        &self,
        tok: &Tokenizer,
        text: &str,
        bytes: &[u8],
        target: usize,
        lo: usize,
        hi: usize,
    ) -> Option<usize> {
        let max_d = target.saturating_sub(lo).max(hi.saturating_sub(target));
        for d in 0..=max_d {
            if let Some(p) = target.checked_add(d)
                && p < hi
                && self.cuts.matches(bytes, p)
                && self.added_safe(tok, text, p)
            {
                return Some(p);
            }
            if d > 0
                && let Some(p) = target.checked_sub(d)
                && p >= lo
                && self.cuts.matches(bytes, p)
                && self.added_safe(tok, text, p)
            {
                return Some(p);
            }
        }
        None
    }

    fn added_safe(&self, tok: &Tokenizer, text: &str, p: usize) -> bool {
        if self.raw_ac.is_none() && self.norm_ac.is_none() {
            return true;
        }
        let (ws_l, ws_r) = self.ws_bounds(text, p);
        if let Some(ref ac) = self.raw_ac {
            let start = floor_char(text, ws_l.saturating_sub(self.raw_max));
            let end = ceil_char(text, (ws_r + self.raw_max).min(text.len()));
            if ac.is_match(&text[start..end]) {
                return false;
            }
        }
        if let Some(ref ac) = self.norm_ac {
            let pad = if self.norm_local {
                self.norm_max.saturating_mul(4) + 4
            } else {
                self.norm_max
            };
            let Some(start) = ascii_left(text, ws_l.saturating_sub(pad), self.norm_local) else {
                return false;
            };
            let Some(end) = ascii_right(text, (ws_r + pad).min(text.len()), self.norm_local) else {
                return false;
            };
            if self.norm_local {
                let mut ns = NormalizedString::from(&text[start..end]);
                if let Some(n) = tok.get_normalizer()
                    && n.normalize(&mut ns).is_err()
                {
                    return false;
                }
                if ac.is_match(ns.get()) {
                    return false;
                }
            } else if ac.is_match(&text[start..end]) {
                return false;
            }
        }
        true
    }

    fn ws_bounds(&self, text: &str, p: usize) -> (usize, usize) {
        let mut l = p;
        if self.any_rstrip {
            for (idx, c) in text[..l].char_indices().rev() {
                if c.is_whitespace() || (self.norm_local && !c.is_ascii()) {
                    l = idx;
                } else {
                    break;
                }
            }
        }
        let mut r = p;
        if self.any_lstrip {
            for (rel, c) in text[r..].char_indices() {
                if c.is_whitespace() || (self.norm_local && !c.is_ascii()) {
                    r = p + rel + c.len_utf8();
                } else {
                    break;
                }
            }
        }
        (l, r)
    }
}

pub(crate) fn encode_serial(
    tok: &Tokenizer,
    text: &str,
    safe_barriers: &HashMap<u32, usize>,
    byte_base: usize,
    tok_base: usize,
) -> Result<ChunkOut, Error> {
    let enc = tok.encode(text, false)?;
    let ids = enc.get_ids().to_vec();
    let barriers = if safe_barriers.is_empty() {
        Vec::new()
    } else {
        ids.iter()
            .zip(enc.get_offsets().iter())
            .enumerate()
            .filter_map(|(i, (&id, &(s, e)))| {
                (e > s && safe_barriers.contains_key(&id)).then_some((byte_base + s, tok_base + i))
            })
            .collect()
    };
    Ok((ids, barriers))
}

fn build_ac(pats: &[String]) -> Option<AhoCorasick> {
    if pats.is_empty() {
        return None;
    }
    AhoCorasickBuilder::new()
        .match_kind(MatchKind::Standard)
        .build(pats)
        .ok()
}

fn has_trim_edge(s: &str) -> bool {
    let trim = |c: char| c.is_whitespace() || c == 'Ġ';
    s.chars().next().is_some_and(trim) || s.chars().next_back().is_some_and(trim)
}

fn floor_char(s: &str, mut i: usize) -> usize {
    i = i.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn ceil_char(s: &str, mut i: usize) -> usize {
    i = i.min(s.len());
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

fn ascii_left(s: &str, start: usize, need_ascii: bool) -> Option<usize> {
    let mut i = floor_char(s, start);
    if !need_ascii {
        return Some(i);
    }
    let b = s.as_bytes();
    let limit = i.saturating_sub(512);
    while i > limit {
        if i == 0 || (b[i - 1] < 0x80 && b[i] < 0x80) {
            return Some(i);
        }
        i -= 1;
    }
    (i == 0).then_some(0)
}

fn ascii_right(s: &str, end: usize, need_ascii: bool) -> Option<usize> {
    let mut i = ceil_char(s, end);
    if !need_ascii {
        return Some(i);
    }
    let b = s.as_bytes();
    let limit = (i + 512).min(b.len());
    while i < limit {
        if i == b.len() || (b[i - 1] < 0x80 && b[i] < 0x80) {
            return Some(i);
        }
        i += 1;
    }
    (i == b.len()).then_some(b.len())
}

fn model_ok(model: &ModelWrapper) -> bool {
    match model {
        ModelWrapper::BPE(bpe) => bpe.dropout.is_none_or(|d| d == 0.0),
        ModelWrapper::WordPiece(_) | ModelWrapper::WordLevel(_) | ModelWrapper::Unigram(_) => true,
    }
}

fn norm_kind(norm: &NormalizerWrapper) -> NormKind {
    match norm {
        NormalizerWrapper::Sequence(seq) => {
            let mut local = false;
            let mut has_replace = false;
            for step in seq.as_ref() {
                match norm_kind(step) {
                    NormKind::Identity => {}
                    NormKind::LocalAscii { has_replace: r } => {
                        local = true;
                        has_replace |= r;
                    }
                    NormKind::Unsupported => return NormKind::Unsupported,
                }
            }
            if local {
                NormKind::LocalAscii { has_replace }
            } else {
                NormKind::Identity
            }
        }
        NormalizerWrapper::NFC(_)
        | NormalizerWrapper::NFD(_)
        | NormalizerWrapper::NFKC(_)
        | NormalizerWrapper::NFKD(_)
        | NormalizerWrapper::Lowercase(_) => NormKind::LocalAscii { has_replace: false },
        NormalizerWrapper::Replace(rep) => {
            let Ok(v) = serde_json::to_value(rep) else {
                return NormKind::Unsupported;
            };
            let Some(pat) = v["pattern"]["String"].as_str() else {
                return NormKind::Unsupported;
            };
            let Some(content) = v["content"].as_str() else {
                return NormKind::Unsupported;
            };
            let safe = !pat.is_empty()
                && pat.bytes().all(|b| b >= 0x80)
                && (content.is_empty() || content.bytes().all(|b| b >= 0x80));
            if safe {
                NormKind::LocalAscii { has_replace: true }
            } else {
                NormKind::Unsupported
            }
        }
        _ => NormKind::Unsupported,
    }
}

fn safe_ascii_lit(b: u8) -> bool {
    b < 0x80 && !b.is_ascii_alphanumeric() && !matches!(b, b' ' | b'\n' | b'\r')
}

fn post_bounds(tok: &Tokenizer) -> Option<(bool, Vec<u32>, Vec<u32>)> {
    const A: u32 = u32::MAX - 1;
    const B: u32 = u32::MAX - 2;
    let make = |ids: &[u32]| {
        let n = ids.len();
        Encoding::new(
            ids.to_vec(),
            vec![0; n],
            vec!["x".into(); n],
            vec![None; n],
            vec![(0, 0); n],
            vec![0; n],
            vec![1; n],
            Vec::new(),
            Default::default(),
        )
    };
    let plain = tok.post_process(make(&[A]), None, false).ok()?;
    if plain.get_ids() != [A] {
        return None;
    }
    let one = tok.post_process(make(&[A]), None, true).ok()?;
    let two = tok.post_process(make(&[A, B]), None, true).ok()?;
    let one_ids = one.get_ids();
    let two_ids = two.get_ids();
    let Some(pos) = one_ids.iter().position(|&id| id == A) else {
        return Some((false, Vec::new(), Vec::new()));
    };
    let ok = one_ids.iter().filter(|&&id| id == A).count() == 1
        && two_ids.len() == one_ids.len() + 1
        && two_ids[..pos] == one_ids[..pos]
        && two_ids[pos] == A
        && two_ids[pos + 1] == B
        && two_ids[pos + 2..] == one_ids[pos + 1..];
    if ok {
        Some((true, one_ids[..pos].to_vec(), one_ids[pos + 1..].to_vec()))
    } else {
        Some((false, Vec::new(), Vec::new()))
    }
}

fn post_trims(tok: &Tokenizer) -> bool {
    let Some(pp) = tok.get_post_processor() else {
        return false;
    };
    let Ok(v) = serde_json::to_value(pp) else {
        return true;
    };
    val_trims(&v)
}

fn val_trims(v: &Value) -> bool {
    if matches!(v["type"].as_str(), Some("ByteLevel" | "RobertaProcessing")) {
        return v["trim_offsets"].as_bool().unwrap_or(true);
    }
    if let Some(arr) = v["processors"].as_array() {
        return arr.iter().any(val_trims);
    }
    false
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

fn is_non_ascii(alt: &str) -> bool {
    let core = alt.strip_suffix('+').unwrap_or(alt);
    let Some(inner) = core.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
        return false;
    };
    if inner.is_empty() || inner.starts_with(['^', '-']) || inner.ends_with('-') {
        return false;
    }
    inner.chars().all(|c| !c.is_ascii() || c == '-')
}
