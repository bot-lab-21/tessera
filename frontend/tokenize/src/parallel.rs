//! Bit-exact parallel chunked encoding for cold prompts.

use super::Error;
use super::cuts::{CutRule, cut_rule};
use super::fast_pre::{ByteFilter, FastPre, Scratch, emit_pretoks};
use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use serde_json::Value;
use std::collections::HashMap;
use tokenizers::models::ModelWrapper;
use tokenizers::normalizers::NormalizerWrapper;
use tokenizers::{
    Encoding, NormalizedString, Normalizer, OffsetReferential, OffsetType, PreTokenizer, Tokenizer,
};

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

#[cfg(not(target_arch = "wasm32"))]
const MIN_PARALLEL_BYTES: usize = 8192;
const MIN_CHUNK_BYTES: usize = 2048;
const TARGET_CHUNK_BYTES: usize = 12288;

type ChunkOut = (Vec<u32>, Vec<(usize, usize)>);

#[derive(Clone, Copy, PartialEq, Eq)]
enum NormKind {
    Identity,
    LocalAscii {
        has_replace: bool,
        ascii_identity: bool,
    },
    Unsupported,
}

/// Precomputed boundary and safety metadata for parallel chunking.
#[derive(Default)]
pub(crate) struct Plan {
    cuts: CutRule,
    norm_local: bool,
    norm_ascii_id: bool,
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
    fast_pre: Option<FastPre>,
    added_filter: ByteFilter,
    has_empty_added: bool,
}

impl Plan {
    pub(crate) fn new(tok: &Tokenizer) -> Self {
        let disabled = Self::default();
        if !model_ok(tok.get_model()) {
            return disabled;
        }
        let norm = tok.get_normalizer().map_or(NormKind::Identity, norm_kind);
        let (norm_local, has_replace, norm_ascii_id) = match norm {
            NormKind::Identity => (false, false, true),
            NormKind::LocalAscii {
                has_replace,
                ascii_identity,
            } => (true, has_replace, ascii_identity),
            NormKind::Unsupported => return disabled,
        };
        let Some(pre) = tok.get_pre_tokenizer() else {
            return disabled;
        };
        let cuts = cut_rule(pre);
        if !cuts.enabled() {
            return disabled;
        }
        let Some((special_ok, special_prefix, special_suffix)) = post_bounds(tok) else {
            return disabled;
        };
        let (mut raw_pats, mut norm_pats) = (Vec::new(), Vec::new());
        let (mut raw_max, mut norm_max) = (0usize, 0usize);
        let (mut any_lstrip, mut any_rstrip, mut clean_edges) = (false, false, true);
        let mut has_empty_added = false;
        for t in tok.get_added_tokens_decoder().values() {
            if t.content.is_empty() {
                has_empty_added = true;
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
        let added_filter =
            ByteFilter::from_patterns(raw_pats.iter().chain(norm_pats.iter()).map(String::as_str));
        Self {
            cuts,
            norm_local,
            norm_ascii_id,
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
            fast_pre: FastPre::detect(pre),
            added_filter,
            has_empty_added,
        }
    }

    pub(crate) fn has_fast_pre(&self) -> bool {
        self.fast_pre.is_some()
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

    fn encode_single(
        &self,
        tok: &Tokenizer,
        text: &str,
        safe_barriers: &HashMap<u32, usize>,
        byte_base: usize,
        tok_base: usize,
    ) -> Result<ChunkOut, Error> {
        if self.fast_pre.is_none() {
            return encode_serial(tok, text, safe_barriers, byte_base, tok_base);
        }
        let mut scratch = Scratch::new();
        let (ids, mut barriers) =
            self.encode_chunk(tok, text, safe_barriers, byte_base, &mut scratch)?;
        if tok_base > 0 {
            for (_, idx) in &mut barriers {
                *idx += tok_base;
            }
        }
        Ok((ids, barriers))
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
            return self.encode_single(tok, text, safe_barriers, byte_base, tok_base);
        }
        self.encode_chunks(tok, text, safe_barriers, byte_base, tok_base, None)
    }

    /// Encodes `text` with the tokenizer's post-processor special tokens.
    pub(crate) fn encode_special(&self, tok: &Tokenizer, text: &str) -> Result<Vec<u32>, Error> {
        if !self.special_ok || (!self.should_parallel(text.len()) && self.fast_pre.is_none()) {
            return Ok(tok.encode(text, true)?.get_ids().to_vec());
        }
        let empty = HashMap::new();
        let (mut ids, _) = if self.should_parallel(text.len()) {
            self.encode_chunks(tok, text, &empty, 0, 0, None)?
        } else {
            let mut scratch = Scratch::new();
            self.encode_chunk(tok, text, &empty, 0, &mut scratch)?
        };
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
            return self.encode_single(tok, text, safe_barriers, byte_base, tok_base);
        }
        let ranges: Vec<(usize, usize)> = cuts.windows(2).map(|w| (w[0], w[1])).collect();
        #[cfg(not(target_arch = "wasm32"))]
        let parts: Vec<ChunkOut> = ranges
            .par_iter()
            .map_init(Scratch::new, |scratch, &(a, b)| {
                self.encode_chunk(tok, &text[a..b], safe_barriers, byte_base + a, scratch)
            })
            .collect::<Result<Vec<_>, _>>()?;
        #[cfg(target_arch = "wasm32")]
        let parts: Vec<ChunkOut> = {
            let mut scratch = Scratch::new();
            ranges
                .iter()
                .map(|&(a, b)| {
                    self.encode_chunk(tok, &text[a..b], safe_barriers, byte_base + a, &mut scratch)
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

    fn skip_added(&self, chunk: &str) -> bool {
        if self.has_empty_added || (self.norm_local && !(self.norm_ascii_id && chunk.is_ascii())) {
            return false;
        }
        if !self.added_filter.any_in(chunk.as_bytes()) {
            return true;
        }
        !self.raw_ac.as_ref().is_some_and(|ac| ac.is_match(chunk))
            && !self.norm_ac.as_ref().is_some_and(|ac| ac.is_match(chunk))
    }

    fn encode_chunk(
        &self,
        tok: &Tokenizer,
        chunk: &str,
        safe_barriers: &HashMap<u32, usize>,
        chunk_base: usize,
        scratch: &mut Scratch,
    ) -> Result<ChunkOut, Error> {
        if let Some(fast) = self.fast_pre {
            return self.encode_fast(tok, fast, chunk, safe_barriers, chunk_base, scratch);
        }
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
                if !emit_pretoks(
                    ts,
                    chunk_base + orig.0,
                    orig.1 > orig.0,
                    safe_barriers,
                    track,
                    self.direct_barriers,
                    &mut ids,
                    &mut barriers,
                ) {
                    return encode_serial(tok, chunk, safe_barriers, chunk_base, 0);
                }
                continue;
            }
            if !scratch.emit_piece(
                model,
                piece,
                false,
                chunk_base + orig.0,
                orig.1 > orig.0,
                safe_barriers,
                track,
                self.direct_barriers,
                &mut ids,
                &mut barriers,
            )? {
                return encode_serial(tok, chunk, safe_barriers, chunk_base, 0);
            }
        }
        Ok((ids, barriers))
    }

    fn encode_fast(
        &self,
        tok: &Tokenizer,
        fast: FastPre,
        chunk: &str,
        safe_barriers: &HashMap<u32, usize>,
        chunk_base: usize,
        scratch: &mut Scratch,
    ) -> Result<ChunkOut, Error> {
        let mut ids = Vec::with_capacity(chunk.len() / 4 + 16);
        let mut barriers = Vec::new();
        if self.skip_added(chunk) {
            let ok = fast.encode_segment(
                tok,
                chunk,
                chunk_base,
                safe_barriers,
                self.direct_barriers,
                false,
                &mut ids,
                &mut barriers,
                scratch,
            )?;
            if !ok {
                return encode_serial(tok, chunk, safe_barriers, chunk_base, 0);
            }
            return Ok((ids, barriers));
        }
        let pts = tok
            .get_added_vocabulary()
            .extract_and_normalize(tok.get_normalizer(), chunk);
        let track = !safe_barriers.is_empty();
        for (seg, orig, toks) in pts.get_splits(OffsetReferential::Original, OffsetType::Byte) {
            if let Some(ts) = toks {
                if !emit_pretoks(
                    ts,
                    chunk_base + orig.0,
                    orig.1 > orig.0,
                    safe_barriers,
                    track,
                    self.direct_barriers,
                    &mut ids,
                    &mut barriers,
                ) {
                    return encode_serial(tok, chunk, safe_barriers, chunk_base, 0);
                }
                continue;
            }
            let ok = fast.encode_segment(
                tok,
                seg,
                chunk_base + orig.0,
                safe_barriers,
                self.direct_barriers,
                self.norm_local,
                &mut ids,
                &mut barriers,
                scratch,
            )?;
            if !ok {
                return encode_serial(tok, chunk, safe_barriers, chunk_base, 0);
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
            let mut ascii_identity = true;
            for step in seq.as_ref() {
                match norm_kind(step) {
                    NormKind::Identity => {}
                    NormKind::LocalAscii {
                        has_replace: r,
                        ascii_identity: a,
                    } => {
                        local = true;
                        has_replace |= r;
                        ascii_identity &= a;
                    }
                    NormKind::Unsupported => return NormKind::Unsupported,
                }
            }
            if local {
                NormKind::LocalAscii {
                    has_replace,
                    ascii_identity,
                }
            } else {
                NormKind::Identity
            }
        }
        NormalizerWrapper::NFC(_)
        | NormalizerWrapper::NFD(_)
        | NormalizerWrapper::NFKC(_)
        | NormalizerWrapper::NFKD(_) => NormKind::LocalAscii {
            has_replace: false,
            ascii_identity: true,
        },
        NormalizerWrapper::Lowercase(_) => NormKind::LocalAscii {
            has_replace: false,
            ascii_identity: false,
        },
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
                NormKind::LocalAscii {
                    has_replace: true,
                    ascii_identity: true,
                }
            } else {
                NormKind::Unsupported
            }
        }
        _ => NormKind::Unsupported,
    }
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
