//! Incremental prefix cache for multi-turn chat tokenization.

use super::Error;
use super::parallel::Plan;
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use tokenizers::normalizers::NormalizerWrapper;

const MIN_CACHE_BYTES: usize = 2048;
const MIN_PREFIX_BYTES: usize = 512;
const MAX_ENTRIES: usize = 16;
const MAX_CACHE_BYTES: usize = 16 * 1024 * 1024;

type Encoded = (Vec<u32>, Vec<(usize, usize)>);

struct Entry {
    marked: bool,
    text: String,
    ids: Vec<u32>,
    /// `(byte_start, tok_idx)` for each safe barrier token in `text`.
    barriers: Vec<(usize, usize)>,
    bytes: usize,
}

pub(crate) struct Hit {
    pub(crate) cut: usize,
    barrier_id: u32,
    lcp: usize,
    hit_len: usize,
    prefix_ids: Vec<u32>,
    prefix_barriers: Vec<(usize, usize)>,
}

/// Bounded LRU prefix cache shared across threads via `Hf`.
pub(crate) struct PrefixCache {
    /// Byte length of each safe barrier token.
    safe_barriers: HashMap<u32, usize>,
    /// Shortest safe barrier matched in raw and normalized text.
    sample_barriers: [Option<String>; 2],
    entries: Mutex<Vec<Entry>>,
}

impl PrefixCache {
    pub(crate) fn new(tokenizer: &tokenizers::Tokenizer) -> Self {
        let mut safe_barriers = HashMap::new();
        let mut sample_barriers = [None::<String>, None];
        let identity = tokenizer.get_normalizer().is_none_or(is_identity);
        let added = tokenizer.get_added_tokens_decoder();
        // A longer token around a barrier could cross the cut.
        let text = || added.values().map(|t| t.content.as_str());
        let firsts: HashSet<char> = text().filter_map(|s| s.chars().next()).collect();
        let tails: Vec<&str> = text()
            .flat_map(|s| s.char_indices().skip(1).map(move |(at, c)| (&s[at..], c)))
            .filter_map(|(tail, c)| firsts.contains(&c).then_some(tail))
            .collect();
        for (&id, tok) in &added {
            if (identity || !tok.normalized)
                && !tok.lstrip
                && !tok.rstrip
                && !tok.single_word
                && !tok.content.is_empty()
                && !tails.iter().any(|tail| tail.starts_with(&tok.content))
            {
                safe_barriers.insert(id, tok.content.len());
                let sample = &mut sample_barriers[usize::from(tok.normalized)];
                if sample
                    .as_ref()
                    .is_none_or(|cur| tok.content.len() < cur.len())
                {
                    *sample = Some(tok.content.clone());
                }
            }
        }
        let mut cache = Self {
            safe_barriers,
            sample_barriers,
            entries: Mutex::new(Vec::new()),
        };
        cache.verify_tokenizer(tokenizer);
        cache
    }

    /// Re-verifies barrier independence on a marked twin tokenizer.
    pub(crate) fn verify_tokenizer(&mut self, tokenizer: &tokenizers::Tokenizer) {
        let plain = probe_word(tokenizer);
        let barriers = self.sample_barriers.iter().flatten();
        for (barrier, sep) in barriers.flat_map(|b| [(b, ""), (b, " ")]) {
            let prefix = format!("{plain}{sep}");
            let tail = format!("{barrier}{sep}{plain}");
            let full = format!("{prefix}{tail}");
            let (Ok(e_full), Ok(e_pre), Ok(e_tail)) = (
                tokenizer.encode(full.as_str(), false),
                tokenizer.encode(prefix.as_str(), false),
                tokenizer.encode(tail.as_str(), false),
            ) else {
                continue;
            };
            let mut combined = e_pre.get_ids().to_vec();
            combined.extend_from_slice(e_tail.get_ids());
            if combined != e_full.get_ids() {
                self.safe_barriers.clear();
                return;
            }
        }
    }

    pub(crate) fn encode(
        &self,
        tokenizer: &tokenizers::Tokenizer,
        plan: &Plan,
        marked: bool,
        text: &str,
    ) -> Result<Vec<u32>, Error> {
        if text.len() < MIN_CACHE_BYTES {
            if plan.has_fast_pre() {
                let empty = HashMap::new();
                return Ok(plan.encode(tokenizer, text, &empty, 0, 0)?.0);
            }
            return Ok(tokenizer.encode(text, false)?.get_ids().to_vec());
        }
        if self.safe_barriers.is_empty() {
            return Ok(plan.encode(tokenizer, text, &self.safe_barriers, 0, 0)?.0);
        }
        if let Some(exact) = self.lookup_exact(marked, text) {
            return Ok(exact);
        }
        if let Some(hit) = self.lookup_prefix(marked, text)
            && let Some((ids, barriers)) = self.encode_suffix(tokenizer, plan, text, &hit)?
        {
            self.store(
                marked,
                text,
                &ids,
                barriers,
                Some((hit.cut, hit.lcp, hit.hit_len)),
            );
            return Ok(ids);
        }
        let (ids, barriers) = plan.encode(tokenizer, text, &self.safe_barriers, 0, 0)?;
        self.store(marked, text, &ids, barriers, None);
        Ok(ids)
    }

    fn lookup_exact(&self, marked: bool, text: &str) -> Option<Vec<u32>> {
        let mut entries = self.entries.lock().ok()?;
        let pos = entries
            .iter()
            .position(|e| e.marked == marked && e.text == text)?;
        let entry = entries.remove(pos);
        let ids = entry.ids.clone();
        entries.insert(0, entry);
        Some(ids)
    }

    pub(crate) fn lookup_prefix(&self, marked: bool, text: &str) -> Option<Hit> {
        let entries = self.entries.lock().ok()?;
        let mut best: Option<(usize, usize)> = None;
        for (idx, e) in entries.iter().enumerate() {
            if e.marked != marked {
                continue;
            }
            let lcp = common_prefix_bytes(e.text.as_bytes(), text.as_bytes());
            if lcp >= MIN_PREFIX_BYTES && best.is_none_or(|(_, bl)| lcp > bl) {
                best = Some((idx, lcp));
            }
        }
        let (idx, lcp) = best?;
        let e = &entries[idx];
        let part = e.barriers.partition_point(|&(byte, _)| byte < lcp);
        for bi in (0..part).rev() {
            let (b_byte, b_tok) = e.barriers[bi];
            let whole = b_byte + self.safe_barriers[&e.ids[b_tok]] <= lcp;
            if whole && b_tok > 0 && b_byte >= MIN_PREFIX_BYTES {
                return Some(Hit {
                    cut: b_byte,
                    barrier_id: e.ids[b_tok],
                    lcp,
                    hit_len: e.text.len(),
                    prefix_ids: e.ids[..b_tok].to_vec(),
                    prefix_barriers: e.barriers[..bi].to_vec(),
                });
            }
        }
        None
    }

    fn encode_suffix(
        &self,
        tokenizer: &tokenizers::Tokenizer,
        plan: &Plan,
        text: &str,
        hit: &Hit,
    ) -> Result<Option<Encoded>, Error> {
        let (tail_ids, tail_barriers) = plan.encode(
            tokenizer,
            &text[hit.cut..],
            &self.safe_barriers,
            hit.cut,
            hit.prefix_ids.len(),
        )?;
        if tail_ids.first().copied() != Some(hit.barrier_id) {
            return Ok(None);
        }
        let mut ids = Vec::with_capacity(hit.prefix_ids.len() + tail_ids.len());
        ids.extend_from_slice(&hit.prefix_ids);
        ids.extend_from_slice(&tail_ids);
        let mut barriers = hit.prefix_barriers.clone();
        barriers.extend(tail_barriers);
        Ok(Some((ids, barriers)))
    }

    fn store(
        &self,
        marked: bool,
        text: &str,
        ids: &[u32],
        barriers: Vec<(usize, usize)>,
        replace_hint: Option<(usize, usize, usize)>,
    ) {
        let Ok(mut entries) = self.entries.lock() else {
            return;
        };
        let bytes = text.len() + ids.len() * 4 + barriers.len() * 16;
        if bytes > MAX_CACHE_BYTES {
            return;
        }
        // Update matching conversation slot in place to prevent lane thrash.
        if let Some((cut, lcp, hit_len)) = replace_hint
            && lcp * 4 >= hit_len * 3
            && let Some(pos) = entries.iter().position(|e| {
                e.marked == marked
                    && e.text.len() == hit_len
                    && e.text.as_bytes().get(..cut) == text.as_bytes().get(..cut)
            })
        {
            entries.remove(pos);
        }
        entries.insert(
            0,
            Entry {
                marked,
                text: text.to_owned(),
                ids: ids.to_vec(),
                barriers,
                bytes,
            },
        );
        let mut total: usize = entries.iter().map(|e| e.bytes).sum();
        while entries.len() > MAX_ENTRIES || (total > MAX_CACHE_BYTES && entries.len() > 1) {
            if let Some(old) = entries.pop() {
                total = total.saturating_sub(old.bytes);
            }
        }
    }
}

/// Whether the normalizer leaves every text unchanged.
fn is_identity(normalizer: &NormalizerWrapper) -> bool {
    match normalizer {
        NormalizerWrapper::Sequence(seq) => seq.as_ref().iter().all(is_identity),
        _ => false,
    }
}

fn probe_word(tokenizer: &tokenizers::Tokenizer) -> String {
    let added = tokenizer.get_added_tokens_decoder();
    let cap = tokenizer.get_vocab_size(false).min(512) as u32;
    for id in 0..cap {
        if added.contains_key(&id) {
            continue;
        }
        if let Ok(s) = tokenizer.decode(&[id], true)
            && !s.is_empty()
            && s.bytes().all(|b| b.is_ascii_alphanumeric())
        {
            return s;
        }
    }
    "a".to_owned()
}

fn common_prefix_bytes(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0;
    while i + 8 <= n && a[i..i + 8] == b[i..i + 8] {
        i += 8;
    }
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}
