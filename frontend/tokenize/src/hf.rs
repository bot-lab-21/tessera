//! Hugging Face `tokenizer.json` files, through the `tokenizers` crate.

use super::Error;
use super::parallel::Plan;
use super::prefix_cache::PrefixCache;
use super::tekken;
use super::tiktoken;
use serde_json::{Map, Value, json};
use std::fs;
use std::path::Path;
use tokenizers::SplitDelimiterBehavior;
use tokenizers::normalizers::{NormalizerWrapper, Replace, Sequence as Normalizers};
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::pre_tokenizers::sequence::Sequence as PreTokenizers;
use tokenizers::pre_tokenizers::split::Split;

const QWEN2_SPLIT: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|",
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

/// Tokenizer, marked twin, prefix cache, Tekken start, space marker, plan.
pub struct Hf(
    tokenizers::Tokenizer,
    Option<Box<(tokenizers::Tokenizer, Plan)>>,
    PrefixCache,
    Option<u32>,
    Option<char>,
    Plan,
);

/// The steps of a tokenizer `part`, from its `key` list.
fn steps(part: impl serde::Serialize, key: &str) -> Option<Vec<Value>> {
    let part = serde_json::to_value(part).ok()?;
    Some(match part.get(key).and_then(Value::as_array) {
        Some(all) => all.clone(),
        None => vec![part],
    })
}

/// The piece marker of a leading space that decoding strips.
fn space_marker(tok: &tokenizers::Tokenizer) -> Option<char> {
    let pre = steps(tok.get_pre_tokenizer(), "pretokenizers")?;
    if let Some(meta) = pre.iter().find(|p| p["type"] == "Metaspace") {
        return meta["replacement"].as_str()?.chars().next();
    }
    // Llama files prepend the marker, then decode strips its space.
    let norm = steps(tok.get_normalizer(), "normalizers")?;
    let mark = norm.iter().find(|n| n["type"] == "Prepend")?["prepend"].as_str()?;
    let dec = steps(tok.get_decoder(), "decoders")?;
    let (first, rest) = dec.split_first()?;
    let (last, middle) = rest.split_last()?;
    let keeps = |d: &Value| d["type"] == "ByteFallback" || d["type"] == "Fuse";
    let strips = first["type"] == "Replace"
        && first["pattern"]["String"] == mark
        && first["content"] == " "
        && middle.iter().all(keeps)
        && last["type"] == "Strip"
        && last["content"] == " "
        && last["start"].as_u64() >= Some(1);
    let one = mark.chars().count() == 1;
    mark.chars().next().filter(|_| strips && one)
}

impl Hf {
    pub fn open(path: &Path) -> Result<Self, Error> {
        Self::wrap(tokenizers::Tokenizer::from_file(path)?)
    }

    /// `tok` without the truncation and padding a file may store.
    fn wrap(mut tok: tokenizers::Tokenizer) -> Result<Self, Error> {
        // transformers sets both per call and ignores the stored values.
        tok.with_truncation(None)?;
        tok.with_padding(None);
        let cache = PrefixCache::new(&tok);
        let marker = space_marker(&tok);
        let plan = Plan::new(&tok);
        Ok(Self(tok, None, cache, None, marker, plan))
    }

    /// Loads a tokenizer, rank, or vocabulary file.
    pub fn open_dir(dir: &Path) -> Result<Self, Error> {
        let fast = dir.join("tokenizer.json");
        if fast.is_file() {
            return Self::open(&fast);
        }
        let compat = dir.join("tokenizer-compat").join("tokenizer.json");
        if compat.is_file() {
            return Self::open(&compat);
        }
        if dir.join(tiktoken::FILE).is_file() {
            return Self::from_json(&serde_json::to_vec(&tiktoken::document(dir)?)?);
        }
        if dir.join(tekken::FILE).is_file() {
            let mut hf = Self::from_json(&serde_json::to_vec(&tekken::document(dir)?)?)?;
            hf.3 = hf.id(tekken::START);
            return Ok(hf);
        }
        let vocab_path = dir.join("vocab.json");
        let merges_path = dir.join("merges.txt");
        if !vocab_path.is_file() || !merges_path.is_file() {
            return Self::open(&fast);
        }
        let vocab: Value = serde_json::from_str(&fs::read_to_string(&vocab_path)?)?;
        let merges_raw = fs::read_to_string(&merges_path)?;
        let mut merges = Vec::new();
        for line in merges_raw.lines() {
            if line.is_empty() || line.starts_with("#version:") {
                continue;
            }
            if let Some((a, b)) = line.split_once(' ') {
                merges.push(json!([a, b]));
            }
        }
        let cfg_path = dir.join("tokenizer_config.json");
        let cfg: Value = if cfg_path.is_file() {
            serde_json::from_str(&fs::read_to_string(&cfg_path)?)?
        } else {
            Value::Object(Map::new())
        };
        let add_prefix = cfg["add_prefix_space"].as_bool().unwrap_or(false);
        let mut added = Vec::new();
        if let Some(dec) = cfg["added_tokens_decoder"].as_object() {
            let mut entries: Vec<(u64, &Value)> = Vec::with_capacity(dec.len());
            for (k, v) in dec {
                if let Ok(id) = k.parse::<u64>() {
                    entries.push((id, v));
                }
            }
            entries.sort_by_key(|(id, _)| *id);
            for (id, v) in entries {
                added.push(json!({
                    "id": id,
                    "content": v["content"].as_str().unwrap_or_default(),
                    "single_word": v["single_word"].as_bool().unwrap_or(false),
                    "lstrip": v["lstrip"].as_bool().unwrap_or(false),
                    "rstrip": v["rstrip"].as_bool().unwrap_or(false),
                    "normalized": v["normalized"].as_bool().unwrap_or(false),
                    "special": v["special"].as_bool().unwrap_or(false),
                }));
            }
        }
        let byte_level = json!({
            "type": "ByteLevel",
            "add_prefix_space": add_prefix,
            "trim_offsets": false,
            "use_regex": false,
        });
        let doc = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added,
            "normalizer": { "type": "NFC" },
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": { "Regex": QWEN2_SPLIT },
                        "behavior": "Isolated",
                        "invert": false,
                    },
                    byte_level,
                ],
            },
            "post_processor": byte_level,
            "decoder": byte_level,
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": "",
                "end_of_word_suffix": "",
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": merges,
            },
        });
        Self::from_json(&serde_json::to_vec(&doc)?)
    }

    /// A `tokenizer.json` held in memory.
    pub fn from_json(bytes: &[u8]) -> Result<Self, Error> {
        Self::wrap(tokenizers::Tokenizer::from_bytes(bytes)?)
    }

    /// Ids of `text`: added tokens match, none are added.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.2.encode(&self.0, &self.5, false, text)
    }

    /// Ids of `text` with the special tokens the file adds.
    pub fn encode_special(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.5.encode_special(&self.0, text)
    }

    /// Ids of a raw prompt, with the file's special tokens.
    pub fn encode_prompt(&self, text: &str) -> Result<Vec<u32>, Error> {
        let mut ids = self.encode_special(text)?;
        if let Some(start) = self.3
            && ids.first() != Some(&start)
        {
            ids.insert(0, start);
        }
        Ok(ids)
    }

    /// Adds a twin reading prompt marks for `encode_marked`.
    pub fn read_marks(&mut self, plain: char, edge: char) -> Result<(), Error> {
        // Only non-normalized added tokens match before the normalizer.
        if self
            .0
            .get_added_tokens_decoder()
            .values()
            .any(|t| t.normalized)
        {
            return Err("prompt marks need non-normalized added tokens".into());
        }
        // The twin drops `plain` and splits at `edge`.
        let mut twin = self.0.clone();
        let drop = NormalizerWrapper::from(Replace::new(plain.to_string(), "")?);
        let normalizer = match twin.get_normalizer() {
            Some(old) => Normalizers::new(vec![drop, old.clone()]).into(),
            None => drop,
        };
        let split = Split::new(edge.to_string(), SplitDelimiterBehavior::Removed, false)?;
        let split = PreTokenizerWrapper::from(split);
        let pre = match twin.get_pre_tokenizer() {
            Some(old) => PreTokenizers::new(vec![split, old.clone()]).into(),
            None => split,
        };
        twin.with_normalizer(Some(normalizer));
        twin.with_pre_tokenizer(Some(pre));
        self.2.verify_tokenizer(&twin);
        let plan = Plan::new(&twin);
        self.1 = Some(Box::new((twin, plan)));
        Ok(())
    }

    /// Ids of a marked prompt, through any twin.
    pub fn encode_marked(&self, text: &str) -> Result<Vec<u32>, Error> {
        let (tokenizer, plan, marked) = match self.1.as_deref() {
            Some((twin, plan)) => (twin, plan, true),
            None => (&self.0, &self.5, false),
        };
        self.2.encode(tokenizer, plan, marked, text)
    }

    /// The text of every added token.
    pub fn added(&self) -> Vec<String> {
        let mut added: Vec<_> = self.0.get_added_tokens_decoder().into_iter().collect();
        added.sort_unstable_by_key(|(id, _)| *id);
        added.into_iter().map(|(_, t)| t.content).collect()
    }

    /// The id of one token, such as `<|endoftext|>`.
    pub fn id(&self, token: &str) -> Option<u32> {
        self.0.token_to_id(token)
    }

    /// The raw vocabulary piece for `id`, if present.
    pub fn piece(&self, id: u32) -> Option<String> {
        self.0.id_to_token(id)
    }

    /// The text of `ids`, minus special tokens. Empty if unknown.
    pub fn decode(&self, ids: &[u32]) -> String {
        self.0.decode(ids, true).unwrap_or_default()
    }

    /// The text of `ids`, keeping special tokens.
    pub fn decode_raw(&self, ids: &[u32]) -> String {
        self.0.decode(ids, false).unwrap_or_default()
    }

    /// `text` of `id` with the leading spaces decoding stripped.
    fn spaced(&self, id: u32, text: String) -> String {
        let Some(mark) = self.4 else {
            return text;
        };
        let lead = |p: String| p.chars().take_while(|&c| c == mark).count();
        let marks = self.piece(id).map_or(0, lead);
        let kept = text.chars().take_while(|&c| c == ' ').count();
        " ".repeat(marks.saturating_sub(kept)) + &text
    }

    /// Text and bytes of token `id`. Bytes keep partial characters.
    pub fn token_text(&self, id: u32) -> (String, Vec<u8>) {
        let text = self.spaced(id, self.decode_raw(&[id]));
        let Some(piece) = text.contains('\u{fffd}').then(|| self.piece(id)).flatten() else {
            return (text.clone(), text.into_bytes());
        };
        // A byte fallback piece reads `<0xNN>`.
        if let Some(hex) = piece.strip_prefix("<0x").and_then(|p| p.strip_suffix('>'))
            && let Ok(byte) = u8::from_str_radix(hex, 16)
        {
            return (text, vec![byte]);
        }
        // A byte-level piece spells each byte as one letter.
        let letters = tiktoken::letters();
        let byte = |c: char| letters.iter().position(|&l| l == c).map(|b| b as u8);
        let bytes: Option<Vec<u8>> = piece.chars().map(byte).collect();
        let bytes = bytes.unwrap_or_else(|| text.as_bytes().to_vec());
        (text, bytes)
    }

    /// Each id whose text passes `keep`. Special tokens are empty.
    pub fn matching(&self, keep: impl Fn(&str) -> bool) -> Vec<u32> {
        let mut out = Vec::new();
        for id in 0..self.0.get_vocab_size(true) as u32 {
            if keep(&self.decode(&[id])) {
                out.push(id);
            }
        }
        out
    }

    /// The tokenizer as `tokenizer.json` text.
    pub fn json(&self) -> Result<String, Error> {
        self.0.to_string(false)
    }

    /// Ids made only of ASCII digits.
    pub fn digits(&self) -> Vec<u32> {
        self.matching(|t| !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit()))
    }

    /// Normalizes every token id for compressed Engram n-gram hashing.
    pub fn compressed_vocab(&self) -> Result<(Vec<i32>, usize), Error> {
        use std::collections::HashMap;
        use tokenizers::normalizers::replace::ReplacePattern;
        use tokenizers::normalizers::{Lowercase, NFD, NFKC, Strip, StripAccents};
        use tokenizers::{NormalizedString, Normalizer};
        let sentinel = "\u{e000}";
        let norm = Normalizers::new(vec![
            NormalizerWrapper::from(NFKC),
            NormalizerWrapper::from(NFD),
            NormalizerWrapper::from(StripAccents),
            NormalizerWrapper::from(Lowercase),
            NormalizerWrapper::from(Replace::new(
                ReplacePattern::Regex(r"[ \t\r\n]+".into()),
                " ",
            )?),
            NormalizerWrapper::from(Replace::new(
                ReplacePattern::Regex(r"^ $".into()),
                sentinel,
            )?),
            NormalizerWrapper::from(Strip::new(true, true)),
            NormalizerWrapper::from(Replace::new(sentinel, " ")?),
        ]);
        let vocab = self.0.get_vocab_size(true);
        let mut keys: HashMap<String, i32> = HashMap::new();
        let mut out = Vec::with_capacity(vocab);
        for id in 0..vocab {
            let text = self.0.decode(&[id as u32], false)?;
            let key = if text.contains('\u{fffd}') {
                self.0.id_to_token(id as u32).unwrap_or_default()
            } else {
                let mut ns = NormalizedString::from(text.as_str());
                norm.normalize(&mut ns)?;
                let s = ns.get();
                if s.is_empty() { text } else { s.to_string() }
            };
            let next = keys.len() as i32;
            let mapped = *keys.entry(key).or_insert(next);
            out.push(mapped);
        }
        Ok((out, keys.len()))
    }
}
