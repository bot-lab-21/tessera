use super::cuts::is_non_ascii;
use super::fast_pre::{ByteFilter, FastPre};
use super::hf::Hf;
use super::parallel::{Plan, encode_serial};
use super::parallel_test::{DS41_RE, build_doc, make_twin};
use super::tiktoken;
use serde_json::{Value, json};
use std::collections::HashMap;
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::{OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer, Tokenizer};

const QWEN35_RE: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|",
    r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

fn split_step(re: &str) -> Value {
    json!({"type": "Split", "pattern": {"Regex": re}, "behavior": "Isolated", "invert": false})
}

fn pipelines() -> (Value, Value) {
    let bl = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false});
    let ds41 = json!({"type": "Sequence", "pretokenizers": [
        split_step(r"\p{N}{1,3}"),
        split_step("[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+"),
        split_step(DS41_RE),
        bl.clone(),
    ]});
    let qwen = json!({"type": "Sequence", "pretokenizers": [split_step(QWEN35_RE), bl]});
    (ds41, qwen)
}

fn check_split(pre: &PreTokenizerWrapper, want: FastPre, letters: &[char; 256], sample: &str) {
    let mut fast_out = Vec::new();
    want.split_ascii(sample, &mut |off, piece| {
        let bl: String = piece.bytes().map(|b| letters[b as usize]).collect();
        fast_out.push((off, off + piece.len(), bl));
    });
    let mut pts = PreTokenizedString::from(sample);
    pre.pre_tokenize(&mut pts).unwrap();
    let ref_out: Vec<(usize, usize, String)> = pts
        .get_splits(OffsetReferential::Original, OffsetType::Byte)
        .into_iter()
        .map(|(p, (s, e), _)| (s, e, p.to_owned()))
        .collect();
    assert_eq!(fast_out, ref_out, "mismatch for {want:?} on {sample:?}");
}

#[test]
fn ascii_pairs_exact() {
    let (ds41_pre, qwen_pre) = pipelines();
    let letters = tiktoken::letters();
    for (pre_json, kind) in [(ds41_pre, FastPre::DeepSeekV41), (qwen_pre, FastPre::Qwen2)] {
        let doc = build_doc(Value::Null, pre_json, Value::Null, json!([]));
        let tok = Tokenizer::from_bytes(&doc).unwrap();
        let pre = tok.get_pre_tokenizer().unwrap();
        assert_eq!(FastPre::detect(pre), Some(kind));
        for a in 0u8..128 {
            let s = String::from_utf8(vec![a]).unwrap();
            check_split(pre, kind, &letters, &s);
        }
        let mut pair = [0u8; 2];
        for a in 0u8..128 {
            pair[0] = a;
            for b in 0u8..128 {
                pair[1] = b;
                check_split(pre, kind, &letters, std::str::from_utf8(&pair).unwrap());
            }
        }
    }
}

#[test]
fn fuzz_and_mixed() {
    let (ds41_pre, qwen_pre) = pipelines();
    let added = json!([
        {"id": 300, "content": "<|u|>", "special": true, "lstrip": false, "rstrip": false, "single_word": false, "normalized": false},
        {"id": 301, "content": "<|s|>", "special": true, "lstrip": true, "rstrip": true, "single_word": false, "normalized": false},
    ]);
    let pool = b"abAB019'stremldSTMLD !?.:/\\_-+*()[]{}@#\t\r\n\x0b\x0c\x00\x01\x7f";
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut fuzz = String::with_capacity(4096);
    for _ in 0..4096 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        fuzz.push(pool[(state >> 32) as usize % pool.len()] as char);
    }
    let mixed = format!(
        "{fuzz}\n日本語\u{3099}\u{309b}\u{30a0}\u{30fb}😀 cafe\u{0301} <|u|>  <|s|>  's 't 're 've 'm 'll 'd 'S 'RE\nfoo=12345; bar.baz\n"
    )
    .repeat(3);
    let barriers = HashMap::from([(300u32, 5usize)]);
    let letters = tiktoken::letters();
    for (norm, pre_json, kind) in [
        (Value::Null, ds41_pre.clone(), FastPre::DeepSeekV41),
        (json!({"type": "NFC"}), ds41_pre, FastPre::DeepSeekV41),
        (Value::Null, qwen_pre, FastPre::Qwen2),
    ] {
        let doc = build_doc(norm, pre_json, Value::Null, added.clone());
        let tok = Tokenizer::from_bytes(&doc).unwrap();
        check_split(tok.get_pre_tokenizer().unwrap(), kind, &letters, &fuzz);
        let plan = Plan::new(&tok);
        assert!(plan.has_fast_pre());
        assert_eq!(
            plan.encode_chunks(&tok, &mixed, &barriers, 0, 0, Some(6))
                .unwrap(),
            encode_serial(&tok, &mixed, &barriers, 0, 0).unwrap()
        );
        let mut hf = Hf::from_json(&doc).unwrap();
        assert_eq!(
            hf.encode(&mixed).unwrap(),
            tok.encode(mixed.as_str(), false).unwrap().get_ids()
        );
        hf.read_marks('\u{FDD0}', '\u{FDD1}').unwrap();
        let marked = mixed.replace("<|u|>", "<\u{FDD0}|u|>\u{FDD1}");
        let twin = make_twin(&tok);
        assert_eq!(
            hf.encode_marked(&marked).unwrap(),
            twin.encode(marked.as_str(), false).unwrap().get_ids()
        );
    }
    let filter = ByteFilter::from_patterns(["<|u|>", "<|s|>"].into_iter());
    assert!(filter.any_in(b"hello <|u|>"));
    assert!(!filter.any_in(b"hello world"));
}

#[test]
fn hyphen_class_rejected() {
    assert!(is_non_ascii("[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}]+"));
    assert!(is_non_ascii("[é]+"));
    for bad in ["[é-ê-ë]+", "[é--🦀]+", "[ê-é]+", "[é-]+", "[-é]+"] {
        assert!(!is_non_ascii(bad), "expected {bad} to be rejected");
    }
    let bl = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false});
    let pre_json = json!({"type": "Sequence", "pretokenizers": [
        split_step(r"\p{N}{1,3}"),
        split_step("[é-ê-ë]+"),
        split_step(DS41_RE),
        bl,
    ]});
    let mut doc: Value =
        serde_json::from_slice(&build_doc(Value::Null, pre_json, Value::Null, json!([]))).unwrap();
    doc["model"]["vocab"]["-a"] = json!(500);
    doc["model"]["merges"]
        .as_array_mut()
        .unwrap()
        .push(json!(["-", "a"]));
    let raw = serde_json::to_vec(&doc).unwrap();
    let tok = Tokenizer::from_bytes(&raw).unwrap();
    assert_eq!(FastPre::detect(tok.get_pre_tokenizer().unwrap()), None);
    let hf = Hf::from_json(&raw).unwrap();
    let want = tok.encode("-a", false).unwrap().get_ids().to_vec();
    assert_eq!(want, vec![45, 97]);
    assert_eq!(hf.encode("-a").unwrap(), want);
}
