use super::{hf::Hf, parallel::Plan, prefix_cache::PrefixCache};
use serde_json::{Value, json};

fn document(normalizer: Value, norm: bool, longer: &str) -> String {
    let tok = |id: u32, s: &str, norm: bool| {
        json!({"id": id, "content": s, "special": true, "normalized": norm,
            "single_word": false, "lstrip": false, "rstrip": false})
    };
    json!({
        "version": "1.0", "normalizer": normalizer, "pre_tokenizer": {"type": "Whitespace"},
        "added_tokens": [tok(8, "<|end|>", false), tok(11, "<|user|>", norm), tok(12, longer, norm)],
        "model": {"type": "BPE", "ignore_merges": false, "merges": [["a", "b"]],
            "vocab": {"a": 0, "b": 1, "ab": 2, "c": 3, "d": 4,
                "x": 5, "y": 6, "\u{FDD0}": 7, "é": 9, "中": 10}},
    }).to_string()
}

#[test]
fn prefix_cache_bit_exact() {
    let sys = "ab c d ".repeat(350);
    let [first, text] = ["<|end|>", "<a b"].map(|t| format!("{sys}<|user|>{t}"));
    for (norm, longer, cut) in [
        (Value::Null, "<|user|>x", Some(sys.len())),
        (
            json!({"type": "Sequence", "normalizers": []}),
            "<|user|>x",
            Some(sys.len()),
        ),
        (json!({"type": "Lowercase"}), "<|user|>x", None),
        (Value::Null, "d <|user|>x", None),
    ] {
        let tok = tokenizers::Tokenizer::from_bytes(document(norm, true, longer)).unwrap();
        let plan = Plan::new(&tok);
        let cache = PrefixCache::new(&tok);
        cache.encode(&tok, &plan, false, &first).unwrap();
        assert_eq!(cache.lookup_prefix(false, &text).map(|h| h.cut), cut);
        let fresh = tok.encode(text.as_str(), false).unwrap();
        assert_eq!(
            cache.encode(&tok, &plan, false, &text).unwrap(),
            fresh.get_ids()
        );
    }
    let raw = document(Value::Null, false, "<|user|>x");
    let open = || {
        let mut hf = Hf::from_json(raw.as_bytes()).unwrap();
        hf.read_marks('\u{FDD0}', '\u{FDD1}').unwrap();
        hf
    };
    let cached = open();
    let pfx = format!("{sys}<|end|><|user|>é中ab ");
    let [t1, t3] = ["a b", "d c ab"].map(|t| format!("{pfx}x y<|end|><|user|>{t}"));
    for p in [&t1, &t1, &format!("{t1}<|end|><|user|>c d é中 ab"), &t3] {
        assert_eq!(cached.encode(p).unwrap(), open().encode(p).unwrap());
    }
    let t4 = format!("{pfx}a\u{FDD1}b\u{FDD0}<|end|><|user|>x\u{FDD1}y");
    for p in [&t4, &format!("{t4}<|end|><|user|>ab")] {
        let fresh = open().encode_marked(p).unwrap();
        assert_eq!(cached.encode_marked(p).unwrap(), fresh);
    }
}
