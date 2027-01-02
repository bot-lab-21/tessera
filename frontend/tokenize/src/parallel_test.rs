use super::hf::Hf;
use super::parallel::{Plan, encode_serial};
use super::{tekken, tiktoken};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use tokenizers::normalizers::{NormalizerWrapper, Replace, Sequence as Normalizers};
use tokenizers::pre_tokenizers::{
    PreTokenizerWrapper, sequence::Sequence as PreTokenizers, split::Split,
};
use tokenizers::{SplitDelimiterBehavior, Tokenizer};

pub(super) const DS41_RE: &str = concat!(
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^"##,
    "\r\n",
    r"\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[",
    "\r\n",
    r"]*|\s*[",
    "\r\n",
    r"]+|\s+(?!\S)|\s+",
);

fn byte_vocab() -> (Value, Value) {
    let letters = tiktoken::letters();
    let mut vocab = Map::new();
    for (b, c) in letters.iter().enumerate() {
        vocab.insert(c.to_string(), json!(b));
    }
    let sym = |s: &str| -> String { s.bytes().map(|b| letters[b as usize]).collect() };
    let mut merges = Vec::new();
    for (idx, (a, b)) in [
        (" ", "a"),
        (" ", "b"),
        ("a", "b"),
        (" a", "b"),
        ("b", "c"),
        ("\r", "\n"),
        (".", "\n"),
        (" ", " "),
        ("  ", "  "),
        (" ", "\n"),
        ("\n", " "),
        ("\n ", "\n"),
        ("\n", "  "),
        ("\n  ", "\n"),
        ("\n", "    "),
        ("\n    ", "\n"),
        ("\n", "\t"),
        ("\n\t", "\n"),
        ("\n", "\x0b"),
        ("\n\x0b", "\n"),
        ("\n", "\x0c"),
        ("\n\x0c", "\n"),
        ("1", "2"),
    ]
    .into_iter()
    .enumerate()
    {
        let (la, lb) = (sym(a), sym(b));
        vocab.insert(format!("{la}{lb}"), json!(256 + idx));
        merges.push(json!([la, lb]));
    }
    vocab.insert("▁".into(), json!(290));
    (Value::Object(vocab), Value::Array(merges))
}

pub(super) fn build_doc(norm: Value, pre: Value, post: Value, added: Value) -> Vec<u8> {
    let (vocab, merges) = byte_vocab();
    json!({
        "version": "1.0", "added_tokens": added,
        "normalizer": norm, "pre_tokenizer": pre, "post_processor": post,
        "model": {"type": "BPE", "unk_token": "a", "vocab": vocab, "merges": merges},
    })
    .to_string()
    .into_bytes()
}

fn added_tok(id: u32, s: &str, l: bool, r: bool, sw: bool, norm: bool) -> Value {
    json!({"id": id, "content": s, "special": !norm,
        "lstrip": l, "rstrip": r, "single_word": sw, "normalized": norm})
}

pub(super) fn make_twin(base: &Tokenizer) -> Tokenizer {
    let mut twin = base.clone();
    let drop = NormalizerWrapper::from(Replace::new("\u{FDD0}", "").unwrap());
    let norm = match twin.get_normalizer() {
        Some(old) => Normalizers::new(vec![drop, old.clone()]).into(),
        None => drop,
    };
    let sp = PreTokenizerWrapper::from(
        Split::new("\u{FDD1}", SplitDelimiterBehavior::Removed, false).unwrap(),
    );
    let pre = match twin.get_pre_tokenizer() {
        Some(old) => PreTokenizers::new(vec![sp, old.clone()]).into(),
        None => sp,
    };
    twin.with_normalizer(Some(norm));
    twin.with_pre_tokenizer(Some(pre));
    twin
}

fn assert_parity(bytes: &[u8], text: &str, want_enabled: bool, marked: bool) {
    let tok = Tokenizer::from_bytes(bytes).unwrap();
    let plan = Plan::new(&tok);
    assert_eq!(plan.is_enabled(), want_enabled);
    if want_enabled {
        assert!(plan.find_cuts(&tok, text, Some(8)).len() > 2);
    }
    let barriers: HashMap<u32, usize> = tok
        .get_added_tokens_decoder()
        .into_iter()
        .map(|(id, t)| (id, t.content.len()))
        .collect();
    let ser = encode_serial(&tok, text, &barriers, 0, 0).unwrap();
    let par = plan
        .encode_chunks(&tok, text, &barriers, 0, 0, Some(8))
        .unwrap();
    assert_eq!(par, ser);
    let mut hf = Hf::from_json(bytes).unwrap();
    assert_eq!(hf.encode(text).unwrap(), ser.0);
    assert_eq!(
        hf.encode_special(text).unwrap(),
        tok.encode(text, true).unwrap().get_ids()
    );
    assert_eq!(
        hf.encode_prompt(text).unwrap(),
        tok.encode(text, true).unwrap().get_ids()
    );
    if marked {
        hf.read_marks('\u{FDD0}', '\u{FDD1}').unwrap();
        let m = text.replace("<|u|>", "<\u{FDD0}|u|>\u{FDD1}");
        let twin = make_twin(&tok);
        assert_eq!(
            hf.encode_marked(&m).unwrap(),
            twin.encode(m.as_str(), false).unwrap().get_ids()
        );
    }
}

#[test]
fn parallel_parity() {
    let bl = |add: bool, re: bool| {
        json!({"type": "ByteLevel",
        "add_prefix_space": add, "trim_offsets": false, "use_regex": re})
    };
    let sp = |re: &str| {
        json!({"type": "Split", "pattern": {"Regex": re},
        "behavior": "Isolated", "invert": false})
    };
    let ds41_pre = json!({"type": "Sequence", "pretokenizers": [
        sp(r"\p{N}{1,3}"), sp("[\u{4e00}-\u{9fa5}]+"), sp(DS41_RE), bl(false, false)]});
    let tek_pre =
        json!({"type": "Sequence", "pretokenizers": [sp(tekken::LINEAR), bl(false, false)]});
    let tpl = json!({"type": "TemplateProcessing",
        "single": [{"SpecialToken": {"id": "<|bos|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
        "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
        "special_tokens": {"<|bos|>": {"id": "<|bos|>", "ids": [300], "tokens": ["<|bos|>"]}}});
    let added = json!([
        added_tok(300, "<|bos|>", false, false, false, false),
        added_tok(301, "<|u|>", false, false, false, false),
        added_tok(302, "<|sp|>", true, true, false, false),
        added_tok(303, "word_sw", false, false, true, false),
        added_tok(304, "café", false, false, false, true),
    ]);
    let raw_added = json!([
        added_tok(300, "<|bos|>", false, false, false, false),
        added_tok(301, "<|u|>", false, false, false, false)
    ]);
    let body = "  ab bc.  \r\n\r\n  ab bc <|u|>   <|sp|>   word_sw xword_swy café cafe\u{0301} 中文12345 😀ab bc\n/slash\n \n  \n    \n        \n\t\n\x0b\n\x0c\n    def f(x):\n        return x\n  ab bc ";
    let big = body.repeat(360);
    let (n, a, r) = (Value::Null, added.clone(), raw_added);
    let seq = json!({"type": "Sequence", "normalizers": []});
    let nfc = json!({"type": "NFC"});
    let meta =
        json!({"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": true});
    let ws = json!({"type": "WhitespaceSplit"});
    let prep = json!({"type": "Prepend", "prepend": "▁"});
    let rep = json!({"type": "Replace", "pattern": {"String": " "}, "content": "▁"});
    for (norm, pre, post, ad, on, mk) in [
        (
            seq,
            ds41_pre.clone(),
            bl(true, true),
            a.clone(),
            true,
            false,
        ),
        (nfc, ds41_pre, tpl.clone(), a.clone(), true, false),
        (n.clone(), tek_pre, n.clone(), r.clone(), true, true),
        (
            n.clone(),
            bl(true, true),
            tpl.clone(),
            r.clone(),
            true,
            true,
        ),
        (n.clone(), meta, n.clone(), r.clone(), true, true),
        (n.clone(), ws, n.clone(), r.clone(), true, true),
        (prep, bl(false, true), n.clone(), r.clone(), false, false),
        (rep, sp(r"[a-z]+ [a-z]+"), n, r, false, false),
    ] {
        assert_parity(&build_doc(norm, pre, post, ad), &big, on, mk);
    }
    let doc = build_doc(Value::Null, bl(false, true), tpl, added);
    let (hf, fresh) = (
        Hf::from_json(&doc).unwrap(),
        Tokenizer::from_bytes(&doc).unwrap(),
    );
    let p1 = format!("{}<|u|>{}", body.repeat(200), body.repeat(200));
    let p2 = format!("{}<|u|>{}end", body.repeat(200), body.repeat(210));
    for p in [&p1, &p1, &p2] {
        assert_eq!(
            hf.encode(p).unwrap(),
            fresh.encode(p.as_str(), false).unwrap().get_ids()
        );
    }
}

fn check_replace_off(content: &str, sample: &str) {
    let pre = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true});
    let norm = json!({"type": "Replace", "pattern": {"String": "_"}, "content": content});
    let ad = json!([added_tok(301, "<|u|>", false, false, false, false)]);
    let doc = build_doc(norm, pre, Value::Null, ad);
    assert_parity(&doc, &sample.repeat(360), false, true);
}

#[test]
fn replace_ascii_nl() {
    check_replace_off("\n", "  ab_bc  _ \n_  ab_bc <|u|> _a_b_ ");
}

#[test]
fn replace_ascii_del() {
    check_replace_off("", "  a_b  _bc \n_a_b <|u|> _a_b_ ");
}

#[test]
fn byte_level_before_split() {
    let bl = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false});
    let sp = json!({"type": "Split", "pattern": {"Regex": DS41_RE}, "behavior": "Isolated", "invert": false});
    let pre = json!({"type": "Sequence", "pretokenizers": [bl, sp]});
    let doc = build_doc(Value::Null, pre, Value::Null, json!([]));
    assert_parity(&doc, &"a b \na\nb\n".repeat(2000), false, false);
}
