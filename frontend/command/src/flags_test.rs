//! Recipe settings as serve flags.

use crate::recipe_test::SAMPLE;
use std::path::Path;
use tessera_recipe::{REMOTE_ALLOW, REMOTE_CHECKED, REMOTE_EXTRA, Recipe};

/// A recipe `mtp = "auto"` reaches `--mtp` as a valid value.
#[test]
fn mtp_auto_parses() {
    let text = SAMPLE.replace("mtp = 3", "mtp = \"auto\"");
    let recipe = Recipe::parse(&text, Path::new("/demo/recipe.toml")).unwrap();
    let flags = recipe.flags();
    let (flag, value) = flags.iter().find(|(f, _)| f == "--mtp").unwrap();
    let mut o = tessera_serve::start::Options::default();
    assert!(o.flag(flag, value.clone().unwrap()).is_some());
    assert!(o.flag("--mtp", "0".into()).is_none());
    assert!(o.flag("--mtp", "bogus".into()).is_none());
}

/// Every serve flag must be classified for remote recipes.
#[test]
fn remote_flags_classified() {
    use std::collections::BTreeSet;
    use tessera_serve::{ranks, start};
    let loc: BTreeSet<&str> = "also api_key api_key_file asr bounded_kv_pool clip codec_path \
        cors_origin dense_overlay diarizer group head host join_timeout kernel_cache lora max_body mentat \
        mentat_shape no_warm overlay peer_port peers port port_file rank ranks recall_embed recall_lru_mb \
        recall_max_chars recall_store recall_tier recall_top_k ring script tclass \
        trust_chat_template tts tune vad verbs verbs_pair warm_buckets"
        .split_whitespace()
        .collect();
    let allow: BTreeSet<&str> = REMOTE_ALLOW.iter().copied().collect();
    let chk: BTreeSet<&str> = REMOTE_CHECKED.iter().copied().collect();
    assert!(allow.is_disjoint(&chk) && allow.is_disjoint(&loc) && chk.is_disjoint(&loc));
    let mut known: BTreeSet<String> = tessera_serve::task::SERVE_ENTRIES
        .iter()
        .flat_map(|e| e.flags)
        .map(|f| f.name.trim_start_matches("--").replace('-', "_"))
        .collect();
    let text = format!("{} {}", start::flags(), ranks::FLAGS);
    for t in text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '-')) {
        if let Some(n) = t.strip_prefix("--").filter(|n| !n.is_empty()) {
            known.insert(n.replace('-', "_"));
        }
    }
    let ok = |s: &str| allow.contains(s) || chk.contains(s) || loc.contains(s);
    for s in &known {
        assert!(ok(s), "unclassified `{s}`");
    }
    for list in [REMOTE_ALLOW, REMOTE_CHECKED, REMOTE_EXTRA] {
        assert!(list.iter().all(|s| known.contains(*s)));
    }
}
