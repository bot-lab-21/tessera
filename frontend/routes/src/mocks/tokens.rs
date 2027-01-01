//! Tokens for `/tokenize`, `/detokenize` and prompts.
use tessera_tasks::Error;
use tessera_tasks::api::Tokens;
/// One id per character: its code point.
pub struct MockTokens;
impl Tokens for MockTokens {
    fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        Ok(text.chars().map(u32::from).collect())
    }
    fn decode(&self, ids: &[u32]) -> String {
        ids.iter().filter_map(|&id| char::from_u32(id)).collect()
    }
    /// Spells an id with no character as `<|id|>`.
    fn decode_raw(&self, ids: &[u32]) -> String {
        let spell = |id: u32| char::from_u32(id).map_or_else(|| format!("<|{id}|>"), String::from);
        ids.iter().map(|&id| spell(id)).collect()
    }
}

/// Tokens of a HuggingFace tokenizer directory.
pub struct HfTokens(pub tessera_tokenize::hf::Hf);

impl Tokens for HfTokens {
    fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.0.encode(text)
    }
    fn decode(&self, ids: &[u32]) -> String {
        self.0.decode(ids)
    }
    fn decode_raw(&self, ids: &[u32]) -> String {
        self.0.decode_raw(ids)
    }
}
