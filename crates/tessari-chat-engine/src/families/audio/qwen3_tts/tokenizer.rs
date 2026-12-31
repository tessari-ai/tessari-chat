//! Qwen2 BPE text tokenizer and prompt tokenization from embedded sidecars.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::error::{Error, Result};

use super::prompts::TokenizedPrompt;
use super::Qwen3TtsConfig;

const QWEN2_TEMPLATE: &str = include_str!("../ace_step/fixtures/qwen2_bpe_template.json");

/// Qwen2 byte-level BPE tokenizer with Qwen3-TTS special token IDs verified.
#[derive(Debug)]
pub struct Qwen3Tokenizer {
    inner: tokenizers::Tokenizer,
    im_start: u32,
    im_end: u32,
}

fn weights_err(detail: impl Into<String>) -> Error {
    Error::WeightsInvalid {
        detail: detail.into(),
    }
}

fn added_tokens_from_config(tc: &Value) -> Result<BTreeMap<u32, (String, Value)>> {
    let obj = tc
        .as_object()
        .ok_or_else(|| weights_err("tokenizer_config.json must be a JSON object"))?;
    let mut by_id = BTreeMap::<u32, (String, Value)>::new();
    let mut seen_content = std::collections::BTreeSet::<String>::new();
    if let Some(atd) = obj.get("added_tokens_decoder").and_then(Value::as_object) {
        for (id_text, spec) in atd {
            let id = id_text
                .parse::<u32>()
                .map_err(|_| weights_err(format!("invalid added token id '{id_text}'")))?;
            let s_obj = spec
                .as_object()
                .ok_or_else(|| weights_err("added token spec must be an object"))?;
            let content = s_obj
                .get("content")
                .and_then(Value::as_str)
                .ok_or_else(|| weights_err("added token missing content string"))?;
            let mut entry = serde_json::Map::new();
            entry.insert("id".to_string(), Value::from(id));
            entry.insert("content".to_string(), Value::String(content.to_string()));
            for flag in ["single_word", "lstrip", "rstrip", "normalized", "special"] {
                let val = s_obj.get(flag).and_then(Value::as_bool).unwrap_or(false);
                entry.insert(flag.to_string(), Value::Bool(val));
            }
            if by_id
                .insert(id, (content.to_string(), Value::Object(entry)))
                .is_some()
            {
                return Err(weights_err(format!("duplicate added token id {id}")));
            }
            if !seen_content.insert(content.to_string()) {
                return Err(weights_err(format!(
                    "duplicate added token content '{content}'"
                )));
            }
        }
    }
    Ok(by_id)
}

impl Qwen3Tokenizer {
    /// Build tokenizer from `vocab.json`, `merges.txt` and `tokenizer_config.json` bytes.
    pub fn from_sidecars(
        vocab_json: &[u8],
        merges_txt: &[u8],
        tokenizer_config_json: &[u8],
        expected_im_start: u32,
        expected_im_end: u32,
    ) -> Result<Self> {
        let vocab_val: Value = serde_json::from_slice(vocab_json)
            .map_err(|e| weights_err(format!("invalid vocab.json: {e}")))?;
        let vmap = vocab_val
            .as_object()
            .filter(|m| !m.is_empty())
            .ok_or_else(|| weights_err("vocab.json must be a non-empty object"))?;
        let mut merged_vocab = vmap.clone();
        let mut used_ids = std::collections::BTreeSet::<u32>::new();
        for (k, v) in &merged_vocab {
            let id = v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| weights_err(format!("vocab entry '{k}' id is not a u32 integer")))?;
            if !used_ids.insert(id) {
                return Err(weights_err(format!(
                    "duplicate vocab id {id} in vocab.json"
                )));
            }
        }

        let merges_str = std::str::from_utf8(merges_txt)
            .map_err(|e| weights_err(format!("merges.txt is not valid UTF-8: {e}")))?;
        let mut merge_pairs = Vec::<Value>::new();
        for raw in merges_str.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with("#version") {
                continue;
            }
            let parts: Vec<&str> = line.split(' ').collect();
            if parts.len() != 2 || parts[0].is_empty() || parts[1].is_empty() {
                return Err(weights_err(format!("malformed BPE merge line: {line}")));
            }
            merge_pairs.push(Value::Array(vec![
                Value::String(parts[0].to_string()),
                Value::String(parts[1].to_string()),
            ]));
        }
        if merge_pairs.is_empty() {
            return Err(weights_err("tokenizer merges.txt is empty"));
        }

        let tc: Value = serde_json::from_slice(tokenizer_config_json)
            .map_err(|e| weights_err(format!("invalid tokenizer_config.json: {e}")))?;
        let added_map = added_tokens_from_config(&tc)?;
        let mut added_json = Vec::with_capacity(added_map.len());
        for (id, (content, entry)) in added_map {
            if used_ids.contains(&id) {
                return Err(weights_err(format!(
                    "added token id {id} collides with vocab id"
                )));
            }
            if let Some(existing) = merged_vocab.get(&content) {
                if existing.as_u64() != Some(u64::from(id)) {
                    return Err(weights_err(format!(
                        "added token '{content}' conflicts with vocab id"
                    )));
                }
            }
            merged_vocab.insert(content, Value::from(id));
            added_json.push(entry);
        }

        let mut spec: Value = serde_json::from_str(QWEN2_TEMPLATE)
            .map_err(|e| weights_err(format!("invalid embedded Qwen2 template: {e}")))?;
        spec["model"]["vocab"] = Value::Object(merged_vocab);
        spec["model"]["merges"] = Value::Array(merge_pairs);
        spec["model"]["ignore_merges"] = Value::Bool(false);
        spec["added_tokens"] = Value::Array(added_json);
        if let Some(sst) = tc.get("split_special_tokens").and_then(Value::as_bool) {
            spec["split_special_tokens"] = Value::Bool(sst);
        }

        let inner: tokenizers::Tokenizer = serde_json::from_value(spec)
            .map_err(|e| weights_err(format!("cannot construct Qwen3 BPE tokenizer: {e}")))?;
        if inner.token_to_id("<|im_start|>") != Some(expected_im_start)
            || inner.token_to_id("<|im_end|>") != Some(expected_im_end)
        {
            return Err(weights_err(
                "tokenizer special token IDs do not match config im_start/im_end IDs",
            ));
        }
        Ok(Self {
            inner,
            im_start: expected_im_start,
            im_end: expected_im_end,
        })
    }

    /// Encode text with no post-processor special tokens added.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| Error::validation(format!("Qwen3 tokenizer encode failed: {e}")))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Look up token ID by exact token string (including added tokens).
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// Verified `<|im_start|>` token ID.
    pub fn im_start_id(&self) -> u32 {
        self.im_start
    }

    /// Verified `<|im_end|>` token ID.
    pub fn im_end_id(&self) -> u32 {
        self.im_end
    }
}

/// Minimal text encoding interface used by prompt builder and fakes in tests.
pub trait PromptEncoder {
    fn encode_prompt_text(&self, text: &str) -> Result<Vec<u32>>;
}

impl PromptEncoder for Qwen3Tokenizer {
    fn encode_prompt_text(&self, text: &str) -> Result<Vec<u32>> {
        self.encode(text)
    }
}

/// Exact assistant prompt wrapper `<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n`.
pub fn build_assistant_prompt(text: &str) -> String {
    format!("<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n")
}

/// Exact instruct prompt wrapper `<|im_start|>user\n{text}<|im_end|>\n`.
pub fn build_instruct_prompt(text: &str) -> String {
    format!("<|im_start|>user\n{text}<|im_end|>\n")
}

/// Tokenize assistant and instruct prompts with structural role/tail checks.
pub fn build_prompt_tokens<E: PromptEncoder + ?Sized>(
    encoder: &E,
    cfg: &Qwen3TtsConfig,
    text: &str,
    instruct: Option<&str>,
) -> Result<TokenizedPrompt> {
    let nl = encoder.encode_prompt_text("\n")?;
    if nl.len() != 1 {
        return Err(Error::validation(
            "newline token must encode to a single token ID",
        ));
    }
    let newline_id = nl[0];
    let input_ids = encoder.encode_prompt_text(&build_assistant_prompt(text))?;
    if input_ids.len() < 8 || input_ids.first() != Some(&cfg.im_start_token_id) {
        return Err(Error::validation(
            "assistant input_ids too short or missing im_start first token",
        ));
    }
    let role_ok = input_ids[0] == cfg.im_start_token_id
        && input_ids[1] == cfg.assistant_token_id
        && input_ids[2] == newline_id;
    if !role_ok {
        return Err(Error::validation(
            "assistant role_ids prefix does not match im_start/assistant/newline",
        ));
    }
    let tail_start = input_ids.len().saturating_sub(5);
    let expected_tail = [
        cfg.im_end_token_id,
        newline_id,
        cfg.im_start_token_id,
        cfg.assistant_token_id,
        newline_id,
    ];
    if input_ids[tail_start..] != expected_tail {
        return Err(Error::validation(
            "assistant trailing 5 tokens do not match expected suffix",
        ));
    }
    let instruct_ids = match instruct {
        Some(s) if !s.is_empty() => {
            let ids = encoder.encode_prompt_text(&build_instruct_prompt(s))?;
            if ids.is_empty() {
                return Err(Error::validation(
                    "non-empty instruct text encoded to zero tokens",
                ));
            }
            ids
        }
        _ => Vec::new(),
    };
    TokenizedPrompt::from_validated_parts(input_ids, instruct_ids)
}
