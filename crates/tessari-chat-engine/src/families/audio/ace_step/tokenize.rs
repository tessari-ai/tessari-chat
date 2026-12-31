//! Local Qwen2 BPE tokenizer loader using local `vocab.json`, `merges.txt` and exact pre-tokenizer spec.

use std::path::Path;

use serde_json::Value;

use crate::error::{Error, Result};

const QWEN2_TEMPLATE: &str = include_str!("fixtures/qwen2_bpe_template.json");

/// Tokenizer wrapping the pre-tokenization and BPE model matching local Qwen2 reference encoding.
#[derive(Debug)]
pub struct PromptTokenizer {
    pub(crate) inner: tokenizers::Tokenizer,
}

impl PromptTokenizer {
    /// Loads local `vocab.json` and `merges.txt` into the exact Qwen2 pre-tokenizer/BPE configuration.
    pub fn load(tokenizer_dir: &Path) -> Result<Self> {
        let vocab_text =
            std::fs::read_to_string(tokenizer_dir.join("vocab.json")).map_err(|e| {
                Error::WeightsInvalid {
                    detail: format!("cannot read local tokenizer vocab.json: {e}"),
                }
            })?;
        let vocab: Value =
            serde_json::from_str(&vocab_text).map_err(|e| Error::WeightsInvalid {
                detail: format!("cannot parse local tokenizer vocab.json: {e}"),
            })?;
        let merges_text =
            std::fs::read_to_string(tokenizer_dir.join("merges.txt")).map_err(|e| {
                Error::WeightsInvalid {
                    detail: format!("cannot read local tokenizer merges.txt: {e}"),
                }
            })?;
        let mut merge_pairs: Vec<Value> = Vec::new();
        for raw in merges_text.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with("#version") {
                continue;
            }
            let parts: Vec<&str> = line.split(' ').collect();
            if parts.len() != 2 {
                return Err(Error::WeightsInvalid {
                    detail: format!("malformed BPE merge line: {line}"),
                });
            }
            merge_pairs.push(Value::Array(vec![
                Value::String(parts[0].to_string()),
                Value::String(parts[1].to_string()),
            ]));
        }
        if !vocab.is_object() || merge_pairs.is_empty() {
            return Err(Error::WeightsInvalid {
                detail: "empty tokenizer vocab or merges".to_string(),
            });
        }

        let mut spec: Value =
            serde_json::from_str(QWEN2_TEMPLATE).map_err(|e| Error::WeightsInvalid {
                detail: format!("invalid embedded Qwen2 tokenizer template: {e}"),
            })?;
        spec["model"]["vocab"] = vocab;
        spec["model"]["merges"] = Value::Array(merge_pairs);

        let inner: tokenizers::Tokenizer =
            serde_json::from_value(spec).map_err(|e| Error::WeightsInvalid {
                detail: format!("cannot construct tokenizers BPE model: {e}"),
            })?;
        let probe = inner.token_to_id("<|im_start|>");
        if probe != Some(151_644) || inner.token_to_id("<|endoftext|>") != Some(151_643) {
            return Err(Error::WeightsInvalid {
                detail: "tokenizer special token ids mismatch expected Qwen2 ids".to_string(),
            });
        }
        Ok(Self { inner })
    }

    /// Encodes a single prompt string into token IDs with no special tokens appended.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| Error::validation(format!("tokenizer encode failed: {e}")))?;
        Ok(enc.get_ids().to_vec())
    }
}
