//! UMT5 `tokenizers` prompt encoding with 512 minimum padding and parenthesis weights.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use num_traits::ToPrimitive;
use sha2::{Digest, Sha256};

use crate::error::{Error, Result};
use crate::weights::safetensors::SafetensorsSource;
use crate::weights::tracker::StrictLoadTracker;

/// Pre-registered SHA-256 of embedded `spiece_model` tensor bytes in the local UMT5 checkpoint.
pub const SPICE_MODEL_SHA256: &str =
    "e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458";

/// Padded prompt tokens, reference attention mask and per-position weights.
#[derive(Clone, Debug, PartialEq)]
pub struct EncodedPrompt {
    /// Value of `token_ids` (token ids) for this type.
    pub token_ids: Vec<u32>,
    /// Value of `attention_mask` (attention mask) for this type.
    pub attention_mask: Vec<u32>,
    /// Value of `weights` (weights) for this type.
    pub weights: Vec<f32>,
    /// Value of `raw_token_count` (raw token count) for this type.
    pub raw_token_count: usize,
    /// Value of `has_non_unit_weights` (has non unit weights) for this type.
    pub has_non_unit_weights: bool,
}

#[derive(Clone)]
/// Typed `Umt5Tokenizer` definition used by the video inference pipeline.
pub struct Umt5Tokenizer {
    inner: Arc<tokenizers::Tokenizer>,
    eos_token_id: u32,
    pad_token_id: u32,
    min_length: usize,
    spiece_verified: Arc<AtomicBool>,
}

fn escape_important(text: &str) -> String {
    text.replace("\\)", "\0\u{1}").replace("\\(", "\0\u{2}")
}

fn unescape_important(text: &str) -> String {
    text.replace("\0\u{1}", ")").replace("\0\u{2}", "(")
}

fn parse_parentheses(s: &str) -> Vec<String> {
    let mut result = Vec::new();
    let mut current = String::new();
    let mut nesting: i64 = 0;
    for ch in s.chars() {
        if ch == '(' {
            if nesting == 0 && !current.is_empty() {
                result.push(std::mem::take(&mut current));
            }
            current.push('(');
            nesting += 1;
        } else if ch == ')' {
            nesting -= 1;
            if nesting == 0 {
                current.push(')');
                result.push(std::mem::take(&mut current));
            } else {
                current.push(')');
            }
        } else {
            current.push(ch);
        }
    }
    if !current.is_empty() {
        result.push(current);
    }
    result
}

fn token_weights_rec(s: &str, current_weight: f64, out: &mut Vec<(String, f64)>) {
    for item in parse_parentheses(s) {
        let item_chars = item.chars().count();
        if item_chars >= 2 && item.starts_with('(') && item.ends_with(')') {
            let inner = &item[1..item.len() - 1];
            let mut weight = current_weight * 1.1;
            let mut seg_inner = inner.to_string();
            if let Some(colon) = inner.rfind(':') {
                if colon > 0 {
                    if let Ok(parsed_w) = inner[colon + 1..].trim().parse::<f64>() {
                        weight = parsed_w;
                        seg_inner = inner[..colon].to_string();
                    }
                }
            }
            token_weights_rec(&seg_inner, weight, out);
        } else {
            out.push((item, current_weight));
        }
    }
}

pub(crate) fn parse_token_weights(text: &str) -> Vec<(String, f32)> {
    let escaped = escape_important(text);
    let mut raw: Vec<(String, f64)> = Vec::new();
    token_weights_rec(&escaped, 1.0, &mut raw);
    raw.into_iter()
        .map(|(s, w)| (s, w.to_f32().unwrap_or(1.0)))
        .collect()
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

impl Umt5Tokenizer {
    /// Runs `from_file` (from file) with typed inputs and `Result` error propagation.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let t = tokenizers::Tokenizer::from_file(path.as_ref())
            .map_err(|e| Error::validation(format!("umt5 tokenizer load failed: {e}")))?;
        Ok(Self {
            inner: Arc::new(t),
            eos_token_id: 1,
            pad_token_id: 0,
            min_length: 512,
            spiece_verified: Arc::new(AtomicBool::new(false)),
        })
    }

    fn verify_spiece_bytes(&self, source: &SafetensorsSource) -> Result<()> {
        if self.spiece_verified.load(Ordering::Acquire) {
            return Ok(());
        }
        let raw = source.raw_bytes("spiece_model")?;
        let got = sha256_hex(&raw);
        if got != SPICE_MODEL_SHA256 {
            return Err(Error::validation(format!(
                "spiece_model sha256 mismatch: got {got}"
            )));
        }
        self.spiece_verified.store(true, Ordering::Release);
        Ok(())
    }

    /// Runs `from_safetensors_source` (from safetensors source) with typed inputs and `Result` error propagation.
    pub fn from_safetensors_source(
        source: &SafetensorsSource,
        tokenizer_json_path: impl AsRef<Path>,
    ) -> Result<Self> {
        let tok = Self::from_file(tokenizer_json_path)?;
        tok.verify_spiece_bytes(source)?;
        Ok(tok)
    }

    /// Runs `mark_spiece_loaded` (mark spiece loaded) with typed inputs and `Result` error propagation.
    pub fn mark_spiece_loaded(
        &self,
        source: &SafetensorsSource,
        tracker: &mut StrictLoadTracker,
    ) -> Result<()> {
        self.verify_spiece_bytes(source)?;
        tracker.record_loaded("spiece_model")?;
        Ok(())
    }

    fn encode_no_eos(&self, text: &str) -> Result<Vec<u32>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| Error::validation(format!("umt5 encode failed: {e}")))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Runs `encode_ids` (encode ids) with typed inputs and `Result` error propagation.
    pub fn encode_ids(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = self.encode_no_eos(text)?;
        ids.push(self.eos_token_id);
        Ok(ids)
    }

    /// Runs `tokenize_padded` (tokenize padded) with typed inputs and `Result` error propagation.
    pub fn tokenize_padded(&self, text: &str) -> Result<EncodedPrompt> {
        let segments = parse_token_weights(text);
        let mut pairs: Vec<(u32, f32)> = Vec::new();
        let mut has_non_unit = false;
        for (seg_escaped, w) in segments {
            let seg = unescape_important(&seg_escaped);
            let ids = self.encode_no_eos(&seg)?;
            for id in ids {
                if (w - 1.0).abs() > 0.0 {
                    has_non_unit = true;
                }
                pairs.push((id, w));
            }
        }
        pairs.push((self.eos_token_id, 1.0));
        let raw_token_count = pairs.len();
        if pairs.len() < self.min_length {
            pairs.resize(self.min_length, (self.pad_token_id, 1.0));
        }
        let token_ids: Vec<u32> = pairs.iter().map(|p| p.0).collect();
        let weights: Vec<f32> = pairs.iter().map(|p| p.1).collect();

        let mut attention_mask: Vec<u32> = Vec::with_capacity(token_ids.len());
        let mut eos = false;
        let mut left_pad = false;
        for (idx, &token) in token_ids.iter().enumerate() {
            if idx == 0 && token == self.pad_token_id {
                left_pad = true;
            }
            if eos || (left_pad && token == self.pad_token_id) {
                attention_mask.push(0);
            } else {
                attention_mask.push(1);
                left_pad = false;
            }
            if !eos && token == self.eos_token_id && !left_pad {
                eos = true;
            }
        }

        Ok(EncodedPrompt {
            token_ids,
            attention_mask,
            weights,
            raw_token_count,
            has_non_unit_weights: has_non_unit,
        })
    }
}
