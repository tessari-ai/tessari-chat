//! Native T3 multilingual token-to-token talker (Perceiver conditioning, rotary decoder, CFG and alignment checks).

pub mod analyzer;
pub mod block;
pub mod cache;
pub mod cond;
pub mod config;
mod forward;
mod generate;
mod loader;
mod prefill;
pub mod sampling;

#[cfg(test)]
mod align;
#[cfg(test)]
mod checks;
#[cfg(test)]
mod goldens;
#[cfg(test)]
mod rules;
#[cfg(test)]
mod tests;

use std::collections::BTreeSet;

use candle_core::{Device, Tensor};

use super::conds::T3Conditionals;
use crate::cancel::CancelToken;
use crate::error::{Error, Result};

/// Exact number of parameter tensors in `t3.safetensors` (292).
pub const T3_TENSOR_COUNT: usize = 292;

/// Returns exact 292 expected checkpoint keys of multilingual T3.
pub fn expected_t3_keys() -> BTreeSet<String> {
    let mut expected = BTreeSet::new();
    for k in [
        "cond_enc.emotion_adv_fc.weight",
        "cond_enc.perceiver.pre_attention_query",
        "cond_enc.spkr_enc.weight",
        "cond_enc.spkr_enc.bias",
        "speech_emb.weight",
        "speech_head.weight",
        "speech_pos_emb.emb.weight",
        "text_emb.weight",
        "text_head.weight",
        "text_pos_emb.emb.weight",
        "tfmr.embed_tokens.weight",
        "tfmr.norm.weight",
    ] {
        expected.insert(k.to_string());
    }
    for part in ["norm", "proj_out", "to_k", "to_q", "to_v"] {
        expected.insert(format!("cond_enc.perceiver.attn.{part}.weight"));
        expected.insert(format!("cond_enc.perceiver.attn.{part}.bias"));
    }
    for l in 0..30 {
        for p in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "mlp.down_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.o_proj.weight",
            "self_attn.q_proj.weight",
            "self_attn.v_proj.weight",
        ] {
            expected.insert(format!("tfmr.layers.{l}.{p}"));
        }
    }
    expected
}

/// Validates checkpoint key set against exact 292 expected T3 keys.
pub fn validate_t3_key_set(source: &BTreeSet<String>) -> Result<()> {
    let expected = expected_t3_keys();
    let missing: Vec<&String> = expected.difference(source).collect();
    let extra: Vec<&String> = source.difference(&expected).collect();
    if !missing.is_empty() || !extra.is_empty() {
        return Err(Error::WeightsInvalid {
            detail: format!(
                "t3 key set mismatch: missing={} extra={}",
                missing.len(),
                extra.len()
            ),
        });
    }
    Ok(())
}

/// Drops surrounding speech start (`6561`) and end (`6562`) markers from a 1D speech token sequence.
pub fn drop_invalid_speech_tokens(tokens: &[i64]) -> Result<Vec<i64>> {
    let s = match tokens.iter().position(|&t| t == 6_561) {
        Some(i) => i.saturating_add(1),
        None => 0,
    };
    let e = match tokens.iter().position(|&t| t == 6_562) {
        Some(i) => i,
        None => tokens.len(),
    };
    if e <= s || s > tokens.len() {
        return Ok(Vec::new());
    }
    Ok(tokens[s..e.min(tokens.len())].to_vec())
}

/// Generation hyperparameters for T3 autoregressive synthesis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct T3TalkerParams {
    /// Sampling parameters (`temperature`, `repetition_penalty`, `min_p`, `top_p`).
    pub sampling: sampling::SamplingParams,
    /// Classifier-free guidance weight (`0.5` default).
    pub cfg_weight: f32,
    /// Maximum autoregressive steps (`1000` from pipeline call site).
    pub max_new_tokens: usize,
    /// Seed for deterministic CPU sampling RNG.
    pub seed: u64,
}

impl T3TalkerParams {
    /// Validates sampling, CFG and token limit parameters plus non-empty padded text input.
    pub fn validate(&self, text_tokens: &[i64]) -> Result<()> {
        self.sampling.validate()?;
        if !self.cfg_weight.is_finite() {
            return Err(Error::validation("cfg_weight must be finite"));
        }
        if self.max_new_tokens == 0 {
            return Err(Error::validation("max_new_tokens must be positive"));
        }
        if text_tokens.is_empty() {
            return Err(Error::validation("padded text_tokens must be non-empty"));
        }
        Ok(())
    }
}

/// Checks cancellation token and maps cancellation to `Error::Cancelled`.
pub fn check_cancel(cancel: &CancelToken) -> Result<()> {
    cancel.check()
}

/// Output of one T3 decoder forward pass returning last-position speech logits and updated KV cache.
#[derive(Debug)]
pub struct T3StepOut {
    /// Last-position speech logits for each batch row (`[B][8194]`).
    pub logits_last: Vec<Vec<f32>>,
    /// Updated per-layer KV cache.
    pub cache: cache::T3KvCache,
    /// Captured batch-0 attention matrices for layers 12 (head 15), 13 (head 11) and 9 (head 2).
    pub tracked_mats: Vec<Vec<f32>>,
    /// Number of query positions processed in this pass.
    pub q_len: usize,
    /// Total key/value sequence length after cache append.
    pub kv_len: usize,
}

/// Loaded multilingual T3 talker with strict 292-tensor checkpoint residency on `device`.
#[derive(Debug)]
pub struct T3Talker {
    pub(crate) blocks: Vec<block::BlockWeights>,
    pub(crate) cond_w: cond::CondEncoderWeights,
    pub(crate) final_norm_w: Tensor,
    pub(crate) text_emb_w: Tensor,
    pub(crate) text_pos_w: Tensor,
    pub(crate) speech_emb_w: Tensor,
    pub(crate) speech_pos_w: Tensor,
    pub(crate) speech_head_w: Tensor,
    /// Text logit projection retained for strict checkpoint accounting (unused in speech generation).
    pub text_head_unused: Tensor,
    /// Backbone token embedding table retained for strict checkpoint accounting (embeds path used).
    pub embed_tokens_unused: Tensor,
    pub(crate) cfg: config::T3Config,
    pub(crate) loaded_count: usize,
    pub(crate) device: Device,
}

impl T3Talker {
    pub(crate) fn cfg_ref(&self) -> &config::T3Config {
        &self.cfg
    }

    /// Number of tensors recorded loaded under `StrictLoadTracker` (292 after strict load).
    pub fn loaded_count(&self) -> usize {
        self.loaded_count
    }

    /// Runs full multilingual autoregressive generation with CFG, alignment analyzer and cancel checks.
    pub fn generate_tokens(
        &self,
        cond: &T3Conditionals,
        text_tokens: &[i64],
        params: &T3TalkerParams,
        cancel: &CancelToken,
    ) -> Result<Vec<i64>> {
        let mut sink = |_s: crate::progress::ProgressSnapshot| {};
        generate::run_generation(self, cond, text_tokens, params, cancel, &mut sink)
    }

    pub(crate) fn generate_tokens_with_progress(
        &self,
        cond: &T3Conditionals,
        text_tokens: &[i64],
        params: &T3TalkerParams,
        cancel: &CancelToken,
        progress: &mut dyn crate::progress::ProgressSink,
    ) -> Result<Vec<i64>> {
        generate::run_generation(self, cond, text_tokens, params, cancel, progress)
    }
}
