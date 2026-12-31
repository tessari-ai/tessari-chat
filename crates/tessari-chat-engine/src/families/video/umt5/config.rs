//! Typed UMT5 configuration and dimension helpers.

use crate::error::{Error, Result};

/// UMT5 encoder dimensions and tokenizer padding parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct Umt5Config {
    /// Embedding table row count (`256384` in checkpoint, larger than tokenizer vocab).
    pub vocab_size: usize,
    /// Hidden width (`d_model`).
    pub d_model: usize,
    /// Per-head attention key/value width (`d_kv`).
    pub d_kv: usize,
    /// Gated feed-forward inner width (`d_ff`).
    pub d_ff: usize,
    /// Encoder block count.
    pub num_layers: usize,
    /// Attention head count.
    pub num_heads: usize,
    /// `T5LayerNorm` variance epsilon.
    pub layer_norm_epsilon: f64,
    /// Relative position buckets (`32`).
    pub relative_attention_num_buckets: usize,
    /// Maximum relative distance (`128`).
    pub relative_attention_max_distance: i64,
    /// Minimum prompt token sequence length after EOS (`512`).
    pub min_length_pad: usize,
    /// EOS token id (`1`).
    pub eos_token_id: u32,
    /// PAD token id (`0`).
    pub pad_token_id: u32,
}

impl Umt5Config {
    /// Production UMT5-XXL dimensions matching local checkpoint config.
    pub fn umt5_xxl() -> Self {
        Self {
            vocab_size: 256_384,
            d_model: 4096,
            d_kv: 64,
            d_ff: 10_240,
            num_layers: 24,
            num_heads: 64,
            layer_norm_epsilon: 1e-6,
            relative_attention_num_buckets: 32,
            relative_attention_max_distance: 128,
            min_length_pad: 512,
            eos_token_id: 1,
            pad_token_id: 0,
        }
    }

    /// Small test configuration for fast synthetic block checks.
    pub fn tiny() -> Self {
        Self {
            vocab_size: 256,
            d_model: 64,
            d_kv: 16,
            d_ff: 128,
            num_layers: 2,
            num_heads: 4,
            layer_norm_epsilon: 1e-6,
            relative_attention_num_buckets: 32,
            relative_attention_max_distance: 128,
            min_length_pad: 12,
            eos_token_id: 1,
            pad_token_id: 0,
        }
    }

    /// Inner projection width `d_kv * num_heads` with overflow check.
    pub fn inner_dim(&self) -> Result<usize> {
        self.d_kv
            .checked_mul(self.num_heads)
            .ok_or_else(|| Error::validation("umt5 inner_dim overflow"))
    }
}
