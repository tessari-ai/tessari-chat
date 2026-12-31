//! T5Gemma encoder config parsing and validation.

use serde::Deserialize;

use crate::error::{Error, Result};

#[derive(Deserialize)]
struct T5Raw {
    pad_token_id: u32,
    encoder: T5EncRaw,
}

#[derive(Deserialize)]
struct T5EncRaw {
    hidden_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    vocab_size: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    query_pre_attn_scalar: f64,
    attn_logit_softcapping: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct T5GemmaConfig {
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub query_pre_attn_scalar: f64,
    pub attn_logit_softcap: f32,
    pub t5_pad_token_id: u32,
}

impl T5GemmaConfig {
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let raw: T5Raw = serde_json::from_slice(bytes)
            .map_err(|e| Error::validation(format!("invalid T5Gemma config JSON: {e}")))?;
        let e = raw.encoder;
        let cfg = Self {
            hidden_size: e.hidden_size,
            num_attention_heads: e.num_attention_heads,
            num_key_value_heads: e.num_key_value_heads,
            head_dim: e.head_dim,
            intermediate_size: e.intermediate_size,
            num_hidden_layers: e.num_hidden_layers,
            vocab_size: e.vocab_size,
            rms_norm_eps: e.rms_norm_eps,
            rope_theta: e.rope_theta,
            query_pre_attn_scalar: e.query_pre_attn_scalar,
            attn_logit_softcap: e.attn_logit_softcapping,
            t5_pad_token_id: raw.pad_token_id,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.head_dim == 0
            || self.intermediate_size == 0
            || self.num_hidden_layers == 0
            || self.vocab_size == 0
            || self.rms_norm_eps <= 0.0
            || self.rope_theta <= 0.0
            || self.query_pre_attn_scalar <= 0.0
            || self.attn_logit_softcap <= 0.0
        {
            return Err(Error::validation("T5Gemma config has non-positive field"));
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(Error::validation("T5Gemma heads not divisible by kv_heads"));
        }
        if self
            .num_attention_heads
            .checked_mul(self.head_dim)
            .is_none_or(|q| q != self.hidden_size)
        {
            return Err(Error::validation(
                "T5Gemma heads*head_dim must equal hidden_size",
            ));
        }
        Ok(())
    }
}
