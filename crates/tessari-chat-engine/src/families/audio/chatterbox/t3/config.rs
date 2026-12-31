//! Multilingual T3 talker hyperparameters and rotary inverse frequencies.

use serde::Deserialize;

use crate::error::{Error, Result};

#[derive(Deserialize)]
struct InvFreqDoc {
    inv_freq: Vec<f32>,
}

/// Verified T3 backbone and special-token constants for the multilingual 23-language checkpoint.
#[derive(Debug, Clone)]
pub struct T3Config {
    /// Hidden width of the decoder backbone (`1024`).
    pub hidden: usize,
    /// Number of decoder blocks (`30`).
    pub n_layers: usize,
    /// Number of query attention heads (`16`).
    pub n_heads: usize,
    /// Number of key/value heads (`16`).
    pub num_kv_heads: usize,
    /// Per-head attention dimension (`64`).
    pub head_dim: usize,
    /// SwiGLU intermediate width (`4096`).
    pub intermediate: usize,
    /// RMS normalization epsilon (`1e-5`).
    pub rms_eps: f64,
    /// 32 rotary inverse frequencies (`llama3`-scaled).
    pub inv_freq: Vec<f32>,
    /// Text start token ID (`255` = `[START]`).
    pub start_text_token: i64,
    /// Text stop token ID (`0` = `[STOP]`).
    pub stop_text_token: i64,
    /// Speech start/BOS token ID (`6561`).
    pub start_speech_token: i64,
    /// Speech stop/EOS token ID (`6562`).
    pub stop_speech_token: i64,
}

/// Constructs verified multilingual T3 configuration with exact exported rotary `inv_freq` table.
pub fn default_t3_config() -> Result<T3Config> {
    let doc: InvFreqDoc =
        serde_json::from_str(include_str!("../fixtures/t3_rope_inv_freq.json"))
            .map_err(|e| Error::validation(format!("t3 inv_freq fixture parse failed: {e}")))?;
    if doc.inv_freq.len() != 32 {
        return Err(Error::validation("expected 32 t3 inv_freq values"));
    }
    Ok(T3Config {
        hidden: 1_024,
        n_layers: 30,
        n_heads: 16,
        num_kv_heads: 16,
        head_dim: 64,
        intermediate: 4_096,
        rms_eps: 1e-5,
        inv_freq: doc.inv_freq,
        start_text_token: 255,
        stop_text_token: 0,
        start_speech_token: 6_561,
        stop_speech_token: 6_562,
    })
}
