//! Dense Qwen3 model configuration, weights container, KV cache and model forward entry points.

pub use super::blocks::KvCache;
pub use super::loader::Qwen3Weights;

use candle_core::{DType, Device, Tensor};

use super::blocks::forward_qwen3_layer;
use super::loader::load_qwen3_weights_from_source;
use super::math::{self, AttnGeom};
use crate::error::{Error, Result};
use crate::weights::{SafetensorsSource, StrictLoadTracker};

/// Configuration of a dense Qwen3 decoder model (QK-normed, SwiGLU, RoPE, plain RMSNorm scale).
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen3Config {
    /// Embedding vocabulary size (row count of `embed_tokens`).
    pub vocab_size: usize,
    /// Hidden channel width.
    pub hidden_size: usize,
    /// SwiGLU intermediate width.
    pub intermediate_size: usize,
    /// Number of decoder blocks.
    pub num_layers: usize,
    /// Query attention head count.
    pub num_heads: usize,
    /// Key/value attention head count.
    pub num_kv_heads: usize,
    /// Per-head dimension after QK norm and rotary embedding.
    pub head_dim: usize,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f64,
    /// RoPE theta base.
    pub rope_theta: f64,
}

impl Qwen3Config {
    /// Validates head divisibility, head_dim parity and positive dimensions.
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_layers == 0
            || self.num_heads == 0
            || self.num_kv_heads == 0
            || self.head_dim == 0
            || !self.head_dim.is_multiple_of(2)
            || !self.num_heads.is_multiple_of(self.num_kv_heads)
            || self.rms_norm_eps <= 0.0
            || !self.rms_norm_eps.is_finite()
            || self.rope_theta <= 0.0
            || !self.rope_theta.is_finite()
        {
            return Err(Error::validation("invalid Qwen3 model configuration"));
        }
        Ok(())
    }
}

/// Exact Qwen3 0.6B condition text encoder configuration from local reference config.
pub fn qwen3_06b_config() -> Qwen3Config {
    Qwen3Config {
        vocab_size: 151_669,
        hidden_size: 1024,
        intermediate_size: 3072,
        num_layers: 28,
        num_heads: 16,
        num_kv_heads: 8,
        head_dim: 128,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
    }
}

/// Exact Qwen3 2B 5 Hz audio-code planner configuration from local reference config.
pub fn qwen3_2b_config() -> Qwen3Config {
    Qwen3Config {
        vocab_size: 217_204,
        hidden_size: 2048,
        intermediate_size: 6144,
        num_layers: 28,
        num_heads: 16,
        num_kv_heads: 8,
        head_dim: 128,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
    }
}

/// Dense Qwen3 model executing in float32 on its compute device.
#[derive(Debug)]
pub struct Qwen3Model {
    pub(crate) cfg: Qwen3Config,
    pub(crate) weights: Qwen3Weights,
    pub(crate) device: Device,
    pub(crate) logit_scale: Option<Tensor>,
}

impl Qwen3Model {
    /// Builds a model from explicit weight tensors (validating layer count).
    pub fn new(cfg: Qwen3Config, weights: Qwen3Weights) -> Result<Self> {
        cfg.validate()?;
        if weights.layers.len() != cfg.num_layers {
            return Err(Error::validation("Qwen3 weight layer count mismatch"));
        }
        let device = weights.embed_tokens.device().clone();
        Ok(Self {
            cfg,
            weights,
            device,
            logit_scale: None,
        })
    }

    /// Loads Qwen3 weights from AIO source under `aio_prefix` recording tracker keys (and `logit_scale` if present).
    pub fn load_from_source(
        source: &SafetensorsSource,
        tracker: &mut StrictLoadTracker,
        aio_prefix: &str,
        cfg: Qwen3Config,
        device: &Device,
    ) -> Result<Self> {
        let (weights, logit_scale) =
            load_qwen3_weights_from_source(source, tracker, aio_prefix, &cfg, device)?;
        Ok(Self {
            cfg,
            weights,
            device: device.clone(),
            logit_scale,
        })
    }

    /// Model configuration reference.
    pub fn config(&self) -> &Qwen3Config {
        &self.cfg
    }

    /// Optional checkpoint `logit_scale` parameter loaded for strict accounting (unused in forward math).
    pub fn logit_scale_param(&self) -> Option<&Tensor> {
        self.logit_scale.as_ref()
    }

    /// Compute device reference.
    pub fn device(&self) -> &Device {
        &self.device
    }

    fn ids_2d_vec(&self, ids: &Tensor) -> Result<(usize, usize, Vec<u32>)> {
        let u = ids.to_dtype(DType::U32)?;
        let (b, l, vals) = if ids.rank() == 1 {
            (1usize, ids.dims()[0], u.flatten_all()?.to_vec1::<u32>()?)
        } else if ids.rank() == 2 {
            (
                ids.dims()[0],
                ids.dims()[1],
                u.flatten_all()?.to_vec1::<u32>()?,
            )
        } else {
            return Err(Error::validation("token ids tensor must be rank 1 or 2"));
        };
        if b == 0
            || l == 0
            || vals
                .iter()
                .any(|&v| usize::try_from(v).map_or(true, |u| u >= self.cfg.vocab_size))
        {
            return Err(Error::validation(
                "token ids empty or out of vocabulary bounds",
            ));
        }
        Ok((b, l, vals))
    }

    /// Raw token embedding lookup before any decoder block -> `[1, L, H]` for rank-1 or `[B, L, H]` for rank-2 input.
    pub fn embedding_lookup(&self, ids: &Tensor) -> Result<Tensor> {
        let (b, l, mut vals) = self.ids_2d_vec(ids)?;
        let u_t = Tensor::from_vec(std::mem::take(&mut vals), b * l, &self.device)?;
        let rows = self
            .weights
            .embed_tokens
            .to_dtype(DType::F32)?
            .index_select(&u_t, 0)?
            .contiguous()?;
        Ok(rows.reshape((b, l, self.cfg.hidden_size))?)
    }

    /// Full-sequence forward from position 0 returning final-RMSNorm hidden states `[B, L, H]`.
    pub fn full_hidden(&self, ids: &Tensor, attention_mask: Option<&Tensor>) -> Result<Tensor> {
        let mut cache = KvCache::new(self.cfg.num_layers);
        self.forward_cached(ids, attention_mask, &mut cache)
    }

    /// Incremental forward appending keys/values into `cache`; returns new-token final-normed hidden states.
    pub fn forward_cached(
        &self,
        ids: &Tensor,
        attention_mask: Option<&Tensor>,
        cache: &mut KvCache,
    ) -> Result<Tensor> {
        let (b, l, vals) = self.ids_2d_vec(ids)?;
        if cache.per_layer.len() != self.cfg.num_layers {
            return Err(Error::validation("KV cache layer count mismatch"));
        }
        let past_len = cache.seq_len();
        let total_k = past_len + l;
        let key_mask: Option<Vec<u32>> = match attention_mask {
            Some(am) => {
                if am.dims() != [b, total_k] {
                    return Err(Error::validation(
                        "attention_mask shape must be [B, past_len + seq_len]",
                    ));
                }
                let rows = am.to_dtype(DType::F32)?.to_vec2::<f32>()?;
                let flat: Vec<u32> = rows
                    .into_iter()
                    .flat_map(|row| row.into_iter().map(|v| if v > 0.5 { 1u32 } else { 0u32 }))
                    .collect();
                Some(flat)
            }
            None => None,
        };
        let u_t = Tensor::from_vec(vals, (b, l), &self.device)?;
        let mut h = self.embedding_lookup(&u_t)?;
        let geom = AttnGeom {
            eps: self.cfg.rms_norm_eps,
            theta: self.cfg.rope_theta,
            heads: self.cfg.num_heads,
            kv_heads: self.cfg.num_kv_heads,
            head_dim: self.cfg.head_dim,
        };
        for layer_idx in 0..self.cfg.num_layers {
            let res = {
                let past = cache.per_layer[layer_idx].as_ref();
                forward_qwen3_layer(
                    &h,
                    &self.weights.layers[layer_idx],
                    &geom,
                    past,
                    key_mask.as_deref(),
                    past_len,
                )?
            };
            h = res.0;
            cache.per_layer[layer_idx] = Some((res.1, res.2));
        }
        math::rms_norm(&h, &self.weights.norm, self.cfg.rms_norm_eps)
    }

    /// Tied embedding head logits over rows `row_start..row_end` for last position of `hidden` -> `[B, span]`.
    pub fn tied_slice_logits(
        &self,
        hidden: &Tensor,
        row_start: usize,
        row_end: usize,
    ) -> Result<Tensor> {
        if row_start >= row_end || row_end > self.cfg.vocab_size || hidden.rank() < 2 {
            return Err(Error::validation(
                "tied_slice_logits invalid row range or hidden shape",
            ));
        }
        let b = hidden.dims()[0];
        let h_last = if hidden.rank() == 3 {
            let seq = hidden.dims()[1];
            if seq == 0 {
                return Err(Error::validation("hidden sequence length is zero"));
            }
            hidden
                .narrow(1, seq - 1, 1)?
                .reshape((b, self.cfg.hidden_size))?
        } else if hidden.rank() == 2 {
            hidden.clone()
        } else {
            return Err(Error::validation("hidden must be rank 2 or 3"));
        };
        let w = self
            .weights
            .embed_tokens
            .narrow(0, row_start, row_end - row_start)?
            .to_dtype(DType::F32)?;
        math::linear(&h_last.to_dtype(DType::F32)?, &w, None)
    }
}
