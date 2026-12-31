//! Safetensors loading of dense Qwen3 weights with strict tracker recording.

use candle_core::{DType, Device, Tensor};

use super::blocks::Qwen3LayerWeights;
use super::qwen3::Qwen3Config;
use crate::error::{Error, Result};
use crate::weights::{SafetensorsSource, StrictLoadTracker};

/// Dense weight tensors of a Qwen3 model (kept in F32 on target compute device).
#[derive(Clone, Debug)]
pub struct Qwen3Weights {
    /// Token embedding table `[vocab_size, hidden_size]`.
    pub embed_tokens: Tensor,
    /// Final RMSNorm scale `[hidden_size]`.
    pub norm: Tensor,
    /// Per-layer weights in execution order (`len == num_layers`).
    pub layers: Vec<Qwen3LayerWeights>,
}

/// Loads Qwen3 weights from AIO source under `aio_prefix` recording all loaded AIO keys on tracker.
pub(crate) fn load_qwen3_weights_from_source(
    source: &SafetensorsSource,
    tracker: &mut StrictLoadTracker,
    aio_prefix: &str,
    cfg: &Qwen3Config,
    device: &Device,
) -> Result<(Qwen3Weights, Option<Tensor>)> {
    cfg.validate()?;
    let candidates = [
        format!("{aio_prefix}transformer.model."),
        "transformer.model.".to_string(),
        aio_prefix.to_string(),
    ];
    let mut found_base = None;
    for cand in &candidates {
        if source.contains(&format!("{cand}embed_tokens.weight")) {
            found_base = Some(cand.clone());
            break;
        }
    }
    let base = found_base.ok_or_else(|| Error::WeightsNotFound {
        name: format!("{aio_prefix}transformer.model.embed_tokens.weight"),
    })?;
    let fetch = |k: &str, trk: &mut StrictLoadTracker| -> Result<Tensor> {
        let t = source.tensor_as(k, DType::F32, device)?;
        trk.record_loaded(k)?;
        Ok(t)
    };
    let embed_tokens = fetch(&format!("{base}embed_tokens.weight"), tracker)?;
    let norm = fetch(&format!("{base}norm.weight"), tracker)?;
    let mut layers = Vec::with_capacity(cfg.num_layers);
    for l in 0..cfg.num_layers {
        let p = format!("{base}layers.{l}");
        let input_ln = fetch(&format!("{p}.input_layernorm.weight"), tracker)?;
        let post_ln = fetch(&format!("{p}.post_attention_layernorm.weight"), tracker)?;
        let q_proj = fetch(&format!("{p}.self_attn.q_proj.weight"), tracker)?;
        let k_proj = fetch(&format!("{p}.self_attn.k_proj.weight"), tracker)?;
        let v_proj = fetch(&format!("{p}.self_attn.v_proj.weight"), tracker)?;
        let o_proj = fetch(&format!("{p}.self_attn.o_proj.weight"), tracker)?;
        let q_norm = fetch(&format!("{p}.self_attn.q_norm.weight"), tracker)?;
        let k_norm = fetch(&format!("{p}.self_attn.k_norm.weight"), tracker)?;
        let gate_proj = fetch(&format!("{p}.mlp.gate_proj.weight"), tracker)?;
        let up_proj = fetch(&format!("{p}.mlp.up_proj.weight"), tracker)?;
        let down_proj = fetch(&format!("{p}.mlp.down_proj.weight"), tracker)?;
        layers.push(Qwen3LayerWeights {
            input_ln,
            post_ln,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            gate_proj,
            up_proj,
            down_proj,
        });
    }
    let ls_candidates = [
        format!("{aio_prefix}logit_scale"),
        format!("{base}logit_scale"),
    ];
    let mut logit_scale = None;
    for ls_key in &ls_candidates {
        if source.contains(ls_key) {
            logit_scale = Some(fetch(ls_key, tracker)?);
            break;
        }
    }
    Ok((
        Qwen3Weights {
            embed_tokens,
            norm,
            layers,
        },
        logit_scale,
    ))
}
