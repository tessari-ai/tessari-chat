//! T5Gemma encoder layer weight bundles and strict loader from packed GGUF source.

use candle_core::{Device, Tensor};

use crate::error::Result;
use crate::weights::gguf::GgufSource;
use crate::weights::StrictLoadTracker;

use super::config::T5GemmaConfig;

#[derive(Clone, Debug)]
pub struct T5LayerWeights {
    pub pre_sa_ln: Tensor,
    pub post_sa_ln: Tensor,
    pub pre_ff_ln: Tensor,
    pub post_ff_ln: Tensor,
    pub q_proj: Tensor,
    pub k_proj: Tensor,
    pub v_proj: Tensor,
    pub o_proj: Tensor,
    pub mlp_gate: Tensor,
    pub mlp_up: Tensor,
    pub mlp_down: Tensor,
}

#[derive(Clone, Debug)]
pub struct T5EncoderWeights {
    pub embed_tokens: Tensor,
    pub final_norm: Tensor,
    pub layers: Vec<T5LayerWeights>,
}

fn fetch(
    src: &GgufSource,
    key: &str,
    tracker: &mut StrictLoadTracker,
    dev: &Device,
) -> Result<Tensor> {
    let t = src.tensor(key, dev)?;
    tracker.record_loaded(key)?;
    Ok(t)
}

impl T5EncoderWeights {
    pub fn load(
        src: &GgufSource,
        cfg: &T5GemmaConfig,
        tracker: &mut StrictLoadTracker,
        device: &Device,
    ) -> Result<Self> {
        cfg.validate()?;
        let base = "t5_weights/model.encoder";
        let embed_tokens = fetch(src, &format!("{base}.embed_tokens.weight"), tracker, device)?;
        let final_norm = fetch(src, &format!("{base}.norm.weight"), tracker, device)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("{base}.layers.{l}");
            let mut g = |suffix: &str| fetch(src, &format!("{p}.{suffix}"), tracker, device);
            layers.push(T5LayerWeights {
                pre_sa_ln: g("pre_self_attn_layernorm.weight")?,
                post_sa_ln: g("post_self_attn_layernorm.weight")?,
                pre_ff_ln: g("pre_feedforward_layernorm.weight")?,
                post_ff_ln: g("post_feedforward_layernorm.weight")?,
                q_proj: g("self_attn.q_proj.weight")?,
                k_proj: g("self_attn.k_proj.weight")?,
                v_proj: g("self_attn.v_proj.weight")?,
                o_proj: g("self_attn.o_proj.weight")?,
                mlp_gate: g("mlp.gate_proj.weight")?,
                mlp_up: g("mlp.up_proj.weight")?,
                mlp_down: g("mlp.down_proj.weight")?,
            });
        }
        Ok(Self {
            embed_tokens,
            final_norm,
            layers,
        })
    }
}
