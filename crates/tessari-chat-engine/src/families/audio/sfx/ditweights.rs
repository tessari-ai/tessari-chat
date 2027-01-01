//! Strict loader for SFX RF DiT weights from packed GGUF source (437 keys on default depth).

use candle_core::{Device, Tensor};

use crate::error::Result;
use crate::weights::gguf::GgufSource;
use crate::weights::StrictLoadTracker;

use super::blocks::SfxDitLayerWeights;
use super::dit::{SfxDitConfig, SfxDitTopWeights};

#[derive(Clone, Debug)]
pub struct SfxDitWeights {
    pub top: SfxDitTopWeights,
    pub layers: Vec<SfxDitLayerWeights>,
}

pub(crate) fn top_model_key(suffix: &str) -> String {
    format!("model_weights/model.model.{suffix}")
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

impl SfxDitWeights {
    pub fn load(
        src: &GgufSource,
        cfg: &SfxDitConfig,
        tracker: &mut StrictLoadTracker,
        device: &Device,
    ) -> Result<Self> {
        cfg.validate()?;
        let io = cfg.io_channels;
        let h = cfg.embed_dim;
        let mm = "model_weights/model.model";
        let mut tf = |sub: &str| fetch(src, &top_model_key(sub), tracker, device);
        let top = SfxDitTopWeights {
            preprocess_w: tf("preprocess_conv.weight")?.reshape((io, io))?,
            project_in_w: tf("transformer.project_in.weight")?,
            project_out_w: tf("transformer.project_out.weight")?,
            postprocess_w: tf("postprocess_conv.weight")?.reshape((io, io))?,
            memory_tokens: tf("transformer.memory_tokens")?.reshape((cfg.num_memory_tokens, h))?,
            time_w1: tf("to_timestep_embed.0.weight")?,
            time_b1: tf("to_timestep_embed.0.bias")?,
            time_w2: tf("to_timestep_embed.2.weight")?,
            time_b2: tf("to_timestep_embed.2.bias")?,
            context_w1: tf("to_cond_embed.0.weight")?,
            context_w2: tf("to_cond_embed.2.weight")?,
            global_w1: tf("to_global_embed.0.weight")?,
            global_w2: tf("to_global_embed.2.weight")?,
            global_mod_w1: tf("transformer.global_cond_embedder.0.weight")?,
            global_mod_b1: tf("transformer.global_cond_embedder.0.bias")?,
            global_mod_w2: tf("transformer.global_cond_embedder.2.weight")?,
            global_mod_b2: tf("transformer.global_cond_embedder.2.bias")?,
        };

        let mut layers = Vec::with_capacity(cfg.depth);
        for l in 0..cfg.depth {
            let p = format!("{mm}.transformer.layers.{l}");
            let mut g = |suffix: &str| fetch(src, &format!("{p}.{suffix}"), tracker, device);
            layers.push(SfxDitLayerWeights {
                self_norm: g("pre_norm.gamma")?,
                cross_norm: g("cross_attend_norm.gamma")?,
                ff_norm: g("ff_norm.gamma")?,
                self_qkv: g("self_attn.to_qkv.weight")?,
                self_out: g("self_attn.to_out.weight")?,
                self_q_norm: g("self_attn.q_norm.gamma")?,
                self_k_norm: g("self_attn.k_norm.gamma")?,
                cross_q: g("cross_attn.to_q.weight")?,
                cross_kv: g("cross_attn.to_kv.weight")?,
                cross_out: g("cross_attn.to_out.weight")?,
                cross_q_norm: g("cross_attn.q_norm.gamma")?,
                cross_k_norm: g("cross_attn.k_norm.gamma")?,
                local_w1: g("to_local_embed.0.weight")?,
                local_b1: g("to_local_embed.0.bias")?,
                local_w2: g("to_local_embed.2.weight")?,
                local_b2: g("to_local_embed.2.bias")?,
                ff_proj: g("ff.ff.0.proj.weight")?,
                ff_bias: g("ff.ff.0.proj.bias")?,
                ff_out: g("ff.ff.2.weight")?,
                ff_out_bias: g("ff.ff.2.bias")?,
                mod_table: g("to_scale_shift_gate")?,
            });
        }
        Ok(Self { top, layers })
    }
}
