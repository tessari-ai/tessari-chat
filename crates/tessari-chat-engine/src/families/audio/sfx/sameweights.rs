//! Strict loader for SFX SAME decoder weights with folded weight-norm mapping conv.

use candle_core::{Device, Tensor};

use crate::error::Result;
use crate::weights::gguf::GgufSource;
use crate::weights::StrictLoadTracker;

use super::geometry::SfxSameConfig;
use super::units::{merge_weight_norm, SameFfWeights, SfxSameLayerWeights, SfxSameNormWeights};

#[derive(Clone, Debug)]
pub struct SfxSameDecoderWeights {
    pub running_std: Tensor,
    pub decoder_in_w: Tensor,
    pub decoder_in_b: Tensor,
    pub new_tokens: Tensor,
    pub layers: Vec<SfxSameLayerWeights>,
    pub mapping_w: Tensor,
    pub mapping_b: Tensor,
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

pub(crate) fn same_bottleneck_encoder_keys() -> [&'static str; 2] {
    [
        "model_weights/pretransform.model.bottleneck.bias",
        "model_weights/pretransform.model.bottleneck.scaling_factor",
    ]
}

fn load_norm(
    src: &GgufSource,
    base: &str,
    tracker: &mut StrictLoadTracker,
    dev: &Device,
) -> Result<SfxSameNormWeights> {
    Ok(SfxSameNormWeights {
        alpha: fetch(src, &format!("{base}.alpha"), tracker, dev)?,
        gamma: fetch(src, &format!("{base}.gamma"), tracker, dev)?,
        beta: fetch(src, &format!("{base}.beta"), tracker, dev)?,
    })
}

impl SfxSameDecoderWeights {
    pub fn load(
        src: &GgufSource,
        cfg: &SfxSameConfig,
        tracker: &mut StrictLoadTracker,
        device: &Device,
    ) -> Result<Self> {
        cfg.validate()?;
        let running_std = fetch(
            src,
            "model_weights/pretransform.model.bottleneck.running_std",
            tracker,
            device,
        )?;
        // Encoder-only bottleneck affine parameters are recorded for strict key accounting
        // and released immediately; the decoder forward path uses running_std only.
        for k in same_bottleneck_encoder_keys() {
            drop(fetch(src, k, tracker, device)?);
        }
        let decoder_in_w = fetch(
            src,
            "model_weights/pretransform.model.decoder.layers.1.weight",
            tracker,
            device,
        )?;
        let decoder_in_b = fetch(
            src,
            "model_weights/pretransform.model.decoder.layers.1.bias",
            tracker,
            device,
        )?;
        let (mapping_w, mapping_b) = {
            let base = "model_weights/pretransform.model.decoder.layers.3.mapping";
            let v = fetch(src, &format!("{base}.weight_v"), tracker, device)?;
            let g = fetch(src, &format!("{base}.weight_g"), tracker, device)?;
            let b = fetch(src, &format!("{base}.bias"), tracker, device)?;
            (merge_weight_norm(&v, &g)?, b)
        };
        let new_tokens = fetch(
            src,
            "model_weights/pretransform.model.decoder.layers.3.new_tokens",
            tracker,
            device,
        )?;

        let mut layers = Vec::with_capacity(cfg.depth);
        for l in 0..cfg.depth {
            let p = format!("model_weights/pretransform.model.decoder.layers.3.transformers.{l}");
            let pre_norm = load_norm(src, &format!("{p}.pre_norm"), tracker, device)?;
            let q_norm = load_norm(src, &format!("{p}.self_attn.q_norm"), tracker, device)?;
            let k_norm = load_norm(src, &format!("{p}.self_attn.k_norm"), tracker, device)?;
            let ff_norm = load_norm(src, &format!("{p}.ff_norm"), tracker, device)?;
            let mut g = |suffix: &str| fetch(src, &format!("{p}.{suffix}"), tracker, device);
            layers.push(SfxSameLayerWeights {
                pre_norm,
                q_norm,
                k_norm,
                ff_norm,
                to_qkv: g("self_attn.to_qkv.weight")?,
                to_out: g("self_attn.to_out.weight")?,
                ff: SameFfWeights {
                    in_proj: g("ff.ff.0.proj.weight")?,
                    in_bias: g("ff.ff.0.proj.bias")?,
                    out_proj: g("ff.ff.2.weight")?,
                    out_bias: g("ff.ff.2.bias")?,
                },
            });
        }

        Ok(Self {
            running_std,
            decoder_in_w,
            decoder_in_b,
            new_tokens,
            layers,
            mapping_w,
            mapping_b,
        })
    }
}
