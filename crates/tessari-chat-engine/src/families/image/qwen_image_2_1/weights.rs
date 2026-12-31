//! Internal strict weight-source abstraction for loading Qwen21DiT from GGUF or tensor maps.

#[cfg(test)]
use std::collections::BTreeMap;
use std::collections::BTreeSet;

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};
#[cfg(test)]
use crate::ops::LinearKind;
use crate::ops::LinearLayer;
use crate::weights::{GgufSource, LoraModel, StrictLoadTracker};

use super::attention::Attention;
use super::block::DiTBlock;
use super::config::DiTConfig;

/// Checkpoint weight source for DiT linear and norm tensors.
pub(crate) enum CheckpointWeights<'a> {
    Gguf(&'a GgufSource),
    #[cfg(test)]
    Map(&'a BTreeMap<String, Tensor>),
}

impl CheckpointWeights<'_> {
    fn key_set(&self) -> BTreeSet<String> {
        match self {
            Self::Gguf(g) => g.keys().into_iter().collect(),
            #[cfg(test)]
            Self::Map(m) => m.keys().cloned().collect(),
        }
    }

    fn linear_raw(
        &self,
        name: &str,
        lora: Option<&LoraModel>,
        device: &Device,
    ) -> Result<LinearLayer> {
        match self {
            Self::Gguf(g) => LinearLayer::from_gguf_source(g, name, None, device, lora),
            #[cfg(test)]
            Self::Map(m) => {
                let w = m.get(name).cloned().ok_or_else(|| Error::WeightsNotFound {
                    name: name.to_string(),
                })?;
                let mut layer = LinearLayer::new(
                    LinearKind::Dense {
                        weight: w,
                        bias: None,
                    },
                    Vec::new(),
                );
                if let Some(lm) = lora {
                    layer.adapters = lm.adapters_for_weight(name);
                }
                Ok(layer)
            }
        }
    }

    fn tensor_raw(&self, name: &str, lora: Option<&LoraModel>, device: &Device) -> Result<Tensor> {
        let base = match self {
            Self::Gguf(g) => g.tensor_as(name, DType::F32, device)?,
            #[cfg(test)]
            Self::Map(m) => m
                .get(name)
                .cloned()
                .ok_or_else(|| Error::WeightsNotFound {
                    name: name.to_string(),
                })?
                .to_device(device)?
                .to_dtype(DType::F32)?,
        };
        if let Some(diff) = lora.and_then(|lm| lm.weight_diff_for_weight(name)) {
            Ok(base.broadcast_add(&diff.to_dtype(DType::F32)?.to_device(device)?)?)
        } else {
            Ok(base)
        }
    }
}

struct TrackedLoader<'a, 'b> {
    src: &'a CheckpointWeights<'a>,
    tracker: &'b mut StrictLoadTracker,
    lora: Option<&'a LoraModel>,
    device: &'a Device,
}

impl<'a, 'b> TrackedLoader<'a, 'b> {
    fn lin(&mut self, name: &str) -> Result<LinearLayer> {
        let l = self.src.linear_raw(name, self.lora, self.device)?;
        self.tracker.record_loaded(name)?;
        Ok(l)
    }

    fn ten(&mut self, name: &str) -> Result<Tensor> {
        let t = self.src.tensor_raw(name, self.lora, self.device)?;
        self.tracker.record_loaded(name)?;
        Ok(t)
    }
}

/// Loaded component bundle of a Qwen21DiT model.
pub(crate) struct DiTParts {
    pub(crate) time_l1: LinearLayer,
    pub(crate) time_l2: LinearLayer,
    pub(crate) text_norm_w: Tensor,
    pub(crate) txt_in_l1: LinearLayer,
    pub(crate) txt_in_l2: LinearLayer,
    pub(crate) img_in: LinearLayer,
    pub(crate) mod_linear: LinearLayer,
    pub(crate) norm_out_lin: LinearLayer,
    pub(crate) proj_out: LinearLayer,
    pub(crate) blocks: Vec<DiTBlock>,
}

/// Load all DiT parts with strict 0-missing / 0-unexpected key accounting (`allow_unused = []`).
pub(crate) fn load_parts(
    src: CheckpointWeights<'_>,
    cfg: &DiTConfig,
    lora: Option<&LoraModel>,
    device: &Device,
) -> Result<DiTParts> {
    cfg.validate()?;
    let expected = cfg.expected_weight_keys();
    let expected_count = expected.len();
    let all_keys = src.key_set();
    let mut tracker = StrictLoadTracker::new(expected, all_keys);

    let parts = {
        let mut tl = TrackedLoader {
            src: &src,
            tracker: &mut tracker,
            lora,
            device,
        };
        let time_l1 = tl.lin("time_text_embed.timestep_embedder.linear_1.weight")?;
        let time_l2 = tl.lin("time_text_embed.timestep_embedder.linear_2.weight")?;
        let text_norm_w = tl.ten("txt_in.text_norm.weight")?;
        let txt_in_l1 = tl.lin("txt_in.in_layer.weight")?;
        let txt_in_l2 = tl.lin("txt_in.out_layer.weight")?;
        let img_in = tl.lin("img_in.weight")?;
        let mod_linear = tl.lin("modulation.1.weight")?;
        let norm_out_lin = tl.lin("norm_out.linear.weight")?;
        let proj_out = tl.lin("proj_out.weight")?;

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let p = format!("transformer_blocks.{i}");
            let attn = Attention {
                to_q: tl.lin(&format!("{p}.attn.to_q.weight"))?,
                to_k: tl.lin(&format!("{p}.attn.to_k.weight"))?,
                to_v: tl.lin(&format!("{p}.attn.to_v.weight"))?,
                to_out: tl.lin(&format!("{p}.attn.to_out.0.weight"))?,
                norm_q: tl.ten(&format!("{p}.attn.norm_q.weight"))?,
                norm_k: tl.ten(&format!("{p}.attn.norm_k.weight"))?,
                heads: cfg.heads,
                head_dim: cfg.head_dim,
                eps: cfg.eps,
            };
            let mlp_gate = tl.lin(&format!("{p}.img_mlp.gate_layer.weight"))?;
            let mlp_proj = tl.lin(&format!("{p}.img_mlp.proj.weight"))?;
            let mlp_out = tl.lin(&format!("{p}.img_mlp.out.weight"))?;
            blocks.push(DiTBlock {
                attn,
                mlp_gate,
                mlp_proj,
                mlp_out,
                eps: cfg.eps,
                dim: cfg.dim,
            });
        }
        DiTParts {
            time_l1,
            time_l2,
            text_norm_w,
            txt_in_l1,
            txt_in_l2,
            img_in,
            mod_linear,
            norm_out_lin,
            proj_out,
            blocks,
        }
    };

    tracker.finish(&[])?;
    if tracker.loaded_count() != expected_count {
        return Err(Error::WeightsInvalid {
            detail: format!(
                "DiT strict loaded count {} != expected {expected_count}",
                tracker.loaded_count()
            ),
        });
    }

    Ok(parts)
}
