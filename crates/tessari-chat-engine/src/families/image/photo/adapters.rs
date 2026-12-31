//! LoRA model merging and resident VAE/DiT cache loaders for Qwen-Image-2.1.

use candle_core::DType;

use crate::error::Result;
use crate::weights::{load_lora_file, GgufSource, LoraModel, SafetensorsSource};

use crate::families::image::qwen_image_2_1::Qwen21DiT;
use crate::families::image::qwen_vae::Qwen21Vae;

use super::accelerator::LoraFileSpec;
pub(crate) fn lora_profile_key(loras: &[LoraFileSpec]) -> String {
    if loras.is_empty() {
        return "no-lora".to_string();
    }
    loras
        .iter()
        .map(|l| format!("{}:{}", l.path.display(), l.strength.to_bits()))
        .collect::<Vec<_>>()
        .join("|")
}

use super::pipeline::Qwen21PhotoEngine;

fn merge_lora_models(parts: Vec<LoraModel>) -> Result<LoraModel> {
    let mut out = LoraModel::default();
    for m in parts {
        for (k, v) in m.adapters {
            out.adapters.entry(k).or_default().extend(v);
        }
        for (k, v) in m.bias_diffs {
            match out.bias_diffs.remove(&k) {
                Some(prev) => {
                    out.bias_diffs.insert(k, prev.broadcast_add(&v)?);
                }
                None => {
                    out.bias_diffs.insert(k, v);
                }
            }
        }
        for (k, v) in m.weight_diffs {
            match out.weight_diffs.remove(&k) {
                Some(prev) => {
                    out.weight_diffs.insert(k, prev.broadcast_add(&v)?);
                }
                None => {
                    out.weight_diffs.insert(k, v);
                }
            }
        }
        out.stats.total_tensors = out
            .stats
            .total_tensors
            .saturating_add(m.stats.total_tensors);
        out.stats.lora_pairs = out.stats.lora_pairs.saturating_add(m.stats.lora_pairs);
        out.stats.alpha_count = out.stats.alpha_count.saturating_add(m.stats.alpha_count);
        out.stats.bias_diff_count = out
            .stats
            .bias_diff_count
            .saturating_add(m.stats.bias_diff_count);
        out.stats.weight_diff_count = out
            .stats
            .weight_diff_count
            .saturating_add(m.stats.weight_diff_count);
    }
    Ok(out)
}

impl Qwen21PhotoEngine {
    pub(crate) fn ensure_vae_loaded(&mut self) -> Result<()> {
        if self.vae.is_none() {
            let src = SafetensorsSource::open(&self.paths.vae_safetensors)?;
            self.vae = Some(Qwen21Vae::load_strict(&src, &self.device)?);
        }
        Ok(())
    }

    pub(crate) fn ensure_dit_loaded(&mut self, loras: &[LoraFileSpec]) -> Result<()> {
        let key = lora_profile_key(loras);
        if self.dit.is_some() && self.dit_key == key {
            return Ok(());
        }
        let lora_model: Option<LoraModel> = if loras.is_empty() {
            None
        } else if let Some((ck, lm)) = &self.lora_cache {
            if ck == &key {
                Some(lm.clone())
            } else {
                None
            }
        } else {
            None
        };
        let lora_model: Option<LoraModel> = match lora_model {
            Some(lm) => Some(lm),
            None if loras.is_empty() => None,
            None => {
                let mut parts = Vec::with_capacity(loras.len());
                for l in loras {
                    parts.push(load_lora_file(
                        &l.path,
                        l.strength,
                        &self.device,
                        DType::F32,
                    )?);
                }
                let merged = merge_lora_models(parts)?;
                self.lora_cache = Some((key.clone(), merged.clone()));
                Some(merged)
            }
        };

        // Release previous DiT before loading another LoRA profile so only one DiT is resident.
        self.dit = None;
        self.device.synchronize()?;
        let src = GgufSource::open(&self.paths.dit_gguf)?;
        let dit = Qwen21DiT::load_from_gguf(&src, lora_model.as_ref(), &self.device)?;
        self.dit = Some(dit);
        self.dit_key = key;
        Ok(())
    }
}
