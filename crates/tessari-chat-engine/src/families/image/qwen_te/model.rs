//! Public `Qwen3VlEncoder` wrapper (header/tokenizer load and prompt path/image entry points).

use std::path::{Path, PathBuf};

use candle_core::Device;
use image::RgbImage;

use super::config::{TeLoadEvent, TeTextConfig, TeVisionConfig, TextConditioning};
use super::encode::encode_from_pre;
use super::paths::{encode_from_paths, TeModelParts};
use super::preprocess::build_patch_values;
use super::tokenizer::TeTokenizer;
use crate::error::{Error, Result};
use crate::weights::safetensors::SafetensorsSource;
use crate::CancelToken;

/// Phase-separated Qwen3-VL-8B INT8 convrot streaming text+vision encoder.
///
/// Holds only file header, tokenizer and config between calls; vision and each text layer run scoped.
pub struct Qwen3VlEncoder {
    pub(crate) source: SafetensorsSource,
    pub(crate) tokenizer: TeTokenizer,
    pub(crate) device: Device,
    pub(crate) text_cfg: TeTextConfig,
    pub(crate) vision_cfg: TeVisionConfig,
}

impl Qwen3VlEncoder {
    /// Open local TE safetensors (header only), load `tokenizer.json` read-only and validate Qwen3-VL role.
    pub fn load(te_safetensors: &Path, tokenizer_json: &Path, device: &Device) -> Result<Self> {
        let source = SafetensorsSource::open(te_safetensors)?;
        for req in [
            "model.embed_tokens.weight",
            "model.embed_tokens.comfy_quant",
            "model.layers.0.input_layernorm.weight",
            "model.visual.patch_embed.proj.weight",
        ] {
            if !source.contains(req) {
                return Err(Error::WeightsInvalid {
                    detail: format!("TE safetensors missing required Qwen3-VL tensor '{req}'"),
                });
            }
        }
        let tokenizer = TeTokenizer::from_file(tokenizer_json)?;
        Ok(Self {
            source,
            tokenizer,
            device: device.clone(),
            text_cfg: TeTextConfig::qwen21_default(),
            vision_cfg: TeVisionConfig::qwen21_default(),
        })
    }

    /// Derived `_drop_idx` (token count of system chat template block).
    pub fn drop_idx(&self) -> usize {
        self.tokenizer.drop_idx()
    }

    fn parts(&self) -> TeModelParts<'_> {
        TeModelParts {
            source: &self.source,
            tokenizer: &self.tokenizer,
            device: &self.device,
            text_cfg: &self.text_cfg,
            vision_cfg: &self.vision_cfg,
        }
    }

    /// Encode prompt with condition image paths (decoded lazily one at a time and composited over white).
    pub fn encode(
        &mut self,
        prompt: &str,
        images: &[PathBuf],
        cancel: &CancelToken,
    ) -> Result<TextConditioning> {
        self.encode_with_hook(prompt, images, cancel, &mut |_| {})
    }

    /// Like `encode` with streaming load/drop event callback (`&mut dyn FnMut(TeLoadEvent)`).
    pub fn encode_with_hook(
        &mut self,
        prompt: &str,
        images: &[PathBuf],
        cancel: &CancelToken,
        on_event: &mut dyn FnMut(TeLoadEvent),
    ) -> Result<TextConditioning> {
        encode_from_paths(self.parts(), prompt, images, cancel, on_event)
    }

    /// Encode prompt with already decoded RGB condition images (`0` images = T2I path).
    pub fn encode_rgb_images(
        &mut self,
        prompt: &str,
        images: &[RgbImage],
        cancel: &CancelToken,
        on_event: &mut dyn FnMut(TeLoadEvent),
    ) -> Result<TextConditioning> {
        cancel.check()?;
        let pre = build_patch_values(images)?;
        encode_from_pre(self.parts(), prompt, pre, cancel, on_event)
    }
}
