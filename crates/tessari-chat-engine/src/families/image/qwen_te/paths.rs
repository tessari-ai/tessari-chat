//! Path-based image loading and borrowed model parts bundle for `Qwen3VlEncoder`.

use std::path::PathBuf;

use candle_core::Device;

use super::config::{TeLoadEvent, TeTextConfig, TeVisionConfig, TextConditioning};
use super::encode::encode_from_pre;
use super::preprocess::build_patch_values;
use super::tokenizer::TeTokenizer;
use crate::error::{Error, Result};
use crate::media_io::decode_rgb_white_composited;
use crate::weights::safetensors::SafetensorsSource;
use crate::CancelToken;

pub(crate) struct TeModelParts<'a> {
    pub(crate) source: &'a SafetensorsSource,
    pub(crate) tokenizer: &'a TeTokenizer,
    pub(crate) device: &'a Device,
    pub(crate) text_cfg: &'a TeTextConfig,
    pub(crate) vision_cfg: &'a TeVisionConfig,
}

pub(crate) fn encode_from_paths(
    parts: TeModelParts<'_>,
    prompt: &str,
    images: &[PathBuf],
    cancel: &CancelToken,
    on_event: &mut dyn FnMut(TeLoadEvent),
) -> Result<TextConditioning> {
    cancel.check()?;
    let mut acc = build_patch_values(&[])?;
    for path in images {
        cancel.check()?;
        let rgb = decode_rgb_white_composited(path)?;
        let one = build_patch_values(std::slice::from_ref(&rgb))?;
        drop(rgb);
        acc.num_patches = acc
            .num_patches
            .checked_add(one.num_patches)
            .ok_or_else(|| Error::validation("num_patches accumulation overflow"))?;
        acc.patch_dim = one.patch_dim;
        acc.pixel_values.extend(one.pixel_values);
        acc.grid_thw.extend(one.grid_thw);
    }
    encode_from_pre(parts, prompt, acc, cancel, on_event)
}
