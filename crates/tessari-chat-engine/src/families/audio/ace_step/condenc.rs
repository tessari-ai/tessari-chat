//! Condition encoder module owning lyric/timbre encoder layers and text projection.

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::weights::{SafetensorsSource, StrictLoadTracker};

use super::blocks::EncoderLayer;
use super::condition::{pack_context_latents, ConditionInputs, ConditionPrepared};
use super::math::{linear, rms_norm};
use super::weights::{load_encoder_layer, load_linear_pair, load_tensor_recorded};

const NORM_EPS: f64 = 1e-6;

/// Condition encoder wrapping lyric/timbre/text projection modules loaded from the DiT checkpoint section.
#[derive(Debug)]
pub struct ConditionEncoder {
    pub(crate) text_w: Tensor,
    pub(crate) lyric_in_w: Tensor,
    pub(crate) lyric_in_b: Tensor,
    pub(crate) lyric_layers: Vec<EncoderLayer>,
    pub(crate) lyric_norm: Tensor,
    pub(crate) timbre_in_w: Tensor,
    pub(crate) timbre_in_b: Tensor,
    pub(crate) timbre_layers: Vec<EncoderLayer>,
    pub(crate) timbre_norm: Tensor,
    pub(crate) timbre_special_token: Tensor,
}

impl ConditionEncoder {
    /// Loads condition encoder weights (`140` keys under `model.diffusion_model.encoder.`) strictly.
    pub fn load_from_source(
        source: &SafetensorsSource,
        tracker: &mut StrictLoadTracker,
        device: &Device,
    ) -> Result<Self> {
        let base = "model.diffusion_model.encoder.";
        let (text_w, _) = load_linear_pair(
            source,
            tracker,
            &format!("{base}text_projector.weight"),
            None,
            device,
        )?;
        let (lyric_in_w, lyric_in_b) = load_linear_pair(
            source,
            tracker,
            &format!("{base}lyric_encoder.embed_tokens.weight"),
            Some(&format!("{base}lyric_encoder.embed_tokens.bias")),
            device,
        )?;
        let lyric_in_b = lyric_in_b.ok_or_else(|| Error::WeightsInvalid {
            detail: "lyric embed_tokens bias missing".to_string(),
        })?;
        let mut lyric_layers = Vec::with_capacity(8);
        for l in 0..8 {
            lyric_layers.push(load_encoder_layer(
                source,
                tracker,
                &format!("{base}lyric_encoder.layers.{l}."),
                16,
                8,
                device,
            )?);
        }
        let lyric_norm = load_tensor_recorded(
            source,
            tracker,
            &format!("{base}lyric_encoder.norm.weight"),
            device,
        )?;
        let (timbre_in_w, timbre_in_b) = load_linear_pair(
            source,
            tracker,
            &format!("{base}timbre_encoder.embed_tokens.weight"),
            Some(&format!("{base}timbre_encoder.embed_tokens.bias")),
            device,
        )?;
        let timbre_in_b = timbre_in_b.ok_or_else(|| Error::WeightsInvalid {
            detail: "timbre embed_tokens bias missing".to_string(),
        })?;
        let timbre_special_token = load_tensor_recorded(
            source,
            tracker,
            &format!("{base}timbre_encoder.special_token"),
            device,
        )?;
        let mut timbre_layers = Vec::with_capacity(4);
        for l in 0..4 {
            timbre_layers.push(load_encoder_layer(
                source,
                tracker,
                &format!("{base}timbre_encoder.layers.{l}."),
                16,
                8,
                device,
            )?);
        }
        let timbre_norm = load_tensor_recorded(
            source,
            tracker,
            &format!("{base}timbre_encoder.norm.weight"),
            device,
        )?;
        Ok(Self {
            text_w,
            lyric_in_w,
            lyric_in_b,
            lyric_layers,
            lyric_norm,
            timbre_in_w,
            timbre_in_b,
            timbre_layers,
            timbre_norm,
            timbre_special_token,
        })
    }

    /// Encodes text/lyric hidden states and refer audio with 25 Hz `lm_hints` into `ConditionPrepared`.
    pub(crate) fn prepare_condition(
        &self,
        input: &ConditionInputs<'_>,
    ) -> Result<ConditionPrepared> {
        let _ = &self.timbre_special_token;
        let text_emb = linear(input.text_hidden, &self.text_w, None)?;
        let mut lyric_h = linear(input.lyric_hidden, &self.lyric_in_w, Some(&self.lyric_in_b))?;
        for layer in &self.lyric_layers {
            lyric_h = layer.forward(&lyric_h)?;
        }
        let lyric_emb = rms_norm(&lyric_h, &self.lyric_norm, NORM_EPS)?;

        let mut timbre_h = linear(
            input.refer_audio_time_major,
            &self.timbre_in_w,
            Some(&self.timbre_in_b),
        )?;
        for layer in &self.timbre_layers {
            timbre_h = layer.forward(&timbre_h)?;
        }
        let timbre_normed = rms_norm(&timbre_h, &self.timbre_norm, NORM_EPS)?;
        let timbre_emb = timbre_normed.narrow(1, 0, 1)?;

        let merged = Tensor::cat(&[&lyric_emb, &timbre_emb], 1)?;
        let mut enc_hidden = Tensor::cat(&[&merged, &text_emb], 1)?;
        if input.replace_with_null {
            let zeros = enc_hidden.affine(0.0, 0.0)?;
            enc_hidden = zeros.broadcast_add(&input.null_condition_emb.to_dtype(DType::F32)?)?;
        }

        let x_len = input.x_time_major.dims()[1];
        if input.lm_hints_25hz.dims()[1] < x_len {
            return Err(Error::validation(
                "lm_hints length shorter than latent length after slicing",
            ));
        }
        let lm_hints = input.lm_hints_25hz.narrow(1, 0, x_len)?;
        let context_latents = pack_context_latents(&lm_hints, input.x_time_major)?;
        Ok(ConditionPrepared {
            enc_hidden,
            context_latents,
        })
    }
}
