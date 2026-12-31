//! Full DiT model velocity forward combining condition encoder, codes quantizer, detokenizer and decoder.

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::weights::{SafetensorsSource, StrictLoadTracker};

use super::codes::{AudioCodeQuantizer, AudioTokenDetokenizer};
use super::condenc::ConditionEncoder;
use super::condition::{ConditionInputs, ConditionPrepared};
use super::decoder::DitDecoderCore;
use super::weights::load_tensor_recorded;

const AUDIO_PAD_CODE: u32 = 35_847;
const POOL_STRIDE: usize = 5;

/// Typed inputs for one DiT velocity evaluation on latent tensor `x` `[B, 64, L]`.
#[derive(Debug)]
pub struct DitStepInput<'a> {
    /// Current latent tensor `[B, 64, L]` channel-first.
    pub x: &'a Tensor,
    /// Current flow timestep (`sigma * multiplier` with multiplier `1.0` so `sigma`).
    pub timestep: f32,
    /// Text condition hidden states `[B, T_text, 1024]` from Qwen3 0.6B.
    pub context: &'a Tensor,
    /// Lyric hidden embeddings `[B, T_lyr, 1024]` from raw Qwen3 0.6B token embeddings.
    pub lyric_embed: &'a Tensor,
    /// Reference audio latents `[B, 64, L]` (silence latent on default route).
    pub refer_audio: &'a Tensor,
    /// Discrete 5 Hz audio codes `[B, T_codes]` integer tensor.
    pub audio_codes: &'a Tensor,
    /// When `true`, replaces `enc_hidden` with broadcast `null_condition_emb` (negative/zeroed branch).
    pub replace_with_null: bool,
}

/// Full `model.diffusion_model` network (`677` raw keys across 5 strict buckets).
#[derive(Debug)]
pub struct AceStepConditionModel {
    pub(crate) device: Device,
    pub(crate) cond_encoder: ConditionEncoder,
    pub(crate) quantizer: AudioCodeQuantizer,
    pub(crate) detokenizer: AudioTokenDetokenizer,
    pub(crate) null_condition_emb: Tensor,
    pub(crate) decoder: DitDecoderCore,
}

impl AceStepConditionModel {
    /// Loads DiT decoder, condition encoder, tokenizer, detokenizer and null embedding from AIO source.
    pub fn load_from_source(
        source: &SafetensorsSource,
        tracker: &mut StrictLoadTracker,
        device: &Device,
    ) -> Result<Self> {
        let (cond_encoder, quantizer, detokenizer, null_condition_emb) =
            Self::load_components_from_source(source, tracker, device)?;
        let decoder = DitDecoderCore::load_from_source(source, tracker, device)?;
        Ok(Self {
            device: device.clone(),
            cond_encoder,
            quantizer,
            detokenizer,
            null_condition_emb,
            decoder,
        })
    }

    /// Component loader access for decoupled loading (kept `pub` for external orchestration reuse).
    pub fn load_components_from_source(
        source: &SafetensorsSource,
        tracker: &mut StrictLoadTracker,
        device: &Device,
    ) -> Result<(
        ConditionEncoder,
        AudioCodeQuantizer,
        AudioTokenDetokenizer,
        Tensor,
    )> {
        let cond_encoder = ConditionEncoder::load_from_source(source, tracker, device)?;
        let quantizer = AudioCodeQuantizer::load_from_source(source, tracker, device)?;
        let detokenizer = AudioTokenDetokenizer::load_from_source(source, tracker, device)?;
        let null_emb = load_tensor_recorded(
            source,
            tracker,
            "model.diffusion_model.null_condition_emb",
            device,
        )?;
        Ok((cond_encoder, quantizer, detokenizer, null_emb))
    }

    /// Evaluates raw DiT velocity model output `model_out` `[B, 64, L]` (flow velocity before `CONST` wrapper).
    pub fn forward_velocity(&self, input: &DitStepInput<'_>) -> Result<Tensor> {
        let (context_latents, enc_hidden) = self.prepare_condition_parts(input)?;
        self.forward_decoder_parts(input.x, input.timestep, &context_latents, &enc_hidden)
    }

    /// Precomputes `(context_latents, enc_hidden)` for one conditioning once per denoising run.
    pub fn prepare_condition_parts(&self, input: &DitStepInput<'_>) -> Result<(Tensor, Tensor)> {
        if input.x.rank() != 3 || input.x.dims()[1] != 64 || input.x.dims()[2] == 0 {
            return Err(Error::validation("DitStepInput x must have shape [B,64,L]"));
        }
        if input.audio_codes.rank() != 2 {
            return Err(Error::validation("audio_codes must have shape [B,T_codes]"));
        }
        let dev = &self.device;
        let b = input.x.dims()[0];
        let l = input.x.dims()[2];
        let codes_raw = input.audio_codes.to_device(dev)?.to_dtype(DType::U32)?;
        let t_codes = codes_raw.dims()[1];
        let need_codes = l.div_ceil(POOL_STRIDE);
        let codes_use = if t_codes < need_codes {
            let pad_n = need_codes
                .checked_sub(t_codes)
                .ok_or_else(|| Error::validation("code pad count underflow"))?;
            let pad = Tensor::full(AUDIO_PAD_CODE, (b, pad_n), dev)?;
            Tensor::cat(&[&codes_raw, &pad], 1)?
        } else {
            codes_raw
        };
        let codes_emb = self.quantizer.codes_to_embeddings(&codes_use)?;
        let lm_hints = self.detokenizer.forward(&codes_emb)?;
        let ctx_d = input.context.to_device(dev)?.to_dtype(DType::F32)?;
        let lyr_d = input.lyric_embed.to_device(dev)?.to_dtype(DType::F32)?;
        let ref_d = input.refer_audio.to_device(dev)?.to_dtype(DType::F32)?;
        let x_d = input.x.to_device(dev)?.to_dtype(DType::F32)?;
        let x_tm = x_d.transpose(1, 2)?.contiguous()?;
        let refer_tm = ref_d.transpose(1, 2)?.contiguous()?;
        let ci = ConditionInputs {
            text_hidden: &ctx_d,
            lyric_hidden: &lyr_d,
            lm_hints_25hz: &lm_hints,
            refer_audio_time_major: &refer_tm,
            x_time_major: &x_tm,
            replace_with_null: input.replace_with_null,
            null_condition_emb: &self.null_condition_emb,
        };
        let prep: ConditionPrepared = self.cond_encoder.prepare_condition(&ci)?;
        Ok((prep.context_latents, prep.enc_hidden))
    }

    /// Evaluates DiT velocity on given external `context_latents` and precomputed `enc_hidden` (decoder path).
    pub fn forward_decoder_parts(
        &self,
        x: &Tensor,
        timestep: f32,
        context_latents: &Tensor,
        enc_hidden: &Tensor,
    ) -> Result<Tensor> {
        let xd = x.to_device(&self.device)?;
        let cd = context_latents.to_device(&self.device)?;
        let ed = enc_hidden.to_device(&self.device)?;
        self.decoder.forward_velocity_parts(&xd, timestep, &cd, &ed)
    }
}

/// Sinusoidal timestep embedding `[len(t), dim]` (`cos` first half then `sin` second half, `time_factor=scale`).
pub fn timestep_sinusoidal(t: &[f32], dim: usize, scale: f64) -> Result<Vec<f32>> {
    use num_traits::ToPrimitive;
    if t.is_empty() || dim == 0 || !dim.is_multiple_of(2) || scale <= 0.0 || !scale.is_finite() {
        return Err(Error::validation(
            "timestep_sinusoidal requires non-empty t, even positive dim and finite scale",
        ));
    }
    let half = dim / 2;
    let half_f = half
        .to_f64()
        .ok_or_else(|| Error::validation("half dim f64"))?;
    let max_period = 10_000.0f64.ln();
    let mut freqs: Vec<f64> = Vec::with_capacity(half);
    for j in 0..half {
        let jf = j
            .to_f64()
            .ok_or_else(|| Error::validation("freq index f64"))?;
        freqs.push((-max_period * (jf / half_f)).exp());
    }
    let mut out = Vec::with_capacity(t.len() * dim);
    for &ti in t {
        let ts = f64::from(ti) * scale;
        let mut cs = Vec::with_capacity(half);
        let mut sn = Vec::with_capacity(half);
        for &f in &freqs {
            let arg = ts * f;
            cs.push(
                arg.cos()
                    .to_f32()
                    .ok_or_else(|| Error::validation("cos f32"))?,
            );
            sn.push(
                arg.sin()
                    .to_f32()
                    .ok_or_else(|| Error::validation("sin f32"))?,
            );
        }
        out.extend_from_slice(&cs);
        out.extend_from_slice(&sn);
    }
    Ok(out)
}
