//! Stable Audio SFX text+seconds conditioner math and assembly into cross/global conditions.

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;

use crate::error::{Error, Result};
use crate::nn::math::linear;
use crate::weights::gguf::{GgufSource, PackedGguf};
use crate::weights::StrictLoadTracker;

use super::config::{StableAudioConfig, T5GemmaConfig};
use super::t5gemma::t5_encode;
use super::t5weights::T5EncoderWeights;
use super::tokenize::SfxTokenizer;

const FOURIER_HALF: usize = 128;
const FOURIER_DIM: usize = 256;

pub fn normalized_seconds_value(
    duration_sec: f64,
    min_val: f64,
    max_val: f64,
    round_up: bool,
) -> Result<f64> {
    if !duration_sec.is_finite()
        || !min_val.is_finite()
        || !max_val.is_finite()
        || min_val >= max_val
    {
        return Err(Error::validation(
            "seconds normalization bounds or duration invalid",
        ));
    }
    let s = if round_up {
        duration_sec.ceil()
    } else {
        duration_sec
    };
    let clamped = s.clamp(min_val, max_val);
    Ok((clamped - min_val) / (max_val - min_val))
}

pub fn seconds_fourier_features(
    duration_sec: f64,
    min_val: f64,
    max_val: f64,
    round_up: bool,
) -> Result<Vec<f32>> {
    let norm_s = normalized_seconds_value(duration_sec, min_val, max_val, round_up)?;
    let ln_min = 0.5_f64.ln();
    let ln_max = 10000.0_f64.ln();
    let denom = FOURIER_HALF
        .saturating_sub(1)
        .to_f64()
        .ok_or_else(|| Error::validation("fourier denom conversion failed"))?;
    let mut cos_v = Vec::with_capacity(FOURIER_HALF);
    let mut sin_v = Vec::with_capacity(FOURIER_HALF);
    for i in 0..FOURIER_HALF {
        let i_f = i
            .to_f64()
            .ok_or_else(|| Error::validation("fourier index conversion failed"))?;
        let ramp = i_f / denom;
        let freq = (ramp * (ln_max - ln_min) + ln_min).exp();
        let arg = norm_s * freq * (2.0 * std::f64::consts::PI);
        cos_v.push(
            arg.cos()
                .to_f32()
                .ok_or_else(|| Error::validation("cos f32"))?,
        );
        sin_v.push(
            arg.sin()
                .to_f32()
                .ok_or_else(|| Error::validation("sin f32"))?,
        );
    }
    cos_v.extend(sin_v);
    Ok(cos_v)
}

pub fn seconds_embedding_from_fourier(
    fourier: &[f32],
    weight: &Tensor,
    bias: &Tensor,
) -> Result<Tensor> {
    if weight.rank() != 2 || fourier.is_empty() || weight.dims()[1] != fourier.len() {
        return Err(Error::validation(
            "seconds linear weight/input shape mismatch",
        ));
    }
    let out_c = weight.dims()[0];
    if bias.elem_count() != out_c || out_c == 0 {
        return Err(Error::validation("seconds linear bias length mismatch"));
    }
    let fin = Tensor::from_vec(fourier.to_vec(), (1, fourier.len()), weight.device())?
        .to_dtype(DType::F32)?;
    let y = linear(&fin, weight, Some(bias))?;
    Ok(y.reshape((out_c,))?)
}

#[derive(Clone, Debug)]
pub struct ConditionedText {
    pub cross_attention: Tensor,
    pub global: Tensor,
}

pub fn assemble_conditioned(
    t5_out: &Tensor,
    attention_mask: &[u32],
    padding_embedding: &Tensor,
    seconds_emb: &Tensor,
) -> Result<ConditionedText> {
    if t5_out.rank() != 3 || t5_out.dims()[0] != 1 {
        return Err(Error::validation(
            "t5_out must have shape [1, tokens, cond_dim]",
        ));
    }
    let t = t5_out.dims()[1];
    let c = t5_out.dims()[2];
    if t == 0 || c == 0 || attention_mask.len() != t {
        return Err(Error::validation(
            "conditioner mask length or token count mismatch",
        ));
    }
    let dev = t5_out.device();
    let pad = padding_embedding
        .to_dtype(DType::F32)?
        .to_device(dev)?
        .flatten_all()?;
    let sec = seconds_emb
        .to_dtype(DType::F32)?
        .to_device(dev)?
        .flatten_all()?;
    if pad.elem_count() != c || sec.elem_count() != c {
        return Err(Error::validation(
            "padding or seconds embedding dim mismatch",
        ));
    }
    let pad_row = pad.reshape((1, 1, c))?;
    let sec_row = sec.reshape((1, 1, c))?;
    let t5f = t5_out.to_dtype(DType::F32)?;
    let mut rows: Vec<Tensor> = Vec::with_capacity(t.saturating_add(1));
    for (ti, &m) in attention_mask.iter().enumerate() {
        if m == 0 {
            rows.push(pad_row.clone());
        } else {
            rows.push(t5f.narrow(1, ti, 1)?);
        }
    }
    rows.push(sec_row.clone());
    let refs: Vec<&Tensor> = rows.iter().collect();
    Ok(ConditionedText {
        cross_attention: Tensor::cat(&refs, 1)?,
        global: sec.reshape((1, c))?,
    })
}

pub struct SfxConditionerParts {
    pub tokenizer: SfxTokenizer,
    pub sa_cfg: StableAudioConfig,
    pub t5_cfg: T5GemmaConfig,
    pub t5_weights: T5EncoderWeights,
    pub seconds_w: Tensor,
    pub seconds_b: Tensor,
    pub padding_embedding: Tensor,
    pub device: Device,
}

pub struct SfxConditioner {
    parts: SfxConditionerParts,
}

impl SfxConditioner {
    pub fn from_parts(parts: SfxConditionerParts) -> Result<Self> {
        let c = parts.sa_cfg.cond_dim;
        if c == 0
            || c != parts.t5_cfg.hidden_size
            || parts.sa_cfg.prompt_max_length == 0
            || parts.padding_embedding.elem_count() != c
            || parts.seconds_b.elem_count() != c
            || parts.seconds_w.rank() != 2
            || parts.seconds_w.dims()[0] != c
            || parts.seconds_w.dims()[1] != FOURIER_DIM
            || parts.tokenizer.vocab_size() != parts.t5_cfg.vocab_size
            || parts.t5_weights.embed_tokens.dims()
                != [parts.t5_cfg.vocab_size, parts.t5_cfg.hidden_size]
            || parts.t5_weights.layers.len() != parts.t5_cfg.num_hidden_layers
        {
            return Err(Error::validation("SfxConditioner parts dimension mismatch"));
        }
        Ok(Self { parts })
    }

    pub fn load_from_packed(
        packed: &PackedGguf,
        sa_cfg: StableAudioConfig,
        t5_cfg: T5GemmaConfig,
        tracker: &mut StrictLoadTracker,
        device: &Device,
    ) -> Result<Self> {
        let src: &GgufSource = packed.gguf_source();
        let tokenizer =
            SfxTokenizer::from_packed(packed, t5_cfg.t5_pad_token_id, t5_cfg.vocab_size)?;
        let t5_weights = T5EncoderWeights::load(src, &t5_cfg, tracker, device)?;
        let mut load_mw = |key: &str| -> Result<Tensor> {
            let t = src.tensor(key, device)?;
            tracker.record_loaded(key)?;
            Ok(t)
        };
        let seconds_w = load_mw(
            "model_weights/conditioner.conditioners.seconds_total.embedder.embedding.1.weight",
        )?;
        let seconds_b = load_mw(
            "model_weights/conditioner.conditioners.seconds_total.embedder.embedding.1.bias",
        )?;
        let padding_embedding =
            load_mw("model_weights/conditioner.conditioners.prompt.padding_embedding")?;
        Self::from_parts(SfxConditionerParts {
            tokenizer,
            sa_cfg,
            t5_cfg,
            t5_weights,
            seconds_w,
            seconds_b,
            padding_embedding,
            device: device.clone(),
        })
    }

    pub fn encode(&self, prompt: &str, duration_sec: f64) -> Result<ConditionedText> {
        let p = &self.parts;
        let tok = p
            .tokenizer
            .encode_prompt(prompt, p.sa_cfg.prompt_max_length)?;
        let t5_out = t5_encode(&p.t5_weights, &p.t5_cfg, &tok.input_ids, tok.valid_len)?;
        let fourier = seconds_fourier_features(
            duration_sec,
            p.sa_cfg.seconds_min,
            p.sa_cfg.seconds_max,
            !p.sa_cfg.medium_architecture,
        )?;
        let sec_emb = seconds_embedding_from_fourier(&fourier, &p.seconds_w, &p.seconds_b)?;
        assemble_conditioned(&t5_out, &tok.attention_mask, &p.padding_embedding, &sec_emb)
    }
}
