//! SFX duration-to-latent shape, padding mask and postprocess math.

use num_traits::ToPrimitive;

use crate::error::{Error, Result};

use super::config::StableAudioConfig;

#[derive(Clone, Debug, PartialEq)]
pub struct LatentPlan {
    pub audio_sample_size: usize,
    pub latent_tokens: usize,
    pub padding_mask: Vec<f32>,
    pub effective_seq_len: usize,
    pub valid_latent_tokens: usize,
    pub max_seconds: f64,
    pub clamped_duration_sec: f64,
}

fn round_up(v: usize, multiple: usize) -> Result<usize> {
    if multiple == 0 {
        return Err(Error::validation("round_up multiple must be positive"));
    }
    v.div_ceil(multiple)
        .checked_mul(multiple)
        .ok_or_else(|| Error::validation("round_up overflow"))
}

pub fn plan_latent_shape(
    cfg: &StableAudioConfig,
    duration_sec: f64,
    padding_seconds: f64,
) -> Result<LatentPlan> {
    if cfg.sample_rate == 0
        || cfg.downsampling_ratio == 0
        || cfg.sample_size == 0
        || !duration_sec.is_finite()
        || duration_sec <= 0.0
        || !padding_seconds.is_finite()
        || padding_seconds < 0.0
    {
        return Err(Error::validation(
            "invalid duration/padding or config dimensions",
        ));
    }
    let sr_f = cfg
        .sample_rate
        .to_f32()
        .ok_or_else(|| Error::validation("sr f32"))?;
    let ratio = cfg.downsampling_ratio;
    let align = cfg.latent_align.max(1);
    let max_seconds = cfg.max_seconds();
    let clamped = duration_sec.min(max_seconds);
    let dur_f = clamped
        .to_f32()
        .ok_or_else(|| Error::validation("dur f32"))?;
    let pad_f = padding_seconds
        .to_f32()
        .ok_or_else(|| Error::validation("pad f32"))?;
    let ratio_f = ratio
        .to_f32()
        .ok_or_else(|| Error::validation("ratio f32"))?;

    let padded_audio = ((dur_f + pad_f) * sr_f).trunc();
    let padded_usize = padded_audio
        .to_usize()
        .ok_or_else(|| Error::validation("padded audio size conversion failed"))?;
    let target1 = round_up(padded_usize, ratio)?;
    let target2 = round_up(target1, ratio.saturating_mul(align))?;
    let audio_sample_size = target2.min(cfg.sample_size);
    let latent_tokens = audio_sample_size / ratio;

    let raw_audio = (dur_f * sr_f)
        .trunc()
        .to_usize()
        .ok_or_else(|| Error::validation("raw audio usize"))?;
    let raw_effective = raw_audio.div_ceil(ratio);
    let headroom = ((pad_f * sr_f) / ratio_f).trunc().to_usize().unwrap_or(0);
    let valid = latent_tokens.min(raw_effective.saturating_add(headroom));
    let mut mask = vec![0.0f32; latent_tokens];
    for x in mask.iter_mut().take(valid) {
        *x = 1.0;
    }

    Ok(LatentPlan {
        audio_sample_size,
        latent_tokens,
        padding_mask: mask,
        effective_seq_len: raw_effective,
        valid_latent_tokens: valid,
        max_seconds,
        clamped_duration_sec: clamped,
    })
}

pub fn postprocess_audio(
    samples: &[f32],
    cfg: &StableAudioConfig,
    plan: &LatentPlan,
    duration_sec: f64,
) -> Result<Vec<f32>> {
    if cfg.sample_rate == 0
        || cfg.audio_channels == 0
        || cfg.downsampling_ratio == 0
        || plan.latent_tokens == 0
        || plan.padding_mask.len() != plan.latent_tokens
        || !duration_sec.is_finite()
        || duration_sec <= 0.0
    {
        return Err(Error::validation(
            "postprocess invalid config/plan/duration",
        ));
    }
    let sr_f = cfg
        .sample_rate
        .to_f32()
        .ok_or_else(|| Error::validation("sr f32"))?;
    let d_f = duration_sec
        .to_f32()
        .ok_or_else(|| Error::validation("dur f32"))?;
    let raw_frames = (d_f * sr_f).trunc().to_usize().unwrap_or(0);
    let target_frames = raw_frames.min(plan.audio_sample_size);
    if target_frames == 0 {
        return Err(Error::validation("postprocess zero target frames"));
    }
    let ch = cfg.audio_channels;
    let total_out = target_frames
        .checked_mul(ch)
        .ok_or_else(|| Error::validation("postprocess output length overflow"))?;
    if samples.len() < total_out {
        return Err(Error::validation(
            "samples buffer shorter than target frames",
        ));
    }
    let mut out = Vec::with_capacity(total_out);
    for (idx, &s) in samples.iter().take(total_out).enumerate() {
        let frame = idx / ch;
        let lt = (frame / cfg.downsampling_ratio).min(plan.latent_tokens - 1);
        let v = s * plan.padding_mask[lt];
        if !v.is_finite() {
            return Err(Error::validation(
                "postprocess encountered non-finite sample",
            ));
        }
        out.push(v.clamp(-1.0, 1.0));
    }
    Ok(out)
}
