//! Timestep distribution shifts and sampling schedule construction.

use num_traits::ToPrimitive;

use crate::error::{Error, Result};

use super::config::StableAudioConfig;

const DEFAULT_LOGSNR_ANCHOR: f32 = -6.2;
const DEFAULT_LOGSNR_END: f32 = 2.0;
const DEFAULT_LOGSNR_RATE: f32 = 0.0;
const DEFAULT_LOGSNR_ANCHOR_LENGTH: f32 = 2000.0;

pub fn shifted_logsnr_timestep(t: f32, seq_len: usize) -> f32 {
    let clamped_seq = seq_len.max(1).to_f32().unwrap_or(1.0);
    let log2_ratio = (clamped_seq / DEFAULT_LOGSNR_ANCHOR_LENGTH).log2();
    let logsnr_start = DEFAULT_LOGSNR_ANCHOR - DEFAULT_LOGSNR_RATE * log2_ratio;
    let logsnr = DEFAULT_LOGSNR_END - t * (DEFAULT_LOGSNR_END - logsnr_start);
    let out = 1.0 / (1.0 + logsnr.exp());
    if t <= 0.0 {
        return 0.0;
    }
    if t >= 1.0 {
        return 1.0;
    }
    out
}

pub fn shifted_full_timestep(cfg: &StableAudioConfig, t: f32, seq_len: usize) -> f32 {
    if t <= 0.0 {
        return 0.0;
    }
    if t >= 1.0 {
        return 1.0;
    }
    let seq_i = i64::try_from(seq_len).unwrap_or(i64::MAX);
    let min_raw = cfg.distribution_shift_min_length;
    let max_raw = cfg.distribution_shift_max_length;
    let clamped = seq_i.max(min_raw).min(max_raw);
    let min_length = min_raw.to_f32().unwrap_or(256.0);
    let max_length = max_raw.to_f32().unwrap_or(4096.0);
    let clamped_f = clamped.to_f32().unwrap_or(min_length);
    let ratio = (clamped_f - min_length) / (max_length - min_length);
    let mu = -(cfg.distribution_shift_base_shift
        + (cfg.distribution_shift_max_shift - cfg.distribution_shift_base_shift) * ratio);
    let exp_mu = mu.exp();
    let odds = 1.0 / (1.0 - t) - 1.0;
    let mut out = 1.0 - exp_mu / (exp_mu + odds);
    if cfg.distribution_shift_use_sine {
        out = (out * 0.5 * std::f32::consts::PI).sin();
    }
    out
}

pub fn shift_timestep(cfg: &StableAudioConfig, t: f32, effective_seq_len: usize) -> Result<f32> {
    match cfg.distribution_shift_type.as_str() {
        "full" => Ok(shifted_full_timestep(cfg, t, effective_seq_len)),
        "logsnr" => Ok(shifted_logsnr_timestep(t, effective_seq_len)),
        "none" => Ok(t),
        other => Err(Error::validation(format!(
            "unsupported distribution_shift type: {other}"
        ))),
    }
}

pub fn make_schedule(
    cfg: &StableAudioConfig,
    steps: usize,
    effective_seq_len: usize,
) -> Result<Vec<f32>> {
    if steps == 0 {
        return Err(Error::validation("sampling steps must be positive"));
    }
    let points = steps
        .checked_add(1)
        .ok_or_else(|| Error::validation("schedule points overflow"))?;
    let denom = points
        .saturating_sub(1)
        .to_f32()
        .ok_or_else(|| Error::validation("schedule denominator conversion failed"))?;
    let mut schedule = Vec::with_capacity(points);
    for i in 0..points {
        let i_f = i
            .to_f32()
            .ok_or_else(|| Error::validation("schedule index conversion failed"))?;
        let linear = 1.0_f32 * (1.0 - i_f / denom);
        schedule.push(shift_timestep(cfg, linear, effective_seq_len)?);
    }
    schedule[0] = 1.0;
    schedule[steps] = 0.0;
    Ok(schedule)
}
