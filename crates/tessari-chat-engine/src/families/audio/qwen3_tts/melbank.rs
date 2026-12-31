//! Qwen3 speaker Slaney filterbank and STFT mel frontend.

use candle_core::{Device, Tensor};
use num_traits::ToPrimitive;
use rustfft::num_complex::Complex32;
use rustfft::FftPlanner;

use crate::error::{Error, Result};
use crate::families::audio::mel;

const F_SP: f64 = 200.0 / 3.0;
const MIN_LOG_HZ: f64 = 1000.0;
const MIN_LOG_MEL: f64 = 15.0;
const LOGSTEP: f64 = 0.06875177742094912;

const SPEAKER_SR: u32 = 24000;
const SPEAKER_N_FFT: usize = 1024;
const SPEAKER_HOP: usize = 256;
const SPEAKER_N_MELS: usize = 128;
const SPEAKER_FMAX_HZ: f64 = 12000.0;
const MAG_EPS: f32 = 1e-9;
const LOG_FLOOR: f32 = 1e-5;

pub struct MelFilterbank {
    pub weights: Vec<f64>,
    pub row_hz: Vec<[f64; 3]>,
    pub n_mels: usize,
    pub n_freq: usize,
}

pub fn slaney_hz_to_mel(hz: f64) -> f64 {
    if hz >= MIN_LOG_HZ {
        MIN_LOG_MEL + (hz / MIN_LOG_HZ).ln() / LOGSTEP
    } else {
        hz / F_SP
    }
}

pub fn slaney_mel_to_hz(mel: f64) -> f64 {
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * ((mel - MIN_LOG_MEL) * LOGSTEP).exp()
    } else {
        mel * F_SP
    }
}

pub fn mel_triangle_raw(freq_hz: f64, left_hz: f64, center_hz: f64, right_hz: f64) -> f64 {
    if freq_hz <= left_hz || freq_hz >= right_hz {
        return 0.0;
    }
    let up = (freq_hz - left_hz) / (center_hz - left_hz).max(1e-12);
    let down = (right_hz - freq_hz) / (right_hz - center_hz).max(1e-12);
    up.min(down).max(0.0)
}

fn u_to_f64(v: usize) -> Result<f64> {
    v.to_f64()
        .ok_or_else(|| Error::validation("usize to f64 conversion failed"))
}

pub fn slaney_filterbank(
    sample_rate: u32,
    n_fft: usize,
    n_mels: usize,
    fmin_hz: f64,
    fmax_hz: f64,
) -> Result<MelFilterbank> {
    if sample_rate == 0
        || n_fft < 2
        || n_mels == 0
        || !fmin_hz.is_finite()
        || !fmax_hz.is_finite()
        || fmin_hz < 0.0
        || fmax_hz <= fmin_hz
        || fmax_hz > f64::from(sample_rate)
    {
        return Err(Error::validation("slaney filterbank invalid parameters"));
    }
    let n_freq = n_fft / 2 + 1;
    let mel_min = slaney_hz_to_mel(fmin_hz);
    let mel_max = slaney_hz_to_mel(fmax_hz);
    let denom = u_to_f64(
        n_mels
            .checked_add(1)
            .ok_or_else(|| Error::validation("mel count overflow"))?,
    )?;
    let mut mel_points = Vec::with_capacity(n_mels.saturating_add(2));
    for i in 0..=n_mels.saturating_add(1) {
        mel_points.push(mel_min + (mel_max - mel_min) * u_to_f64(i)? / denom);
    }
    let hz_points: Vec<f64> = mel_points.iter().map(|&m| slaney_mel_to_hz(m)).collect();
    let mut row_hz = Vec::with_capacity(n_mels);
    let mut weights = Vec::with_capacity(n_mels * n_freq);
    let sr_half = f64::from(sample_rate) * 0.5;
    let nyq_div = u_to_f64(n_freq - 1)?;
    for m in 0..n_mels {
        let l = hz_points[m];
        let c = hz_points[m + 1];
        let r = hz_points[m + 2];
        row_hz.push([l, c, r]);
        let enorm = 2.0 / (r - l).max(1e-12);
        for k in 0..n_freq {
            let f = sr_half * u_to_f64(k)? / nyq_div;
            weights.push(mel_triangle_raw(f, l, c, r) * enorm);
        }
    }
    Ok(MelFilterbank {
        weights,
        row_hz,
        n_mels,
        n_freq,
    })
}

fn linear_resample_exact(samples: &[f32], src_sr: u32, out_len: usize) -> Result<Vec<f32>> {
    let n = samples.len();
    if n == 0 || out_len == 0 || src_sr == 0 {
        return Err(Error::validation("resample requires non-empty input"));
    }
    if src_sr == SPEAKER_SR && out_len == n {
        return Ok(samples.to_vec());
    }
    let n_last = u_to_f64(n - 1)?;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = u_to_f64(i)? * f64::from(src_sr) / f64::from(SPEAKER_SR);
        let pos_clamped = pos.max(0.0).min(n_last);
        let base = pos_clamped
            .floor()
            .to_usize()
            .ok_or_else(|| Error::validation("resample index conversion failed"))?
            .min(n - 1);
        let next = base.saturating_add(1).min(n - 1);
        let frac = (pos_clamped - u_to_f64(base)?).clamp(0.0, 1.0);
        let val = f64::from(samples[base]) * (1.0 - frac) + f64::from(samples[next]) * frac;
        out.push(
            val.to_f32()
                .ok_or_else(|| Error::validation("resample f32 overflow"))?,
        );
    }
    Ok(out)
}

pub fn compute_qwen3_speaker_mel(
    samples: &[f32],
    sample_rate: u32,
    device: &Device,
) -> Result<Tensor> {
    if sample_rate == 0 || samples.is_empty() || samples.iter().any(|v| !v.is_finite()) {
        return Err(Error::validation(
            "speaker mel requires non-empty finite samples and sr>0",
        ));
    }
    let sr_usize = usize::try_from(sample_rate)
        .map_err(|_| Error::validation("sample_rate usize overflow"))?;
    let scaled = samples
        .len()
        .checked_mul(usize::try_from(SPEAKER_SR).map_err(|_| Error::validation("sr overflow"))?)
        .ok_or_else(|| Error::validation("resampled length overflow"))?;
    let target_len = scaled.div_ceil(sr_usize);
    let resampled = linear_resample_exact(samples, sample_rate, target_len)?;

    let pad = (SPEAKER_N_FFT - SPEAKER_HOP) / 2;
    let pad_idx = mel::reflect_pad_indices(resampled.len(), pad);
    let padded: Vec<f32> = pad_idx.iter().map(|&i| resampled[i]).collect();
    let frames = mel::stft_frame_count_center_false(padded.len(), SPEAKER_N_FFT, SPEAKER_HOP);
    if frames == 0 {
        return Err(Error::validation("speaker mel produced zero STFT frames"));
    }

    let fb = slaney_filterbank(
        SPEAKER_SR,
        SPEAKER_N_FFT,
        SPEAKER_N_MELS,
        0.0,
        SPEAKER_FMAX_HZ,
    )?;
    let n_freq = fb.n_freq;
    let mut basis_t = vec![0.0f64; n_freq * SPEAKER_N_MELS];
    for m in 0..SPEAKER_N_MELS {
        for k in 0..n_freq {
            basis_t[k * SPEAKER_N_MELS + m] = fb.weights[m * n_freq + k];
        }
    }

    let window = mel::periodic_hann(SPEAKER_N_FFT);
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(SPEAKER_N_FFT);
    let mut buf = vec![Complex32::new(0.0, 0.0); SPEAKER_N_FFT];
    let mut mel_vals = vec![0.0f32; SPEAKER_N_MELS * frames];
    let mut spec_mag = vec![0.0f64; n_freq];

    for t in 0..frames {
        let start = t
            .checked_mul(SPEAKER_HOP)
            .ok_or_else(|| Error::validation("STFT offset overflow"))?;
        for j in 0..SPEAKER_N_FFT {
            buf[j].re = padded[start + j] * window[j];
            buf[j].im = 0.0;
        }
        fft.process(&mut buf);
        for k in 0..n_freq {
            let mag = (buf[k].re * buf[k].re + buf[k].im * buf[k].im).sqrt();
            spec_mag[k] = f64::from((mag * mag + MAG_EPS).sqrt());
        }
        for m in 0..SPEAKER_N_MELS {
            let mut acc = 0.0f64;
            for k in 0..n_freq {
                acc += basis_t[k * SPEAKER_N_MELS + m] * spec_mag[k];
            }
            let sum_f32 = acc
                .to_f32()
                .ok_or_else(|| Error::validation("mel sum overflow"))?
                .max(LOG_FLOOR);
            mel_vals[m * frames + t] = sum_f32.ln();
        }
    }
    Ok(Tensor::from_vec(
        mel_vals,
        (1, SPEAKER_N_MELS, frames),
        device,
    )?)
}
