//! Kaldi-compatible 80-band fbank feature extraction with CMVN per-utterance mean subtraction.

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;
use rustfft::num_complex::Complex32;
use rustfft::FftPlanner;
use std::sync::OnceLock;

use crate::error::{Error, Result};

const SR: f32 = 16_000.0;
const WIN_SIZE: usize = 400;
const WIN_SHIFT: usize = 160;
const PAD_WIN: usize = 512;
const N_MELS: usize = 80;
const PREEMPH: f32 = 0.97;

fn mel_scale_hz(f: f32) -> f32 {
    1127.0 * (1.0 + f / 700.0).ln()
}

fn mel_matrix() -> &'static [f32] {
    static CACHE: OnceLock<Vec<f32>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let fft_bin_width = SR / 512.0;
        let low = mel_scale_hz(20.0);
        let high = mel_scale_hz(8000.0);
        let delta = (high - low) / 81.0;
        let mut out = Vec::with_capacity(N_MELS * 256);
        for b in 0..N_MELS {
            let bf = b.to_f32().unwrap_or(0.0);
            let left_m = low + bf * delta;
            let cent_m = low + (bf + 1.0) * delta;
            let right_m = low + (bf + 2.0) * delta;
            for k in 0..256 {
                let freq = (k.to_f32().unwrap_or(0.0)) * fft_bin_width;
                let m = mel_scale_hz(freq);
                let up = (m - left_m) / (cent_m - left_m);
                let down = (right_m - m) / (right_m - cent_m);
                out.push(up.min(down).max(0.0));
            }
        }
        out
    })
}

fn povey_window() -> Vec<f32> {
    (0..WIN_SIZE)
        .map(|n| {
            let nf = n.to_f32().unwrap_or(0.0);
            let denom = (WIN_SIZE - 1).to_f32().unwrap_or(399.0);
            let h = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * nf / denom).cos();
            h.max(0.0).powf(0.85)
        })
        .collect()
}

/// Computes Kaldi fbank returning `m` time-major rows of 80 bands (`m = 1 + (L - 400) / 160` when `L >= 400`).
pub(crate) fn kaldi_fbank_80(wav16: &[f32]) -> Result<Vec<Vec<f32>>> {
    if wav16.len() < WIN_SIZE {
        return Err(Error::validation(
            "waveform shorter than Kaldi 400-sample window",
        ));
    }
    let m = 1 + (wav16.len() - WIN_SIZE) / WIN_SHIFT;
    let win = povey_window();
    let basis = mel_matrix();
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(PAD_WIN);
    let mut buf = vec![Complex32::new(0.0, 0.0); PAD_WIN];
    let mut out = vec![vec![0.0f32; N_MELS]; m];

    for (t, out_row) in out.iter_mut().enumerate().take(m) {
        let off = t * WIN_SHIFT;
        let frame = &wav16[off..off + WIN_SIZE];
        let mean: f32 = frame.iter().sum::<f32>() / 400.0f32;
        for j in 0..WIN_SIZE {
            let s = frame[j] - mean;
            let prev = if j == 0 { s } else { frame[j - 1] - mean };
            let y = s - PREEMPH * prev;
            buf[j].re = y * win[j];
            buf[j].im = 0.0;
        }
        for slot in buf.iter_mut().skip(WIN_SIZE) {
            slot.re = 0.0;
            slot.im = 0.0;
        }
        fft.process(&mut buf);
        let mut pow = [0.0f32; 256];
        for (k, item) in pow.iter_mut().enumerate() {
            *item = buf[k].re * buf[k].re + buf[k].im * buf[k].im;
        }
        for b in 0..N_MELS {
            let brow = &basis[b * 256..(b + 1) * 256];
            let mut e = 0.0f32;
            for k in 0..256 {
                e += brow[k] * pow[k];
            }
            out_row[b] = e.max(f32::EPSILON).ln();
        }
    }
    Ok(out)
}

/// Computes Kaldi fbank and subtracts per-band mean over all frames, returning `[1, m, 80]` tensor.
pub(crate) fn extract_feature_80(device: &Device, wav16: &[f32]) -> Result<Tensor> {
    let rows = kaldi_fbank_80(wav16)?;
    let m = rows.len();
    if m == 0 {
        return Err(Error::validation("empty fbank frames"));
    }
    let mf = m.to_f32().ok_or_else(|| Error::validation("m f32"))?;
    let mut mean = [0.0f32; N_MELS];
    for r in &rows {
        for b in 0..N_MELS {
            mean[b] += r[b];
        }
    }
    for v in &mut mean {
        *v /= mf;
    }
    let mut flat = Vec::with_capacity(m * N_MELS);
    for r in &rows {
        for b in 0..N_MELS {
            flat.push(r[b] - mean[b]);
        }
    }
    Ok(Tensor::from_vec(flat, (1, m, N_MELS), device)?.to_dtype(DType::F32)?)
}
