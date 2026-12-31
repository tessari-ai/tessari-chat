//! Short-time Fourier transform and inverse STFT for HiFT (`n_fft = 16`, `hop = 4`, periodic Hann).

use rustfft::num_complex::Complex32;
use rustfft::FftPlanner;

use crate::error::{Error, Result};
use crate::families::audio::mel::{periodic_hann, reflect_index};

const N_FFT: usize = 16;
const HOP: usize = 4;
const N_BINS: usize = 9;

/// Computes real and imaginary STFT parts of shape `[9][F]` using reflect centering and periodic Hann 16.
pub(crate) type StftParts = (Vec<Vec<f32>>, Vec<Vec<f32>>);

pub(crate) fn stft_real_imag_16(x: &[f32]) -> Result<StftParts> {
    if x.is_empty() {
        return Err(Error::validation("STFT input must be non-empty"));
    }
    let win = periodic_hann(N_FFT);
    let n_frames = 1 + x.len() / HOP;
    let half_i = i64::try_from(N_FFT / 2).map_err(|_| Error::validation("half i64"))?;
    let hop_i = i64::try_from(HOP).map_err(|_| Error::validation("hop i64"))?;
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N_FFT);
    let mut real = vec![vec![0.0f32; n_frames]; N_BINS];
    let mut imag = vec![vec![0.0f32; n_frames]; N_BINS];
    let mut buf = vec![Complex32::new(0.0, 0.0); N_FFT];

    for t in 0..n_frames {
        let base = i64::try_from(t)
            .ok()
            .and_then(|v| v.checked_mul(hop_i))
            .ok_or_else(|| Error::validation("STFT frame offset overflow"))?;
        for j in 0..N_FFT {
            let jj = i64::try_from(j).map_err(|_| Error::validation("j i64"))?;
            let pos = base
                .checked_add(jj)
                .ok_or_else(|| Error::validation("pos overflow"))?
                - half_i;
            let idx = reflect_index(pos, x.len());
            let wv = win[j];
            buf[j].re = x[idx] * wv;
            buf[j].im = 0.0;
        }
        fft.process(&mut buf);
        for k in 0..N_BINS {
            real[k][t] = buf[k].re;
            imag[k][t] = buf[k].im;
        }
    }
    Ok((real, imag))
}

/// Reconstructs waveform from complex spectrum parts (`[9][F]`) via windowed overlap-add ISTFT.
pub(crate) fn istft_from_complex_16(real: &[Vec<f32>], imag: &[Vec<f32>]) -> Result<Vec<f32>> {
    if real.len() != N_BINS || imag.len() != N_BINS || real[0].is_empty() {
        return Err(Error::validation("ISTFT expects 9 non-empty spectrum rows"));
    }
    let n_frames = real[0].len();
    for row in real.iter().chain(imag.iter()) {
        if row.len() != n_frames {
            return Err(Error::validation(
                "ISTFT spectrum rows must have equal frame count",
            ));
        }
    }
    let win = periodic_hann(N_FFT);
    let n_t = n_frames
        .checked_sub(1)
        .ok_or_else(|| Error::validation("ISTFT needs at least one frame"))?;
    let out_len = n_t
        .checked_mul(HOP)
        .ok_or_else(|| Error::validation("ISTFT output length overflow"))?;
    let full_len = out_len
        .checked_add(N_FFT)
        .ok_or_else(|| Error::validation("ISTFT buffer length overflow"))?;
    let mut acc = vec![0.0f32; full_len];
    let mut env = vec![0.0f32; full_len];
    let mut planner = FftPlanner::<f32>::new();
    let ifft = planner.plan_fft_inverse(N_FFT);
    let mut buf = vec![Complex32::new(0.0, 0.0); N_FFT];
    let inv_n = 1.0f32 / 16.0f32;

    for t in 0..n_frames {
        for k in 0..N_BINS {
            buf[k].re = real[k][t];
            buf[k].im = imag[k][t];
        }
        for k in 1..8 {
            let mirror = N_FFT - k;
            buf[mirror].re = real[k][t];
            buf[mirror].im = -imag[k][t];
        }
        ifft.process(&mut buf);
        let offset = t * HOP;
        for j in 0..N_FFT {
            let y = buf[j].re * inv_n * win[j];
            acc[offset + j] += y;
            env[offset + j] += win[j] * win[j];
        }
    }

    let start = N_FFT / 2;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let e = env[start + i].max(1e-20);
        out.push(acc[start + i] / e);
    }
    Ok(out)
}

/// Computes HiFT inverse transform from magnitude and phase planes (clip to `1e2`, `cos`/`sin` projection).
pub(crate) fn istft_mag_phase_16(magnitude: &[Vec<f32>], phase: &[Vec<f32>]) -> Result<Vec<f32>> {
    if magnitude.len() != N_BINS || phase.len() != N_BINS || magnitude[0].is_empty() {
        return Err(Error::validation(
            "istft_mag_phase_16 expects [9][F] planes",
        ));
    }
    let mut real = vec![vec![0.0f32; magnitude[0].len()]; N_BINS];
    let mut imag = vec![vec![0.0f32; magnitude[0].len()]; N_BINS];
    for k in 0..N_BINS {
        if magnitude[k].len() != magnitude[0].len() || phase[k].len() != magnitude[0].len() {
            return Err(Error::validation("istft_mag_phase_16 row lengths mismatch"));
        }
        for t in 0..magnitude[0].len() {
            let m = magnitude[k][t].min(100.0);
            let ph = phase[k][t];
            real[k][t] = m * ph.cos();
            imag[k][t] = m * ph.sin();
        }
    }
    istft_from_complex_16(&real, &imag)
}
