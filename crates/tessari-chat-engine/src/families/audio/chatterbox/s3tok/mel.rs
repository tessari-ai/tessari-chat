//! Log-mel spectrogram frontend for S3 speech tokenizer (`128` mel bins, power STFT, dynamic range clamp).

use rustfft::num_complex::Complex32;
use rustfft::FftPlanner;

use crate::error::{Error, Result};
use crate::families::audio::mel::reflect_index;

/// Computes log-mel band-major rows (`128` rows) from 16 kHz waveform, basis `128x201` and `400`-len window.
///
/// Uses centered reflect-padded STFT of `n_fft=400` and hop `160`, drops the final frame, computes power
/// spectrum, applies mel basis, `log10(clamp(m, 1e-10))`, clamps below `global_max - 8.0` and maps `(x+4)/4`.
pub fn s3_log_mel_from_basis(
    wav16: &[f32],
    basis: &[f32],
    window: &[f32],
) -> Result<Vec<Vec<f32>>> {
    if basis.len() != 128 * 201 || window.len() != 400 {
        return Err(Error::validation(
            "s3 log-mel expects 128x201 basis and 400-length window",
        ));
    }
    if wav16.is_empty() {
        return Err(Error::validation(
            "cannot compute s3 log-mel of empty waveform",
        ));
    }
    if !window.iter().all(|v| v.is_finite()) {
        return Err(Error::validation("s3 window contains non-finite values"));
    }

    let n = wav16.len();
    let t_total = (n / 160).saturating_add(1);
    let t_used = t_total.saturating_sub(1);
    if t_used == 0 {
        return Err(Error::validation("waveform too short for s3 log-mel hop"));
    }

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(400);
    let mut buf = [Complex32::new(0.0, 0.0); 400];
    let mut frame_powers = Vec::with_capacity(t_used);
    for t in 0..t_used {
        for j in 0..400 {
            let pos = t.saturating_mul(160).saturating_add(j);
            let pos_i = i64::try_from(pos).map_err(|_| Error::validation("stft index overflow"))?;
            let orig = pos_i - 200;
            let idx = reflect_index(orig, n);
            buf[j].re = wav16[idx] * window[j];
            buf[j].im = 0.0;
        }
        fft.process(&mut buf);
        let pow: Vec<f32> = buf[..201]
            .iter()
            .map(|c| c.re * c.re + c.im * c.im)
            .collect();
        frame_powers.push(pow);
    }

    let mut band_energy = vec![vec![0.0f32; t_used]; 128];
    for (t, pw) in frame_powers.iter().enumerate() {
        for m in 0..128 {
            let row_b = &basis[m * 201..(m + 1) * 201];
            let e: f32 = row_b.iter().zip(pw.iter()).map(|(&b, &p)| b * p).sum();
            band_energy[m][t] = e.max(1e-10).log10();
        }
    }
    let max_log = band_energy
        .iter()
        .flat_map(|r| r.iter().copied())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_log.is_finite() {
        return Err(Error::validation("s3 log-mel max is non-finite"));
    }
    for row in &mut band_energy {
        for v in row.iter_mut() {
            *v = (v.max(max_log - 8.0) + 4.0) / 4.0;
        }
    }
    Ok(band_energy)
}
