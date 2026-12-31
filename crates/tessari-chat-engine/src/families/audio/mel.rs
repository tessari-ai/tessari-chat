//! Short-time Fourier transform, periodic windows, mel filterbanks and silence trimming.

use num_traits::ToPrimitive;
use rustfft::num_complex::Complex32;
use rustfft::FftPlanner;

use crate::error::{Error, Result};

#[derive(Clone, Copy)]
enum SpecScale {
    Power,
    MagWithEps,
}

struct MelPlan {
    n_fft: usize,
    hop: usize,
    n_mels: usize,
    center_reflect: bool,
    manual_pad: usize,
}

/// Computes a periodic Hann window of length `win`: `0.5 - 0.5*cos(2*pi*n/win)`.
pub fn periodic_hann(win: usize) -> Vec<f32> {
    if win == 0 {
        return Vec::new();
    }
    let wf = win.to_f64().unwrap_or(1.0);
    (0..win)
        .map(|n| {
            let nf = n.to_f64().unwrap_or(0.0);
            let v = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * nf / wf).cos();
            v.to_f32().unwrap_or(0.0)
        })
        .collect()
}

/// Maps a possibly negative or over-length signal index using numpy-style reflect padding rules.
pub fn reflect_index(idx: i64, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let n = len.to_i64().unwrap_or(1);
    let period = (n - 1).saturating_mul(2);
    let m = idx.rem_euclid(period);
    let r = if m < n { m } else { period - m };
    usize::try_from(r).unwrap_or(0)
}

/// Returns the source indices of a reflect-padded signal (boundary sample is not immediately repeated).
pub fn reflect_pad_indices(len: usize, pad: usize) -> Vec<usize> {
    let total = len.saturating_add(pad.saturating_mul(2));
    let pad_i = pad.to_i64().unwrap_or(0);
    (0..total)
        .map(|k| {
            let ki = k.to_i64().unwrap_or(0);
            reflect_index(ki - pad_i, len)
        })
        .collect()
}

/// Number of STFT frames for speaker mel extraction (`center = true`, hop `160`, win `400`).
pub fn ve_mel_frame_count(sample_count: usize) -> usize {
    (sample_count / 160).saturating_add(1)
}

/// Number of STFT frames when `center = false` on an already padded signal.
pub fn stft_frame_count_center_false(padded_len: usize, n_fft: usize, hop: usize) -> usize {
    if hop == 0 || padded_len < n_fft {
        return 0;
    }
    ((padded_len - n_fft) / hop).saturating_add(1)
}

/// Decodes a row-major little-endian `f32` mel filterbank matrix of shape `n_mels x n_freq`.
pub fn mel_basis_from_bytes(bytes: &[u8], n_mels: usize, n_freq: usize) -> Result<Vec<f32>> {
    let elems = n_mels
        .checked_mul(n_freq)
        .ok_or_else(|| Error::validation("mel basis element count overflow"))?;
    let expected_bytes = elems
        .checked_mul(4)
        .ok_or_else(|| Error::validation("mel basis byte count overflow"))?;
    if bytes.len() != expected_bytes {
        return Err(Error::validation(format!(
            "mel basis byte length {} != expected {expected_bytes}",
            bytes.len()
        )));
    }
    let vals: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    if !vals.iter().all(|v| v.is_finite()) {
        return Err(Error::validation("mel basis contains non-finite values"));
    }
    Ok(vals)
}

fn compute_mel_rows(
    wav: &[f32],
    plan: &MelPlan,
    basis: &[f32],
    window: &[f32],
    scale: SpecScale,
) -> Result<Vec<Vec<f32>>> {
    if wav.is_empty() {
        return Err(Error::validation("cannot compute mel of empty waveform"));
    }
    let n_freq = plan.n_fft / 2 + 1;
    if basis.len() != plan.n_mels.saturating_mul(n_freq) || window.len() != plan.n_fft {
        return Err(Error::validation("mel basis or window length mismatch"));
    }
    let padded_storage: Vec<f32> = if plan.center_reflect {
        Vec::new()
    } else {
        let indices = reflect_pad_indices(wav.len(), plan.manual_pad);
        let mut buf = Vec::with_capacity(indices.len());
        for idx in indices {
            buf.push(wav[idx]);
        }
        buf
    };
    let samples: &[f32] = if plan.center_reflect {
        &[]
    } else {
        padded_storage.as_slice()
    };

    let n_frames = if plan.center_reflect {
        stft_frame_count_center_false(wav.len() + 2 * (plan.n_fft / 2), plan.n_fft, plan.hop)
    } else {
        stft_frame_count_center_false(samples.len(), plan.n_fft, plan.hop)
    };

    let half_i64 = (plan.n_fft / 2)
        .to_i64()
        .ok_or_else(|| Error::validation("half n_fft overflow"))?;
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(plan.n_fft);
    let mut out = vec![Vec::with_capacity(n_frames); plan.n_mels];
    let mut buf = vec![Complex32::new(0.0, 0.0); plan.n_fft];
    let mut spec_vals = vec![0.0f32; n_freq];

    for t in 0..n_frames {
        for j in 0..plan.n_fft {
            let src_val = if plan.center_reflect {
                let base_idx = t.saturating_mul(plan.hop).saturating_add(j);
                let pos_i = base_idx
                    .to_i64()
                    .ok_or_else(|| Error::validation("stft position overflow"))?;
                let orig = pos_i - half_i64;
                wav[reflect_index(orig, wav.len())]
            } else {
                let base_idx = t.saturating_mul(plan.hop);
                samples[base_idx + j]
            };
            buf[j].re = src_val * window[j];
            buf[j].im = 0.0;
        }
        fft.process(&mut buf);
        for (k, c) in buf[..n_freq].iter().enumerate() {
            let p = c.re * c.re + c.im * c.im;
            spec_vals[k] = match scale {
                SpecScale::Power => p,
                SpecScale::MagWithEps => (p + 1e-9).sqrt(),
            };
        }
        for (m, row_b) in basis.chunks_exact(n_freq).enumerate() {
            let energy: f32 = row_b
                .iter()
                .zip(spec_vals.iter())
                .map(|(&b, &s)| b * s)
                .sum();
            out[m].push(energy);
        }
    }
    Ok(out)
}

/// Speaker-encoder 40-band linear-amplitude mel (`mel_power = 2.0`, reflect-centered STFT).
///
/// Returns 40 rows (one per mel band) with `ve_mel_frame_count(wav.len())` columns each.
pub fn ve_mel(wav: &[f32]) -> Result<Vec<Vec<f32>>> {
    let basis = mel_basis_from_bytes(
        include_bytes!("chatterbox/fixtures/ve_mel_basis.bin"),
        40,
        201,
    )?;
    let plan = MelPlan {
        n_fft: 400,
        hop: 160,
        n_mels: 40,
        center_reflect: true,
        manual_pad: 0,
    };
    compute_mel_rows(wav, &plan, &basis, &periodic_hann(400), SpecScale::Power)
}

/// Flow conditioning 80-band log-mel (`n_fft = 1920`, hop `480`, win `1920`, 720 reflect pad).
///
/// Each frame's mel energy `m` is mapped to `ln(max(m, 1e-5))`. Returns 80 band-major rows.
pub fn s3gen_mel(wav: &[f32]) -> Result<Vec<Vec<f32>>> {
    let basis = mel_basis_from_bytes(
        include_bytes!("chatterbox/fixtures/s3gen_mel_basis.bin"),
        80,
        961,
    )?;
    let plan = MelPlan {
        n_fft: 1_920,
        hop: 480,
        n_mels: 80,
        center_reflect: false,
        manual_pad: 720,
    };
    let mut rows = compute_mel_rows(
        wav,
        &plan,
        &basis,
        &periodic_hann(1_920),
        SpecScale::MagWithEps,
    )?;
    for row in &mut rows {
        for v in row.iter_mut() {
            *v = v.max(1e-5).ln();
        }
    }
    Ok(rows)
}

/// Frame-RMS silence trimming bounds for `top_db` below peak RMS.
///
/// Uses frame length 2048 and hop 512 with constant center padding; returns `(0, 0)`
/// when every frame is below threshold and `(start, min(len, end_frame * 512))` otherwise.
pub fn trim_indices_top_db(wav: &[f32], top_db: f32) -> (usize, usize) {
    let n = wav.len();
    if n == 0 {
        return (0, 0);
    }
    let fl = 2_048usize;
    let hop = 512usize;
    let half = fl / 2;
    let n_frames = (n / hop).saturating_add(1);
    let mut rms_vals = Vec::with_capacity(n_frames);
    for t in 0..n_frames {
        let start = t.saturating_mul(hop);
        let mut sum_sq = 0.0f64;
        for j in 0..fl {
            let pidx = start.saturating_add(j);
            let v = if pidx >= half {
                let orig = pidx - half;
                if orig < n {
                    f64::from(wav[orig])
                } else {
                    0.0
                }
            } else {
                0.0
            };
            sum_sq += v * v;
        }
        let mean = sum_sq / 2048.0;
        rms_vals.push(mean.sqrt());
    }
    let max_rms = rms_vals.iter().copied().fold(0.0f64, f64::max).max(1e-10);
    let ref_db = 20.0 * max_rms.log10();
    let mut first: Option<usize> = None;
    let mut last = 0usize;
    for (t, &r) in rms_vals.iter().enumerate() {
        let db = 20.0 * r.max(1e-10).log10() - ref_db;
        if db > -f64::from(top_db) {
            if first.is_none() {
                first = Some(t);
            }
            last = t;
        }
    }
    match first {
        Some(s) => {
            let start = s.saturating_mul(hop);
            let end = n.min(last.saturating_add(1).saturating_mul(hop));
            (start, end)
        }
        None => (0, 0),
    }
}
