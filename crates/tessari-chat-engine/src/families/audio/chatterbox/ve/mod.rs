//! Speaker encoder (LSTM recurrent network with linear projection and partial utterance aggregation).

pub mod lstm;

#[cfg(test)]
mod goldens;
#[cfg(test)]
mod tests;

use std::collections::BTreeSet;
use std::path::Path;

use candle_core::{Device, Tensor};
use num_traits::ToPrimitive;

use crate::error::{Error, Result};
use crate::weights::{PtCheckpoint, StrictLoadTracker};

/// Exact number of tensors in the speaker encoder checkpoint archive.
pub const VE_TENSOR_COUNT: usize = 16;

/// Returns the exact 16 expected checkpoint tensor keys of the speaker encoder.
pub fn expected_ve_tensor_keys() -> BTreeSet<String> {
    let mut s = BTreeSet::new();
    for layer in 0..3 {
        for part in ["weight_ih", "weight_hh", "bias_ih", "bias_hh"] {
            s.insert(format!("lstm.{part}_l{layer}"));
        }
    }
    for k in [
        "proj.weight",
        "proj.bias",
        "similarity_weight",
        "similarity_bias",
    ] {
        s.insert(k.to_string());
    }
    s
}

/// Validates that `source` key set equals the exact 16 expected speaker encoder keys.
pub fn validate_ve_key_set(source: &BTreeSet<String>) -> Result<()> {
    let expected = expected_ve_tensor_keys();
    let missing: Vec<&String> = expected.difference(source).collect();
    let extra: Vec<&String> = source.difference(&expected).collect();
    if !missing.is_empty() || !extra.is_empty() {
        return Err(Error::WeightsInvalid {
            detail: format!(
                "speaker encoder key set mismatch: missing={} extra={}",
                missing.len(),
                extra.len()
            ),
        });
    }
    Ok(())
}

/// Computes partial window count and target padded frame length for step `77`, window `160`.
pub fn partial_window_layout(n_frames: usize) -> Result<(usize, usize)> {
    if n_frames == 0 {
        return Err(Error::validation(
            "partial window layout requires positive frame count",
        ));
    }
    let nf = n_frames
        .to_i64()
        .ok_or_else(|| Error::validation("n_frames exceeds i64"))?;
    let span = (nf - 160 + 77).max(0);
    let mut n_wins = span / 77;
    let remainder = span % 77;
    if n_wins == 0 || (remainder + (160 - 77)) >= 128 {
        n_wins += 1;
    }
    let n_u =
        usize::try_from(n_wins).map_err(|_| Error::validation("n_wins usize conversion failed"))?;
    let target = 160usize
        .checked_add(
            77usize
                .checked_mul(n_u.saturating_sub(1))
                .ok_or_else(|| Error::validation("target frame multiplication overflow"))?,
        )
        .ok_or_else(|| Error::validation("target frame addition overflow"))?;
    Ok((n_u, target))
}

fn l2_normalize_vec(v: &[f32]) -> Result<Vec<f32>> {
    let norm = v
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() || norm <= 1e-20 {
        return Err(Error::validation(
            "cannot L2-normalize zero or non-finite vector",
        ));
    }
    let mut out = Vec::with_capacity(v.len());
    for &x in v {
        let val = (f64::from(x) / norm).to_f32().unwrap_or(0.0);
        out.push(val);
    }
    Ok(out)
}

fn load_ve_tensor(
    pt: &PtCheckpoint,
    tr: &mut StrictLoadTracker,
    key: &str,
    device: &Device,
) -> Result<Tensor> {
    let t = pt.tensor(key, device)?;
    tr.record_loaded(key)?;
    Ok(t)
}

/// Three-layer recurrent speaker encoder producing 256-d L2-normalized embeddings.
#[derive(Debug)]
pub struct VoiceEncoder {
    lstm_layers: Vec<lstm::LstmLayerWeights>,
    proj_w: Tensor,
    proj_b: Tensor,
    /// Training similarity scale parameter retained from checkpoint for complete strict accounting.
    pub similarity_weight: Tensor,
    /// Training similarity bias parameter retained from checkpoint for complete strict accounting.
    pub similarity_bias: Tensor,
    device: Device,
}

impl VoiceEncoder {
    /// Strictly loads all 16 tensors from `ve.pt` onto `device` with zero allowlist exemptions.
    pub fn load_from_pt(path: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let pt = PtCheckpoint::open(path)?;
        let present: BTreeSet<String> = pt.tensor_paths().into_iter().collect();
        validate_ve_key_set(&present)?;
        let expected = expected_ve_tensor_keys();
        let mut tr = StrictLoadTracker::new(expected.clone(), present);
        let mut layers = Vec::with_capacity(3);
        for l in 0..3 {
            layers.push(lstm::LstmLayerWeights {
                w_ih: load_ve_tensor(&pt, &mut tr, &format!("lstm.weight_ih_l{l}"), device)?,
                w_hh: load_ve_tensor(&pt, &mut tr, &format!("lstm.weight_hh_l{l}"), device)?,
                b_ih: load_ve_tensor(&pt, &mut tr, &format!("lstm.bias_ih_l{l}"), device)?,
                b_hh: load_ve_tensor(&pt, &mut tr, &format!("lstm.bias_hh_l{l}"), device)?,
            });
        }
        let proj_w = load_ve_tensor(&pt, &mut tr, "proj.weight", device)?;
        let proj_b = load_ve_tensor(&pt, &mut tr, "proj.bias", device)?;
        let similarity_weight = load_ve_tensor(&pt, &mut tr, "similarity_weight", device)?;
        let similarity_bias = load_ve_tensor(&pt, &mut tr, "similarity_bias", device)?;
        if tr.loaded_count() != VE_TENSOR_COUNT {
            return Err(Error::WeightsInvalid {
                detail: format!(
                    "speaker encoder loaded {} != {}",
                    tr.loaded_count(),
                    VE_TENSOR_COUNT
                ),
            });
        }
        tr.finish(&[])?;
        Ok(Self {
            lstm_layers: layers,
            proj_w,
            proj_b,
            similarity_weight,
            similarity_bias,
            device: device.clone(),
        })
    }

    /// Computes a 256-d speaker embedding from time-major mel matrix (`n_frames` rows of 40 mel bands).
    pub fn embed_mel_time_major(&self, mel_tm: &[f32], n_frames: usize) -> Result<Vec<f32>> {
        let expected_elems = n_frames
            .checked_mul(40)
            .ok_or_else(|| Error::validation("mel frame element count overflow"))?;
        if n_frames == 0 || mel_tm.len() != expected_elems {
            return Err(Error::validation(
                "mel_tm length must equal n_frames * 40 with n_frames > 0",
            ));
        }
        let (n_partials, target_len) = partial_window_layout(n_frames)?;
        // Matches inference: mel buffer is only padded when target_len > n_frames and never truncated.
        let padded_frames = n_frames.max(target_len);
        let padded_elems = padded_frames
            .checked_mul(40)
            .ok_or_else(|| Error::validation("padded mel buffer overflow"))?;
        let mut padded = vec![0.0f32; padded_elems];
        padded[..expected_elems].copy_from_slice(mel_tm);
        let mut partials_flat = Vec::with_capacity(n_partials * 160 * 40);
        for i in 0..n_partials {
            let row_start = i.saturating_mul(77);
            let s = row_start * 40;
            let e = s + 160 * 40;
            partials_flat.extend_from_slice(&padded[s..e]);
        }
        let x = Tensor::from_vec(partials_flat, (n_partials, 160, 40), &self.device)?;
        let out = lstm::lstm_sequence_forward(&self.lstm_layers, &x, 256)?;
        let last_h = out
            .h_last
            .last()
            .ok_or_else(|| Error::validation("lstm returned no final hidden state"))?;
        let proj = last_h
            .matmul(&self.proj_w.t()?)?
            .broadcast_add(&self.proj_b)?
            .relu()?;
        let rows = proj.to_vec2::<f32>()?;
        let mut normed_partials = Vec::with_capacity(rows.len());
        for r in &rows {
            normed_partials.push(l2_normalize_vec(r)?);
        }
        let mut mean = vec![0.0f64; 256];
        for p in &normed_partials {
            for (j, &val) in p.iter().enumerate() {
                mean[j] += f64::from(val);
            }
        }
        let np_f = n_partials.to_f64().unwrap_or(1.0);
        let mean_f32: Vec<f32> = mean
            .iter()
            .map(|&m| (m / np_f).to_f32().unwrap_or(0.0))
            .collect();
        l2_normalize_vec(&mean_f32)
    }
}
