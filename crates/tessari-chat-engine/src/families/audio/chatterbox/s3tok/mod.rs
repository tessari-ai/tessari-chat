//! S3 discrete speech tokenizer (mel frontend, strided convolution encoder, FSMN blocks and FSQ).

pub mod attn;
pub mod encoder;
pub mod mel;
pub mod quant;

#[cfg(test)]
mod goldens;
#[cfg(test)]
mod tests;

use std::collections::BTreeSet;
use std::path::Path;

use candle_core::Device;

use crate::error::{Error, Result};
use crate::weights::{PtCheckpoint, StrictLoadTracker};

/// Exact number of checkpoint tensors owned by `tokenizer.*` (including mel filter and window buffers).
pub const S3TOK_TENSOR_COUNT: usize = 104;

/// Output token IDs and valid token length from S3 speech tokenizer forward.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct S3TokOutput {
    /// 1D speech token IDs (range `0..6561`).
    pub tokens: Vec<i64>,
    /// Valid token count computed by encoder length propagation.
    pub code_len: usize,
}

/// Returns the exact set of 104 full `tokenizer.*` checkpoint keys.
pub fn expected_s3tok_full_keys() -> BTreeSet<String> {
    let mut rel = Vec::new();
    rel.push("_mel_filters".to_string());
    rel.push("window".to_string());
    for part in ["weight", "bias"] {
        rel.push(format!("encoder.conv1.{part}"));
        rel.push(format!("encoder.conv2.{part}"));
        rel.push(format!("quantizer._codebook.project_down.{part}"));
    }
    let per_block = [
        "attn.fsmn_block.weight",
        "attn.key.weight",
        "attn.out.bias",
        "attn.out.weight",
        "attn.query.bias",
        "attn.query.weight",
        "attn.value.bias",
        "attn.value.weight",
        "attn_ln.bias",
        "attn_ln.weight",
        "mlp.0.bias",
        "mlp.0.weight",
        "mlp.2.bias",
        "mlp.2.weight",
        "mlp_ln.bias",
        "mlp_ln.weight",
    ];
    for b in 0..6 {
        for leaf in per_block {
            rel.push(format!("encoder.blocks.{b}.{leaf}"));
        }
    }
    rel.into_iter().map(|r| format!("tokenizer.{r}")).collect()
}

/// Validates `source` `tokenizer.*` keys against the exact 104 expected keys (rejects missing or extra).
pub fn validate_s3tok_key_set(source: &BTreeSet<String>) -> Result<()> {
    let expected = expected_s3tok_full_keys();
    let missing: Vec<&String> = expected.difference(source).collect();
    let extra: Vec<&String> = source.difference(&expected).collect();
    if !missing.is_empty() || !extra.is_empty() {
        return Err(Error::WeightsInvalid {
            detail: format!(
                "s3tok tokenizer key set mismatch: missing={} extra={}",
                missing.len(),
                extra.len()
            ),
        });
    }
    Ok(())
}

fn load_rel(
    pt: &PtCheckpoint,
    tr: &mut StrictLoadTracker,
    rel: &str,
    dev: &Device,
) -> Result<DeviceTensor> {
    let full = format!("tokenizer.{rel}");
    let t = pt.tensor(&full, dev)?;
    tr.record_loaded(&full)?;
    Ok(t)
}

type DeviceTensor = candle_core::Tensor;

fn load_block(
    pt: &PtCheckpoint,
    tr: &mut StrictLoadTracker,
    b: usize,
    dev: &Device,
) -> Result<encoder::BlockWeights> {
    let p = format!("encoder.blocks.{b}");
    Ok(encoder::BlockWeights {
        attn_ln_w: load_rel(pt, tr, &format!("{p}.attn_ln.weight"), dev)?,
        attn_ln_b: load_rel(pt, tr, &format!("{p}.attn_ln.bias"), dev)?,
        q_w: load_rel(pt, tr, &format!("{p}.attn.query.weight"), dev)?,
        q_b: load_rel(pt, tr, &format!("{p}.attn.query.bias"), dev)?,
        k_w: load_rel(pt, tr, &format!("{p}.attn.key.weight"), dev)?,
        v_w: load_rel(pt, tr, &format!("{p}.attn.value.weight"), dev)?,
        v_b: load_rel(pt, tr, &format!("{p}.attn.value.bias"), dev)?,
        out_w: load_rel(pt, tr, &format!("{p}.attn.out.weight"), dev)?,
        out_b: load_rel(pt, tr, &format!("{p}.attn.out.bias"), dev)?,
        fsmn_w: load_rel(pt, tr, &format!("{p}.attn.fsmn_block.weight"), dev)?,
        mlp_ln_w: load_rel(pt, tr, &format!("{p}.mlp_ln.weight"), dev)?,
        mlp_ln_b: load_rel(pt, tr, &format!("{p}.mlp_ln.bias"), dev)?,
        mlp0_w: load_rel(pt, tr, &format!("{p}.mlp.0.weight"), dev)?,
        mlp0_b: load_rel(pt, tr, &format!("{p}.mlp.0.bias"), dev)?,
        mlp2_w: load_rel(pt, tr, &format!("{p}.mlp.2.weight"), dev)?,
        mlp2_b: load_rel(pt, tr, &format!("{p}.mlp.2.bias"), dev)?,
    })
}

/// Loaded S3 speech tokenizer over local `s3gen.pt` `tokenizer.*` sub-tree.
#[derive(Debug)]
pub struct S3TokenizerModel {
    pub(crate) weights: encoder::EncoderWeights,
    pub(crate) device: Device,
}

impl S3TokenizerModel {
    /// Strictly loads all 104 `tokenizer.*` keys from local `s3gen.pt` onto `device`.
    pub fn load_from_s3gen_pt(path: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let pt = PtCheckpoint::open(path)?;
        let source: BTreeSet<String> = pt
            .tensor_paths()
            .into_iter()
            .filter(|k| k.starts_with("tokenizer."))
            .collect();
        validate_s3tok_key_set(&source)?;
        let mut tr = StrictLoadTracker::new(expected_s3tok_full_keys(), source);
        let conv1_w = load_rel(&pt, &mut tr, "encoder.conv1.weight", device)?;
        let conv1_b = load_rel(&pt, &mut tr, "encoder.conv1.bias", device)?;
        let conv2_w = load_rel(&pt, &mut tr, "encoder.conv2.weight", device)?;
        let conv2_b = load_rel(&pt, &mut tr, "encoder.conv2.bias", device)?;
        let mel_filters = load_rel(&pt, &mut tr, "_mel_filters", device)?;
        let window = load_rel(&pt, &mut tr, "window", device)?;
        let mut blocks = Vec::with_capacity(6);
        for b in 0..6 {
            blocks.push(load_block(&pt, &mut tr, b, device)?);
        }
        let quant_w = load_rel(
            &pt,
            &mut tr,
            "quantizer._codebook.project_down.weight",
            device,
        )?;
        let quant_b = load_rel(
            &pt,
            &mut tr,
            "quantizer._codebook.project_down.bias",
            device,
        )?;

        if tr.loaded_count() != S3TOK_TENSOR_COUNT {
            return Err(Error::WeightsInvalid {
                detail: format!(
                    "s3tok loaded {} != {}",
                    tr.loaded_count(),
                    S3TOK_TENSOR_COUNT
                ),
            });
        }
        tr.finish(&[])?;

        // Cross-check loaded window buffer against analytic periodic Hann window within 1e-5.
        let win_vals = window.to_vec1::<f32>()?;
        let analytic = crate::families::audio::mel::periodic_hann(400);
        let max_w_diff = win_vals
            .iter()
            .zip(analytic.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        if max_w_diff > 1e-5 {
            return Err(Error::WeightsInvalid {
                detail: format!("s3tok window differs from periodic hann by {max_w_diff}"),
            });
        }

        Ok(Self {
            weights: encoder::EncoderWeights {
                conv1_w,
                conv1_b,
                conv2_w,
                conv2_b,
                mel_filters,
                window,
                blocks,
                quant_w,
                quant_b,
            },
            device: device.clone(),
        })
    }

    /// Computes log-mel bands (`128` rows) from 16 kHz mono waveform using checkpoint filterbank/window.
    pub fn log_mel(&self, wav16: &[f32]) -> Result<Vec<Vec<f32>>> {
        let filters = self.weights.mel_filters.flatten_all()?.to_vec1::<f32>()?;
        let win = self.weights.window.to_vec1::<f32>()?;
        mel::s3_log_mel_from_basis(wav16, &filters, &win)
    }

    /// Encodes 16 kHz waveform into discrete speech tokens with optional token-length cap (`max_len`).
    pub fn encode_wav(&self, wav16: &[f32], max_len: Option<usize>) -> Result<S3TokOutput> {
        let mut mel = self.log_mel(wav16)?;
        if let Some(ml) = max_len {
            let cap = ml.saturating_mul(4);
            for row in &mut mel {
                if row.len() > cap {
                    row.truncate(cap);
                }
            }
        }
        let mel_len = mel.first().map_or(0, |r| r.len());
        self.encode_log_mel(&mel, mel_len)
    }

    /// Encodes band-major log-mel rows (`128` rows of `mel_len` frames) into discrete speech tokens.
    pub fn encode_log_mel(
        &self,
        mel_band_major: &[Vec<f32>],
        mel_len: usize,
    ) -> Result<S3TokOutput> {
        let (hidden_flat, t_seq, code_len) =
            encoder::encode_mel_forward(&self.weights, mel_band_major, mel_len)?;
        let h_tm = DeviceTensor::from_vec(hidden_flat, (t_seq, 1280), &self.device)?;
        let tokens =
            quant::quantize_project_down(&h_tm, &self.weights.quant_w, &self.weights.quant_b)?;
        Ok(S3TokOutput { tokens, code_len })
    }

    /// Computes flattened time-major encoder hidden vectors (`seq_len * 1280` values) for diagnostics.
    pub fn hidden_from_log_mel(
        &self,
        mel_band_major: &[Vec<f32>],
        mel_len: usize,
    ) -> Result<Vec<f32>> {
        let (hidden_flat, _, _) =
            encoder::encode_mel_forward(&self.weights, mel_band_major, mel_len)?;
        Ok(hidden_flat)
    }
}
