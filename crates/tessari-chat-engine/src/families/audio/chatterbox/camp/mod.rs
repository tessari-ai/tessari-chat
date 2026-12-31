//! CAMPPlus x-vector speaker encoder producing 192-d flow conditioning embeddings from 16 kHz audio.

mod blocks;
pub(crate) mod fbank;
mod loader;

#[cfg(test)]
mod goldens;
#[cfg(test)]
mod tests;

use std::collections::BTreeSet;
use std::path::Path;

use candle_core::{DType, Device, Tensor};

use self::blocks::{CamDenseBlockW, HeadW, StatsDenseW, TdnnLayerW, TransitW};
use self::fbank::extract_feature_80;
use crate::error::{Error, Result};
use crate::families::audio::chatterbox::s3gen::keymap;

/// Loaded CAMPPlus speaker encoder over `speaker_encoder.*` weights of `s3gen.pt`.
#[derive(Debug)]
pub struct CampPlus {
    pub(crate) device: Device,
    pub(crate) loaded_count: usize,
    pub(crate) allowlisted_count: usize,
    pub(crate) head: HeadW,
    pub(crate) tdnn: TdnnLayerW,
    pub(crate) cam_blocks: Vec<CamDenseBlockW>,
    pub(crate) transits: Vec<TransitW>,
    pub(crate) tail: StatsDenseW,
}

impl CampPlus {
    /// Strictly loads 815 parameter/stat keys and explicitly allowlists 122 `num_batches_tracked` buffers.
    pub fn load_from_s3gen_pt(path: impl AsRef<Path>, device: &Device) -> Result<Self> {
        loader::load_camp_from_s3gen_pt(path, device)
    }

    /// Runs x-vector network on permuted fbank features `x` of shape `[B, 80, T]` returning `[B, 192]`.
    pub fn forward_x(&self, x: &Tensor) -> Result<Tensor> {
        let xd = x.to_device(&self.device)?.to_dtype(DType::F32)?;
        if xd.dims().len() != 3 || xd.dims()[1] != 80 {
            return Err(Error::validation(
                "CampPlus.forward_x expects [B, 80, T] input",
            ));
        }
        let mut h = self.head.forward(&xd)?;
        h = self.tdnn.forward(&h)?;
        for i in 0..self.cam_blocks.len() {
            h = self.cam_blocks[i].forward(&h)?;
            h = self.transits[i].forward(&h)?;
        }
        self.tail.forward(&h)
    }

    /// Extracts Kaldi fbank + per-bin mean subtraction on 16 kHz mono PCM and returns 192-d speaker vector.
    pub fn embed_16k(&self, wav16: &[f32]) -> Result<Vec<f32>> {
        let feat = extract_feature_80(&self.device, wav16)?; // [1, m, 80]
        let x = feat.transpose(1, 2)?.contiguous()?; // [1, 80, m]
        let out = self.forward_x(&x)?;
        Ok(out.to_device(&Device::Cpu)?.squeeze(0)?.to_vec1::<f32>()?)
    }

    /// Returns `(loaded_parameter_keys, allowlisted_num_batches_tracked_keys)` sets (sizes `815` and `122`).
    pub fn expected_camp_key_sets() -> (BTreeSet<String>, BTreeSet<String>) {
        keymap::expected_camp_sets()
    }

    /// Validates `speaker_encoder.*` key set (937 total: 815 params + 122 explicit buffers).
    pub(crate) fn validate_camp_key_sets(source: &BTreeSet<String>) -> Result<()> {
        let (p, n) = Self::expected_camp_key_sets();
        if p.len() != 815 || n.len() != 122 {
            return Err(Error::WeightsInvalid {
                detail: "camp key map table counts invalid".to_string(),
            });
        }
        let mut union = p.clone();
        for k in &n {
            if !union.insert(k.clone()) || !k.ends_with(".num_batches_tracked") {
                return Err(Error::WeightsInvalid {
                    detail: format!("invalid camp allowlist key {k}"),
                });
            }
        }
        if source.len() != 937 {
            return Err(Error::WeightsInvalid {
                detail: format!("camp source key count {} != 937", source.len()),
            });
        }
        keymap::validate_keys_exact(source, &union, "camp speaker_encoder")
    }

    /// Number of parameter/statistic keys loaded into tensors (`815`).
    pub fn loaded_camp_count(&self) -> usize {
        self.loaded_count
    }

    /// Number of explicitly allowlisted non-param `num_batches_tracked` buffers (`122`).
    pub fn allowlisted_buffer_count(&self) -> usize {
        self.allowlisted_count
    }
}
