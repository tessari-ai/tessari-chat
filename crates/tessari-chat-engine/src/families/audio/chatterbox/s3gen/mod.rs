//! S3Gen token-to-mel conditional flow model (`CausalMaskedDiffWithXvec` + CFM solver).

pub(crate) mod blocks;
pub(crate) mod encoder;
pub(crate) mod estimator;
mod infer;
pub(crate) mod keymap;
mod loader;
pub(crate) mod relattn;
pub(crate) mod solver;
pub(crate) mod transformer;

#[cfg(test)]
mod etest;
#[cfg(test)]
mod goldens;
#[cfg(test)]
mod tests;

use std::collections::BTreeSet;
use std::path::Path;

use candle_core::{Device, Tensor};

use crate::error::{Error, Result};
use crate::families::audio::chatterbox::ops::LinW;
use crate::weights::{PtCheckpoint, StrictLoadTracker};

pub use self::keymap::{expected_flow_keys, verify_s3gen_key_coverage, KeyCoverageSummary};

/// Loaded CFM token-to-mel flow model over `flow.*` weights of `s3gen.pt`.
#[derive(Debug)]
pub struct FlowModel {
    pub(crate) device: Device,
    pub(crate) loaded_count: usize,
    pub(crate) estimator: estimator::ConditionalEstimator,
    pub(crate) encoder: encoder::FlowEncoder,
    pub(crate) input_embedding: Tensor,
    pub(crate) spk_affine: LinW,
    pub(crate) encoder_proj: LinW,
}

impl FlowModel {
    /// Strictly loads all 1121 `flow.*` tensors from local `s3gen.pt` onto `device`.
    pub fn load_from_s3gen_pt(path: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let pt = PtCheckpoint::open(path)?;
        let source: BTreeSet<String> = pt
            .tensor_paths()
            .into_iter()
            .filter(|k| k.starts_with("flow."))
            .collect();
        keymap::validate_flow_key_set(&source)?;
        let mut tr = StrictLoadTracker::new(expected_flow_keys(), source);
        let mut pl = loader::PtLoader::new(&pt, &mut tr, device);

        let estimator = estimator::ConditionalEstimator::load_from_pt(&mut pl)?;
        let encoder = encoder::FlowEncoder::load_from_pt(&mut pl)?;
        let input_embedding = pl.tensor("flow.input_embedding.weight")?;
        let spk_affine = pl.lin("flow.spk_embed_affine_layer", true)?;
        let encoder_proj = pl.lin("flow.encoder_proj", true)?;

        if tr.loaded_count() != 1_121 {
            return Err(Error::WeightsInvalid {
                detail: format!("flow loaded {} != 1121", tr.loaded_count()),
            });
        }
        tr.finish(&[])?;
        Ok(Self {
            device: device.clone(),
            loaded_count: tr.loaded_count(),
            estimator,
            encoder,
            input_embedding,
            spk_affine,
            encoder_proj,
        })
    }

    /// Returns default flow ODE settings `(n_timesteps, cfg_rate_milli, sample_rate)` from reference constants.
    pub fn default_flow_constants() -> (usize, u32, u32) {
        (10, 700, 24_000)
    }

    /// Number of `flow.*` tensors recorded loaded under `StrictLoadTracker` (`1121` after strict load).
    pub fn loaded_flow_count(&self) -> usize {
        self.loaded_count
    }
}

/// Returns the five disjoint bucket key sets (`s3tok`, `flow`, `camp_params`, `camp_nbt`, `vocoder`).
pub fn all_s3gen_bucket_sets() -> Result<Vec<BTreeSet<String>>> {
    keymap::all_five_sets()
}
