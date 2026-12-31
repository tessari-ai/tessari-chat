//! Strictly tracked loading and lookup of VAE parameters on the target device.

use std::collections::HashMap;

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::weights::safetensors::SafetensorsSource;
use crate::weights::tracker::StrictLoadTracker;

use super::config::WanVaeConfig;
use super::topology::expected_param_shapes;

/// Loaded VAE parameters in `F32` on the target device.
pub(crate) struct WanVaeWeights {
    map: HashMap<String, Tensor>,
}

impl WanVaeWeights {
    pub(crate) fn new(map: HashMap<String, Tensor>) -> Self {
        Self { map }
    }

    pub(crate) fn get(&self, key: &str) -> Result<&Tensor> {
        self.map.get(key).ok_or_else(|| Error::WeightsInvalid {
            detail: format!("wan_vae missing loaded tensor {key}"),
        })
    }
}

pub(crate) fn load_weights(
    source: &SafetensorsSource,
    cfg: &WanVaeConfig,
    device: &Device,
    tracker: &mut StrictLoadTracker,
) -> Result<WanVaeWeights> {
    let expected_shapes = expected_param_shapes(cfg);
    let mut map = HashMap::with_capacity(expected_shapes.len());
    for (key, want_shape) in &expected_shapes {
        let got_shape = source.shape(key)?.to_vec();
        if got_shape != *want_shape {
            return Err(Error::WeightsInvalid {
                detail: format!(
                    "wan_vae tensor {key} shape {got_shape:?} != expected {want_shape:?}"
                ),
            });
        }
        let t = source.tensor_as(key, DType::F32, device)?;
        map.insert(key.to_string(), t);
        tracker.record_loaded(key)?;
    }
    Ok(WanVaeWeights::new(map))
}
