//! Strict 238-key VAE weight loading and pure architectural key-set derivation.

use std::collections::{BTreeMap, BTreeSet};

use candle_core::{DType, Device, Tensor};

use super::config::VaeConfig;
use crate::error::{Error, Result};
use crate::weights::safetensors::SafetensorsSource;
use crate::weights::StrictLoadTracker;

/// Loaded VAE F32 weights keyed by local checkpoint safetensors tensor names.
#[derive(Clone, Debug)]
pub(crate) struct VaeWeights {
    tensors: BTreeMap<String, Tensor>,
}

impl VaeWeights {
    pub(crate) fn get(&self, key: &str) -> Result<&Tensor> {
        self.tensors.get(key).ok_or_else(|| Error::WeightsInvalid {
            detail: format!("VAE weight missing in loaded map: {key}"),
        })
    }

    pub(crate) fn contains(&self, key: &str) -> bool {
        self.tensors.contains_key(key)
    }

    pub(crate) fn len(&self) -> usize {
        self.tensors.len()
    }
}

fn push_keys(set: &mut BTreeSet<String>, prefix: &str, suffixes: &[&str]) {
    for suffix in suffixes {
        set.insert(format!("{prefix}{suffix}"));
    }
}

fn push_resnet(set: &mut BTreeSet<String>, block_prefix: &str, has_shortcut: bool) {
    push_keys(
        set,
        &format!("{block_prefix}.residual."),
        &[
            "0.gamma", "2.bias", "2.weight", "3.gamma", "6.bias", "6.weight",
        ],
    );
    if has_shortcut {
        push_keys(
            set,
            &format!("{block_prefix}.shortcut."),
            &["bias", "weight"],
        );
    }
}

fn push_mid_block(set: &mut BTreeSet<String>, mid_prefix: &str) {
    push_resnet(set, &format!("{mid_prefix}.0"), false);
    push_keys(
        set,
        &format!("{mid_prefix}.1."),
        &[
            "norm.gamma",
            "proj.bias",
            "proj.weight",
            "to_qkv.bias",
            "to_qkv.weight",
        ],
    );
    push_resnet(set, &format!("{mid_prefix}.2"), false);
}

/// Architectural key-set of the Qwen-Image-2.1 VAE checkpoint layout (exactly 238 keys).
pub(crate) fn expected_vae_keys() -> BTreeSet<String> {
    let cfg = VaeConfig::qwen_image_21();
    let mut out = BTreeSet::new();
    push_keys(&mut out, "conv1.", &["bias", "weight"]);
    push_keys(&mut out, "conv2.", &["bias", "weight"]);
    push_keys(&mut out, "encoder.conv1.", &["bias", "weight"]);

    for stage in 0..5 {
        let (cin, cout) = cfg.enc_stage_channels[stage];
        for m in 0..2 {
            push_resnet(
                &mut out,
                &format!("encoder.downsamples.{stage}.downsamples.{m}"),
                m == 0 && cin != cout,
            );
        }
        if stage < 4 {
            let dsp = format!("encoder.downsamples.{stage}.downsamples.2");
            push_keys(&mut out, &format!("{dsp}.resample.1."), &["bias", "weight"]);
            if cfg.temperal_downsample[stage] {
                push_keys(&mut out, &format!("{dsp}.time_conv."), &["bias", "weight"]);
            }
        }
    }
    push_mid_block(&mut out, "encoder.middle");
    out.insert("encoder.head.0.gamma".to_string());
    push_keys(&mut out, "encoder.head.2.", &["bias", "weight"]);

    push_keys(&mut out, "decoder.conv1.", &["bias", "weight"]);
    for stage in 0..5 {
        let (cin, cout) = cfg.dec_stage_channels[stage];
        for m in 0..3 {
            push_resnet(
                &mut out,
                &format!("decoder.upsamples.{stage}.upsamples.{m}"),
                m == 0 && cin != cout,
            );
        }
        if stage < 4 {
            let usp = format!("decoder.upsamples.{stage}.upsamples.3");
            push_keys(&mut out, &format!("{usp}.resample.1."), &["bias", "weight"]);
            if cfg.temperal_upsample[stage] {
                push_keys(&mut out, &format!("{usp}.time_conv."), &["bias", "weight"]);
            }
        }
    }
    push_mid_block(&mut out, "decoder.middle");
    out.insert("decoder.head.0.gamma".to_string());
    push_keys(&mut out, "decoder.head.2.", &["bias", "weight"]);
    out
}

/// Load all 238 expected VAE keys as F32 on `device` with zero missing and zero unused file keys.
pub(crate) fn load_vae_weights(source: &SafetensorsSource, device: &Device) -> Result<VaeWeights> {
    let expected = expected_vae_keys();
    let source_keys: BTreeSet<String> = source.keys().into_iter().collect();
    let mut tracker = StrictLoadTracker::new(expected.clone(), source_keys);
    let mut tensors = BTreeMap::new();

    for key in &expected {
        if !source.contains(key) {
            return Err(Error::WeightsInvalid {
                detail: format!("expected VAE weight absent from source safetensors: {key}"),
            });
        }
        let t = source.tensor_as(key, DType::F32, device)?;
        tensors.insert(key.clone(), t);
        tracker.record_loaded(key)?;
    }
    tracker.finish(&[])?;
    if tracker.loaded_count() != expected.len() || tensors.len() != expected.len() {
        return Err(Error::WeightsInvalid {
            detail: format!(
                "VAE strict load count mismatch: tracker {} map {} expected {}",
                tracker.loaded_count(),
                tensors.len(),
                expected.len()
            ),
        });
    }
    Ok(VaeWeights { tensors })
}
