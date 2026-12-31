//! LoRA key normalization and safetensors loading into typed `LoraModel`.

use std::collections::BTreeMap;
use std::path::Path;

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;

use crate::error::Result;
use crate::weights::common::weights_err;
use crate::weights::safetensors::SafetensorsSource;

use super::model::{LoraAdapter, LoraModel, LoraStats};

/// Normalize raw LoRA module stem (before suffix) to target checkpoint module stem.
pub fn normalize_module_stem(raw_module: &str) -> String {
    let stripped = if let Some(s) = raw_module.strip_prefix("model.diffusion_model.") {
        s
    } else if let Some(s) = raw_module.strip_prefix("diffusion_model.") {
        s
    } else if let Some(s) = raw_module.strip_prefix("transformer.") {
        s
    } else {
        raw_module
    };
    if let Some(rest) = stripped.strip_prefix("lora_unet_") {
        rest.replace('_', ".")
    } else {
        stripped.to_string()
    }
}

fn strip_any<'a>(s: &'a str, suffixes: &[&str]) -> Option<&'a str> {
    suffixes.iter().find_map(|suf| s.strip_suffix(suf))
}

fn insert_unique(
    map: &mut BTreeMap<String, String>,
    k: String,
    v: String,
    what: &str,
) -> Result<()> {
    if map.insert(k.clone(), v).is_some() {
        return Err(weights_err(format!(
            "duplicate LoRA {what} mapping for module '{k}'"
        )));
    }
    Ok(())
}

fn scalar_alpha(source: &SafetensorsSource, key: &str) -> Result<f32> {
    let vals = source
        .tensor_as(key, DType::F32, &Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    if vals.len() != 1 {
        return Err(weights_err(format!(
            "LoRA alpha '{key}' must be scalar (1 element), got {}",
            vals.len()
        )));
    }
    vals.first()
        .copied()
        .ok_or_else(|| weights_err("empty alpha tensor"))
}

/// Load and strictly classify every tensor of a LoRA safetensors source.
pub fn load_lora_model(
    source: &SafetensorsSource,
    multiplier: f32,
    device: &Device,
    target_dtype: DType,
) -> Result<LoraModel> {
    let mut down_map: BTreeMap<String, String> = BTreeMap::new();
    let mut up_map: BTreeMap<String, String> = BTreeMap::new();
    let mut alpha_map: BTreeMap<String, String> = BTreeMap::new();
    let mut bias_diff_src: BTreeMap<String, String> = BTreeMap::new();
    let mut weight_diff_src: BTreeMap<String, String> = BTreeMap::new();
    let mut unclassified: Vec<String> = Vec::new();

    for key in source.keys() {
        if let Some(raw) = strip_any(&key, &[".lora_A.weight", ".lora_down.weight"]) {
            insert_unique(
                &mut down_map,
                normalize_module_stem(raw),
                key.clone(),
                "down",
            )?;
        } else if let Some(raw) = strip_any(&key, &[".lora_B.weight", ".lora_up.weight"]) {
            insert_unique(&mut up_map, normalize_module_stem(raw), key.clone(), "up")?;
        } else if let Some(raw) = key.strip_suffix(".alpha") {
            insert_unique(
                &mut alpha_map,
                normalize_module_stem(raw),
                key.clone(),
                "alpha",
            )?;
        } else if let Some(raw) = key.strip_suffix(".diff_b") {
            let target = format!("{}.bias", normalize_module_stem(raw));
            insert_unique(&mut bias_diff_src, target, key.clone(), "bias diff")?;
        } else if let Some(raw) = key.strip_suffix(".diff") {
            let target = format!("{}.weight", normalize_module_stem(raw));
            insert_unique(&mut weight_diff_src, target, key.clone(), "weight diff")?;
        } else {
            unclassified.push(key);
        }
    }

    if !unclassified.is_empty() {
        let preview = unclassified
            .iter()
            .take(10)
            .cloned()
            .collect::<Vec<_>>()
            .join(", ");
        return Err(weights_err(format!(
            "unclassified {} tensors in LoRA file (examples: {preview})",
            unclassified.len()
        )));
    }

    for stem in down_map.keys() {
        if !up_map.contains_key(stem) {
            return Err(weights_err(format!(
                "orphan LoRA pair down module '{stem}' has no matching up adapter"
            )));
        }
    }
    for stem in up_map.keys() {
        if !down_map.contains_key(stem) {
            return Err(weights_err(format!(
                "orphan LoRA pair up module '{stem}' has no matching down adapter"
            )));
        }
    }

    let mut adapters: BTreeMap<String, Vec<LoraAdapter>> = BTreeMap::new();
    for (stem, down_key) in &down_map {
        let up_key = up_map
            .get(stem)
            .ok_or_else(|| weights_err(format!("missing up key for pair '{stem}'")))?;
        let down = source.tensor_as(down_key, target_dtype, device)?;
        let up = source.tensor_as(up_key, target_dtype, device)?;
        let dd = down.dims();
        let ud = up.dims();
        if dd.len() != 2 || ud.len() != 2 || dd[0] == 0 {
            return Err(weights_err(format!(
                "LoRA pair '{stem}' down/up must be 2D non-zero rank (down {dd:?}, up {ud:?})"
            )));
        }
        let rank = dd[0];
        if ud[1] != rank {
            return Err(weights_err(format!(
                "LoRA pair '{stem}' up cols {} != down rank {rank}",
                ud[1]
            )));
        }
        let rank_f = rank
            .to_f32()
            .ok_or_else(|| weights_err("rank f32 conversion failed"))?;
        let alpha_eff = match alpha_map.get(stem) {
            Some(ak) => scalar_alpha(source, ak)?,
            None => rank_f,
        };
        let scale = (alpha_eff / rank_f) * multiplier;
        let target_w = format!("{stem}.weight");
        adapters
            .entry(target_w)
            .or_default()
            .push(LoraAdapter { down, up, scale });
    }

    let mut bias_diffs: BTreeMap<String, Tensor> = BTreeMap::new();
    for (target_b, src_key) in &bias_diff_src {
        let t = source.tensor_as(src_key, target_dtype, device)?;
        bias_diffs.insert(target_b.clone(), t);
    }
    let mut weight_diffs: BTreeMap<String, Tensor> = BTreeMap::new();
    for (target_w, src_key) in &weight_diff_src {
        let t = source.tensor_as(src_key, target_dtype, device)?;
        weight_diffs.insert(target_w.clone(), t);
    }

    let stats = LoraStats {
        total_tensors: source.len(),
        lora_pairs: adapters.len(),
        alpha_count: alpha_map.len(),
        bias_diff_count: bias_diffs.len(),
        weight_diff_count: weight_diffs.len(),
    };
    let accounted = stats
        .lora_pairs
        .checked_mul(2)
        .and_then(|v| v.checked_add(stats.alpha_count))
        .and_then(|v| v.checked_add(stats.bias_diff_count))
        .and_then(|v| v.checked_add(stats.weight_diff_count))
        .ok_or_else(|| weights_err("LoRA accounting sum overflow"))?;
    if accounted != stats.total_tensors {
        return Err(weights_err(format!(
            "LoRA tensor accounting mismatch: accounted {accounted} != total {}",
            stats.total_tensors
        )));
    }

    Ok(LoraModel {
        adapters,
        bias_diffs,
        weight_diffs,
        stats,
    })
}

/// Open a LoRA `.safetensors` file read-only and load its typed model.
pub fn load_lora_file(
    path: impl AsRef<Path>,
    multiplier: f32,
    device: &Device,
    target_dtype: DType,
) -> Result<LoraModel> {
    let src = SafetensorsSource::open(path)?;
    load_lora_model(&src, multiplier, device, target_dtype)
}
