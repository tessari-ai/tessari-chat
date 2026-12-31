//! Shared tracked GGUF tensor and linear layer loading helpers with LoRA bias diffs.

use std::collections::BTreeMap;

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::ops::{LinearKind, LinearLayer};
use crate::weights::gguf::GgufSource;
use crate::weights::lora::LoraModel;
use crate::weights::tracker::StrictLoadTracker;

use super::config::WanDitConfig;
use super::keymap::expected_gguf_logical_shapes;

pub(crate) fn read_t_untracked(
    source: &GgufSource,
    cfg: &WanDitConfig,
    key: &str,
    device: &Device,
) -> Result<Tensor> {
    let want = expected_gguf_logical_shapes(cfg)
        .get(key)
        .cloned()
        .ok_or_else(|| Error::WeightsInvalid {
            detail: format!("unexpected non-topology GGUF tensor {key}"),
        })?;
    let got_shape = source.directory().tensor_info(key)?.shape.clone();
    if got_shape != want {
        return Err(Error::WeightsInvalid {
            detail: format!("GGUF tensor {key} shape {got_shape:?} != expected {want:?}"),
        });
    }
    source.tensor_as(key, DType::F32, device)
}

pub(crate) fn read_t(
    source: &GgufSource,
    cfg: &WanDitConfig,
    key: &str,
    device: &Device,
    tracker: &mut StrictLoadTracker,
) -> Result<Tensor> {
    let t = read_t_untracked(source, cfg, key, device)?;
    tracker.record_loaded(key)?;
    Ok(t)
}

fn build_linear(
    w: Tensor,
    b: Tensor,
    w_key: &str,
    b_key: &str,
    lora: Option<&LoraModel>,
    lora_strength: f32,
) -> Result<LinearLayer> {
    let l_opt = if lora_strength > 0.0 { lora } else { None };
    let adapters = l_opt
        .map(|m| m.adapters_for_weight(w_key))
        .unwrap_or_default();
    let bias_diff = l_opt
        .and_then(|m| m.bias_diff_for_bias(b_key))
        .map(|bd| {
            bd.to_dtype(DType::F32)
                .and_then(|t| t.affine(f64::from(lora_strength), 0.0))
        })
        .transpose()?;
    Ok(LinearLayer {
        kind: LinearKind::Dense {
            weight: w,
            bias: None,
        },
        adapters,
        bias: Some(b),
        bias_diff,
    })
}

pub(crate) fn linear_tracked(
    source: &GgufSource,
    cfg: &WanDitConfig,
    prefix: &str,
    device: &Device,
    lora: Option<&LoraModel>,
    lora_strength: f32,
    tracker: &mut StrictLoadTracker,
) -> Result<LinearLayer> {
    let w_key = format!("{prefix}.weight");
    let b_key = format!("{prefix}.bias");
    let w = read_t(source, cfg, &w_key, device, tracker)?;
    let b = read_t(source, cfg, &b_key, device, tracker)?;
    build_linear(w, b, &w_key, &b_key, lora, lora_strength)
}

pub(crate) fn loaded_map_tensor(map: &BTreeMap<String, Tensor>, key: &str) -> Result<Tensor> {
    map.get(key).cloned().ok_or_else(|| Error::WeightsInvalid {
        detail: format!("preloaded block tensor missing from map: {key}"),
    })
}

pub(crate) fn linear_from_map(
    map: &BTreeMap<String, Tensor>,
    prefix: &str,
    lora: Option<&LoraModel>,
    lora_strength: f32,
) -> Result<LinearLayer> {
    let w_key = format!("{prefix}.weight");
    let b_key = format!("{prefix}.bias");
    let w = loaded_map_tensor(map, &w_key)?;
    let b = loaded_map_tensor(map, &b_key)?;
    build_linear(w, b, &w_key, &b_key, lora, lora_strength)
}

pub(crate) fn load_block_tensors_parallel(
    source: &GgufSource,
    cfg: &WanDitConfig,
    index: usize,
    device: &Device,
) -> Result<BTreeMap<String, Tensor>> {
    let prefix = format!("blocks.{index}.");
    let keys: Vec<String> = expected_gguf_logical_shapes(cfg)
        .keys()
        .filter(|k| k.starts_with(&prefix))
        .cloned()
        .collect();
    if keys.is_empty() {
        return Err(Error::WeightsInvalid {
            detail: format!("no topology GGUF keys for block {index}"),
        });
    }
    let nworkers = 4usize.min(keys.len());
    let chunk_sz = keys.len().div_ceil(nworkers);
    let mut collected: Vec<Result<Vec<(usize, Tensor)>>> = Vec::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (wi, chunk) in keys.chunks(chunk_sz).enumerate() {
            let base = wi * chunk_sz;
            handles.push(scope.spawn(move || -> Result<Vec<(usize, Tensor)>> {
                let mut v = Vec::with_capacity(chunk.len());
                for (off, k) in chunk.iter().enumerate() {
                    let t = read_t_untracked(source, cfg, k, device)?;
                    v.push((base + off, t));
                }
                Ok(v)
            }));
        }
        for h in handles {
            match h.join() {
                Ok(r) => collected.push(r),
                Err(_) => collected.push(Err(Error::WeightsInvalid {
                    detail: "parallel GGUF block tensor worker panicked".to_string(),
                })),
            }
        }
    });
    let mut out = BTreeMap::new();
    for item in collected {
        for (idx, t) in item? {
            let k = keys.get(idx).ok_or_else(|| Error::WeightsInvalid {
                detail: "parallel block index out of range".to_string(),
            })?;
            out.insert(k.clone(), t);
        }
    }
    Ok(out)
}
