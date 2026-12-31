//! Deterministic tiny DiT test fixtures and independent key/shape oracle.

use std::collections::{BTreeMap, BTreeSet};

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;

use super::config::DiTConfig;
use crate::error::{Error, Result};

pub(crate) fn tiny_config() -> DiTConfig {
    DiTConfig {
        patch_size: 1,
        in_channels: 4,
        out_channels: 4,
        dim: 16,
        heads: 2,
        head_dim: 8,
        num_layers: 2,
        context_in_dim: 16,
        mlp_ratio: 3,
        axes_dims_rope: [2, 4, 2],
        eps: 1e-6,
        rope_theta: 10_000.0,
        causal_condition: true,
    }
}

/// Independent expected `(key, logical shape [out, in] or [n])` list derived directly from dimensions.
pub(crate) fn expected_entries(cfg: &DiTConfig) -> Vec<(String, Vec<usize>)> {
    let d = cfg.dim;
    let hd = cfg.head_dim;
    let mlp = cfg.mlp_ratio * cfg.dim;
    let mut out = vec![
        ("img_in.weight".to_string(), vec![d, cfg.in_channels]),
        ("modulation.1.weight".to_string(), vec![4 * d, d]),
        ("norm_out.linear.weight".to_string(), vec![d, d]),
        ("proj_out.weight".to_string(), vec![cfg.out_channels, d]),
        (
            "time_text_embed.timestep_embedder.linear_1.weight".to_string(),
            vec![d, 256],
        ),
        (
            "time_text_embed.timestep_embedder.linear_2.weight".to_string(),
            vec![d, d],
        ),
        (
            "txt_in.in_layer.weight".to_string(),
            vec![d, cfg.context_in_dim],
        ),
        ("txt_in.out_layer.weight".to_string(), vec![d, d]),
        (
            "txt_in.text_norm.weight".to_string(),
            vec![cfg.context_in_dim],
        ),
    ];
    for i in 0..cfg.num_layers {
        let b = format!("transformer_blocks.{i}");
        out.push((format!("{b}.attn.to_q.weight"), vec![d, d]));
        out.push((format!("{b}.attn.to_k.weight"), vec![d, d]));
        out.push((format!("{b}.attn.to_v.weight"), vec![d, d]));
        out.push((format!("{b}.attn.to_out.0.weight"), vec![d, d]));
        out.push((format!("{b}.attn.norm_q.weight"), vec![hd]));
        out.push((format!("{b}.attn.norm_k.weight"), vec![hd]));
        out.push((format!("{b}.img_mlp.gate_layer.weight"), vec![mlp, d]));
        out.push((format!("{b}.img_mlp.proj.weight"), vec![mlp, d]));
        out.push((format!("{b}.img_mlp.out.weight"), vec![d, mlp]));
    }
    out
}

pub(crate) fn expected_key_set(cfg: &DiTConfig) -> BTreeSet<String> {
    expected_entries(cfg).into_iter().map(|(k, _)| k).collect()
}

fn det_vec(n: usize, salt: usize, scale: f64) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let iu = u32::try_from(i).map_err(|_| Error::validation("i u32"))?;
        let su = u32::try_from(salt).map_err(|_| Error::validation("salt u32"))?;
        let x = (f64::from(iu) + 1.0) * (f64::from(su) + 1.0) * 0.173;
        let v = x.sin() * scale;
        out.push(
            v.to_f32()
                .ok_or_else(|| Error::validation("f32 conversion"))?,
        );
    }
    Ok(out)
}

pub(crate) fn det_tensor(shape: &[usize], salt: usize, scale: f64) -> Result<Tensor> {
    let n = shape
        .iter()
        .try_fold(1usize, |acc, &v| acc.checked_mul(v))
        .ok_or_else(|| Error::validation("shape product overflow"))?;
    let vals = det_vec(n, salt, scale)?;
    Ok(Tensor::from_vec(vals, shape.to_vec(), &Device::Cpu)?)
}

pub(crate) fn tiny_weights(cfg: &DiTConfig) -> Result<BTreeMap<String, Tensor>> {
    let mut map = BTreeMap::new();
    for (idx, (k, shape)) in expected_entries(cfg).into_iter().enumerate() {
        let base = if k.ends_with("norm_q.weight") || k.ends_with("norm_k.weight") {
            det_tensor(&shape, idx + 3, 0.15)?.affine(1.0, 1.0)?
        } else if k == "txt_in.text_norm.weight" {
            det_tensor(&shape, idx + 3, 0.2)?.affine(1.0, -0.5)?
        } else {
            // Shared modulation gates drive every residual branch; scale calibrated so gate tanh std is ~0.5, not ~0.1.
            let scale = if k == "modulation.1.weight" {
                2.2
            } else if k.starts_with("time_text_embed.") || k == "norm_out.linear.weight" {
                0.35
            } else {
                0.25
            };
            det_tensor(&shape, idx + 3, scale)?
        };
        map.insert(k, base);
    }
    Ok(map)
}

pub(crate) fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
    let av = a
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let bv = b
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    if av.len() != bv.len() {
        return Err(Error::validation("diff length mismatch"));
    }
    let mut m = 0.0f32;
    for (x, y) in av.iter().zip(bv.iter()) {
        m = m.max((x - y).abs());
    }
    Ok(m)
}

pub(crate) fn make_input<'a>(
    latents: &'a Tensor,
    context: &'a Tensor,
    timestep: f32,
    img_mask: &'a [bool],
    img_shapes: &'a [[u32; 3]],
    kv_cache: Option<&'a mut super::PrefixKvCache>,
    kv_cache_mode: super::KvCacheMode,
) -> super::DiTForwardInput<'a> {
    super::DiTForwardInput {
        latents,
        context,
        timestep,
        img_mask,
        img_shapes,
        kv_cache,
        kv_cache_mode,
        q_chunk: 0,
    }
}

pub(crate) type TinyRunInputs = (Tensor, Tensor, Vec<bool>, Vec<[u32; 3]>);

pub(crate) fn tiny_run_inputs() -> Result<TinyRunInputs> {
    let shapes = vec![[1u32, 2, 2], [1u32, 2, 4]];
    let latents = det_tensor(&[12usize, 4usize], 5, 0.5)?;
    let context = det_tensor(&[5usize, 16usize], 9, 0.5)?;
    let img_mask = vec![false, false, true, false, false];
    Ok((latents, context, img_mask, shapes))
}
