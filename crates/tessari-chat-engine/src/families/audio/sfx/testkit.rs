//! Shared deterministic fixture builders for SFX-E unit tests.

use candle_core::{DType, Device, Shape, Tensor};

use crate::error::{Error, Result};

use super::blocks::SfxDitLayerWeights;
use super::dit::{SfxDitConfig, SfxDitTopWeights};

pub(crate) fn close_vec64(a: &[f32], expected: &[f64], tol: f64) -> bool {
    a.len() == expected.len()
        && a.iter()
            .zip(expected)
            .all(|(&x, &e)| (f64::from(x) - e).abs() <= tol)
}

pub(crate) fn is_val<T: std::fmt::Debug>(r: Result<T>) -> bool {
    matches!(r, Err(Error::Validation { .. }))
}

pub(crate) fn tf(vals: &[f32], dims: &[usize], dev: &Device) -> Result<Tensor> {
    Ok(Tensor::from_vec(
        vals.to_vec(),
        Shape::from(dims.to_vec()),
        dev,
    )?)
}

pub(crate) fn ztf(dims: &[usize], dev: &Device) -> Result<Tensor> {
    Ok(Tensor::zeros(Shape::from(dims.to_vec()), DType::F32, dev)?)
}

pub(crate) fn det_vals(n: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let m = i.wrapping_mul(37).wrapping_add(seed.wrapping_mul(19)) % 31;
            let u = u16::try_from(m).unwrap_or(0);
            (f32::from(u) - 15.0) * (scale / 15.0)
        })
        .collect()
}

pub(crate) fn det_mat(
    rows: usize,
    cols: usize,
    seed: usize,
    scale: f32,
    dev: &Device,
) -> Result<Tensor> {
    tf(&det_vals(rows * cols, seed, scale), &[rows, cols], dev)
}

pub(crate) fn tiny_dit_cfg() -> SfxDitConfig {
    SfxDitConfig {
        io_channels: 4,
        embed_dim: 16,
        num_heads: 4,
        num_kv_heads: 4,
        head_dim: 4,
        depth: 2,
        context_dim: 6,
        global_dim: 5,
        time_features: 8,
        num_memory_tokens: 2,
        local_dim: 3,
        norm_eps: 1e-5,
        qk_norm_eps: 1e-6,
        rotary_dims: 2,
        rope_theta: 10000.0,
        intermediate_size: 16,
    }
}

pub(crate) fn make_layer_w(
    cfg: &SfxDitConfig,
    seed: usize,
    dev: &Device,
) -> Result<SfxDitLayerWeights> {
    let h = cfg.embed_dim;
    let i = cfg.intermediate_size;
    let s = seed * 50 + 3;
    let kv_dim = cfg.num_kv_heads * cfg.head_dim;
    let head_dim = cfg.head_dim;
    Ok(SfxDitLayerWeights {
        self_norm: tf(&vec![0.5; h], &[h], dev)?,
        cross_norm: tf(&vec![0.6; h], &[h], dev)?,
        ff_norm: tf(&vec![0.7; h], &[h], dev)?,
        self_qkv: det_mat(3 * h, h, s + 1, 0.25, dev)?,
        self_out: det_mat(h, h, s + 2, 0.25, dev)?,
        self_q_norm: tf(&vec![1.0; head_dim], &[head_dim], dev)?,
        self_k_norm: tf(&vec![1.0; head_dim], &[head_dim], dev)?,
        cross_q: det_mat(h, h, s + 3, 0.25, dev)?,
        cross_kv: det_mat(2 * kv_dim, h, s + 4, 0.25, dev)?,
        cross_out: det_mat(h, h, s + 5, 0.25, dev)?,
        cross_q_norm: tf(&vec![1.0; head_dim], &[head_dim], dev)?,
        cross_k_norm: tf(&vec![1.0; head_dim], &[head_dim], dev)?,
        local_w1: det_mat(h, cfg.local_dim, s + 6, 0.2, dev)?,
        local_b1: tf(&det_vals(h, s + 7, 0.2), &[h], dev)?,
        local_w2: det_mat(h, h, s + 8, 0.2, dev)?,
        local_b2: tf(&det_vals(h, s + 9, 0.1), &[h], dev)?,
        ff_proj: det_mat(2 * i, h, s + 10, 0.2, dev)?,
        ff_bias: tf(&det_vals(2 * i, s + 11, 0.1), &[2 * i], dev)?,
        ff_out: det_mat(h, i, s + 12, 0.2, dev)?,
        ff_out_bias: tf(&det_vals(h, s + 13, 0.05), &[h], dev)?,
        mod_table: tf(&det_vals(6 * h, s + 14, 0.2), &[6 * h], dev)?,
    })
}

pub(crate) fn mod_from_planes(vals: [f32; 6], h: usize, dev: &Device) -> Result<Tensor> {
    let mut rows = Vec::with_capacity(6);
    for v in vals {
        let row = tf(&vec![v; h], &[1, 1, h], dev)?;
        rows.push(row);
    }
    let refs: Vec<&Tensor> = rows.iter().collect();
    Ok(Tensor::cat(&refs, 1)?)
}

pub(crate) fn make_top_w(
    cfg: &SfxDitConfig,
    seed: usize,
    dev: &Device,
) -> Result<SfxDitTopWeights> {
    let io = cfg.io_channels;
    let h = cfg.embed_dim;
    let s = seed * 70 + 5;
    Ok(SfxDitTopWeights {
        preprocess_w: det_mat(io, io, s + 1, 0.05, dev)?,
        project_in_w: det_mat(h, io, s + 2, 0.2, dev)?,
        project_out_w: det_mat(io, h, s + 3, 0.2, dev)?,
        postprocess_w: det_mat(io, io, s + 4, 0.05, dev)?,
        memory_tokens: tf(
            &det_vals(cfg.num_memory_tokens * h, s + 5, 0.2),
            &[cfg.num_memory_tokens, h],
            dev,
        )?,
        time_w1: det_mat(h, cfg.time_features, s + 6, 0.3, dev)?,
        time_b1: tf(&det_vals(h, s + 7, 0.1), &[h], dev)?,
        time_w2: det_mat(h, h, s + 8, 0.3, dev)?,
        time_b2: tf(&det_vals(h, s + 9, 0.1), &[h], dev)?,
        context_w1: det_mat(h, cfg.context_dim, s + 10, 0.3, dev)?,
        context_w2: det_mat(h, h, s + 11, 0.3, dev)?,
        global_w1: det_mat(h, cfg.global_dim, s + 12, 0.3, dev)?,
        global_w2: det_mat(h, h, s + 13, 0.3, dev)?,
        global_mod_w1: det_mat(h, h, s + 14, 0.3, dev)?,
        global_mod_b1: tf(&det_vals(h, s + 15, 0.1), &[h], dev)?,
        global_mod_w2: det_mat(6 * h, h, s + 16, 0.3, dev)?,
        global_mod_b2: tf(&det_vals(6 * h, s + 17, 0.1), &[6 * h], dev)?,
    })
}

use super::geometry::SfxSameConfig;
use super::units::{SameFfWeights, SfxSameLayerWeights, SfxSameNormWeights};

pub(crate) fn tconst(v: f32, dims: &[usize], dev: &Device) -> Result<Tensor> {
    let n: usize = dims.iter().product();
    tf(&vec![v; n], dims, dev)
}

fn det_tensor(dims: &[usize], seed: usize, scale: f32, dev: &Device) -> Result<Tensor> {
    let n: usize = dims.iter().product();
    tf(&det_vals(n, seed, scale), dims, dev)
}

fn make_same_norm(d: usize, dev: &Device, seed: usize) -> Result<SfxSameNormWeights> {
    Ok(SfxSameNormWeights {
        alpha: tconst(1.0, &[1], dev)?,
        gamma: tf(
            &det_vals(d, seed + 1, 0.2)
                .iter()
                .map(|v| v + 1.0)
                .collect::<Vec<_>>(),
            &[d],
            dev,
        )?,
        beta: tconst(0.02, &[d], dev)?,
    })
}

pub(crate) fn same_cfg_tiny() -> SfxSameConfig {
    SfxSameConfig {
        latent_dim: 4,
        dim: 16,
        num_heads: 2,
        head_dim: 8,
        rope_dims: 4,
        rope_theta: 10000.0,
        differential: true,
        inner_dim: 48,
        depth: 4,
        stride: 2,
        chunk_size: 4,
        patch_size: 4,
        downsampling_ratio: 8,
        audio_channels: 2,
        mapping_out_channels: 8,
        conv_mapping: true,
        mask_noise: 0.01,
        medium_architecture: false,
        midpoint_shift: true,
        sin_blocks_last: 0,
    }
}

pub(crate) fn make_same_layer_w(
    cfg: &SfxSameConfig,
    seed: usize,
    dev: &Device,
) -> Result<SfxSameLayerWeights> {
    let d = cfg.dim;
    let qkv_rows = if cfg.differential { 5 * d } else { 3 * d };
    Ok(SfxSameLayerWeights {
        pre_norm: make_same_norm(d, dev, seed + 1)?,
        q_norm: make_same_norm(cfg.head_dim, dev, seed + 2)?,
        k_norm: make_same_norm(cfg.head_dim, dev, seed + 3)?,
        ff_norm: make_same_norm(d, dev, seed + 4)?,
        to_qkv: det_mat(qkv_rows, d, seed + 5, 0.15, dev)?,
        to_out: det_tensor(&[d, d], seed + 6, 0.15, dev)?,
        ff: SameFfWeights {
            in_proj: det_mat(2 * cfg.inner_dim, d, seed + 7, 0.1, dev)?,
            in_bias: tf(
                &det_vals(2 * cfg.inner_dim, seed + 8, 0.02),
                &[2 * cfg.inner_dim],
                dev,
            )?,
            out_proj: det_mat(d, cfg.inner_dim, seed + 9, 0.1, dev)?,
            out_bias: tf(&det_vals(d, seed + 10, 0.02), &[d], dev)?,
        },
    })
}
