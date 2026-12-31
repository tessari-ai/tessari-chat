//! One Qwen3-VL vision block (LayerNorm, MHA per-frame chunk SDPA, tanh-GELU MLP).

use std::collections::BTreeMap;

use candle_core::Tensor;
use num_traits::ToPrimitive;

use super::super::config::TeVisionConfig;
use super::super::norm::layer_norm_last_dim;
use super::linear::matmul_bias;
use crate::error::{Error, Result};
use crate::ops::{apply_rope, RopeLayout};

fn get_t<'a>(t: &'a BTreeMap<String, Tensor>, key: &str) -> Result<&'a Tensor> {
    t.get(key).ok_or_else(|| Error::WeightsInvalid {
        detail: format!("missing vision tensor {key}"),
    })
}

/// Vision block forward on 2D `x` (`[total_patches, hidden]`) with precomputed vision `cos`/`sin`.
pub(crate) fn vision_block(
    tensors: &BTreeMap<String, Tensor>,
    prefix: &str,
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    img_spans: &[(usize, usize)],
    cfg: &TeVisionConfig,
) -> Result<Tensor> {
    if x.rank() != 2 || img_spans.is_empty() {
        return Err(Error::validation(
            "vision_block expects 2D input and non-empty spans",
        ));
    }
    let seq = x.dims()[0];
    let hidden = x.dims()[1];
    let nh = cfg.num_heads;
    let hd = cfg.head_dim();

    let n1 = layer_norm_last_dim(
        x,
        get_t(tensors, &format!("{prefix}.norm1.weight"))?,
        get_t(tensors, &format!("{prefix}.norm1.bias"))?,
        cfg.ln_eps,
    )?;
    let qkv = matmul_bias(
        &n1,
        get_t(tensors, &format!("{prefix}.attn.qkv.weight"))?,
        Some(get_t(tensors, &format!("{prefix}.attn.qkv.bias"))?),
    )?;

    let two_h = hidden
        .checked_mul(2)
        .ok_or_else(|| Error::validation("2*hidden overflow"))?;
    let q = qkv
        .narrow(1usize, 0, hidden)?
        .contiguous()?
        .reshape((1usize, seq, nh, hd))?;
    let k = qkv
        .narrow(1usize, hidden, hidden)?
        .contiguous()?
        .reshape((1usize, seq, nh, hd))?;
    let v = qkv
        .narrow(1usize, two_h, hidden)?
        .contiguous()?
        .reshape((1usize, seq, nh, hd))?
        .transpose(1usize, 2usize)?
        .contiguous()?;

    let q_rot = apply_rope(&q, cos, sin, RopeLayout::HalfSplit)?
        .transpose(1usize, 2usize)?
        .contiguous()?;
    let k_rot = apply_rope(&k, cos, sin, RopeLayout::HalfSplit)?
        .transpose(1usize, 2usize)?
        .contiguous()?;

    let hd_f = hd.to_f64().ok_or_else(|| Error::validation("hd f64"))?;
    let scale = hd_f.powf(-0.5);
    let mut chunks: Vec<Tensor> = Vec::with_capacity(img_spans.len());
    for &(start, len) in img_spans {
        if len == 0 || start.saturating_add(len) > seq {
            return Err(Error::validation(
                "vision image span out of sequence bounds",
            ));
        }
        let qs = q_rot.narrow(2usize, start, len)?.contiguous()?;
        let ks = k_rot.narrow(2usize, start, len)?.contiguous()?;
        let vs = v.narrow(2usize, start, len)?.contiguous()?;
        let kt = ks.transpose(2usize, 3usize)?.contiguous()?;
        let scores = qs.matmul(&kt)?.affine(scale, 0.0)?;
        let mx = scores.max_keepdim(3usize)?;
        let e = scores.broadcast_sub(&mx)?.exp()?;
        let probs = e.broadcast_div(&e.sum_keepdim(3usize)?)?;
        let out_c = probs.matmul(&vs)?.transpose(1usize, 2usize)?.contiguous()?;
        chunks.push(out_c);
    }
    let refs: Vec<&Tensor> = chunks.iter().collect();
    let merged = Tensor::cat(refs.as_slice(), 1usize)?
        .contiguous()?
        .reshape((seq, hidden))?
        .contiguous()?;

    let proj = matmul_bias(
        &merged,
        get_t(tensors, &format!("{prefix}.attn.proj.weight"))?,
        Some(get_t(tensors, &format!("{prefix}.attn.proj.bias"))?),
    )?;
    let x1 = x.broadcast_add(&proj)?;

    let n2 = layer_norm_last_dim(
        &x1,
        get_t(tensors, &format!("{prefix}.norm2.weight"))?,
        get_t(tensors, &format!("{prefix}.norm2.bias"))?,
        cfg.ln_eps,
    )?;
    let mlp1 = matmul_bias(
        &n2,
        get_t(tensors, &format!("{prefix}.mlp.linear_fc1.weight"))?,
        Some(get_t(tensors, &format!("{prefix}.mlp.linear_fc1.bias"))?),
    )?;
    // Vision `hidden_act = "gelu_pytorch_tanh"` -> tanh GELU (`Tensor::gelu` in candle is tanh approximation).
    let act = mlp1.gelu()?;
    let mlp2 = matmul_bias(
        &act,
        get_t(tensors, &format!("{prefix}.mlp.linear_fc2.weight"))?,
        Some(get_t(tensors, &format!("{prefix}.mlp.linear_fc2.bias"))?),
    )?;
    Ok(x1.broadcast_add(&mlp2)?)
}
