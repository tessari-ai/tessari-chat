//! Pre-norm Llama-style decoder weights, RMSNorm, linear and rotary table builders.

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;

use super::config::T3Config;
use crate::error::{Error, Result};

pub use super::forward::decoder_forward;

/// Learned weight tensors for one pre-norm decoder block.
#[derive(Debug)]
pub struct BlockWeights {
    /// Input RMSNorm weight `[hidden]`.
    pub(crate) in_ln_w: Tensor,
    /// Query projection `[hidden, hidden]`.
    pub(crate) q_w: Tensor,
    /// Key projection `[hidden, hidden]`.
    pub(crate) k_w: Tensor,
    /// Value projection `[hidden, hidden]`.
    pub(crate) v_w: Tensor,
    /// Attention output projection `[hidden, hidden]`.
    pub(crate) o_w: Tensor,
    /// Post-attention RMSNorm weight `[hidden]`.
    pub(crate) post_ln_w: Tensor,
    /// SwiGLU gate projection `[intermediate, hidden]`.
    pub(crate) gate_w: Tensor,
    /// SwiGLU up projection `[intermediate, hidden]`.
    pub(crate) up_w: Tensor,
    /// SwiGLU down projection `[hidden, intermediate]`.
    pub(crate) down_w: Tensor,
}

#[cfg(test)]
impl BlockWeights {
    pub(crate) fn synthetic_for_test(hidden: usize, inter: usize, device: &Device) -> Result<Self> {
        let det = |n: usize, salt: usize| -> Vec<f32> {
            (0..n)
                .map(|i| ToPrimitive::to_f32(&((i * 37 + salt * 53) % 29)).unwrap_or(0.0) - 14.0)
                .map(|v| v * 0.04)
                .collect()
        };
        let w2 = |r: usize, c: usize, salt: usize| -> candle_core::Result<Tensor> {
            Tensor::from_vec(det(r * c, salt), (r, c), device)
        };
        let w1 = |n: usize, salt: usize| -> candle_core::Result<Tensor> {
            Tensor::from_vec(det(n, salt), n, device)
        };
        Ok(Self {
            in_ln_w: w1(hidden, 1)?,
            q_w: w2(hidden, hidden, 2)?,
            k_w: w2(hidden, hidden, 3)?,
            v_w: w2(hidden, hidden, 4)?,
            o_w: w2(hidden, hidden, 5)?,
            post_ln_w: w1(hidden, 6)?,
            gate_w: w2(inter, hidden, 7)?,
            up_w: w2(inter, hidden, 8)?,
            down_w: w2(hidden, inter, 9)?,
        })
    }
}

/// Output of running the decoder backbone stack on input embeddings.
#[derive(Debug)]
pub struct CoreForwardOut {
    /// Post-final-RMSNorm hidden states of shape `[B, q_len, hidden]`.
    pub last_hidden: Tensor,
    /// Updated KV cache including current input positions.
    pub cache: super::cache::T3KvCache,
    /// Captured batch-0 attention matrices in requested head order.
    pub tracked_attn: Vec<Vec<f32>>,
}

pub(crate) fn linear_bias(x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
    let d = x.dims();
    if d.len() != 3 || w.dims().len() != 2 || w.dims()[1] != d[2] {
        return Err(Error::validation(
            "linear_bias expects x [B,T,Cin] and w [Cout,Cin]",
        ));
    }
    let (b_sz, t_sz, c_in) = (d[0], d[1], d[2]);
    let c_out = w.dims()[0];
    let rows = b_sz
        .checked_mul(t_sz)
        .ok_or_else(|| Error::validation("linear batch*seq overflow"))?;
    let y = x
        .reshape((rows, c_in))?
        .matmul(&w.t()?)?
        .to_dtype(DType::F32)?;
    let yb = match b {
        Some(bias) => y.broadcast_add(bias)?,
        None => y,
    };
    Ok(yb.reshape((b_sz, t_sz, c_out))?)
}

pub(crate) fn rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    if x.dims().is_empty() {
        return Err(Error::validation("rms_norm input rank must be >= 1"));
    }
    let var = x.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    let inv = var.affine(1.0, eps)?.powf(-0.5)?;
    Ok(x.broadcast_mul(&inv)?.broadcast_mul(weight)?)
}

/// Builds RoPE `cos` and `sin` tables of shape `[1, 1, q_len, head_dim]` for positions `past_len + t`.
pub fn build_rope_tables(
    inv_freq: &[f32],
    past_len: usize,
    q_len: usize,
    head_dim: usize,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    if q_len == 0 || head_dim == 0 || !head_dim.is_multiple_of(2) || inv_freq.len() != head_dim / 2
    {
        return Err(Error::validation("rope table dims/inv_freq mismatch"));
    }
    let half = head_dim / 2;
    let mut cos_flat = Vec::with_capacity(q_len * head_dim);
    let mut sin_flat = Vec::with_capacity(q_len * head_dim);
    for t in 0..q_len {
        let pos = past_len
            .checked_add(t)
            .ok_or_else(|| Error::validation("rope position overflow"))?;
        let pf = pos
            .to_f32()
            .ok_or_else(|| Error::validation("position f32 overflow"))?;
        let mut rc = Vec::with_capacity(half);
        let mut rs = Vec::with_capacity(half);
        for &f in inv_freq.iter().take(half) {
            let angle = pf * f;
            rc.push(angle.cos());
            rs.push(angle.sin());
        }
        cos_flat.extend_from_slice(&rc);
        cos_flat.extend_from_slice(&rc);
        sin_flat.extend_from_slice(&rs);
        sin_flat.extend_from_slice(&rs);
    }
    Ok((
        Tensor::from_vec(cos_flat, (1, 1, q_len, head_dim), device)?,
        Tensor::from_vec(sin_flat, (1, 1, q_len, head_dim), device)?,
    ))
}

/// Ensures config matches block weight dimensions before decoder execution.
pub(crate) fn validate_block_config(blocks: &[BlockWeights], cfg: &T3Config) -> Result<()> {
    if blocks.len() != cfg.n_layers || blocks.is_empty() {
        return Err(Error::validation("decoder block count != config.n_layers"));
    }
    if cfg.n_heads == 0 || cfg.num_kv_heads != cfg.n_heads || cfg.head_dim == 0 {
        return Err(Error::validation(
            "decoder expects MHA num_kv_heads == n_heads",
        ));
    }
    let model_dim = cfg
        .n_heads
        .checked_mul(cfg.head_dim)
        .ok_or_else(|| Error::validation("attention model_dim overflow"))?;
    for bw in blocks {
        if bw.in_ln_w.dims() != [model_dim] || bw.q_w.dims() != [model_dim, model_dim] {
            return Err(Error::validation(
                "block weight width mismatch with n_heads*head_dim",
            ));
        }
    }
    Ok(())
}
