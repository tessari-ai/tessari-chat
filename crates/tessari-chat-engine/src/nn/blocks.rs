//! Single pre-norm SwiGLU Qwen3 decoder layer forward pass with KV cache tensors.

use candle_core::Tensor;

use super::math::{self, AttnGeom};
use crate::error::{Error, Result};

/// Weights of one dense Qwen3 decoder layer (`[out, in]` linear kernels, 1D norm scales).
#[derive(Clone, Debug)]
pub struct Qwen3LayerWeights {
    /// Pre-attention RMSNorm scale `[hidden]`.
    pub input_ln: Tensor,
    /// Pre-MLP RMSNorm scale `[hidden]`.
    pub post_ln: Tensor,
    /// Query projection `[num_heads * head_dim, hidden]`.
    pub q_proj: Tensor,
    /// Key projection `[num_kv_heads * head_dim, hidden]`.
    pub k_proj: Tensor,
    /// Value projection `[num_kv_heads * head_dim, hidden]`.
    pub v_proj: Tensor,
    /// Output projection `[hidden, num_heads * head_dim]`.
    pub o_proj: Tensor,
    /// Query head-dim RMSNorm scale `[head_dim]`.
    pub q_norm: Tensor,
    /// Key head-dim RMSNorm scale `[head_dim]`.
    pub k_norm: Tensor,
    /// SwiGLU gate projection `[intermediate, hidden]`.
    pub gate_proj: Tensor,
    /// SwiGLU up projection `[intermediate, hidden]`.
    pub up_proj: Tensor,
    /// SwiGLU down projection `[hidden, intermediate]`.
    pub down_proj: Tensor,
}

/// Runs one Qwen3 decoder layer on `x` `[B, T_new, hidden]`, returning `(out, k_full, v_full)` for cache update.
pub(crate) fn forward_qwen3_layer(
    x: &Tensor,
    w: &Qwen3LayerWeights,
    geom: &AttnGeom,
    past_kv: Option<&(Tensor, Tensor)>,
    key_mask: Option<&[u32]>,
    position_offset: usize,
) -> Result<(Tensor, Tensor, Tensor)> {
    if x.rank() != 3 || geom.heads == 0 || geom.kv_heads == 0 || geom.head_dim == 0 {
        return Err(Error::validation(
            "qwen3 layer invalid input rank or geometry",
        ));
    }
    if !geom.heads.is_multiple_of(geom.kv_heads) || !geom.head_dim.is_multiple_of(2) {
        return Err(Error::validation(
            "qwen3 layer GQA divisibility or head_dim parity",
        ));
    }
    let b = x.dims()[0];
    let t_new = x.dims()[1];
    let hd = geom.head_dim;

    let h_norm = math::rms_norm(x, &w.input_ln, geom.eps)?;
    let q = math::linear(&h_norm, &w.q_proj, None)?;
    let k = math::linear(&h_norm, &w.k_proj, None)?;
    let v = math::linear(&h_norm, &w.v_proj, None)?;

    let q4 = math::rms_norm(&q.reshape((b, t_new, geom.heads, hd))?, &w.q_norm, geom.eps)?
        .transpose(1, 2)?
        .contiguous()?;
    let k4 = math::rms_norm(
        &k.reshape((b, t_new, geom.kv_heads, hd))?,
        &w.k_norm,
        geom.eps,
    )?
    .transpose(1, 2)?
    .contiguous()?;
    let v4 = v
        .reshape((b, t_new, geom.kv_heads, hd))?
        .transpose(1, 2)?
        .contiguous()?;

    let (cos, sin) = math::rotary_cos_sin(position_offset, t_new, hd, geom.theta, x.device())?;
    let qr = math::apply_rope_half(&q4, &cos, &sin)?;
    let kr = math::apply_rope_half(&k4, &cos, &sin)?;

    let (k_full, v_full) = match past_kv {
        Some((pk, pv)) => (Tensor::cat(&[pk, &kr], 2)?, Tensor::cat(&[pv, &v4], 2)?),
        None => (kr, v4),
    };
    let total_k = k_full.dims()[2];
    let bias_vec = math::causal_key_bias(b, t_new, position_offset, key_mask, total_k)?;
    let bias_t = Tensor::from_vec(bias_vec, (b, 1, t_new, total_k), x.device())?;
    let k_rep = math::repeat_kv_heads(&k_full, geom.heads)?;
    let v_rep = math::repeat_kv_heads(&v_full, geom.heads)?;
    let attn = math::sdpa(&qr, &k_rep, &v_rep, Some(&bias_t))?
        .transpose(1, 2)?
        .contiguous()?
        .reshape((b, t_new, geom.heads * hd))?;
    let attn_proj = math::linear(&attn, &w.o_proj, None)?;
    let x1 = x.broadcast_add(&attn_proj)?;

    let h_mlp = math::rms_norm(&x1, &w.post_ln, geom.eps)?;
    let g = math::linear(&h_mlp, &w.gate_proj, None)?;
    let u = math::linear(&h_mlp, &w.up_proj, None)?;
    let mlp_out = math::linear(&math::swiglu(&g, &u)?, &w.down_proj, None)?;
    let out = x1.broadcast_add(&mlp_out)?;
    Ok((out, k_full, v_full))
}

/// Autoregressive key/value cache across layers, storing post-RoPE keys and values `[B, kv_heads, L, D]`.
#[derive(Clone, Debug)]
pub struct KvCache {
    pub(crate) per_layer: Vec<Option<(Tensor, Tensor)>>,
}

impl KvCache {
    /// Creates an empty cache for `num_layers` layers.
    pub fn new(num_layers: usize) -> Self {
        Self {
            per_layer: vec![None; num_layers],
        }
    }

    /// Cached sequence length (keys already stored per layer).
    pub fn seq_len(&self) -> usize {
        self.per_layer
            .first()
            .and_then(Option::as_ref)
            .map_or(0, |(k, _)| k.dims()[2])
    }

    /// True when no keys are cached yet.
    pub fn is_empty(&self) -> bool {
        self.seq_len() == 0
    }
}
