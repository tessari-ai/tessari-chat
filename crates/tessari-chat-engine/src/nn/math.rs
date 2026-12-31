//! Pure F32 tensor primitives for Qwen3 normalization, rotary embeddings and grouped-query attention.

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;

use crate::error::{Error, Result};

/// Bundled attention geometry shared across all layers of one model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AttnGeom {
    pub eps: f64,
    pub theta: f64,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

fn u_to_f64(n: usize) -> Result<f64> {
    n.to_f64()
        .ok_or_else(|| Error::validation("usize to f64 overflow"))
}

fn f64_to_f32(v: f64) -> Result<f32> {
    v.to_f32()
        .ok_or_else(|| Error::validation("f64 to f32 conversion overflow"))
}

/// RMSNorm over last dimension `x * rsqrt(mean(x^2) + eps) * weight` computed in F32 (plain `weight` scale).
pub(crate) fn rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    if weight.elem_count() == 0 || x.rank() == 0 {
        return Err(Error::validation("rms_norm invalid weight or rank-0 input"));
    }
    let dim_last = x.dims().len() - 1;
    if x.dims()[dim_last] != weight.elem_count() {
        return Err(Error::validation(
            "rms_norm weight length must equal last dim",
        ));
    }
    let xf = x.to_dtype(DType::F32)?;
    let wf = weight.to_dtype(DType::F32)?;
    let ms = xf.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    let inv_std = ms.affine(1.0, eps)?.sqrt()?;
    Ok(xf.broadcast_div(&inv_std)?.broadcast_mul(&wf)?)
}

/// Linear projection `x [..., in] @ w [out, in]^T + bias` computed in F32 returning `[..., out]`.
pub(crate) fn linear(x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
    if w.rank() != 2
        || x.rank() == 0
        || x.dims().last().copied() != Some(w.dims()[1])
        || w.dims()[1] == 0
    {
        return Err(Error::validation(
            "linear expects 2D w [out,in] and matching last input dim",
        ));
    }
    let in_c = w.dims()[1];
    let out_c = w.dims()[0];
    let rows = x
        .elem_count()
        .checked_div(in_c)
        .ok_or_else(|| Error::validation("linear row count division failed"))?;
    let xf = x
        .to_dtype(DType::F32)?
        .reshape((rows, in_c))?
        .contiguous()?;
    let wt = w.to_dtype(DType::F32)?.t()?.contiguous()?;
    let mut y2 = xf.matmul(&wt)?;
    if let Some(bias) = b {
        if bias.elem_count() != out_c {
            return Err(Error::validation("linear bias length mismatch"));
        }
        y2 = y2.broadcast_add(&bias.to_dtype(DType::F32)?)?;
    }
    let mut out_shape: Vec<usize> = x.dims().to_vec();
    if let Some(last) = out_shape.last_mut() {
        *last = out_c;
    }
    Ok(y2.reshape(candle_core::Shape::from(out_shape))?)
}

/// SwiGLU elementwise product `silu(gate) * up` in F32.
pub(crate) fn swiglu(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    if gate.dims() != up.dims() {
        return Err(Error::validation("swiglu gate and up shapes must match"));
    }
    let g = gate.to_dtype(DType::F32)?.silu()?;
    Ok(g.broadcast_mul(&up.to_dtype(DType::F32)?)?)
}

/// Half-split rotary `(cos_full, sin_full)` each `[seq_len, head_dim]` F32 on `device` from `start_pos`.
pub(crate) fn rotary_cos_sin(
    start_pos: usize,
    seq_len: usize,
    head_dim: usize,
    theta: f64,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    if head_dim == 0
        || !head_dim.is_multiple_of(2)
        || seq_len == 0
        || theta <= 0.0
        || !theta.is_finite()
    {
        return Err(Error::validation(
            "rotary_cos_sin invalid head_dim, seq_len or theta",
        ));
    }
    let half = head_dim / 2;
    let mut cos_flat = Vec::with_capacity(seq_len * head_dim);
    let mut sin_flat = Vec::with_capacity(seq_len * head_dim);
    let hd_f = u_to_f64(head_dim)?;
    for pos in 0..seq_len {
        let p = u_to_f64(start_pos + pos)?;
        let mut rc: Vec<f32> = Vec::with_capacity(half);
        let mut rs: Vec<f32> = Vec::with_capacity(half);
        for j in 0..half {
            let exponent = u_to_f64(2 * j)? / hd_f;
            let angle = p * theta.powf(-exponent);
            rc.push(f64_to_f32(angle.cos())?);
            rs.push(f64_to_f32(angle.sin())?);
        }
        cos_flat.extend_from_slice(&rc);
        cos_flat.extend_from_slice(&rc);
        sin_flat.extend_from_slice(&rs);
        sin_flat.extend_from_slice(&rs);
    }
    let cos = Tensor::from_vec(cos_flat, (seq_len, head_dim), device)?;
    let sin = Tensor::from_vec(sin_flat, (seq_len, head_dim), device)?;
    Ok((cos, sin))
}

/// Applies half-split rotate-half rotary to `x` `[B, H, T, D]` using `cos_full`/`sin_full` of `T*D` elements.
pub(crate) fn apply_rope_half(x: &Tensor, cos_full: &Tensor, sin_full: &Tensor) -> Result<Tensor> {
    if x.rank() != 4 {
        return Err(Error::validation(
            "apply_rope_half expects rank-4 x [B,H,T,D]",
        ));
    }
    let t_len = x.dims()[2];
    let d = x.dims()[3];
    if !d.is_multiple_of(2)
        || cos_full.elem_count() != t_len * d
        || sin_full.elem_count() != t_len * d
    {
        return Err(Error::validation(
            "apply_rope_half cos/sin element count mismatch",
        ));
    }
    let xf = x.to_dtype(DType::F32)?;
    let cf = cos_full.to_dtype(DType::F32)?.reshape((1, 1, t_len, d))?;
    let sf = sin_full.to_dtype(DType::F32)?.reshape((1, 1, t_len, d))?;
    let half = d / 2;
    let x1 = xf.narrow(3, 0, half)?;
    let x2 = xf.narrow(3, half, half)?;
    let x2n = x2.neg()?;
    let rot = Tensor::cat(&[&x2n, &x1], 3)?;
    Ok(xf
        .broadcast_mul(&cf)?
        .broadcast_add(&rot.broadcast_mul(&sf)?)?)
}

/// Repeats KV heads for GQA: `[B, kv_heads, L, D]` -> `[B, q_heads, L, D]` (`kv` head `h` repeated `q/kv` times).
pub(crate) fn repeat_kv_heads(kv: &Tensor, q_heads: usize) -> Result<Tensor> {
    if kv.rank() != 4 || kv.dims()[1] == 0 || q_heads == 0 || !q_heads.is_multiple_of(kv.dims()[1])
    {
        return Err(Error::validation(
            "repeat_kv_heads invalid head counts or rank",
        ));
    }
    let kv_heads = kv.dims()[1];
    if q_heads == kv_heads {
        return Ok(kv.clone());
    }
    let group = q_heads / kv_heads;
    let mut parts: Vec<Tensor> = Vec::with_capacity(q_heads);
    for h in 0..kv_heads {
        let head = kv.narrow(1, h, 1)?;
        for _ in 0..group {
            parts.push(head.clone());
        }
    }
    let refs: Vec<&Tensor> = parts.iter().collect();
    Ok(Tensor::cat(&refs, 1)?)
}

/// Scaled dot-product attention with F32 softmax over keys and optional additive mask broadcastable to scores.
pub(crate) fn sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    additive_mask: Option<&Tensor>,
) -> Result<Tensor> {
    if q.rank() != 4 || k.rank() != 4 || v.rank() != 4 {
        return Err(Error::validation("sdpa expects rank-4 tensors"));
    }
    let k_rep = if k.dims()[1] != q.dims()[1] {
        repeat_kv_heads(k, q.dims()[1])?
    } else {
        k.to_dtype(DType::F32)?
    };
    let v_rep = if v.dims()[1] != q.dims()[1] {
        repeat_kv_heads(v, q.dims()[1])?
    } else {
        v.to_dtype(DType::F32)?
    };
    let qf = q.to_dtype(DType::F32)?;
    let kt = k_rep.transpose(2, 3)?.contiguous()?;
    let hd_f = u_to_f64(qf.dims()[3])?;
    let scale = hd_f.powf(-0.5);
    let mut scores = qf.matmul(&kt)?.affine(scale, 0.0)?;
    if let Some(m) = additive_mask {
        let tk = scores.dims()[3];
        let mf = m.to_dtype(DType::F32)?;
        let m_use = if mf.rank() >= 1 && mf.dims()[mf.rank() - 1] > tk {
            mf.narrow(mf.rank() - 1, 0, tk)?
        } else {
            mf
        };
        scores = scores.broadcast_add(&m_use)?;
    }
    let mx = scores.max_keepdim(candle_core::D::Minus1)?;
    let e = scores.broadcast_sub(&mx)?.exp()?;
    let probs = e.broadcast_div(&e.sum_keepdim(candle_core::D::Minus1)?)?;
    Ok(probs.matmul(&v_rep)?)
}

/// Additive attention bias `[batch, seq_q, key_len_total]`: masked keys get `f32::MIN / 4`, kept keys `0.0`.
pub(crate) fn causal_key_bias(
    batch: usize,
    seq_q: usize,
    past_len: usize,
    key_mask: Option<&[u32]>,
    key_len_total: usize,
) -> Result<Vec<f32>> {
    if batch == 0 || seq_q == 0 || key_len_total == 0 {
        return Err(Error::validation("causal_key_bias non-positive dimension"));
    }
    if let Some(km) = key_mask {
        if km.len() != batch * key_len_total {
            return Err(Error::validation(
                "causal_key_bias key_mask length mismatch",
            ));
        }
    }
    let neg_inf = f32::MIN / 4.0;
    let mut out = vec![0.0f32; batch * seq_q * key_len_total];
    for b in 0..batch {
        for q in 0..seq_q {
            for k in 0..key_len_total {
                let abs_q = past_len + q;
                let masked_by_pad = key_mask.is_some_and(|km| km[b * key_len_total + k] == 0);
                let masked_by_causal = k > abs_q;
                out[(b * seq_q + q) * key_len_total + k] = if masked_by_pad || masked_by_causal {
                    neg_inf
                } else {
                    0.0
                };
            }
        }
    }
    Ok(out)
}
