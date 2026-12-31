//! F32 `RMSNorm` (last-dim `weight` scale, no `sqrt(C)` factor) and affine `LayerNorm` helpers.

use candle_core::{DType, Tensor};

use crate::error::{Error, Result};

fn last_dim_view(w: &Tensor, x: &Tensor) -> Result<Tensor> {
    let rank = x.rank();
    let last = rank
        .checked_sub(1)
        .ok_or_else(|| Error::validation("norm input must have rank >= 1"))?;
    let n = w.elem_count();
    if x.dims()[last] != n {
        return Err(Error::validation(format!(
            "norm weight element count {n} != input last dim {}",
            x.dims()[last]
        )));
    }
    let mut shape = vec![1usize; rank];
    shape[last] = n;
    Ok(w.to_dtype(DType::F32)?
        .to_device(x.device())?
        .reshape(shape.as_slice())?)
}

/// HF `Qwen3VLTextRMSNorm`: `x * rsqrt(mean(x^2) + eps) * weight` computed in F32.
pub(crate) fn rms_norm_last_dim(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let last = x
        .rank()
        .checked_sub(1)
        .ok_or_else(|| Error::validation("rms_norm input must have rank >= 1"))?;
    let xf = x.to_dtype(DType::F32)?;
    let ms = xf.sqr()?.mean_keepdim(last)?;
    let inv = ms.affine(1.0, eps)?.sqrt()?.recip()?;
    let y = xf.broadcast_mul(&inv)?;
    let wv = last_dim_view(weight, &xf)?;
    Ok(y.broadcast_mul(&wv)?.to_dtype(x.dtype())?)
}

/// HF LayerNorm with affine `weight` and `bias`, biased variance `mean((x - mean)^2)` in F32.
pub(crate) fn layer_norm_last_dim(
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f64,
) -> Result<Tensor> {
    let last = x
        .rank()
        .checked_sub(1)
        .ok_or_else(|| Error::validation("layer_norm input must have rank >= 1"))?;
    let xf = x.to_dtype(DType::F32)?;
    let mu = xf.mean_keepdim(last)?;
    let diff = xf.broadcast_sub(&mu)?;
    let var = diff.sqr()?.mean_keepdim(last)?;
    let inv_std = var.affine(1.0, eps)?.sqrt()?.recip()?;
    let y = diff.broadcast_mul(&inv_std)?;
    let wv = last_dim_view(weight, &xf)?;
    let bv = last_dim_view(bias, &xf)?;
    Ok(y.broadcast_mul(&wv)?
        .broadcast_add(&bv)?
        .to_dtype(x.dtype())?)
}
