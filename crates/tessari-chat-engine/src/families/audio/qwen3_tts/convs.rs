//! Causal conv/conv-transpose, depthwise conv, LayerNorm, SnakeBeta and mask primitives.

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::families::audio::chatterbox::convops::{conv1d_op, conv_transpose1d_op, pad1d_zeros};

fn causal_left_pad(k: usize, dilation: usize) -> Result<usize> {
    if k == 0 || dilation == 0 {
        return Err(Error::validation("kernel and dilation must be positive"));
    }
    k.checked_sub(1)
        .and_then(|v| v.checked_mul(dilation))
        .ok_or_else(|| Error::validation("causal left pad overflow"))
}

/// Causal 1D convolution with left zero padding `(k - 1) * dilation` and output length `T`.
pub(crate) fn causal_conv1d(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    dilation: usize,
) -> Result<Tensor> {
    if x.rank() != 3 || w.rank() != 3 {
        return Err(Error::validation("causal_conv1d expects 3D x and w"));
    }
    let lp = causal_left_pad(w.dims()[2], dilation)?;
    let padded = pad1d_zeros(x, lp, 0)?;
    let y = conv1d_op(&padded, w, b, 1, 0, dilation)?;
    if y.dims()[2] != x.dims()[2] {
        return Err(Error::validation("causal_conv1d output length mismatch"));
    }
    Ok(y)
}

/// Causal transposed conv (`[in, out, k]` weight) trimmed on the RIGHT to `T_in * stride`.
pub(crate) fn causal_conv_transpose1d(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    stride: usize,
) -> Result<Tensor> {
    if x.rank() != 3 || w.rank() != 3 || stride == 0 {
        return Err(Error::validation(
            "invalid causal_conv_transpose1d input or stride",
        ));
    }
    let k = w.dims()[2];
    if k < stride {
        return Err(Error::validation(
            "conv_transpose kernel < stride (negative right trim)",
        ));
    }
    let target_len = x.dims()[2]
        .checked_mul(stride)
        .ok_or_else(|| Error::validation("conv_transpose output length overflow"))?;
    let y = conv_transpose1d_op(x, w, b, stride, 0)?;
    if y.dims()[2] < target_len {
        return Err(Error::validation(
            "conv_transpose raw output shorter than target",
        ));
    }
    Ok(y.narrow(2, 0, target_len)?)
}

fn depthwise_inner(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    dilation: usize,
    dev: &Device,
) -> candle_core::Result<Tensor> {
    let xc = x.to_device(dev)?.to_dtype(DType::F32)?.contiguous()?;
    let wc = w.to_device(dev)?.to_dtype(DType::F32)?.contiguous()?;
    let c = xc.dims()[1];
    let y = xc.conv1d(&wc, 0, 1, dilation, c)?;
    match b {
        Some(bt) => y.broadcast_add(
            &bt.to_device(dev)?
                .to_dtype(DType::F32)?
                .reshape((1, c, 1))?,
        ),
        None => Ok(y),
    }
}

/// Depthwise causal conv1d (`groups = C`, weight `[C, 1, K]`) with left zero pad and Metal fallback.
pub(crate) fn depthwise_causal_conv1d(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    dilation: usize,
) -> Result<Tensor> {
    if x.rank() != 3 || w.rank() != 3 || w.dims()[1] != 1 || w.dims()[0] != x.dims()[1] {
        return Err(Error::validation(
            "depthwise conv expects x [B,C,T] and w [C,1,K]",
        ));
    }
    let lp = causal_left_pad(w.dims()[2], dilation)?;
    let padded = pad1d_zeros(x, lp, 0)?;
    let dev = padded.device().clone();
    match depthwise_inner(&padded, w, b, dilation, &dev) {
        Ok(y) => Ok(y.to_device(&dev)?),
        Err(first) if matches!(dev, Device::Metal(_)) => {
            let yc = depthwise_inner(&padded, w, b, dilation, &Device::Cpu).map_err(|e2| {
                Error::validation(format!("depthwise CPU fallback failed: {first} | {e2}"))
            })?;
            Ok(yc.to_device(&dev)?)
        }
        Err(e) => Err(Error::from(e)),
    }
}

/// Last-dimension LayerNorm with biased variance `(x - mean)^2.mean()` and `eps`.
pub(crate) fn layer_norm_last_dim(
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f64,
) -> Result<Tensor> {
    if x.rank() == 0 || weight.elem_count() == 0 || bias.elem_count() != weight.elem_count() {
        return Err(Error::validation("layer_norm invalid weight/bias length"));
    }
    if x.dims()[x.rank().saturating_sub(1)] != weight.elem_count() {
        return Err(Error::validation("layer_norm last dim != weight length"));
    }
    let xf = x.to_dtype(DType::F32)?;
    let m = xf.mean_keepdim(candle_core::D::Minus1)?;
    let centered = xf.broadcast_sub(&m)?;
    let var = centered.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    let denom = var.affine(1.0, eps)?.sqrt()?;
    let norm = centered.broadcast_div(&denom)?;
    let scaled = norm.broadcast_mul(&weight.to_dtype(DType::F32)?)?;
    Ok(scaled.broadcast_add(&bias.to_dtype(DType::F32)?)?)
}

/// SnakeBeta activation `x + sin(x*exp(a))^2 / (exp(b) + 1e-9)` on BCT input.
pub(crate) fn snake_beta(x: &Tensor, alpha: &Tensor, beta: &Tensor) -> Result<Tensor> {
    crate::families::audio::ace_step::math::snake_beta_tensor(x, alpha, beta)
}

/// Sliding-window causal additive mask `[seq, seq]`: `0.0` on allowed `k`, `-1e9` elsewhere.
pub(crate) fn sliding_window_mask(seq: usize, window: usize, device: &Device) -> Result<Tensor> {
    if seq == 0 || window == 0 {
        return Err(Error::validation(
            "sliding_window_mask requires positive seq and window",
        ));
    }
    let n = seq
        .checked_mul(seq)
        .ok_or_else(|| Error::validation("mask size overflow"))?;
    let mut data = Vec::with_capacity(n);
    let w_back = window.saturating_sub(1);
    for q in 0..seq {
        let min_k = q.saturating_sub(w_back);
        for k in 0..seq {
            let allowed = k <= q && k >= min_k;
            data.push(if allowed { 0.0f32 } else { -1.0e9f32 });
        }
    }
    Ok(Tensor::from_vec(data, (seq, seq), device)?)
}
