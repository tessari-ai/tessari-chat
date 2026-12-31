//! Causal/general 3D convolution via temporal-tap batched 2D convolutions on device.

use candle_core::Tensor;

use crate::error::{Error, Result};
use crate::weights::common::weights_err;

/// Maximum output element budget per conv3d call (500M elements) to refuse allocation bombs.
const MAX_CONV3D_OUT_ELEMENTS: usize = 500_000_000;

/// Explicit asymmetric time padding and square spatial padding/stride parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv3dParams {
    /// Temporal stride applied along axis T.
    pub stride_t: usize,
    /// Spatial stride applied equally to H and W.
    pub stride_hw: usize,
    /// Left (past) temporal zero-padding count.
    pub pad_t_left: usize,
    /// Right (future) temporal zero-padding count.
    pub pad_t_right: usize,
    /// Symmetric spatial zero-padding for H and W.
    pub pad_hw: usize,
}

impl Conv3dParams {
    /// Constructs explicit `Conv3dParams` (callers must keep strides non-zero).
    pub fn new(
        stride_t: usize,
        stride_hw: usize,
        pad_t_left: usize,
        pad_t_right: usize,
        pad_hw: usize,
    ) -> Self {
        Self {
            stride_t,
            stride_hw,
            pad_t_left,
            pad_t_right,
            pad_hw,
        }
    }

    /// Standard causal time padding (`pad_t_left = kernel_t - 1`, `pad_t_right = 0`).
    pub fn causal(
        kernel_t: usize,
        stride_t: usize,
        stride_hw: usize,
        pad_hw: usize,
    ) -> Result<Self> {
        if stride_t == 0 || stride_hw == 0 {
            return Err(weights_err("conv3d stride must be positive non-zero"));
        }
        let pad_t_left = kernel_t
            .checked_sub(1)
            .ok_or_else(|| weights_err("conv3d kernel_t must be positive non-zero"))?;
        Ok(Self {
            stride_t,
            stride_hw,
            pad_t_left,
            pad_t_right: 0,
            pad_hw,
        })
    }
}

fn out_len(padded: usize, kernel: usize, stride: usize, what: &str) -> Result<usize> {
    if stride == 0 {
        return Err(weights_err(format!(
            "conv3d {what} stride must be positive"
        )));
    }
    let diff = padded.checked_sub(kernel).ok_or_else(|| {
        weights_err(format!(
            "conv3d {what} kernel {kernel} exceeds padded input {padded}"
        ))
    })?;
    let steps = diff / stride;
    steps
        .checked_add(1)
        .ok_or_else(|| weights_err(format!("conv3d {what} output dim overflow")))
}

/// 3D convolution over `x` `[B, C_in, T, H, W]` with `weight` `[C_out, C_in, k_t, k_h, k_w]`.
///
/// Implemented as `k_t` batched 2D convolutions over flattened `[B*T_out, C_in, H, W]` summed
/// together (`k_t` conv2d calls total on the target device, including Metal).
pub fn conv3d(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    params: &Conv3dParams,
) -> Result<Tensor> {
    let dims = x.dims();
    if dims.len() != 5 {
        return Err(weights_err(
            "conv3d input must be rank 5 [B, C_in, T, H, W]",
        ));
    }
    let (b, c_in, t_in, h_in, w_in) = (dims[0], dims[1], dims[2], dims[3], dims[4]);
    let wd = weight.dims();
    if wd.len() != 5 {
        return Err(weights_err(
            "conv3d weight must be rank 5 [C_out, C_in, k_t, k_h, k_w]",
        ));
    }
    let (c_out, wc_in, kt, kh, kw) = (wd[0], wd[1], wd[2], wd[3], wd[4]);
    if params.stride_t == 0 || params.stride_hw == 0 {
        return Err(weights_err("conv3d stride must be positive non-zero"));
    }
    if kt == 0 || kh == 0 || kw == 0 || wc_in != c_in {
        return Err(weights_err(
            "conv3d kernel dims invalid or C_in mismatch with weight",
        ));
    }

    let t_pad = t_in
        .checked_add(params.pad_t_left)
        .and_then(|v| v.checked_add(params.pad_t_right))
        .ok_or_else(|| weights_err("conv3d time padding overflow"))?;
    let h_pad = h_in
        .checked_add(
            params
                .pad_hw
                .checked_mul(2)
                .ok_or_else(|| weights_err("pad_hw overflow"))?,
        )
        .ok_or_else(|| weights_err("conv3d h pad overflow"))?;
    let w_pad = w_in
        .checked_add(
            params
                .pad_hw
                .checked_mul(2)
                .ok_or_else(|| weights_err("pad_hw overflow"))?,
        )
        .ok_or_else(|| weights_err("conv3d w pad overflow"))?;

    let t_out = out_len(t_pad, kt, params.stride_t, "time")?;
    let h_out = out_len(h_pad, kh, params.stride_hw, "height")?;
    let w_out = out_len(w_pad, kw, params.stride_hw, "width")?;
    let out_elems = b
        .checked_mul(c_out)
        .and_then(|v| v.checked_mul(t_out))
        .and_then(|v| v.checked_mul(h_out))
        .and_then(|v| v.checked_mul(w_out))
        .ok_or_else(|| weights_err("conv3d output element count overflow"))?;
    if out_elems > MAX_CONV3D_OUT_ELEMENTS {
        return Err(Error::OutOfMemory {
            detail: format!(
                "conv3d output {out_elems} elements exceeds budget {MAX_CONV3D_OUT_ELEMENTS}"
            ),
        });
    }

    let w_cast = weight.to_dtype(x.dtype())?;
    let mut xp = x.pad_with_zeros(2, params.pad_t_left, params.pad_t_right)?;
    if params.pad_hw > 0 {
        xp = xp
            .pad_with_zeros(3, params.pad_hw, params.pad_hw)?
            .pad_with_zeros(4, params.pad_hw, params.pad_hw)?;
    }

    let bt = b
        .checked_mul(t_out)
        .ok_or_else(|| weights_err("conv3d batch*time overflow"))?;
    // Put T outer relative to channels so flattening B,T gives per-frame [C_in,H,W] batches.
    let xt = xp.transpose(1, 2)?.contiguous()?;
    let mut acc: Option<Tensor> = None;

    for kt_idx in 0..kt {
        let tap_x = if params.stride_t == 1 {
            xt.narrow(1, kt_idx, t_out)?
        } else {
            let mut idx_u32 = Vec::with_capacity(t_out);
            for ti in 0..t_out {
                let val = kt_idx
                    .checked_add(
                        ti.checked_mul(params.stride_t)
                            .ok_or_else(|| weights_err("frame index overflow"))?,
                    )
                    .ok_or_else(|| weights_err("frame index overflow"))?;
                idx_u32
                    .push(u32::try_from(val).map_err(|_| weights_err("frame index u32 overflow"))?);
            }
            let idx_t = Tensor::from_vec(idx_u32, (t_out,), &candle_core::Device::Cpu)?
                .to_device(x.device())?;
            xt.index_select(&idx_t, 1)?
        };
        let x_flat = tap_x.contiguous()?.reshape((bt, c_in, h_pad, w_pad))?;
        let w_tap = w_cast
            .narrow(2, kt_idx, 1)?
            .contiguous()?
            .squeeze(2)?
            .reshape((c_out, c_in, kh, kw))?;
        let y_tap = x_flat
            .conv2d(&w_tap, 0, params.stride_hw, 1, 1)?
            .reshape((b, t_out, c_out, h_out, w_out))?
            .transpose(1, 2)?
            .contiguous()?;
        acc = Some(match acc {
            None => y_tap,
            Some(prev) => prev.broadcast_add(&y_tap)?,
        });
    }

    let mut y = acc.ok_or_else(|| weights_err("conv3d produced no temporal taps"))?;
    if let Some(bias_t) = bias {
        if bias_t.elem_count() != c_out {
            return Err(weights_err("conv3d bias element count must equal C_out"));
        }
        let b5 = bias_t
            .to_device(y.device())?
            .to_dtype(y.dtype())?
            .reshape((1, c_out, 1, 1, 1))?;
        y = y.broadcast_add(&b5)?;
    }
    Ok(y)
}
