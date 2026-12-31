//! Budgeted 2D convolution and causal 3D convolution on exact im2col-bounded tiles.

use candle_core::{DType, Tensor};

use crate::error::{Error, Result};
use crate::ops::Conv3dParams;

use super::plan::plan_im2col_band_windows;

const MAX_CONV3D_OUT_ELEMENTS: usize = 500_000_000;

fn out_dim(padded: usize, kernel: usize, stride: usize) -> Result<usize> {
    if stride == 0 {
        return Err(Error::validation("conv stride must be positive"));
    }
    let diff = padded
        .checked_sub(kernel)
        .ok_or_else(|| Error::validation("kernel exceeds padded input"))?;
    diff.checked_div(stride)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| Error::validation("conv output dim overflow"))
}

pub(crate) fn conv2d_im2col_bounded(
    x4: &Tensor,
    w4: &Tensor,
    stride: usize,
    budget_bytes: usize,
) -> Result<Tensor> {
    let d = x4.dims();
    let wd = w4.dims();
    if d.len() != 4 || wd.len() != 4 || d[1] != wd[1] || stride == 0 {
        return Err(Error::validation(
            "im2col bounded conv2d input/kernel shape mismatch",
        ));
    }
    let (b, c_in, h_in, w_in) = (d[0], d[1], d[2], d[3]);
    let (_c_out, _, kh, kw) = (wd[0], wd[1], wd[2], wd[3]);
    let h_out = out_dim(h_in, kh, stride)?;
    let w_out = out_dim(w_in, kw, stride)?;
    let eb = match x4.dtype() {
        DType::F32 => 4usize,
        DType::F16 | DType::BF16 => 2usize,
        other => {
            return Err(Error::validation(format!(
                "im2col budget unsupported dtype {other:?}"
            )))
        }
    };
    let k_elems = c_in
        .checked_mul(kh)
        .and_then(|v| v.checked_mul(kw))
        .ok_or_else(|| Error::validation("k_elems overflow"))?;
    let row_bytes = w_out
        .checked_mul(k_elems)
        .and_then(|v| v.checked_mul(eb))
        .ok_or_else(|| Error::validation("row im2col bytes overflow"))?;
    let wins = plan_im2col_band_windows(b, h_out, row_bytes, budget_bytes)?;
    let b_sub = wins.first().map(|w| w.1).unwrap_or(1).max(1);
    let bh = wins.first().map(|w| w.3).unwrap_or(h_out).max(1);
    let mut out_b = Vec::new();
    let mut b0 = 0usize;
    while b0 < b {
        let bl = (b - b0).min(b_sub);
        let x_sub = x4.narrow(0, b0, bl)?;
        let mut h_parts = Vec::new();
        let mut y0 = 0usize;
        while y0 < h_out {
            let yl = (h_out - y0).min(bh);
            let in_h = (yl - 1)
                .checked_mul(stride)
                .and_then(|v| v.checked_add(kh))
                .ok_or_else(|| Error::validation("in_h overflow"))?;
            let start_h = y0
                .checked_mul(stride)
                .ok_or_else(|| Error::validation("start_h overflow"))?;
            let yb = x_sub
                .narrow(2, start_h, in_h)?
                .contiguous()?
                .conv2d(w4, 0, stride, 1, 1)?;
            h_parts.push(yb);
            y0 = y0
                .checked_add(yl)
                .ok_or_else(|| Error::validation("y0 overflow"))?;
        }
        let hrefs: Vec<&Tensor> = h_parts.iter().collect();
        out_b.push(Tensor::cat(&hrefs, 2)?);
        b0 = b0
            .checked_add(bl)
            .ok_or_else(|| Error::validation("b0 overflow"))?;
    }
    let brefs: Vec<&Tensor> = out_b.iter().collect();
    Ok(Tensor::cat(&brefs, 0)?)
}

pub(crate) fn conv3d_budgeted(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    params: &Conv3dParams,
    budget_bytes: usize,
) -> Result<Tensor> {
    let dims = x.dims();
    let wd = weight.dims();
    if dims.len() != 5
        || wd.len() != 5
        || wd[1] != dims[1]
        || params.stride_t == 0
        || params.stride_hw == 0
    {
        return Err(Error::validation("im2col conv3d dims mismatch"));
    }
    let (b, c_in) = (dims[0], dims[1]);
    let (c_out, _, kt, kh, kw) = (wd[0], wd[1], wd[2], wd[3], wd[4]);
    let t_pad = dims[2]
        .checked_add(params.pad_t_left)
        .and_then(|v| v.checked_add(params.pad_t_right))
        .ok_or_else(|| Error::validation("t_pad overflow"))?;
    let h_pad = dims[3]
        .checked_add(
            params
                .pad_hw
                .checked_mul(2)
                .ok_or_else(|| Error::validation("pad_hw overflow"))?,
        )
        .ok_or_else(|| Error::validation("h_pad overflow"))?;
    let w_pad = dims[4]
        .checked_add(
            params
                .pad_hw
                .checked_mul(2)
                .ok_or_else(|| Error::validation("pad_hw overflow"))?,
        )
        .ok_or_else(|| Error::validation("w_pad overflow"))?;
    let t_out = out_dim(t_pad, kt, params.stride_t)?;
    let h_out = out_dim(h_pad, kh, params.stride_hw)?;
    let w_out = out_dim(w_pad, kw, params.stride_hw)?;
    let out_elems = b
        .checked_mul(c_out)
        .and_then(|v| v.checked_mul(t_out))
        .and_then(|v| v.checked_mul(h_out))
        .and_then(|v| v.checked_mul(w_out))
        .ok_or_else(|| Error::validation("out_elems overflow"))?;
    if out_elems > MAX_CONV3D_OUT_ELEMENTS {
        return Err(Error::OutOfMemory {
            detail: format!("conv3d output {out_elems} exceeds budget"),
        });
    }
    let w_cast = weight.to_dtype(x.dtype())?;
    let mut xp = x.pad_with_zeros(2, params.pad_t_left, params.pad_t_right)?;
    if params.pad_hw > 0 {
        xp = xp
            .pad_with_zeros(3, params.pad_hw, params.pad_hw)?
            .pad_with_zeros(4, params.pad_hw, params.pad_hw)?;
    }
    let xt = xp.transpose(1, 2)?.contiguous()?;
    let bt = b
        .checked_mul(t_out)
        .ok_or_else(|| Error::validation("bt overflow"))?;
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
                            .ok_or_else(|| Error::validation("t index mul overflow"))?,
                    )
                    .ok_or_else(|| Error::validation("t index overflow"))?;
                idx_u32
                    .push(u32::try_from(val).map_err(|_| Error::validation("u32 index overflow"))?);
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
        let y_tap = conv2d_im2col_bounded(&x_flat, &w_tap, params.stride_hw, budget_bytes)?
            .reshape((b, t_out, c_out, h_out, w_out))?
            .transpose(1, 2)?
            .contiguous()?;
        acc = Some(match acc {
            None => y_tap,
            Some(prev) => prev.broadcast_add(&y_tap)?,
        });
    }
    let mut y = acc.ok_or_else(|| Error::validation("conv3d produced no taps"))?;
    if let Some(bt_t) = bias {
        if bt_t.elem_count() != c_out {
            return Err(Error::validation("conv3d bias size mismatch"));
        }
        y = y.broadcast_add(
            &bt_t
                .to_device(y.device())?
                .to_dtype(y.dtype())?
                .reshape((1, c_out, 1, 1, 1))?,
        )?;
    }
    Ok(y)
}
