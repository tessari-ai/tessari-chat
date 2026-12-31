//! VAE channel-wise RMS normalization and 2D convolution helpers (single-frame `T = 1`).

use candle_core::{DType, Tensor};
use num_traits::ToPrimitive;

use crate::error::{Error, Result};

/// Channel-wise `F.normalize` (`eps = 1e-12`) times `sqrt(C)` times `gamma` (4D or 5D channel axis 1).
pub(crate) fn rms_norm(x: &Tensor, gamma: &Tensor) -> Result<Tensor> {
    let c = gamma.elem_count();
    if c == 0 || x.rank() < 2 {
        return Err(Error::validation(
            "rms_norm requires rank >= 2 and non-empty gamma",
        ));
    }
    let xf = x.to_dtype(DType::F32)?;
    let sum_sq = xf.sqr()?.sum_keepdim(1usize)?;
    let denom = sum_sq.sqrt()?.clamp(1e-12, f64::INFINITY)?;
    let c_f = c
        .to_f64()
        .ok_or_else(|| Error::validation("channel count to f64 overflow"))?;
    let y = xf.broadcast_div(&denom)?.affine(c_f.sqrt(), 0.0)?;
    let mut gshape = vec![1usize; x.rank()];
    gshape[1] = c;
    let gt = gamma
        .to_dtype(DType::F32)?
        .to_device(x.device())?
        .reshape(gshape.as_slice())?;
    Ok(y.broadcast_mul(&gt)?.to_dtype(x.dtype())?)
}

/// Shared 4D convolution with bias reshaped `[1, Cout, 1, 1]` (`weight` 4D or 5D with `k_t = 1`).
/// Default per-convolution im2col byte budget (`256 MiB`) to bound Metal `conv2d_im2col` buffers.
pub(crate) const CONV_IM2COL_BUDGET_BYTES: usize = 256 * 1024 * 1024;

/// Partition output rows `0..h_out` into contiguous bands bounded by `max_im2col_bytes` per band.
pub(crate) fn plan_conv_row_bands(
    im2col_bytes_per_row: usize,
    h_out: usize,
    max_im2col_bytes: usize,
) -> Result<Vec<(usize, usize)>> {
    if h_out == 0 || im2col_bytes_per_row == 0 || max_im2col_bytes == 0 {
        return Err(Error::validation(
            "plan_conv_row_bands requires positive per-row bytes, height and budget",
        ));
    }
    let rows_per_band = (max_im2col_bytes / im2col_bytes_per_row).max(1).min(h_out);
    let mut bands = Vec::with_capacity(h_out.div_ceil(rows_per_band));
    let mut y0 = 0usize;
    while y0 < h_out {
        let y1 = y0.saturating_add(rows_per_band).min(h_out);
        bands.push((y0, y1));
        y0 = y1;
    }
    Ok(bands)
}

fn add_conv_bias(y: Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    match bias {
        Some(b) => {
            let b4 = b.to_dtype(DType::F32)?.to_device(y.device())?.reshape((
                1usize,
                b.elem_count(),
                1usize,
                1usize,
            ))?;
            Ok(y.broadcast_add(&b4)?)
        }
        None => Ok(y),
    }
}

/// Shared 4D convolution with bias reshaped `[1, Cout, 1, 1]` (`weight` 4D or 5D with `k_t = 1`).
pub(crate) fn conv2d_4d_bias(
    x4: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    padding: usize,
    stride: usize,
) -> Result<Tensor> {
    conv2d_4d_bias_with_budget(x4, weight, bias, padding, stride, CONV_IM2COL_BUDGET_BYTES)
}

/// `conv2d_4d_bias` with explicit im2col byte budget; large inputs run exact row bands.
pub(crate) fn conv2d_4d_bias_with_budget(
    x4: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    padding: usize,
    stride: usize,
    max_im2col_bytes: usize,
) -> Result<Tensor> {
    if x4.rank() != 4 || stride == 0 {
        return Err(Error::validation(
            "conv2d_4d_bias expects 4D input and non-zero stride",
        ));
    }
    let w4 = match weight.rank() {
        4 => weight.to_dtype(DType::F32)?.to_device(x4.device())?,
        5 => {
            if weight.dims()[2] != 1 {
                return Err(Error::WeightsInvalid {
                    detail: "5D conv weight temporal kernel k_t must be 1 for T=1 mode".to_string(),
                });
            }
            weight
                .squeeze(2usize)?
                .to_dtype(DType::F32)?
                .to_device(x4.device())?
        }
        r => {
            return Err(Error::WeightsInvalid {
                detail: format!("unsupported conv weight rank {r}"),
            })
        }
    };
    let kh = w4.dims()[2];
    let kw = w4.dims()[3];
    let h_in = x4.dims()[2];
    let w_in = x4.dims()[3];
    let padded_h = h_in
        .checked_add(padding.saturating_mul(2))
        .ok_or_else(|| Error::validation("padded height overflow"))?;
    let padded_w = w_in
        .checked_add(padding.saturating_mul(2))
        .ok_or_else(|| Error::validation("padded width overflow"))?;
    if padded_h < kh || padded_w < kw {
        return Err(Error::validation("kernel larger than padded input"));
    }
    let h_out = (padded_h - kh) / stride + 1;
    let w_out = (padded_w - kw) / stride + 1;
    let per_row_bytes = w4.dims()[1]
        .checked_mul(kh)
        .and_then(|v| v.checked_mul(kw))
        .and_then(|v| v.checked_mul(w_out))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| Error::validation("im2col row bytes overflow"))?;
    let fits = per_row_bytes
        .checked_mul(h_out)
        .map(|total| total <= max_im2col_bytes)
        .unwrap_or(false);

    if fits || max_im2col_bytes == 0 {
        let y = x4
            .to_dtype(DType::F32)?
            .conv2d(&w4, padding, stride, 1, 1)?;
        return add_conv_bias(y, bias);
    }

    let bands = plan_conv_row_bands(per_row_bytes, h_out, max_im2col_bytes)?;
    let xf = x4.to_dtype(DType::F32)?;
    let y_cat = {
        let xp = if padding > 0 {
            xf.pad_with_zeros(2usize, padding, padding)?
                .pad_with_zeros(3usize, padding, padding)?
        } else {
            xf.clone()
        };
        let mut parts = Vec::with_capacity(bands.len());
        for (y0, y1) in &bands {
            let last = y1
                .checked_sub(1)
                .ok_or_else(|| Error::validation("band y1 >= 1"))?;
            let start_in = y0
                .checked_mul(stride)
                .ok_or_else(|| Error::validation("start_in overflow"))?;
            let last_in = last
                .checked_mul(stride)
                .ok_or_else(|| Error::validation("last_in overflow"))?;
            let in_h = last_in
                .checked_sub(start_in)
                .and_then(|d| d.checked_add(kh))
                .ok_or_else(|| Error::validation("in_h overflow"))?;
            let part = {
                let xb = xp.narrow(2usize, start_in, in_h)?.contiguous()?;
                xb.conv2d(&w4, 0, stride, 1, 1)?
            };
            parts.push(part);
            // Ensure previous band's im2col buffers are released by Metal before next band.
            xf.device().synchronize()?;
        }
        let refs: Vec<&Tensor> = parts.iter().collect();
        Tensor::cat(&refs, 2usize)?
    };
    add_conv_bias(y_cat, bias)
}

/// 5D single-frame `[B, C, 1, H, W]` convolution via 2D squeeze (`T` must be `1`).
pub(crate) fn conv2d_5d(
    x5: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    padding: usize,
    stride: usize,
) -> Result<Tensor> {
    if x5.rank() != 5 || x5.dims()[2] != 1 {
        return Err(Error::validation("conv2d_5d expects 5D input with T = 1"));
    }
    let out4 = conv2d_4d_bias(&x5.squeeze(2usize)?, weight, bias, padding, stride)?;
    Ok(out4.unsqueeze(2usize)?)
}

/// Zero-pad H bottom and W right of 5D `[B, C, T, H, W]` input (asymmetric `ZeroPad2d((0, r, 0, b))`).
pub(crate) fn pad_bottom_right_5d(x5: &Tensor, bottom: usize, right: usize) -> Result<Tensor> {
    if x5.rank() != 5 {
        return Err(Error::validation("pad_bottom_right_5d expects 5D input"));
    }
    let d = x5.dims();
    let (b, c, t, w) = (d[0], d[1], d[2], d[4]);
    if bottom == 0 && right == 0 {
        return Ok(x5.clone());
    }
    let out = if bottom > 0 {
        let zs = [b, c, t, bottom, w];
        let zh = Tensor::zeros(zs.as_slice(), DType::F32, x5.device())?;
        Tensor::cat(&[x5, &zh], 3usize)?
    } else {
        x5.clone()
    };
    if right > 0 {
        let h2 = out.dims()[3];
        let zs2 = [b, c, t, h2, right];
        let zw = Tensor::zeros(zs2.as_slice(), DType::F32, x5.device())?;
        Ok(Tensor::cat(&[&out, &zw], 4usize)?)
    } else {
        Ok(out)
    }
}
