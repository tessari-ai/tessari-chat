//! Convolution, transposed convolution, zero padding and weight-norm merge helpers with CPU fallback.

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};

fn conv1d_inner(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    stride: usize,
    padding: usize,
    dilation: usize,
    dev: &Device,
) -> candle_core::Result<Tensor> {
    let xc = x.to_device(dev)?.to_dtype(DType::F32)?.contiguous()?;
    let wc = w.to_device(dev)?.to_dtype(DType::F32)?.contiguous()?;
    let y = xc.conv1d(&wc, padding, stride, dilation, 1)?;
    match b {
        Some(bt) => {
            let co = y.dims()[1];
            y.broadcast_add(
                &bt.to_device(dev)?
                    .to_dtype(DType::F32)?
                    .reshape((1, co, 1))?,
            )
        }
        None => Ok(y),
    }
}

pub(crate) fn conv1d_op(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    stride: usize,
    padding: usize,
    dilation: usize,
) -> Result<Tensor> {
    let dev = x.device().clone();
    match conv1d_inner(x, w, b, stride, padding, dilation, &dev) {
        Ok(y) => Ok(y.to_device(&dev)?),
        Err(first) if matches!(dev, Device::Metal(_)) => {
            let yc =
                conv1d_inner(x, w, b, stride, padding, dilation, &Device::Cpu).map_err(|e2| {
                    Error::validation(format!(
                        "conv1d CPU fallback failed after Metal error: {first} | {e2}"
                    ))
                })?;
            Ok(yc.to_device(&dev)?)
        }
        Err(e) => Err(Error::Tensor(e)),
    }
}

fn conv_tr_inner(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    stride: usize,
    padding: usize,
    dev: &Device,
) -> candle_core::Result<Tensor> {
    let xc = x.to_device(dev)?.to_dtype(DType::F32)?.contiguous()?;
    let wc = w.to_device(dev)?.to_dtype(DType::F32)?.contiguous()?;
    let y = xc.conv_transpose1d(&wc, padding, 0, stride, 1, 1)?;
    match b {
        Some(bt) => {
            let co = y.dims()[1];
            y.broadcast_add(
                &bt.to_device(dev)?
                    .to_dtype(DType::F32)?
                    .reshape((1, co, 1))?,
            )
        }
        None => Ok(y),
    }
}

pub(crate) fn conv_transpose1d_op(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    stride: usize,
    padding: usize,
) -> Result<Tensor> {
    let dev = x.device().clone();
    match conv_tr_inner(x, w, b, stride, padding, &dev) {
        Ok(y) => Ok(y.to_device(&dev)?),
        Err(first) if matches!(dev, Device::Metal(_)) => {
            let yc = conv_tr_inner(x, w, b, stride, padding, &Device::Cpu).map_err(|e2| {
                Error::validation(format!(
                    "conv_transpose1d CPU fallback failed after Metal error: {first} | {e2}"
                ))
            })?;
            Ok(yc.to_device(&dev)?)
        }
        Err(e) => Err(Error::Tensor(e)),
    }
}

pub(crate) fn pad1d_zeros(x: &Tensor, left: usize, right: usize) -> Result<Tensor> {
    if left == 0 && right == 0 {
        return Ok(x.clone());
    }
    let d = x.dims();
    if d.len() != 3 {
        return Err(Error::validation("pad1d_zeros expects 3D tensor"));
    }
    let mut parts: Vec<Tensor> = Vec::with_capacity(3);
    if left > 0 {
        parts.push(Tensor::zeros((d[0], d[1], left), x.dtype(), x.device())?);
    }
    parts.push(x.clone());
    if right > 0 {
        parts.push(Tensor::zeros((d[0], d[1], right), x.dtype(), x.device())?);
    }
    let refs: Vec<&Tensor> = parts.iter().collect();
    Ok(Tensor::cat(&refs, 2)?)
}

pub(crate) fn conv2d_op(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    sh: usize,
    sw: usize,
    pad: usize,
) -> Result<Tensor> {
    let d = x.dims();
    if d.len() != 4 || w.dims().len() != 4 || sh == 0 || sw == 0 {
        return Err(Error::validation(
            "conv2d_op expects 4D input and kernel and nonzero strides",
        ));
    }
    let (b_sz, c_in, h, w_in) = (d[0], d[1], d[2], d[3]);
    let (c_out, wc_in, kh, kw) = (w.dims()[0], w.dims()[1], w.dims()[2], w.dims()[3]);
    if wc_in != c_in {
        return Err(Error::validation("conv2d_op input channel mismatch"));
    }
    if h + 2 * pad < kh || w_in + 2 * pad < kw {
        return Err(Error::validation(
            "conv2d_op kernel larger than padded input",
        ));
    }
    let h_out = (h + 2 * pad - kh) / sh + 1;
    let w_out = (w_in + 2 * pad - kw) / sw + 1;
    let kdim = c_in * kh * kw;
    let n_patches = b_sz * h_out * w_out;

    let xc = x
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .contiguous()?;
    let xv = xc.flatten_all()?.to_vec1::<f32>()?;
    let mut cols = vec![0.0f32; n_patches * kdim];
    for bb in 0..b_sz {
        for oy in 0..h_out {
            for ox in 0..w_out {
                let row = (bb * h_out + oy) * w_out + ox;
                for cc in 0..c_in {
                    for dy in 0..kh {
                        let iy = oy * sh + dy;
                        if iy >= pad && iy - pad < h {
                            let sy = iy - pad;
                            for dx in 0..kw {
                                let ix = ox * sw + dx;
                                if ix >= pad && ix - pad < w_in {
                                    let sx = ix - pad;
                                    let src = ((bb * c_in + cc) * h + sy) * w_in + sx;
                                    let dst = row * kdim + ((cc * kh + dy) * kw + dx);
                                    cols[dst] = xv[src];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let cols_t = Tensor::from_vec(cols, (n_patches, kdim), x.device())?;
    let wm = w.to_dtype(DType::F32)?.reshape((c_out, kdim))?.t()?;
    let y = cols_t
        .matmul(&wm)?
        .reshape((b_sz, h_out * w_out, c_out))?
        .transpose(1, 2)?
        .reshape((b_sz, c_out, h_out, w_out))?;
    match b {
        Some(bt) => Ok(y.broadcast_add(&bt.reshape((1, c_out, 1, 1))?.to_dtype(DType::F32)?)?),
        None => Ok(y),
    }
}

pub(crate) fn merge_weight_norm(g: &Tensor, v: &Tensor) -> Result<Tensor> {
    let d0 = v.dims().first().copied().unwrap_or(0);
    let total = v.elem_count();
    if d0 == 0 || !total.is_multiple_of(d0) || g.elem_count() != d0 {
        return Err(Error::validation("merge_weight_norm g/v shape mismatch"));
    }
    let stride = total / d0;
    let vv = v.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
    let gg = g.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
    let mut out = Vec::with_capacity(total);
    for (r, grow) in gg.iter().take(d0).enumerate() {
        let row = &vv[r * stride..(r + 1) * stride];
        let norm: f32 = row.iter().map(|&x| x * x).sum::<f32>().sqrt();
        let s = grow / norm.max(1e-12);
        for &val in row {
            out.push(val * s);
        }
    }
    Ok(Tensor::from_vec(out, v.shape(), v.device())?)
}
