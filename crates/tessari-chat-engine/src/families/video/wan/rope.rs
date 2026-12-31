//! 1D sinusoidal time embedding and 3D axial rotary position embeddings.

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;

use crate::error::{Error, Result};

fn to_f32(v: f64) -> Result<f32> {
    v.to_f32()
        .ok_or_else(|| Error::validation("f64 to f32 conversion failed"))
}

fn to_f64(n: usize) -> Result<f64> {
    n.to_f64()
        .ok_or_else(|| Error::validation("usize to f64 conversion failed"))
}

pub(crate) fn sinusoidal_embedding_1d(dim: usize, positions: &Tensor) -> Result<Tensor> {
    if dim == 0 || !dim.is_multiple_of(2) {
        return Err(Error::validation(
            "sinusoidal_embedding_1d dim must be positive even",
        ));
    }
    let dev = positions.device().clone();
    let pos = positions
        .flatten_all()?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .to_vec1::<f32>()?;
    let n = pos.len();
    let half = dim / 2;
    let half_f = to_f64(half)?;
    let mut out = vec![
        0.0f32;
        n.checked_mul(dim)
            .ok_or_else(|| Error::validation("sinusoid size overflow"))?
    ];
    for (i, &p) in pos.iter().enumerate() {
        let pf = f64::from(p);
        for j in 0..half {
            let omega = 10_000f64.powf(-to_f64(j)? / half_f);
            let ang = pf * omega;
            out[i * dim + j] = to_f32(ang.cos())?;
            out[i * dim + half + j] = to_f32(ang.sin())?;
        }
    }
    Ok(Tensor::from_vec(out, (n, dim), &Device::Cpu)?.to_device(&dev)?)
}

fn axis_split(head_dim: usize) -> Result<[usize; 3]> {
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(Error::validation("head_dim must be positive and even"));
    }
    let sixth = head_dim / 6;
    let ax = [head_dim - 4 * sixth, 2 * sixth, 2 * sixth];
    if ax.iter().sum::<usize>() != head_dim {
        return Err(Error::validation(
            "RoPE axis dimensions do not sum to head_dim",
        ));
    }
    Ok(ax)
}

/// Computes `(cos, sin)` of shape `[1, L, 1, head_dim/2]` for `(t, h, w)` token grid.
pub(crate) fn rope_cos_sin(
    grid: (usize, usize, usize),
    head_dim: usize,
    theta: f64,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let ax = axis_split(head_dim)?;
    let (tl, hl, wl) = grid;
    if tl == 0 || hl == 0 || wl == 0 || !theta.is_finite() || theta <= 0.0 {
        return Err(Error::validation("invalid grid dims or RoPE theta"));
    }
    let hw = hl
        .checked_mul(wl)
        .ok_or_else(|| Error::validation("h*w overflow"))?;
    let l = tl
        .checked_mul(hw)
        .ok_or_else(|| Error::validation("grid L overflow"))?;
    let d_half = head_dim / 2;

    let mut seg_specs: Vec<(usize, usize, f64)> = Vec::with_capacity(3);
    for (a, &seg_dim) in ax.iter().enumerate() {
        let seg_half = seg_dim / 2;
        let base_om = to_f64(seg_dim)?;
        for j in 0..seg_half {
            let scale = (to_f64(j)? * 2.0) / base_om;
            let omega = 1.0f64 / theta.powf(scale);
            seg_specs.push((a, j, omega));
        }
    }
    if seg_specs.len() != d_half {
        return Err(Error::validation(
            "segment half dims do not sum to head_dim/2",
        ));
    }

    let mut cos_flat = vec![0.0f32; l * d_half];
    let mut sin_flat = vec![0.0f32; l * d_half];
    for idx in 0..l {
        let t = idx / hw;
        let rem = idx % hw;
        let h = rem / wl;
        let w = rem % wl;
        let pos = [to_f64(t)?, to_f64(h)?, to_f64(w)?];
        let row = idx * d_half;
        for (k, &(axis, _j, omega)) in seg_specs.iter().enumerate() {
            let ang = pos[axis] * omega;
            cos_flat[row + k] = to_f32(ang.cos())?;
            sin_flat[row + k] = to_f32(ang.sin())?;
        }
    }
    let cos =
        Tensor::from_vec(cos_flat, (1usize, l, 1usize, d_half), &Device::Cpu)?.to_device(device)?;
    let sin =
        Tensor::from_vec(sin_flat, (1usize, l, 1usize, d_half), &Device::Cpu)?.to_device(device)?;
    Ok((cos, sin))
}

/// Applies adjacent-pair rotation `[c*x0 - s*x1, s*x0 + c*x1]` on `x` `[B, L, H, D]`.
pub(crate) fn apply_wan_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let d = x.dims();
    if d.len() != 4 || d[3] == 0 || !d[3].is_multiple_of(2) {
        return Err(Error::validation(
            "apply_wan_rope expects [B, L, H, D] with even D",
        ));
    }
    let cd = cos.dims();
    if cos.rank() != 4 || sin.dims() != cd || cd[1] != d[1] || cd[3] != d[3] / 2 {
        return Err(Error::validation(format!(
            "apply_wan_rope cos/sin dims {:?} {:?} incompatible with x {:?}",
            cd,
            sin.dims(),
            d
        )));
    }
    let (b, l, h, hd) = (d[0], d[1], d[2], d[3]);
    let d_half = hd / 2;
    let xf = x.to_dtype(DType::F32)?.reshape((b, l, h, d_half, 2))?;
    let xe = xf.narrow(4, 0, 1)?.squeeze(4)?.contiguous()?;
    let xo = xf.narrow(4, 1, 1)?.squeeze(4)?.contiguous()?;
    let cf = cos.to_device(x.device())?.to_dtype(DType::F32)?;
    let sf = sin.to_device(x.device())?.to_dtype(DType::F32)?;

    let re = xe
        .broadcast_mul(&cf)?
        .broadcast_sub(&xo.broadcast_mul(&sf)?)?;
    let ro = xe
        .broadcast_mul(&sf)?
        .broadcast_add(&xo.broadcast_mul(&cf)?)?;
    Ok(Tensor::stack(&[&re, &ro], 4)?
        .reshape((b, l, h, hd))?
        .to_dtype(x.dtype())?)
}

#[cfg(test)]
pub(crate) fn rope_freqs_matrix_fixture(
    grid: (usize, usize, usize),
    head_dim: usize,
    theta: f64,
    device: &Device,
) -> Result<Tensor> {
    let (cos, sin) = rope_cos_sin(grid, head_dim, theta, device)?;
    let cd = cos.dims();
    let l = cd[1];
    let d_half = cd[3];
    let cv = cos.flatten_all()?.to_vec1::<f32>()?;
    let sv = sin.flatten_all()?.to_vec1::<f32>()?;
    let mut out = Vec::with_capacity(l * d_half * 4);
    for i in 0..l * d_half {
        let (c, s) = (cv[i], sv[i]);
        out.push(c);
        out.push(-s);
        out.push(s);
        out.push(c);
    }
    Ok(Tensor::from_vec(
        out,
        (1usize, l, 1usize, d_half, 2usize, 2usize),
        device,
    )?)
}
