//! Single-frame VAE residual, attention, mid and `AvgDown3D`/`DupUp3D` tensor primitives.

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;

use super::norm::{conv2d_4d_bias, conv2d_5d, rms_norm};
use super::weights::VaeWeights;
use crate::error::{Error, Result};

pub(crate) fn cmul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| Error::validation("tensor dimension multiplication overflow"))
}

pub(crate) fn dims5_checked(
    x: &Tensor,
    label: &str,
) -> Result<(usize, usize, usize, usize, usize)> {
    let d = x.dims();
    if d.len() != 5 {
        return Err(Error::validation(format!("{label} expects 5D input")));
    }
    Ok((d[0], d[1], d[2], d[3], d[4]))
}

fn validate_positive_factor(f: usize, name: &str) -> Result<()> {
    if f == 0 {
        return Err(Error::validation(format!("{name} must be positive")));
    }
    Ok(())
}

/// Reference `QwenImage21ResidualBlock` at `<prefix>.residual.*` and optional `<prefix>.shortcut.*`.
pub(crate) fn residual_block(weights: &VaeWeights, prefix: &str, x: &Tensor) -> Result<Tensor> {
    let sc_w = format!("{prefix}.shortcut.weight");
    let sc_b = format!("{prefix}.shortcut.bias");
    let h = if weights.contains(&sc_w) {
        conv2d_5d(x, weights.get(&sc_w)?, Some(weights.get(&sc_b)?), 0, 1)?
    } else {
        x.clone()
    };
    let n1 = rms_norm(x, weights.get(&format!("{prefix}.residual.0.gamma"))?)?;
    let c1 = conv2d_5d(
        &n1.silu()?,
        weights.get(&format!("{prefix}.residual.2.weight"))?,
        Some(weights.get(&format!("{prefix}.residual.2.bias"))?),
        1,
        1,
    )?;
    let n2 = rms_norm(&c1, weights.get(&format!("{prefix}.residual.3.gamma"))?)?;
    let c2 = conv2d_5d(
        &n2.silu()?,
        weights.get(&format!("{prefix}.residual.6.weight"))?,
        Some(weights.get(&format!("{prefix}.residual.6.bias"))?),
        1,
        1,
    )?;
    Ok(c2.broadcast_add(&h)?)
}

/// Reference single-head `QwenImage21AttentionBlock` (returns `proj_out + identity` once, 5D in/out).
pub(crate) fn attention_block(weights: &VaeWeights, prefix: &str, x5: &Tensor) -> Result<Tensor> {
    let (b, c, t, height, width) = dims5_checked(x5, "attention_block")?;
    if t != 1 {
        return Err(Error::validation("attention_block expects T = 1"));
    }
    let x4 = x5.squeeze(2usize)?;
    let normed = rms_norm(&x4, weights.get(&format!("{prefix}.norm.gamma"))?)?;
    let qkv = conv2d_4d_bias(
        &normed,
        weights.get(&format!("{prefix}.to_qkv.weight"))?,
        Some(weights.get(&format!("{prefix}.to_qkv.bias"))?),
        0,
        1,
    )?;
    let hw = cmul(height, width)?;
    let three_c = cmul(c, 3)?;
    let qkv_p = qkv
        .reshape((b, 1usize, three_c, hw))?
        .permute(&[0usize, 1, 3, 2][..])?
        .contiguous()?;
    let q = qkv_p.narrow(3usize, 0, c)?.contiguous()?;
    let k = qkv_p.narrow(3usize, c, c)?.contiguous()?;
    let v = qkv_p.narrow(3usize, cmul(c, 2)?, c)?.contiguous()?;
    let kt = k.transpose(2usize, 3usize)?.contiguous()?;
    let c_f = c
        .to_f64()
        .ok_or_else(|| Error::validation("channels f64"))?;
    let scores = q.matmul(&kt)?.affine(c_f.powf(-0.5), 0.0)?;
    let mx = scores.max_keepdim(3usize)?;
    let e = scores.broadcast_sub(&mx)?.exp()?;
    let probs = e.broadcast_div(&e.sum_keepdim(3usize)?)?;
    let attn = probs.matmul(&v)?;
    let o4 = attn
        .squeeze(1usize)?
        .transpose(1usize, 2usize)?
        .contiguous()?
        .reshape((b, c, height, width))?;
    let proj = conv2d_4d_bias(
        &o4,
        weights.get(&format!("{prefix}.proj.weight"))?,
        Some(weights.get(&format!("{prefix}.proj.bias"))?),
        0,
        1,
    )?;
    Ok(proj.unsqueeze(2usize)?.broadcast_add(x5)?)
}

/// Reference `QwenImage21MidBlock` (`res0 -> attn (incl. residual) -> res2` at `<prefix>.0,1,2`).
pub(crate) fn mid_block(weights: &VaeWeights, prefix: &str, x: &Tensor) -> Result<Tensor> {
    let x1 = residual_block(weights, &format!("{prefix}.0"), x)?;
    let x2 = attention_block(weights, &format!("{prefix}.1"), &x1)?;
    residual_block(weights, &format!("{prefix}.2"), &x2)
}

/// Parameter-free `AvgDown3D` on 5D input with temporal front zero-pad `pad_t` included in mean.
pub(crate) fn avg_down3d(
    x5: &Tensor,
    out_channels: usize,
    factor_t: usize,
    factor_s: usize,
) -> Result<Tensor> {
    validate_positive_factor(factor_t, "factor_t")?;
    validate_positive_factor(factor_s, "factor_s")?;
    validate_positive_factor(out_channels, "out_channels")?;
    let (b, c_in, t, h, width) = dims5_checked(x5, "avg_down3d")?;
    let pad_t = (factor_t - t % factor_t) % factor_t;
    let xp = if pad_t > 0 {
        let zs = [b, c_in, pad_t, h, width];
        let z = Tensor::zeros(zs.as_slice(), DType::F32, x5.device())?;
        Tensor::cat(&[&z, x5], 2usize)?
    } else {
        x5.clone()
    };
    let tp = t
        .checked_add(pad_t)
        .ok_or_else(|| Error::validation("avg_down3d padded T overflow"))?;
    if tp % factor_t != 0 || h % factor_s != 0 || width % factor_s != 0 {
        return Err(Error::validation(
            "avg_down3d non-divisible spatial/padded dims",
        ));
    }
    let factor_all = cmul(factor_t, cmul(factor_s, factor_s)?)?;
    let packed_c = cmul(c_in, factor_all)?;
    if packed_c % out_channels != 0 {
        return Err(Error::validation("avg_down3d group_size non-integer"));
    }
    let gs = packed_c / out_channels;
    let t_out = tp / factor_t;
    let h_out = h / factor_s;
    let w_out = width / factor_s;
    let d8 = [b, c_in, t_out, factor_t, h_out, factor_s, w_out, factor_s];
    let resh = xp
        .contiguous()?
        .reshape(d8.as_slice())?
        .permute(&[0usize, 1, 3, 5, 7, 2, 4, 6][..])?
        .contiguous()?;
    let d5f = [b, packed_c, t_out, h_out, w_out];
    let d6 = [b, out_channels, gs, t_out, h_out, w_out];
    let inv_gs = 1.0 / gs.to_f64().ok_or_else(|| Error::validation("gs f64"))?;
    let y5 = resh
        .reshape(d5f.as_slice())?
        .reshape(d6.as_slice())?
        .sum(2usize)?
        .affine(inv_gs, 0.0)?;
    Ok(y5.to_dtype(x5.dtype())?)
}

/// Parameter-free `DupUp3D` on 5D input (`first_chunk` keeps `x[:, :, factor_t - 1:, :, :]`).
pub(crate) fn dup_up3d(
    x5: &Tensor,
    out_channels: usize,
    factor_t: usize,
    factor_s: usize,
    first_chunk: bool,
) -> Result<Tensor> {
    validate_positive_factor(factor_t, "factor_t")?;
    validate_positive_factor(factor_s, "factor_s")?;
    validate_positive_factor(out_channels, "out_channels")?;
    let (b, c_in, t, h, width) = dims5_checked(x5, "dup_up3d")?;
    let factor_all = cmul(factor_t, cmul(factor_s, factor_s)?)?;
    let out_prod = cmul(out_channels, factor_all)?;
    if out_prod % c_in != 0 {
        return Err(Error::validation("dup_up3d repeats non-integer"));
    }
    let repeats = out_prod / c_in;
    let mut indices = Vec::with_capacity(out_prod);
    for ch in 0..c_in {
        let ch_u32 = u32::try_from(ch).map_err(|_| Error::validation("channel u32 overflow"))?;
        for _ in 0..repeats {
            indices.push(ch_u32);
        }
    }
    let idx_t = Tensor::from_vec(indices, out_prod, &Device::Cpu)?.to_device(x5.device())?;
    let rep = x5.index_select(&idx_t, 1usize)?;
    let d8 = [b, out_channels, factor_t, factor_s, factor_s, t, h, width];
    let perm = rep
        .contiguous()?
        .reshape(d8.as_slice())?
        .permute(&[0usize, 1, 5, 2, 6, 3, 7, 4][..])?
        .contiguous()?;
    let t_new = cmul(t, factor_t)?;
    let h_new = cmul(h, factor_s)?;
    let w_new = cmul(width, factor_s)?;
    let d5 = [b, out_channels, t_new, h_new, w_new];
    let y = perm.reshape(d5.as_slice())?;
    let out = if first_chunk {
        let start = factor_t - 1;
        let keep = t_new
            .checked_sub(start)
            .ok_or_else(|| Error::validation("dup_up3d first_chunk slice out of range"))?;
        y.narrow(2usize, start, keep)?
    } else {
        y
    };
    Ok(out.to_dtype(x5.dtype())?)
}
