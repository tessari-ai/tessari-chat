//! Convolution subsampling and stacked FSMN residual blocks for S3Tokenizer.

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;

use crate::error::{Error, Result};

#[derive(Debug)]
pub(crate) struct BlockWeights {
    pub(crate) attn_ln_w: Tensor,
    pub(crate) attn_ln_b: Tensor,
    pub(crate) q_w: Tensor,
    pub(crate) q_b: Tensor,
    pub(crate) k_w: Tensor,
    pub(crate) v_w: Tensor,
    pub(crate) v_b: Tensor,
    pub(crate) out_w: Tensor,
    pub(crate) out_b: Tensor,
    pub(crate) fsmn_w: Tensor,
    pub(crate) mlp_ln_w: Tensor,
    pub(crate) mlp_ln_b: Tensor,
    pub(crate) mlp0_w: Tensor,
    pub(crate) mlp0_b: Tensor,
    pub(crate) mlp2_w: Tensor,
    pub(crate) mlp2_b: Tensor,
}

#[derive(Debug)]
pub(crate) struct EncoderWeights {
    pub(crate) conv1_w: Tensor,
    pub(crate) conv1_b: Tensor,
    pub(crate) conv2_w: Tensor,
    pub(crate) conv2_b: Tensor,
    pub(crate) mel_filters: Tensor,
    pub(crate) window: Tensor,
    pub(crate) blocks: Vec<BlockWeights>,
    pub(crate) quant_w: Tensor,
    pub(crate) quant_b: Tensor,
}

/// Computes 1D convolution output length `(in_len + 2*pad - kernel) / stride + 1` with floor division.
pub fn conv_out_len(in_len: usize, kernel: usize, stride: usize, pad: usize) -> Result<usize> {
    if stride == 0 {
        return Err(Error::validation("conv stride must be positive"));
    }
    let padded = in_len
        .checked_add(
            pad.checked_mul(2)
                .ok_or_else(|| Error::validation("pad*2 overflow"))?,
        )
        .ok_or_else(|| Error::validation("padded length overflow"))?;
    if padded < kernel {
        return Err(Error::validation("padded conv input shorter than kernel"));
    }
    let n = (padded - kernel) / stride;
    n.checked_add(1)
        .ok_or_else(|| Error::validation("conv output length overflow"))
}

/// Applies LayerNorm over the last dimension with biased variance and learned scale/shift.
pub fn layer_norm_rows(x: &Tensor, weight: &Tensor, bias: &Tensor, eps: f64) -> Result<Tensor> {
    if x.dims().is_empty() {
        return Err(Error::validation("layer norm input rank must be >= 1"));
    }
    let mean = x.mean_keepdim(candle_core::D::Minus1)?;
    let diff = x.broadcast_sub(&mean)?;
    let var = diff.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    let denom = var.affine(1.0, eps)?.sqrt()?;
    let norm = diff.broadcast_div(&denom)?;
    Ok(norm.broadcast_mul(weight)?.broadcast_add(bias)?)
}

/// Builds `[batch, max_len]` float non-pad mask (`1.0` for positions `< lengths[i]`, else `0.0`).
pub fn non_pad_mask(lengths: &[usize], max_len: usize, device: &Device) -> Result<Tensor> {
    if lengths.is_empty() {
        return Err(Error::validation("non_pad_mask requires non-empty lengths"));
    }
    let cap = lengths
        .len()
        .checked_mul(max_len)
        .ok_or_else(|| Error::validation("mask element count overflow"))?;
    let mut data = Vec::with_capacity(cap);
    for &l in lengths {
        for pos in 0..max_len {
            data.push(if pos < l { 1.0f32 } else { 0.0f32 });
        }
    }
    Ok(Tensor::from_vec(data, (lengths.len(), max_len), device)?)
}

/// Converts `1.0`/`0.0` non-pad mask into additive attention bias (`0.0` valid, `-1e10` padded).
pub fn mask_to_bias(mask_f32: &Tensor) -> Result<Tensor> {
    Ok(mask_f32.affine(1e10, -1e10)?)
}

pub(crate) fn linear_3d(x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
    let d = x.dims();
    if d.len() != 3 || w.dims().len() != 2 || w.dims()[1] != d[2] {
        return Err(Error::validation(
            "linear_3d expects x [B,T,Cin] and w [Cout,Cin]",
        ));
    }
    let (b_sz, t_sz, c_in) = (d[0], d[1], d[2]);
    let c_out = w.dims()[0];
    let rows = b_sz
        .checked_mul(t_sz)
        .ok_or_else(|| Error::validation("linear_3d batch*seq overflow"))?;
    let y = x.reshape((rows, c_in))?.matmul(&w.t()?)?;
    let yb = match b {
        Some(bias) => y.broadcast_add(bias)?,
        None => y,
    };
    Ok(yb.reshape((b_sz, t_sz, c_out))?)
}

pub(crate) fn conv1d_explicit(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    stride: usize,
    pad: usize,
) -> Result<Tensor> {
    if x.dims().len() != 3 || w.dims().len() != 3 || stride == 0 {
        return Err(Error::validation(
            "conv1d_explicit expects 3D input/weight and positive stride",
        ));
    }
    let b_sz = x.dims()[0];
    let c_in = x.dims()[1];
    let c_out = w.dims()[0];
    let y = if pad > 0 {
        let left = Tensor::zeros((b_sz, c_in, pad), DType::F32, x.device())?;
        let right = Tensor::zeros((b_sz, c_in, pad), DType::F32, x.device())?;
        let xp = Tensor::cat(&[left, x.clone(), right], 2)?;
        xp.conv1d(w, 0, stride, 1, 1)?
    } else {
        x.conv1d(w, 0, stride, 1, 1)?
    };
    match b {
        Some(bias) => {
            let br = bias.reshape((1, c_out, 1))?;
            Ok(y.broadcast_add(&br)?)
        }
        None => Ok(y),
    }
}

/// Runs convolution subsampling + 6 FSMN residual blocks on band-major mel rows (`[128][T]`).
/// Returns flattened time-major hidden vectors (`t_seq * 1280`), sequence width `t_seq` and valid length `code_len`.
pub(crate) fn encode_mel_forward(
    w: &EncoderWeights,
    mel_band_major: &[Vec<f32>],
    mel_len: usize,
) -> Result<(Vec<f32>, usize, usize)> {
    if mel_band_major.len() != 128
        || mel_len == 0
        || mel_band_major.iter().any(|r| r.len() < mel_len)
    {
        return Err(Error::validation(
            "encode_mel_forward expects 128 rows with length >= mel_len > 0",
        ));
    }
    let dev = w.conv1_w.device();
    let mut flat = Vec::with_capacity(128 * mel_len);
    for row in mel_band_major {
        flat.extend_from_slice(&row[..mel_len]);
    }
    let x = Tensor::from_vec(flat, (1, 128, mel_len), dev)?;

    let m0 = non_pad_mask(&[mel_len], mel_len, dev)?.unsqueeze(1)?;
    let x1 =
        conv1d_explicit(&x.broadcast_mul(&m0)?, &w.conv1_w, Some(&w.conv1_b), 2, 1)?.gelu_erf()?;
    let x_len1 = conv_out_len(mel_len, 3, 2, 1)?;
    let x_slen1 = x1.dims()[2];
    let m1 = non_pad_mask(&[x_len1], x_slen1, dev)?.unsqueeze(1)?;
    let x2 =
        conv1d_explicit(&x1.broadcast_mul(&m1)?, &w.conv2_w, Some(&w.conv2_b), 2, 1)?.gelu_erf()?;
    let x_len2 = conv_out_len(x_len1, 3, 2, 1)?;
    let x_slen2 = x2.dims()[2];

    let mut h = x2.permute((0, 2, 1))?;
    let mask_3d = non_pad_mask(&[x_len2], x_slen2, dev)?.unsqueeze(1)?;
    let mask_pad = mask_3d.transpose(1, 2)?;
    let mask_bias = mask_to_bias(&mask_3d)?.unsqueeze(1)?;

    // RoPE angle tables: 32 frequencies duplicated to 64 dims (`[f0..f31, f0..f31]`) on each row.
    let mut cos_flat = Vec::with_capacity(x_slen2 * 64);
    let mut sin_flat = Vec::with_capacity(x_slen2 * 64);
    for t in 0..x_slen2 {
        let tf = t.to_f64().unwrap_or(0.0);
        let mut cs = Vec::with_capacity(32);
        let mut ss = Vec::with_capacity(32);
        for j in 0..32 {
            let e = (2 * j).to_f64().unwrap_or(0.0) / 64.0;
            let inv_freq = 10_000.0f64.powf(-e);
            let angle = tf * inv_freq;
            cs.push(angle.cos().to_f32().unwrap_or(0.0));
            ss.push(angle.sin().to_f32().unwrap_or(0.0));
        }
        cos_flat.extend_from_slice(&cs);
        cos_flat.extend_from_slice(&cs);
        sin_flat.extend_from_slice(&ss);
        sin_flat.extend_from_slice(&ss);
    }
    let cos_b = Tensor::from_vec(cos_flat, (1, x_slen2, 1, 64), dev)?;
    let sin_b = Tensor::from_vec(sin_flat, (1, x_slen2, 1, 64), dev)?;

    let ctx = super::attn::AttnBlockCtx {
        mask_bias: &mask_bias,
        mask_pad: &mask_pad,
        cos_b: &cos_b,
        sin_b: &sin_b,
    };
    for bw in &w.blocks {
        h = super::attn::block_forward(&h, bw, ctx, 20, 64)?;
    }
    let out_elems = x_slen2
        .checked_mul(1280)
        .ok_or_else(|| Error::validation("encoder output length overflow"))?;
    let flat_h = h.reshape(out_elems)?.to_vec1::<f32>()?;
    Ok((flat_h, x_slen2, x_len2))
}
