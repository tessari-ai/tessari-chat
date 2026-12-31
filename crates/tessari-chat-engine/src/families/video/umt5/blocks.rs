//! Pure `candle_core` T5 block math (layer norm, relative bias, attention, gated FFN).

use candle_core::{DType, Device, Tensor, D};
use num_traits::ToPrimitive;

use crate::error::{Error, Result};

#[cfg(test)]
use super::weights::linear_2d;

#[cfg(test)]
pub(crate) struct AttnWeights {
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub o: Tensor,
    pub ln_weight: Tensor,
}

#[cfg(test)]
pub(crate) struct FfnWeights {
    pub wi_0: Tensor,
    pub wi_1: Tensor,
    pub wo: Tensor,
    pub ln_weight: Tensor,
}

pub(crate) fn t5_layer_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?;
    let ms = xf.sqr()?.mean_keepdim(D::Minus1)?;
    let inv = ms.affine(1.0, eps)?.sqrt()?.recip()?;
    let y = xf.broadcast_mul(&inv)?;
    Ok(y.broadcast_mul(&weight.to_dtype(DType::F32)?)?)
}

pub(crate) fn relative_position_bucket(rel: i64, num_buckets: usize, max_distance: i64) -> usize {
    if num_buckets < 2 || max_distance <= 1 {
        return 0;
    }
    let half = num_buckets / 2;
    let ret = if rel > 0 { half } else { 0 };
    let rp = rel.unsigned_abs();
    let max_exact = half / 2;
    let max_exact_u = u64::try_from(max_exact).unwrap_or(8);
    if rp < max_exact_u {
        return ret + usize::try_from(rp).unwrap_or(0);
    }
    let rp_f = rp.to_f64().unwrap_or(0.0);
    let me_f = max_exact_u.to_f64().unwrap_or(1.0);
    let md_f = max_distance.to_f64().unwrap_or(128.0);
    let span_f = half.saturating_sub(max_exact).to_f64().unwrap_or(8.0);
    let off_f = ((rp_f / me_f).ln() / (md_f / me_f).ln() * span_f)
        .trunc()
        .max(0.0);
    let off = off_f.to_usize().unwrap_or(max_exact);
    let b = max_exact.saturating_add(off).min(half.saturating_sub(1));
    ret.saturating_add(b)
}

pub(crate) fn relative_bias_from_table(
    rel_table: &Tensor,
    seq_len: usize,
    num_heads: usize,
    buckets: usize,
    max_distance: i64,
    device: &Device,
) -> Result<Tensor> {
    let rt = rel_table.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
    let table: Vec<Vec<f32>> = rt.to_vec2()?;
    if table.len() != buckets || num_heads == 0 || table.iter().any(|r| r.len() != num_heads) {
        return Err(Error::validation("relative bias table shape mismatch"));
    }
    let l2 = seq_len
        .checked_mul(seq_len)
        .ok_or_else(|| Error::validation("relative bias seq_len^2 overflow"))?;
    let total = num_heads
        .checked_mul(l2)
        .ok_or_else(|| Error::validation("relative bias buffer size overflow"))?;
    let mut b_grid = vec![0usize; l2];
    for q in 0..seq_len {
        for k in 0..seq_len {
            let rel = i64::try_from(k).unwrap_or(0) - i64::try_from(q).unwrap_or(0);
            let b =
                relative_position_bucket(rel, buckets, max_distance).min(buckets.saturating_sub(1));
            b_grid[q * seq_len + k] = b;
        }
    }
    let mut cols: Vec<Vec<f32>> = vec![Vec::with_capacity(l2); num_heads];
    for &b in &b_grid {
        for (col, &val) in cols.iter_mut().zip(table[b].iter()) {
            col.push(val);
        }
    }
    let mut v = Vec::with_capacity(total);
    for col in cols {
        v.extend_from_slice(&col);
    }
    Ok(
        Tensor::from_vec(v, (1usize, num_heads, seq_len, seq_len), &Device::Cpu)?
            .to_device(device)?,
    )
}

pub(crate) fn gelu_tanh(x: &Tensor) -> Result<Tensor> {
    Ok(x.gelu()?)
}

pub(crate) fn gelu_tanh_mul(wi0: &Tensor, wi1: &Tensor) -> Result<Tensor> {
    Ok(gelu_tanh(wi0)?.broadcast_mul(wi1)?)
}

pub(crate) fn attention_mask_additive(attention_mask: &[u32], device: &Device) -> Result<Tensor> {
    if attention_mask.is_empty() {
        return Err(Error::validation("attention_mask must be non-empty"));
    }
    let v: Vec<f32> = attention_mask
        .iter()
        .map(|&m| if m == 0 { -f32::MAX } else { 0.0f32 })
        .collect();
    let l = attention_mask.len();
    Ok(Tensor::from_vec(v, (1usize, 1usize, 1usize, l), device)?)
}

pub(crate) fn attention_from_qkv(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask_add: &Tensor,
    rel_bias: &Tensor,
    num_heads: usize,
    d_kv: usize,
) -> Result<Tensor> {
    if q.rank() != 3 || k.dims() != q.dims() || v.dims() != q.dims() {
        return Err(Error::validation(
            "umt5 q/k/v projections must be rank 3 with equal dims",
        ));
    }
    let (b, l, inner) = (q.dims()[0], q.dims()[1], q.dims()[2]);
    let want_inner = num_heads
        .checked_mul(d_kv)
        .ok_or_else(|| Error::validation("umt5 inner dim overflow"))?;
    if want_inner != inner || num_heads == 0 || d_kv == 0 {
        return Err(Error::validation(format!(
            "umt5 q inner {inner} != heads {num_heads} * d_kv {d_kv}"
        )));
    }
    let qh = q
        .reshape((b, l, num_heads, d_kv))?
        .transpose(1, 2)?
        .contiguous()?;
    let kh = k
        .reshape((b, l, num_heads, d_kv))?
        .transpose(1, 2)?
        .contiguous()?;
    let vh = v
        .reshape((b, l, num_heads, d_kv))?
        .transpose(1, 2)?
        .contiguous()?;
    // Reference T5 scales keys by sqrt(inner_dim / num_heads) and multiplies scores by head_dim^-0.5 -> net scale 1.
    let scores = qh.matmul(&kh.transpose(2, 3)?)?;
    let s1 = scores.broadcast_add(rel_bias)?.broadcast_add(mask_add)?;
    let mx = s1.max_keepdim(3usize)?;
    let e = s1.broadcast_sub(&mx)?.exp()?;
    drop(s1);
    drop(mx);
    let probs = e.broadcast_div(&e.sum_keepdim(3usize)?)?;
    let out = probs.matmul(&vh)?;
    Ok(out
        .transpose(1, 2)?
        .contiguous()?
        .reshape((b, l, want_inner))?)
}

#[cfg(test)]
pub(crate) fn block_forward(
    x: &Tensor,
    aw: &AttnWeights,
    fw: &FfnWeights,
    mask_add: &Tensor,
    rel_bias: &Tensor,
    dims: (usize, usize),
    eps: f64,
) -> Result<Tensor> {
    let (num_heads, d_kv) = dims;
    let h1 = t5_layer_norm(x, &aw.ln_weight, eps)?;
    let q = linear_2d(&h1, &aw.q)?;
    let k = linear_2d(&h1, &aw.k)?;
    let v = linear_2d(&h1, &aw.v)?;
    let attn_pre = attention_from_qkv(&q, &k, &v, mask_add, rel_bias, num_heads, d_kv)?;
    let attn_out = linear_2d(&attn_pre, &aw.o)?;
    let x1 = x.broadcast_add(&attn_out)?;

    let h2 = t5_layer_norm(&x1, &fw.ln_weight, eps)?;
    let w0 = linear_2d(&h2, &fw.wi_0)?;
    let w1 = linear_2d(&h2, &fw.wi_1)?;
    let mult = gelu_tanh_mul(&w0, &w1)?;
    let ff = linear_2d(&mult, &fw.wo)?;
    Ok(x1.broadcast_add(&ff)?)
}
