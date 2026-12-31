//! SAME unit math: DyT norm, differential self-attention, FF and weight-norm fold.

use candle_core::{DType, Device, Shape, Tensor};
use num_traits::ToPrimitive;

use crate::error::{Error, Result};
use crate::nn::math::linear;

use super::ditmath::{partial_neox_rope, value_mask_attention};
use super::geometry::SfxSameConfig;

#[derive(Clone, Debug)]
pub struct SfxSameNormWeights {
    pub alpha: Tensor,
    pub gamma: Tensor,
    pub beta: Tensor,
}

#[derive(Clone, Debug)]
pub struct SameQkvTensors {
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub q_diff: Option<Tensor>,
    pub k_diff: Option<Tensor>,
}

#[derive(Clone, Debug)]
pub struct SameFfWeights {
    pub in_proj: Tensor,
    pub in_bias: Tensor,
    pub out_proj: Tensor,
    pub out_bias: Tensor,
}

#[derive(Clone, Debug)]
pub struct SfxSameLayerWeights {
    pub pre_norm: SfxSameNormWeights,
    pub q_norm: SfxSameNormWeights,
    pub k_norm: SfxSameNormWeights,
    pub ff_norm: SfxSameNormWeights,
    pub to_qkv: Tensor,
    pub to_out: Tensor,
    pub ff: SameFfWeights,
}

pub fn dyt_norm(x: &Tensor, n: &SfxSameNormWeights) -> Result<Tensor> {
    let last = x.dims().last().copied().unwrap_or(0);
    if last == 0
        || n.alpha.elem_count() != 1
        || n.gamma.elem_count() != last
        || n.beta.elem_count() != last
    {
        return Err(Error::validation("dyt_norm parameter shapes invalid"));
    }
    let dev = x.device();
    let mut ashape = vec![1usize; x.rank()];
    ashape.shrink_to_fit();
    let a = n
        .alpha
        .to_dtype(DType::F32)?
        .to_device(dev)?
        .reshape(Shape::from(ashape))?;
    let g = n
        .gamma
        .to_dtype(DType::F32)?
        .to_device(dev)?
        .flatten_all()?;
    let b = n.beta.to_dtype(DType::F32)?.to_device(dev)?.flatten_all()?;
    Ok(x.to_dtype(DType::F32)?
        .broadcast_mul(&a)?
        .tanh()?
        .broadcast_mul(&g)?
        .broadcast_add(&b)?)
}

pub fn split_same_qkv(qkv: &Tensor, d: usize, differential: bool) -> Result<SameQkvTensors> {
    let mult: usize = if differential { 5 } else { 3 };
    let want = d
        .checked_mul(mult)
        .ok_or_else(|| Error::validation("qkv width overflow"))?;
    if d == 0 || qkv.dims().last().copied() != Some(want) {
        return Err(Error::validation(
            "qkv last dim mismatch with 5d/3d expectation",
        ));
    }
    let ax = qkv.rank().saturating_sub(1);
    let q = qkv.narrow(ax, 0, d)?;
    let k = qkv.narrow(ax, d, d)?;
    let v_off = d.checked_mul(2).ok_or_else(|| Error::validation("v off"))?;
    let v = qkv.narrow(ax, v_off, d)?;
    if differential {
        let qd_off = d
            .checked_mul(3)
            .ok_or_else(|| Error::validation("qd off"))?;
        let kd_off = d
            .checked_mul(4)
            .ok_or_else(|| Error::validation("kd off"))?;
        Ok(SameQkvTensors {
            q,
            k,
            v,
            q_diff: Some(qkv.narrow(ax, qd_off, d)?),
            k_diff: Some(qkv.narrow(ax, kd_off, d)?),
        })
    } else {
        Ok(SameQkvTensors {
            q,
            k,
            v,
            q_diff: None,
            k_diff: None,
        })
    }
}

pub fn same_rope_partial(x: &Tensor, cfg: &SfxSameConfig) -> Result<Tensor> {
    partial_neox_rope(x, cfg.rope_dims, 0, cfg.rope_theta)
}

fn same_attn_branch(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    lw: &SfxSameLayerWeights,
    cfg: &SfxSameConfig,
) -> Result<Tensor> {
    let b = q.dims()[0];
    let l = q.dims()[1];
    let hd = cfg.head_dim;
    let q4 = q.reshape((b, l, cfg.num_heads, hd))?;
    let k4 = k.reshape((b, l, cfg.num_heads, hd))?;
    let v4 = v.reshape((b, l, cfg.num_heads, hd))?;

    let qn = dyt_norm(&q4, &lw.q_norm)?.transpose(1, 2)?;
    let kn = dyt_norm(&k4, &lw.k_norm)?.transpose(1, 2)?;
    let vn = v4.transpose(1, 2)?;

    let qr = same_rope_partial(&qn, cfg)?;
    let kr = same_rope_partial(&kn, cfg)?;
    let hf = hd
        .to_f64()
        .ok_or_else(|| Error::validation("head_dim f64 conversion failed"))?;
    let att = value_mask_attention(&qr, &kr, &vn, None, 1.0 / hf.sqrt())?;
    let tr = att.transpose(1, 2)?.contiguous()?;
    Ok(tr.reshape((b, l, cfg.dim))?)
}

pub fn same_self_attention(
    input: &Tensor,
    lw: &SfxSameLayerWeights,
    cfg: &SfxSameConfig,
) -> Result<Tensor> {
    if input.rank() != 3 || input.dims()[2] != cfg.dim {
        return Err(Error::validation(
            "same_self_attention expects [B, L, dim] input",
        ));
    }
    let qkv = linear(input, &lw.to_qkv, None)?;
    let p = split_same_qkv(&qkv, cfg.dim, cfg.differential)?;
    let mut context = same_attn_branch(&p.q, &p.k, &p.v, lw, cfg)?;
    if cfg.differential {
        if let (Some(qd), Some(kd)) = (&p.q_diff, &p.k_diff) {
            let dctx = same_attn_branch(qd, kd, &p.v, lw, cfg)?;
            context = context.broadcast_sub(&dctx)?;
        }
    }
    linear(&context, &lw.to_out, None)
}

pub fn same_feed_forward(
    input: &Tensor,
    w: &SameFfWeights,
    inner: usize,
    sinusoidal: bool,
) -> Result<Tensor> {
    if inner == 0 {
        return Err(Error::validation(
            "same_feed_forward inner must be positive",
        ));
    }
    let proj = linear(input, &w.in_proj, Some(&w.in_bias))?;
    let ax = proj.rank().saturating_sub(1);
    let value = proj.narrow(ax, 0, inner)?;
    let gate = proj.narrow(ax, inner, inner)?;
    let gact = if sinusoidal {
        gate.to_dtype(DType::F32)?
            .affine(f64::from(std::f32::consts::PI), 0.0)?
            .sin()?
    } else {
        gate.silu()?
    };
    linear(&value.broadcast_mul(&gact)?, &w.out_proj, Some(&w.out_bias))
}

pub fn same_transformer_layer(
    input: &Tensor,
    lw: &SfxSameLayerWeights,
    cfg: &SfxSameConfig,
    sinusoidal: bool,
) -> Result<Tensor> {
    let attn_in = dyt_norm(input, &lw.pre_norm)?;
    let attn = same_self_attention(&attn_in, lw, cfg)?;
    let hidden = input.to_dtype(DType::F32)?.broadcast_add(&attn)?;
    let ff_in = dyt_norm(&hidden, &lw.ff_norm)?;
    let ff = same_feed_forward(&ff_in, &lw.ff, cfg.inner_dim, sinusoidal)?;
    Ok(hidden.broadcast_add(&ff)?)
}

pub fn merge_weight_norm(v: &Tensor, g: &Tensor) -> Result<Tensor> {
    if v.rank() < 2 {
        return Err(Error::validation(
            "merge_weight_norm expects rank >= 2 weight_v",
        ));
    }
    let out_c = v.dims()[0];
    if out_c == 0 || g.elem_count() != out_c {
        return Err(Error::validation("weight_g size must equal out_channels"));
    }
    let inner = v.dims()[1..]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| Error::validation("weight_v inner size overflow"))?;
    if inner == 0 {
        return Err(Error::validation(
            "weight_v inner dimension must be positive",
        ));
    }
    let vc = v
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .contiguous()?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let gc = g
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .contiguous()?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let mut out = Vec::with_capacity(vc.len());
    for (row_vals, &gv) in vc.chunks_exact(inner).zip(gc.iter()) {
        let mut sum = 0.0f64;
        for &x in row_vals {
            let xf = f64::from(x);
            sum += xf * xf;
        }
        if !sum.is_finite() || sum <= 0.0 {
            return Err(Error::validation("weight_norm row norm zero or non-finite"));
        }
        let scale = (f64::from(gv) / sum.sqrt())
            .to_f32()
            .ok_or_else(|| Error::validation("weight_norm scale f32 overflow"))?;
        for &x in row_vals {
            out.push(x * scale);
        }
    }
    Ok(Tensor::from_vec(
        out,
        Shape::from(v.dims().to_vec()),
        v.device(),
    )?)
}
