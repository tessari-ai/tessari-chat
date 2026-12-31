//! Shared tensor normalization, activation and linear algebra helpers for audio generators.

use candle_core::{DType, Tensor};

use crate::error::{Error, Result};

pub(crate) use super::convops::{
    conv1d_op, conv2d_op, conv_transpose1d_op, merge_weight_norm, pad1d_zeros,
};

pub(crate) fn linear(x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
    let d = x.dims();
    if (d.len() != 2 && d.len() != 3) || w.dims().len() != 2 || w.dims()[1] != d[d.len() - 1] {
        return Err(Error::validation(
            "linear expects x [B,C] or [B,T,C] and w [out,in]",
        ));
    }
    let c_in = *d.last().unwrap_or(&0);
    let c_out = w.dims()[0];
    let rows = x.elem_count() / c_in.max(1);
    let xf = x.to_dtype(DType::F32)?;
    let y = xf
        .reshape((rows, c_in))?
        .matmul(&w.to_dtype(DType::F32)?.t()?)?
        .to_dtype(DType::F32)?;
    let yb = match b {
        Some(bias) => y.broadcast_add(&bias.to_dtype(DType::F32)?)?,
        None => y,
    };
    if d.len() == 2 {
        Ok(yb.reshape((d[0], c_out))?)
    } else {
        Ok(yb.reshape((d[0], d[1], c_out))?)
    }
}

pub(crate) fn layer_norm(x: &Tensor, w: &Tensor, b: &Tensor, eps: f64) -> Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?;
    let mean = xf.mean_keepdim(candle_core::D::Minus1)?;
    let diff = xf.broadcast_sub(&mean)?;
    let var = diff.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    let inv_std = var.affine(1.0, eps)?.sqrt()?.recip()?;
    Ok(diff
        .broadcast_mul(&inv_std)?
        .broadcast_mul(&w.to_dtype(DType::F32)?)?
        .broadcast_add(&b.to_dtype(DType::F32)?)?)
}

pub(crate) fn batch_norm_1d(
    x: &Tensor,
    w: Option<&Tensor>,
    b: Option<&Tensor>,
    mean: &Tensor,
    var: &Tensor,
    eps: f64,
) -> Result<Tensor> {
    let c = x.dims().get(1).copied().unwrap_or(0);
    let m = mean.reshape((1, c, 1))?.to_dtype(DType::F32)?;
    let v = var.reshape((1, c, 1))?.to_dtype(DType::F32)?;
    let inv_std = v.affine(1.0, eps)?.sqrt()?.recip()?;
    let mut out = x
        .to_dtype(DType::F32)?
        .broadcast_sub(&m)?
        .broadcast_mul(&inv_std)?;
    if let Some(wt) = w {
        out = out.broadcast_mul(&wt.reshape((1, c, 1))?.to_dtype(DType::F32)?)?;
    }
    if let Some(bt) = b {
        out = out.broadcast_add(&bt.reshape((1, c, 1))?.to_dtype(DType::F32)?)?;
    }
    Ok(out)
}

pub(crate) fn batch_norm_2d(
    x: &Tensor,
    w: &Tensor,
    b: &Tensor,
    mean: &Tensor,
    var: &Tensor,
    eps: f64,
) -> Result<Tensor> {
    let c = x.dims().get(1).copied().unwrap_or(0);
    let m = mean.reshape((1, c, 1, 1))?.to_dtype(DType::F32)?;
    let v = var.reshape((1, c, 1, 1))?.to_dtype(DType::F32)?;
    let scale = v.affine(1.0, eps)?.sqrt()?.recip()?;
    let scale = scale.broadcast_mul(&w.reshape((1, c, 1, 1))?.to_dtype(DType::F32)?)?;
    let shift = b
        .reshape((1, c, 1, 1))?
        .to_dtype(DType::F32)?
        .broadcast_sub(&m.broadcast_mul(&scale)?)?;
    Ok(x.to_dtype(DType::F32)?
        .broadcast_mul(&scale)?
        .broadcast_add(&shift)?)
}

pub(crate) fn tanh_s(x: &Tensor) -> Result<Tensor> {
    Ok(x.to_dtype(DType::F32)?.tanh()?)
}

pub(crate) fn softplus(x: &Tensor) -> Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?;
    let ln_term = xf.abs()?.neg()?.exp()?.affine(1.0, 1.0)?.log()?;
    Ok(xf.relu()?.broadcast_add(&ln_term)?)
}

pub(crate) fn mish(x: &Tensor) -> Result<Tensor> {
    let sp = softplus(x)?;
    Ok(x.to_dtype(DType::F32)?.broadcast_mul(&tanh_s(&sp)?)?)
}

pub(crate) fn sigmoid_s(x: &Tensor) -> Result<Tensor> {
    Ok(x.to_dtype(DType::F32)?
        .neg()?
        .clamp(-60.0, 60.0)?
        .exp()?
        .affine(1.0, 1.0)?
        .recip()?)
}

pub(crate) fn leaky_relu_s(x: &Tensor, slope: f32) -> Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?;
    let pos = xf.relu()?;
    let neg = xf.neg()?.relu()?.affine(f64::from(slope), 0.0)?;
    Ok(pos.broadcast_sub(&neg)?)
}

pub(crate) fn elu_s(x: &Tensor) -> Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?;
    let pos = xf.relu()?;
    let neg_term = xf.neg()?.relu()?.neg()?.exp()?.affine(1.0, -1.0)?;
    Ok(pos.broadcast_add(&neg_term)?)
}

pub(crate) fn snake_act(x: &Tensor, alpha: &Tensor) -> Result<Tensor> {
    let c = x.dims().get(1).copied().unwrap_or(0);
    if alpha.elem_count() != c || c == 0 {
        return Err(Error::validation(
            "snake alpha element count must equal channel dim",
        ));
    }
    let a = alpha.reshape((1, c, 1))?.to_dtype(DType::F32)?;
    let denom = a.affine(1.0, 1e-9)?.recip()?;
    let s2 = x.to_dtype(DType::F32)?.broadcast_mul(&a)?.sin()?.sqr()?;
    Ok(x.to_dtype(DType::F32)?
        .broadcast_add(&s2.broadcast_mul(&denom)?)?)
}

pub(crate) fn l2_normalize_rows(x: &Tensor, dim: usize) -> Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?;
    let norm = xf
        .sqr()?
        .sum_keepdim(dim)?
        .sqrt()?
        .clamp(1e-12f32, 1e30f32)?;
    Ok(xf.broadcast_div(&norm)?)
}

pub(crate) fn softmax_last(x: &Tensor) -> Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?;
    let m = xf.max_keepdim(candle_core::D::Minus1)?;
    let e = xf.broadcast_sub(&m)?.exp()?;
    Ok(e.broadcast_div(&e.sum_keepdim(candle_core::D::Minus1)?)?)
}

#[derive(Debug)]
pub(crate) struct LinW {
    pub w: Tensor,
    pub b: Option<Tensor>,
}

impl LinW {
    pub(crate) fn apply(&self, x: &Tensor) -> Result<Tensor> {
        linear(x, &self.w, self.b.as_ref())
    }
}

#[derive(Debug)]
pub(crate) struct ConvW {
    pub w: Tensor,
    pub b: Option<Tensor>,
}

impl ConvW {
    pub(crate) fn conv1d(
        &self,
        x: &Tensor,
        stride: usize,
        pad: usize,
        dil: usize,
    ) -> Result<Tensor> {
        conv1d_op(x, &self.w, self.b.as_ref(), stride, pad, dil)
    }
}

#[derive(Debug)]
pub(crate) struct LnW {
    pub w: Tensor,
    pub b: Tensor,
    pub eps: f64,
}

impl LnW {
    pub(crate) fn apply(&self, x: &Tensor) -> Result<Tensor> {
        layer_norm(x, &self.w, &self.b, self.eps)
    }
}

#[derive(Debug)]
pub(crate) struct BnW {
    pub w: Option<Tensor>,
    pub b: Option<Tensor>,
    pub mean: Tensor,
    pub var: Tensor,
}

impl BnW {
    pub(crate) fn apply_1d(&self, x: &Tensor) -> Result<Tensor> {
        batch_norm_1d(
            x,
            self.w.as_ref(),
            self.b.as_ref(),
            &self.mean,
            &self.var,
            1e-5,
        )
    }

    pub(crate) fn apply_2d(&self, x: &Tensor) -> Result<Tensor> {
        let wt = self
            .w
            .as_ref()
            .ok_or_else(|| Error::validation("batch_norm_2d missing affine weight"))?;
        let bt = self
            .b
            .as_ref()
            .ok_or_else(|| Error::validation("batch_norm_2d missing affine bias"))?;
        batch_norm_2d(x, wt, bt, &self.mean, &self.var, 1e-5)
    }
}
