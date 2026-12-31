//! Spatial single-head slice attention for VAE attention blocks.

use candle_core::{DType, Tensor, D};
use num_traits::ToPrimitive;

use crate::error::{Error, Result};

const Q_SLICE: usize = 1024;

fn softmax_last(x: &Tensor) -> Result<Tensor> {
    let m = x.max_keepdim(D::Minus1)?;
    let e = x.broadcast_sub(&m)?.exp()?;
    Ok(e.broadcast_div(&e.sum_keepdim(D::Minus1)?)?)
}

pub(crate) fn slice_attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    let d = q.dims();
    if d.len() != 4 || k.dims() != d || v.dims() != d {
        return Err(Error::validation(
            "slice_attention expects matching rank-4 q,k,v",
        ));
    }
    let (b, c, h, w) = (d[0], d[1], d[2], d[3]);
    if c == 0 || h == 0 || w == 0 {
        return Err(Error::validation(
            "slice_attention non-empty channels and spatial dims required",
        ));
    }
    let hw = h
        .checked_mul(w)
        .ok_or_else(|| Error::validation("h*w overflow"))?;
    let c_f = c
        .to_f64()
        .ok_or_else(|| Error::validation("channel f64 conversion"))?;
    let scale = 1.0f64 / c_f.sqrt();
    let qm = q
        .to_dtype(DType::F32)?
        .reshape((b, c, hw))?
        .transpose(1, 2)?
        .contiguous()?;
    let km = k.to_dtype(DType::F32)?.reshape((b, c, hw))?.contiguous()?;
    let vm = v.to_dtype(DType::F32)?.reshape((b, c, hw))?.contiguous()?;

    let mut parts = Vec::new();
    let mut start = 0usize;
    while start < hw {
        let ql = (hw - start).min(Q_SLICE);
        let qs = qm.narrow(1, start, ql)?;
        let scores = qs.matmul(&km)?.affine(scale, 0.0)?;
        let probs = softmax_last(&scores)?;
        let pt = probs.transpose(1, 2)?;
        parts.push(vm.matmul(&pt)?);
        start = start
            .checked_add(ql)
            .ok_or_else(|| Error::validation("attention slice start overflow"))?;
    }
    let refs: Vec<&Tensor> = parts.iter().collect();
    Ok(Tensor::cat(&refs, 2)?.reshape((b, c, h, w))?)
}
