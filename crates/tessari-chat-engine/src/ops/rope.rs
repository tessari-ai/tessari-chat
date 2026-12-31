//! Rotary position embeddings (half-split and interleaved) and sinusoidal helpers.

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;

use crate::error::{Error, Result};
use crate::weights::common::weights_err;

/// Layout pairing of feature dimensions in RoPE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeLayout {
    /// First half `x1` and second half `x2` pair as `(x1, x2)` (LLaMA/Qwen convention).
    HalfSplit,
    /// Adjacent pairs `(x0, x1), (x2, x3), ...` (GPT-J convention).
    Interleaved,
}

/// Apply rotary embedding using `cos` and `sin` whose last dim is `D/2`.
pub fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor, layout: RopeLayout) -> Result<Tensor> {
    let d = x
        .dims()
        .last()
        .copied()
        .ok_or_else(|| Error::validation("rope input must have rank >= 1"))?;
    if d == 0 || !d.is_multiple_of(2) {
        return Err(Error::validation(format!(
            "rope feature dimension {d} must be even and positive"
        )));
    }
    let half = d / 2;
    if cos.dims().last().copied() != Some(half) || sin.dims().last().copied() != Some(half) {
        return Err(Error::validation(
            "rope cos and sin last dimension must equal D/2",
        ));
    }
    let last_dim = x
        .rank()
        .checked_sub(1)
        .ok_or_else(|| Error::validation("rope rank underflow"))?;

    // Compute rotation in F32 on x's device for numerical accuracy; cast back to x dtype.
    let xf = x.to_dtype(DType::F32)?;
    let c = cos.to_device(x.device())?.to_dtype(DType::F32)?;
    let s = sin.to_device(x.device())?.to_dtype(DType::F32)?;

    let out = match layout {
        RopeLayout::HalfSplit => {
            let a = xf.narrow(last_dim, 0, half)?;
            let b = xf.narrow(last_dim, half, half)?;
            let ra = a.broadcast_mul(&c)?.broadcast_sub(&b.broadcast_mul(&s)?)?;
            let rb = b.broadcast_mul(&c)?.broadcast_add(&a.broadcast_mul(&s)?)?;
            Tensor::cat(&[&ra, &rb], last_dim)?
        }
        RopeLayout::Interleaved => {
            let mut ev_u32 = Vec::with_capacity(half);
            let mut odd_u32 = Vec::with_capacity(half);
            for i in 0..half {
                let e = i
                    .checked_mul(2)
                    .ok_or_else(|| weights_err("rope even index overflow"))?;
                let o = e
                    .checked_add(1)
                    .ok_or_else(|| weights_err("rope odd index overflow"))?;
                ev_u32.push(u32::try_from(e).map_err(|_| weights_err("rope u32 overflow"))?);
                odd_u32.push(u32::try_from(o).map_err(|_| weights_err("rope u32 overflow"))?);
            }
            let ev = Tensor::from_vec(ev_u32, half, &Device::Cpu)?.to_device(x.device())?;
            let od = Tensor::from_vec(odd_u32, half, &Device::Cpu)?.to_device(x.device())?;
            let xe = xf.index_select(&ev, last_dim)?;
            let xo = xf.index_select(&od, last_dim)?;
            let re = xe
                .broadcast_mul(&c)?
                .broadcast_sub(&xo.broadcast_mul(&s)?)?;
            let ro = xo
                .broadcast_mul(&c)?
                .broadcast_add(&xe.broadcast_mul(&s)?)?;
            let st_dim = re.rank();
            Tensor::stack(&[re, ro], st_dim)?.reshape(x.shape().clone())?
        }
    };
    Ok(out.to_dtype(x.dtype())?)
}

/// Sinusoidal table of shape `[positions.len(), dim]` laid out `[sin_half..., cos_half...]`.
pub fn sinusoidal_embedding(dim: usize, positions: &[f32]) -> Result<Tensor> {
    if dim == 0 || !dim.is_multiple_of(2) {
        return Err(Error::validation(
            "sinusoidal dim must be even and positive",
        ));
    }
    let half = dim / 2;
    let half_f = num_traits::ToPrimitive::to_f64(&half)
        .ok_or_else(|| weights_err("half dim f64 conversion"))?;
    let ln_period = 10_000.0f64.ln();
    let total = positions
        .len()
        .checked_mul(dim)
        .ok_or_else(|| weights_err("sinusoidal size overflow"))?;
    let mut out = Vec::with_capacity(total);
    for &p in positions {
        let pos_f = f64::from(p);
        let mut sins = Vec::with_capacity(half);
        let mut coss = Vec::with_capacity(half);
        for k in 0..half {
            let k_f = num_traits::ToPrimitive::to_f64(&k)
                .ok_or_else(|| weights_err("k f64 conversion"))?;
            let angle = pos_f * (-ln_period * (k_f / half_f)).exp();
            sins.push(
                angle
                    .sin()
                    .to_f32()
                    .ok_or_else(|| weights_err("sin f32 conversion"))?,
            );
            coss.push(
                angle
                    .cos()
                    .to_f32()
                    .ok_or_else(|| weights_err("cos f32 conversion"))?,
            );
        }
        out.extend_from_slice(&sins);
        out.extend_from_slice(&coss);
    }
    Ok(Tensor::from_vec(out, (positions.len(), dim), &Device::Cpu)?)
}
