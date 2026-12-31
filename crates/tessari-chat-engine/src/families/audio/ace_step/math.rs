//! Self-contained F32 tensor math helpers (RMSNorm, linear, rotary, SnakeBeta) for music modules.

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};

/// RMSNorm over last dimension `x * rsqrt(mean(x^2) + eps) * weight` in float32 (`weight` scale is plain).
pub fn rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    crate::nn::math::rms_norm(x, weight, eps)
}

/// Linear projection `x [..., in] @ w [out, in]^T + bias` computed in float32 returning `[..., out]`.
pub fn linear(x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
    crate::nn::math::linear(x, w, b)
}

/// SwiGLU activation `silu(gate) * up` in float32.
pub fn swiglu(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    crate::nn::math::swiglu(gate, up)
}

/// Sinusoidal rotary `(cos_full, sin_full)` each `[seq_len, head_dim]` F32 using half-split layout.
pub fn rope_cos_sin(
    seq_len: usize,
    head_dim: usize,
    base: f64,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    crate::nn::math::rotary_cos_sin(0, seq_len, head_dim, base, device)
}

/// Applies half-split rotate-half rotary to `x` `[B, H, T, D]` using `cos_full`/`sin_full` `[T, D]`.
pub fn apply_rope_half(x: &Tensor, cos_full: &Tensor, sin_full: &Tensor) -> Result<Tensor> {
    crate::nn::math::apply_rope_half(x, cos_full, sin_full)
}

/// Tensor SnakeBeta on BCT input `[B, C, T]` with 1D `[C]` parameters (`alpha`/`beta` log-scale).
pub fn snake_beta_tensor(x: &Tensor, alpha: &Tensor, beta: &Tensor) -> Result<Tensor> {
    if x.rank() != 3 {
        return Err(Error::validation(
            "snake_beta_tensor expects rank-3 [B,C,T] input",
        ));
    }
    let c = x.dims()[1];
    if alpha.elem_count() != c || beta.elem_count() != c || c == 0 {
        return Err(Error::validation(
            "snake_beta parameter count must equal channel count",
        ));
    }
    let xf = x.to_dtype(DType::F32)?;
    let a_exp = alpha.to_dtype(DType::F32)?.reshape((1, c, 1))?.exp()?;
    let b_denom = beta
        .to_dtype(DType::F32)?
        .reshape((1, c, 1))?
        .exp()?
        .affine(1.0, 1e-9)?;
    let xa = xf.broadcast_mul(&a_exp)?;
    let s2 = xa.sin()?.sqr()?;
    Ok(xf.broadcast_add(&s2.broadcast_div(&b_denom)?)?)
}

/// Scalar SnakeBeta value `x + sin(x*exp(alpha))^2 / (exp(beta) + 1e-9)`.
pub fn snake_beta_value(x: f32, alpha: f32, beta: f32) -> Result<f32> {
    if !x.is_finite() || !alpha.is_finite() || !beta.is_finite() {
        return Err(Error::validation("snake_beta_value non-finite input"));
    }
    let a = alpha.exp();
    let b = beta.exp();
    Ok(x + (x * a).sin().powi(2) / (b + 1e-9))
}

/// FSQ implicit code vector (length 6) for codebook index `index` in `0..64000`.
pub fn fsq_implicit_code(index: u32) -> Result<Vec<f32>> {
    if index >= 64_000 {
        return Err(Error::validation(
            "FSQ index must be less than codebook size 64000",
        ));
    }
    let levels = [8u32, 8, 8, 5, 5, 5];
    let basis = [1u32, 8, 64, 512, 2560, 12800];
    let mut out = Vec::with_capacity(6);
    for d in 0..6 {
        let q = (index / basis[d]) % levels[d];
        let qf = num_traits::ToPrimitive::to_f32(&q)
            .ok_or_else(|| Error::validation("FSQ quotient to f32 conversion"))?;
        let lf = num_traits::ToPrimitive::to_f32(&(levels[d] - 1))
            .ok_or_else(|| Error::validation("FSQ level to f32 conversion"))?;
        out.push(qf * (2.0 / lf) - 1.0);
    }
    Ok(out)
}

/// FSQ soft quantization bound for scalar input `z` and level `level` (`> 1`).
pub fn fsq_bound_scalar(z: f32, level: f32) -> Result<f32> {
    if !z.is_finite() || !level.is_finite() || level <= 1.0 {
        return Err(Error::validation(
            "fsq_bound_scalar requires finite z and level > 1",
        ));
    }
    let lm1 = level - 1.0;
    let scale = 2.0 / lm1;
    let bracket = (lm1 * (z.tanh() + 1.0) / 2.0) + 0.5;
    let zhat = bracket.floor();
    Ok(scale * zhat - 1.0)
}
