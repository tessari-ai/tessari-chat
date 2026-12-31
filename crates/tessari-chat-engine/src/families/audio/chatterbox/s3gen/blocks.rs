//! Causal residual blocks and sinusoidal time embedding primitives for CFM estimator.

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;

use crate::error::{Error, Result};

pub(crate) fn sinusoidal_time_emb_on(
    t: &[f32],
    dim: usize,
    scale: f32,
    dev: &Device,
) -> Result<Tensor> {
    if dim < 4 || !dim.is_multiple_of(2) || t.is_empty() {
        return Err(Error::validation(
            "sinusoidal_time_emb dim must be even >=4 and t non-empty",
        ));
    }
    let half = dim / 2;
    let denom = (half - 1)
        .to_f32()
        .ok_or_else(|| Error::validation("half dim f32 conversion"))?;
    let log_step = -(10000.0f32.ln()) / denom;
    let mut flat = Vec::with_capacity(t.len() * dim);
    for &tv in t {
        for i in 0..half {
            let idx_f = i
                .to_f32()
                .ok_or_else(|| Error::validation("index f32 conversion"))?;
            let angle = scale * tv * (log_step * idx_f).exp();
            flat.push(angle.sin());
        }
        for i in 0..half {
            let idx_f = i
                .to_f32()
                .ok_or_else(|| Error::validation("index f32 conversion"))?;
            let angle = scale * tv * (log_step * idx_f).exp();
            flat.push(angle.cos());
        }
    }
    Ok(Tensor::from_vec(flat, (t.len(), dim), dev)?.to_dtype(DType::F32)?)
}

/// Builds sinusoidal time embeddings `[len(t), dim]` as `sin` then `cos` halves at `scale`.
#[cfg(test)]
pub(crate) fn sinusoidal_time_emb(t: &[f32], dim: usize, scale: f32) -> Result<Tensor> {
    sinusoidal_time_emb_on(t, dim, scale, &Device::Cpu)
}
