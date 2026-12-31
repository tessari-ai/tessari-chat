//! Conditional flow matching Euler ODE solver with classifier-free guidance.

use num_traits::ToPrimitive;

use candle_core::{DType, Tensor};

use super::estimator::ConditionalEstimator;
use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::progress::{ProgressSink, ProgressSnapshot, Stage};

/// Computes one scalar Euler CFG update `x + (r - t) * ((1 + cfg_rate) * cond - cfg_rate * uncond)`.
#[cfg(test)]
pub(crate) fn euler_scalar_step(
    x: f32,
    dx_cond: f32,
    dx_uncond: f32,
    t: f32,
    r: f32,
    cfg_rate: f32,
) -> f32 {
    let dt = r - t;
    let dx = (1.0 + cfg_rate) * dx_cond - cfg_rate * dx_uncond;
    x + dt * dx
}

/// Builds cosine schedule `1 - cos(linspace(0, 1, n_timesteps + 1) * pi / 2)` of length `n_timesteps + 1`.
pub(crate) fn cosine_t_span(n_timesteps: usize) -> Result<Vec<f32>> {
    if n_timesteps == 0 {
        return Err(Error::validation(
            "n_timesteps must be positive for cosine schedule",
        ));
    }
    let mut out = Vec::with_capacity(n_timesteps.saturating_add(1));
    for k in 0..=n_timesteps {
        let frac = k.to_f32().unwrap_or(0.0) / n_timesteps.to_f32().unwrap_or(1.0);
        out.push(1.0 - (frac * 0.5 * std::f32::consts::PI).cos());
    }
    out[0] = 0.0;
    if let Some(last) = out.last_mut() {
        *last = 1.0;
    }
    Ok(out)
}

#[expect(
    clippy::too_many_arguments,
    reason = "CFM Euler solver takes explicit tensors matching reference solver signature"
)]
pub(crate) fn solve_euler_tensors(
    est: &ConditionalEstimator,
    x_init: &Tensor,
    t_span: &[f32],
    mu: &Tensor,
    mask: &Tensor,
    spks: &Tensor,
    cond: &Tensor,
    cfg_rate: f32,
    cancel: &CancelToken,
    progress: &mut dyn ProgressSink,
) -> Result<Tensor> {
    if t_span.len() < 2 {
        return Err(Error::validation(
            "t_span must contain at least 2 time points",
        ));
    }
    if !cfg_rate.is_finite() {
        return Err(Error::validation("cfg_rate must be finite"));
    }
    let dev = x_init.device().clone();
    let b_sz = mu.dims()[0];
    let b2 = b_sz
        .checked_mul(2)
        .ok_or_else(|| Error::validation("2B overflow"))?;
    let t_steps = t_span.len() - 1;
    let total_u32 =
        u32::try_from(t_steps).map_err(|_| Error::validation("t_steps u32 overflow"))?;
    let cfg_w = f64::from(cfg_rate);
    let cond_scale = 1.0 + cfg_w;

    let mut x = x_init.to_dtype(DType::F32)?.contiguous()?;
    let mu_c = mu.to_dtype(DType::F32)?;
    let mask_c = mask.to_dtype(DType::F32)?;
    let spks_c = spks.to_dtype(DType::F32)?;
    let cond_c = cond.to_dtype(DType::F32)?;

    let mu_zero = Tensor::zeros(mu_c.shape(), DType::F32, &dev)?;
    let spks_zero = Tensor::zeros(spks_c.shape(), DType::F32, &dev)?;
    let cond_zero = Tensor::zeros(cond_c.shape(), DType::F32, &dev)?;

    for k in 0..t_steps {
        cancel.check()?;
        let step_u32 = u32::try_from(k + 1).map_err(|_| Error::validation("step u32 overflow"))?;
        progress.report(ProgressSnapshot::steps(
            Stage::Sampling,
            step_u32,
            total_u32,
            "CFM Euler flow step",
        )?);
        cancel.check()?;

        let tv = t_span[k];
        let rv = t_span[k + 1];
        let dt_f32 = rv - tv;

        let x_in = Tensor::cat(&[&x, &x], 0)?;
        let mask_in = Tensor::cat(&[&mask_c, &mask_c], 0)?;
        let mu_in = Tensor::cat(&[&mu_c, &mu_zero], 0)?;
        let spks_in = Tensor::cat(&[&spks_c, &spks_zero], 0)?;
        let cond_in = Tensor::cat(&[&cond_c, &cond_zero], 0)?;
        let t_in = Tensor::from_vec(vec![tv; b2], b2, &dev)?;

        let dx_all = est.forward(&x_in, &mask_in, &mu_in, &t_in, &spks_in, &cond_in)?;
        let dx_c = dx_all.narrow(0, 0, b_sz)?;
        let dx_u = dx_all.narrow(0, b_sz, b_sz)?;
        let dx_cfg = dx_c
            .affine(cond_scale, 0.0)?
            .broadcast_sub(&dx_u.affine(cfg_w, 0.0)?)?;
        x = x.broadcast_add(&dx_cfg.affine(f64::from(dt_f32), 0.0)?)?;
    }
    Ok(x)
}
