//! Euler sampler (`s_churn=0`) with classifier-free guidance helper and cancellation.

use candle_core::Tensor;

use crate::cancel::CancelToken;
use crate::error::{Error, Result};

use super::StepProgress;

/// Classifier-free guidance combination `uncond + scale * (cond - uncond)`.
pub fn apply_cfg(uncond: &Tensor, cond: &Tensor, guidance_scale: f64) -> Result<Tensor> {
    if uncond.shape() != cond.shape() {
        return Err(Error::validation("CFG uncond and cond shapes must match"));
    }
    let diff = cond.broadcast_sub(uncond)?;
    let delta = diff.affine(guidance_scale, 0.0)?;
    Ok(uncond.broadcast_add(&delta)?)
}

/// Euler first-order solver (`d = (x - denoised)/sigma`, `x += d * (s_next - s_cur)`).
pub fn euler_sample(
    model: &mut dyn FnMut(&Tensor, f64) -> Result<Tensor>,
    init_x: &Tensor,
    sigmas: &[f64],
    cancel: &CancelToken,
    progress: &mut dyn FnMut(StepProgress),
) -> Result<Tensor> {
    if sigmas.len() < 2 {
        return Err(Error::validation(
            "euler requires at least 2 sigmas (steps + 1)",
        ));
    }
    let steps = sigmas.len() - 1;
    let head = &sigmas[..steps];
    if head.iter().any(|s| !s.is_finite() || *s == 0.0) {
        return Err(Error::validation(
            "euler non-final sigmas must be finite and non-zero",
        ));
    }

    let mut x = init_x.clone();
    for (i, pair) in sigmas.windows(2).enumerate() {
        cancel.check()?;
        let s_cur = pair[0];
        let s_next = pair[1];
        let denoised = model(&x, s_cur)?;
        let d = x.broadcast_sub(&denoised)?.affine(1.0 / s_cur, 0.0)?;
        let dt = s_next - s_cur;
        x = x.broadcast_add(&d.affine(dt, 0.0)?)?;
        progress(StepProgress {
            step: i.saturating_add(1),
            total_steps: steps,
            sigma: s_next,
        });
        cancel.check()?;
    }
    Ok(x)
}
