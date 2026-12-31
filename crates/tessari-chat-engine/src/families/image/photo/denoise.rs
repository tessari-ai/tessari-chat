//! Qwen-Image-2.1 velocity Euler step, CFG guidance loop and step progress.

use candle_core::Tensor;

use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::sampler::{apply_cfg, StepProgress};

/// Qwen velocity Euler update `x_next = x + (sigma_next - sigma) * model_out_v`.
pub fn flow_euler_velocity_step(
    x: &Tensor,
    model_out_v: &Tensor,
    sigma: f64,
    sigma_next: f64,
) -> Result<Tensor> {
    if x.shape() != model_out_v.shape() {
        return Err(Error::validation("velocity step x and v shapes must match"));
    }
    if !sigma.is_finite() || !sigma_next.is_finite() || sigma_next < 0.0 {
        return Err(Error::validation(
            "sigmas must be finite and sigma_next >= 0",
        ));
    }
    let dt = sigma_next - sigma;
    Ok(x.broadcast_add(&model_out_v.affine(dt, 0.0)?)?)
}

/// Run velocity denoising over `sigmas` (`steps + 1` values ending at `0.0`).
///
/// `model(x, sigma, is_uncond)` is evaluated once per step when true CFG is off and
/// twice (cond then uncond, combined via `apply_cfg`) when `cfg > 1.0 && has_negative_prompt`.
/// Cancellation is checked before and after each model evaluation.
pub fn run_velocity_denoise(
    init_x: &Tensor,
    sigmas: &[f64],
    cfg: f64,
    has_negative_prompt: bool,
    model: &mut dyn FnMut(&Tensor, f64, bool) -> Result<Tensor>,
    cancel: &CancelToken,
    progress: &mut dyn FnMut(StepProgress),
) -> Result<Tensor> {
    if sigmas.len() < 2 {
        return Err(Error::validation(
            "sigmas must contain steps + 1 >= 2 values",
        ));
    }
    if !cfg.is_finite() || cfg < 0.0 {
        return Err(Error::validation("cfg must be finite and >= 0"));
    }
    let steps = sigmas.len() - 1;
    if sigmas[..steps].iter().any(|s| !s.is_finite() || *s <= 0.0)
        || !sigmas[steps].is_finite()
        || sigmas[steps] < 0.0
    {
        return Err(Error::validation(
            "sigmas must be positive non-final and non-negative final",
        ));
    }
    let do_true_cfg = cfg > 1.0 && has_negative_prompt;
    let mut x = init_x.clone();
    for (i, pair) in sigmas.windows(2).enumerate() {
        cancel.check()?;
        let s_cur = pair[0];
        let s_next = pair[1];
        let v = if do_true_cfg {
            let v_cond = model(&x, s_cur, false)?;
            cancel.check()?;
            let v_uncond = model(&x, s_cur, true)?;
            cancel.check()?;
            apply_cfg(&v_uncond, &v_cond, cfg)?
        } else {
            let v_pos = model(&x, s_cur, false)?;
            cancel.check()?;
            v_pos
        };
        x = flow_euler_velocity_step(&x, &v, s_cur, s_next)?;
        progress(StepProgress {
            step: i.saturating_add(1),
            total_steps: steps,
            sigma: s_next,
        });
    }
    Ok(x)
}
