//! UniPC multistep solver (`bh1` / `bh2` variants) for flow-matching models.

mod math;
mod step;

#[cfg(test)]
mod fixture_tests;
#[cfg(test)]
mod guard_tests;
#[cfg(test)]
mod tests;

use candle_core::Tensor;

use crate::cancel::CancelToken;
use crate::error::{Error, Result};

use self::math::marginal_alpha;
use self::step::{bh_update, BhContext};
use super::StepProgress;

/// UniPC B(h) variant (`Bh1` first-order or `Bh2` second-order base approximation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UniPcVariant {
    /// UniPC `bh1` solver variant (`B_h = hh` branch).
    Bh1,
    /// UniPC `bh2` solver variant (`B_h = expm1(hh)` branch).
    Bh2,
}

/// Configuration of UniPC solver (`predict_x0 = true`, `lower_order_final = true` default).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UniPcConfig {
    /// Requested multistep order (clamped to `min(order, steps-1).max(1)`).
    pub order: usize,
    /// UniPC solver variant (`bh1` or `bh2`).
    pub variant: UniPcVariant,
    /// Whether final steps reduce order as remaining intervals shrink.
    pub lower_order_final: bool,
    /// Replacement epsilon for a trailing zero sigma in VP `alpha(t)` evaluation.
    pub final_sigma_eps: f64,
}

impl Default for UniPcConfig {
    fn default() -> Self {
        Self {
            order: 3,
            variant: UniPcVariant::Bh1,
            lower_order_final: true,
            final_sigma_eps: 0.001,
        }
    }
}

/// UniPC solver instance (`predict_x0=true` on VP-converted sigmas).
#[derive(Clone, Copy, Debug)]
pub struct UniPcSampler {
    /// Sampler configuration.
    pub config: UniPcConfig,
}

impl UniPcSampler {
    /// Builds a `UniPcSampler`, validating configuration.
    pub fn new(config: UniPcConfig) -> Result<Self> {
        if config.order == 0 || config.order > 3 {
            return Err(Error::validation(format!(
                "UniPC order {} must be in 1..=3",
                config.order
            )));
        }
        if !config.final_sigma_eps.is_finite() || config.final_sigma_eps <= 0.0 {
            return Err(Error::validation(
                "UniPC final_sigma_eps must be positive finite (avoids t=0 in log-alpha)",
            ));
        }
        Ok(Self { config })
    }

    /// Run UniPC on flow sigmas. `model(x_sigma, sigma) -> denoised x0` follows KSampler contract.
    pub fn sample(
        &self,
        init_noise: &Tensor,
        sigmas: &[f64],
        model: &mut dyn FnMut(&Tensor, f64) -> Result<Tensor>,
        cancel: &CancelToken,
        progress: &mut dyn FnMut(StepProgress),
    ) -> Result<Tensor> {
        let steps = sigmas
            .len()
            .checked_sub(1)
            .ok_or_else(|| Error::validation("UniPC needs non-empty sigmas"))?;
        let order = self.config.order;
        if steps == 0 || steps < order {
            return Err(Error::validation(format!(
                "UniPC steps {steps} must be >= order {order}"
            )));
        }
        if sigmas.iter().any(|s| !s.is_finite() || *s < 0.0) {
            return Err(Error::validation(
                "UniPC sigmas must be finite and non-negative",
            ));
        }
        let mut timesteps: Vec<f32> = sigmas
            .iter()
            .map(|&s| {
                num_traits::ToPrimitive::to_f32(&s)
                    .ok_or_else(|| Error::validation("sigma f32 conversion overflow"))
            })
            .collect::<Result<Vec<f32>>>()?;
        if let Some(last) = timesteps.last_mut() {
            if *last == 0.0 {
                *last = num_traits::ToPrimitive::to_f32(&self.config.final_sigma_eps)
                    .unwrap_or(0.001f32);
            }
        }
        for t in &timesteps[..steps] {
            if *t <= 0.0 {
                return Err(Error::validation(
                    "UniPC non-terminal sigmas must be positive",
                ));
            }
        }

        // VP initial latent: noise / sqrt(1 + t0^2) = noise * alpha(t0)
        let t0 = timesteps[0];
        let mut x_vp = init_noise.affine(f64::from(marginal_alpha(t0)), 0.0)?;
        let mut model_prev_list: Vec<Tensor> = Vec::new();
        let mut t_prev_list: Vec<f32> = Vec::new();

        for step_index in 0..steps {
            cancel.check()?;
            if step_index == 0 {
                let vec_t = timesteps[0];
                let m0 = self::step::eval_x0(&x_vp, vec_t, model, cancel)?;
                model_prev_list.push(m0);
                t_prev_list.push(vec_t);
            } else if step_index < order {
                let init_order = step_index;
                let vec_t = *timesteps
                    .get(init_order)
                    .ok_or_else(|| Error::validation("timestep lookup"))?;
                let (xn, model_x) = {
                    let ctx = BhContext {
                        cfg: &self.config,
                        model_prev: &model_prev_list,
                        t_prev: &t_prev_list,
                        t_target: vec_t,
                        order: init_order,
                        use_corrector: true,
                    };
                    bh_update(&x_vp, &ctx, model, cancel)?
                };
                let mx = model_x
                    .ok_or_else(|| Error::validation("UniPC corrector returned no model_t"))?;
                x_vp = xn;
                model_prev_list.push(mx);
                t_prev_list.push(vec_t);
            } else {
                let inner_count = if step_index == steps - 1 { 2 } else { 1 };
                for offset in 0..inner_count {
                    cancel.check()?;
                    let step = step_index
                        .checked_add(offset)
                        .ok_or_else(|| Error::validation("step offset overflow"))?;
                    let vec_t = *timesteps
                        .get(step)
                        .ok_or_else(|| Error::validation("timestep inner lookup"))?;
                    let steps_rem = steps
                        .checked_add(1)
                        .and_then(|v| v.checked_sub(step))
                        .ok_or_else(|| Error::validation("lower_order_final arithmetic"))?;
                    let step_order = if self.config.lower_order_final {
                        order.min(steps_rem)
                    } else {
                        order
                    };
                    let use_corrector = step != steps;
                    let (xn, model_x) = {
                        let ctx = BhContext {
                            cfg: &self.config,
                            model_prev: &model_prev_list,
                            t_prev: &t_prev_list,
                            t_target: vec_t,
                            order: step_order,
                            use_corrector,
                        };
                        bh_update(&x_vp, &ctx, model, cancel)?
                    };
                    x_vp = xn;

                    // Reference rolls list left by 1, updates t and (only if step < steps) model.
                    let keep_last_model = model_prev_list.last().cloned();
                    if model_prev_list.len() >= order {
                        model_prev_list.remove(0);
                        t_prev_list.remove(0);
                    }
                    t_prev_list.push(vec_t);
                    if step < steps {
                        let mv = match model_x {
                            Some(mx) => mx,
                            None => self::step::eval_x0(&x_vp, vec_t, model, cancel)?,
                        };
                        model_prev_list.push(mv);
                    } else if let Some(olm) = keep_last_model {
                        model_prev_list.push(olm);
                    }
                }
            }

            let next_sigma = f64::from(timesteps.get(step_index + 1).copied().unwrap_or(0.0));
            progress(StepProgress {
                step: step_index.saturating_add(1),
                total_steps: steps,
                sigma: next_sigma,
            });
            cancel.check()?;
        }

        let t_end = timesteps.last().copied().unwrap_or(0.001f32);
        Ok(x_vp.affine(f64::from(1.0f32 / marginal_alpha(t_end)), 0.0)?)
    }
}
