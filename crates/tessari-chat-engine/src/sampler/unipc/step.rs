//! Single-step UniPC evaluation, B(h) update and history residual helpers.

use candle_core::Tensor;

use crate::cancel::CancelToken;
use crate::error::{Error, Result};

use super::math::{bh_coeffs, marginal_alpha, marginal_lambda, marginal_std};
use super::UniPcConfig;

pub(super) fn eval_x0(
    x_vp: &Tensor,
    t: f32,
    model: &mut dyn FnMut(&Tensor, f64) -> Result<Tensor>,
    cancel: &CancelToken,
) -> Result<Tensor> {
    cancel.check()?;
    // VP latent -> sigma-space input: input = x_vp * sqrt(t^2 + 1) (computed in f32 like reference)
    let scale = (t * t + 1.0).sqrt();
    let input = x_vp.affine(f64::from(scale), 0.0)?;
    let denoised = model(&input, f64::from(t))?;
    let inv_t = 1.0f32 / t;
    let noise = input
        .broadcast_sub(&denoised)?
        .affine(f64::from(inv_t), 0.0)?;
    let a = marginal_alpha(t);
    let std = marginal_std(t);
    Ok(x_vp
        .broadcast_sub(&noise.affine(f64::from(std), 0.0)?)?
        .affine(f64::from(1.0f32 / a), 0.0)?)
}

pub(super) struct BhContext<'a> {
    pub cfg: &'a UniPcConfig,
    pub model_prev: &'a [Tensor],
    pub t_prev: &'a [f32],
    pub t_target: f32,
    pub order: usize,
    pub use_corrector: bool,
}

pub(super) fn bh_update(
    x_vp: &Tensor,
    ctx: &BhContext<'_>,
    model: &mut dyn FnMut(&Tensor, f64) -> Result<Tensor>,
    cancel: &CancelToken,
) -> Result<(Tensor, Option<Tensor>)> {
    let (cfg, model_prev, t_prev, t_target, order, use_corrector) = (
        ctx.cfg,
        ctx.model_prev,
        ctx.t_prev,
        ctx.t_target,
        ctx.order,
        ctx.use_corrector,
    );
    if order == 0 || order > model_prev.len() || order > t_prev.len() {
        return Err(Error::validation("UniPC order exceeds history length"));
    }
    let t_prev_0 = *t_prev
        .last()
        .ok_or_else(|| Error::validation("empty t_prev"))?;
    let lambda_prev_0 = marginal_lambda(t_prev_0);
    let lambda_t = marginal_lambda(t_target);
    let h = lambda_t - lambda_prev_0;
    if !h.is_finite() {
        return Err(Error::validation("UniPC h step must be finite"));
    }
    let model_prev_0 = model_prev
        .last()
        .ok_or_else(|| Error::validation("empty model_prev history"))?;

    let mut rks: Vec<f32> = Vec::with_capacity(order);
    let mut d1s: Vec<Tensor> = Vec::with_capacity(order.saturating_sub(1));
    for i in 1..order {
        let back = i
            .checked_add(1)
            .ok_or_else(|| Error::validation("history index overflow"))?;
        let idx = t_prev
            .len()
            .checked_sub(back)
            .ok_or_else(|| Error::validation("history depth index underflow"))?;
        let t_pi = t_prev[idx];
        let rk = (marginal_lambda(t_pi) - lambda_prev_0) / h;
        if rk.abs() < 1e-30 {
            return Err(Error::validation("UniPC rk too close to zero"));
        }
        rks.push(rk);
        let inv_rk = 1.0f32 / rk;
        let d1 = model_prev[idx]
            .broadcast_sub(model_prev_0)?
            .affine(f64::from(inv_rk), 0.0)?;
        d1s.push(d1);
    }
    rks.push(1.0);

    let c = bh_coeffs(order, cfg.variant, &rks, h)?;
    let alpha_t = marginal_alpha(t_target);
    let ratio = marginal_std(t_target) / marginal_std(t_prev_0);
    let x_t_base = x_vp
        .affine(f64::from(ratio), 0.0)?
        .broadcast_sub(&model_prev_0.affine(f64::from(alpha_t * c.h_phi_1), 0.0)?)?;

    let x_pred = if !d1s.is_empty() {
        match weighted_sum(&d1s, &c.rhos_p)? {
            Some(p) => x_t_base.broadcast_sub(&p.affine(f64::from(alpha_t * c.b_h), 0.0)?)?,
            None => x_t_base.clone(),
        }
    } else {
        x_t_base.clone()
    };

    if use_corrector {
        let model_t = eval_x0(&x_pred, t_target, model, cancel)?;
        let d1_t = model_t.broadcast_sub(model_prev_0)?;
        let corr_first = if order > 1 {
            let head_c = c
                .rhos_c
                .get(..order - 1)
                .ok_or_else(|| Error::validation("rhos_c slice bounds"))?;
            let d1_head = d1s
                .get(..order - 1)
                .ok_or_else(|| Error::validation("d1s bounds"))?;
            weighted_sum(d1_head, head_c)?
        } else {
            None
        };
        let last_w = c.rhos_c[order - 1];
        let last_term = d1_t.affine(f64::from(last_w), 0.0)?;
        let corr_total = match corr_first {
            Some(cf) => cf.broadcast_add(&last_term)?,
            None => last_term,
        };
        let scale_c = alpha_t * c.b_h;
        let x_out = x_t_base.broadcast_sub(&corr_total.affine(f64::from(scale_c), 0.0)?)?;
        Ok((x_out, Some(model_t)))
    } else {
        Ok((x_pred, None))
    }
}

fn weighted_sum(ts: &[Tensor], ws: &[f32]) -> Result<Option<Tensor>> {
    let mut acc: Option<Tensor> = None;
    for (t, &w) in ts.iter().zip(ws.iter()) {
        let term = t.affine(f64::from(w), 0.0)?;
        acc = Some(match acc {
            None => term,
            Some(prev) => prev.broadcast_add(&term)?,
        });
    }
    Ok(acc)
}
