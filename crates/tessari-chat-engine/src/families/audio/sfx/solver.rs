//! Deterministic solver steps (PingPong, Euler) and cancellable sampling loop.

use num_traits::ToPrimitive;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::error::{Error, Result};

use super::guidance::{apg_combine, apg_reference, linear_cfg, ApgConfig};

#[derive(Clone, Debug, PartialEq)]
pub struct SamplerRunConfig {
    pub steps: usize,
    pub dims: (usize, usize, usize),
    pub schedule: Vec<f32>,
    pub guidance: f32,
    pub strength: f32,
    pub apg: bool,
    pub mode: String,
    pub seed: u64,
    pub mask: Option<Vec<f32>>,
}

fn check_step_args(latent: &[f32], velocity: &[f32], t: f32, t_next: f32) -> Result<()> {
    if latent.is_empty() || latent.len() != velocity.len() || !t.is_finite() || !t_next.is_finite()
    {
        return Err(Error::validation("solver step shape or time invalid"));
    }
    if latent.iter().chain(velocity).any(|v| !v.is_finite()) {
        return Err(Error::validation("solver step input non-finite"));
    }
    Ok(())
}

pub fn pingpong_step(
    latent: &[f32],
    velocity: &[f32],
    noise: &[f32],
    t: f32,
    t_next: f32,
) -> Result<Vec<f32>> {
    check_step_args(latent, velocity, t, t_next)?;
    if noise.len() != latent.len() || noise.iter().any(|v| !v.is_finite()) {
        return Err(Error::validation("pingpong noise length or value invalid"));
    }
    Ok(latent
        .iter()
        .zip(velocity)
        .zip(noise)
        .map(|((&x, &v), &n)| {
            let denoised = x - v * t;
            denoised * (1.0 - t_next) + n * t_next
        })
        .collect())
}

pub fn euler_step(latent: &[f32], velocity: &[f32], t: f32, t_next: f32) -> Result<Vec<f32>> {
    check_step_args(latent, velocity, t, t_next)?;
    let dt = t_next - t;
    Ok(latent
        .iter()
        .zip(velocity)
        .map(|(&x, &v)| x + v * dt)
        .collect())
}

fn draw_normal_vec(rng: &mut StdRng, len: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1: f64 = 1e-7 + rng.gen::<f64>() * (1.0 - 1e-7);
        let u2: f64 = rng.gen::<f64>();
        let mag = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push((mag * theta.cos()).to_f32().unwrap_or(0.0));
        if out.len() < len {
            out.push((mag * theta.sin()).to_f32().unwrap_or(0.0));
        }
    }
    out
}

pub fn draw_standard_normal(len: usize, seed: u64) -> Result<Vec<f32>> {
    let mut rng = StdRng::seed_from_u64(seed);
    Ok(draw_normal_vec(&mut rng, len))
}

pub fn run_sampler<F, C>(
    cfg: &SamplerRunConfig,
    initial: &[f32],
    is_cancelled: C,
    mut predict: F,
) -> Result<Vec<f32>>
where
    F: FnMut(&[f32], f32, bool) -> Result<(Vec<f32>, Option<Vec<f32>>)>,
    C: Fn() -> bool,
{
    if cfg.steps == 0 {
        return Err(Error::validation("sampling steps must be positive"));
    }
    let expected_sched = cfg
        .steps
        .checked_add(1)
        .ok_or_else(|| Error::validation("schedule length overflow"))?;
    if cfg.schedule.len() != expected_sched {
        return Err(Error::validation("schedule length must equal steps + 1"));
    }
    if cfg.schedule.iter().any(|v| !v.is_finite()) {
        return Err(Error::validation("schedule contains non-finite timestep"));
    }
    if !cfg.guidance.is_finite() || !cfg.strength.is_finite() {
        return Err(Error::validation("guidance or strength non-finite"));
    }
    if cfg.mode != "pingpong" && cfg.mode != "euler" {
        return Err(Error::validation("unsupported solver mode"));
    }
    let (b, t, c) = cfg.dims;
    if b == 0 || t == 0 || c == 0 {
        return Err(Error::validation("sampler dims must be positive"));
    }
    let total = b
        .checked_mul(t)
        .and_then(|v| v.checked_mul(c))
        .ok_or_else(|| Error::validation("sampler total length overflow"))?;
    if initial.len() != total || initial.iter().any(|v| !v.is_finite()) {
        return Err(Error::validation("initial latent length or value invalid"));
    }
    if let Some(m) = &cfg.mask {
        let bt = b
            .checked_mul(t)
            .ok_or_else(|| Error::validation("mask size overflow"))?;
        if m.len() != bt {
            return Err(Error::validation(
                "padding mask length must equal batch*tokens",
            ));
        }
    }
    if is_cancelled() {
        return Err(Error::Cancelled);
    }

    let mut x = initial.to_vec();
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    for step in 0..cfg.steps {
        if is_cancelled() {
            return Err(Error::Cancelled);
        }
        let t_cur = cfg
            .schedule
            .get(step)
            .copied()
            .ok_or_else(|| Error::validation("schedule current lookup failed"))?;
        let t_next = cfg
            .schedule
            .get(step.saturating_add(1))
            .copied()
            .ok_or_else(|| Error::validation("schedule next lookup failed"))?;
        let need_neg = cfg.guidance != 1.0;
        let (pos, neg_opt) = predict(&x, t_cur, need_neg)?;
        if pos.len() != total || pos.iter().any(|v| !v.is_finite()) {
            return Err(Error::validation("positive velocity shape/finite mismatch"));
        }
        let vel = if !need_neg {
            pos
        } else {
            let neg = neg_opt
                .ok_or_else(|| Error::validation("guided step missing negative velocity"))?;
            if neg.len() != total || neg.iter().any(|v| !v.is_finite()) {
                return Err(Error::validation("negative velocity shape/finite mismatch"));
            }
            if cfg.apg {
                let reference = apg_reference(&x, &pos, t_cur)?;
                apg_combine(
                    &pos,
                    &neg,
                    &reference,
                    cfg.mask.as_deref(),
                    ApgConfig {
                        dims: cfg.dims,
                        guidance: cfg.guidance,
                        strength: cfg.strength,
                    },
                )?
            } else {
                linear_cfg(&pos, &neg, cfg.guidance)?
            }
        };
        x = if cfg.mode == "pingpong" {
            let noise = draw_normal_vec(&mut rng, total);
            pingpong_step(&x, &vel, &noise, t_cur, t_next)?
        } else {
            euler_step(&x, &vel, t_cur, t_next)?
        };
        if x.iter().any(|v| !v.is_finite()) {
            return Err(Error::validation("solver produced non-finite latent"));
        }
    }
    Ok(x)
}
