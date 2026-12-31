//! Flow-matching and SD3/Flux sigma schedules (`simple`, `normal` and shift helpers).

use num_traits::ToPrimitive;

use crate::error::{Error, Result};

/// Schedule discretization mode (`simple` or `normal`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduleKind {
    /// Simple uniform-index schedule over base sigmas.
    Simple,
    /// Normal schedule shifted via flow `time_snr_shift`.
    Normal,
}

/// Underlying model sampling family (Flux `flux_time_shift` or flow `time_snr_shift`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FlowFamily {
    /// `ModelSamplingFlux` style (`flux_time_shift`, 10000 base steps).
    Flux {
        /// Flow shift factor `mu`.
        shift: f64,
    },
    /// `ModelSamplingDiscreteFlow` style (`time_snr_shift`, 1000 base steps).
    DiscreteFlow {
        /// Flow shift factor `alpha` (`1.0` = unshifted).
        shift: f64,
    },
}

/// Typed sigma schedule specification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlowSchedule {
    /// Flow shift family used to build base sigmas.
    pub family: FlowFamily,
    /// Sigma schedule discretization kind (`Simple` or `Normal`).
    pub kind: ScheduleKind,
    /// Requested number of intervals (`steps + 1` sigmas including trailing `0`).
    pub steps: usize,
}

const FLUX_TABLE_LEN: u32 = 10_000;
const FLOW_TABLE_LEN: u32 = 1_000;
const FLOW_MULTIPLIER: f64 = 1_000.0;

/// `time_snr_shift(alpha, t) = alpha * t / (1 + (alpha - 1) * t)` (identity when alpha == 1).
pub fn time_snr_shift(shift: f64, t: f64) -> f64 {
    if shift == 1.0 {
        t
    } else {
        (shift * t) / (1.0 + (shift - 1.0) * t)
    }
}

/// SD3 flow shift helper (`time_snr_shift`).
pub fn sd3_shift(t: f64, shift: f64) -> f64 {
    time_snr_shift(shift, t)
}

/// Flux time shift `exp(shift) / (exp(shift) + (1/t - 1))` (`t <= 0` maps to `0`).
pub fn flux_shift(t: f64, shift: f64) -> f64 {
    if t <= 0.0 {
        return 0.0;
    }
    let e = shift.exp();
    e / (e + (1.0 / t - 1.0))
}

fn to_f64(n: usize) -> Result<f64> {
    n.to_f64()
        .ok_or_else(|| Error::validation("usize to f64 conversion overflow"))
}

fn linspace(start: f64, end: f64, n: usize) -> Result<Vec<f64>> {
    if n == 0 {
        return Err(Error::validation("linspace steps count must be positive"));
    }
    if n == 1 {
        return Ok(vec![start]);
    }
    let denom = to_f64(n - 1)?;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let frac = to_f64(i)? / denom;
        out.push(start + (end - start) * frac);
    }
    Ok(out)
}

impl FlowSchedule {
    /// Compute sigma sequence of length `steps + 1` ending with `0.0` (`simple` or `normal`).
    pub fn sigmas(&self) -> Result<Vec<f64>> {
        if self.steps == 0 {
            return Err(Error::validation(
                "steps must be positive for sigma schedule",
            ));
        }
        let shift = match self.family {
            FlowFamily::Flux { shift } | FlowFamily::DiscreteFlow { shift } => shift,
        };
        if !shift.is_finite() || shift <= 0.0 {
            return Err(Error::validation(format!(
                "schedule shift must be positive finite, got {shift}"
            )));
        }

        match self.family {
            FlowFamily::Flux { shift } => self.sigmas_flux(shift),
            FlowFamily::DiscreteFlow { shift } => self.sigmas_discrete_flow(shift),
        }
    }

    fn sigmas_flux(&self, shift: f64) -> Result<Vec<f64>> {
        let mut base = Vec::with_capacity(
            usize::try_from(FLUX_TABLE_LEN)
                .map_err(|_| Error::validation("flux table len conversion"))?,
        );
        for i in 1u32..=FLUX_TABLE_LEN {
            let t = f64::from(i) / f64::from(FLUX_TABLE_LEN);
            base.push(flux_shift(t, shift));
        }
        let n_base = base.len();
        match self.kind {
            ScheduleKind::Simple => {
                let ss = to_f64(n_base)? / to_f64(self.steps)?;
                let mut out = Vec::with_capacity(self.steps + 1);
                for x in 0..self.steps {
                    let scaled = (to_f64(x)? * ss).floor();
                    let k = scaled
                        .to_usize()
                        .ok_or_else(|| Error::validation("simple index conversion"))?;
                    let rev = k
                        .checked_add(1)
                        .ok_or_else(|| Error::validation("simple index overflow"))?;
                    let idx = n_base
                        .checked_sub(rev)
                        .ok_or_else(|| Error::validation("simple index out of base range"))?;
                    let s = base
                        .get(idx)
                        .copied()
                        .ok_or_else(|| Error::validation("simple base sigma lookup failed"))?;
                    out.push(s);
                }
                out.push(0.0);
                Ok(out)
            }
            ScheduleKind::Normal => {
                let sigma_max = base.last().copied().unwrap_or(1.0);
                let sigma_min = base.first().copied().unwrap_or(0.0);
                let ts = linspace(sigma_max, sigma_min, self.steps)?;
                let mut out: Vec<f64> = ts.iter().map(|t| flux_shift(*t, shift)).collect();
                out.push(0.0);
                Ok(out)
            }
        }
    }

    fn sigmas_discrete_flow(&self, shift: f64) -> Result<Vec<f64>> {
        let mut base = Vec::with_capacity(
            usize::try_from(FLOW_TABLE_LEN)
                .map_err(|_| Error::validation("flow table len conversion"))?,
        );
        for i in 1u32..=FLOW_TABLE_LEN {
            let t = f64::from(i) / f64::from(FLOW_TABLE_LEN);
            base.push(time_snr_shift(shift, t));
        }
        let n_base = base.len();
        match self.kind {
            ScheduleKind::Simple => {
                let ss = to_f64(n_base)? / to_f64(self.steps)?;
                let mut out = Vec::with_capacity(self.steps + 1);
                for x in 0..self.steps {
                    let k = (to_f64(x)? * ss)
                        .floor()
                        .to_usize()
                        .ok_or_else(|| Error::validation("simple flow index conversion"))?;
                    let rev = k
                        .checked_add(1)
                        .ok_or_else(|| Error::validation("simple flow index overflow"))?;
                    let idx = n_base
                        .checked_sub(rev)
                        .ok_or_else(|| Error::validation("simple flow index out of range"))?;
                    let s = base
                        .get(idx)
                        .copied()
                        .ok_or_else(|| Error::validation("simple flow base sigma lookup failed"))?;
                    out.push(s);
                }
                out.push(0.0);
                Ok(out)
            }
            ScheduleKind::Normal => {
                let sigma_max = base.last().copied().unwrap_or(1.0);
                let sigma_min = base.first().copied().unwrap_or(0.0);
                let start = sigma_max * FLOW_MULTIPLIER;
                let end = sigma_min * FLOW_MULTIPLIER;
                let s_end = time_snr_shift(shift, end / FLOW_MULTIPLIER);
                let close_zero = s_end.abs() <= 1e-5;
                let steps_eff = if close_zero {
                    self.steps
                        .checked_add(1)
                        .ok_or_else(|| Error::validation("steps overflow"))?
                } else {
                    self.steps
                };
                let ts = linspace(start, end, steps_eff)?;
                let mut out: Vec<f64> = ts
                    .iter()
                    .map(|t| time_snr_shift(shift, *t / FLOW_MULTIPLIER))
                    .collect();
                if !close_zero {
                    out.push(0.0);
                }
                Ok(out)
            }
        }
    }
}
