//! Flow velocity Euler ODE integrator and `simple` discrete-table sigma schedule.

use candle_core::Tensor;

use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::progress::{ProgressSink, ProgressSnapshot, Stage};
use crate::sampler::{FlowFamily, FlowSchedule, ScheduleKind};

/// Builds `simple` sigma schedule from 1,000-point `time_snr_shift` table with terminal `0.0` (`steps + 1` values).
pub fn simple_flow_sigmas(steps: usize, shift: f64) -> Result<Vec<f64>> {
    FlowSchedule {
        family: FlowFamily::DiscreteFlow { shift },
        kind: ScheduleKind::Simple,
        steps,
    }
    .sigmas()
}

/// Integrates flow velocity field `v = model(x, sigma)` via Euler `x_next = x + v * (sigma_next - sigma)`.
///
/// Checks cancellation before each step and immediately after each `Sampling` progress report (total_steps =
/// `sigmas.len() - 1`). On cancellation returns `Error::Cancelled` before touching output files.
pub fn euler_velocity_sample(
    model: &mut dyn FnMut(&Tensor, f64) -> Result<Tensor>,
    init_x: &Tensor,
    sigmas: &[f64],
    cancel: &CancelToken,
    progress: &mut dyn ProgressSink,
) -> Result<Tensor> {
    if sigmas.len() < 2 {
        return Err(Error::validation(
            "euler_velocity_sample requires at least 2 sigmas",
        ));
    }
    if sigmas.iter().any(|s| !s.is_finite()) {
        return Err(Error::validation("sigmas must all be finite"));
    }
    let total_steps_usize = sigmas.len() - 1;
    let total_u32 = u32::try_from(total_steps_usize)
        .map_err(|_| Error::validation("euler total_steps exceeds u32 range"))?;
    let mut x = init_x.clone();
    for (i, pair) in sigmas.windows(2).enumerate() {
        cancel.check()?;
        let s_cur = pair[0];
        let s_next = pair[1];
        let v = model(&x, s_cur)?;
        let dt = s_next - s_cur;
        x = x.broadcast_add(&v.affine(dt, 0.0)?)?;
        let step_u32 = u32::try_from(i.saturating_add(1))
            .map_err(|_| Error::validation("euler step index exceeds u32 range"))?;
        let snap = ProgressSnapshot::steps(
            Stage::Sampling,
            step_u32,
            total_u32,
            format!("Euler sampling step {step_u32}/{total_u32}"),
        )?;
        progress.report(snap);
        cancel.check()?;
    }
    Ok(x)
}
