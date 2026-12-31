//! Sigma schedules and ODE/diffusion samplers (Euler with CFG and UniPC) with cancellation.

pub mod euler;
pub mod schedule;
pub mod unipc;

/// Per-step sampler progress report emitted after completing each outer step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepProgress {
    /// Completed outer steps count (`1..=total_steps`).
    pub step: usize,
    /// Total number of outer denoising steps.
    pub total_steps: usize,
    /// Sigma value reached after this step.
    pub sigma: f64,
}

pub use euler::{apply_cfg, euler_sample};
pub use schedule::{flux_shift, sd3_shift, time_snr_shift, FlowFamily, FlowSchedule, ScheduleKind};
pub use unipc::{UniPcConfig, UniPcSampler, UniPcVariant};

#[cfg(test)]
mod test_euler;
#[cfg(test)]
mod test_schedule;
