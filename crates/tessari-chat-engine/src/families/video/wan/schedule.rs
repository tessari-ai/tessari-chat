//! Wan T2V `simple` flow schedule helper (default shift 8.0 via `FlowSchedule`).

use crate::error::Result;
use crate::sampler::{FlowFamily, FlowSchedule, ScheduleKind};

/// Runs `wan_t2v_simple_sigmas` (wan t2v simple sigmas) with typed inputs and `Result` error propagation.
pub fn wan_t2v_simple_sigmas(steps: usize, shift: f64) -> Result<Vec<f64>> {
    let sched = FlowSchedule {
        family: FlowFamily::DiscreteFlow { shift },
        kind: ScheduleKind::Simple,
        steps,
    };
    sched.sigmas()
}
