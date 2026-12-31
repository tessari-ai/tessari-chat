//! VACE topology, injection mapping and schedule defaults.

use crate::error::{Error, Result};
use crate::sampler::{FlowFamily, FlowSchedule, ScheduleKind, UniPcConfig};

pub const VACE_BLOCK_COUNT: usize = 8;
pub const VACE_COND_CHANNELS: usize = 96;
pub const VACE_FRAMES_CHANNELS: usize = 32;
pub const VACE_MASK_CHANNELS: usize = 64;
pub const VACE_LATENT_CHANNELS: usize = 16;
pub const VACE_SHIFT_DEFAULT: f64 = 3.0;
pub const VACE_CFG_DEFAULT: f64 = 4.0;
pub const VACE_STEPS_DEFAULT: usize = 16;
pub const VACE_LAYERS_MAPPING: [(usize, usize); 8] = [
    (0, 0),
    (5, 1),
    (10, 2),
    (15, 3),
    (20, 4),
    (25, 5),
    (30, 6),
    (35, 7),
];

pub(crate) fn vace_target_for_main(main_block: usize) -> Option<usize> {
    VACE_LAYERS_MAPPING
        .iter()
        .find(|&&(m, _)| m == main_block)
        .map(|&(_, v)| v)
}

pub(crate) fn vace_normal_sigmas(steps: usize, shift: f64) -> Result<Vec<f64>> {
    let sched = FlowSchedule {
        family: FlowFamily::DiscreteFlow { shift },
        kind: ScheduleKind::Normal,
        steps,
    };
    sched.sigmas()
}

pub(crate) fn vace_unipc_config_for_steps(steps: usize) -> Result<UniPcConfig> {
    if steps == 0 {
        return Err(Error::validation("VACE UniPC steps must be positive"));
    }
    Ok(UniPcConfig {
        order: steps.clamp(1, 3),
        ..UniPcConfig::default()
    })
}
