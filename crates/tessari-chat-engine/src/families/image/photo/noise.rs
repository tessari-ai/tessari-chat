//! Deterministic seeded Gaussian target noise and flow sigma schedule helpers.

use candle_core::{Device, Tensor};
use num_traits::ToPrimitive;

use crate::error::{Error, Result};
use crate::sampler::{FlowFamily, FlowSchedule, ScheduleKind};

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_unit(&mut self) -> Result<f64> {
        let bits = self.next_u64() >> 11;
        let f = bits
            .to_f64()
            .ok_or_else(|| Error::validation("u53 to f64 conversion"))?;
        Ok(f / 9_007_199_254_740_992.0)
    }

    fn fill_normals(&mut self, out: &mut Vec<f32>) -> Result<()> {
        while out.len() < out.capacity() {
            let u1 = self.next_unit()?.max(1e-12);
            let u2 = self.next_unit()?;
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            for v in [r * theta.cos(), r * theta.sin()] {
                if out.len() < out.capacity() {
                    let f = v
                        .to_f32()
                        .ok_or_else(|| Error::validation("normal to f32"))?;
                    out.push(f);
                }
            }
        }
        Ok(())
    }
}

/// Generate deterministic standard-normal 2D noise `[target_tokens, channels]` from `seed`.
pub fn initial_target_latents(
    seed: u64,
    target_tokens: u64,
    channels: usize,
    device: &Device,
) -> Result<Tensor> {
    if target_tokens == 0 || channels == 0 {
        return Err(Error::validation(
            "target_tokens and channels must be positive",
        ));
    }
    let rows = usize::try_from(target_tokens)
        .map_err(|_| Error::validation("target_tokens usize overflow"))?;
    let total = rows
        .checked_mul(channels)
        .ok_or_else(|| Error::validation("noise element count overflow"))?;
    let mut out = Vec::with_capacity(total);
    SplitMix64::new(seed).fill_normals(&mut out)?;
    Ok(Tensor::from_vec(out, (rows, channels), &Device::Cpu)?.to_device(device)?)
}

/// Build `simple` flow sigma sequence of length `steps + 1` ending at `0.0` for flow `shift`.
pub fn flow_sigmas(shift: f64, steps: u32) -> Result<Vec<f64>> {
    if steps == 0 {
        return Err(Error::validation("flow_sigmas steps must be >= 1"));
    }
    let s = FlowSchedule {
        family: FlowFamily::Flux { shift },
        kind: ScheduleKind::Simple,
        steps: usize::try_from(steps).map_err(|_| Error::validation("steps usize overflow"))?,
    };
    s.sigmas()
}
