//! Sinusoidal timestep projection input (`cos` first half, `sin` second half).

use candle_core::{Device, Tensor};
use num_traits::ToPrimitive;

use crate::error::{Error, Result};

/// Build `(rows, 256)` F32 sinusoidal embeddings for `[t, 0]` (`rows == 2`) or `[t]` (`rows == 1`) at raw scheduler `t`.
pub(crate) fn sinusoidal_time_embedding(
    timestep_raw: f64,
    rows: usize,
    device: &Device,
) -> Result<Tensor> {
    if rows != 1 && rows != 2 {
        return Err(Error::validation(
            "sinusoidal_time_embedding rows must be 1 or 2",
        ));
    }
    let half = 128usize;
    let mut out = Vec::with_capacity(rows * 2 * half);
    for r in 0..rows {
        let t = if r == 0 { timestep_raw } else { 0.0 };
        let mut row_angles = Vec::with_capacity(half);
        for k in 0..half {
            let kf = k.to_f64().ok_or_else(|| Error::validation("k f64"))?;
            let freq = (-10_000.0_f64.ln() * (kf / 128.0)).exp();
            row_angles.push(t * freq);
        }
        for a in &row_angles {
            out.push(
                a.cos()
                    .to_f32()
                    .ok_or_else(|| Error::validation("cos f32"))?,
            );
        }
        for a in &row_angles {
            out.push(
                a.sin()
                    .to_f32()
                    .ok_or_else(|| Error::validation("sin f32"))?,
            );
        }
    }
    Ok(Tensor::from_vec(out, (rows, 2 * half), &Device::Cpu)?.to_device(device)?)
}
