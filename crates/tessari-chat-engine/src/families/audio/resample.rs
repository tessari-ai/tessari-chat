//! Linear audio resampling with deterministic output length.

use num_traits::ToPrimitive;

use crate::error::{Error, Result};

/// Resamples mono PCM from `src_sr` to `dst_sr` with piecewise-linear interpolation.
///
/// Output sample count is `floor(input_len * dst_sr / src_sr)`. Returns a validation
/// error when either sample rate is zero.
pub fn resample_linear(samples: &[f32], src_sr: u32, dst_sr: u32) -> Result<Vec<f32>> {
    if src_sr == 0 || dst_sr == 0 {
        return Err(Error::validation("resample sample rates must be positive"));
    }
    if samples.is_empty() {
        return Ok(Vec::new());
    }
    if src_sr == dst_sr {
        return Ok(samples.to_vec());
    }

    let n_in = samples.len();
    let out_u64 = u64::try_from(n_in)
        .map_err(|_| Error::validation("input sample count exceeds u64"))?
        .checked_mul(u64::from(dst_sr))
        .ok_or_else(|| Error::validation("resample output length overflow"))?
        / u64::from(src_sr);
    let out_len = usize::try_from(out_u64)
        .map_err(|_| Error::validation("resample output length exceeds usize"))?;

    let ratio = f64::from(src_sr) / f64::from(dst_sr);
    let last_idx = n_in.saturating_sub(1);
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i
            .to_f64()
            .ok_or_else(|| Error::validation("index f64 overflow"))?
            * ratio;
        let base = pos.floor();
        let idx0 = base
            .to_usize()
            .ok_or_else(|| Error::validation("position conversion"))?
            .min(last_idx);
        let idx1 = idx0.saturating_add(1).min(last_idx);
        let frac = pos - base;
        let s0 = f64::from(samples[idx0]);
        let s1 = f64::from(samples[idx1]);
        let y = s0 + frac * (s1 - s0);
        out.push(
            y.to_f32()
                .ok_or_else(|| Error::validation("sample f32 overflow"))?,
        );
    }
    Ok(out)
}
