//! Finite scalar quantization (FSQ) projection post-processing and half-to-even rounding.

use candle_core::Tensor;
use num_traits::ToPrimitive;

use crate::error::{Error, Result};

/// Exact post-`tanh` scale factor applied before rounding in the FSQ codebook.
pub const FSQ_TANH_SCALE: f32 = 0.999_f32;

const FSQ_POWERS: [f32; 8] = [1.0, 3.0, 9.0, 27.0, 81.0, 243.0, 729.0, 2187.0];

/// Rounds `x` to nearest integer value with ties-to-even semantics.
pub fn round_ties_even(x: f32) -> f32 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let xf = f64::from(x);
    let fl = xf.floor();
    let diff = xf - fl;
    let r = if diff < 0.5 {
        fl
    } else if diff > 0.5 {
        fl + 1.0
    } else if (fl % 2.0) == 0.0 {
        fl
    } else {
        fl + 1.0
    };
    r.to_f32().unwrap_or(x)
}

/// Converts 8-dimensional pre-`tanh` projected rows into integer FSQ indices in `0..6561`.
pub fn fsq_indices_from_projected(rows: &[Vec<f32>]) -> Result<Vec<i64>> {
    let mut out = Vec::with_capacity(rows.len());
    for r in rows {
        if r.len() != 8 {
            return Err(Error::validation(
                "FSQ expects 8 projected channels per frame",
            ));
        }
        let mut sum = 0.0f32;
        for (k, &v) in r.iter().enumerate() {
            let h = v.tanh() * FSQ_TANH_SCALE;
            let q = round_ties_even(h) + 1.0;
            sum += q * FSQ_POWERS[k];
        }
        let idx = sum
            .to_i64()
            .ok_or_else(|| Error::validation("FSQ index f32 to i64 conversion failed"))?;
        if !(0..6561).contains(&idx) {
            return Err(Error::validation("FSQ index outside 0..6561 range"));
        }
        out.push(idx);
    }
    Ok(out)
}

pub(crate) fn quantize_project_down(
    hidden_tm: &Tensor,
    w: &Tensor,
    b: &Tensor,
) -> Result<Vec<i64>> {
    let d = hidden_tm.dims();
    if d.len() != 2 || w.dims() != [8, d[1]] {
        return Err(Error::validation("project_down shape mismatch"));
    }
    let proj = hidden_tm.matmul(&w.t()?)?.broadcast_add(b)?;
    let rows = proj.to_vec2::<f32>()?;
    fsq_indices_from_projected(&rows)
}
