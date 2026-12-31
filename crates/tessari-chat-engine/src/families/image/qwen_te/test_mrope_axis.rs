//! Direct axis-index and non-uniform position mRoPE checks (no histogram or equal-axis absorbers).

use candle_core::Device;
use num_traits::ToPrimitive;

use super::position::mrope_pair_axis;
use super::text_rope_cos_sin;
use crate::error::{Error, Result};

#[test]
fn mrope_axis_mapping_and_nonuniform_cos_sin_exact_against_literal_axes() -> Result<()> {
    let section = [24usize, 20, 20];
    let expected_axes = [0usize, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2];
    for (k, &want_axis) in expected_axes.iter().enumerate() {
        assert_eq!(
            mrope_pair_axis(k, section),
            want_axis,
            "mrope pair {k} must use literal axis {want_axis}, not permuted residue axis"
        );
    }

    // Distinct axis position values so T != H != W on every sampled token row.
    let pos = vec![
        vec![10i64, 20i64],
        vec![100i64, 200i64],
        vec![1000i64, 2000i64],
    ];
    let seq = 2usize;
    let head_dim = 128usize;
    let theta = 10_000.0_f64;
    let scaling = 1.25_f64;
    let (cos, sin) = text_rope_cos_sin(&pos, seq, head_dim, theta, section, scaling, &Device::Cpu)?;
    let cos_rows = cos.reshape((seq, 64usize))?.to_vec2::<f32>()?;
    let sin_rows = sin.reshape((seq, 64usize))?.to_vec2::<f32>()?;
    let scale_f32 = scaling
        .to_f32()
        .ok_or_else(|| Error::validation("scaling to f32"))?;
    let head_f = head_dim
        .to_f64()
        .ok_or_else(|| Error::validation("head_dim to f64"))?;

    for row in 0..seq {
        for k in 0..16usize {
            let axis_idx = k % 3;
            // Hardcoded literal axis selection (0=T, 1=H, 2=W), independent of SUT selector.
            let p = match axis_idx {
                0 => pos[0][row],
                1 => pos[1][row],
                _ => pos[2][row],
            };
            let p_f = p.to_f64().ok_or_else(|| Error::validation("p to f64"))?;
            let k_f = k.to_f64().ok_or_else(|| Error::validation("k to f64"))?;
            let inv_freq = 1.0 / theta.powf(2.0 * k_f / head_f);
            let angle = p_f * inv_freq;
            let angle_f32 = angle
                .to_f32()
                .ok_or_else(|| Error::validation("angle to f32"))?;
            let want_cos = angle_f32.cos() * scale_f32;
            let want_sin = angle_f32.sin() * scale_f32;
            let dc = (cos_rows[row][k] - want_cos).abs();
            let ds = (sin_rows[row][k] - want_sin).abs();
            assert!(
                dc < 1e-5 && ds < 1e-5,
                "mRoPE nonuniform row {row} pair {k} (expected axis {axis_idx}) mismatch: dc={dc} ds={ds}"
            );
        }
    }
    Ok(())
}
