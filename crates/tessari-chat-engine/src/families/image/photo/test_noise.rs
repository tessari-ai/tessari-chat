//! Tests for seeded Gaussian initial noise and flow sigma schedule wrapper.

use candle_core::{DType, Device};
use num_traits::ToPrimitive;

use super::noise::{flow_sigmas, initial_target_latents};
use crate::error::{Error, Result};

#[test]
fn initial_latents_seeded_deterministic_shape_and_stats() -> Result<()> {
    let dev = Device::Cpu;
    let a = initial_target_latents(777, 64, 64, &dev)?;
    let b = initial_target_latents(777, 64, 64, &dev)?;
    let c = initial_target_latents(778, 64, 64, &dev)?;
    assert_eq!(a.dims(), &[64usize, 64usize]);
    let av = a.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
    let bv = b.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
    let cv = c.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
    let diff_same = av
        .iter()
        .zip(bv.iter())
        .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()));
    let diff_seed = av
        .iter()
        .zip(cv.iter())
        .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()));
    assert_eq!(diff_same, 0.0, "same seed must reproduce identical noise");
    assert!(diff_seed > 0.05, "different seed must change noise");

    let n = av
        .len()
        .to_f64()
        .ok_or_else(|| Error::validation("n f64"))?;
    let mean = av.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = av
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / n;
    assert!(mean.abs() < 0.08, "noise mean {mean} too far from 0");
    assert!(
        (var.sqrt() - 1.0).abs() < 0.15,
        "noise std {} too far from 1",
        var.sqrt()
    );
    assert!(initial_target_latents(1, 0, 64, &dev).is_err());
    Ok(())
}

#[test]
fn flow_sigmas_simple_flux_length_monotonic_and_zero_steps_refused() -> Result<()> {
    let s = flow_sigmas(1.15, 8)?;
    assert_eq!(s.len(), 9);
    assert_eq!(s.last().copied(), Some(0.0));
    assert!(s[0] > 0.5 && s[0] <= 1.0);
    for w in s.windows(2) {
        assert!(w[0] >= w[1], "sigmas must be non-increasing: {s:?}");
    }
    assert!(flow_sigmas(1.15, 0).is_err(), "steps=0 must be refused");
    Ok(())
}
