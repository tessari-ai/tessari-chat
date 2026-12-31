//! VAE primitive math tests against reference numerical fixtures (with control arms).

use candle_core::{Device, Tensor};
use serde::Deserialize;

use super::blocks::{avg_down3d, dup_up3d};
use super::norm::rms_norm;
use crate::error::{Error, Result};

#[derive(Debug, Deserialize)]
struct RmsCase {
    input_shape: Vec<usize>,
    input: Vec<f32>,
    gamma_shape: Vec<usize>,
    gamma: Vec<f32>,
    output_shape: Vec<usize>,
    expected: Vec<f32>,
}

#[derive(Debug, Deserialize)]
struct ShapeCase {
    in_channels: usize,
    out_channels: usize,
    factor_t: usize,
    factor_s: usize,
    #[serde(default)]
    first_chunk: bool,
    input_shape: Vec<usize>,
    input: Vec<f32>,
    output_shape: Vec<usize>,
    expected: Vec<f32>,
}

#[derive(Debug, Deserialize)]
struct VaeMathFixtures {
    rms_5d: RmsCase,
    rms_4d: RmsCase,
    avg_down3d: Vec<ShapeCase>,
    dup_up3d: Vec<ShapeCase>,
}

fn load_math_fixtures() -> Result<VaeMathFixtures> {
    serde_json::from_str(include_str!("fixtures/vae_math_fixtures.json"))
        .map_err(|e| Error::validation(format!("vae_math_fixtures parse failed: {e}")))
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(Error::validation("max_abs_diff length mismatch"));
    }
    let mut m = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = f64::from((x - y).abs());
        if d > m {
            m = d;
        }
    }
    Ok(m)
}

#[test]
fn vae_avg_down3d_matches_reference_fixtures() -> Result<()> {
    let fx = load_math_fixtures()?;
    assert_eq!(fx.avg_down3d.len(), 3);
    for c in &fx.avg_down3d {
        assert_eq!(c.input_shape[1], c.in_channels);
        let x = Tensor::from_vec(c.input.clone(), c.input_shape.as_slice(), &Device::Cpu)?;
        let y = avg_down3d(&x, c.out_channels, c.factor_t, c.factor_s)?;
        assert_eq!(
            y.dims(),
            c.output_shape.as_slice(),
            "avg_down3d output dims"
        );
        let d = max_abs_diff(&y.flatten_all()?.to_vec1::<f32>()?, &c.expected)?;
        assert!(d < 1e-5, "avg_down3d max diff {d} >= 1e-5");
        let nx = x.affine(-1.0, 0.0)?;
        let ny = avg_down3d(&nx, c.out_channels, c.factor_t, c.factor_s)?;
        let control_d = max_abs_diff(&ny.flatten_all()?.to_vec1::<f32>()?, &c.expected)?;
        assert!(
            control_d > 1e-3,
            "control arm (-x) must differ: {control_d}"
        );
    }
    Ok(())
}

#[test]
fn vae_dup_up3d_matches_reference_fixtures() -> Result<()> {
    let fx = load_math_fixtures()?;
    assert_eq!(fx.dup_up3d.len(), 3);
    for c in &fx.dup_up3d {
        assert!(
            c.first_chunk,
            "dup_up3d fixtures must be first_chunk=true cases"
        );
        assert_eq!(c.input_shape[1], c.in_channels);
        let x = Tensor::from_vec(c.input.clone(), c.input_shape.as_slice(), &Device::Cpu)?;
        let y = dup_up3d(&x, c.out_channels, c.factor_t, c.factor_s, c.first_chunk)?;
        assert_eq!(y.dims(), c.output_shape.as_slice(), "dup_up3d output dims");
        let d = max_abs_diff(&y.flatten_all()?.to_vec1::<f32>()?, &c.expected)?;
        assert!(d < 1e-5, "dup_up3d max diff {d} >= 1e-5");
        let nx = x.affine(-1.0, 0.0)?;
        let ny = dup_up3d(&nx, c.out_channels, c.factor_t, c.factor_s, c.first_chunk)?;
        let control_d = max_abs_diff(&ny.flatten_all()?.to_vec1::<f32>()?, &c.expected)?;
        assert!(
            control_d > 1e-3,
            "control arm (-x) must differ: {control_d}"
        );
    }
    Ok(())
}

#[test]
fn vae_rms_norm_matches_reference_5d_and_4d() -> Result<()> {
    let fx = load_math_fixtures()?;
    for case in [&fx.rms_5d, &fx.rms_4d] {
        let x = Tensor::from_vec(
            case.input.clone(),
            case.input_shape.as_slice(),
            &Device::Cpu,
        )?;
        let g = Tensor::from_vec(
            case.gamma.clone(),
            case.gamma_shape.as_slice(),
            &Device::Cpu,
        )?;
        let y = rms_norm(&x, &g)?;
        assert_eq!(y.dims(), case.output_shape.as_slice());
        let d = max_abs_diff(&y.flatten_all()?.to_vec1::<f32>()?, &case.expected)?;
        assert!(d < 1e-5, "rms_norm max diff {d} >= 1e-5");
        assert!(
            case.gamma.iter().all(|g| (*g - 1.0).abs() < 1e-6),
            "reference RMS_norm gamma default is ones"
        );
        let two_g = Tensor::from_vec(
            vec![2.0f32; case.gamma.len()],
            case.gamma_shape.as_slice(),
            &Device::Cpu,
        )?;
        let y_two = rms_norm(&x, &two_g)?;
        let control_d = max_abs_diff(&y_two.flatten_all()?.to_vec1::<f32>()?, &case.expected)?;
        assert!(
            control_d > 1e-3,
            "gamma sensitivity control arm must differ: {control_d}"
        );
    }
    Ok(())
}
