//! Vision `pos_embed` interpolation and 2D rotary flat golden tests against HF transformers 5.2.

use candle_core::{Device, Tensor};
use serde::Deserialize;

use super::rope::{interpolated_pos_embeds, vision_rotary_flat};
use crate::error::{Error, Result};

#[derive(Debug, Deserialize)]
struct VisRopeFixture {
    hidden_size: usize,
    head_dim: usize,
    pos_table: Vec<Vec<f32>>,
    grid_thw: Vec<Vec<u32>>,
    expected_pos_embeds: Vec<Vec<f32>>,
    expected_rotary_flat: Vec<Vec<f32>>,
}

fn max_abs_diff_vec(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| f64::from((x - y).abs()))
        .fold(0.0f64, f64::max)
}

#[test]
fn vision_interpolated_pos_embeds_match_hf_golden_with_shift_control() -> Result<()> {
    let fx: VisRopeFixture =
        serde_json::from_str(include_str!("../fixtures/vision_unit_fixtures.json"))
            .map_err(|e| Error::validation(format!("parse vision fixture: {e}")))?;
    let grids: Vec<[u32; 3]> = fx
        .grid_thw
        .iter()
        .map(|g| {
            let a: [u32; 3] = g
                .clone()
                .try_into()
                .map_err(|_| Error::validation("grid len 3"))?;
            Ok(a)
        })
        .collect::<Result<Vec<_>>>()?;
    let h = fx.hidden_size;
    let flat_table: Vec<f32> = fx.pos_table.iter().flatten().copied().collect();
    let table_len = flat_table.len();
    let table = Tensor::from_vec(flat_table, (fx.pos_table.len(), h), &Device::Cpu)?;

    let got = interpolated_pos_embeds(&table, &grids, 2)?;
    let exp_flat: Vec<f32> = fx.expected_pos_embeds.iter().flatten().copied().collect();
    assert_eq!(
        got.dims(),
        &[fx.expected_pos_embeds.len(), h],
        "pos_embeds dims"
    );
    let got_vec = got.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(got_vec.len(), exp_flat.len());
    let d = max_abs_diff_vec(&got_vec, &exp_flat);
    assert!(d < 1e-5, "interpolated pos_embeds max diff {d} >= 1e-5");

    // Control arm: shifting pos_table by +0.5 shifts every interpolated row by +0.5 (bilinear weights sum to 1).
    let shifted = table.affine(1.0, 0.5)?;
    let got_shifted = interpolated_pos_embeds(&shifted, &grids, 2)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    for (&s, &base) in got_shifted.iter().zip(got_vec.iter()) {
        assert!(
            ((s - base) - 0.5).abs() < 1e-4,
            "expected +0.5 shift, got delta {}",
            s - base
        );
    }
    let _ = table_len;
    Ok(())
}

#[test]
fn vision_rotary_flat_matches_hf_golden() -> Result<()> {
    let fx: VisRopeFixture =
        serde_json::from_str(include_str!("../fixtures/vision_unit_fixtures.json"))
            .map_err(|e| Error::validation(format!("parse vision fixture: {e}")))?;
    let grids: Vec<[u32; 3]> = fx
        .grid_thw
        .iter()
        .map(|g| {
            let a: [u32; 3] = g
                .clone()
                .try_into()
                .map_err(|_| Error::validation("grid len 3"))?;
            Ok(a)
        })
        .collect::<Result<Vec<_>>>()?;
    let rot = vision_rotary_flat(&grids, 2, fx.head_dim, 10_000.0, &Device::Cpu)?;
    let exp_flat: Vec<f32> = fx.expected_rotary_flat.iter().flatten().copied().collect();
    assert_eq!(
        rot.dims(),
        &[fx.expected_rotary_flat.len(), fx.head_dim / 2],
        "rotary_flat dims"
    );
    let got_vec = rot.flatten_all()?.to_vec1::<f32>()?;
    let d = max_abs_diff_vec(&got_vec, &exp_flat);
    assert!(d < 1e-6, "vision rotary flat max diff {d} >= 1e-6");
    Ok(())
}
