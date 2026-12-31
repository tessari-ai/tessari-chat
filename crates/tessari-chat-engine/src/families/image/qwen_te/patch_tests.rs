//! `build_patch_values` parity on sampled HF rows with perturbation control arm.

use image::RgbImage;
use serde::Deserialize;

use super::{build_patch_values, PreprocessedImages};
use crate::error::{Error, Result};

#[derive(Debug, Deserialize)]
struct ImageSpec {
    width: u32,
    height: u32,
    seed_id: u32,
}

#[derive(Debug, Deserialize)]
struct SampledRow {
    image_index: usize,
    global_row: usize,
    values: Vec<f32>,
}

#[derive(Debug, Deserialize)]
struct PatchCase {
    images: Vec<ImageSpec>,
    image_grid_thw: Vec<Vec<u32>>,
    sampled_pixel_rows: Vec<SampledRow>,
}

#[derive(Debug, Deserialize)]
struct ProcFile {
    cases: Vec<PatchCase>,
}

fn synth_rgb(w: u32, h: u32, seed_id: u32) -> Result<RgbImage> {
    let mut raw = Vec::new();
    let cap = u64::from(w)
        .checked_mul(u64::from(h))
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| Error::validation("synth image size overflow"))?;
    raw.reserve(usize::try_from(cap).map_err(|_| Error::validation("usize overflow"))?);
    for y in 0..h {
        for x in 0..w {
            for ch in 0..3u32 {
                let v = (x * 37 + y * 17 + ch * 53 + seed_id * 29 + (x * y) % 19) % 256;
                raw.push(u8::try_from(v).map_err(|_| Error::validation("byte fit"))?);
            }
        }
    }
    RgbImage::from_raw(w, h, raw)
        .ok_or_else(|| Error::validation("RgbImage from_raw size mismatch"))
}

fn row_slice(pre: &PreprocessedImages, global_row: usize) -> Result<&[f32]> {
    let start = global_row
        .checked_mul(pre.patch_dim)
        .ok_or_else(|| Error::validation("row start overflow"))?;
    let end = start
        .checked_add(pre.patch_dim)
        .ok_or_else(|| Error::validation("row end overflow"))?;
    pre.pixel_values
        .get(start..end)
        .ok_or_else(|| Error::validation(format!("patch row {global_row} out of bounds")))
}

fn max_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| f64::from((x - y).abs()))
        .fold(0.0f64, f64::max)
}

#[test]
fn te_patch_values_match_hf_sampled_rows_with_control_arm() -> Result<()> {
    let fx: ProcFile = serde_json::from_str(include_str!("fixtures/processor_fixtures.json"))
        .map_err(|e| Error::validation(format!("parse fixture: {e}")))?;
    let mut worst = 0.0f64;
    let mut total_checked = 0usize;
    for (ci, c) in fx.cases.iter().enumerate() {
        let imgs: Vec<RgbImage> = c
            .images
            .iter()
            .map(|s| synth_rgb(s.width, s.height, s.seed_id))
            .collect::<Result<Vec<_>>>()?;
        let pre = build_patch_values(&imgs)?;
        assert_eq!(pre.patch_dim, 1536);
        assert_eq!(pre.grid_thw.len(), c.image_grid_thw.len());
        for (got_g, exp_g) in pre.grid_thw.iter().zip(c.image_grid_thw.iter()) {
            assert_eq!(got_g.to_vec(), *exp_g, "grid_thw mismatch case {ci}");
        }
        if imgs.is_empty() {
            assert_eq!(pre.num_patches, 0);
            assert!(pre.pixel_values.is_empty());
            continue;
        }
        let expected_patches: usize = c
            .image_grid_thw
            .iter()
            .map(|g| (g[0] * g[1] * g[2]) as usize)
            .sum();
        assert_eq!(pre.num_patches, expected_patches);
        assert_eq!(pre.pixel_values.len(), expected_patches * pre.patch_dim);
        assert!(!c.sampled_pixel_rows.is_empty());
        for sr in &c.sampled_pixel_rows {
            assert_eq!(sr.values.len(), 1536);
            let got = row_slice(&pre, sr.global_row)?;
            let d = max_diff(got, &sr.values);
            worst = worst.max(d);
            assert!(
                d < 0.04,
                "case {ci} image {} global_row {} max diff {d} >= 0.04",
                sr.image_index,
                sr.global_row
            );
            let mut perturbed = sr.values.clone();
            perturbed[0] += 0.1;
            let control_d = max_diff(got, &perturbed);
            assert!(
                control_d > 0.05,
                "perturbation control arm must exceed 0.04 threshold, got {control_d}"
            );
            total_checked += 1;
        }
    }
    assert!(total_checked >= 32, "expected many sampled rows checked");
    println!("TE_PATCH_MAX_DIFF {worst:.6} over {total_checked} sampled rows");
    Ok(())
}
