//! Qwen3-VL image preprocessing math (`smart_resize`, banker's rounding and patch packing).

use image::RgbImage;
use num_traits::ToPrimitive;

use super::resize::bicubic_pillow_resize;
use crate::error::{Error, Result};

/// Spatial resize factor (`patch_size = 16` times `merge_size = 2`).
pub const TE_IMAGE_FACTOR: u32 = 32;
/// Minimum resized pixel count from `preprocessor_config.json` (`size.shortest_edge`).
pub const TE_MIN_PIXELS: u64 = 65_536;
/// Maximum resized pixel count from `preprocessor_config.json` (`size.longest_edge`).
pub const TE_MAX_PIXELS: u64 = 16_777_216;
/// Patch edge length (`patch_size = 16`).
pub const TE_PATCH_SIZE: u32 = 16;
/// Spatial merge block edge (`merge_size = 2`).
pub const TE_MERGE_SIZE: u32 = 2;

/// Result of packing condition RGB images into Qwen3-VL `pixel_values` and `image_grid_thw`.
#[derive(Clone, Debug, PartialEq)]
pub struct PreprocessedImages {
    /// Flat row-major `[num_patches, 1536]` values (`3 * 2 * 16 * 16` per patch).
    pub pixel_values: Vec<f32>,
    /// Number of patch rows in `pixel_values` (`sum(t*h*w)` across images).
    pub num_patches: usize,
    /// Flattened patch feature dimension (`3 * 2 * 16 * 16 = 1536`).
    pub patch_dim: usize,
    /// Per-image `[t, grid_h, grid_w]` grid dimensions (`grid_h = h_bar/16`, `grid_w = w_bar/16`).
    pub grid_thw: Vec<[u32; 3]>,
}

/// Round half to even (Python `round` semantics for finite floats).
pub fn py_round_ties_even(x: f64) -> f64 {
    x.round_ties_even()
}

fn u64_to_f64(v: u64) -> Result<f64> {
    v.to_f64()
        .ok_or_else(|| Error::validation("u64 to f64 overflow"))
}

/// Compute `(width_bar, height_bar)` after Qwen-VL `smart_resize` rules.
///
/// Refuses non-positive dimensions/factor or aspect ratio strictly greater than 200 with `Error::Validation`.
pub fn smart_resize(
    height: u32,
    width: u32,
    factor: u32,
    min_pixels: u64,
    max_pixels: u64,
) -> Result<(u32, u32)> {
    if height == 0 || width == 0 || factor == 0 {
        return Err(Error::validation(
            "smart_resize height, width and factor must all be positive",
        ));
    }
    let fh = f64::from(height);
    let fw = f64::from(width);
    let aspect = fh.max(fw) / fh.min(fw);
    if aspect > 200.0 {
        return Err(Error::validation(format!(
            "smart_resize absolute aspect ratio must be <= 200, got {aspect}"
        )));
    }
    let f = f64::from(factor);
    let mut h_bar = py_round_ties_even(fh / f) * f;
    let mut w_bar = py_round_ties_even(fw / f) * f;
    let area = fh * fw;
    let min_p = u64_to_f64(min_pixels)?;
    let max_p = u64_to_f64(max_pixels)?;
    if h_bar * w_bar > max_p {
        let beta = (area / max_p).sqrt();
        h_bar = ((fh / beta / f).floor() * f).max(f);
        w_bar = ((fw / beta / f).floor() * f).max(f);
    } else if h_bar * w_bar < min_p {
        let beta = (min_p / area).sqrt();
        h_bar = (fh * beta / f).ceil() * f;
        w_bar = (fw * beta / f).ceil() * f;
    }
    let w_out = w_bar
        .to_u32()
        .filter(|&v| v > 0)
        .ok_or_else(|| Error::validation("smart_resize width_bar conversion out of range"))?;
    let h_out = h_bar
        .to_u32()
        .filter(|&v| v > 0)
        .ok_or_else(|| Error::validation("smart_resize height_bar conversion out of range"))?;
    Ok((w_out, h_out))
}

/// Pack `images` into normalized `pixel_values` (`(v/255 - 0.5)/0.5`) and per-image `grid_thw`.
///
/// Order matches HF `view` + `permute(0,1,4,7,5,8,3,2,6,9)` exactly:
/// outer `(gt, gh_blk, gw_blk, mh, mw)` and inner `(c, tp, ph, pw)` (`temporal_patch_size = 2` repeats frame).
pub fn build_patch_values(images: &[RgbImage]) -> Result<PreprocessedImages> {
    let p = usize::try_from(TE_PATCH_SIZE).map_err(|_| Error::validation("patch size usize"))?;
    let m = usize::try_from(TE_MERGE_SIZE).map_err(|_| Error::validation("merge size usize"))?;
    let patch_dim = 3usize
        .checked_mul(2)
        .and_then(|v| v.checked_mul(p).and_then(|x| x.checked_mul(p)))
        .ok_or_else(|| Error::validation("patch_dim overflow"))?;
    if patch_dim != 1536 || m != 2 {
        return Err(Error::validation(
            "Qwen3-VL patch geometry must be 3x2x16x16 merge=2",
        ));
    }

    let mut pixel_values: Vec<f32> = Vec::new();
    let mut grid_thw: Vec<[u32; 3]> = Vec::with_capacity(images.len());
    let merge_u32 = TE_MERGE_SIZE;
    let patch_u32 = TE_PATCH_SIZE;
    let factor_u32 = TE_IMAGE_FACTOR;

    for img in images {
        let (width, height) = img.dimensions();
        let (w_bar, h_bar) = smart_resize(height, width, factor_u32, TE_MIN_PIXELS, TE_MAX_PIXELS)?;
        let resized = bicubic_pillow_resize(img, w_bar, h_bar)?;
        let grid_h = h_bar / patch_u32;
        let grid_w = w_bar / patch_u32;
        if !grid_h.is_multiple_of(merge_u32) || !grid_w.is_multiple_of(merge_u32) {
            return Err(Error::validation(
                "resized grid_h/grid_w must be divisible by merge_size",
            ));
        }
        grid_thw.push([1u32, grid_h, grid_w]);
        let stride_merge = merge_u32
            .checked_mul(patch_u32)
            .ok_or_else(|| Error::validation("merge stride overflow"))?;

        for gh_blk in 0..(grid_h / merge_u32) {
            for gw_blk in 0..(grid_w / merge_u32) {
                for mh in 0..merge_u32 {
                    for mw in 0..merge_u32 {
                        let mh_off = mh
                            .checked_mul(patch_u32)
                            .ok_or_else(|| Error::validation("mh offset overflow"))?;
                        let mw_off = mw
                            .checked_mul(patch_u32)
                            .ok_or_else(|| Error::validation("mw offset overflow"))?;
                        let base_y = gh_blk
                            .checked_mul(stride_merge)
                            .and_then(|v| v.checked_add(mh_off))
                            .ok_or_else(|| Error::validation("patch base_y overflow"))?;
                        let base_x = gw_blk
                            .checked_mul(stride_merge)
                            .and_then(|v| v.checked_add(mw_off))
                            .ok_or_else(|| Error::validation("patch base_x overflow"))?;
                        for c in 0..3usize {
                            for _tp in 0..2usize {
                                for ph in 0..patch_u32 {
                                    for pw in 0..patch_u32 {
                                        let py = base_y
                                            .checked_add(ph)
                                            .ok_or_else(|| Error::validation("py overflow"))?;
                                        let px = base_x
                                            .checked_add(pw)
                                            .ok_or_else(|| Error::validation("px overflow"))?;
                                        let byte = resized.get_pixel(px, py)[c];
                                        let v = f32::from(byte) / 255.0f32;
                                        pixel_values.push((v - 0.5f32) / 0.5f32);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let total_patches_u64: u64 = grid_thw
        .iter()
        .map(|g| u64::from(g[0]) * u64::from(g[1]) * u64::from(g[2]))
        .sum();
    let num_patches =
        usize::try_from(total_patches_u64).map_err(|_| Error::validation("num_patches usize"))?;
    let expected_len = num_patches
        .checked_mul(patch_dim)
        .ok_or_else(|| Error::validation("pixel_values length overflow"))?;
    if pixel_values.len() != expected_len || patch_dim != 1536 {
        return Err(Error::validation(format!(
            "packed pixel_values length {} != num_patches {} * 1536",
            pixel_values.len(),
            num_patches
        )));
    }

    Ok(PreprocessedImages {
        pixel_values,
        num_patches,
        patch_dim,
        grid_thw,
    })
}
