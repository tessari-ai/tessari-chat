//! Bounded `image` decoding with explicit pixel/allocation limits and white alpha compositing.

use std::path::Path;

use image::{DynamicImage, RgbImage, RgbaImage};

use crate::error::{Error, Result};

/// Default maximum width and height accepted for decoded input images (`16384` px).
pub const DEFAULT_MAX_DIM: u32 = 16_384;
/// Default maximum decoder allocation budget in bytes (`512 MiB`).
pub const DEFAULT_MAX_ALLOC_BYTES: u64 = 512 * 1024 * 1024;

/// Decode an image from `path` under default safety limits (`16384` px, `512 MiB`).
pub fn decode_image_bounded(path: &Path) -> Result<DynamicImage> {
    decode_image_with_limits(path, DEFAULT_MAX_DIM, DEFAULT_MAX_ALLOC_BYTES)
}

/// Decode an image from `path` under explicit `ImageReader` limits (`Limits`).
pub fn decode_image_with_limits(
    path: &Path,
    max_dim: u32,
    max_alloc_bytes: u64,
) -> Result<DynamicImage> {
    let reader = image::ImageReader::open(path)?;
    let mut reader = reader.with_guessed_format()?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(max_dim);
    limits.max_image_height = Some(max_dim);
    limits.max_alloc = Some(max_alloc_bytes);
    reader.limits(limits);
    reader.decode().map_err(|e| {
        Error::validation(format!(
            "bounded image decode refused or failed for {}: {e}",
            path.display()
        ))
    })
}

/// Composite RGBA image over opaque white `(255, 255, 255)` (checkpoint vision convention).
pub fn rgba_to_white_rgb(rgba: &RgbaImage) -> Result<RgbImage> {
    let (w, h) = rgba.dimensions();
    let cap = u64::from(w)
        .checked_mul(u64::from(h))
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| Error::validation("RGBA image byte capacity overflow"))?;
    let mut out = Vec::with_capacity(
        usize::try_from(cap).map_err(|_| Error::validation("RGBA capacity usize overflow"))?,
    );
    for p in rgba.pixels() {
        let a = u32::from(p[3]);
        let inv = 255u32.saturating_sub(a);
        for c in 0..3 {
            let fg = u32::from(p[c]).saturating_mul(a);
            let bg = 255u32.saturating_mul(inv);
            let blended = fg.saturating_add(bg).saturating_add(127) / 255;
            out.push(
                u8::try_from(blended)
                    .map_err(|_| Error::validation("alpha blend u8 conversion failed"))?,
            );
        }
    }
    RgbImage::from_raw(w, h, out)
        .ok_or_else(|| Error::validation("from_raw size mismatch on composited RGB"))
}

/// Decode an image path with limits and return RGB flattened over white (for vision encoder).
pub fn decode_rgb_white_composited(path: &Path) -> Result<RgbImage> {
    let dyn_img = decode_image_bounded(path)?;
    if dyn_img.color().has_alpha() {
        Ok(rgba_to_white_rgb(&dyn_img.to_rgba8())?)
    } else {
        Ok(dyn_img.to_rgb8())
    }
}
