//! Poster and thumbnail PNG helpers built on decoded container RGB frames.

use std::io::Cursor;
use std::path::{Path, PathBuf};

use image::{imageops, RgbImage};

use crate::error::{Error, Result};

use super::decode::extract_frame;
use super::validate::{checked_raw_frame_bytes, validate_local_output_path};

/// Runs `rgb_frame_from_bytes` (rgb frame from bytes) with typed inputs and `Result` error propagation.
pub fn rgb_frame_from_bytes(data: &[u8], width: u32, height: u32) -> Result<RgbImage> {
    let expected = checked_raw_frame_bytes(width, height)?;
    if data.len() != expected {
        return Err(Error::validation(format!(
            "rgb buffer byte length {} != expected {expected}",
            data.len()
        )));
    }
    RgbImage::from_raw(width, height, data.to_vec())
        .ok_or_else(|| Error::validation("RgbImage buffer construction failed"))
}

fn encode_rgb_png_bytes(rgb: &RgbImage) -> Result<Vec<u8>> {
    let (w, h) = rgb.dimensions();
    if w == 0 || h == 0 {
        return Err(Error::validation("cannot encode empty PNG image"));
    }
    let mut cursor = Cursor::new(Vec::new());
    {
        let mut encoder = png::Encoder::new(&mut cursor, w, h);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|e| Error::validation(format!("png header encode failed: {e}")))?;
        writer
            .write_image_data(rgb.as_raw())
            .map_err(|e| Error::validation(format!("png pixel encode failed: {e}")))?;
        writer
            .finish()
            .map_err(|e| Error::validation(format!("png finish failed: {e}")))?;
    }
    Ok(cursor.into_inner())
}

/// Runs `write_rgb_png` (write rgb png) with typed inputs and `Result` error propagation.
pub fn write_rgb_png(rgb: &RgbImage, path: &Path, allowed_roots: &[PathBuf]) -> Result<PathBuf> {
    let dest = validate_local_output_path(path, None, allowed_roots)?;
    let ext = dest.extension().and_then(|e| e.to_str()).unwrap_or("");
    if !ext.eq_ignore_ascii_case("png") {
        return Err(Error::validation(
            "poster/thumbnail output path must end in .png",
        ));
    }
    let bytes = encode_rgb_png_bytes(rgb)?;
    let staging = dest.with_extension(format!("partial-{}.png", std::process::id()));
    std::fs::write(&staging, &bytes)?;
    match std::fs::rename(&staging, &dest) {
        Ok(()) => Ok(dest),
        Err(e) => {
            let _ = std::fs::remove_file(&staging);
            Err(Error::Io(e))
        }
    }
}

/// Runs `save_poster_and_thumb` (save poster and thumb) with typed inputs and `Result` error propagation.
pub fn save_poster_and_thumb(
    video: &Path,
    poster_path: &Path,
    thumb_path: &Path,
    width: u32,
    height: u32,
    allowed_roots: &[PathBuf],
) -> Result<(PathBuf, PathBuf)> {
    let rgb = extract_frame(video, 0, width, height, allowed_roots)?;
    write_poster_and_thumb_from_frame(&rgb, poster_path, thumb_path, allowed_roots)
}

/// Runs `write_poster_and_thumb_from_frame` (write poster and thumb from frame) with typed inputs and `Result` error propagation.
pub fn write_poster_and_thumb_from_frame(
    frame: &RgbImage,
    poster_path: &Path,
    thumb_path: &Path,
    allowed_roots: &[PathBuf],
) -> Result<(PathBuf, PathBuf)> {
    if poster_path == thumb_path {
        return Err(Error::validation("poster and thumbnail paths must differ"));
    }
    let p = write_rgb_png(frame, poster_path, allowed_roots)?;
    let thumb_img: RgbImage = imageops::thumbnail(frame, 256, 256);
    match write_rgb_png(&thumb_img, thumb_path, allowed_roots) {
        Ok(t) => Ok((p, t)),
        Err(e) => {
            let _ = std::fs::remove_file(&p);
            Err(e)
        }
    }
}
