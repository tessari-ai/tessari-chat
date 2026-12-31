//! `ffmpeg` rawvideo `rgb24` decode and single-frame extraction.

use std::path::{Path, PathBuf};
use std::process::Stdio;

use image::RgbImage;

use crate::cancel::CancelToken;
use crate::error::{Error, Result};

use super::argv::{
    build_ffmpeg_decode_argv, build_ffmpeg_extract_frame_argv, DEFAULT_MAX_RAW_BYTES,
};
use super::png::rgb_frame_from_bytes;
use super::runner::{ffmpeg_command, read_stdout_capped, spawn_managed};
use super::validate::{checked_raw_budget, validate_lattice_frames, validate_local_input_path};

/// Decoded video clip in packed RGB24 row-major byte order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedVideo {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Exact decoded frame count.
    pub frames: u32,
    /// Packed RGB24 bytes (`width * height * 3 * frames`).
    pub data: Vec<u8>,
}

/// Runs `decode_video_rgb` (decode video rgb) with typed inputs and `Result` error propagation.
pub fn decode_video_rgb(
    input: &Path,
    width: u32,
    height: u32,
    expected_frames: u32,
    allowed_roots: &[PathBuf],
    cancel: &CancelToken,
) -> Result<DecodedVideo> {
    cancel.check()?;
    validate_lattice_frames(expected_frames)?;
    let expected_bytes = checked_raw_budget(width, height, expected_frames, DEFAULT_MAX_RAW_BYTES)?;
    let canon = validate_local_input_path(input, allowed_roots)?;
    let args = build_ffmpeg_decode_argv(&canon, width, height, expected_frames)?;
    let mut cmd = ffmpeg_command();
    cmd.args(&args);
    let mut guard = spawn_managed(cmd, Stdio::null(), None)?;
    let data = read_stdout_capped(&mut guard, expected_bytes)?;
    if cancel.is_cancelled() {
        guard.kill_now();
        return Err(Error::Cancelled);
    }
    if data.len() != expected_bytes {
        guard.kill_now();
        return Err(Error::validation(format!(
            "decoded raw byte count {} != expected {expected_bytes} for {expected_frames} frames",
            data.len()
        )));
    }
    guard.wait_for_exit()?;
    Ok(DecodedVideo {
        width,
        height,
        frames: expected_frames,
        data,
    })
}

/// Extracts one frame at `frame_index` scaled to exact `width`/`height` under `allowed_roots`.
pub fn extract_frame(
    input: &Path,
    frame_index: u32,
    width: u32,
    height: u32,
    allowed_roots: &[PathBuf],
) -> Result<RgbImage> {
    let expected_bytes = checked_raw_budget(width, height, 1, DEFAULT_MAX_RAW_BYTES)?;
    let canon = validate_local_input_path(input, allowed_roots)?;
    let args = build_ffmpeg_extract_frame_argv(&canon, width, height, frame_index)?;
    let mut cmd = ffmpeg_command();
    cmd.args(&args);
    let mut guard = spawn_managed(cmd, Stdio::null(), None)?;
    let data = read_stdout_capped(&mut guard, expected_bytes)?;
    if data.len() != expected_bytes {
        guard.kill_now();
        return Err(Error::validation(format!(
            "extracted frame {frame_index} byte count {} != expected {expected_bytes}",
            data.len()
        )));
    }
    guard.wait_for_exit()?;
    rgb_frame_from_bytes(&data, width, height)
}

/// Probes video dimensions and extracts frame `frame_index` via the shared `extract_frame` implementation.
///
/// Input is validated as a canonical non-symlink file inside its canonical parent directory and decoded
/// by `ffmpeg` with direct argv and `-protocol_whitelist file` (no shell strings).
pub fn extract_video_frame(input: &Path, frame_index: u32) -> Result<RgbImage> {
    let parent = input
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let parent_canon = std::fs::canonicalize(parent)?;
    let roots = [parent_canon];
    let canon = validate_local_input_path(input, &roots)?;
    let pr = super::probe::probe_video(&canon, &roots)?;
    extract_frame(&canon, frame_index, pr.width, pr.height, &roots)
}
