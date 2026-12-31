//! Pure argument-vector builders and MP4 codec value types before process spawn.

use std::ffi::OsString;
use std::path::Path;

use crate::error::{Error, Result};

use super::validate::{checked_raw_budget, reject_protocol_text};

/// Fixed local `ffmpeg` binary path (never a shell command string).
pub const FFMPEG_BIN: &str = "/opt/homebrew/bin/ffmpeg";
/// Fixed local `ffprobe` binary path (never a shell command string).
pub const FFPROBE_BIN: &str = "/opt/homebrew/bin/ffprobe";
/// Default 512 MiB decoded raw RGB byte budget cap before spawn.
pub const DEFAULT_MAX_RAW_BYTES: usize = 512 * 1024 * 1024;

/// MP4 video codec selection from locally probed encoders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mp4Codec {
    /// H.264 `libx264` encoder.
    Libx264,
    /// MPEG-4 Part 2 `mpeg4` fallback encoder.
    Mpeg4,
}

impl Mp4Codec {
    pub(crate) fn program_arg(self) -> &'static str {
        match self {
            Self::Libx264 => "libx264",
            Self::Mpeg4 => "mpeg4",
        }
    }
}

fn os_vec(items: &[&str]) -> Vec<OsString> {
    items.iter().map(OsString::from).collect()
}

fn validate_input_arg(input: &Path) -> Result<()> {
    let s = input
        .to_str()
        .ok_or_else(|| Error::validation("input path must be valid UTF-8"))?;
    reject_protocol_text(s)
}

fn validate_output_arg(output: &Path) -> Result<()> {
    let s = output
        .to_str()
        .ok_or_else(|| Error::validation("output path must be valid UTF-8"))?;
    reject_protocol_text(s)
}

fn validate_dims_fps_frames(width: u32, height: u32, fps: u32, frames: u32) -> Result<()> {
    if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(Error::validation("width/height must be positive and even"));
    }
    if fps == 0 || fps > 120 {
        return Err(Error::validation("fps must be in 1..=120"));
    }
    if frames == 0 {
        return Err(Error::validation("frame count must be positive"));
    }
    checked_raw_budget(width, height, frames, DEFAULT_MAX_RAW_BYTES)?;
    Ok(())
}

pub(crate) fn build_ffprobe_argv(input: &Path) -> Result<Vec<OsString>> {
    validate_input_arg(input)?;
    let mut out = os_vec(&[
        "-v",
        "error",
        "-protocol_whitelist",
        "file",
        "-count_frames",
        "-show_entries",
        "stream=width,height,avg_frame_rate,nb_read_frames,r_frame_rate",
        "-of",
        "json",
    ]);
    out.push(input.as_os_str().to_os_string());
    Ok(out)
}

pub(crate) fn build_ffmpeg_decode_argv(
    input: &Path,
    width: u32,
    height: u32,
    frames: u32,
) -> Result<Vec<OsString>> {
    validate_input_arg(input)?;
    super::validate::validate_lattice_frames(frames)?;
    checked_raw_budget(width, height, frames, DEFAULT_MAX_RAW_BYTES)?;
    let mut out = os_vec(&[
        "-v",
        "error",
        "-nostdin",
        "-protocol_whitelist",
        "file",
        "-i",
    ]);
    out.push(input.as_os_str().to_os_string());
    out.extend(os_vec(&[
        "-vf",
        &format!("scale={width}:{height}:flags=bilinear"),
        "-frames:v",
        &frames.to_string(),
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]));
    Ok(out)
}

pub(crate) fn build_ffmpeg_extract_frame_argv(
    input: &Path,
    width: u32,
    height: u32,
    frame_index: u32,
) -> Result<Vec<OsString>> {
    validate_input_arg(input)?;
    checked_raw_budget(width, height, 1, DEFAULT_MAX_RAW_BYTES)?;
    let mut out = os_vec(&[
        "-v",
        "error",
        "-nostdin",
        "-protocol_whitelist",
        "file",
        "-i",
    ]);
    out.push(input.as_os_str().to_os_string());
    out.extend(os_vec(&[
        "-vf",
        &format!("select=eq(n\\,{frame_index}),scale={width}:{height}:flags=bilinear"),
        "-fps_mode",
        "passthrough",
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]));
    Ok(out)
}

pub(crate) fn build_ffmpeg_encode_mp4_argv(
    output: &Path,
    width: u32,
    height: u32,
    fps: u32,
    frames: u32,
    codec: Mp4Codec,
) -> Result<Vec<OsString>> {
    validate_output_arg(output)?;
    validate_dims_fps_frames(width, height, fps, frames)?;
    let mut out = os_vec(&[
        "-y",
        "-nostdin",
        "-v",
        "error",
        "-protocol_whitelist",
        "file,pipe",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        &format!("{width}x{height}"),
        "-r",
        &fps.to_string(),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        codec.program_arg(),
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        "-movflags",
        "+faststart",
        "-frames:v",
        &frames.to_string(),
        "-f",
        "mp4",
    ]);
    out.push(output.as_os_str().to_os_string());
    Ok(out)
}

pub(crate) fn build_ffmpeg_encode_webm_argv(
    output: &Path,
    width: u32,
    height: u32,
    fps: u32,
    frames: u32,
) -> Result<Vec<OsString>> {
    validate_output_arg(output)?;
    validate_dims_fps_frames(width, height, fps, frames)?;
    let mut out = os_vec(&[
        "-y",
        "-nostdin",
        "-v",
        "error",
        "-protocol_whitelist",
        "file,pipe",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        &format!("{width}x{height}"),
        "-r",
        &fps.to_string(),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libvpx-vp9",
        "-pix_fmt",
        "yuv420p",
        "-b:v",
        "0",
        "-crf",
        "24",
        "-deadline",
        "realtime",
        "-cpu-used",
        "8",
        "-frames:v",
        &frames.to_string(),
        "-f",
        "webm",
    ]);
    out.push(output.as_os_str().to_os_string());
    Ok(out)
}
