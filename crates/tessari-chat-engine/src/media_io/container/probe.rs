//! Typed `ffprobe` container inspection into `VideoProbe`.

use std::path::{Path, PathBuf};
use std::process::Stdio;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

use super::argv::build_ffprobe_argv;
use super::runner::{ffprobe_command, read_stdout_capped, spawn_managed};
use super::validate::validate_local_input_path;

const MAX_PROBE_JSON_BYTES: usize = 4 * 1024 * 1024;

/// Typed container stream summary parsed from `ffprobe` JSON output.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VideoProbe {
    /// Decoded stream width in pixels.
    pub width: u32,
    /// Decoded stream height in pixels.
    pub height: u32,
    /// Rational average frame rate string (for example `"16/1"`).
    pub avg_frame_rate: String,
    /// Rational base frame rate string reported by container.
    pub r_frame_rate: String,
    /// Exact decoded frame count from `-count_frames` (`nb_read_frames`).
    pub nb_read_frames: u32,
    /// Average frame rate as numeric ratio (`avg_frame_rate_num / den`).
    pub fps: f64,
}

#[derive(Deserialize)]
struct RawProbe {
    streams: Vec<RawStream>,
}

#[derive(Deserialize)]
struct RawStream {
    width: Option<u32>,
    height: Option<u32>,
    avg_frame_rate: Option<String>,
    r_frame_rate: Option<String>,
    nb_read_frames: Option<String>,
}

pub(crate) fn parse_frame_rate(text: &str) -> Result<f64> {
    let (num_s, den_s) = text
        .trim()
        .split_once('/')
        .ok_or_else(|| Error::validation(format!("frame rate must be num/den, got `{text}`")))?;
    let num = num_s
        .parse::<u32>()
        .map_err(|_| Error::validation(format!("invalid frame rate numerator in `{text}`")))?;
    let den = den_s
        .parse::<u32>()
        .map_err(|_| Error::validation(format!("invalid frame rate denominator in `{text}`")))?;
    if num == 0 || den == 0 {
        return Err(Error::validation(format!(
            "frame rate numerator and denominator must be positive: `{text}`"
        )));
    }
    Ok(f64::from(num) / f64::from(den))
}

pub(crate) fn parse_probe_json(text: &str) -> Result<VideoProbe> {
    if text.len() > MAX_PROBE_JSON_BYTES {
        return Err(Error::validation("probe JSON exceeds byte cap"));
    }
    let raw: RawProbe = serde_json::from_str(text)
        .map_err(|e| Error::validation(format!("ffprobe JSON parse failed: {e}")))?;
    let st = raw
        .streams
        .into_iter()
        .next()
        .ok_or_else(|| Error::validation("ffprobe JSON contains no streams"))?;
    let width = st
        .width
        .filter(|w| *w > 0)
        .ok_or_else(|| Error::validation("ffprobe stream width missing or zero"))?;
    let height = st
        .height
        .filter(|h| *h > 0)
        .ok_or_else(|| Error::validation("ffprobe stream height missing or zero"))?;
    let avg_frame_rate = st
        .avg_frame_rate
        .ok_or_else(|| Error::validation("ffprobe avg_frame_rate missing"))?;
    let r_frame_rate = st
        .r_frame_rate
        .ok_or_else(|| Error::validation("ffprobe r_frame_rate missing"))?;
    let nb_str = st
        .nb_read_frames
        .ok_or_else(|| Error::validation("ffprobe nb_read_frames missing"))?;
    let nb_read_frames = nb_str
        .parse::<u32>()
        .map_err(|_| Error::validation(format!("invalid nb_read_frames `{nb_str}`")))?;
    let fps = parse_frame_rate(&avg_frame_rate)?;
    Ok(VideoProbe {
        width,
        height,
        avg_frame_rate,
        r_frame_rate,
        nb_read_frames,
        fps,
    })
}

/// Runs `probe_video` (probe video) with typed inputs and `Result` error propagation.
pub fn probe_video(path: &Path, allowed_roots: &[PathBuf]) -> Result<VideoProbe> {
    let canon = validate_local_input_path(path, allowed_roots)?;
    let args = build_ffprobe_argv(&canon)?;
    let mut cmd = ffprobe_command();
    cmd.args(&args);
    let mut guard = spawn_managed(cmd, Stdio::null(), None)?;
    let out = read_stdout_capped(&mut guard, MAX_PROBE_JSON_BYTES)?;
    if out.len() > MAX_PROBE_JSON_BYTES {
        guard.kill_now();
        return Err(Error::validation("ffprobe output exceeded JSON byte cap"));
    }
    guard.wait_for_exit()?;
    let text = std::str::from_utf8(&out)
        .map_err(|e| Error::validation(format!("ffprobe JSON is not valid UTF-8: {e}")))?;
    parse_probe_json(text)
}
