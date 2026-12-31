//! Shared `ffprobe` JSON and RGB interframe checks for Wan T2V smoke tests.

use std::path::Path;
use std::process::Command;

use serde_json::Value;

use crate::error::{Error, Result};
use crate::media_io::container::FFPROBE_BIN;

pub(crate) fn run_ffprobe_json(video: &Path) -> Result<(String, Value)> {
    let out = Command::new(FFPROBE_BIN)
        .args([
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-count_frames",
            "-show_entries",
            "stream=width,height,avg_frame_rate,nb_read_frames",
            "-of",
            "json",
        ])
        .arg(video)
        .output()
        .map_err(|e| Error::validation(format!("ffprobe spawn failed: {e}")))?;
    if !out.status.success() {
        return Err(Error::validation(format!(
            "ffprobe failed for {}: {}",
            video.display(),
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    let text = String::from_utf8(out.stdout)
        .map_err(|e| Error::validation(format!("ffprobe utf8 failed: {e}")))?;
    let v: Value = serde_json::from_str(&text)
        .map_err(|e| Error::validation(format!("ffprobe json parse failed: {e}")))?;
    Ok((text, v))
}

pub(crate) fn check_probe_dims_frames_fps(
    v: &Value,
    expect_w: u64,
    expect_h: u64,
    expect_frames: u64,
) -> Result<()> {
    let s0 = v
        .get("streams")
        .and_then(|s| s.get(0))
        .ok_or_else(|| Error::validation("ffprobe streams[0] missing"))?;
    let w = s0.get("width").and_then(Value::as_u64).unwrap_or(0);
    let h = s0.get("height").and_then(Value::as_u64).unwrap_or(0);
    let nb: u64 = s0
        .get("nb_read_frames")
        .and_then(Value::as_str)
        .and_then(|x| x.parse().ok())
        .unwrap_or(0);
    if w != expect_w || h != expect_h || nb != expect_frames {
        return Err(Error::validation(format!(
            "ffprobe dims/frames mismatch: w={w} h={h} nb={nb}"
        )));
    }
    let rate = s0
        .get("avg_frame_rate")
        .and_then(Value::as_str)
        .unwrap_or("");
    let (ns, ds) = rate
        .split_once('/')
        .ok_or_else(|| Error::validation(format!("fps not rational: {rate}")))?;
    let num: u64 = ns
        .parse()
        .map_err(|_| Error::validation("fps numerator parse failed"))?;
    let den: u64 = ds
        .parse()
        .map_err(|_| Error::validation("fps denominator parse failed"))?;
    if num
        != den
            .checked_mul(16)
            .ok_or_else(|| Error::validation("fps mul overflow"))?
        || den == 0
    {
        return Err(Error::validation(format!("fps ratio {rate} != 16")));
    }
    Ok(())
}

pub(crate) fn frame_diff_stats(data: &[u8], w: usize, h: usize) -> Result<(f64, f64)> {
    let fsz = w
        .checked_mul(h)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| Error::validation("frame size overflow"))?;
    if data.len() < 2 * fsz {
        return Err(Error::validation("decoded data smaller than two frames"));
    }
    let first = &data[..fsz];
    let last = &data[data.len() - fsz..];
    let mut sum_rgb = 0.0f64;
    let mut sum_grey = 0.0f64;
    for p in 0..(w * h) {
        let o = p * 3;
        let mut g0 = 0.0f64;
        let mut g1 = 0.0f64;
        for c in 0..3usize {
            let v0 = f64::from(first[o + c]);
            let v1 = f64::from(last[o + c]);
            let d = (v1 - v0).abs();
            if !d.is_finite() {
                return Err(Error::validation("non-finite pixel diff"));
            }
            sum_rgb += d;
            if c == 0 {
                g0 += 0.299 * v0;
                g1 += 0.299 * v1;
            } else if c == 1 {
                g0 += 0.587 * v0;
                g1 += 0.587 * v1;
            } else {
                g0 += 0.114 * v0;
                g1 += 0.114 * v1;
            }
        }
        sum_grey += (g1 - g0).abs();
    }
    let px = (w * h) as f64;
    Ok((sum_rgb / (px * 3.0), sum_grey / px))
}

pub(crate) const SMOKE_ROOT: &str =
    "/opt/work/code/tessari-ai/.bgv/projects/tessari-chat/reports/goal-021-evidence/smokes/wan";
pub(crate) const SMOKE_PROMPT: &str = "A red fox running through fresh snow in a sunlit forest, natural fur motion, cinematic wide shot";
