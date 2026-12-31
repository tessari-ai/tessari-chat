//! `ffmpeg` MP4/WebM rawvideo encoding from RGB24 frame buffers and encoder probing.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::cancel::CancelToken;
use crate::error::{Error, Result};

use super::argv::{
    build_ffmpeg_encode_mp4_argv, build_ffmpeg_encode_webm_argv, Mp4Codec, DEFAULT_MAX_RAW_BYTES,
};
use super::runner::{ffmpeg_command, read_stdout_capped, spawn_managed};
use super::validate::{checked_raw_budget, validate_local_output_path};

static STAGING_COUNTER: AtomicU64 = AtomicU64::new(0);
const CHUNK_WRITE_BYTES: usize = 256 * 1024;
const MAX_ENCODER_LIST_BYTES: usize = 2 * 1024 * 1024;

/// Locally probed `ffmpeg` encoder availability flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncoderAvailability {
    /// `libx264` H.264 encoder present.
    pub libx264: bool,
    /// `mpeg4` encoder present.
    pub mpeg4: bool,
    /// `libvpx-vp9` WebM encoder present.
    pub libvpx_vp9: bool,
}

fn list_has_encoder(text: &str, name: &str) -> bool {
    text.lines()
        .any(|line| line.split_whitespace().nth(1) == Some(name))
}

pub(crate) fn parse_encoders_output(text: &str) -> EncoderAvailability {
    EncoderAvailability {
        libx264: list_has_encoder(text, "libx264"),
        mpeg4: list_has_encoder(text, "mpeg4"),
        libvpx_vp9: list_has_encoder(text, "libvpx-vp9"),
    }
}

/// Runs `probe_encoders` (probe encoders) with typed inputs and `Result` error propagation.
pub fn probe_encoders() -> Result<EncoderAvailability> {
    let mut cmd = ffmpeg_command();
    cmd.args(["-hide_banner", "-nostdin", "-encoders"]);
    let mut guard = spawn_managed(cmd, Stdio::null(), None)?;
    let out = read_stdout_capped(&mut guard, MAX_ENCODER_LIST_BYTES)?;
    if out.len() > MAX_ENCODER_LIST_BYTES {
        guard.kill_now();
        return Err(Error::validation("ffmpeg encoder list exceeded byte cap"));
    }
    guard.wait_for_exit()?;
    Ok(parse_encoders_output(&String::from_utf8_lossy(&out)))
}

/// Runs `choose_mp4_codec` (choose mp4 codec) with typed inputs and `Result` error propagation.
pub fn choose_mp4_codec(avail: &EncoderAvailability) -> Result<Mp4Codec> {
    if avail.libx264 {
        Ok(Mp4Codec::Libx264)
    } else if avail.mpeg4 {
        Ok(Mp4Codec::Mpeg4)
    } else {
        Err(Error::Unsupported {
            feature: "no local libx264 or mpeg4 encoder available".to_string(),
        })
    }
}

#[derive(Clone, Copy)]
enum EncodeFormat {
    Mp4(Mp4Codec),
    Webm,
}

impl EncodeFormat {
    fn extension(self) -> &'static str {
        match self {
            Self::Mp4(_) => "mp4",
            Self::Webm => "webm",
        }
    }
}

/// Video encoder committed MP4/WebM files via temporary-file rename from packed RGB24 frames.
#[derive(Debug)]
pub struct VideoEncoder {
    width: u32,
    height: u32,
    fps: u32,
}

impl VideoEncoder {
    /// Runs `new` (new) with typed inputs and `Result` error propagation.
    pub fn new(width: u32, height: u32, fps: u32) -> Result<Self> {
        if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(Error::validation(
                "width and height must be positive and even",
            ));
        }
        if fps == 0 || fps > 120 {
            return Err(Error::validation("fps must be in 1..=120"));
        }
        Ok(Self { width, height, fps })
    }

    /// Runs `encode_mp4` (encode mp4) with typed inputs and `Result` error propagation.
    pub fn encode_mp4(
        &self,
        rgb_frames: &[u8],
        frame_count: u32,
        output: &Path,
        allowed_roots: &[PathBuf],
        cancel: &CancelToken,
    ) -> Result<PathBuf> {
        let codec = choose_mp4_codec(&probe_encoders()?)?;
        self.encode_inner(
            rgb_frames,
            frame_count,
            output,
            allowed_roots,
            cancel,
            EncodeFormat::Mp4(codec),
        )
    }

    /// Runs `encode_webm` (encode webm) with typed inputs and `Result` error propagation.
    pub fn encode_webm(
        &self,
        rgb_frames: &[u8],
        frame_count: u32,
        output: &Path,
        allowed_roots: &[PathBuf],
        cancel: &CancelToken,
    ) -> Result<PathBuf> {
        if !probe_encoders()?.libvpx_vp9 {
            return Err(Error::Unsupported {
                feature: "libvpx-vp9 encoder unavailable for webm".to_string(),
            });
        }
        self.encode_inner(
            rgb_frames,
            frame_count,
            output,
            allowed_roots,
            cancel,
            EncodeFormat::Webm,
        )
    }

    fn encode_inner(
        &self,
        rgb_frames: &[u8],
        frame_count: u32,
        output: &Path,
        allowed_roots: &[PathBuf],
        cancel: &CancelToken,
        format: EncodeFormat,
    ) -> Result<PathBuf> {
        cancel.check()?;
        let expected_bytes =
            checked_raw_budget(self.width, self.height, frame_count, DEFAULT_MAX_RAW_BYTES)?;
        if rgb_frames.len() != expected_bytes {
            return Err(Error::validation(format!(
                "input rgb byte length {} != expected {expected_bytes}",
                rgb_frames.len()
            )));
        }
        let dest = validate_local_output_path(output, None, allowed_roots)?;
        let want_ext = format.extension();
        let got_ext = dest.extension().and_then(|e| e.to_str()).unwrap_or("");
        if !got_ext.eq_ignore_ascii_case(want_ext) {
            return Err(Error::validation(format!(
                "output extension `{got_ext}` must be `{want_ext}`"
            )));
        }
        let parent = dest
            .parent()
            .ok_or_else(|| Error::validation("destination parent missing"))?;
        let name = dest
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "clip.mp4".to_string());
        let seq = STAGING_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let staging = parent.join(format!(".{name}.partial-{pid}-{seq}.{want_ext}"));

        let args = match format {
            EncodeFormat::Mp4(codec) => build_ffmpeg_encode_mp4_argv(
                &staging,
                self.width,
                self.height,
                self.fps,
                frame_count,
                codec,
            )?,
            EncodeFormat::Webm => build_ffmpeg_encode_webm_argv(
                &staging,
                self.width,
                self.height,
                self.fps,
                frame_count,
            )?,
        };
        let mut cmd = ffmpeg_command();
        cmd.args(&args);
        let mut guard = spawn_managed(cmd, Stdio::piped(), Some(staging.clone()))?;
        let mut stdin = guard
            .child_mut()?
            .stdin
            .take()
            .ok_or_else(|| Error::conflict("ffmpeg stdin pipe missing"))?;

        let mut offset = 0usize;
        while offset < rgb_frames.len() {
            if cancel.is_cancelled() {
                drop(stdin);
                guard.kill_now();
                return Err(Error::Cancelled);
            }
            let end = offset
                .saturating_add(CHUNK_WRITE_BYTES)
                .min(rgb_frames.len());
            if let Err(e) = stdin.write_all(&rgb_frames[offset..end]) {
                drop(stdin);
                guard.kill_now();
                return Err(Error::Io(e));
            }
            offset = end;
        }
        drop(stdin);
        guard.wait_for_exit()?;
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        std::fs::rename(&staging, &dest)?;
        guard.mark_committed();
        Ok(dest)
    }
}
