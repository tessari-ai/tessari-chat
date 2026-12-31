//! Typed `VideoRequest` and `VideoArtifact` value objects for the video session contract.

use std::path::PathBuf;

use crate::error::{Error, Result};
use crate::families::video::wan_vae::validate_frames_4k_plus_1;
use crate::job::SeedSpec;
use crate::prompt::RuleSelection;

/// Requested video generation mode (`TextToVideo` vs `EditVideo`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoMode {
    /// Text-to-video generation (Wan 2.1 T2V + FastWan LoRA).
    TextToVideo,
    /// Video editing with control video and optional reference image (Wan 2.1 VACE).
    EditVideo,
}

/// Typed video request shared by `WanT2VEngine` and `WanVaceEngine` (`fps` fixed at `16`).
#[derive(Clone, Debug, PartialEq)]
pub struct VideoRequest {
    /// Generation or edit mode.
    pub mode: VideoMode,
    /// User prompt text.
    pub prompt: String,
    /// Negative prompt text (VACE applies composition suffix when enabled and `cfg > 1.0`).
    pub negative_prompt: String,
    /// Style hint passed to `build_video_prompt`.
    pub style: String,
    /// Optional composition rule selection mapped to `VideoPromptInput.rule_idx` (`Some` enables composition variety).
    pub composition_rules: Option<RuleSelection>,
    /// Output width in pixels (multiple of 32).
    pub width: u32,
    /// Output height in pixels (multiple of 32).
    pub height: u32,
    /// Frame count on the `4k + 1` lattice (`33` default).
    pub frames: u32,
    /// Frame rate; fixed model rate `16` (validated `== 16`, read-only for UI).
    pub fps: u32,
    /// Sampler steps (`8` FastWan default for `TextToVideo`, `16` default for `EditVideo`).
    pub steps: u32,
    /// CFG scale (`1.0` default for FastWan `TextToVideo`, `4.0` default for `EditVideo`).
    pub cfg: f32,
    /// Seed specification (`Fixed` or `Random`, resolved via `resolve_batch_seed`).
    pub seed: SeedSpec,
    /// Source video path (`Some` required for `EditVideo`).
    pub source_video: Option<PathBuf>,
    /// Optional reference image path for `EditVideo`.
    pub reference_image: Option<PathBuf>,
}

impl Default for VideoRequest {
    fn default() -> Self {
        Self::for_mode(VideoMode::TextToVideo)
    }
}

impl VideoRequest {
    /// Builds documented mode-specific defaults (`fps = 16`, `33` frames, FastWan `cfg=1`/`steps=8` or VACE `cfg=4`/`steps=16`).
    pub fn for_mode(mode: VideoMode) -> Self {
        let (steps, cfg) = match mode {
            VideoMode::TextToVideo => (8u32, 1.0f32),
            VideoMode::EditVideo => (16u32, 4.0f32),
        };
        Self {
            mode,
            prompt: "cinematic natural motion".to_string(),
            negative_prompt: String::new(),
            style: String::new(),
            composition_rules: None,
            width: 512,
            height: 512,
            frames: 33,
            fps: 16,
            steps,
            cfg,
            seed: SeedSpec::Fixed(42),
            source_video: None,
            reference_image: None,
        }
    }
}

/// Artifact returned by `VideoBackend::generate` with exact sha256 and duration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoArtifact {
    /// Encoded `.mp4` video path (primary output).
    pub mp4_path: PathBuf,
    /// Poster PNG path (frame 0).
    pub poster_png_path: PathBuf,
    /// Thumbnail PNG path.
    pub thumb_png_path: PathBuf,
    /// JSON sidecar recipe path (carries source/model/sha and licence fields).
    pub recipe_json_path: PathBuf,
    /// Video width in pixels.
    pub width: u32,
    /// Video height in pixels.
    pub height: u32,
    /// Encoded frame count.
    pub frames: u32,
    /// Frame rate (`16`).
    pub fps: u32,
    /// Lowercase hex sha256 of `mp4_path`.
    pub sha256: String,
    /// Duration in milliseconds via exact round-half-up formula `(frames*2000 + fps) / (2*fps)`.
    pub duration_ms: u64,
}

pub(crate) fn validate_handoff_request(req: &VideoRequest) -> Result<()> {
    if req.fps != 16 {
        return Err(Error::validation(
            "video model fps is fixed 16 (read-only semantics)",
        ));
    }
    if req.width == 0
        || req.height == 0
        || !req.width.is_multiple_of(32)
        || !req.height.is_multiple_of(32)
    {
        return Err(Error::validation(
            "video width/height must be positive multiples of 32",
        ));
    }
    validate_frames_4k_plus_1(
        usize::try_from(req.frames).map_err(|_| Error::validation("frames overflow"))?,
    )?;
    if req.steps == 0 || !req.cfg.is_finite() || req.cfg < 1.0 {
        return Err(Error::validation(
            "video steps must be positive and cfg finite >=1",
        ));
    }
    if req.mode == VideoMode::EditVideo && req.source_video.is_none() {
        return Err(Error::validation(
            "EditVideo mode requires source_video path",
        ));
    }
    Ok(())
}

pub(crate) fn rounded_duration_ms(frames: u32, fps: u32) -> Result<u64> {
    if fps == 0 {
        return Err(Error::validation("fps zero in duration formula"));
    }
    let num = u64::from(frames)
        .checked_mul(2000)
        .and_then(|v| v.checked_add(u64::from(fps)))
        .ok_or_else(|| Error::validation("duration numerator overflow"))?;
    let den = u64::from(fps)
        .checked_mul(2)
        .ok_or_else(|| Error::validation("duration denominator overflow"))?;
    Ok(num / den)
}
