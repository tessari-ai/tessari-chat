//! Public T2V pipeline request, phase and artifact value types.

use std::path::PathBuf;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// Typed `PipelinePhase` definition used by the video inference pipeline.
pub enum PipelinePhase {
    /// Public pipeline definition `mt5 ncode`.
    Umt5Encode,
    /// Public pipeline definition `mt5 ropped`.
    Umt5Dropped,
    /// Public pipeline definition `enoise`.
    Denoise,
    /// Public pipeline definition `ae ecode`.
    VaeDecode,
    /// Public pipeline definition `ncode ideo`.
    EncodeVideo,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// Typed `WanVideoFormat` definition used by the video inference pipeline.
pub enum WanVideoFormat {
    /// Public pipeline definition `p4`.
    Mp4,
    /// Public pipeline definition `ebm`.
    Webm,
}

#[derive(Clone, Debug)]
/// Typed `WanT2VRequest` definition used by the video inference pipeline.
pub struct WanT2VRequest {
    /// Value of `prompt` (prompt) for this type.
    pub prompt: String,
    /// Value of `negative_prompt` (negative prompt) for this type.
    pub negative_prompt: String,
    /// Value of `width` (width) for this type.
    pub width: u32,
    /// Value of `height` (height) for this type.
    pub height: u32,
    /// Value of `frames` (frames) for this type.
    pub frames: u32,
    /// Value of `fps` (fps) for this type.
    pub fps: u32,
    /// Value of `steps` (steps) for this type.
    pub steps: usize,
    /// Value of `cfg` (CFG scale) for this type.
    pub cfg: f64,
    /// Value of `shift` (shift) for this type.
    pub shift: f64,
    /// Value of `lora_strength` (lora strength) for this type.
    pub lora_strength: f32,
    /// Value of `seed` (seed) for this type.
    pub seed: u64,
    /// Value of `format` (format) for this type.
    pub format: WanVideoFormat,
    /// Value of `output_dir` (output dir) for this type.
    pub output_dir: PathBuf,
    /// Value of `file_stem` (file stem) for this type.
    pub file_stem: String,
    /// Value of `allowed_roots` (allowed roots) for this type.
    pub allowed_roots: Vec<PathBuf>,
}

impl WanT2VRequest {
    /// Runs `for_output` (for output) with typed inputs and `Result` error propagation.
    pub fn for_output(
        prompt: impl Into<String>,
        output_dir: PathBuf,
        file_stem: impl Into<String>,
        allowed_roots: Vec<PathBuf>,
    ) -> Self {
        Self {
            prompt: prompt.into(),
            negative_prompt: String::new(),
            width: 512,
            height: 512,
            frames: 33,
            fps: 16,
            steps: 2,
            cfg: 1.0,
            shift: 8.0,
            lora_strength: 1.0,
            seed: 1,
            format: WanVideoFormat::Mp4,
            output_dir,
            file_stem: file_stem.into(),
            allowed_roots,
        }
    }
}

#[derive(Clone, Debug)]
/// Typed `WanT2VArtifact` definition used by the video inference pipeline.
pub struct WanT2VArtifact {
    /// Value of `video_path` (video path) for this type.
    pub video_path: PathBuf,
    /// Value of `poster_path` (poster path) for this type.
    pub poster_path: PathBuf,
    /// Value of `thumb_path` (thumb path) for this type.
    pub thumb_path: PathBuf,
    /// Value of `sidecar_path` (sidecar path) for this type.
    pub sidecar_path: PathBuf,
    /// Value of `width` (width) for this type.
    pub width: u32,
    /// Value of `height` (height) for this type.
    pub height: u32,
    /// Value of `frames` (frames) for this type.
    pub frames: u32,
    /// Value of `fps` (fps) for this type.
    pub fps: u32,
    /// Value of `phases` (phases) for this type.
    pub phases: Vec<PipelinePhase>,
}
