//! VACE request mode and `VideoRequest` value type with user defaults.

use std::path::PathBuf;

use super::config::{VACE_CFG_DEFAULT, VACE_SHIFT_DEFAULT, VACE_STEPS_DEFAULT};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// Typed `VideoMode` definition used by the video inference pipeline.
pub enum VideoMode {
    /// Public pipeline definition `dit ideo`.
    EditVideo,
}

#[derive(Clone, Debug)]
/// Typed `VideoRequest` definition used by the video inference pipeline.
pub struct VideoRequest {
    /// Value of `mode` (mode) for this type.
    pub mode: VideoMode,
    /// Value of `prompt` (prompt) for this type.
    pub prompt: String,
    /// Value of `negative_prompt` (negative prompt) for this type.
    pub negative_prompt: String,
    /// Value of `composition_variety` (composition variety) for this type.
    pub composition_variety: bool,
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
    /// Value of `strength` (strength) for this type.
    pub strength: f32,
    /// Value of `vace_strength` (vace strength) for this type.
    pub vace_strength: f32,
    /// Value of `seed` (seed) for this type.
    pub seed: u64,
    /// Value of `source_video` (source video) for this type.
    pub source_video: PathBuf,
    /// Value of `reference_image` (reference image) for this type.
    pub reference_image: Option<PathBuf>,
    /// Value of `output_dir` (output dir) for this type.
    pub output_dir: PathBuf,
    /// Value of `file_stem` (file stem) for this type.
    pub file_stem: String,
    /// Value of `allowed_roots` (allowed roots) for this type.
    pub allowed_roots: Vec<PathBuf>,
}

impl Default for VideoRequest {
    fn default() -> Self {
        let (width, height) = crate::prompt::presets::VIDEO_EDIT_SIZES
            .iter()
            .find(|(label, _, _)| *label == "512×512 (квадрат, быстро)")
            .map(|&(_, w, h)| (w, h))
            .unwrap_or((512, 512));
        Self {
            mode: VideoMode::EditVideo,
            prompt: String::new(),
            negative_prompt: String::new(),
            composition_variety: true,
            width,
            height,
            frames: 33,
            fps: 16,
            steps: VACE_STEPS_DEFAULT,
            cfg: VACE_CFG_DEFAULT,
            shift: VACE_SHIFT_DEFAULT,
            strength: 1.0,
            vace_strength: 1.0,
            seed: 42,
            source_video: PathBuf::new(),
            reference_image: None,
            output_dir: PathBuf::new(),
            file_stem: "vace_out".to_string(),
            allowed_roots: Vec::new(),
        }
    }
}
