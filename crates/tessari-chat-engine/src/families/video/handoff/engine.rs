//! `VideoBackend` trait and `WanT2VEngine` / `WanVaceEngine` implementations.

use std::path::PathBuf;

use candle_core::Device;

use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::media_io::sha256_file_hex;
use crate::progress::{ProgressSink, ProgressSnapshot, Stage};
use crate::prompt::{build_video_prompt, VideoPromptInput};
use crate::sampler::StepProgress;

use super::super::wan::{WanT2VPipeline, WanT2VRequest, WanVideoFormat};
use super::super::wan_vace::{
    VideoMode as VaceInnerMode, VideoRequest as VaceInnerRequest, WanVacePipeline,
};
use super::types::{
    rounded_duration_ms, validate_handoff_request, VideoArtifact, VideoMode, VideoRequest,
};

/// Object-safe session-facing video backend (`generate` loads one model family at a time and unloads phases).
pub trait VideoBackend {
    /// Runs video generation or edit and returns verified artifact paths, sha256 and duration.
    fn generate(
        &mut self,
        req: &VideoRequest,
        cancel: &CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> Result<VideoArtifact>;
}

/// Session-facing Wan 2.1 T2V / edit backend handle owning only device configuration between calls.
pub struct WanT2VEngine {
    device: Device,
}

impl WanT2VEngine {
    /// Creates engine handle for `device` (heavy pipelines constructed and dropped per call).
    pub fn new(device: Device) -> Self {
        Self { device }
    }

    /// Returns device used for tensor compute.
    pub fn device(&self) -> &Device {
        &self.device
    }
}

impl VideoBackend for WanT2VEngine {
    fn generate(
        &mut self,
        req: &VideoRequest,
        cancel: &CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> Result<VideoArtifact> {
        generate_handoff(&self.device, req, cancel, progress)
    }
}

/// Session-facing Wan 2.1 VACE / T2V backend handle owning only device configuration between calls.
pub struct WanVaceEngine {
    device: Device,
}

impl WanVaceEngine {
    /// Creates engine handle for `device` (heavy pipelines constructed and dropped per call).
    pub fn new(device: Device) -> Self {
        Self { device }
    }

    /// Returns device used for tensor compute.
    pub fn device(&self) -> &Device {
        &self.device
    }
}

impl VideoBackend for WanVaceEngine {
    fn generate(
        &mut self,
        req: &VideoRequest,
        cancel: &CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> Result<VideoArtifact> {
        generate_handoff(&self.device, req, cancel, progress)
    }
}

fn unique_stem(prefix: &str) -> String {
    format!("{prefix}_{}", uuid::Uuid::new_v4().simple())
}

fn make_progress_cb<'a>(progress: &'a mut dyn ProgressSink) -> impl FnMut(StepProgress) + 'a {
    move |sp: StepProgress| {
        if let (Ok(su), Ok(tu)) = (u32::try_from(sp.step), u32::try_from(sp.total_steps)) {
            if let Ok(snap) = ProgressSnapshot::steps(
                Stage::Sampling,
                su,
                tu,
                format!("sampling step {}/{}", sp.step, sp.total_steps),
            ) {
                progress.report(snap);
            }
        }
    }
}

fn to_artifact(
    paths: (PathBuf, PathBuf, PathBuf, PathBuf),
    dims: (u32, u32, u32, u32),
) -> Result<VideoArtifact> {
    let (mp4, poster, thumb, recipe) = paths;
    let (w, h, frames, fps) = dims;
    let sha256 = sha256_file_hex(&mp4)?;
    let duration_ms = rounded_duration_ms(frames, fps)?;
    Ok(VideoArtifact {
        mp4_path: mp4,
        poster_png_path: poster,
        thumb_png_path: thumb,
        recipe_json_path: recipe,
        width: w,
        height: h,
        frames,
        fps,
        sha256,
        duration_ms,
    })
}

fn generate_handoff(
    device: &Device,
    req: &VideoRequest,
    cancel: &CancelToken,
    progress: &mut dyn ProgressSink,
) -> Result<VideoArtifact> {
    validate_handoff_request(req)?;
    let (full_prompt, _removed) = build_video_prompt(&VideoPromptInput {
        prompt: req.prompt.clone(),
        style: req.style.clone(),
        composition_variety: req.composition_rules.is_some(),
        rule_idx: req.composition_rules.clone(),
    });
    let steps_us =
        usize::try_from(req.steps).map_err(|_| Error::validation("steps conversion overflow"))?;
    let cfg_f64 = f64::from(req.cfg);
    let seed_u64 = req.seed.resolve_batch_seed()?;
    let mut cb = make_progress_cb(progress);

    match req.mode {
        VideoMode::TextToVideo => {
            let base_out = std::env::temp_dir().join("tessari_chat_video_t2v");
            std::fs::create_dir_all(&base_out)?;
            let out_c = std::fs::canonicalize(&base_out)?;
            let t_req = WanT2VRequest {
                prompt: full_prompt,
                negative_prompt: req.negative_prompt.clone(),
                width: req.width,
                height: req.height,
                frames: req.frames,
                fps: req.fps,
                steps: steps_us,
                cfg: cfg_f64,
                shift: 8.0,
                lora_strength: 1.0,
                seed: seed_u64,
                format: WanVideoFormat::Mp4,
                output_dir: out_c.clone(),
                file_stem: unique_stem("wan_handoff"),
                allowed_roots: vec![out_c],
            };
            let mut pipe = WanT2VPipeline::local_defaults(device.clone());
            let art = pipe.generate(&t_req, cancel, &mut cb)?;
            drop(pipe);
            to_artifact(
                (
                    art.video_path,
                    art.poster_path,
                    art.thumb_path,
                    art.sidecar_path,
                ),
                (art.width, art.height, art.frames, art.fps),
            )
        }
        VideoMode::EditVideo => {
            let src = req
                .source_video
                .clone()
                .ok_or_else(|| Error::validation("EditVideo source_video required"))?;
            let src_canon = std::fs::canonicalize(&src)?;
            let out_c = src_canon
                .parent()
                .map(std::path::Path::to_path_buf)
                .ok_or_else(|| Error::validation("source_video parent missing"))?;
            let mut roots = vec![out_c.clone()];
            if let Some(rp) = &req.reference_image {
                if let Some(rp_par) = std::fs::canonicalize(rp)?.parent() {
                    let rpc = rp_par.to_path_buf();
                    if !roots.contains(&rpc) {
                        roots.push(rpc);
                    }
                }
            }
            let v_req = VaceInnerRequest {
                mode: VaceInnerMode::EditVideo,
                composition_variety: true,
                prompt: full_prompt,
                negative_prompt: req.negative_prompt.clone(),
                width: req.width,
                height: req.height,
                frames: req.frames,
                fps: req.fps,
                steps: steps_us,
                cfg: cfg_f64,
                shift: 3.0,
                strength: 1.0,
                vace_strength: 1.0,
                seed: seed_u64,
                source_video: src_canon,
                reference_image: req.reference_image.clone(),
                output_dir: out_c,
                file_stem: unique_stem("vace_handoff"),
                allowed_roots: roots,
            };
            let mut pipe = WanVacePipeline::local_defaults(device.clone());
            let art = pipe.generate(&v_req, cancel, &mut cb)?;
            drop(pipe);
            to_artifact(
                (
                    art.mp4_path,
                    art.poster_path,
                    art.thumb_path,
                    art.sidecar_path,
                ),
                (art.width, art.height, art.frames, art.fps),
            )
        }
    }
}
