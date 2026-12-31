//! VACE `VideoRequest` defaults/validation, artifact, partial paths and typed sidecar.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use num_traits::ToPrimitive;
use serde::Serialize;

use crate::error::{Error, Result};
use crate::families::video::wan_vae::validate_frames_4k_plus_1;
use crate::media_io::container::validate_local_input_path;
use crate::media_io::sha256_file_hex;

pub use super::request::{VideoMode, VideoRequest};

pub(crate) fn validate_vace_request(req: &VideoRequest) -> Result<()> {
    let stem = req.file_stem.as_str();
    if stem.is_empty() || stem.len() > 128 || stem == "." || stem.contains("..") {
        return Err(Error::validation("invalid VACE file_stem"));
    }
    if stem.contains('/') || stem.contains('\\') || stem.chars().any(|c| c.is_control()) {
        return Err(Error::validation("VACE file_stem must be a plain name"));
    }
    let frames_usize =
        usize::try_from(req.frames).map_err(|_| Error::validation("frames overflow"))?;
    validate_frames_4k_plus_1(frames_usize)?;
    if req.width == 0
        || req.height == 0
        || !req.width.is_multiple_of(32)
        || !req.height.is_multiple_of(32)
    {
        return Err(Error::validation(
            "VACE width and height must be positive multiples of 32",
        ));
    }
    if req.fps == 0 || req.steps == 0 {
        return Err(Error::validation("VACE fps and steps must be positive"));
    }
    if !req.cfg.is_finite() || req.cfg < 1.0 || !req.shift.is_finite() || req.shift <= 0.0 {
        return Err(Error::validation(
            "VACE cfg must be >=1 and shift finite positive",
        ));
    }
    if !req.strength.is_finite()
        || !(0.0..=1.0).contains(&req.strength)
        || !req.vace_strength.is_finite()
    {
        return Err(Error::validation("VACE strength/vace_strength invalid"));
    }
    if req.allowed_roots.is_empty() {
        return Err(Error::validation("VACE allowed_roots must be non-empty"));
    }
    validate_local_input_path(&req.source_video, &req.allowed_roots)?;
    if let Some(ref_p) = &req.reference_image {
        validate_local_input_path(ref_p, &req.allowed_roots)?;
    }
    let out_c = fs::canonicalize(&req.output_dir)
        .map_err(|e| Error::validation(format!("VACE output_dir canonicalize failed: {e}")))?;
    let mut inside = false;
    for r in &req.allowed_roots {
        if let Ok(rc) = fs::canonicalize(r) {
            if out_c.starts_with(&rc) {
                inside = true;
                break;
            }
        }
    }
    if !inside {
        return Err(Error::validation(
            "VACE output_dir is outside allowed_roots",
        ));
    }
    Ok(())
}

pub(crate) fn vace_partials_and_finals(
    output_dir: &Path,
    stem: &str,
) -> (Vec<PathBuf>, Vec<PathBuf>) {
    let finals = vec![
        output_dir.join(format!("{stem}.mp4")),
        output_dir.join(format!("{stem}_poster.png")),
        output_dir.join(format!("{stem}_thumb.png")),
        output_dir.join(format!("{stem}.json")),
    ];
    let partials = vec![
        output_dir.join(format!("{stem}.partial-0.mp4")),
        output_dir.join(format!("{stem}.partial-1.png")),
        output_dir.join(format!("{stem}.partial-2.png")),
        output_dir.join(format!("{stem}.partial-3.json")),
    ];
    (finals, partials)
}

#[derive(Clone, Debug)]
/// Typed `VaceArtifact` definition used by the video inference pipeline.
pub struct VaceArtifact {
    /// Value of `mp4_path` (mp4 path) for this type.
    pub mp4_path: PathBuf,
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
}

#[derive(serde::Deserialize)]
struct LicenseEntry {
    #[serde(default)]
    license: String,
    #[serde(default)]
    repo: String,
}

#[derive(serde::Deserialize)]
struct LicenseFileInfo {
    #[serde(default)]
    model_attribution: String,
    #[serde(default)]
    local_filename_matches: BTreeMap<String, LicenseEntry>,
}

#[derive(Serialize)]
struct VaceSidecar {
    model: String,
    model_path: String,
    model_repo: String,
    licence: String,
    model_attribution: String,
    encoder: String,
    format: &'static str,
    sampler: &'static str,
    scheduler: &'static str,
    prompt: String,
    negative_prompt: String,
    negative_prompt_raw: String,
    negative_composition_applied: bool,
    width: u32,
    height: u32,
    frames: u32,
    fps: u32,
    steps: usize,
    cfg: f64,
    shift: f64,
    strength: f32,
    vace_strength: f32,
    seed: u64,
    trim_latent: usize,
    source_video_sha256: String,
    ref_image_sha256: Option<String>,
    video_sha256: String,
    elapsed: f64,
    elapsed_ms: u64,
    duration_ms: u64,
}

pub(crate) fn build_vace_sidecar_json(
    req: &VideoRequest,
    model_path: &Path,
    neg_effective: &str,
    encoder_label: &str,
    video_sha256: &str,
    elapsed_ms: u64,
    duration_ms: u64,
) -> Result<Vec<u8>> {
    let lic: LicenseFileInfo =
        serde_json::from_str(include_str!("../wan/fixtures/license_attribution.json"))
            .map_err(|e| Error::validation(format!("license fixture parse failed: {e}")))?;
    let model_name = model_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("Wan2.1_14B_VACE-Q4_K_M.gguf")
        .to_string();
    let m_info = lic.local_filename_matches.get(&model_name);
    let (lic_str, repo_str) = m_info
        .map(|e| (e.license.clone(), e.repo.clone()))
        .unwrap_or_else(|| ("unknown".to_string(), "unknown".to_string()));
    let ref_sha = match &req.reference_image {
        Some(p) => Some(sha256_file_hex(p)?),
        None => None,
    };
    let payload = VaceSidecar {
        model: model_name,
        model_path: model_path.to_string_lossy().into_owned(),
        model_repo: repo_str,
        licence: lic_str,
        model_attribution: lic.model_attribution,
        encoder: encoder_label.to_string(),
        format: "mp4",
        sampler: "uni_pc",
        scheduler: "normal",
        prompt: req.prompt.clone(),
        negative_prompt: neg_effective.to_string(),
        negative_prompt_raw: req.negative_prompt.clone(),
        negative_composition_applied: neg_effective != req.negative_prompt.as_str(),
        width: req.width,
        height: req.height,
        frames: req.frames,
        fps: req.fps,
        steps: req.steps,
        cfg: req.cfg,
        shift: req.shift,
        strength: req.strength,
        vace_strength: req.vace_strength,
        seed: req.seed,
        trim_latent: if req.reference_image.is_some() { 1 } else { 0 },
        source_video_sha256: sha256_file_hex(&req.source_video)?,
        ref_image_sha256: ref_sha,
        video_sha256: video_sha256.to_string(),
        elapsed: duration_ms.to_f64().unwrap_or(0.0) / 1000.0,
        elapsed_ms,
        duration_ms,
    };
    serde_json::to_vec_pretty(&payload)
        .map_err(|e| Error::validation(format!("VACE sidecar serialize failed: {e}")))
}
