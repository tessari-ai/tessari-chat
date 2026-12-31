//! T2V request validation, phase order, partial commit cleanup, seeded noise and sidecar builder.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;
use rand::{Rng, SeedableRng};

use crate::cancel::CancelToken;
use crate::error::{Error, Result};

use super::pipeline::{PipelinePhase, WanT2VRequest, WanVideoFormat};

pub(crate) fn planned_t2v_phases() -> Vec<PipelinePhase> {
    vec![
        PipelinePhase::Umt5Encode,
        PipelinePhase::Umt5Dropped,
        PipelinePhase::Denoise,
        PipelinePhase::VaeDecode,
        PipelinePhase::EncodeVideo,
    ]
}

pub(crate) fn validate_t2v_request(req: &WanT2VRequest) -> Result<()> {
    let stem = req.file_stem.as_str();
    if stem.is_empty() || stem.len() > 128 || stem == "." || stem.contains("..") {
        return Err(Error::validation("invalid output file_stem"));
    }
    if stem.contains('/') || stem.contains('\\') || stem.chars().any(|c| c.is_control()) {
        return Err(Error::validation(
            "file_stem must be a plain file name without separators",
        ));
    }
    let frames_usize =
        usize::try_from(req.frames).map_err(|_| Error::validation("frames overflow"))?;
    crate::families::video::wan_vae::validate_frames_4k_plus_1(frames_usize)?;
    if req.width == 0
        || req.height == 0
        || !req.width.is_multiple_of(16)
        || !req.height.is_multiple_of(16)
    {
        return Err(Error::validation(
            "width and height must be positive multiples of 16",
        ));
    }
    if req.fps == 0 || req.steps == 0 {
        return Err(Error::validation("fps and steps must be positive"));
    }
    if !req.cfg.is_finite() || req.cfg < 1.0 || !req.shift.is_finite() || req.shift <= 0.0 {
        return Err(Error::validation(
            "cfg must be >=1 and shift finite positive",
        ));
    }
    if !req.lora_strength.is_finite() || req.lora_strength < 0.0 {
        return Err(Error::validation(
            "lora_strength must be finite and non-negative",
        ));
    }
    if req.allowed_roots.is_empty() {
        return Err(Error::validation("allowed_roots must be non-empty"));
    }
    let out_c = fs::canonicalize(&req.output_dir)
        .map_err(|e| Error::validation(format!("output_dir canonicalize failed: {e}")))?;
    let mut inside_root = false;
    for root in &req.allowed_roots {
        if let Ok(rc) = fs::canonicalize(root) {
            if out_c.starts_with(&rc) {
                inside_root = true;
                break;
            }
        }
    }
    if !inside_root {
        return Err(Error::validation("output_dir is outside allowed_roots"));
    }
    Ok(())
}

fn cleanup_files(paths: &[PathBuf]) {
    for p in paths {
        if p.exists() {
            let _ = fs::remove_file(p);
        }
    }
}

pub(crate) fn write_partials_then_commit(
    cancel: &CancelToken,
    partials: &[PathBuf],
    finals: &[PathBuf],
    mut write_all: impl FnMut(&[PathBuf]) -> Result<()>,
) -> Result<()> {
    if partials.is_empty() || partials.len() != finals.len() {
        return Err(Error::validation(
            "partials and finals must be non-empty and equal length",
        ));
    }
    if partials.iter().zip(finals.iter()).any(|(p, f)| p == f) {
        return Err(Error::validation("partial and final paths must differ"));
    }
    if finals.iter().any(|f| f.exists()) {
        return Err(Error::conflict(
            "refusing to overwrite existing final artifact",
        ));
    }
    cancel.check()?;
    if let Err(e) = write_all(partials) {
        cleanup_files(partials);
        return Err(e);
    }
    if let Err(e) = cancel.check() {
        cleanup_files(partials);
        return Err(e);
    }
    let mut renamed: Vec<PathBuf> = Vec::with_capacity(finals.len());
    for (p, f) in partials.iter().zip(finals.iter()) {
        if let Err(e) = cancel.check() {
            cleanup_files(partials);
            cleanup_files(&renamed);
            return Err(e);
        }
        if let Err(ioe) = fs::rename(p, f) {
            cleanup_files(partials);
            cleanup_files(&renamed);
            return Err(Error::validation(format!("artifact rename failed: {ioe}")));
        }
        renamed.push(f.clone());
    }
    Ok(())
}

pub(crate) fn seeded_latent_noise(
    t_lat: usize,
    h_lat: usize,
    w_lat: usize,
    channels: usize,
    seed: u64,
    device: &Device,
) -> Result<Tensor> {
    if t_lat == 0 || h_lat == 0 || w_lat == 0 || channels == 0 {
        return Err(Error::validation("latent noise dims must be positive"));
    }
    let n = channels
        .checked_mul(t_lat)
        .and_then(|v| v.checked_mul(h_lat))
        .and_then(|v| v.checked_mul(w_lat))
        .ok_or_else(|| Error::validation("latent noise element count overflow"))?;
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut vals = Vec::with_capacity(n);
    while vals.len() < n {
        let u1 = (1.0f64 - rng.gen_range(0.0..1.0)).clamp(1e-12, 1.0);
        let u2: f64 = rng.gen_range(0.0..1.0);
        let r = (-2.0 * u1.ln()).sqrt();
        let ang = 2.0 * std::f64::consts::PI * u2;
        vals.push(r * ang.cos());
        if vals.len() < n {
            vals.push(r * ang.sin());
        }
    }
    Ok(
        Tensor::from_vec(vals, (1usize, channels, t_lat, h_lat, w_lat), &Device::Cpu)?
            .to_dtype(DType::F32)?
            .to_device(device)?,
    )
}

#[derive(serde::Deserialize, Default)]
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

#[derive(serde::Serialize)]
struct WanT2VSidecar {
    model: String,
    lora: Option<String>,
    model_license: String,
    model_repo: String,
    lora_license: String,
    lora_repo: String,
    attribution: String,
    prompt: String,
    negative_prompt: String,
    width: u32,
    height: u32,
    frames: u32,
    fps: u32,
    steps: usize,
    cfg: f64,
    shift: f64,
    lora_strength: f32,
    seed: u64,
    sampler: &'static str,
    schedule: &'static str,
    elapsed_ms: u64,
    format: &'static str,
    video_sha256: String,
    encoder: String,
}

pub(crate) fn build_sidecar_json(
    req: &WanT2VRequest,
    model_file: &str,
    lora_file: Option<&str>,
    elapsed_ms: u64,
    video_sha256: &str,
    encoder: &str,
) -> Result<Vec<u8>> {
    let lic: LicenseFileInfo =
        serde_json::from_str(include_str!("fixtures/license_attribution.json"))
            .map_err(|e| Error::validation(format!("license fixture parse failed: {e}")))?;
    let m_info = lic.local_filename_matches.get(model_file);
    let (m_lic, m_repo) = m_info
        .map(|e| (e.license.clone(), e.repo.clone()))
        .unwrap_or_else(|| ("unknown".to_string(), "unknown".to_string()));
    let l_info = lora_file.and_then(|lf| lic.local_filename_matches.get(lf));
    let (l_lic, l_repo) = l_info
        .map(|e| (e.license.clone(), e.repo.clone()))
        .unwrap_or_else(|| ("none".to_string(), "none".to_string()));
    let format_str = match req.format {
        WanVideoFormat::Mp4 => "mp4",
        WanVideoFormat::Webm => "webm",
    };
    let payload = WanT2VSidecar {
        model: model_file.to_string(),
        lora: lora_file.map(str::to_string),
        model_license: m_lic,
        model_repo: m_repo,
        lora_license: l_lic,
        lora_repo: l_repo,
        attribution: lic.model_attribution,
        prompt: req.prompt.clone(),
        negative_prompt: req.negative_prompt.clone(),
        width: req.width,
        height: req.height,
        frames: req.frames,
        fps: req.fps,
        steps: req.steps,
        cfg: req.cfg,
        shift: req.shift,
        lora_strength: req.lora_strength,
        seed: req.seed,
        sampler: "euler",
        schedule: "simple",
        elapsed_ms,
        format: format_str,
        video_sha256: video_sha256.to_string(),
        encoder: encoder.to_string(),
    };
    serde_json::to_vec_pretty(&payload)
        .map_err(|e| Error::validation(format!("sidecar serialize failed: {e}")))
}

pub(crate) fn u8_from_unit_float(v: f32) -> Result<u8> {
    (v * 255.0)
        .round()
        .clamp(0.0, 255.0)
        .to_u8()
        .ok_or_else(|| Error::validation("u8 quantization failed"))
}
