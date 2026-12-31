//! Sequential phase T2V pipeline (`Umt5Encode` -> drop -> `Denoise` -> `VaeDecode` -> container) with cancel cleanup.

use std::path::PathBuf;
use std::time::Instant;

use candle_core::Device;

use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::media_io::container::{
    rgb_frame_from_bytes, write_poster_and_thumb_from_frame, VideoEncoder,
};
use crate::sampler::StepProgress;

use super::config::WanDitConfig;

use super::spec::build_sidecar_json;
pub(crate) use super::spec::{
    planned_t2v_phases, validate_t2v_request, write_partials_then_commit,
};

pub use super::request::{PipelinePhase, WanT2VArtifact, WanT2VRequest, WanVideoFormat};

const D_UMT5_ST: &str = "/Users/boogvar/.tessari.ai/tessari-chat/models/media/video/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors";
const D_TOK_JSON: &str = "/opt/work/code/tessari-ai/.bgv/projects/tessari-chat/reports/goal-021-evidence/w007_umt5_tokenizer.json";
const D_DIT_GGUF: &str = "/Users/boogvar/.tessari.ai/tessari-chat/models/media/video/diffusion_models/wan2.1-t2v-14b-Q4_K_M.gguf";
const D_VAE_ST: &str =
    "/Users/boogvar/.tessari.ai/tessari-chat/models/media/video/vae/wan_2.1_vae.safetensors";
const D_LORA_ST: &str = "/Users/boogvar/.tessari.ai/tessari-chat/models/media/video/loras/FastWan_T2V_14B_480p_lora_rank_64_bf16.safetensors";

/// Typed `WanT2VPipeline` definition used by the video inference pipeline.
pub struct WanT2VPipeline {
    /// Value of `umt5_path` (umt5 path) for this type.
    pub umt5_path: PathBuf,
    /// Value of `umt5_tokenizer_json` (umt5 tokenizer json) for this type.
    pub umt5_tokenizer_json: PathBuf,
    /// Value of `dit_path` (dit path) for this type.
    pub dit_path: PathBuf,
    /// Value of `vae_path` (vae path) for this type.
    pub vae_path: PathBuf,
    /// Value of `lora_path` (lora path) for this type.
    pub lora_path: Option<PathBuf>,
    /// Value of `device` (device) for this type.
    pub device: Device,
}

impl WanT2VPipeline {
    /// Runs `local_defaults` (local defaults) with typed inputs and `Result` error propagation.
    pub fn local_defaults(device: Device) -> Self {
        Self {
            umt5_path: PathBuf::from(D_UMT5_ST),
            umt5_tokenizer_json: PathBuf::from(D_TOK_JSON),
            dit_path: PathBuf::from(D_DIT_GGUF),
            vae_path: PathBuf::from(D_VAE_ST),
            lora_path: Some(PathBuf::from(D_LORA_ST)),
            device,
        }
    }

    /// Runs `generate` (generate) with typed inputs and `Result` error propagation.
    pub fn generate(
        &mut self,
        req: &WanT2VRequest,
        cancel: &CancelToken,
        progress: &mut dyn FnMut(StepProgress),
    ) -> Result<WanT2VArtifact> {
        let start = Instant::now();
        validate_t2v_request(req)?;
        cancel.check()?;
        let w_px = usize::try_from(req.width).map_err(|_| Error::validation("w overflow"))?;
        let h_px = usize::try_from(req.height).map_err(|_| Error::validation("h overflow"))?;
        let f_usize =
            usize::try_from(req.frames).map_err(|_| Error::validation("frames overflow"))?;
        if h_px
            .checked_mul(w_px)
            .and_then(|v| v.checked_mul(3))
            .is_none()
        {
            return Err(Error::validation("frame size overflow"));
        }

        let mut phases = Vec::with_capacity(5);
        phases.push(PipelinePhase::Umt5Encode);
        let (z_pos, z_neg) = super::stage::encode_prompts(
            &self.umt5_path,
            &self.umt5_tokenizer_json,
            &req.prompt,
            &req.negative_prompt,
            req.cfg,
            &self.device,
        )?;
        self.device.synchronize()?;
        phases.push(PipelinePhase::Umt5Dropped);
        cancel.check()?;

        phases.push(PipelinePhase::Denoise);
        let z_mu = super::stage::run_denoise_to_mu(
            super::stage::DenoiseStageInput {
                dit_path: &self.dit_path,
                lora_path: self.lora_path.as_deref(),
                lora_strength: req.lora_strength,
                z_pos: &z_pos,
                z_neg: z_neg.as_ref(),
                req,
                cancel,
                progress,
            },
            &WanDitConfig::wan_2_1_14b(),
            &self.device,
        )?;
        drop(z_pos);
        drop(z_neg);
        self.device.synchronize()?;

        phases.push(PipelinePhase::VaeDecode);
        let rgb_bytes = super::stage::decode_latents_to_rgb(
            &self.vae_path,
            &z_mu,
            req.frames,
            w_px,
            h_px,
            &self.device,
        )?;
        drop(z_mu);
        self.device.synchronize()?;
        cancel.check()?;

        // Phase 4: write all partial artifacts, verify not cancelled, then commit renames together.
        phases.push(PipelinePhase::EncodeVideo);
        if phases != planned_t2v_phases() {
            return Err(Error::validation("pipeline phase sequence mismatch"));
        }
        let (finals, partials) = t2v_planned_paths(&req.output_dir, &req.file_stem, req.format);
        let frame0_bytes = h_px
            .checked_mul(w_px)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| Error::validation("frame0 byte length overflow"))?;
        if rgb_bytes.len() != f_usize * frame0_bytes {
            return Err(Error::validation(
                "encoded rgb byte count mismatch with frame count",
            ));
        }
        let frame0_img = rgb_frame_from_bytes(&rgb_bytes[..frame0_bytes], req.width, req.height)?;
        let elapsed_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
        let model_file = self
            .dit_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("wan2.1-t2v-14b-Q4_K_M.gguf")
            .to_string();
        let lora_file = self
            .lora_path
            .as_ref()
            .filter(|_| req.lora_strength > 0.0)
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .map(str::to_string);

        write_partials_then_commit(cancel, &partials, &finals, |ps| {
            let enc = VideoEncoder::new(req.width, req.height, req.fps)?;
            match req.format {
                WanVideoFormat::Mp4 => {
                    enc.encode_mp4(&rgb_bytes, req.frames, &ps[0], &req.allowed_roots, cancel)?;
                }
                WanVideoFormat::Webm => {
                    enc.encode_webm(&rgb_bytes, req.frames, &ps[0], &req.allowed_roots, cancel)?;
                }
            }
            let video_sha256 = crate::media_io::sha256_file_hex(&ps[0])?;
            let encoder_label = match req.format {
                WanVideoFormat::Mp4 => {
                    let av = crate::media_io::container::probe_encoders()?;
                    match crate::media_io::container::choose_mp4_codec(&av)? {
                        crate::media_io::container::Mp4Codec::Libx264 => "libx264",
                        crate::media_io::container::Mp4Codec::Mpeg4 => "mpeg4",
                    }
                }
                WanVideoFormat::Webm => "libvpx-vp9",
            };
            let _ =
                write_poster_and_thumb_from_frame(&frame0_img, &ps[1], &ps[2], &req.allowed_roots)?;
            let sidecar = build_sidecar_json(
                req,
                &model_file,
                lora_file.as_deref(),
                elapsed_ms,
                &video_sha256,
                encoder_label,
            )?;
            std::fs::write(&ps[3], sidecar)
                .map_err(|e| Error::validation(format!("sidecar write failed: {e}")))?;
            Ok(())
        })?;

        Ok(WanT2VArtifact {
            video_path: finals[0].clone(),
            poster_path: finals[1].clone(),
            thumb_path: finals[2].clone(),
            sidecar_path: finals[3].clone(),
            width: req.width,
            height: req.height,
            frames: req.frames,
            fps: req.fps,
            phases,
        })
    }
}

pub(crate) fn t2v_planned_paths(
    output_dir: &std::path::Path,
    stem: &str,
    format: WanVideoFormat,
) -> (Vec<PathBuf>, Vec<PathBuf>) {
    let ext = match format {
        WanVideoFormat::Mp4 => "mp4",
        WanVideoFormat::Webm => "webm",
    };
    let finals = vec![
        output_dir.join(format!("{stem}.{ext}")),
        output_dir.join(format!("{stem}_poster.png")),
        output_dir.join(format!("{stem}_thumb.png")),
        output_dir.join(format!("{stem}.json")),
    ];
    let partials = vec![
        output_dir.join(format!("{stem}.partial-0.{ext}")),
        output_dir.join(format!("{stem}.partial-1.png")),
        output_dir.join(format!("{stem}.partial-2.png")),
        output_dir.join(format!("{stem}.partial-3.json")),
    ];
    (finals, partials)
}
