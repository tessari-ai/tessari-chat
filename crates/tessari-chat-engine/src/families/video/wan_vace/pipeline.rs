//! Sequential VACE edit pipeline with cancel cleanup and partial-to-final commit.

use std::path::PathBuf;
use std::time::Instant;

use candle_core::Device;

use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::families::video::wan::{seeded_latent_noise, write_partials_then_commit, WanDitConfig};
use crate::families::video::wan_vae::{WanVae, WanVaeConfig};
use crate::media_io::container::{
    choose_mp4_codec, decode_video_rgb, probe_encoders, rgb_frame_from_bytes,
    write_poster_and_thumb_from_frame, Mp4Codec, VideoEncoder,
};
use crate::media_io::{decode_image_bounded, sha256_file_hex};
use crate::sampler::StepProgress;
use crate::weights::gguf::GgufSource;
use crate::weights::safetensors::SafetensorsSource;

use super::cond::compose_vace_negative;
use super::dit::VaceDit;
use super::spec::{build_vace_sidecar_json, validate_vace_request, VaceArtifact, VideoRequest};
use super::stage::{
    build_vace_conditioning, decode_mu_to_rgb_u8, denoise_vace_unipc, encode_vace_texts,
    trim_and_map_latent_out, VaceCondInput, VaceDenoiseInput,
};

/// Typed `WanVacePipeline` definition used by the video inference pipeline.
pub struct WanVacePipeline {
    /// Value of `umt5_path` (umt5 path) for this type.
    pub umt5_path: PathBuf,
    /// Value of `umt5_tokenizer_json` (umt5 tokenizer json) for this type.
    pub umt5_tokenizer_json: PathBuf,
    /// Value of `dit_path` (dit path) for this type.
    pub dit_path: PathBuf,
    /// Value of `vae_path` (vae path) for this type.
    pub vae_path: PathBuf,
    /// Value of `device` (device) for this type.
    pub device: Device,
}

impl WanVacePipeline {
    /// Runs `local_defaults` (local defaults) with typed inputs and `Result` error propagation.
    pub fn local_defaults(device: Device) -> Self {
        Self {
            umt5_path: PathBuf::from("/Users/boogvar/.tessari.ai/tessari-chat/models/media/video/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
            umt5_tokenizer_json: PathBuf::from("/opt/work/code/tessari-ai/.bgv/projects/tessari-chat/reports/goal-021-evidence/w007_umt5_tokenizer.json"),
            dit_path: PathBuf::from("/Users/boogvar/.tessari.ai/tessari-chat/models/media/video/diffusion_models/Wan2.1_14B_VACE-Q4_K_M.gguf"),
            vae_path: PathBuf::from("/Users/boogvar/.tessari.ai/tessari-chat/models/media/video/vae/wan_2.1_vae.safetensors"),
            device,
        }
    }

    /// Runs `generate` (generate) with typed inputs and `Result` error propagation.
    pub fn generate(
        &mut self,
        req: &VideoRequest,
        cancel: &CancelToken,
        progress: &mut dyn FnMut(StepProgress),
    ) -> Result<VaceArtifact> {
        let start = Instant::now();
        validate_vace_request(req)?;
        cancel.check()?;
        let w_usize = usize::try_from(req.width).map_err(|_| Error::validation("w overflow"))?;
        let h_usize = usize::try_from(req.height).map_err(|_| Error::validation("h overflow"))?;
        let frame0_bytes = w_usize
            .checked_mul(h_usize)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| Error::validation("frame0 byte size overflow"))?;

        let src_dec = decode_video_rgb(
            &req.source_video,
            req.width,
            req.height,
            req.frames,
            &req.allowed_roots,
            cancel,
        )?;
        let ref_img = match &req.reference_image {
            Some(p) => Some(decode_image_bounded(p)?.to_rgb8()),
            None => None,
        };
        let cond = {
            let vsrc = SafetensorsSource::open(&self.vae_path)?;
            let vae = WanVae::load(&vsrc, WanVaeConfig::wan_2_1(), self.device.clone())?;
            build_vace_conditioning(&VaceCondInput {
                vae: &vae,
                rgb_u8: &src_dec.data,
                ref_img: ref_img.as_ref(),
                width: req.width,
                height: req.height,
                frames: req.frames,
                strength: req.strength,
                device: &self.device,
            })?
        };
        drop(src_dec);
        drop(ref_img);
        self.device.synchronize()?;
        cancel.check()?;

        let neg_eff = compose_vace_negative(&req.negative_prompt, req.composition_variety, req.cfg);
        let (raw_pos, raw_neg) = encode_vace_texts(
            &self.umt5_path,
            &self.umt5_tokenizer_json,
            &req.prompt,
            &neg_eff,
            req.cfg,
            &self.device,
        )?;
        self.device.synchronize()?;
        cancel.check()?;

        let (z_norm_out, trim_latent, t_lat) = {
            let gsrc = GgufSource::open(&self.dit_path)?;
            let vdit = VaceDit::load(&gsrc, WanDitConfig::wan_2_1_14b(), self.device.clone())?;
            let ctx_pos = vdit.project_context(&raw_pos)?;
            let ctx_neg = match &raw_neg {
                Some(rn) => Some(vdit.project_context(rn)?),
                None => None,
            };
            drop(raw_pos);
            drop(raw_neg);
            let init_noise = seeded_latent_noise(
                cond.t_total,
                h_usize / 8,
                w_usize / 8,
                16,
                req.seed,
                &self.device,
            )?;
            let out = denoise_vace_unipc(
                &VaceDenoiseInput {
                    vdit: &vdit,
                    init_noise: &init_noise,
                    cfg_model: req.cfg,
                    shift: req.shift,
                    steps: req.steps,
                    ctx_pos_proj: &ctx_pos,
                    ctx_neg_proj: ctx_neg.as_ref(),
                    vace_context_96: &cond.context_96,
                    vace_strength: req.vace_strength,
                },
                cancel,
                progress,
            )?;
            (out, cond.trim_latent, cond.t_lat)
        };
        self.device.synchronize()?;
        cancel.check()?;

        let rgb_bytes = {
            let z_mu = trim_and_map_latent_out(&z_norm_out, trim_latent, t_lat)?;
            drop(z_norm_out);
            let vsrc = SafetensorsSource::open(&self.vae_path)?;
            let vae = WanVae::load(&vsrc, WanVaeConfig::wan_2_1(), self.device.clone())?;
            decode_mu_to_rgb_u8(&vae, &z_mu, req.frames, w_usize, h_usize)?
        };
        self.device.synchronize()?;
        cancel.check()?;

        let (finals, partials) =
            super::spec::vace_partials_and_finals(&req.output_dir, &req.file_stem);
        let dit_path = self.dit_path.clone();
        write_partials_then_commit(cancel, &partials, &finals, |ps| {
            let enc = VideoEncoder::new(req.width, req.height, req.fps)?;
            enc.encode_mp4(&rgb_bytes, req.frames, &ps[0], &req.allowed_roots, cancel)?;
            let video_sha256 = sha256_file_hex(&ps[0])?;
            let frame0_img =
                rgb_frame_from_bytes(&rgb_bytes[..frame0_bytes], req.width, req.height)?;
            let _ =
                write_poster_and_thumb_from_frame(&frame0_img, &ps[1], &ps[2], &req.allowed_roots)?;
            let encoder_label = match choose_mp4_codec(&probe_encoders()?)? {
                Mp4Codec::Libx264 => "libx264",
                Mp4Codec::Mpeg4 => "mpeg4",
            };
            let el_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
            let sidecar = build_vace_sidecar_json(
                req,
                &dit_path,
                &neg_eff,
                encoder_label,
                &video_sha256,
                el_ms,
                el_ms,
            )?;
            std::fs::write(&ps[3], sidecar)?;
            Ok(())
        })?;

        Ok(VaceArtifact {
            mp4_path: finals[0].clone(),
            poster_path: finals[1].clone(),
            thumb_path: finals[2].clone(),
            sidecar_path: finals[3].clone(),
            width: req.width,
            height: req.height,
            frames: req.frames,
            fps: req.fps,
        })
    }
}
