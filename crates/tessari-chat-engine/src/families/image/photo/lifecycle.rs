//! Frame lifecycle over pluggable model backends with strict cancellation and rename-safe PNG save.

use std::collections::BTreeMap;
use std::path::PathBuf;

use candle_core::{Device, Tensor};
use image::RgbImage;

use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::media_io::{
    save_recipe_png, sha256_file_hex, EngineIdentity, ImageRecipe, LoraIdentity, ModelIdentity,
    RECIPE_SCHEMA_VERSION,
};

use super::pixels::prepare_condition_rgb_list;
use super::planning::target_tokens_for;
use super::request::{PhotoFrameSpec, RenderedImage};

/// Encoded text + vision condition embeddings after system prefix removal.
pub(crate) struct EncodedText {
    pub(crate) context: Tensor,
    pub(crate) img_mask: Vec<bool>,
}

/// Encoded condition-image VAE latents and latent grids.
pub(crate) struct RefLatents {
    pub(crate) latents_2d: Tensor,
    pub(crate) grids: Vec<[u32; 3]>,
}

/// Model-stage boundary (production Metal TE/DiT/VAE engine or deterministic test fake).
pub(crate) trait FrameBackend {
    fn encode_text(
        &mut self,
        prompt: &str,
        cond_images: &[RgbImage],
        cancel: &CancelToken,
    ) -> Result<EncodedText>;
    fn encode_ref_latents(
        &mut self,
        cond_images: &[RgbImage],
        cancel: &CancelToken,
    ) -> Result<RefLatents>;
    fn denoise_velocity(
        &mut self,
        req: &PhotoFrameSpec,
        cond: &EncodedText,
        neg: Option<&EncodedText>,
        refs: &RefLatents,
        init_lat: &Tensor,
        cancel: &CancelToken,
    ) -> Result<Tensor>;
    fn decode_image(
        &mut self,
        latents: &Tensor,
        h_lat: u32,
        w_lat: u32,
        cancel: &CancelToken,
    ) -> Result<RgbImage>;
}

/// Per-frame context needed to build the `ImageRecipe` and pick compute device.
pub(crate) struct FrameRunCtx<'a> {
    pub(crate) target_area: u64,
    pub(crate) device: &'a Device,
    pub(crate) cancel: &'a CancelToken,
    pub(crate) model: &'a ModelIdentity,
    pub(crate) lora_shas: &'a BTreeMap<PathBuf, String>,
    pub(crate) offload_policy: &'a str,
}

/// Run the cancellable per-frame lifecycle: encode -> denoise -> decode -> PNG + thumb + recipe save.
/// Cancellation is checked before encode, before/after denoise, before decode and again before save.
pub(crate) fn render_frame_lifecycle<B: FrameBackend + ?Sized>(
    backend: &mut B,
    req: &PhotoFrameSpec,
    ctx: &FrameRunCtx<'_>,
) -> Result<RenderedImage> {
    let started = std::time::Instant::now();
    ctx.cancel.check()?;

    let cond_rgbs = prepare_condition_rgb_list(req, ctx.target_area)?;
    ctx.cancel.check()?;

    let cond_txt = backend.encode_text(&req.full_prompt, &cond_rgbs, ctx.cancel)?;
    ctx.cancel.check()?;

    let do_true_cfg = req.cfg > 1.0 && !req.negative_text.is_empty();
    let neg_txt: Option<EncodedText> = if do_true_cfg {
        let nt = backend.encode_text(&req.negative_text, &cond_rgbs, ctx.cancel)?;
        ctx.cancel.check()?;
        Some(nt)
    } else {
        None
    };

    let ref_lat = backend.encode_ref_latents(&cond_rgbs, ctx.cancel)?;
    ctx.cancel.check()?;

    let target_tokens = target_tokens_for(req.width, req.height)?;
    let h_lat = req.height / 16;
    let w_lat = req.width / 16;
    let init_lat = super::noise::initial_target_latents(req.seed, target_tokens, 64, ctx.device)?;

    ctx.cancel.check()?;
    let final_lat = backend.denoise_velocity(
        req,
        &cond_txt,
        neg_txt.as_ref(),
        &ref_lat,
        &init_lat,
        ctx.cancel,
    )?;
    ctx.cancel.check()?;

    let rgb = backend.decode_image(&final_lat, h_lat, w_lat, ctx.cancel)?;
    ctx.cancel.check()?;

    if rgb.width() != req.width || rgb.height() != req.height {
        return Err(Error::validation(format!(
            "decoded image dims {}x{} != requested {}x{}",
            rgb.width(),
            rgb.height(),
            req.width,
            req.height
        )));
    }

    let mut loras: Vec<LoraIdentity> = Vec::with_capacity(req.sampling.loras.len());
    for l in &req.sampling.loras {
        let sha = match ctx.lora_shas.get(&l.path) {
            Some(s) => s.clone(),
            None => sha256_file_hex(&l.path)?,
        };
        loras.push(LoraIdentity {
            path: l.path.clone(),
            strength: l.strength,
            sha256: sha,
        });
    }

    let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let backend_label = match ctx.device {
        Device::Metal(_) => "metal",
        _ => "cpu",
    };
    let recipe = ImageRecipe {
        schema_version: RECIPE_SCHEMA_VERSION,
        id: req.job_id.clone(),
        job_id: req.job_id.clone(),
        index_in_batch: req.job_index,
        batch_seed: req.batch_seed,
        seed: req.seed,
        width: rgb.width(),
        height: rgb.height(),
        steps: req.steps,
        cfg: req.cfg,
        negative_prompt: req.negative_text.clone(),
        full_prompt: req.full_prompt.clone(),
        style: req.style.clone(),
        mode: req.mode.clone(),
        series_mode: req.series_mode.clone(),
        anchor_mode: req.anchor_mode.label().to_string(),
        anchor_source_job_id: req.anchor_source_job_id.clone(),
        anchor_source_id: req.anchor_source_job_id.clone(),
        model: ctx.model.clone(),
        loras,
        acceleration_mode: req.accelerator_mode.clone(),
        accelerator_profile_id: req.accelerator_profile_id.clone(),
        engine: EngineIdentity::new(backend_label),
        created_at_ms: crate::media_io::now_unix_ms(),
        duration_ms,
        offload_policy: ctx.offload_policy.to_string(),
        acceleration_steps_source: if req.accelerator_profile_id.is_some() {
            "profile".to_string()
        } else {
            "request".to_string()
        },
    };

    ctx.cancel.check()?;
    let saved = save_recipe_png(&rgb, &recipe, &req.output_dir)?;
    Ok(RenderedImage {
        id: req.job_id.clone(),
        job_id: req.job_id.clone(),
        path: saved.png_path,
        thumb_path: Some(saved.thumb_path),
        width: rgb.width(),
        height: rgb.height(),
        duration_ms,
    })
}
