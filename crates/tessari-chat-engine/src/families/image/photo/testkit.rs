//! Shared test builders and recording fake runner for photo orchestration tests.

use candle_core::{DType, Device, Tensor};
use image::{Rgb, RgbImage};
use std::path::Path;

use super::{EncodedText, FrameBackend, RefLatents};
use crate::error::{Error, Result};
use crate::job::SeedSpec;
use crate::prompt::AnchorMode;
use crate::CancelToken;

use super::accelerator::AccelerationConfig;
use super::orchestrator::PhotoRunner;
use super::request::{PhotoFrameSpec, PhotoPlan, PhotoPlanMode, RenderedImage};

pub(crate) fn base_plan(mode: PhotoPlanMode, output_dir: &Path) -> PhotoPlan {
    PhotoPlan {
        mode,
        base_prompt: "woman in a red coat by the harbor".to_string(),
        negative_text: "blur, low quality".to_string(),
        style: "photorealistic".to_string(),
        scenes: Vec::new(),
        count: 1,
        width: 1024,
        height: 1024,
        size_label: "auto".to_string(),
        batch_seed: SeedSpec::Fixed(4242),
        anchor_mode: AnchorMode::None,
        composition_variety: false,
        refs: Vec::new(),
        steps: 20,
        cfg: 1.0,
        shift: 1.15,
        acceleration: AccelerationConfig::off(),
        output_dir: output_dir.to_path_buf(),
    }
}

pub(crate) struct RecRunner {
    pub(crate) specs: Vec<PhotoFrameSpec>,
    pub(crate) fail_indices: Vec<u32>,
    pub(crate) cancel_at_call: Option<usize>,
    pub(crate) cancel_token: Option<crate::CancelToken>,
    pub(crate) calls: u32,
}

impl RecRunner {
    pub(crate) fn new() -> Self {
        Self {
            specs: Vec::new(),
            fail_indices: Vec::new(),
            cancel_at_call: None,
            cancel_token: None,
            calls: 0,
        }
    }
}

impl PhotoRunner for RecRunner {
    fn render(&mut self, req: PhotoFrameSpec) -> Result<RenderedImage> {
        let call_idx = self.specs.len();
        self.specs.push(req.clone());
        self.calls = self.calls.saturating_add(1);
        if self.cancel_at_call == Some(call_idx) {
            if let Some(tok) = &self.cancel_token {
                tok.cancel();
            }
            return Err(Error::Cancelled);
        }
        if self.fail_indices.contains(&req.job_index) {
            return Err(Error::validation(format!(
                "injected frame failure {}",
                req.job_index
            )));
        }
        Ok(RenderedImage {
            id: req.job_id.clone(),
            job_id: req.job_id.clone(),
            path: req.output_dir.join(format!("out-{}.png", req.job_index)),
            thumb_path: Some(
                req.output_dir
                    .join(format!("out-{}.thumb.png", req.job_index)),
            ),
            width: req.width,
            height: req.height,
            duration_ms: 12,
        })
    }
}

pub(crate) fn map_img_err(e: image::ImageError) -> Error {
    Error::validation(format!("image test io/decode error: {e}"))
}

pub(crate) fn sample_frame_spec(output_dir: &Path) -> Result<super::request::PhotoFrameSpec> {
    let sampling = AccelerationConfig::off().resolve_defaults(64)?;
    let steps = sampling.steps;
    let cfg = sampling.cfg;
    Ok(super::request::PhotoFrameSpec {
        job_id: "job-test-0".to_string(),
        job_index: 0,
        batch_seed: 4242,
        seed: 4242,
        full_prompt: "studio portrait of a cat".to_string(),
        negative_text: "blur".to_string(),
        width: 64,
        height: 64,
        steps,
        cfg,
        sampling,
        accelerator_mode: "off".to_string(),
        accelerator_profile_id: None,
        anchor_image: None,
        anchor_crop: None,
        anchor_source_job_id: None,
        input_refs: Vec::new(),
        extra_refs: Vec::new(),
        style: "photo".to_string(),
        mode: "series".to_string(),
        series_mode: "Серия сцен".to_string(),
        anchor_mode: AnchorMode::None,
        output_dir: output_dir.to_path_buf(),
    })
}

pub(crate) fn write_rgb_png(path: &Path, w: u32, h: u32, rgb: [u8; 3]) -> Result<()> {
    let img = image::RgbImage::from_pixel(w, h, image::Rgb(rgb));
    img.save(path).map_err(map_img_err)
}

pub(crate) struct FakeBackend {
    pub(crate) events: Vec<String>,
    pub(crate) prompts: Vec<String>,
    pub(crate) cond_counts: Vec<usize>,
    pub(crate) neg_seen: Vec<bool>,
    pub(crate) ref_rows: Vec<usize>,
    pub(crate) cancel_in_denoise: bool,
    pub(crate) cancel_in_decode_and_return_ok: bool,
    cancel_tok: CancelToken,
}

impl FakeBackend {
    pub(crate) fn new(tok: CancelToken) -> Self {
        Self {
            events: Vec::new(),
            prompts: Vec::new(),
            cond_counts: Vec::new(),
            neg_seen: Vec::new(),
            ref_rows: Vec::new(),
            cancel_in_denoise: false,
            cancel_in_decode_and_return_ok: false,
            cancel_tok: tok,
        }
    }
}

impl FrameBackend for FakeBackend {
    fn encode_text(
        &mut self,
        prompt: &str,
        cond_images: &[RgbImage],
        cancel: &CancelToken,
    ) -> Result<EncodedText> {
        cancel.check()?;
        self.events.push("encode_text".to_string());
        self.prompts.push(prompt.to_string());
        self.cond_counts.push(cond_images.len());
        Ok(EncodedText {
            context: Tensor::zeros((4usize, 16usize), DType::F32, &Device::Cpu)?,
            img_mask: vec![false; 4],
        })
    }

    fn encode_ref_latents(
        &mut self,
        cond_images: &[RgbImage],
        cancel: &CancelToken,
    ) -> Result<RefLatents> {
        cancel.check()?;
        self.events.push("ref_latents".to_string());
        self.cond_counts.push(cond_images.len());
        let mut grids = Vec::new();
        let mut rows = 0usize;
        for img in cond_images {
            let hl = img.height() / 16;
            let wl = img.width() / 16;
            grids.push([1u32, hl, wl]);
            let hu = usize::try_from(hl).map_err(|_| Error::validation("hl usize"))?;
            let wu = usize::try_from(wl).map_err(|_| Error::validation("wl usize"))?;
            rows = rows.saturating_add(hu.saturating_mul(wu));
        }
        self.ref_rows.push(rows);
        Ok(RefLatents {
            latents_2d: Tensor::zeros((rows, 64usize), DType::F32, &Device::Cpu)?,
            grids,
        })
    }

    fn denoise_velocity(
        &mut self,
        _req: &PhotoFrameSpec,
        _cond: &EncodedText,
        neg: Option<&EncodedText>,
        refs: &RefLatents,
        init_lat: &Tensor,
        cancel: &CancelToken,
    ) -> Result<Tensor> {
        self.events.push("denoise".to_string());
        self.neg_seen.push(neg.is_some());
        self.ref_rows.push(refs.latents_2d.dims()[0]);
        if self.cancel_in_denoise {
            cancel.cancel();
            return Err(Error::Cancelled);
        }
        cancel.check()?;
        Ok(init_lat.affine(0.9, 0.05)?)
    }

    fn decode_image(
        &mut self,
        _latents: &Tensor,
        h_lat: u32,
        w_lat: u32,
        cancel: &CancelToken,
    ) -> Result<RgbImage> {
        self.events.push("decode".to_string());
        if self.cancel_in_decode_and_return_ok {
            self.cancel_tok.cancel();
            return Ok(RgbImage::from_pixel(
                w_lat.saturating_mul(16),
                h_lat.saturating_mul(16),
                Rgb([10, 20, 30]),
            ));
        }
        cancel.check()?;
        Ok(RgbImage::from_pixel(
            w_lat.saturating_mul(16),
            h_lat.saturating_mul(16),
            Rgb([10, 20, 30]),
        ))
    }
}
