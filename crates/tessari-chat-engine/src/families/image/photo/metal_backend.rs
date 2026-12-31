//! Production `FrameBackend` over streaming TE, resident DiT/LoRA and resident VAE on device.

use candle_core::{DType, Tensor};
use image::RgbImage;
use num_traits::ToPrimitive;

use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::families::image::qwen_image_2_1::{DiTForwardInput, KvCacheMode, PrefixKvCache};
use crate::families::image::qwen_te::Qwen3VlEncoder;

use super::denoise::run_velocity_denoise;
use super::lifecycle::{EncodedText, FrameBackend, RefLatents};
use super::noise::flow_sigmas;
use super::pipeline::Qwen21PhotoEngine;
use super::pixels::{
    pack_vae_latents_to_2d, rgb_to_vae_rgba_tensor, unpack_target_2d_to_5d, vae_decoded_to_rgb,
};
use super::request::PhotoFrameSpec;

impl FrameBackend for Qwen21PhotoEngine {
    fn encode_text(
        &mut self,
        prompt: &str,
        cond_images: &[RgbImage],
        cancel: &CancelToken,
    ) -> Result<EncodedText> {
        cancel.check()?;
        // Fresh streaming TE per encode call; dropped and synchronized before returning so
        // no text-encoder layers remain resident when DiT loads or denoises.
        let mut te = Qwen3VlEncoder::load(
            &self.paths.te_safetensors,
            &self.paths.tokenizer_json,
            &self.device,
        )?;
        let cond = te.encode_rgb_images(prompt, cond_images, cancel, &mut |_| {})?;
        let context = cond.embeds.to_dtype(DType::F32)?;
        if context.rank() != 2 {
            return Err(Error::validation("TE embeds must be 2D [seq, hidden_size]"));
        }
        let img_mask = cond.image_pad_mask.clone();
        drop(cond);
        drop(te);
        self.device.synchronize()?;
        Ok(EncodedText { context, img_mask })
    }

    fn encode_ref_latents(
        &mut self,
        cond_images: &[RgbImage],
        cancel: &CancelToken,
    ) -> Result<RefLatents> {
        if cond_images.is_empty() {
            return Ok(RefLatents {
                latents_2d: Tensor::zeros((0usize, 64usize), DType::F32, &self.device)?,
                grids: Vec::new(),
            });
        }
        self.ensure_vae_loaded()?;
        let mut grids: Vec<[u32; 3]> = Vec::with_capacity(cond_images.len());
        let mut parts: Vec<Tensor> = Vec::with_capacity(cond_images.len());
        for img in cond_images {
            cancel.check()?;
            let hl = img.height() / 16;
            let wl = img.width() / 16;
            grids.push([1u32, hl, wl]);
            let rgba = rgb_to_vae_rgba_tensor(img, &self.device)?;
            let vae_ref = self.vae.as_ref().ok_or_else(|| Error::WeightsNotFound {
                name: "vae not loaded".to_string(),
            })?;
            let z = vae_ref.encode_mu_rgba(&rgba)?;
            drop(rgba);
            parts.push(pack_vae_latents_to_2d(&z)?.to_device(&self.device)?);
        }
        self.device.synchronize()?;
        let refs: Vec<&Tensor> = parts.iter().collect();
        let latents_2d = Tensor::cat(refs.as_slice(), 0usize)?.contiguous()?;
        Ok(RefLatents { latents_2d, grids })
    }

    fn denoise_velocity(
        &mut self,
        req: &PhotoFrameSpec,
        cond: &EncodedText,
        neg: Option<&EncodedText>,
        refs: &RefLatents,
        init_lat: &Tensor,
        cancel: &CancelToken,
    ) -> Result<Tensor> {
        cancel.check()?;
        self.ensure_dit_loaded(&req.sampling.loras)?;
        self.device.synchronize()?;
        cancel.check()?;

        let sigmas = flow_sigmas(req.sampling.schedule_shift, req.steps)?;
        let num_layers = match self.dit.as_ref() {
            Some(d) => d.config().num_layers,
            None => {
                return Err(Error::WeightsNotFound {
                    name: "dit not loaded".to_string(),
                })
            }
        };
        let mut img_shapes: Vec<[u32; 3]> = refs.grids.clone();
        img_shapes.push([1u32, req.height / 16, req.width / 16]);
        let use_kv = req.sampling.use_kv_cache;
        let q_chunk = self.cfg.q_chunk;
        let cfg_scale = req.sampling.cfg;
        let has_neg_for_cfg = neg.is_some() && !req.negative_text.is_empty();

        let mut cond_cache = if use_kv {
            Some(PrefixKvCache::new(num_layers))
        } else {
            None
        };
        let mut neg_cache = if use_kv && neg.is_some() {
            Some(PrefixKvCache::new(num_layers))
        } else {
            None
        };
        let mut cond_step = 0usize;
        let mut neg_step = 0usize;

        let dit = self.dit.as_ref().ok_or_else(|| Error::WeightsNotFound {
            name: "dit not loaded".to_string(),
        })?;

        let mut model_fn = |x: &Tensor, sigma: f64, is_uncond: bool| -> Result<Tensor> {
            let (step_idx, ctx_t, mask, cache_slot) = if is_uncond {
                let s = neg_step;
                neg_step = neg_step.saturating_add(1);
                let nt = neg.ok_or_else(|| {
                    Error::validation("uncond velocity requested without negative encoding")
                })?;
                (s, &nt.context, &nt.img_mask, neg_cache.as_mut())
            } else {
                let s = cond_step;
                cond_step = cond_step.saturating_add(1);
                (s, &cond.context, &cond.img_mask, cond_cache.as_mut())
            };
            let model_input = if refs.latents_2d.dims()[0] == 0 {
                x.contiguous()?
            } else {
                Tensor::cat(&[&refs.latents_2d, x], 0usize)?.contiguous()?
            };
            let kv_mode = if !use_kv {
                KvCacheMode::None
            } else if step_idx == 0 {
                KvCacheMode::Extract
            } else {
                KvCacheMode::Cached
            };
            let ts = sigma
                .to_f32()
                .ok_or_else(|| Error::validation("sigma to f32"))?;
            let mut input = DiTForwardInput {
                latents: &model_input,
                context: ctx_t,
                timestep: ts,
                img_mask: mask.as_slice(),
                img_shapes: img_shapes.as_slice(),
                kv_cache: cache_slot,
                kv_cache_mode: kv_mode,
                q_chunk,
            };
            let out = dit.forward(&mut input)?;
            Ok(out.squeeze(0usize)?.to_dtype(DType::F32)?.contiguous()?)
        };

        let final_lat = run_velocity_denoise(
            init_lat,
            &sigmas,
            cfg_scale,
            has_neg_for_cfg,
            &mut model_fn,
            cancel,
            &mut |_| {},
        )?;
        drop(model_fn);
        self.device.synchronize()?;
        Ok(final_lat)
    }

    fn decode_image(
        &mut self,
        latents: &Tensor,
        h_lat: u32,
        w_lat: u32,
        cancel: &CancelToken,
    ) -> Result<RgbImage> {
        cancel.check()?;
        self.ensure_vae_loaded()?;
        cancel.check()?;
        let hh = usize::try_from(h_lat).map_err(|_| Error::validation("h_lat usize"))?;
        let ww = usize::try_from(w_lat).map_err(|_| Error::validation("w_lat usize"))?;
        let lat5 = unpack_target_2d_to_5d(latents, hh, ww)?.to_device(&self.device)?;
        let vae = self.vae.as_ref().ok_or_else(|| Error::WeightsNotFound {
            name: "vae not loaded".to_string(),
        })?;
        let dec = vae.decode_latents(&lat5)?;
        drop(lat5);
        self.device.synchronize()?;
        let rgb = vae_decoded_to_rgb(&dec)?;
        drop(dec);
        Ok(rgb)
    }
}
