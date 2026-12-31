//! VACE stage functions (conditioning VAE encode, UMT5 encode, UniPC denoise, VAE decode).

use std::path::Path;

use candle_core::{DType, Device, Tensor};
use image::RgbImage;

use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::families::video::umt5::{Umt5Config, Umt5Encoder, Umt5Tokenizer};
use crate::families::video::wan::u8_from_unit_float;
use crate::families::video::wan_vae::{latent_frames_for, WanVae};
use crate::sampler::{apply_cfg, StepProgress, UniPcSampler};
use crate::weights::safetensors::SafetensorsSource;

use super::cond::{
    assemble_vace_context_96, prepend_vace_ref_frames, vace_inactive_reactive, vace_mask_64ch,
};
use super::config::{vace_normal_sigmas, vace_unipc_config_for_steps};
use super::dit::VaceDit;

pub(crate) struct VaceConditioning {
    pub context_96: Tensor,
    pub trim_latent: usize,
    pub t_total: usize,
    pub t_lat: usize,
}

pub(crate) struct VaceCondInput<'a> {
    pub vae: &'a WanVae,
    pub rgb_u8: &'a [u8],
    pub ref_img: Option<&'a RgbImage>,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub strength: f32,
    pub device: &'a Device,
}

pub(crate) struct VaceDenoiseInput<'a> {
    pub vdit: &'a VaceDit,
    pub init_noise: &'a Tensor,
    pub cfg_model: f64,
    pub shift: f64,
    pub steps: usize,
    pub ctx_pos_proj: &'a Tensor,
    pub ctx_neg_proj: Option<&'a Tensor>,
    pub vace_context_96: &'a Tensor,
    pub vace_strength: f32,
}

pub(crate) fn rgb_to_pixels01(
    rgb_u8: &[u8],
    t: usize,
    w: usize,
    h: usize,
    device: &Device,
) -> Result<Tensor> {
    if t == 0 || w == 0 || h == 0 {
        return Err(Error::validation("rgb_to_pixels01 dims must be positive"));
    }
    let expected = t
        .checked_mul(h)
        .and_then(|v| v.checked_mul(w))
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| Error::validation("rgb_to_pixels01 byte count overflow"))?;
    if rgb_u8.len() != expected {
        return Err(Error::validation(format!(
            "rgb_to_pixels01 byte count {} != expected {expected}",
            rgb_u8.len()
        )));
    }
    let vals: Vec<f32> = rgb_u8.iter().map(|&b| f32::from(b) / 255.0).collect();
    let x = Tensor::from_vec(vals, (t, h, w, 3usize), &Device::Cpu)?;
    Ok(x.permute((3usize, 0usize, 1usize, 2usize))?
        .contiguous()?
        .reshape((1usize, 3usize, t, h, w))?
        .to_device(device)?)
}

pub(crate) fn trim_and_map_latent_out(
    z_norm: &Tensor,
    trim_latent: usize,
    t_lat: usize,
) -> Result<Tensor> {
    if t_lat == 0 || z_norm.rank() != 5 {
        return Err(Error::validation("trim_and_map_latent_out invalid dims"));
    }
    let end = trim_latent
        .checked_add(t_lat)
        .ok_or_else(|| Error::validation("trim end overflow"))?;
    if end > z_norm.dims()[2] {
        return Err(Error::validation("trim_latent + t_lat exceeds latent T"));
    }
    let trimmed = z_norm.narrow(2, trim_latent, t_lat)?;
    WanVae::process_latent_out(&trimmed)
}

pub(crate) fn build_vace_conditioning(input: &VaceCondInput<'_>) -> Result<VaceConditioning> {
    let (vae, width, height, frames) = (input.vae, input.width, input.height, input.frames);
    let (device, strength, rgb_u8, ref_img) =
        (input.device, input.strength, input.rgb_u8, input.ref_img);
    let f_usize = usize::try_from(frames).map_err(|_| Error::validation("frames overflow"))?;
    let w_usize = usize::try_from(width).map_err(|_| Error::validation("w overflow"))?;
    let h_usize = usize::try_from(height).map_err(|_| Error::validation("h overflow"))?;
    let t_lat = latent_frames_for(f_usize)?;
    let h_lat = h_usize / 8;
    let w_lat = w_usize / 8;

    let cv = rgb_to_pixels01(rgb_u8, f_usize, w_usize, h_usize, device)?;
    let mask5 = Tensor::ones(
        (1usize, 1usize, f_usize, h_usize, w_usize),
        DType::F32,
        device,
    )?;
    let (inactive01, reactive01) = vace_inactive_reactive(&cv, &mask5, strength)?;
    let in_mu = vae.encode_pixels(&inactive01)?;
    let re_mu = vae.encode_pixels(&reactive01)?;
    let vf32 = Tensor::cat(&[&in_mu, &re_mu], 1)?;
    let mask64_base = vace_mask_64ch(&mask5, t_lat, h_lat, w_lat, false)?;

    match ref_img {
        Some(ri) => {
            let resized = if ri.width() != width || ri.height() != height {
                image::imageops::resize(ri, width, height, image::imageops::FilterType::Triangle)
            } else {
                ri.clone()
            };
            let ref_px5 = rgb_to_pixels01(resized.as_raw(), 1, w_usize, h_usize, device)?;
            let ref_mu = vae.encode_pixels(&ref_px5)?;
            let (vf_ref, m_ref) = prepend_vace_ref_frames(&ref_mu, &vf32, &mask64_base)?;
            let ctx96 = assemble_vace_context_96(&vf_ref, &m_ref)?;
            Ok(VaceConditioning {
                context_96: ctx96,
                trim_latent: 1,
                t_total: t_lat
                    .checked_add(1)
                    .ok_or_else(|| Error::validation("t_total overflow"))?,
                t_lat,
            })
        }
        None => {
            let ctx96 = assemble_vace_context_96(&vf32, &mask64_base)?;
            Ok(VaceConditioning {
                context_96: ctx96,
                trim_latent: 0,
                t_total: t_lat,
                t_lat,
            })
        }
    }
}

pub(crate) fn encode_vace_texts(
    umt5_path: &Path,
    tok_json: &Path,
    prompt: &str,
    neg_effective: &str,
    cfg: f64,
    device: &Device,
) -> Result<(Tensor, Option<Tensor>)> {
    let u_src = SafetensorsSource::open(umt5_path)?;
    let tok = Umt5Tokenizer::from_safetensors_source(&u_src, tok_json)?;
    let enc = Umt5Encoder::new(Umt5Config::umt5_xxl(), device.clone())?;
    let pos = enc
        .encode_text(&u_src, &tok, prompt)?
        .to_device(&Device::Cpu)?;
    let neg_t = if cfg > 1.0 {
        Some(
            enc.encode_text(&u_src, &tok, neg_effective)?
                .to_device(&Device::Cpu)?,
        )
    } else {
        None
    };
    Ok((pos, neg_t))
}

pub(crate) fn denoise_vace_unipc(
    input: &VaceDenoiseInput<'_>,
    cancel: &CancelToken,
    progress: &mut dyn FnMut(StepProgress),
) -> Result<Tensor> {
    let sigmas = vace_normal_sigmas(input.steps, input.shift)?;
    let ucfg = vace_unipc_config_for_steps(input.steps)?;
    let sampler = UniPcSampler::new(ucfg)?;
    let mut model = |x: &Tensor, sigma: f64| -> Result<Tensor> {
        cancel.check()?;
        let t_dit = sigma * 1000.0;
        let v_cond = input.vdit.forward_velocity(
            x,
            t_dit,
            input.ctx_pos_proj,
            input.vace_context_96,
            input.vace_strength,
        )?;
        let v_eff = match input.ctx_neg_proj {
            Some(cn) => {
                let v_uncond = input.vdit.forward_velocity(
                    x,
                    t_dit,
                    cn,
                    input.vace_context_96,
                    input.vace_strength,
                )?;
                apply_cfg(&v_uncond, &v_cond, input.cfg_model)?
            }
            None => v_cond,
        };
        Ok(x.broadcast_sub(&v_eff.affine(sigma, 0.0)?)?)
    };
    sampler.sample(input.init_noise, &sigmas, &mut model, cancel, progress)
}

pub(crate) fn decode_mu_to_rgb_u8(
    vae: &WanVae,
    z_mu: &Tensor,
    frames: u32,
    w: usize,
    h: usize,
) -> Result<Vec<u8>> {
    let px = vae.decode_pixels01(z_mu)?;
    let vals = px
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let t_px = usize::try_from(frames).map_err(|_| Error::validation("frames overflow"))?;
    let frame_elems = w
        .checked_mul(h)
        .ok_or_else(|| Error::validation("spatial element overflow"))?;
    let want_len = t_px
        .checked_mul(frame_elems)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| Error::validation("pixel count overflow"))?;
    if vals.len() != want_len {
        return Err(Error::validation(format!(
            "decoded pixel count {} != expected {want_len}",
            vals.len()
        )));
    }
    let mut bytes = Vec::with_capacity(vals.len());
    for ti in 0..t_px {
        for y in 0..h {
            for x in 0..w {
                for c in 0..3usize {
                    let idx = ((c * t_px + ti) * h + y) * w + x;
                    bytes.push(u8_from_unit_float(vals[idx])?);
                }
            }
        }
    }
    Ok(bytes)
}
