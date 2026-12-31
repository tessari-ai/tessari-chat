//! T2V stage implementations (UMT5 encode, DiT denoise to `z_mu`, VAE decode to RGB bytes).

use std::path::Path;

use candle_core::{DType, Device, Tensor};

use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::sampler::{apply_cfg, euler_sample, StepProgress};
use crate::weights::gguf::GgufSource;
use crate::weights::lora::load_lora_file;
use crate::weights::safetensors::SafetensorsSource;

use super::config::WanDitConfig;
use super::dit::WanDit;
use super::lora_map::{audit_fastwan_lora_keys, require_clean_lora_audit};
use super::pipeline::WanT2VRequest;
use super::schedule::wan_t2v_simple_sigmas;
use super::spec::{seeded_latent_noise, u8_from_unit_float};
use crate::families::video::umt5::{Umt5Config, Umt5Encoder, Umt5Tokenizer};
use crate::families::video::wan_vae::{latent_frames_for, WanVae, WanVaeConfig};

pub(crate) fn encode_prompts(
    umt5_path: &Path,
    tok_json: &Path,
    prompt: &str,
    neg: &str,
    cfg: f64,
    device: &Device,
) -> Result<(Tensor, Option<Tensor>)> {
    let u_src = SafetensorsSource::open(umt5_path)?;
    let tok = Umt5Tokenizer::from_safetensors_source(&u_src, tok_json)?;
    let enc = Umt5Encoder::new(Umt5Config::umt5_xxl(), device.clone())?;
    let pos = enc.encode_text(&u_src, &tok, prompt)?;
    let neg_t = if cfg > 1.0 {
        Some(enc.encode_text(&u_src, &tok, neg)?)
    } else {
        None
    };
    Ok((pos, neg_t))
}

pub(crate) struct DenoiseStageInput<'a> {
    pub dit_path: &'a Path,
    pub lora_path: Option<&'a Path>,
    pub lora_strength: f32,
    pub z_pos: &'a Tensor,
    pub z_neg: Option<&'a Tensor>,
    pub req: &'a WanT2VRequest,
    pub cancel: &'a CancelToken,
    pub progress: &'a mut dyn FnMut(StepProgress),
}

pub(crate) fn run_denoise_to_mu(
    input: DenoiseStageInput<'_>,
    cfg_dit: &WanDitConfig,
    device: &Device,
) -> Result<Tensor> {
    let DenoiseStageInput {
        dit_path,
        lora_path,
        lora_strength,
        z_pos,
        z_neg,
        req,
        cancel,
        progress,
    } = input;
    let gguf = GgufSource::open(dit_path)?;
    let lora_model = match (lora_path, lora_strength > 0.0) {
        (Some(lp), true) => {
            let l_src = SafetensorsSource::open(lp)?;
            let rep = audit_fastwan_lora_keys(&l_src.keys(), cfg_dit);
            require_clean_lora_audit(&rep, 1459)?;
            drop(l_src);
            Some(load_lora_file(lp, lora_strength, device, DType::F32)?)
        }
        _ => None,
    };
    let eff_strength = if lora_model.is_some() {
        lora_strength
    } else {
        0.0
    };
    let z_out = {
        let dit = WanDit::load(
            &gguf,
            cfg_dit.clone(),
            device.clone(),
            lora_model.as_ref(),
            eff_strength,
        )?;
        let ctx_pos = dit.text_embedding(z_pos)?;
        let ctx_neg = match z_neg {
            Some(zn) => Some(dit.text_embedding(zn)?),
            None => None,
        };
        let f_usize =
            usize::try_from(req.frames).map_err(|_| Error::validation("frames overflow"))?;
        let t_lat = latent_frames_for(f_usize)?;
        let h_lat =
            usize::try_from(req.height / 8).map_err(|_| Error::validation("h_lat overflow"))?;
        let w_lat =
            usize::try_from(req.width / 8).map_err(|_| Error::validation("w_lat overflow"))?;
        let init_x = seeded_latent_noise(t_lat, h_lat, w_lat, dit.config.in_dim, req.seed, device)?;
        let sigmas = wan_t2v_simple_sigmas(req.steps, req.shift)?;
        let mut model = |x: &Tensor, sigma: f64| -> Result<Tensor> {
            cancel.check()?;
            let t_dit = sigma * 1000.0;
            let v_cond = dit.forward_velocity(x, t_dit, &ctx_pos)?;
            let v_eff = match &ctx_neg {
                Some(cn) => {
                    let v_uncond = dit.forward_velocity(x, t_dit, cn)?;
                    apply_cfg(&v_uncond, &v_cond, req.cfg)?
                }
                None => v_cond,
            };
            Ok(x.broadcast_sub(&v_eff.affine(sigma, 0.0)?)?)
        };
        euler_sample(&mut model, &init_x, &sigmas, cancel, progress)?
    };
    let z_mu = WanVae::process_latent_out(&z_out)?;
    Ok(z_mu)
}

pub(crate) fn decode_latents_to_rgb(
    vae_path: &Path,
    z_mu: &Tensor,
    frames: u32,
    w_px: usize,
    h_px: usize,
    device: &Device,
) -> Result<Vec<u8>> {
    let v_src = SafetensorsSource::open(vae_path)?;
    let vae = WanVae::load(&v_src, WanVaeConfig::wan_2_1(), device.clone())?;
    let px = vae.decode_pixels01(z_mu)?;
    let vals = px
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let t_px = usize::try_from(frames).map_err(|_| Error::validation("frames overflow"))?;
    let frame_elems = w_px
        .checked_mul(h_px)
        .ok_or_else(|| Error::validation("spatial element overflow"))?;
    if vals.len()
        != t_px
            .checked_mul(frame_elems)
            .and_then(|v| v.checked_mul(3))
            .unwrap_or(0)
    {
        return Err(Error::validation(
            "decoded pixel tensor size mismatch with requested dims",
        ));
    }
    let mut bytes = Vec::with_capacity(vals.len());
    for ti in 0..t_px {
        for y in 0..h_px {
            for x in 0..w_px {
                for c in 0..3usize {
                    let idx = ((c * t_px + ti) * h_px + y) * w_px + x;
                    bytes.push(u8_from_unit_float(vals[idx])?);
                }
            }
        }
    }
    Ok(bytes)
}
