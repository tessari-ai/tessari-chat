//! Qwen-Image-2.1 VAE public model wrapper (`encode_mu_rgba`, `decode_latents`, strict key load).

use candle_core::{DType, Device, Tensor};

use super::blocks::mid_block;
use super::config::VaeConfig;
use super::latents_const::{LATENTS_MEAN, LATENTS_STD};
use super::norm::{conv2d_5d, rms_norm};
use super::stages::{down_stage, up_stage};
use super::weights::{load_vae_weights, VaeWeights};
use crate::error::{Error, Result};
use crate::weights::safetensors::SafetensorsSource;

/// Loaded Qwen-Image-2.1 VAE holding all 238 F32 tensors on `device`.
#[derive(Clone, Debug)]
pub struct Qwen21Vae {
    weights: VaeWeights,
    config: VaeConfig,
}

fn to_5d_f32(x: &Tensor, channels: usize, label: &str) -> Result<Tensor> {
    let x5 = match x.rank() {
        4 => x.unsqueeze(2usize)?,
        5 => x.clone(),
        _ => {
            return Err(Error::validation(format!(
                "{label} expects 4D [B,C,H,W] or 5D [B,C,1,H,W] input"
            )))
        }
    };
    if x5.dims()[1] != channels || x5.dims()[2] != 1 {
        return Err(Error::validation(format!(
            "{label} expected channels {channels} and T=1, got dims {:?}",
            x5.dims()
        )));
    }
    Ok(x5.to_dtype(DType::F32)?)
}

fn stat_tensor(vals: &[f32; 64], channels: usize, device: &Device) -> Result<Tensor> {
    if vals.len() != channels || channels != 64 {
        return Err(Error::validation(
            "latent stat array length must equal z_dim 64",
        ));
    }
    let shape = [1usize, channels, 1, 1, 1];
    Ok(Tensor::from_slice(
        vals.as_slice(),
        shape.as_slice(),
        device,
    )?)
}

impl Qwen21Vae {
    /// Load all 238 VAE weights strictly (zero missing, zero unused) as F32 on `device`.
    pub fn load_strict(source: &SafetensorsSource, device: &Device) -> Result<Self> {
        let weights = load_vae_weights(source, device)?;
        Ok(Self {
            weights,
            config: VaeConfig::qwen_image_21(),
        })
    }

    /// Number of strictly accounted VAE parameter tensors held in memory (`238` for full local VAE).
    pub fn loaded_key_count(&self) -> usize {
        self.weights.len()
    }

    /// VAE architecture config.
    pub fn config(&self) -> &VaeConfig {
        &self.config
    }

    /// Encode RGBA pixels in `[0, 1]` (`[B, 4, H, W]` or `[B, 4, 1, H, W]`) into normalized latents `(mu - mean) / std`.
    pub fn encode_mu_rgba(&self, rgba_01: &Tensor) -> Result<Tensor> {
        let x5 = to_5d_f32(rgba_01, self.config.in_channels, "encode_mu_rgba")?;
        let spatial = self.config.spatial_factor;
        let h = x5.dims()[3];
        let w = x5.dims()[4];
        if h == 0 || w == 0 || !h.is_multiple_of(spatial) || !w.is_multiple_of(spatial) {
            return Err(Error::validation(format!(
                "encode_mu_rgba H={h} W={w} must be positive multiples of {spatial}"
            )));
        }
        let xn = x5.affine(2.0, -1.0)?;
        let w_ref = &self.weights;
        let mut x = conv2d_5d(
            &xn,
            w_ref.get("encoder.conv1.weight")?,
            Some(w_ref.get("encoder.conv1.bias")?),
            1,
            1,
        )?;
        for stage in 0..5 {
            x = down_stage(w_ref, &self.config, stage, &x)?;
        }
        x = mid_block(w_ref, "encoder.middle", &x)?;
        x = rms_norm(&x, w_ref.get("encoder.head.0.gamma")?)?.silu()?;
        x = conv2d_5d(
            &x,
            w_ref.get("encoder.head.2.weight")?,
            Some(w_ref.get("encoder.head.2.bias")?),
            1,
            1,
        )?;
        let quant = conv2d_5d(
            &x,
            w_ref.get("conv1.weight")?,
            Some(w_ref.get("conv1.bias")?),
            0,
            1,
        )?;
        let mu = quant.narrow(1usize, 0, self.config.z_dim)?;
        let mean = stat_tensor(&LATENTS_MEAN, self.config.z_dim, x5.device())?;
        let std = stat_tensor(&LATENTS_STD, self.config.z_dim, x5.device())?;
        Ok(mu.broadcast_sub(&mean)?.broadcast_div(&std)?)
    }

    /// Decode normalized latents `z` (`[B, 64, 1, H_lat, W_lat]` or 4D) into raw 5D `[B, 4, 1, H, W]` in `[-1, 1]`.
    pub fn decode_latents(&self, normalized_latents: &Tensor) -> Result<Tensor> {
        let z = to_5d_f32(normalized_latents, self.config.z_dim, "decode_latents")?;
        let mean = stat_tensor(&LATENTS_MEAN, self.config.z_dim, z.device())?;
        let std = stat_tensor(&LATENTS_STD, self.config.z_dim, z.device())?;
        let z_un = z.broadcast_mul(&std)?.broadcast_add(&mean)?;
        let w_ref = &self.weights;
        let mut x = conv2d_5d(
            &z_un,
            w_ref.get("conv2.weight")?,
            Some(w_ref.get("conv2.bias")?),
            0,
            1,
        )?;
        x = conv2d_5d(
            &x,
            w_ref.get("decoder.conv1.weight")?,
            Some(w_ref.get("decoder.conv1.bias")?),
            1,
            1,
        )?;
        x = mid_block(w_ref, "decoder.middle", &x)?;
        for stage in 0..5 {
            x = up_stage(w_ref, &self.config, stage, &x)?;
        }
        x = rms_norm(&x, w_ref.get("decoder.head.0.gamma")?)?.silu()?;
        let out = conv2d_5d(
            &x,
            w_ref.get("decoder.head.2.weight")?,
            Some(w_ref.get("decoder.head.2.bias")?),
            1,
            1,
        )?;
        Ok(out.clamp(-1.0, 1.0)?)
    }
}
