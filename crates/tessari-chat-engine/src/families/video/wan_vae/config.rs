//! Configuration, temporal lattice formulas and latent normalization constants for Wan VAE.

use candle_core::Tensor;

use crate::error::{Error, Result};

/// Per-channel latent normalization mean applied outside raw VAE encode/decode.
pub const LATENTS_MEAN: [f32; 16] = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517,
    -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
];

/// Per-channel latent normalization std applied outside raw VAE encode/decode.
pub const LATENTS_STD: [f32; 16] = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579,
    1.6382, 1.1253, 2.8251, 1.9160,
];

/// Static shape/scale configuration of the causal 3D Wan VAE.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WanVaeConfig {
    /// Value of `dim` (hidden dimension) for this type.
    pub dim: usize,
    /// Value of `z_dim` (z hidden dimension) for this type.
    pub z_dim: usize,
    /// Value of `dim_mult` (hidden dimension mult) for this type.
    pub dim_mult: [usize; 4],
    /// Value of `num_res_blocks` (num res blocks) for this type.
    pub num_res_blocks: usize,
    /// Value of `temperal_downsample` (temperal downsample) for this type.
    pub temperal_downsample: [bool; 3],
    /// Value of `image_channels` (image channels) for this type.
    pub image_channels: usize,
    /// Value of `conv_out_channels` (conv out channels) for this type.
    pub conv_out_channels: usize,
}

impl WanVaeConfig {
    /// Production Wan 2.1 VAE configuration (194 BF16 parameters).
    pub fn wan_2_1() -> Self {
        Self {
            dim: 96,
            z_dim: 16,
            dim_mult: [1, 2, 4, 4],
            num_res_blocks: 2,
            temperal_downsample: [false, true, true],
            image_channels: 3,
            conv_out_channels: 3,
        }
    }

    /// Small test configuration preserving all downsample/upsample modes and residual shape changes.
    pub fn tiny() -> Self {
        Self {
            dim: 8,
            z_dim: 2,
            dim_mult: [1, 2, 2, 2],
            num_res_blocks: 1,
            temperal_downsample: [false, true, true],
            image_channels: 3,
            conv_out_channels: 3,
        }
    }

    /// Temporal upsample flags are the reverse of `temperal_downsample`.
    pub fn temperal_upsample(&self) -> [bool; 3] {
        let d = self.temperal_downsample;
        [d[2], d[1], d[0]]
    }

    /// Spatial downscale factor (`8` for 3 downsamples).
    pub fn spatial_scale(&self) -> usize {
        1usize << (self.dim_mult.len().saturating_sub(1))
    }
}

/// Validates a pixel frame count lies on the `4k + 1` causal VAE lattice.
pub fn validate_frames_4k_plus_1(frames: usize) -> Result<usize> {
    if frames == 0 || !(frames - 1).is_multiple_of(4) {
        return Err(Error::validation(format!(
            "frames {frames} must be positive on the 4k+1 lattice"
        )));
    }
    Ok(frames)
}

/// Computes latent frame count `(T - 1) / 4 + 1` for a valid `4k + 1` input.
pub fn latent_frames_for(pixel_frames: usize) -> Result<usize> {
    let t = validate_frames_4k_plus_1(pixel_frames)?;
    Ok((t - 1) / 4 + 1)
}

/// Computes decoded pixel frame count `(T_lat - 1) * 4 + 1`.
pub fn pixel_frames_for_latent(latent_frames: usize) -> Result<usize> {
    if latent_frames == 0 {
        return Err(Error::validation("latent_frames must be positive"));
    }
    (latent_frames - 1)
        .checked_mul(4)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| Error::validation("pixel frame count overflow"))
}

/// Computes latent spatial size for a pixel dimension divisible by the spatial scale.
pub fn latent_spatial_dim(pixel_dim: usize) -> Result<usize> {
    if pixel_dim == 0 || !pixel_dim.is_multiple_of(8) {
        return Err(Error::validation(format!(
            "spatial dim {pixel_dim} must be positive and divisible by 8"
        )));
    }
    Ok(pixel_dim / 8)
}

pub(crate) fn pixel_pre_scale(pixels01: &Tensor) -> Result<Tensor> {
    Ok(pixels01
        .to_dtype(candle_core::DType::F32)?
        .affine(2.0, -1.0)?)
}

pub(crate) fn pixel_post_scale(raw: &Tensor) -> Result<Tensor> {
    Ok(raw
        .to_dtype(candle_core::DType::F32)?
        .affine(0.5, 0.5)?
        .clamp(0.0, 1.0)?)
}
