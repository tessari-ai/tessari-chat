//! Typed architecture constants of the local Qwen-Image-2.1 VAE (`vae/config.json`).

/// Architecture parameters verified from local `vae/config.json` and all 238 tensor shapes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaeConfig {
    /// Latent channels (`z_dim = 64`).
    pub z_dim: usize,
    /// Input channels (`in_channels = 4`, RGBA).
    pub in_channels: usize,
    /// Output channels (`out_channels = 4`, RGBA).
    pub out_channels: usize,
    /// Spatial downscale factor (`scale_factor_spatial = 16`).
    pub spatial_factor: usize,
    /// Encoder stage `(in_channels, out_channels)` for stages `0..5`.
    pub enc_stage_channels: [(usize, usize); 5],
    /// Encoder middle block channel width (`768`).
    pub enc_middle_channels: usize,
    /// Decoder stage `(in_channels, out_channels)` for stages `0..5`.
    pub dec_stage_channels: [(usize, usize); 5],
    /// Decoder middle block channel width (`1152`).
    pub dec_middle_channels: usize,
    /// Encoder temporal downsample flags for stages `0..4` (`s = 4` never downsamples).
    pub temperal_downsample: [bool; 4],
    /// Decoder temporal upsample flags for stages `0..4` (`s = 4` never upsamples).
    pub temperal_upsample: [bool; 4],
}

impl VaeConfig {
    /// Build the local Qwen-Image-2.1 VAE configuration (`base_dim = 96`, `decoder_base_dim = 144`).
    pub fn qwen_image_21() -> Self {
        Self {
            z_dim: 64,
            in_channels: 4,
            out_channels: 4,
            spatial_factor: 16,
            enc_stage_channels: [(96, 96), (96, 192), (192, 384), (384, 768), (768, 768)],
            enc_middle_channels: 768,
            dec_stage_channels: [
                (1152, 1152),
                (1152, 1152),
                (1152, 576),
                (576, 288),
                (288, 144),
            ],
            dec_middle_channels: 1152,
            temperal_downsample: [false, true, true, true],
            temperal_upsample: [true, true, true, false],
        }
    }
}

impl Default for VaeConfig {
    fn default() -> Self {
        Self::qwen_image_21()
    }
}
