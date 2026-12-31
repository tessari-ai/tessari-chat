//! Stable Audio 3 Small SFX resolved typed config and validation.

use crate::error::{Error, Result};
use num_traits::ToPrimitive;

use super::rawcfg::RootRaw;

pub use super::t5config::T5GemmaConfig;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct StableAudioConfig {
    pub sample_size: usize,
    pub sample_rate: u32,
    pub audio_channels: usize,
    pub io_channels: usize,
    pub latent_dim: usize,
    pub downsampling_ratio: usize,
    pub patch_size: usize,
    pub pretransform_patch_size: usize,
    pub pretransform_encoder_chunk_size: usize,
    pub pretransform_encoder_stride: usize,
    pub latent_align: usize,
    pub same_encoder_in_channels: usize,
    pub same_decoder_out_channels: usize,
    pub same_channels: usize,
    pub same_dim_heads: usize,
    pub same_c_mults: Vec<usize>,
    pub same_strides: Vec<usize>,
    pub same_decoder_transformer_depths: Vec<usize>,
    pub same_decoder_sinusoidal_blocks: Vec<usize>,
    pub same_decoder_conv_mapping: bool,
    pub same_decoder_mask_noise: f32,
    pub same_differential: bool,
    pub same_variable_stride: bool,
    pub same_chunk_midpoint_shift: bool,
    pub medium_architecture: bool,
    pub cond_dim: usize,
    pub prompt_max_length: usize,
    pub prompt_conditioner_type: String,
    pub seconds_min: f64,
    pub seconds_max: f64,
    pub diffusion_type: String,
    pub diffusion_objective: String,
    pub embed_dim: usize,
    pub depth: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub cond_token_dim: usize,
    pub global_cond_dim: usize,
    pub local_add_cond_dim: usize,
    pub num_memory_tokens: usize,
    pub differential_attention: bool,
    pub distribution_shift_type: String,
    pub distribution_shift_base_shift: f32,
    pub distribution_shift_max_shift: f32,
    pub distribution_shift_min_length: i64,
    pub distribution_shift_max_length: i64,
    pub distribution_shift_use_sine: bool,
}

impl StableAudioConfig {
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let r: RootRaw = serde_json::from_slice(bytes)
            .map_err(|e| Error::validation(format!("invalid SFX model_config.json: {e}")))?;
        let pre = r.model.pretransform.config;
        let patch_size = pre.pretransform.config.patch_size;
        let stride = *pre
            .encoder
            .config
            .strides
            .first()
            .ok_or_else(|| Error::validation("encoder strides empty"))?;
        let enc_chunk = pre.encoder.config.chunk_size;
        if pre.decoder.config.chunk_size != enc_chunk
            || patch_size != pre.pretransform.config.patch_size
        {
            return Err(Error::validation(
                "encoder/decoder chunk or patch size mismatch",
            ));
        }
        let downsampling_ratio = stride
            .checked_mul(patch_size)
            .ok_or_else(|| Error::validation("downsampling ratio overflow"))?;
        let latent_align = enc_chunk.checked_div(stride).unwrap_or(0);
        if stride == 0 || latent_align == 0 || !enc_chunk.is_multiple_of(stride) {
            return Err(Error::validation("encoder stride/chunk alignment invalid"));
        }
        let dc = &pre.decoder.config;
        let ec = &pre.encoder.config;

        let cond_items = &r.model.conditioning.configs;
        let prompt_item = cond_items
            .iter()
            .find(|c| c.id == "prompt")
            .ok_or_else(|| Error::validation("conditioning prompt item missing"))?;
        let sec_item = cond_items
            .iter()
            .find(|c| c.id == "seconds_total")
            .ok_or_else(|| Error::validation("conditioning seconds_total item missing"))?;
        let prompt_max = prompt_item.config.max_length.unwrap_or(0);
        let sec_min = sec_item.config.min_val.unwrap_or(-1.0);
        let sec_max = sec_item.config.max_val.unwrap_or(-1.0);

        let diff = &r.model.diffusion;
        let dcfg = &diff.config;
        let shift = diff.sampling_distribution_shift_options.as_ref();
        let shift_type = shift
            .and_then(|s| s.kind.clone())
            .unwrap_or_else(|| "logsnr".to_string());
        let num_heads = dcfg.num_heads;
        let head_dim = dcfg.embed_dim.checked_div(num_heads).unwrap_or(0);
        let medium = dcfg.embed_dim >= 1536 || dcfg.depth >= 24;

        let cfg = Self {
            sample_size: r.sample_size,
            sample_rate: r.sample_rate,
            audio_channels: r.audio_channels,
            io_channels: r.model.io_channels,
            latent_dim: pre.latent_dim,
            downsampling_ratio,
            patch_size,
            pretransform_patch_size: patch_size,
            pretransform_encoder_chunk_size: enc_chunk,
            pretransform_encoder_stride: stride,
            latent_align,
            same_encoder_in_channels: ec.in_channels,
            same_decoder_out_channels: dc.out_channels,
            same_channels: ec.channels,
            same_dim_heads: ec.dim_heads,
            same_c_mults: ec.c_mults.clone(),
            same_strides: dc.strides.clone(),
            same_decoder_transformer_depths: dc.transformer_depths.clone(),
            same_decoder_sinusoidal_blocks: dc.sinusoidal_blocks.clone(),
            same_decoder_conv_mapping: dc.conv_mapping,
            same_decoder_mask_noise: dc.mask_noise,
            same_differential: dc.differential,
            same_variable_stride: dc.variable_stride,
            same_chunk_midpoint_shift: ec.chunk_midpoint_shift || dc.chunk_midpoint_shift,
            medium_architecture: medium,
            cond_dim: r.model.conditioning.cond_dim,
            prompt_max_length: prompt_max,
            prompt_conditioner_type: prompt_item.kind.clone(),
            seconds_min: sec_min,
            seconds_max: sec_max,
            diffusion_type: diff.kind.clone(),
            diffusion_objective: diff.diffusion_objective.clone(),
            embed_dim: dcfg.embed_dim,
            depth: dcfg.depth,
            num_heads,
            head_dim,
            cond_token_dim: dcfg.cond_token_dim,
            global_cond_dim: dcfg.global_cond_dim,
            local_add_cond_dim: dcfg.local_add_cond_dim,
            num_memory_tokens: dcfg.num_memory_tokens,
            differential_attention: dcfg
                .attn_kwargs
                .as_ref()
                .map(|a| a.differential)
                .unwrap_or(false),
            distribution_shift_type: shift_type,
            distribution_shift_base_shift: shift.and_then(|s| s.base_shift).unwrap_or(0.5),
            distribution_shift_max_shift: shift.and_then(|s| s.max_shift).unwrap_or(1.15),
            distribution_shift_min_length: shift.and_then(|s| s.min_length).unwrap_or(256),
            distribution_shift_max_length: shift.and_then(|s| s.max_length).unwrap_or(4096),
            distribution_shift_use_sine: shift.and_then(|s| s.use_sine).unwrap_or(false),
        };
        if dcfg.io_channels != cfg.io_channels
            || pre.latent_dim != cfg.latent_dim
            || pre.pretransform.config.channels != r.audio_channels
        {
            return Err(Error::validation(
                "SFX io/latent channel consistency mismatch",
            ));
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.sample_size == 0
            || self.sample_rate == 0
            || self.audio_channels == 0
            || self.io_channels == 0
            || self.latent_dim == 0
            || self.downsampling_ratio == 0
            || self.patch_size == 0
            || self.pretransform_encoder_stride == 0
            || self.latent_align == 0
            || self.embed_dim == 0
            || self.depth == 0
            || self.num_heads == 0
            || self.head_dim == 0
            || !self.head_dim.is_multiple_of(2)
            || self.cond_dim == 0
            || self.prompt_max_length == 0
            || !self.seconds_min.is_finite()
            || !self.seconds_max.is_finite()
            || self.seconds_max <= self.seconds_min
        {
            return Err(Error::validation(
                "SFX config non-positive or non-finite field",
            ));
        }
        if self.io_channels != self.latent_dim
            || self.downsampling_ratio
                != self
                    .patch_size
                    .saturating_mul(self.pretransform_encoder_stride)
            || !self
                .pretransform_encoder_chunk_size
                .is_multiple_of(self.pretransform_encoder_stride)
            || self.latent_align
                != self.pretransform_encoder_chunk_size / self.pretransform_encoder_stride
            || !self.embed_dim.is_multiple_of(self.num_heads)
            || self.head_dim != self.embed_dim / self.num_heads
        {
            return Err(Error::validation("SFX config cross-dimension mismatch"));
        }
        if self.prompt_conditioner_type != "t5gemma"
            || self.diffusion_type != "dit"
            || self.diffusion_objective != "rf_denoiser"
            || self.cond_dim != self.cond_token_dim
            || self.global_cond_dim != self.cond_dim
            || self.distribution_shift_min_length >= self.distribution_shift_max_length
            || self.same_strides.last().copied() != Some(self.pretransform_encoder_stride)
        {
            return Err(Error::validation(
                "SFX config type/dimension contract mismatch",
            ));
        }
        Ok(())
    }

    pub fn max_seconds(&self) -> f64 {
        self.sample_size.to_f64().unwrap_or(0.0) / f64::from(self.sample_rate)
    }
}
