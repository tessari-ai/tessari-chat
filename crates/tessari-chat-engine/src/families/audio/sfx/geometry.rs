//! SAME decoder geometry, chunk planning and overlap stitch packing.

use crate::error::{Error, Result};

use super::config::StableAudioConfig;

pub const SAME_CHUNK_LATENTS: usize = 128;
pub const SAME_CHUNK_OVERLAP: usize = 32;

#[derive(Clone, Debug, PartialEq)]
pub struct SfxSameConfig {
    pub latent_dim: usize,
    pub dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub rope_dims: usize,
    pub rope_theta: f64,
    pub differential: bool,
    pub inner_dim: usize,
    pub depth: usize,
    pub stride: usize,
    pub chunk_size: usize,
    pub patch_size: usize,
    pub downsampling_ratio: usize,
    pub audio_channels: usize,
    pub mapping_out_channels: usize,
    pub conv_mapping: bool,
    pub mask_noise: f32,
    pub medium_architecture: bool,
    pub midpoint_shift: bool,
    pub sin_blocks_last: usize,
}

impl SfxSameConfig {
    pub fn from_sa_config(c: &StableAudioConfig) -> Self {
        let last_mult = c.same_c_mults.last().copied().unwrap_or(1);
        let dim = c.same_channels.saturating_mul(last_mult);
        let head_dim = c.same_dim_heads;
        Self {
            latent_dim: c.latent_dim,
            dim,
            num_heads: dim.checked_div(head_dim).unwrap_or(0),
            head_dim,
            rope_dims: head_dim / 2,
            rope_theta: 10000.0,
            differential: c.same_differential,
            inner_dim: dim.saturating_mul(3),
            depth: c
                .same_decoder_transformer_depths
                .first()
                .copied()
                .unwrap_or(0),
            stride: c.pretransform_encoder_stride,
            chunk_size: c.pretransform_encoder_chunk_size,
            patch_size: c.pretransform_patch_size,
            downsampling_ratio: c.downsampling_ratio,
            audio_channels: c.audio_channels,
            mapping_out_channels: c.same_decoder_out_channels,
            conv_mapping: c.same_decoder_conv_mapping,
            mask_noise: c.same_decoder_mask_noise,
            medium_architecture: c.medium_architecture,
            midpoint_shift: c.same_chunk_midpoint_shift,
            sin_blocks_last: c
                .same_decoder_sinusoidal_blocks
                .last()
                .copied()
                .unwrap_or(0),
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.latent_dim == 0
            || self.dim == 0
            || self.num_heads == 0
            || self.head_dim == 0
            || self.inner_dim == 0
            || self.depth == 0
            || self.stride == 0
            || self.chunk_size == 0
            || self.patch_size == 0
            || self.downsampling_ratio == 0
            || self.audio_channels == 0
            || self.mapping_out_channels == 0
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
            || !self.mask_noise.is_finite()
            || self.mask_noise < 0.0
        {
            return Err(Error::validation(
                "SfxSameConfig non-positive or non-finite field",
            ));
        }
        let hd_prod = self
            .num_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| Error::validation("SAME heads*head_dim overflow"))?;
        let ratio_prod = self
            .stride
            .checked_mul(self.patch_size)
            .ok_or_else(|| Error::validation("SAME stride*patch_size overflow"))?;
        let map_prod = self
            .audio_channels
            .checked_mul(self.patch_size)
            .ok_or_else(|| Error::validation("SAME channels*patch_size overflow"))?;
        if self.dim != hd_prod
            || self.downsampling_ratio != ratio_prod
            || self.mapping_out_channels != map_prod
            || !self.head_dim.is_multiple_of(2)
            || self.rope_dims > self.head_dim
            || !self.rope_dims.is_multiple_of(2)
            || !self.chunk_size.is_multiple_of(self.stride)
        {
            return Err(Error::validation(
                "SAME config dimension consistency mismatch",
            ));
        }
        Ok(())
    }
}

pub fn same_block_tokens(cfg: &SfxSameConfig, graph_latents: usize) -> Result<usize> {
    cfg.validate()?;
    if cfg.medium_architecture {
        let s1 = cfg
            .stride
            .checked_add(1)
            .ok_or_else(|| Error::validation("stride+1 overflow"))?;
        return graph_latents
            .checked_mul(s1)
            .ok_or_else(|| Error::validation("medium block_tokens overflow"));
    }
    let extra = cfg
        .chunk_size
        .checked_div(cfg.stride)
        .ok_or_else(|| Error::validation("chunk_size/stride division failed"))?;
    cfg.chunk_size
        .checked_add(extra)
        .ok_or_else(|| Error::validation("block_tokens overflow"))
}

pub fn decoder_graph_latents(
    cfg: &SfxSameConfig,
    latent_tokens: usize,
    chunked: bool,
) -> Result<usize> {
    cfg.validate()?;
    if chunked && latent_tokens > SAME_CHUNK_LATENTS {
        return Ok(SAME_CHUNK_LATENTS);
    }
    if !cfg.medium_architecture && cfg.midpoint_shift {
        let mult = cfg
            .chunk_size
            .checked_div(cfg.stride)
            .filter(|&m| m > 0)
            .ok_or_else(|| Error::validation("chunk alignment multiple invalid"))?;
        let r = latent_tokens
            .div_ceil(mult)
            .checked_mul(mult)
            .ok_or_else(|| Error::validation("graph_latents round_up overflow"))?;
        return Ok(r);
    }
    Ok(latent_tokens)
}

pub fn decode_starts(latent_tokens: usize, chunked: bool) -> Result<Vec<usize>> {
    if latent_tokens == 0 {
        return Err(Error::validation(
            "latent_tokens must be positive for starts",
        ));
    }
    if !chunked || latent_tokens <= SAME_CHUNK_LATENTS {
        return Ok(vec![0]);
    }
    let hop = SAME_CHUNK_LATENTS
        .checked_sub(SAME_CHUNK_OVERLAP)
        .ok_or_else(|| Error::validation("chunk hop underflow"))?;
    let final_start = latent_tokens
        .checked_sub(SAME_CHUNK_LATENTS)
        .ok_or_else(|| Error::validation("final start underflow"))?;
    let mut starts = Vec::new();
    let mut start = 0usize;
    while start <= final_start {
        starts.push(start);
        match start.checked_add(hop) {
            Some(next) => start = next,
            None => break,
        }
    }
    if starts.last().copied() != Some(final_start) {
        starts.push(final_start);
    }
    Ok(starts)
}

pub fn stitch_chunks(
    chunk_bct_flat: &[Vec<f32>],
    cfg: &SfxSameConfig,
    batch: usize,
    starts: &[usize],
    latent_tokens: usize,
    chunked: bool,
) -> Result<Vec<f32>> {
    if batch == 0 || starts.is_empty() || starts.len() != chunk_bct_flat.len() {
        return Err(Error::validation(
            "stitch batch or chunk/start count mismatch",
        ));
    }
    let graph_latents = decoder_graph_latents(cfg, latent_tokens, chunked)?;
    let ratio = cfg.downsampling_ratio;
    let channels = cfg.audio_channels;
    let fpc = graph_latents
        .checked_mul(ratio)
        .ok_or_else(|| Error::validation("frames_per_chunk overflow"))?;
    let total_frames = latent_tokens
        .checked_mul(ratio)
        .ok_or_else(|| Error::validation("total_frames overflow"))?;
    let per_chunk_flat = batch
        .checked_mul(channels)
        .and_then(|v| v.checked_mul(fpc))
        .ok_or_else(|| Error::validation("chunk flat size overflow"))?;
    let total_flat = batch
        .checked_mul(total_frames)
        .and_then(|v| v.checked_mul(channels))
        .ok_or_else(|| Error::validation("total output size overflow"))?;
    let half_overlap = (SAME_CHUNK_OVERLAP / 2)
        .checked_mul(ratio)
        .ok_or_else(|| Error::validation("half overlap overflow"))?;

    let mut out = vec![0.0f32; total_flat];
    for (ci, &start) in starts.iter().enumerate() {
        let chunk = &chunk_bct_flat[ci];
        if chunk.len() != per_chunk_flat {
            return Err(Error::validation("chunk decoded flat length mismatch"));
        }
        let first = ci == 0;
        let last = ci.checked_add(1) == Some(starts.len());
        let out_start = if chunked && latent_tokens > SAME_CHUNK_LATENTS && last {
            total_frames
                .checked_sub(fpc)
                .ok_or_else(|| Error::validation("stitch out_start underflow"))?
        } else {
            start
                .checked_mul(ratio)
                .ok_or_else(|| Error::validation("stitch start*ratio overflow"))?
        };
        let left = if first { 0 } else { half_overlap };
        let right = if last {
            fpc
        } else {
            fpc.saturating_sub(half_overlap)
        };
        if left >= right {
            continue;
        }
        for b in 0..batch {
            for c in 0..channels {
                let src_base = b
                    .checked_mul(channels)
                    .and_then(|v| v.checked_add(c))
                    .and_then(|v| v.checked_mul(fpc))
                    .ok_or_else(|| Error::validation("stitch src index overflow"))?;
                let lo = src_base
                    .checked_add(left)
                    .ok_or_else(|| Error::validation("lo"))?;
                let hi = src_base
                    .checked_add(right)
                    .ok_or_else(|| Error::validation("hi"))?;
                let slice = chunk
                    .get(lo..hi)
                    .ok_or_else(|| Error::validation("stitch src slice"))?;
                for (k, &val) in slice.iter().enumerate() {
                    let dst_frame = out_start
                        .checked_add(left)
                        .and_then(|v| v.checked_add(k))
                        .ok_or_else(|| Error::validation("dst_frame overflow"))?;
                    if dst_frame >= total_frames {
                        continue;
                    }
                    let dst_idx = b
                        .checked_mul(total_frames)
                        .and_then(|v| v.checked_add(dst_frame))
                        .and_then(|v| v.checked_mul(channels))
                        .and_then(|v| v.checked_add(c))
                        .ok_or_else(|| Error::validation("dst_idx overflow"))?;
                    if let Some(slot) = out.get_mut(dst_idx) {
                        *slot = val;
                    }
                }
            }
        }
    }
    Ok(out)
}
