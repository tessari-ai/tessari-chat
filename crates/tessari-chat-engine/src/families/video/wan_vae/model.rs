//! Top-level `WanVae` load and pixel/latent encode/decode pipeline.

use std::collections::BTreeSet;

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::weights::safetensors::SafetensorsSource;
use crate::weights::tracker::StrictLoadTracker;

use super::assembly::build_plan;
use super::blocks::{conv3d_causal_raw, ensure_finite, StreamState};
use super::chunk::{
    decode_chunk_slices, encode_chunk_slices, peak_window_latent_frames, MAX_CHUNK_LATENT_FRAMES,
};
use super::config::{
    pixel_post_scale, pixel_pre_scale, validate_frames_4k_plus_1, WanVaeConfig, LATENTS_MEAN,
    LATENTS_STD,
};
use super::decoder::{run_decoder, DecoderStream};
use super::encoder::run_encoder;
use super::plan::VaePlan;
use super::topology::{decoder_cache_slots, encoder_cache_slots, expected_param_shapes};
use super::weights::{load_weights, WanVaeWeights};

/// Wan 2.1 causal 3D video VAE (`z_dim = 16`, spatial `/8`, temporal `4k + 1`).
pub struct WanVae {
    /// Value of `config` (config) for this type.
    pub config: WanVaeConfig,
    pub(crate) weights: WanVaeWeights,
    pub(crate) device: Device,
    pub(crate) plan: VaePlan,
}

fn cat_time(parts: &[Tensor]) -> Result<Tensor> {
    if parts.is_empty() {
        return Err(Error::validation(
            "VAE temporal chunk concatenation got zero chunks",
        ));
    }
    let refs: Vec<&Tensor> = parts.iter().collect();
    Ok(Tensor::cat(&refs, 2)?)
}

impl WanVae {
    /// Loads all topology tensors with strict key accounting (`0` missing, `0` unaccounted).
    pub fn load(source: &SafetensorsSource, config: WanVaeConfig, device: Device) -> Result<Self> {
        let shapes = expected_param_shapes(&config);
        let expected: BTreeSet<String> = shapes.keys().map(|k| k.to_string()).collect();
        let src_set: BTreeSet<String> = source.keys().into_iter().collect();
        let mut tracker = StrictLoadTracker::new(expected, src_set);
        let weights = load_weights(source, &config, &device, &mut tracker)?;
        tracker.finish(&[])?;
        let plan = build_plan(&config);
        Ok(Self {
            config,
            weights,
            device,
            plan,
        })
    }

    /// Encodes `[B, 3, T, H, W]` pixels in `[0, 1]` to raw `mu` (`z_mu`) before mean/std normalization.
    pub fn encode_pixels(&self, pixels01: &Tensor) -> Result<Tensor> {
        ensure_finite(pixels01, "pixels01")?;
        let px = pixels01.to_device(&self.device)?;
        let d = px.dims();
        if d.len() != 5 || d[1] != self.config.image_channels {
            return Err(Error::validation(format!(
                "encode_pixels expects [B, {}, T, H, W], got {:?}",
                self.config.image_channels, d
            )));
        }
        let t = validate_frames_4k_plus_1(d[2])?;
        let scale = self.config.spatial_scale();
        if !d[3].is_multiple_of(scale) || !d[4].is_multiple_of(scale) {
            return Err(Error::validation(
                "encode_pixels spatial dims must be divisible by spatial scale",
            ));
        }
        let xp = pixel_pre_scale(&px)?;
        let slices = encode_chunk_slices(t)?;
        let n_chunks = slices.len();
        let mut stream_state = if n_chunks > 1 {
            Some(StreamState::new(encoder_cache_slots(&self.plan.encoder)))
        } else {
            None
        };
        let mut parts: Vec<Tensor> = Vec::new();
        for (i, &(s, e)) in slices.iter().enumerate() {
            let is_final = i + 1 == n_chunks;
            let xs = xp.narrow(2, s, e.saturating_sub(s))?;
            if let Some(y) =
                run_encoder(&self.plan, &self.weights, &xs, &mut stream_state, is_final)?
            {
                parts.push(y);
            }
        }
        let enc_all = cat_time(&parts)?;
        let c1_out = conv3d_causal_raw(&enc_all, None, &self.weights, &self.plan.conv1)?;
        Ok(c1_out.narrow(1, 0, self.config.z_dim)?)
    }

    /// Decodes raw `mu` (`z_mu`) back to pixels in `[0, 1]` (`clamp((raw + 1) / 2, 0, 1)`).
    pub fn decode_pixels01(&self, z_mu: &Tensor) -> Result<Tensor> {
        ensure_finite(z_mu, "z_mu")?;
        let zm = z_mu.to_device(&self.device)?;
        if zm.rank() != 5 || zm.dims()[1] != self.config.z_dim || zm.dims()[2] == 0 {
            return Err(Error::validation(format!(
                "decode_pixels01 expects non-empty [B, {}, T_lat, H, W], got {:?}",
                self.config.z_dim,
                zm.dims()
            )));
        }
        let slices = decode_chunk_slices(zm.dims()[2])?;
        let n_chunks = slices.len();
        let mut stream_state = if n_chunks > 1 {
            Some(StreamState::new(decoder_cache_slots(&self.plan.decoder)))
        } else {
            None
        };
        let xc = conv3d_causal_raw(&zm, None, &self.weights, &self.plan.conv2)?;
        let mut all_chunks: Vec<Tensor> = Vec::new();
        for &(s, e) in &slices {
            let xs = xc.narrow(2, s, e.saturating_sub(s))?;
            let produced = run_decoder(&self.plan, &self.weights, &xs, &mut stream_state)?;
            all_chunks.extend(produced);
        }
        let raw = cat_time(&all_chunks)?;
        pixel_post_scale(&raw)
    }

    /// Chunk-streaming variant of `decode_pixels01` driving explicit per-window state handoff.
    pub fn decode_pixels01_chunked(&self, z_mu: &Tensor) -> Result<Tensor> {
        ensure_finite(z_mu, "z_mu")?;
        let zm = z_mu.to_device(&self.device)?;
        if zm.rank() != 5 || zm.dims()[1] != self.config.z_dim || zm.dims()[2] == 0 {
            return Err(Error::validation(
                "decode_pixels01_chunked invalid latent shape",
            ));
        }
        let slices = decode_chunk_slices(zm.dims()[2])?;
        if peak_window_latent_frames(&slices) > MAX_CHUNK_LATENT_FRAMES {
            return Err(Error::validation(
                "decode window exceeds configured latent frame cap",
            ));
        }
        let mut stream = DecoderStream::new(&self.plan, &self.weights, &zm, slices)?;
        while stream.push_next_window(&self.plan, &self.weights)? {}
        if stream.out_chunk_count() == 0 {
            return Err(Error::validation("chunked decoder produced no chunks"));
        }
        let raw = stream.into_raw_output()?;
        pixel_post_scale(&raw)
    }

    fn norm_scale_tensors(z: &Tensor) -> Result<(Tensor, Tensor)> {
        if z.rank() < 2 || z.dims()[1] != LATENTS_MEAN.len() {
            return Err(Error::validation(
                "latent normalization expects 16 channels on axis 1",
            ));
        }
        let mut shape = vec![1usize; z.rank()];
        shape[1] = LATENTS_MEAN.len();
        let dev = z.device();
        let mean_t = Tensor::from_vec(LATENTS_MEAN.to_vec(), shape.as_slice(), dev)?;
        let std_t = Tensor::from_vec(LATENTS_STD.to_vec(), shape.as_slice(), dev)?;
        Ok((mean_t, std_t))
    }

    /// Maps raw `mu` into DiT latent space: `(z_mu - latents_mean) / latents_std`.
    pub fn process_latent_in(z_mu: &Tensor) -> Result<Tensor> {
        let (mean_t, std_t) = Self::norm_scale_tensors(z_mu)?;
        Ok(z_mu
            .to_dtype(DType::F32)?
            .broadcast_sub(&mean_t)?
            .broadcast_div(&std_t)?)
    }

    /// Maps DiT latent space back to raw `mu`: `z_norm * latents_std + latents_mean`.
    pub fn process_latent_out(z_norm: &Tensor) -> Result<Tensor> {
        let (mean_t, std_t) = Self::norm_scale_tensors(z_norm)?;
        Ok(z_norm
            .to_dtype(DType::F32)?
            .broadcast_mul(&std_t)?
            .broadcast_add(&mean_t)?)
    }
}
