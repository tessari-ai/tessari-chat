//! Weight-norm conv1d audio VAE decoder blocks, SnakeBeta units and `vae_decode_audio` normalization.

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;

use crate::error::{Error, Result};
use crate::weights::{SafetensorsSource, StrictLoadTracker};

use super::math::snake_beta_tensor;
use super::weights::{load_merged_weight_norm_conv, load_tensor_recorded};

/// Weights of one VAE residual unit (snake params and pre-merged weight-norm conv kernels + biases).
#[derive(Clone, Debug)]
pub struct ResidualUnitWeights {
    /// First SnakeBeta `alpha` parameter `[channels]`.
    pub snake1_alpha: Tensor,
    /// First SnakeBeta `beta` parameter `[channels]`.
    pub snake1_beta: Tensor,
    /// First conv1d kernel (kernel `7`).
    pub conv1_w: Tensor,
    /// First conv1d bias `[channels]`.
    pub conv1_b: Tensor,
    /// Second SnakeBeta `alpha` parameter `[channels]`.
    pub snake2_alpha: Tensor,
    /// Second SnakeBeta `beta` parameter `[channels]`.
    pub snake2_beta: Tensor,
    /// Second pointwise conv1d kernel (kernel `1`).
    pub conv2_w: Tensor,
    /// Second pointwise conv1d bias `[channels]`.
    pub conv2_b: Tensor,
}

/// Residual unit computing `x + conv2(snake2(conv1(snake1(x))))` with dilation-specific padding.
#[derive(Debug)]
pub struct ResidualUnit {
    pub(crate) w: ResidualUnitWeights,
    pub(crate) dilation: usize,
}

impl ResidualUnit {
    /// Builds a residual unit with given convolution dilation (`1`, `3` or `9`).
    pub fn from_weights(w: ResidualUnitWeights, dilation: usize) -> Result<Self> {
        if dilation == 0 {
            return Err(Error::validation("residual unit dilation must be positive"));
        }
        Ok(Self { w, dilation })
    }

    /// Runs residual unit on `[B, C, T]` F32 input returning `[B, C, T]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if x.rank() != 3 {
            return Err(Error::validation("residual unit input must be [B,C,T]"));
        }
        use crate::families::audio::chatterbox::convops::conv1d_op;
        let h1 = snake_beta_tensor(x, &self.w.snake1_alpha, &self.w.snake1_beta)?;
        let pad = 3usize
            .checked_mul(self.dilation)
            .ok_or_else(|| Error::validation("residual padding overflow"))?;
        let c1 = conv1d_op(
            &h1,
            &self.w.conv1_w,
            Some(&self.w.conv1_b),
            1,
            pad,
            self.dilation,
        )?;
        let h2 = snake_beta_tensor(&c1, &self.w.snake2_alpha, &self.w.snake2_beta)?;
        let c2 = conv1d_op(&h2, &self.w.conv2_w, Some(&self.w.conv2_b), 1, 0, 1)?;
        Ok(x.to_dtype(DType::F32)?.broadcast_add(&c2)?)
    }
}

#[derive(Debug)]
pub(crate) struct VaeBlockWeights {
    pub(crate) snake0_a: Tensor,
    pub(crate) snake0_b: Tensor,
    pub(crate) conv_t_w: Tensor,
    pub(crate) conv_t_b: Tensor,
    pub(crate) stride: usize,
    pub(crate) pad: usize,
    pub(crate) units: Vec<ResidualUnit>,
}

/// Full Oobleck audio VAE decoder (`182` VAE decoder keys, stereo output at `48 kHz`).
#[derive(Debug)]
pub struct VaeDecoder {
    pub(crate) device: Device,
    pub(crate) conv0_w: Tensor,
    pub(crate) conv0_b: Tensor,
    pub(crate) blocks: Vec<VaeBlockWeights>,
    pub(crate) snake6_a: Tensor,
    pub(crate) snake6_b: Tensor,
    pub(crate) conv7_w: Tensor,
}

fn load_snake_pair(
    source: &SafetensorsSource,
    tracker: &mut StrictLoadTracker,
    prefix: &str,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let a = load_tensor_recorded(source, tracker, &format!("{prefix}alpha"), device)?;
    let b = load_tensor_recorded(source, tracker, &format!("{prefix}beta"), device)?;
    Ok((a, b))
}

fn load_wn_conv(
    source: &SafetensorsSource,
    tracker: &mut StrictLoadTracker,
    prefix: &str,
    use_bias: bool,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let (w, b_opt) = load_merged_weight_norm_conv(source, tracker, prefix, use_bias, device)?;
    let b = match (use_bias, b_opt) {
        (true, Some(bb)) => bb,
        (true, None) => {
            return Err(Error::WeightsInvalid {
                detail: format!("missing conv bias at {prefix}"),
            });
        }
        (false, _) => Tensor::zeros(0, DType::F32, device)?,
    };
    Ok((w, b))
}

impl VaeDecoder {
    /// Loads VAE decoder weights (`vae.decoder.*` 182 raw keys, merging weight-norm pairs) strictly.
    pub fn load_from_source(
        source: &SafetensorsSource,
        tracker: &mut StrictLoadTracker,
        device: &Device,
    ) -> Result<Self> {
        let base = "vae.decoder.layers.";
        let (conv0_w, conv0_b) = load_wn_conv(source, tracker, &format!("{base}0."), true, device)?;
        let strides = [10usize, 6, 4, 4, 2];
        let mut blocks = Vec::with_capacity(5);
        for (bi, stride) in strides.iter().enumerate() {
            let outer = bi
                .checked_add(1)
                .ok_or_else(|| Error::validation("block index overflow"))?;
            let bp = format!("{base}{outer}.layers.");
            let (snake0_a, snake0_b) =
                load_snake_pair(source, tracker, &format!("{bp}0."), device)?;
            let (conv_t_w, conv_t_b) =
                load_wn_conv(source, tracker, &format!("{bp}1."), true, device)?;
            let mut units = Vec::with_capacity(3);
            for (r_idx, dil) in [(2usize, 1usize), (3, 3), (4, 9)] {
                let rp = format!("{bp}{r_idx}.layers.");
                let (s1a, s1b) = load_snake_pair(source, tracker, &format!("{rp}0."), device)?;
                let (c1w, c1b) = load_wn_conv(source, tracker, &format!("{rp}1."), true, device)?;
                let (s2a, s2b) = load_snake_pair(source, tracker, &format!("{rp}2."), device)?;
                let (c2w, c2b) = load_wn_conv(source, tracker, &format!("{rp}3."), true, device)?;
                let rw = ResidualUnitWeights {
                    snake1_alpha: s1a,
                    snake1_beta: s1b,
                    conv1_w: c1w,
                    conv1_b: c1b,
                    snake2_alpha: s2a,
                    snake2_beta: s2b,
                    conv2_w: c2w,
                    conv2_b: c2b,
                };
                units.push(ResidualUnit::from_weights(rw, dil)?);
            }
            blocks.push(VaeBlockWeights {
                snake0_a,
                snake0_b,
                conv_t_w,
                conv_t_b,
                stride: *stride,
                pad: stride.div_ceil(2),
                units,
            });
        }
        let stride_prod: usize = strides.iter().product();
        if stride_prod != super::config::VAE_UPSCALE_FACTOR {
            return Err(Error::WeightsInvalid {
                detail: format!(
                    "VAE decoder strides product {stride_prod} != {}",
                    super::config::VAE_UPSCALE_FACTOR
                ),
            });
        }
        let (snake6_a, snake6_b) = load_snake_pair(source, tracker, &format!("{base}6."), device)?;
        let (conv7_w, _none_b) =
            load_wn_conv(source, tracker, &format!("{base}7."), false, device)?;
        Ok(Self {
            device: device.clone(),
            conv0_w,
            conv0_b,
            blocks,
            snake6_a,
            snake6_b,
            conv7_w,
        })
    }

    /// Decodes latent tensor `[B, 64, L]` into raw waveform `[B, 2, L * 1920]` (`final_tanh=False`).
    pub fn decode_raw(&self, latents_bct: &Tensor) -> Result<Tensor> {
        use crate::families::audio::chatterbox::convops::{conv1d_op, conv_transpose1d_op};
        if latents_bct.rank() != 3 || latents_bct.dims()[1] != 64 || latents_bct.dims()[2] == 0 {
            return Err(Error::validation(
                "VAE decode expects latent shape [B,64,L]",
            ));
        }
        let x = latents_bct.to_device(&self.device)?.to_dtype(DType::F32)?;
        let mut h = conv1d_op(&x, &self.conv0_w, Some(&self.conv0_b), 1, 3, 1)?;
        for blk in &self.blocks {
            let hs = snake_beta_tensor(&h, &blk.snake0_a, &blk.snake0_b)?;
            let mut ht =
                conv_transpose1d_op(&hs, &blk.conv_t_w, Some(&blk.conv_t_b), blk.stride, blk.pad)?;
            for u in &blk.units {
                ht = u.forward(&ht)?;
            }
            h = ht;
        }
        let h6 = snake_beta_tensor(&h, &self.snake6_a, &self.snake6_b)?;
        let out = conv1d_op(&h6, &self.conv7_w, None, 1, 3, 1)?;
        let stride_prod = self
            .blocks
            .iter()
            .try_fold(1usize, |acc, b| acc.checked_mul(b.stride))
            .ok_or_else(|| Error::validation("VAE stride product overflow"))?;
        let expected_len = x.dims()[2]
            .checked_mul(stride_prod)
            .ok_or_else(|| Error::validation("VAE output length overflow"))?;
        if out.dims()[2] != expected_len {
            return Err(Error::conflict(format!(
                "VAE decoded length {} != expected {expected_len}",
                out.dims()[2]
            )));
        }
        Ok(out)
    }

    /// Decodes and applies `vae_decode_audio` normalization producing final waveform `[B, 2, L * 1920]`.
    pub fn decode_waveform(&self, latents_bct: &Tensor) -> Result<Tensor> {
        let raw = self.decode_raw(latents_bct)?;
        vae_decode_audio_normalize(&raw)
    }
}

/// Applies reference `vae_decode_audio` scaling: `divisor = max(1.0, 5.0 * unbiased_std(C,T))`, `audio / divisor`.
pub fn vae_decode_audio_normalize(raw_bct: &Tensor) -> Result<Tensor> {
    if raw_bct.rank() != 3 {
        return Err(Error::validation(
            "vae_decode_audio_normalize expects [B,C,T] rank-3 input",
        ));
    }
    let b = raw_bct.dims()[0];
    let ct = raw_bct.dims()[1] * raw_bct.dims()[2];
    if b == 0 || ct < 2 {
        return Err(Error::validation(
            "vae normalization requires batch > 0 and >=2 samples per item",
        ));
    }
    let xf = raw_bct.to_dtype(DType::F32)?;
    let x2 = xf.reshape((b, ct))?.contiguous()?;
    let mean = x2.mean_keepdim(1)?;
    let diff = x2.broadcast_sub(&mean)?;
    let n_minus_1 = (ct - 1)
        .to_f64()
        .ok_or_else(|| Error::validation("unbiased std denominator conversion"))?;
    let var = diff.sqr()?.sum(1)?.affine(1.0 / n_minus_1, 0.0)?;
    let std_keep = var.sqrt()?.reshape((b, 1, 1))?;
    let div = std_keep.affine(5.0, 0.0)?.clamp(1.0, f64::MAX)?;
    Ok(xf.broadcast_div(&div)?)
}
