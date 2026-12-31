//! Encoder and decoder stage composition over VAE blocks and resampling helpers.

use candle_core::Tensor;

use super::blocks::{avg_down3d, cmul, dims5_checked, dup_up3d, residual_block};
use super::config::VaeConfig;
use super::norm::{conv2d_4d_bias, conv2d_5d, pad_bottom_right_5d};
use super::weights::VaeWeights;
use crate::error::{Error, Result};

/// Encoder down stage `s in 0..5` (`main(resnets -> downsampler) + avg_shortcut(x_copy)`).
pub(crate) fn down_stage(
    weights: &VaeWeights,
    config: &VaeConfig,
    stage: usize,
    x: &Tensor,
) -> Result<Tensor> {
    if stage >= 5 {
        return Err(Error::validation("down_stage index must be in 0..5"));
    }
    let (_in_c, out_c) = config.enc_stage_channels[stage];
    let base = format!("encoder.downsamples.{stage}.downsamples");
    let x_copy = x.clone();
    let mut cur = x.clone();
    for m in 0..2 {
        cur = residual_block(weights, &format!("{base}.{m}"), &cur)?;
    }
    if stage < 4 {
        let dsp = format!("{base}.2");
        let padded = pad_bottom_right_5d(&cur, 1, 1)?;
        cur = conv2d_5d(
            &padded,
            weights.get(&format!("{dsp}.resample.1.weight"))?,
            Some(weights.get(&format!("{dsp}.resample.1.bias"))?),
            0,
            2,
        )?;
    }
    let ft = if stage < 4 && config.temperal_downsample[stage] {
        2
    } else {
        1
    };
    let fs = if stage < 4 { 2 } else { 1 };
    let avg = avg_down3d(&x_copy, out_c, ft, fs)?;
    Ok(cur.broadcast_add(&avg)?)
}

/// Decoder up stage `s in 0..5` (`main(resnets -> upsampler) + avg_shortcut` when `s < 4`, `first_chunk = true`).
pub(crate) fn up_stage(
    weights: &VaeWeights,
    config: &VaeConfig,
    stage: usize,
    x: &Tensor,
) -> Result<Tensor> {
    if stage >= 5 {
        return Err(Error::validation("up_stage index must be in 0..5"));
    }
    let (_in_c, out_c) = config.dec_stage_channels[stage];
    let base = format!("decoder.upsamples.{stage}.upsamples");
    let mut cur = x.clone();
    for m in 0..3 {
        cur = residual_block(weights, &format!("{base}.{m}"), &cur)?;
    }
    if stage < 4 {
        let x_copy = x.clone();
        let usp = format!("{base}.3");
        let (_, _, _, height, width) = dims5_checked(&cur, "up_stage")?;
        let x4 = cur.squeeze(2usize)?;
        let up4 = x4.upsample_nearest2d(cmul(height, 2)?, cmul(width, 2)?)?;
        let c4 = conv2d_4d_bias(
            &up4,
            weights.get(&format!("{usp}.resample.1.weight"))?,
            Some(weights.get(&format!("{usp}.resample.1.bias"))?),
            1,
            1,
        )?;
        cur = c4.unsqueeze(2usize)?;
        let ft = if config.temperal_upsample[stage] {
            2
        } else {
            1
        };
        let dup = dup_up3d(&x_copy, out_c, ft, 2, true)?;
        cur = cur.broadcast_add(&dup)?;
    }
    Ok(cur)
}
