//! HiFT mel-to-waveform vocoder (`mel2wav`) with source-filter excitation and ISTFT.

mod blocks;
mod f0;
mod loader;
pub(crate) mod source;
pub(crate) mod stft;

#[cfg(test)]
mod tests;

use std::collections::BTreeSet;
use std::path::Path;

use candle_core::{DType, Device, Tensor};

use self::blocks::{ResBlockW, SourceDownW};
use self::f0::F0Predictor;
use self::source::compute_source;
use self::stft::{istft_mag_phase_16, stft_real_imag_16};
use crate::error::{Error, Result};
use crate::families::audio::chatterbox::ops::{
    conv1d_op, conv_transpose1d_op, leaky_relu_s, ConvW,
};
use crate::families::audio::chatterbox::s3gen::keymap;

/// Loaded HiFT vocoder over `mel2wav.*` weights of `s3gen.pt`.
#[derive(Debug)]
pub struct HiftVocoder {
    pub(crate) device: Device,
    pub(crate) loaded_count: usize,
    pub(crate) conv_pre: ConvW,
    pub(crate) conv_post: ConvW,
    pub(crate) ups_w: Vec<Tensor>,
    pub(crate) ups_b: Vec<Tensor>,
    pub(crate) ups_stride: Vec<usize>,
    pub(crate) sd: Vec<SourceDownW>,
    pub(crate) source_resblocks: Vec<ResBlockW>,
    pub(crate) resblocks: Vec<ResBlockW>,
    pub(crate) f0: F0Predictor,
    pub(crate) l_sin_w: Tensor,
    pub(crate) l_sin_b: Tensor,
}

impl HiftVocoder {
    /// Strictly loads and accounts all 328 `mel2wav.*` tensors from `s3gen.pt` (weight_norm merged at load).
    pub fn load_from_s3gen_pt(path: impl AsRef<Path>, device: &Device) -> Result<Self> {
        loader::load_vocoder_from_s3gen_pt(path, device)
    }

    /// Decodes mel spectrogram `x` `[1, 80, T]` and excitation source `s` `[1, 1, L]` to mono waveform samples.
    pub fn decode(&self, x: &Tensor, s: &Tensor) -> Result<Vec<f32>> {
        let dev = self.device.clone();
        let xd = x.to_device(&dev)?.to_dtype(DType::F32)?;
        if xd.dims().len() != 3 || xd.dims()[0] != 1 || xd.dims()[1] != 80 {
            return Err(Error::validation("HiftVocoder.decode expects x [1, 80, T]"));
        }
        let sd_t = s.to_device(&dev)?.to_dtype(DType::F32)?;
        if sd_t.dims().len() != 3 || sd_t.dims()[0] != 1 || sd_t.dims()[1] != 1 {
            return Err(Error::validation("HiftVocoder.decode expects s [1, 1, L]"));
        }
        let s_mono = sd_t.squeeze(0)?.squeeze(0)?.to_vec1::<f32>()?;
        let (s_re, s_im) = stft_real_imag_16(&s_mono)?;
        let mut s_cat_flat = Vec::with_capacity(18 * s_re[0].len());
        for row in s_re.iter().chain(s_im.iter()) {
            s_cat_flat.extend_from_slice(row);
        }
        let n_f = s_re[0].len();
        let s_stft = Tensor::from_vec(s_cat_flat, (1, 18, n_f), &dev)?;

        let mut cur = self.conv_pre.conv1d(&xd, 1, 3, 1)?;
        for i in 0..3 {
            cur = leaky_relu_s(&cur, 0.1)?;
            let k = self.ups_w[i].dims()[2];
            let u = self.ups_stride[i];
            let pad = (k.saturating_sub(u)) / 2;
            cur = conv_transpose1d_op(&cur, &self.ups_w[i], Some(&self.ups_b[i]), u, pad)?;
            if i == 2 {
                // ReflectionPad1d((1, 0)): prepend reflected sample at original index 1.
                let cur_len = cur.dims()[2];
                if cur_len < 2 {
                    return Err(Error::validation(
                        "upsample output too short for reflection pad",
                    ));
                }
                let mut idx: Vec<u32> = Vec::with_capacity(cur_len + 1);
                idx.push(1);
                for p in 0..cur_len {
                    idx.push(u32::try_from(p).map_err(|_| Error::validation("u32 pad index"))?);
                }
                let idx_t = Tensor::from_vec(idx, cur_len + 1, &dev)?;
                cur = cur.index_select(&idx_t, 2)?;
            }
            let mut si = self.sd[i].apply(&s_stft)?;
            si = self.source_resblocks[i].forward(&si)?;
            cur = cur.broadcast_add(&si)?;

            let mut xs_sum: Option<Tensor> = None;
            for j in 0..3 {
                let rb = &self.resblocks[i * 3 + j];
                let r_out = rb.forward(&cur)?;
                xs_sum = match xs_sum {
                    Some(acc) => Some(acc.broadcast_add(&r_out)?),
                    None => Some(r_out),
                };
            }
            let total_rb = xs_sum.ok_or_else(|| Error::validation("empty resblocks sum"))?;
            cur = total_rb.affine(1.0f64 / 3.0, 0.0)?;
        }

        let pre_post = leaky_relu_s(&cur, 0.01)?;
        let raw = conv1d_op(
            &pre_post,
            &self.conv_post.w,
            self.conv_post.b.as_ref(),
            1,
            3,
            1,
        )?;
        let mag_t = raw.narrow(1, 0, 9)?.exp()?.clamp(0.0f32, 100.0f32)?;
        let ph_t = raw.narrow(1, 9, 9)?.sin()?;
        let mag = mag_t.squeeze(0)?.to_vec2::<f32>()?;
        let ph = ph_t.squeeze(0)?.to_vec2::<f32>()?;
        let mut wav = istft_mag_phase_16(&mag, &ph)?;
        for v in &mut wav {
            *v = v.clamp(-0.99, 0.99);
        }
        Ok(wav)
    }

    /// Runs full vocoder inference (`f0_predictor` + deterministic seeded source generator + `decode`, before trim_fade).
    pub fn inference(&self, speech_feat: &Tensor, seed: u64) -> Result<Vec<f32>> {
        let x = speech_feat.to_device(&self.device)?.to_dtype(DType::F32)?;
        let f0_t = self.f0.predict(&x)?;
        let s = compute_source(&f0_t, &self.l_sin_w, &self.l_sin_b, seed)?;
        self.decode(&x, &s)
    }

    /// Number of `mel2wav.*` source keys recorded loaded (`328` after strict load).
    pub fn loaded_vocoder_count(&self) -> usize {
        self.loaded_count
    }
}

/// Returns exact set of 328 `mel2wav.*` checkpoint keys.
pub fn expected_mel2wav_keys() -> BTreeSet<String> {
    keymap::expected_vocoder_keys()
}

/// Validates `mel2wav.*` key set equality against the exact 328 expected keys.
pub(crate) fn validate_mel2wav_key_set(source: &BTreeSet<String>) -> Result<()> {
    keymap::validate_keys_exact(source, &expected_mel2wav_keys(), "mel2wav")
}

/// Applies exact reference 960-sample fade-in curve to suppress reference-clip spillover at start.
pub fn apply_trim_fade(samples: &mut [f32]) {
    use num_traits::ToPrimitive;
    let n_trim = 480usize;
    let total = 2 * n_trim;
    for (i, slot) in samples.iter_mut().take(total).enumerate() {
        let w = if i < n_trim {
            0.0f32
        } else {
            let j = i - n_trim;
            let jf = j.to_f64().unwrap_or(0.0);
            let ang = std::f64::consts::PI - (jf / 479.0) * std::f64::consts::PI;
            let val = (ang.cos() + 1.0) / 2.0;
            ToPrimitive::to_f32(&val).unwrap_or(0.0)
        };
        *slot *= w;
    }
}
