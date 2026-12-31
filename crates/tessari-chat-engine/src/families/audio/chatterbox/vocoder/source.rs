//! Deterministic harmonic-plus-noise sine source (`m_source`) for HiFT vocoder.

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;
use rand::{rngs::StdRng, Rng, SeedableRng};

use crate::error::{Error, Result};
use crate::families::audio::chatterbox::ops::{linear, tanh_s};

const SINE_AMP: f32 = 0.1;
const NOISE_STD: f32 = 0.003;
const VOICED_THRESHOLD: f32 = 10.0;
const HARMONICS: usize = 9; // fundamental + 8 harmonics
const UPSAMPLE: usize = 480;

fn draw_gauss(rng: &mut StdRng) -> f32 {
    let u1: f64 = rng.gen_range(1e-12f64..1.0f64);
    let u2: f64 = rng.gen_range(0.0f64..1.0f64);
    let r = (-2.0 * u1.ln()).sqrt();
    let v = r * (2.0 * std::f64::consts::PI * u2).cos();
    ToPrimitive::to_f32(&v).unwrap_or(0.0)
}

/// Generates source excitation `s` of shape `[B, 1, T * 480]` from `f0` `[B, T]` with deterministic RNG.
pub(crate) fn compute_source(f0: &Tensor, l_w: &Tensor, l_b: &Tensor, seed: u64) -> Result<Tensor> {
    if f0.dims().len() != 2 {
        return Err(Error::validation("m_source expects f0 [B, T]"));
    }
    let dev = f0.device().clone();
    let b_sz = f0.dims()[0];
    let l_s = f0.dims()[1]
        .checked_mul(UPSAMPLE)
        .ok_or_else(|| Error::validation("source upsample length overflow"))?;
    let f0_rows = f0.to_dtype(DType::F32)?.to_vec2::<f32>()?;

    let mut rng = StdRng::seed_from_u64(seed);
    let mut b_l_h = vec![0.0f32; b_sz * l_s * HARMONICS];
    let inv_sr = 1.0f32 / 24_000.0f32;
    let two_pi = 2.0f32 * std::f32::consts::PI;

    for (b, f0_row) in f0_rows.iter().enumerate().take(b_sz) {
        let mut phase = [0.0f32; HARMONICS];
        for slot in phase.iter_mut().take(HARMONICS).skip(1) {
            *slot = rng.gen_range(-std::f32::consts::PI..std::f32::consts::PI);
        }
        let mut cum = [0.0f32; HARMONICS];

        for (t, &fv) in f0_row.iter().enumerate().take(f0_row.len()) {
            let uv = if fv > VOICED_THRESHOLD {
                1.0f32
            } else {
                0.0f32
            };
            let noise_amp = if uv > 0.5 { NOISE_STD } else { SINE_AMP / 3.0 };
            let mut harm_step = [0.0f32; HARMONICS];
            for (h, item) in harm_step.iter_mut().enumerate() {
                let mult = (h + 1).to_f32().unwrap_or(1.0);
                *item = fv * mult * inv_sr;
            }

            for rep in 0..UPSAMPLE {
                let pos = t * UPSAMPLE + rep;
                let base = (b * l_s + pos) * HARMONICS;
                let slice = &mut b_l_h[base..base + HARMONICS];
                for (((slot, c_h), step_h), ph_h) in slice
                    .iter_mut()
                    .zip(cum.iter_mut())
                    .zip(harm_step.iter())
                    .zip(phase.iter())
                {
                    *c_h += *step_h;
                    let frac = *c_h % 1.0;
                    let theta = two_pi * frac + *ph_h;
                    let s = theta.sin() * SINE_AMP;
                    *slot = s * uv + noise_amp * draw_gauss(&mut rng);
                }
            }
        }
    }

    let t_blh = Tensor::from_vec(b_l_h, (b_sz, l_s, HARMONICS), &Device::Cpu)?.to_device(&dev)?;
    let merged = linear(&t_blh, l_w, Some(l_b))?;
    let act = tanh_s(&merged)?; // [B, L, 1]
    Ok(act.transpose(1, 2)?.contiguous()?)
}
