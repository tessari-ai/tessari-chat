//! DiT decoder trunk loading (476 keys) and adaLN velocity forward on time-major conditions.

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::weights::{SafetensorsSource, StrictLoadTracker};

use super::blocks::{DiTLayer, DiTLayerWeights};
use super::dit::timestep_sinusoidal;
use super::math::{linear, rms_norm};
use super::weights::{load_dit_layer_weights, load_linear_pair, load_tensor_recorded};

const DIT_NORM_EPS: f64 = 1e-6;
const HEADS: usize = 16;
const KV_HEADS: usize = 8;
const NUM_LAYERS: usize = 24;
const SLIDING_WINDOW: usize = 128;

/// Dense linear pair `(weight, bias)` unwrapped into non-optional bias tensor.
#[derive(Debug)]
pub(crate) struct LinearBias {
    pub(crate) w: Tensor,
    pub(crate) b: Tensor,
}

fn load_lb(
    source: &SafetensorsSource,
    tracker: &mut StrictLoadTracker,
    base: &str,
    name: &str,
    device: &Device,
) -> Result<LinearBias> {
    let (w, b_opt) = load_linear_pair(
        source,
        tracker,
        &format!("{base}{name}.weight"),
        Some(&format!("{base}{name}.bias")),
        device,
    )?;
    let b = b_opt.ok_or_else(|| Error::WeightsInvalid {
        detail: format!("missing required bias for {base}{name}"),
    })?;
    Ok(LinearBias { w, b })
}

/// DiT decoder trunk weights (`model.diffusion_model.decoder.*`).
#[derive(Debug)]
pub(crate) struct DitDecoderCore {
    pub(crate) layers: Vec<DiTLayer>,
    pub(crate) cond: LinearBias,
    pub(crate) norm_out_w: Tensor,
    pub(crate) proj_in: LinearBias,
    pub(crate) proj_out: LinearBias,
    pub(crate) final_sst: Tensor,
    pub(crate) time_l1: LinearBias,
    pub(crate) time_l2: LinearBias,
    pub(crate) time_proj: LinearBias,
    pub(crate) timer_l1: LinearBias,
    pub(crate) timer_l2: LinearBias,
    pub(crate) timer_proj: LinearBias,
}

fn time_branch(
    t: f32,
    batch: usize,
    l1: &LinearBias,
    l2: &LinearBias,
    tp: &LinearBias,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let vals = vec![t; batch];
    let sinc = timestep_sinusoidal(&vals, 256, 1000.0)?;
    let tf = Tensor::from_vec(sinc, (batch, 256), device)?;
    let h1 = linear(&tf, &l1.w, Some(&l1.b))?.silu()?;
    let temb = linear(&h1, &l2.w, Some(&l2.b))?;
    let hidden = temb.dims()[1];
    let proj_flat = linear(&temb.silu()?, &tp.w, Some(&tp.b))?;
    let proj = proj_flat.reshape((batch, 6, hidden))?;
    Ok((temb, proj))
}

impl DitDecoderCore {
    /// Loads all 476 `decoder.*` tensors recording each AIO key on `tracker`.
    pub(crate) fn load_from_source(
        source: &SafetensorsSource,
        tracker: &mut StrictLoadTracker,
        device: &Device,
    ) -> Result<Self> {
        let base = "model.diffusion_model.decoder.";
        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for i in 0..NUM_LAYERS {
            let window = if i % 2 == 0 {
                Some(SLIDING_WINDOW)
            } else {
                None
            };
            let w: DiTLayerWeights =
                load_dit_layer_weights(source, tracker, &format!("{base}layers.{i}."), device)?;
            layers.push(DiTLayer::from_weights(w, HEADS, KV_HEADS, window)?);
        }
        let tb = |name: &str, trk: &mut StrictLoadTracker| load_lb(source, trk, base, name, device);
        let cond = tb("condition_embedder", tracker)?;
        let proj_in = tb("proj_in.1", tracker)?;
        let proj_out = tb("proj_out.1", tracker)?;
        let time_l1 = tb("time_embed.linear_1", tracker)?;
        let time_l2 = tb("time_embed.linear_2", tracker)?;
        let time_proj = tb("time_embed.time_proj", tracker)?;
        let timer_l1 = tb("time_embed_r.linear_1", tracker)?;
        let timer_l2 = tb("time_embed_r.linear_2", tracker)?;
        let timer_proj = tb("time_embed_r.time_proj", tracker)?;
        let norm_out_w =
            load_tensor_recorded(source, tracker, &format!("{base}norm_out.weight"), device)?;
        let final_sst =
            load_tensor_recorded(source, tracker, &format!("{base}scale_shift_table"), device)?;
        Ok(Self {
            layers,
            cond,
            norm_out_w,
            proj_in,
            proj_out,
            final_sst,
            time_l1,
            time_l2,
            time_proj,
            timer_l1,
            timer_l2,
            timer_proj,
        })
    }

    /// Runs DiT decoder on channel-first `x` `[B,64,L]`, `context_latents` `[B,L,128]` and `enc_hidden` `[B,T,2048]`.
    pub(crate) fn forward_velocity_parts(
        &self,
        x: &Tensor,
        timestep: f32,
        context_latents: &Tensor,
        enc_hidden: &Tensor,
    ) -> Result<Tensor> {
        if x.rank() != 3 || context_latents.rank() != 3 || enc_hidden.rank() != 3 {
            return Err(Error::validation("DiT decoder inputs must be rank 3"));
        }
        let b = x.dims()[0];
        let l = x.dims()[2];
        if b == 0 || l == 0 || x.dims()[1] != 64 {
            return Err(Error::validation(
                "DiT decoder x must be [B,64,L] with positive dims",
            ));
        }
        if context_latents.dims() != [b, l, 128] {
            return Err(Error::validation(
                "context_latents must have shape [B,L,128]",
            ));
        }
        let dev = x.device();
        let xf = x.to_dtype(DType::F32)?;
        let x_tm = xf.transpose(1, 2)?.contiguous()?;
        let ctx_tm = context_latents.to_dtype(DType::F32)?.contiguous()?;
        let cat_tm = Tensor::cat(&[&ctx_tm, &x_tm], 2)?;
        let mut cat_ct = cat_tm.transpose(1, 2)?.contiguous()?;
        if !l.is_multiple_of(2) {
            let pad = Tensor::zeros((b, 192, 1), DType::F32, dev)?;
            cat_ct = Tensor::cat(&[&cat_ct, &pad], 2)?;
        }
        let p_in = crate::families::audio::chatterbox::convops::conv1d_op(
            &cat_ct,
            &self.proj_in.w,
            Some(&self.proj_in.b),
            2,
            0,
            1,
        )?;
        let mut h = p_in.transpose(1, 2)?.contiguous()?;

        let (temb_t, proj_t) = time_branch(
            timestep,
            b,
            &self.time_l1,
            &self.time_l2,
            &self.time_proj,
            dev,
        )?;
        let (temb_r, proj_r) = time_branch(
            0.0,
            b,
            &self.timer_l1,
            &self.timer_l2,
            &self.timer_proj,
            dev,
        )?;
        let timestep_proj = proj_t.broadcast_add(&proj_r)?;
        let cond_embedded = linear(
            &enc_hidden.to_dtype(DType::F32)?,
            &self.cond.w,
            Some(&self.cond.b),
        )?;
        for layer in &self.layers {
            h = layer.forward(&h, &timestep_proj, &cond_embedded)?;
        }

        let temb_sum = temb_t.broadcast_add(&temb_r)?.unsqueeze(1)?;
        let modul = self
            .final_sst
            .to_dtype(DType::F32)?
            .broadcast_add(&temb_sum)?;
        let shift = modul.narrow(1, 0, 1)?;
        let scale = modul.narrow(1, 1, 1)?.affine(1.0, 1.0)?;
        let hn = rms_norm(&h, &self.norm_out_w, DIT_NORM_EPS)?;
        let modded = hn.broadcast_mul(&scale)?.broadcast_add(&shift)?;
        let mod_ct = modded.transpose(1, 2)?.contiguous()?;
        let out_ct = crate::families::audio::chatterbox::convops::conv_transpose1d_op(
            &mod_ct,
            &self.proj_out.w,
            Some(&self.proj_out.b),
            2,
            0,
        )?;
        Ok(out_ct.narrow(2, 0, l)?)
    }
}
