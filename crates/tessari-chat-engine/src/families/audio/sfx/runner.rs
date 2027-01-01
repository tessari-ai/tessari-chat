//! Real SFX phase hooks over PackedGguf (T5 conditioner -> RF DiT sampler -> SAME decoder -> writer).

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;

use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::weights::gguf::PackedGguf;
use crate::weights::StrictLoadTracker;

use super::autoencoder::decode_sfx_latents;
use super::conditioner::SfxConditioner;
use super::config::{StableAudioConfig, T5GemmaConfig};
use super::dit::{dit_forward, DitConditioningTensors, SfxDitConfig};
use super::ditweights::SfxDitWeights;
use super::geometry::SfxSameConfig;
use super::keymap::{
    sfx_allow_unused_prefixes_for, sfx_model_expected_keys_for, sfx_t5_expected_keys_for,
    SfxKeyCounts,
};
use super::pipeline::{SfxPhaseHooks, SfxPhaseState};
use super::request::SfxRequest;
use super::sameweights::SfxSameDecoderWeights;
use super::sampler::{
    interleave_planar, plan_latent_shape, postprocess_audio, time_features_tensor,
};
use super::schedule::make_schedule;
use super::sidecar::{write_sfx_outputs_atomic, SfxSidecarRecord};
use super::solver::{draw_standard_normal, run_sampler, SamplerRunConfig};

pub(crate) struct SfxPhaseRunner {
    packed: PackedGguf,
    sa_cfg: StableAudioConfig,
    t5_cfg: T5GemmaConfig,
    device: Device,
    output_dir: std::path::PathBuf,
    cancel: CancelToken,
    tracker: StrictLoadTracker,
    allow_unused: Vec<String>,
    pos_cross: Option<Tensor>,
    pos_global: Option<Tensor>,
    neg_cross: Option<Tensor>,
    latents_bct: Option<Tensor>,
    latent_tokens: usize,
}

impl SfxPhaseRunner {
    pub(crate) fn new(
        packed: PackedGguf,
        sa_cfg: StableAudioConfig,
        t5_cfg: T5GemmaConfig,
        device: Device,
        output_dir: std::path::PathBuf,
        cancel: CancelToken,
    ) -> Result<Self> {
        let counts = SfxKeyCounts::from_configs(&sa_cfg, &t5_cfg)?;
        let mut expected = sfx_model_expected_keys_for(&counts);
        expected.extend(sfx_t5_expected_keys_for(&counts));
        let source = packed
            .gguf_source()
            .keys()
            .into_iter()
            .collect::<std::collections::BTreeSet<String>>();
        let allow_unused = sfx_allow_unused_prefixes_for(&counts);
        Ok(Self {
            packed,
            sa_cfg,
            t5_cfg,
            device,
            output_dir,
            cancel,
            tracker: StrictLoadTracker::new(expected, source),
            allow_unused,
            pos_cross: None,
            pos_global: None,
            neg_cross: None,
            latents_bct: None,
            latent_tokens: 0,
        })
    }
}

impl SfxPhaseHooks for SfxPhaseRunner {
    fn condition(
        &mut self,
        req: &SfxRequest,
        _cfg: &StableAudioConfig,
        _state: &mut SfxPhaseState,
    ) -> Result<()> {
        let eff_dur = req.effective_duration_sec(self.sa_cfg.max_seconds());
        let cond = SfxConditioner::load_from_packed(
            &self.packed,
            self.sa_cfg.clone(),
            self.t5_cfg.clone(),
            &mut self.tracker,
            &self.device,
        )?;
        let pos = cond.encode(&req.prompt, eff_dur)?;
        let need_neg = (req.guidance_scale - 1.0).abs() > f32::EPSILON;
        let neg_cross = if need_neg {
            let neg_text = req.negative_prompt.clone().unwrap_or_default();
            Some(cond.encode(&neg_text, eff_dur)?.cross_attention)
        } else {
            None
        };
        drop(cond);
        self.pos_cross = Some(pos.cross_attention);
        self.pos_global = Some(pos.global);
        self.neg_cross = neg_cross;
        Ok(())
    }

    fn sample(
        &mut self,
        req: &SfxRequest,
        _cfg: &StableAudioConfig,
        state: &mut SfxPhaseState,
    ) -> Result<()> {
        let dit_cfg = SfxDitConfig::from_sa_config(&self.sa_cfg);
        let ch = dit_cfg.io_channels;
        if ch != self.sa_cfg.latent_dim {
            return Err(Error::validation(
                "SFX DiT io_channels differs from latent_dim",
            ));
        }
        let context_pos = self
            .pos_cross
            .clone()
            .ok_or_else(|| Error::validation("conditioning missing before sample phase"))?;
        let global_pos = self
            .pos_global
            .clone()
            .ok_or_else(|| Error::validation("global conditioning missing before sample"))?;
        let dit_w = SfxDitWeights::load(
            self.packed.gguf_source(),
            &dit_cfg,
            &mut self.tracker,
            &self.device,
        )?;
        let plan = plan_latent_shape(&self.sa_cfg, req.duration_sec, req.duration_padding_seconds)?;
        let steps = usize::try_from(req.steps).unwrap_or(8).max(1);
        let schedule = make_schedule(&self.sa_cfg, steps, plan.effective_seq_len)?;
        let tokens = plan.latent_tokens;
        let dev = self.device.clone();
        let local_zero = Tensor::zeros((1, tokens, dit_cfg.local_dim), DType::F32, &dev)?;
        let mask_t = Tensor::from_vec(plan.padding_mask.clone(), (1, tokens), &dev)?;
        let neg_cross = self.neg_cross.clone();
        let guidance_scale = req.guidance_scale;
        let sampler_cfg = SamplerRunConfig {
            steps,
            dims: (1, tokens, ch),
            schedule,
            guidance: req.guidance_scale,
            strength: req.apg_scale,
            apg: true,
            mode: req.sampler_mode.clone(),
            seed: state.seed,
            mask: Some(plan.padding_mask.clone()),
        };
        let init_len = tokens
            .checked_mul(ch)
            .ok_or_else(|| Error::validation("latent overflow"))?;
        let init = draw_standard_normal(init_len, state.seed)?;
        let cancel_tok = self.cancel.clone();
        let predict =
            |x_flat: &[f32], t: f32, need_neg: bool| -> Result<(Vec<f32>, Option<Vec<f32>>)> {
                if cancel_tok.is_cancelled() {
                    return Err(Error::Cancelled);
                }
                let lat = Tensor::from_vec(x_flat.to_vec(), (1, tokens, ch), &dev)?;
                let time_t = time_features_tensor(t, 256, &dev)?;
                let run_branch = |ctx: &Tensor| -> Result<Vec<f32>> {
                    Ok(dit_forward(
                        &dit_w.top,
                        &dit_w.layers,
                        &dit_cfg,
                        DitConditioningTensors {
                            latent_btc: &lat,
                            context_raw: ctx,
                            global_vec: &global_pos,
                            local_cond: &local_zero,
                            time_feat: &time_t,
                            value_mask_latent: Some(&mask_t),
                        },
                    )?
                    .to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?)
                };
                let pos = run_branch(&context_pos)?;
                let neg = if need_neg && (guidance_scale - 1.0).abs() > f32::EPSILON {
                    let neg_ctx = neg_cross.clone().unwrap_or_else(|| context_pos.clone());
                    Some(run_branch(&neg_ctx)?)
                } else {
                    None
                };
                Ok((pos, neg))
            };
        let out = run_sampler(&sampler_cfg, &init, || cancel_tok.is_cancelled(), predict)?;
        let flat_btc = Tensor::from_vec(out, (1, tokens, ch), &self.device)?;
        self.latents_bct = Some(flat_btc.transpose(1, 2)?.contiguous()?);
        self.latent_tokens = tokens;
        Ok(())
    }

    fn decode(
        &mut self,
        req: &SfxRequest,
        _cfg: &StableAudioConfig,
        state: &mut SfxPhaseState,
    ) -> Result<()> {
        let same_cfg = SfxSameConfig::from_sa_config(&self.sa_cfg);
        let same_w = SfxSameDecoderWeights::load(
            self.packed.gguf_source(),
            &same_cfg,
            &mut self.tracker,
            &self.device,
        )?;
        let lat = self
            .latents_bct
            .take()
            .ok_or_else(|| Error::validation("latents missing before decode phase"))?;
        let cancel_tok = self.cancel.clone();
        let is_cancel = move || cancel_tok.is_cancelled();
        let batches = decode_sfx_latents(
            &lat,
            self.latent_tokens,
            true,
            &same_cfg,
            &same_w,
            state.seed,
            &is_cancel,
        )?;
        let planar = batches
            .into_iter()
            .next()
            .ok_or_else(|| Error::validation("decoder returned empty batch"))?;
        let interleaved = interleave_planar(&planar, self.sa_cfg.audio_channels.max(1))?;
        let plan = plan_latent_shape(&self.sa_cfg, req.duration_sec, req.duration_padding_seconds)?;
        state.audio_samples =
            postprocess_audio(&interleaved, &self.sa_cfg, &plan, plan.clamped_duration_sec)?;
        Ok(())
    }

    fn write(
        &mut self,
        req: &SfxRequest,
        cfg: &StableAudioConfig,
        state: &mut SfxPhaseState,
    ) -> Result<()> {
        let channels = u16::try_from(cfg.audio_channels).unwrap_or(2).max(1);
        let frames = state.audio_samples.len() / usize::from(channels);
        let actual_dur = frames.to_f64().unwrap_or(0.0) / f64::from(cfg.sample_rate);
        let rec = SfxSidecarRecord {
            prompt: req.prompt.clone(),
            negative_prompt: req.negative_prompt.clone(),
            duration_sec: actual_dur,
            requested_duration_sec: req.duration_sec,
            steps: req.steps,
            guidance_scale: req.guidance_scale,
            apg_scale: req.apg_scale,
            seed: state.seed,
            ..Default::default()
        };
        let allow_refs: Vec<&str> = self.allow_unused.iter().map(String::as_str).collect();
        self.tracker.finish(&allow_refs)?;
        let (art, sidecar) = write_sfx_outputs_atomic(
            &self.output_dir,
            &state.audio_samples,
            cfg.sample_rate,
            channels,
            rec,
        )?;
        state.artifact = Some(art);
        state.sidecar = Some(sidecar);
        Ok(())
    }
}
