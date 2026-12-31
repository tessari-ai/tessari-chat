//! DiT sampling and VAE decoding phase steps with strict key accounting and zero-file cancel safety.

use std::cell::RefCell;

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;

use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::progress::{ProgressSink, ProgressSnapshot, Stage};
use crate::sampler::apply_cfg;
use crate::weights::SafetensorsSource;

use super::dit::AceStepConditionModel;
use super::encode::{record_bucket_on_top, release_phase_device};
use super::keymap::{
    bucket_tracker_from_source, finish_strict_tracker, multi_bucket_tracker, AioBucket,
};
use super::ode::euler_velocity_sample;
use super::pipeline::AceStepMusicEngine;
use super::request::MusicRequest;
use super::sidecar::write_music_artifacts;
use super::synth::{
    deterministic_normal_latents, phase_compute_device, PhaseCtx, DIT_MODEL_BUCKETS,
};
use super::vae::VaeDecoder;

pub(crate) fn run_dit_load(
    ctx_cell: &RefCell<PhaseCtx>,
    source: &SafetensorsSource,
    p: &mut dyn ProgressSink,
    base_dev: &Device,
) -> Result<()> {
    p.report(ProgressSnapshot::indeterminate(
        Stage::LoadingModel,
        "Loading DiT decoder weights",
    ));
    let dev_d = phase_compute_device(base_dev)?;
    let mut st = ctx_cell.borrow_mut();
    st.cur_dev = Some(dev_d.clone());
    let mut trk_dit = multi_bucket_tracker(source, &DIT_MODEL_BUCKETS)?;
    let dit = AceStepConditionModel::load_from_source(source, &mut trk_dit, &dev_d)?;
    trk_dit.finish(&[])?;
    for &b in &DIT_MODEL_BUCKETS {
        record_bucket_on_top(source, b, &mut st.top_trk)?;
    }
    st.dit = Some(dit);
    Ok(())
}

pub(crate) fn run_dit_sample(
    ctx_cell: &RefCell<PhaseCtx>,
    req: &MusicRequest,
    sigmas: &[f64],
    c: &CancelToken,
    p: &mut dyn ProgressSink,
    _dev: &Device,
) -> Result<()> {
    let mut st = ctx_cell.borrow_mut();
    let dit_ref = st
        .dit
        .as_ref()
        .ok_or_else(|| Error::conflict("DiT model missing in sampling phase"))?;
    let base_out = st
        .base_out
        .as_ref()
        .ok_or_else(|| Error::conflict("base_out missing in sampling phase"))?;
    let lyric_emb = st
        .lyric_emb
        .as_ref()
        .ok_or_else(|| Error::conflict("lyric embeddings missing in sampling phase"))?;
    let refer = st
        .refer
        .as_ref()
        .ok_or_else(|| Error::conflict("refer audio latent missing"))?;
    let codes = st
        .codes
        .as_ref()
        .ok_or_else(|| Error::conflict("planner codes missing"))?;
    let n_codes = codes.len().max(1);
    let dev_d = dit_ref.device.clone();
    let codes_t = Tensor::from_vec(codes.clone(), (1, n_codes), &dev_d)?;
    let x_probe = Tensor::zeros((1, 64, st.length), DType::F32, &dev_d)?;
    let cond_input = super::dit::DitStepInput {
        x: &x_probe,
        timestep: 1.0,
        context: base_out,
        lyric_embed: lyric_emb,
        refer_audio: refer,
        audio_codes: &codes_t,
        replace_with_null: false,
    };
    let (ctx_pos, enc_pos) = dit_ref.prepare_condition_parts(&cond_input)?;
    let outer_cfg = req.cfg;
    let use_cfg = (outer_cfg - 1.0).abs() > 1e-6;
    let enc_neg = if use_cfg {
        let neg_input = super::dit::DitStepInput {
            replace_with_null: true,
            ..cond_input
        };
        let (_cp_n, enc_n) = dit_ref.prepare_condition_parts(&neg_input)?;
        Some(enc_n)
    } else {
        None
    };
    drop(x_probe);
    drop(codes_t);

    let init_x = deterministic_normal_latents(st.length, st.resolved_seed, &dev_d)?;
    let mut velocity_fn = |x: &Tensor, sigma: f64| -> Result<Tensor> {
        let t_f = sigma
            .to_f32()
            .ok_or_else(|| Error::validation("timestep f32 conversion"))?;
        let cond_v = dit_ref.forward_decoder_parts(x, t_f, &ctx_pos, &enc_pos)?;
        if let Some(en) = &enc_neg {
            let uncond_v = dit_ref.forward_decoder_parts(x, t_f, &ctx_pos, en)?;
            apply_cfg(&uncond_v, &cond_v, outer_cfg)
        } else {
            Ok(cond_v)
        }
    };
    let final_x = euler_velocity_sample(&mut velocity_fn, &init_x, sigmas, c, p)?;
    st.latents = Some(final_x.to_device(&Device::Cpu)?);
    Ok(())
}

pub(crate) fn run_drop_dit(ctx_cell: &RefCell<PhaseCtx>) -> Result<()> {
    let mut st = ctx_cell.borrow_mut();
    st.dit = None;
    st.base_out = None;
    st.lyric_emb = None;
    st.refer = None;
    st.codes = None;
    release_phase_device(&mut st)?;
    Ok(())
}

pub(crate) fn run_vae_load(
    ctx_cell: &RefCell<PhaseCtx>,
    source: &SafetensorsSource,
    p: &mut dyn ProgressSink,
    base_dev: &Device,
) -> Result<()> {
    p.report(ProgressSnapshot::indeterminate(
        Stage::DecodingVae,
        "Loading VAE decoder weights",
    ));
    let dev_v = phase_compute_device(base_dev)?;
    let mut st = ctx_cell.borrow_mut();
    st.cur_dev = Some(dev_v.clone());
    let mut trk_v = bucket_tracker_from_source(source, AioBucket::VaeDecoder)?;
    let vae = VaeDecoder::load_from_source(source, &mut trk_v, &dev_v)?;
    trk_v.finish(&[])?;
    record_bucket_on_top(source, AioBucket::VaeDecoder, &mut st.top_trk)?;
    st.vae = Some(vae);
    Ok(())
}

pub(crate) fn run_vae_decode(
    ctx_cell: &RefCell<PhaseCtx>,
    c: &CancelToken,
    p: &mut dyn ProgressSink,
) -> Result<()> {
    c.check()?;
    p.report(ProgressSnapshot::indeterminate(
        Stage::DecodingVae,
        "Decoding latent tensor to stereo waveform",
    ));
    {
        let st = ctx_cell.borrow_mut();
        let vae = st
            .vae
            .as_ref()
            .ok_or_else(|| Error::conflict("VAE decoder missing in decode phase"))?;
        let lat = st
            .latents
            .as_ref()
            .ok_or_else(|| Error::conflict("final latents missing in decode phase"))?;
        let wave = vae.decode_waveform(lat)?.to_device(&Device::Cpu)?;
        if wave.dims().len() != 3 || wave.dims()[0] != 1 || wave.dims()[1] != 2 {
            return Err(Error::conflict("VAE waveform must have shape [1,2,T]"));
        }
        let t_samp = wave.dims()[2];
        let left = wave
            .narrow(1, 0, 1)?
            .to_dtype(DType::F32)?
            .reshape(t_samp)?
            .to_vec1::<f32>()?;
        let right = wave
            .narrow(1, 1, 1)?
            .to_dtype(DType::F32)?
            .reshape(t_samp)?
            .to_vec1::<f32>()?;
        if left.len() != t_samp || right.len() != t_samp {
            return Err(Error::conflict("VAE channel extraction length mismatch"));
        }
        let mut inter = Vec::with_capacity(t_samp.saturating_mul(2));
        for i in 0..t_samp {
            let lv = left[i];
            let rv = right[i];
            if !lv.is_finite() || !rv.is_finite() {
                return Err(Error::validation(
                    "VAE produced non-finite waveform samples",
                ));
            }
            inter.push(lv);
            inter.push(rv);
        }
        let mut stw = st;
        stw.latents = None;
        stw.interleaved = Some(inter);
    }
    {
        let mut st = ctx_cell.borrow_mut();
        st.vae = None;
        release_phase_device(&mut st)?;
    }
    c.check()?;
    Ok(())
}

pub(crate) fn run_commit(
    ctx_cell: &RefCell<PhaseCtx>,
    engine: &AceStepMusicEngine,
    req: &MusicRequest,
    p: &mut dyn ProgressSink,
) -> Result<()> {
    let mut st = ctx_cell.borrow_mut();
    finish_strict_tracker(&st.plan, &st.top_trk, &["vae.encoder."])?;
    p.report(ProgressSnapshot::indeterminate(
        Stage::Saving,
        "Writing WAV and sidecar artifacts",
    ));
    let inter = st
        .interleaved
        .take()
        .ok_or_else(|| Error::conflict("interleaved audio missing at commit"))?;
    let art = write_music_artifacts(
        &engine.paths.output_dir,
        &inter,
        super::config::NATIVE_SAMPLE_RATE,
        2,
        req,
        st.resolved_seed,
    )?;
    st.artifact = Some(art);
    p.report(ProgressSnapshot {
        stage: Stage::Done,
        step: Some(1),
        total_steps: Some(1),
        fraction: Some(1.0),
        message: "Music generation complete".to_string(),
    });
    Ok(())
}
