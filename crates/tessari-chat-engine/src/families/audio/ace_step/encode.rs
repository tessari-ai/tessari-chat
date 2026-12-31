//! Condition encoding and 5 Hz audio-code planner phases with strict bucket accounting.

use candle_core::{Device, Tensor};

use crate::cancel::CancelToken;
use crate::error::Result;
use crate::nn::{qwen3_06b_config, qwen3_2b_config, Qwen3Model};
use crate::progress::{ProgressSink, ProgressSnapshot, Stage};
use crate::weights::{SafetensorsSource, StrictLoadTracker};

use super::condition::{encode_condition_embeddings, silence_latent};
use super::keymap::{bucket_for_key, bucket_tracker_from_source, AioBucket};
use super::pipeline::AceStepMusicEngine;
use super::planner::{AudioCodePlanner, PlannerGenParams};
use super::prompt::{build_lm_metadata, build_prompts, tokenize_prompt_set};
use super::request::MusicRequest;
use super::synth::{phase_compute_device, PhaseCtx};
use super::tokenize::PromptTokenizer;

pub(crate) fn record_bucket_on_top(
    source: &SafetensorsSource,
    bucket: AioBucket,
    top_trk: &mut StrictLoadTracker,
) -> Result<usize> {
    let mut n = 0usize;
    for k in source.keys() {
        if bucket_for_key(&k) == Some(bucket) {
            top_trk.record_loaded(&k)?;
            n = n.saturating_add(1);
        }
    }
    Ok(n)
}

fn to_cpu(t: Tensor) -> Result<Tensor> {
    Ok(t.to_device(&Device::Cpu)?)
}

pub(crate) fn release_phase_device(st: &mut PhaseCtx) -> Result<()> {
    if let Some(d) = st.cur_dev.take() {
        d.synchronize()?;
        drop(d);
    }
    Ok(())
}

pub(crate) fn run_condition_phase(
    ctx_cell: &std::cell::RefCell<PhaseCtx>,
    source: &SafetensorsSource,
    engine: &AceStepMusicEngine,
    req: &MusicRequest,
    _cancel: &CancelToken,
    p: &mut dyn ProgressSink,
) -> Result<()> {
    p.report(ProgressSnapshot::indeterminate(
        Stage::LoadingTextEncoder,
        "Loading Qwen3 0.6B text condition encoder",
    ));
    let base_dev = engine.device.clone();
    let dev_c = phase_compute_device(&base_dev)?;
    {
        let mut st = ctx_cell.borrow_mut();
        st.cur_dev = Some(dev_c.clone());
        let mut trk06 = bucket_tracker_from_source(source, AioBucket::Qwen06b)?;
        let m06 = Qwen3Model::load_from_source(
            source,
            &mut trk06,
            "text_encoders.qwen3_06b.",
            qwen3_06b_config(),
            &dev_c,
        )?;
        trk06.finish(&[])?;
        record_bucket_on_top(source, AioBucket::Qwen06b, &mut st.top_trk)?;

        p.report(ProgressSnapshot::indeterminate(
            Stage::EncodingPrompt,
            "Encoding music prompts",
        ));
        let tok = PromptTokenizer::load(&engine.paths.tokenizer_dir)?;
        let pset = build_prompts(req, st.resolved_seed)?;
        let ids = tokenize_prompt_set(&tok, &pset)?;
        let (base_out, lyric_emb) =
            encode_condition_embeddings(&m06, &ids.qwen3_06b_ids, &ids.lyrics_ids)?;
        st.pos_ids = ids.lm_prompt_ids.clone();
        st.neg_ids = ids.lm_prompt_negative_ids.clone();
        st.ids = Some(ids);
        st.base_out = Some(to_cpu(base_out)?);
        st.lyric_emb = Some(to_cpu(lyric_emb)?);
        st.refer = Some(to_cpu(silence_latent(st.length, &dev_c)?)?);
        drop(m06);
    }
    release_phase_device(&mut ctx_cell.borrow_mut())?;
    Ok(())
}

pub(crate) fn run_planner_phase(
    ctx_cell: &std::cell::RefCell<PhaseCtx>,
    source: &SafetensorsSource,
    req: &MusicRequest,
    c: &CancelToken,
    p: &mut dyn ProgressSink,
    dev: &Device,
) -> Result<()> {
    let dev_p = phase_compute_device(dev)?;
    {
        let mut st = ctx_cell.borrow_mut();
        st.cur_dev = Some(dev_p.clone());
        p.report(ProgressSnapshot::indeterminate(
            Stage::LoadingTextEncoder,
            "Loading Qwen3 2B audio code planner",
        ));
        let mut trk2 = bucket_tracker_from_source(source, AioBucket::Qwen2b)?;
        let m2 = Qwen3Model::load_from_source(
            source,
            &mut trk2,
            "text_encoders.qwen3_2b.",
            qwen3_2b_config(),
            &dev_p,
        )?;
        trk2.finish(&[])?;
        record_bucket_on_top(source, AioBucket::Qwen2b, &mut st.top_trk)?;
        let planner = AudioCodePlanner::new(m2);
        let meta = build_lm_metadata(req, st.resolved_seed)?;
        let params = PlannerGenParams {
            cfg_scale: req.cfg_scale,
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            min_p: req.min_p,
            min_tokens: meta.min_tokens,
            max_tokens: meta.min_tokens,
            seed: st.resolved_seed,
        };
        let codes = if req.generate_audio_codes {
            planner.generate_codes(&st.pos_ids, &st.neg_ids, &params, c, p)?
        } else {
            vec![0u32; params.min_tokens.max(1)]
        };
        st.codes = Some(codes);
        st.planner = Some(planner);
    }
    Ok(())
}

pub(crate) fn run_drop_planner_phase(ctx_cell: &std::cell::RefCell<PhaseCtx>) -> Result<()> {
    let mut st = ctx_cell.borrow_mut();
    st.planner = None;
    st.lm06 = None;
    st.ids = None;
    st.pos_ids = Vec::new();
    st.neg_ids = Vec::new();
    release_phase_device(&mut st)?;
    Ok(())
}
