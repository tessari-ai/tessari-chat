//! Talker phase loading, prefill state assembly and autoregressive code planning.

use std::time::{Duration, Instant};

use candle_core::{DType, Device, Tensor};
use rand::{rngs::StdRng, SeedableRng};

use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::nn::math::{linear, rms_norm, AttnGeom};
use crate::progress::{ProgressSink, ProgressSnapshot, Stage};
use crate::weights::gguf::PackedGguf;
use crate::weights::StrictLoadTracker;

use super::condition::{canonical_speaker, codec_condition};
use super::config::{Qwen3TtsConfig, TtsModelType};
use super::pipeline::Qwen3TtsRequest;
use super::predictor::{generate_predictor_frame, PredictorWeights};
use super::prompts::{
    build_prefill_state, PrefillInputs, PromptEmbeddingState, PromptMode, TextConditioningMode,
    TokenizedPrompt,
};
use super::sampling::{apply_main_talker_processors, sample_or_argmax};
use super::talker::{forward_layers_cached, frame_embedding, text_project};
use super::weights::{load_predictor_weights, load_talker_weights, TalkerWeights};

pub(crate) fn ms_of(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

pub(crate) struct PlanContext<'a> {
    pub cfg: &'a Qwen3TtsConfig,
    pub req: &'a Qwen3TtsRequest,
    pub seed: u64,
}

fn run_talker_loop(
    tw: &TalkerWeights,
    pw: &PredictorWeights,
    state: &PromptEmbeddingState,
    ctx: PlanContext<'_>,
    cancel: &CancelToken,
    progress: &mut dyn ProgressSink,
) -> Result<Vec<Vec<u32>>> {
    let cfg = ctx.cfg;
    let req = ctx.req;
    let t = &cfg.talker_config;
    let h = t.hidden_size;
    let geom = AttnGeom {
        eps: f64::from(t.rms_norm_eps),
        theta: f64::from(t.rope_theta),
        heads: t.num_attention_heads,
        kv_heads: t.num_key_value_heads,
        head_dim: t.head_dim,
    };
    let mut kv: Vec<Option<(Tensor, Tensor)>> = vec![None; tw.layers.len()];
    let prompt_3d = state.prompt.unsqueeze(0)?;
    let pre_out = forward_layers_cached(&prompt_3d, &tw.layers, &geom, &mut kv)?;
    let p_len = pre_out.dims()[1];
    if p_len == 0 {
        return Err(Error::validation("talker prefill empty"));
    }
    let last_row = pre_out.narrow(1, p_len - 1, 1)?;
    let mut cur_h = rms_norm(&last_row, &tw.final_norm, geom.eps)?;
    let mut logits = linear(&cur_h, &tw.codec_head, None)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    if logits.len() != t.vocab_size {
        return Err(Error::WeightsInvalid {
            detail: "codec_head logits width mismatch".to_string(),
        });
    }
    let eos_idx =
        usize::try_from(t.codec_eos_token_id).map_err(|_| Error::validation("eos idx"))?;
    let codebook_bound = t.vocab_size.saturating_sub(1024);
    let trailing_rows = state.trailing_text.dims()[0];
    let total_u32 =
        u32::try_from(req.max_new_tokens).map_err(|_| Error::validation("max tokens u32"))?;
    let mut rng = StdRng::seed_from_u64(ctx.seed);
    let mut first_codes = Vec::<u32>::new();
    let mut frames = Vec::<Vec<u32>>::new();

    for step in 0..req.max_new_tokens {
        cancel.check()?;
        let mut sl = logits.clone();
        apply_main_talker_processors(
            &mut sl,
            t.vocab_size,
            eos_idx,
            step,
            req.sampling.repetition_penalty,
            &first_codes,
        )?;
        let chosen = sample_or_argmax(&sl, &req.sampling, &mut rng)?;
        if chosen == eos_idx {
            break;
        }
        if step.checked_add(1).is_none_or(|n| n >= req.max_new_tokens) {
            break;
        }
        if chosen >= codebook_bound {
            return Err(Error::validation("first code outside codebook bound"));
        }
        let fc = u32::try_from(chosen).map_err(|_| Error::validation("code u32"))?;
        let step_u64 = u64::try_from(step).map_err(|_| Error::validation("step u64"))?;
        let frame = generate_predictor_frame(
            pw,
            cfg,
            fc,
            &cur_h,
            &tw.codec_embedding,
            &req.sub_sampling,
            ctx.seed.wrapping_add(step_u64),
            &|| cancel.check(),
        )?;
        if frame.len() != t.num_code_groups || frame.first().copied() != Some(fc) {
            return Err(Error::validation("predictor frame malformed"));
        }
        first_codes.push(fc);
        let text_row = if step < trailing_rows {
            state.trailing_text.narrow(0, step, 1)?
        } else {
            state.tts_pad.reshape((1, h))?
        };
        let fe = frame_embedding(&text_row, &frame, &tw.codec_embedding, &pw.codec_embeddings)?;
        let next_out = forward_layers_cached(&fe.reshape((1, 1, h))?, &tw.layers, &geom, &mut kv)?;
        cur_h = rms_norm(&next_out.narrow(1, 0, 1)?, &tw.final_norm, geom.eps)?;
        logits = linear(&cur_h, &tw.codec_head, None)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        frames.push(frame);

        let step_u32 = u32::try_from(step).map_err(|_| Error::validation("step u32"))?;
        progress.report(ProgressSnapshot::steps(
            Stage::PlanningCodes,
            step_u32,
            total_u32,
            "planning speech codes",
        )?);
    }
    if frames.is_empty() {
        return Err(Error::validation("talker produced zero speech frames"));
    }
    Ok(frames)
}

pub(crate) struct PhaseBParams<'a> {
    pub packed: &'a PackedGguf,
    pub cfg: &'a Qwen3TtsConfig,
    pub req: &'a Qwen3TtsRequest,
    pub prompt_tokens: &'a TokenizedPrompt,
    pub speaker_emb: Option<&'a Tensor>,
}

pub(crate) struct PhaseBPlan {
    pub frames: Vec<Vec<u32>>,
    pub language: String,
    pub load_ms: u64,
    pub plan_ms: u64,
    pub talker_alive_after_drop: u64,
}

pub(crate) fn plan_frames(
    params: PhaseBParams<'_>,
    tracker: &mut StrictLoadTracker,
    dev: &Device,
    cancel: &CancelToken,
    progress: &mut dyn ProgressSink,
) -> Result<PhaseBPlan> {
    let PhaseBParams {
        packed,
        cfg,
        req,
        prompt_tokens,
        speaker_emb,
    } = params;
    let t0 = Instant::now();
    let mut tw_opt: Option<TalkerWeights> = Some(load_talker_weights(
        packed.gguf_source(),
        cfg,
        tracker,
        dev,
    )?);
    let mut pw_opt: Option<PredictorWeights> = Some(load_predictor_weights(
        packed.gguf_source(),
        cfg,
        tracker,
        dev,
    )?);
    let load_ms = ms_of(t0.elapsed());
    let t1 = Instant::now();
    let t = &cfg.talker_config;
    let mode = match cfg.tts_model_type {
        TtsModelType::CustomVoice => PromptMode::CustomVoice,
        TtsModelType::Base => PromptMode::BaseXVector,
        TtsModelType::VoiceDesign => PromptMode::VoiceDesign,
    };
    let canon_spk = match req.speaker.as_deref() {
        Some(s) if mode == PromptMode::CustomVoice => Some(canonical_speaker(s)?),
        _ => None,
    };
    let language = codec_condition(t, &req.language, canon_spk.as_deref())?.language;
    let text_cond = if mode == PromptMode::BaseXVector {
        req.text_conditioning_mode
    } else {
        TextConditioningMode::Prefill
    };
    let tw_ref = tw_opt
        .as_ref()
        .ok_or_else(|| Error::validation("talker missing"))?;
    let pw_ref = pw_opt
        .as_ref()
        .ok_or_else(|| Error::validation("predictor missing"))?;
    let embed_text = |ids: &[u32]| -> Result<Tensor> {
        if ids.is_empty() {
            return Ok(Tensor::zeros((0, t.text_hidden_size), DType::F32, dev)?);
        }
        let idx = Tensor::from_vec(ids.to_vec(), (ids.len(),), dev)?;
        Ok(tw_ref.text_embedding.index_select(&idx, 0)?)
    };
    let embed_codec = |ids: &[u32]| -> Result<Tensor> {
        if ids.is_empty() {
            return Ok(Tensor::zeros((0, t.hidden_size), DType::F32, dev)?);
        }
        let idx = Tensor::from_vec(ids.to_vec(), (ids.len(),), dev)?;
        Ok(tw_ref.codec_embedding.index_select(&idx, 0)?)
    };
    let tp = |x: &Tensor| {
        text_project(
            x,
            &tw_ref.fc1_w,
            &tw_ref.fc1_b,
            &tw_ref.fc2_w,
            &tw_ref.fc2_b,
        )
    };
    let inputs = PrefillInputs {
        mode,
        prompt: prompt_tokens,
        language: &req.language,
        speaker: canon_spk.as_deref(),
        text_cond,
        speaker_embedding: speaker_emb,
    };
    let state = build_prefill_state(cfg, &inputs, &embed_text, &embed_codec, &tp)?;
    let seed = req.seed.resolve_batch_seed()?;
    let frames = run_talker_loop(
        tw_ref,
        pw_ref,
        &state,
        PlanContext { cfg, req, seed },
        cancel,
        progress,
    )?;
    let plan_ms = ms_of(t1.elapsed());
    drop(tw_opt.take());
    drop(pw_opt.take());
    let alive_after_drop = u64::from(tw_opt.is_some() || pw_opt.is_some());
    Ok(PhaseBPlan {
        frames,
        language,
        load_ms,
        plan_ms,
        talker_alive_after_drop: alive_after_drop,
    })
}
