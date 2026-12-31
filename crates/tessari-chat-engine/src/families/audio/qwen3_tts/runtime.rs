//! Phase-unload real-weight Qwen3-TTS synthesis (ECAPA, talker+predictor, 12 Hz decode).

use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;

use candle_core::{Device, Tensor};
use serde::{Deserialize, Serialize};

use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::families::audio::decode::decode_audio;
use crate::families::audio::wav_io::{self, AudioPcm};
use crate::progress::{ProgressSink, ProgressSnapshot, Stage};
use crate::weights::gguf::PackedGguf;
use crate::weights::StrictLoadTracker;

use super::codec::{Qwen3CodecDecoder, SpeechTokenizerConfig};
use super::config::{Qwen3TtsConfig, TtsModelType};
use super::keymap::{
    codec_decoder_for_config, qwen_allow_unused_prefixes, talker_predictor_for_config,
};
use super::melbank::compute_qwen3_speaker_mel;
use super::pipeline::Qwen3TtsRequest;
use super::planner::{ms_of, plan_frames, PhaseBParams, PhaseBPlan};
use super::speaker::{encode_ecapa_features, EcapaConfig, EcapaWeights};
use super::tokenizer::{build_prompt_tokens, Qwen3Tokenizer};
use super::weights::load_ecapa_weights;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Qwen3PhaseStats {
    pub ecapa_resident_during_talker: u64,
    pub talker_resident_during_codec_decode: u64,
    pub frame_count: u64,
    pub ecapa_phase_ms: u64,
    pub talker_load_ms: u64,
    pub prefill_plan_ms: u64,
    pub codec_load_ms: u64,
    pub codec_decode_ms: u64,
}

pub struct Qwen3RunOutcome {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub language: String,
    pub stats: Qwen3PhaseStats,
}

fn read_reference_pcm(path: &Path) -> Result<AudioPcm> {
    let len = std::fs::metadata(path)?.len();
    if len > wav_io::MAX_AUDIO_FILE_BYTES {
        return Err(Error::validation("reference audio exceeds size cap"));
    }
    let is_wav = path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("wav"));
    if is_wav {
        wav_io::read_wav(path)
    } else {
        decode_audio(path)
    }
}

pub(crate) fn run_real_waveform(
    packed: &PackedGguf,
    req: &Qwen3TtsRequest,
    dev: &Device,
    cancel: &CancelToken,
    progress: &mut dyn ProgressSink,
) -> Result<Qwen3RunOutcome> {
    cancel.check()?;
    let cfg = Qwen3TtsConfig::from_json_bytes(packed.sidecar("config.json")?)?;
    let st =
        SpeechTokenizerConfig::from_json_bytes(packed.sidecar("speech_tokenizer/config.json")?)?;
    cfg.validate_pair(&st)?;
    req.validate_for_variant(cfg.tts_model_type)?;

    let mut expected = talker_predictor_for_config(&cfg);
    expected.extend(codec_decoder_for_config(&st));
    let source_keys: BTreeSet<String> = packed.directory().keys().into_iter().collect();
    let mut tracker = StrictLoadTracker::new(expected, source_keys);
    let allow = qwen_allow_unused_prefixes(cfg.tts_model_type == TtsModelType::Base);
    let allow_refs: Vec<&str> = allow.iter().map(String::as_str).collect();
    let mut stats = Qwen3PhaseStats::default();

    progress.report(ProgressSnapshot::indeterminate(
        Stage::LoadingTextEncoder,
        "speaker conditioning",
    ));
    let ta = Instant::now();
    let mut ecapa_opt: Option<EcapaWeights> = None;
    let mut speaker_emb: Option<Tensor> = None;
    if cfg.tts_model_type == TtsModelType::Base {
        let enc = cfg
            .speaker_encoder_config
            .as_ref()
            .ok_or_else(|| Error::WeightsInvalid {
                detail: "Base config missing speaker_encoder_config".to_string(),
            })?;
        let ecfg = EcapaConfig {
            embedding_dim: enc.enc_dim,
            ..Default::default()
        };
        let ew = load_ecapa_weights(packed.gguf_source(), &ecfg, &mut tracker, dev)?;
        let ref_path = req
            .voice_ref
            .as_deref()
            .ok_or_else(|| Error::validation("Base requires voice_ref"))?;
        let pcm = read_reference_pcm(ref_path)?;
        let mel = compute_qwen3_speaker_mel(&pcm.samples, pcm.sample_rate, dev)?;
        let emb_vec = encode_ecapa_features(&ew, &ecfg, &mel)?;
        ecapa_opt = Some(ew);
        drop(mel);
        if emb_vec.len() != cfg.talker_config.hidden_size {
            return Err(Error::validation("speaker embedding width mismatch"));
        }
        let n = emb_vec.len();
        speaker_emb = Some(Tensor::from_vec(emb_vec, (1, n), dev)?);
    }
    drop(ecapa_opt.take());
    stats.ecapa_phase_ms = ms_of(ta.elapsed());

    let tok = Qwen3Tokenizer::from_sidecars(
        packed.sidecar("vocab.json")?,
        packed.sidecar("merges.txt")?,
        packed.sidecar("tokenizer_config.json")?,
        cfg.im_start_token_id,
        cfg.im_end_token_id,
    )?;
    let prompt_tokens = build_prompt_tokens(&tok, &cfg, &req.text, req.instruct.as_deref())?;
    drop(tok);
    stats.ecapa_resident_during_talker = u64::from(ecapa_opt.is_some());

    progress.report(ProgressSnapshot::indeterminate(
        Stage::LoadingModel,
        "loading talker and predictor",
    ));
    let phase_b: PhaseBPlan = plan_frames(
        PhaseBParams {
            packed,
            cfg: &cfg,
            req,
            prompt_tokens: &prompt_tokens,
            speaker_emb: speaker_emb.as_ref(),
        },
        &mut tracker,
        dev,
        cancel,
        progress,
    )?;
    let PhaseBPlan {
        frames,
        language: language_used,
        load_ms,
        plan_ms,
        talker_alive_after_drop: alive_talk,
    } = phase_b;
    drop(speaker_emb);
    stats.talker_load_ms = load_ms;
    stats.prefill_plan_ms = plan_ms;
    stats.frame_count = u64::try_from(frames.len()).unwrap_or(u64::MAX);
    cancel.check()?;

    progress.report(ProgressSnapshot::indeterminate(
        Stage::DecodingVae,
        "decoding 12 Hz speech codes",
    ));
    let tl = Instant::now();
    let t_len = frames.len();
    let groups = st.decoder_config.num_quantizers;
    let mut flat_codes = Vec::with_capacity(
        t_len
            .checked_mul(groups)
            .ok_or_else(|| Error::validation("code len overflow"))?,
    );
    for row in &frames {
        if row.len() != groups {
            return Err(Error::validation("frame group count mismatch"));
        }
        for &c in row {
            let ci = usize::try_from(c).map_err(|_| Error::validation("code index overflow"))?;
            if ci >= st.decoder_config.codebook_size {
                return Err(Error::validation("code exceeds codebook_size"));
            }
            flat_codes.push(c);
        }
    }
    let dec = Qwen3CodecDecoder::from_source(packed.gguf_source(), st.clone(), dev)?;
    for k in codec_decoder_for_config(&st) {
        tracker.record_loaded(&k)?;
    }
    tracker.finish(&allow_refs)?;
    stats.codec_load_ms = ms_of(tl.elapsed());
    stats.talker_resident_during_codec_decode = alive_talk;

    let td = Instant::now();
    cancel.check()?;
    let wav = dec.decode_codes(&flat_codes, t_len, &|| cancel.check())?;
    drop(dec);
    stats.codec_decode_ms = ms_of(td.elapsed());
    let expected_samples = t_len
        .checked_mul(st.decode_upsample_rate)
        .ok_or_else(|| Error::validation("sample count overflow"))?;
    if wav.len() != expected_samples || wav.iter().any(|v| !v.is_finite()) {
        return Err(Error::validation("decoded waveform check failed"));
    }
    Ok(Qwen3RunOutcome {
        samples: wav,
        sample_rate: st.output_sample_rate,
        language: language_used,
        stats,
    })
}
