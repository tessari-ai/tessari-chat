//! Qwen3-TTS 1.7B family: 12 Hz codec, talker, code predictor and voice conditioning in pure Rust.

mod codec;
mod condition;
mod config;
mod convs;
mod keymap;
mod layers;
mod loader;
mod melbank;
mod pipeline;
mod planner;
mod predictor;
mod prompts;
mod request;
mod runtime;
mod sampling;
mod sidecar;
mod speaker;
mod talker;
mod tokenizer;
mod weights;

pub use codec::{QuantizerTables, Qwen3CodecDecoder, SpeechDecoderConfig, SpeechTokenizerConfig};
pub use condition::{canonical_speaker, codec_condition, CodecCondition, LANGUAGE_ALIASES};
pub use config::{
    CodePredictorConfig, Qwen3TtsConfig, SpeakerEncoderConfig, TalkerConfig, TtsModelType,
    DEFAULT_SPEAKER_LABEL, SPEAKERS,
};
pub use keymap::{
    codec_decoder_expected_keys, codec_decoder_for_config, ecapa_expected_keys,
    qwen_allow_unused_prefixes, talker_predictor_expected_keys, talker_predictor_for_config,
};
pub use melbank::{
    compute_qwen3_speaker_mel, mel_triangle_raw, slaney_filterbank, slaney_hz_to_mel,
    slaney_mel_to_hz, MelFilterbank,
};
pub use pipeline::{Qwen3TtsEngine, Qwen3TtsModelInfo, Qwen3TtsPaths};
pub use predictor::{generate_predictor_frame, project_code_predictor_input, PredictorWeights};
pub use prompts::{
    build_prefill_state, PrefillInputs, PromptEmbeddingState, PromptMode, TextConditioningMode,
    TokenizedPrompt,
};
pub use request::Qwen3TtsRequest;
pub use runtime::Qwen3PhaseStats;
pub use sampling::{
    apply_main_talker_processors, apply_repetition_penalty, apply_temperature, apply_top_k,
    apply_top_p, argmax, run_cancellable_code_loop, sample_or_argmax, SamplingParams,
};
pub use sidecar::{
    commit_wav_and_sidecar, sha256_bytes_hex, sha256_file_hex, OutputMeta, Qwen3TtsSidecar,
};
pub use speaker::{
    encode_ecapa_features, reflect_pad_bct, res2net_merge, se_res2net_forward, squeeze_excite,
    tdnn_forward, Conv1dW, EcapaBlockWeights, EcapaConfig, EcapaWeights,
};
pub use talker::{frame_embedding, run_talker_first_code_loop, text_project};
pub use tokenizer::{
    build_assistant_prompt, build_instruct_prompt, build_prompt_tokens, PromptEncoder,
    Qwen3Tokenizer,
};

#[cfg(test)]
mod accounting_tests;
#[cfg(test)]
mod atomic_tests;
#[cfg(test)]
mod backend_tests;
#[cfg(test)]
mod bpe_tests;
#[cfg(test)]
mod clone_smoke_tests;
#[cfg(test)]
mod decode_tests;
#[cfg(test)]
mod encode_tests;
#[cfg(test)]
mod engine_tests;
#[cfg(test)]
mod fixtures;
#[cfg(test)]
mod frames_tests;
#[cfg(test)]
mod frontend_tests;
#[cfg(test)]
mod prefill_tests;
#[cfg(test)]
mod prompt_tests;
#[cfg(test)]
mod sample_tests;
#[cfg(test)]
mod smoke_helpers_tests;
#[cfg(test)]
mod smoke_tests;
#[cfg(test)]
mod synth_tests;
#[cfg(test)]
mod tensor_tests;
#[cfg(test)]
mod validation_tests;
#[cfg(test)]
mod warper_tests;

mod descriptor;
mod instance;
mod plugin;

pub use self::descriptor::{
    normalize_speaker, qwen3_base_descriptor, qwen3_customvoice_descriptor,
    qwen3_voicedesign_descriptor, QWEN3_BASE_FAMILY_ID, QWEN3_CUSTOMVOICE_FAMILY_ID,
    QWEN3_VD_FAMILY_ID,
};
pub use self::instance::{qwen3_request_from_job, Qwen3Instance};
pub use self::plugin::Qwen3FamilyPlugin;
