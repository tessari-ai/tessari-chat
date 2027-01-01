//! Typed Qwen3-TTS request, real generation defaults and variant validation.

use std::path::PathBuf;

use crate::error::{Error, Result};
use crate::job::SeedSpec;

use super::condition::canonical_speaker;
use super::config::{TtsModelType, DEFAULT_SPEAKER_LABEL};
use super::prompts::TextConditioningMode;
use super::sampling::SamplingParams;

#[derive(Clone, Debug, PartialEq)]
/// Typed Qwen3-TTS synthesis request with variant-specific validation.
pub struct Qwen3TtsRequest {
    /// Input text to synthesize into speech.
    pub text: String,
    /// Language hint or canonical code (`"auto"` for automatic detection).
    pub language: String,
    /// Optional preset speaker identifier for CustomVoice.
    pub speaker: Option<String>,
    /// Optional natural-language style instruction.
    pub instruct: Option<String>,
    /// Optional reference audio path for voice cloning.
    pub voice_ref: Option<PathBuf>,
    /// Reserved reference transcript field (ICL mode is refused).
    pub reference_text: Option<String>,
    /// True to clone timbre from speaker embedding without transcript.
    pub x_vector_only_mode: bool,
    /// Text conditioning strategy for the talker.
    pub text_conditioning_mode: TextConditioningMode,
    /// Explicit user consent flag required for reference voice cloning.
    pub consent_confirmed: bool,
    /// Seed policy used to draw initial noise deterministically.
    pub seed: SeedSpec,
    /// Main talker token sampling parameters.
    pub sampling: SamplingParams,
    /// Sub-talker code predictor sampling parameters.
    pub sub_sampling: SamplingParams,
    /// Maximum number of codec frames to generate.
    pub max_new_tokens: usize,
}

impl Default for Qwen3TtsRequest {
    fn default() -> Self {
        Self {
            text: String::new(),
            language: "auto".to_string(),
            speaker: Some(DEFAULT_SPEAKER_LABEL.to_string()),
            instruct: None,
            voice_ref: None,
            reference_text: None,
            x_vector_only_mode: true,
            text_conditioning_mode: TextConditioningMode::Prefill,
            consent_confirmed: false,
            seed: SeedSpec::Random,
            sampling: SamplingParams {
                do_sample: true,
                temperature: 0.9,
                top_k: 50,
                top_p: 1.0,
                repetition_penalty: 1.05,
            },
            sub_sampling: SamplingParams {
                do_sample: true,
                temperature: 0.9,
                top_k: 50,
                top_p: 1.0,
                repetition_penalty: 1.0,
            },
            max_new_tokens: 8192,
        }
    }
}

fn unsupported(feature: &str) -> Error {
    Error::Unsupported {
        feature: feature.to_string(),
    }
}

impl Qwen3TtsRequest {
    /// Validates request fields and capabilities for the given TTS variant.
    pub fn validate_for_variant(&self, variant: TtsModelType) -> Result<()> {
        if self.text.trim().is_empty() {
            return Err(Error::validation("text must be non-empty"));
        }
        if self.max_new_tokens == 0 || self.max_new_tokens > 65536 {
            return Err(Error::validation("max_new_tokens out of range"));
        }
        if self.sampling.temperature <= 0.0 || !self.sampling.temperature.is_finite() {
            return Err(Error::validation("sampling temperature invalid"));
        }
        if self.sub_sampling.temperature <= 0.0 || !self.sub_sampling.temperature.is_finite() {
            return Err(Error::validation("subtalker temperature invalid"));
        }
        if self.reference_text.is_some() {
            return Err(unsupported(
                "reference_text transcript ICL conditioning is out of scope",
            ));
        }
        if !self.x_vector_only_mode {
            return Err(unsupported(
                "x_vector_only_mode=false (ICL clone) unsupported; use true",
            ));
        }
        match variant {
            TtsModelType::CustomVoice => {
                let sp = self
                    .speaker
                    .as_deref()
                    .ok_or_else(|| unsupported("CustomVoice requires a known speaker"))?;
                canonical_speaker(sp)
                    .map_err(|_| unsupported(&format!("unknown CustomVoice speaker '{sp}'")))?;
                if self.voice_ref.is_some() {
                    return Err(unsupported(
                        "voice_ref cloning belongs to Base, not CustomVoice",
                    ));
                }
            }
            TtsModelType::Base => {
                if self.speaker.is_some() {
                    return Err(unsupported(
                        "named speaker preset belongs to CustomVoice, not Base",
                    ));
                }
                if self.voice_ref.is_none() {
                    return Err(Error::validation(
                        "Base clone requires voice_ref reference audio",
                    ));
                }
                if !self.consent_confirmed {
                    return Err(Error::validation(
                        "voice cloning with reference audio requires consent_confirmed=true",
                    ));
                }
            }
            TtsModelType::VoiceDesign => {
                if self.speaker.is_some() || self.voice_ref.is_some() {
                    return Err(unsupported("VoiceDesign takes instruct text only"));
                }
                let has_instruct = self
                    .instruct
                    .as_deref()
                    .map(str::trim)
                    .is_some_and(|s| !s.is_empty());
                if !has_instruct {
                    return Err(Error::validation("VoiceDesign requires non-empty instruct"));
                }
            }
        }
        Ok(())
    }
}
