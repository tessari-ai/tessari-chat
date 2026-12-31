//! Speech synthesis request type with explicit voice-cloning consent gate and bounded input checks.

use std::path::PathBuf;

use num_traits::ToPrimitive;

use super::super::wav_io::MAX_AUDIO_FILE_BYTES;
use super::t3::sampling::SamplingParams;
use super::tokenizer::vocab::is_supported_language;
use crate::contract::SpeechParams;
use crate::error::{Error, Result};
use crate::job::SeedSpec;

/// Request for Chatterbox multilingual TTS synthesis.
#[derive(Clone, Debug, PartialEq)]
pub struct TtsRequest {
    /// Core speech parameters (`text`, `language`, `voice`, `exaggeration`, `cfg_weight`, `temperature`, `seed`).
    pub speech: SpeechParams,
    /// Optional reference audio path for voice cloning (requires `consent_confirmed == true`).
    pub ref_audio: Option<PathBuf>,
    /// Explicit caller confirmation of voice-owner consent for reference cloning.
    pub consent_confirmed: bool,
    /// Optional maximum autoregressive token count (`None` -> reference default `1000`).
    pub max_new_tokens: Option<u32>,
    /// Repetition penalty warper (`2.0` default).
    pub repetition_penalty: f64,
    /// Minimum probability warper (`0.05` default).
    pub min_p: f64,
    /// Nucleus probability warper (`1.0` default).
    pub top_p: f64,
}

impl TtsRequest {
    /// Builds default-voice request using bundled `conds.pt` (`ref_audio = None`, `consent_confirmed = false`).
    pub fn default_voice(text: impl Into<String>, language: impl Into<String>) -> Self {
        Self {
            speech: SpeechParams {
                text: text.into(),
                language: language.into(),
                voice: Some("default".to_string()),
                style_instruct: None,
                exaggeration: 0.5,
                cfg_weight: 0.5,
                temperature: 0.8,
                seed: SeedSpec::Random,
            },
            ref_audio: None,
            consent_confirmed: false,
            max_new_tokens: None,
            repetition_penalty: 2.0,
            min_p: 0.05,
            top_p: 1.0,
        }
    }

    /// Wraps existing `SpeechParams` with default TTS warpers and no reference audio.
    pub fn from_speech_params(p: &SpeechParams) -> Self {
        Self {
            speech: p.clone(),
            ref_audio: None,
            consent_confirmed: false,
            max_new_tokens: None,
            repetition_penalty: 2.0,
            min_p: 0.05,
            top_p: 1.0,
        }
    }

    /// Sets reference audio path and explicit consent flag.
    pub fn with_ref_audio(mut self, path: impl Into<PathBuf>, consent_confirmed: bool) -> Self {
        self.ref_audio = Some(path.into());
        self.consent_confirmed = consent_confirmed;
        self
    }

    /// Overrides random seed specification.
    pub fn with_seed(mut self, seed: SeedSpec) -> Self {
        self.speech.seed = seed;
        self
    }

    /// Overrides maximum generated speech tokens limit.
    pub fn with_max_new_tokens(mut self, n: u32) -> Self {
        self.max_new_tokens = Some(n);
        self
    }

    pub(crate) fn sampling_params(&self) -> Result<SamplingParams> {
        let temperature = self
            .speech
            .temperature
            .to_f32()
            .ok_or_else(|| Error::validation("temperature f32 conversion failed"))?;
        let repetition_penalty = self
            .repetition_penalty
            .to_f32()
            .ok_or_else(|| Error::validation("repetition_penalty f32 conversion failed"))?;
        let min_p = self
            .min_p
            .to_f32()
            .ok_or_else(|| Error::validation("min_p f32 conversion failed"))?;
        let top_p = self
            .top_p
            .to_f32()
            .ok_or_else(|| Error::validation("top_p f32 conversion failed"))?;
        let sp = SamplingParams {
            temperature,
            repetition_penalty,
            min_p,
            top_p,
        };
        sp.validate()?;
        Ok(sp)
    }

    /// Validates parameters, language and consent BEFORE reading any reference audio file from disk.
    pub fn validate(&self) -> Result<()> {
        if self.ref_audio.is_some() && !self.consent_confirmed {
            return Err(Error::validation(
                "voice cloning with reference audio requires consent_confirmed=true",
            ));
        }
        self.speech.validate()?;
        if self
            .speech
            .style_instruct
            .as_ref()
            .is_some_and(|s| !s.trim().is_empty())
        {
            return Err(Error::validation(
                "style_instruct is not supported by Chatterbox TTS",
            ));
        }
        let lc = self.speech.language.to_lowercase();
        if !is_supported_language(&lc) {
            return Err(Error::validation(format!(
                "Unsupported language_id '{}'",
                self.speech.language
            )));
        }
        match self.speech.voice.as_deref() {
            None | Some("default") => {}
            Some(other) => {
                return Err(Error::validation(format!(
                    "voice preset '{other}' is not supported; use None, 'default', or ref_audio"
                )));
            }
        }
        self.sampling_params()?;
        if self.max_new_tokens == Some(0) {
            return Err(Error::validation("max_new_tokens must be positive"));
        }
        if let Some(path) = &self.ref_audio {
            let meta = std::fs::metadata(path)?;
            if meta.len() > MAX_AUDIO_FILE_BYTES {
                return Err(Error::validation(format!(
                    "reference audio file exceeds size cap ({} > {} bytes)",
                    meta.len(),
                    MAX_AUDIO_FILE_BYTES
                )));
            }
        }
        Ok(())
    }
}
