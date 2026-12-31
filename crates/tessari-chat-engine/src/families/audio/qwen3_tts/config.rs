//! Typed Qwen3-TTS root/talker config parsing, speaker dialect rules and validation.

use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer};

use crate::error::{Error, Result};

use super::codec::SpeechTokenizerConfig;

/// Canonical ordered 9-speaker allowlist for Qwen3-TTS CustomVoice.
pub const SPEAKERS: [&str; 9] = [
    "aiden", "dylan", "eric", "ono_anna", "ryan", "serena", "sohee", "uncle_fu", "vivian",
];

/// Default CustomVoice speaker UI label canonicalizing to `"vivian"`.
pub const DEFAULT_SPEAKER_LABEL: &str = "Vivian (default)";

/// Model variant selector from `tts_model_type`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TtsModelType {
    CustomVoice,
    Base,
    VoiceDesign,
}

/// `code_predictor_config` geometry inside `talker_config`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct CodePredictorConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    #[serde(default = "default_cp_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_cp_theta")]
    pub rope_theta: f32,
}

fn default_cp_eps() -> f32 {
    1e-6
}

fn default_cp_theta() -> f32 {
    1_000_000.0
}

fn default_talker_eps() -> f32 {
    1e-6
}

fn default_talker_theta() -> f32 {
    1_000_000.0
}

/// `speaker_encoder_config` block (required for Base).
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct SpeakerEncoderConfig {
    pub enc_dim: usize,
    pub sample_rate: u32,
}

fn de_dialect_map<'de, D>(
    deserializer: D,
) -> std::result::Result<BTreeMap<String, Option<String>>, D::Error>
where
    D: Deserializer<'de>,
{
    let raw = BTreeMap::<String, serde_json::Value>::deserialize(deserializer)?;
    let mut out = BTreeMap::new();
    for (k, v) in raw {
        let parsed = match v {
            serde_json::Value::Bool(false) => None,
            serde_json::Value::String(s) if !s.is_empty() => Some(s),
            _ => {
                return Err(serde::de::Error::custom(format!(
                    "spk_is_dialect for '{k}' must be false or a non-empty string"
                )))
            }
        };
        out.insert(k, parsed);
    }
    Ok(out)
}

/// `talker_config` section of root `config.json`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct TalkerConfig {
    pub hidden_size: usize,
    pub text_hidden_size: usize,
    pub text_vocab_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub num_code_groups: usize,
    pub vocab_size: usize,
    pub codec_bos_id: u32,
    pub codec_eos_token_id: u32,
    pub codec_think_id: u32,
    pub codec_nothink_id: u32,
    pub codec_pad_id: u32,
    pub codec_think_bos_id: u32,
    pub codec_think_eos_id: u32,
    #[serde(default)]
    pub codec_language_id: BTreeMap<String, u32>,
    #[serde(default)]
    pub spk_id: BTreeMap<String, u32>,
    #[serde(default, deserialize_with = "de_dialect_map")]
    pub spk_is_dialect: BTreeMap<String, Option<String>>,
    pub code_predictor_config: CodePredictorConfig,
    #[serde(default = "default_talker_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_talker_theta")]
    pub rope_theta: f32,
}

/// Root Qwen3-TTS `config.json` typed configuration.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Qwen3TtsConfig {
    pub tts_model_type: TtsModelType,
    pub tts_model_size: String,
    pub tokenizer_type: String,
    pub tts_bos_token_id: u32,
    pub tts_eos_token_id: u32,
    pub tts_pad_token_id: u32,
    pub im_start_token_id: u32,
    pub im_end_token_id: u32,
    pub assistant_token_id: u32,
    pub talker_config: TalkerConfig,
    #[serde(default)]
    pub speaker_encoder_config: Option<SpeakerEncoderConfig>,
}

impl Qwen3TtsConfig {
    /// Parse `config.json` bytes and run structural + cross-field validation.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let cfg: Self = serde_json::from_slice(bytes)
            .map_err(|e| Error::validation(format!("invalid Qwen3-TTS config.json: {e}")))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate model variant, speaker/dialect maps and talker/codec dimensions.
    pub fn validate(&self) -> Result<()> {
        if self.tokenizer_type != "qwen3_tts_tokenizer_12hz" {
            return Err(Error::validation(format!(
                "tokenizer_type must be qwen3_tts_tokenizer_12hz, got '{}'",
                self.tokenizer_type
            )));
        }
        let t = &self.talker_config;
        if t.hidden_size == 0
            || t.text_hidden_size == 0
            || t.num_hidden_layers == 0
            || t.num_code_groups < 2
            || t.num_attention_heads == 0
            || t.num_key_value_heads == 0
            || !t.num_attention_heads.is_multiple_of(t.num_key_value_heads)
            || t.head_dim == 0
            || t.vocab_size == 0
        {
            return Err(Error::validation("invalid talker geometry dimensions"));
        }
        let cp = &t.code_predictor_config;
        if cp.hidden_size == 0
            || cp.num_hidden_layers == 0
            || cp.num_attention_heads == 0
            || cp.vocab_size == 0
        {
            return Err(Error::validation("invalid code predictor dimensions"));
        }
        for (label, id) in [
            ("codec_bos_id", t.codec_bos_id),
            ("codec_eos_token_id", t.codec_eos_token_id),
            ("codec_think_id", t.codec_think_id),
            ("codec_nothink_id", t.codec_nothink_id),
            ("codec_pad_id", t.codec_pad_id),
            ("codec_think_bos_id", t.codec_think_bos_id),
            ("codec_think_eos_id", t.codec_think_eos_id),
        ] {
            if u64::from(id) >= u64::try_from(t.vocab_size).unwrap_or(u64::MAX) {
                return Err(Error::validation(format!(
                    "{label} {id} outside vocab_size {}",
                    t.vocab_size
                )));
            }
        }
        if t.codec_language_id.is_empty() {
            return Err(Error::validation("codec_language_id map must be non-empty"));
        }
        for (name, &id) in &t.codec_language_id {
            if usize::try_from(id).map_or(true, |u| u >= t.vocab_size) {
                return Err(Error::validation(format!(
                    "language id for '{name}' outside vocab_size"
                )));
            }
        }
        for (spk, &id) in &t.spk_id {
            if usize::try_from(id).map_or(true, |u| u >= t.vocab_size) {
                return Err(Error::validation(format!(
                    "spk_id for '{spk}' outside vocab_size"
                )));
            }
            if !t.spk_is_dialect.contains_key(spk) {
                return Err(Error::validation(format!(
                    "missing spk_is_dialect entry for '{spk}'"
                )));
            }
        }
        for (spk, d) in &t.spk_is_dialect {
            if let Some(dname) = d {
                if !t.codec_language_id.contains_key(dname) {
                    return Err(Error::validation(format!(
                        "dialect '{dname}' for speaker '{spk}' missing from codec_language_id"
                    )));
                }
            }
        }
        match self.tts_model_type {
            TtsModelType::CustomVoice => {
                for spk in SPEAKERS {
                    if !t.spk_id.contains_key(spk) {
                        return Err(Error::validation(format!(
                            "CustomVoice spk_id missing canonical speaker '{spk}'"
                        )));
                    }
                }
            }
            TtsModelType::Base => {
                let enc = self.speaker_encoder_config.as_ref().ok_or_else(|| {
                    Error::validation("Base tts_model_type requires speaker_encoder_config")
                })?;
                if enc.enc_dim != t.hidden_size || enc.sample_rate == 0 {
                    return Err(Error::validation(
                        "speaker_encoder_config enc_dim must equal talker hidden_size",
                    ));
                }
            }
            TtsModelType::VoiceDesign => {}
        }
        Ok(())
    }

    /// Validate root config compatibility with the embedded speech tokenizer config.
    pub fn validate_pair(&self, st: &SpeechTokenizerConfig) -> Result<()> {
        st.validate()?;
        self.validate()?;
        if self.talker_config.num_code_groups != st.decoder_config.num_quantizers {
            return Err(Error::validation(format!(
                "talker num_code_groups {} != codec num_quantizers {}",
                self.talker_config.num_code_groups, st.decoder_config.num_quantizers
            )));
        }
        Ok(())
    }
}
