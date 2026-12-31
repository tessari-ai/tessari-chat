//! Speaker canonicalization and codec language/dialect prefix conditioning.

use crate::error::{Error, Result};

use super::config::{TalkerConfig, SPEAKERS};

/// Exact 10-entry short-code alias table used by reference `LanguageMap::exact`.
pub const LANGUAGE_ALIASES: [(&str, &str); 10] = [
    ("zh", "chinese"),
    ("en", "english"),
    ("ja", "japanese"),
    ("ko", "korean"),
    ("de", "german"),
    ("fr", "french"),
    ("ru", "russian"),
    ("pt", "portuguese"),
    ("es", "spanish"),
    ("it", "italian"),
];

/// Resolved speaker ID and codec conditioning prefix token IDs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodecCondition {
    pub speaker: Option<u32>,
    pub prefix: Vec<u32>,
    pub language: String,
}

/// Canonicalize a speaker label (trim, strip case-insensitive `" (default)"`, lowercase).
pub fn canonical_speaker(raw: &str) -> Result<String> {
    let mut s = raw.trim().to_ascii_lowercase();
    if let Some(stripped) = s.strip_suffix(" (default)") {
        s = stripped.trim().to_string();
    }
    if SPEAKERS.contains(&s.as_str()) {
        Ok(s)
    } else {
        Err(Error::validation(format!(
            "unsupported speaker '{raw}'; expected one of: {}",
            SPEAKERS.join(", ")
        )))
    }
}

/// Build codec conditioning prefix and optional speaker ID from language and speaker hint.
pub fn codec_condition(
    config: &TalkerConfig,
    language_hint: &str,
    speaker_raw: Option<&str>,
) -> Result<CodecCondition> {
    let mut language = language_hint.trim().to_ascii_lowercase();
    if language.is_empty() {
        language = "auto".to_string();
    } else if let Some((_, full)) = LANGUAGE_ALIASES
        .iter()
        .find(|(k, _)| *k == language.as_str())
    {
        language = (*full).to_string();
    }

    let mut spk_out = None;
    if let Some(raw) = speaker_raw {
        let canon = canonical_speaker(raw)?;
        let id = config.spk_id.get(&canon).copied().ok_or_else(|| {
            Error::validation(format!("missing spk_id entry for speaker '{canon}'"))
        })?;
        let dialect = config.spk_is_dialect.get(&canon).ok_or_else(|| {
            Error::validation(format!(
                "missing spk_is_dialect entry for speaker '{canon}'"
            ))
        })?;
        if (language == "chinese" || language == "auto") && dialect.is_some() {
            if let Some(d) = dialect {
                language = d.clone();
            }
        }
        spk_out = Some(id);
    }

    let mut prefix = Vec::with_capacity(4);
    if language == "auto" {
        prefix.push(config.codec_nothink_id);
    } else {
        prefix.push(config.codec_think_id);
    }
    prefix.push(config.codec_think_bos_id);
    if language != "auto" {
        let lid = config
            .codec_language_id
            .get(&language)
            .copied()
            .ok_or_else(|| {
                Error::validation(format!(
                    "unsupported language '{language}' (hint '{language_hint}')"
                ))
            })?;
        prefix.push(lid);
    }
    prefix.push(config.codec_think_eos_id);

    Ok(CodecCondition {
        speaker: spk_out,
        prefix,
        language,
    })
}
