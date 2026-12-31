//! Grapheme multilingual tokenizer with language-token prefix and `[SPACE]` normalization.

pub mod punc;
pub mod vocab;

#[cfg(test)]
mod tests;

use std::path::Path;

use tokenizers::Tokenizer;

use crate::error::{Error, Result};
use vocab::{
    is_supported_language, language_transform, preprocess_base, EOT_TOKEN_TEXT, SOT_TOKEN_TEXT,
    SPACE_TOKEN,
};

/// Tokenizer over the multilingual grapheme vocabulary (`BPE` model, `[SPACE]` marker).
#[derive(Debug)]
pub struct MtlTokenizer {
    inner: Tokenizer,
}

impl MtlTokenizer {
    /// Constructs a tokenizer from raw JSON bytes, verifying `[START]` and `[STOP]` exist.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let inner = Tokenizer::from_bytes(bytes).map_err(|e| Error::WeightsInvalid {
            detail: e.to_string(),
        })?;
        let vocab = inner.get_vocab(true);
        if !vocab.contains_key(SOT_TOKEN_TEXT) || !vocab.contains_key(EOT_TOKEN_TEXT) {
            return Err(Error::WeightsInvalid {
                detail: "vocabulary missing [START] or [STOP] tokens".to_string(),
            });
        }
        Ok(Self { inner })
    }

    /// Loads the tokenizer JSON from a local file path.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    /// Preprocesses raw text by optional lowercase followed by optional `NFKD` normalization.
    pub fn preprocess_text(&self, raw_text: &str, lowercase: bool, nfkd_normalize: bool) -> String {
        preprocess_base(raw_text, lowercase, nfkd_normalize)
    }

    /// Encodes text for `language_id`, prepending `[lang]` and replacing spaces with `[SPACE]`.
    ///
    /// Invalid language codes fail with validation error. Returns a 1D list of token IDs
    /// without batch axis. Script converters requiring external dictionaries (`zh`, `ja`)
    /// return `Error::Unsupported`.
    pub fn encode(&self, txt: &str, language_id: Option<&str>) -> Result<Vec<i64>> {
        let lang_norm = match language_id {
            Some(raw_lang) if !raw_lang.is_empty() => {
                let lc = raw_lang.to_lowercase();
                if !is_supported_language(&lc) {
                    return Err(Error::validation(format!(
                        "Unsupported language_id '{raw_lang}'"
                    )));
                }
                Some(lc)
            }
            _ => None,
        };

        let mut text = self.preprocess_text(txt, true, true);
        if let Some(lc) = &lang_norm {
            text = language_transform(&text, lc)?;
            text = format!("[{lc}]{text}");
        }
        text = text.replace(' ', SPACE_TOKEN);
        let enc = self
            .inner
            .encode(text, true)
            .map_err(|e| Error::validation(format!("grapheme encoding failed: {e}")))?;
        Ok(enc.get_ids().iter().map(|&id| i64::from(id)).collect())
    }

    /// Encodes `text` into 1D token IDs (caller adds batch axis and start/end speech markers).
    pub fn text_to_tokens(&self, text: &str, language_id: Option<&str>) -> Result<Vec<i64>> {
        self.encode(text, language_id)
    }
}
