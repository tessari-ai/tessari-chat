//! Vocabulary constants, language validation and text preprocessing for the multilingual tokenizer.

use unicode_normalization::UnicodeNormalization;

use crate::error::{Error, Result};

/// Supported ISO-639-1 language codes accepted by the multilingual checkpoint.
pub const SUPPORTED_LANGUAGE_CODES: [&str; 23] = [
    "ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja", "ko", "ms", "nl", "no",
    "pl", "pt", "ru", "sv", "sw", "tr", "zh",
];

/// Literal space marker token replaced for ordinary spaces before encoding.
pub const SPACE_TOKEN: &str = "[SPACE]";
/// Start-of-text special token text in the vocabulary (`[START]`, ID 255).
pub const SOT_TOKEN_TEXT: &str = "[START]";
/// End-of-text special token text in the vocabulary (`[STOP]`, ID 0).
pub const EOT_TOKEN_TEXT: &str = "[STOP]";

/// Returns whether `lang` (case-insensitive) is one of the 23 supported codes.
pub fn is_supported_language(lang: &str) -> bool {
    let lc = lang.to_lowercase();
    SUPPORTED_LANGUAGE_CODES.contains(&lc.as_str())
}

/// Applies lowercase conversion then compatibility decomposition (`NFKD`) in that order.
pub fn preprocess_base(raw_text: &str, lowercase: bool, nfkd_normalize: bool) -> String {
    let mut s = if lowercase {
        raw_text.to_lowercase()
    } else {
        raw_text.to_string()
    };
    if nfkd_normalize {
        s = s.nfkd().collect();
    }
    s
}

fn decompose_hangul(text: &str) -> String {
    let mut out = String::with_capacity(text.len().saturating_add(8));
    for ch in text.chars() {
        let code = u32::from(ch);
        if !(0xAC00..=0xD7A3).contains(&code) {
            out.push(ch);
            continue;
        }
        let base = code - 0xAC00;
        let lead = char::from_u32(0x1100 + base / 588);
        let vowel = char::from_u32(0x1161 + (base % 588) / 28);
        if let Some(l) = lead {
            out.push(l);
        }
        if let Some(v) = vowel {
            out.push(v);
        }
        let tail_code = base % 28;
        if tail_code > 0 {
            if let Some(t) = char::from_u32(0x11A7 + tail_code) {
                out.push(t);
            }
        }
    }
    out.trim().to_string()
}

/// Applies pure language-specific normalization on preprocessed text for `lang_lower`.
///
/// `ru` and `he` pass through unchanged; `ko` decomposes Hangul syllables into Jamo;
/// external-dictionary scripts `zh` and `ja` return `Error::Unsupported` instead of
/// producing unsegmented pseudo-tokens.
pub fn language_transform(text: &str, lang_lower: &str) -> Result<String> {
    match lang_lower {
        "zh" | "ja" => Err(Error::Unsupported {
            feature: format!(
                "language '{lang_lower}' text converter requires an external segmentation/dictionary model"
            ),
        }),
        "ko" => Ok(decompose_hangul(text)),
        _ => Ok(text.to_string()),
    }
}
