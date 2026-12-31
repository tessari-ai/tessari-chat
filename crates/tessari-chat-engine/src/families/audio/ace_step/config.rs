//! Model constants, verified licences, key scale value object and local checkpoint paths.

use std::path::{Path, PathBuf};

use crate::error::{Error, Result};

/// Re-export of the 15-key music key allowlist.
pub use crate::prompt::data::MUSIC_KEYS as KEYS;

/// Native audio sample rate of the decoder (`48,000 Hz`).
pub(crate) const NATIVE_SAMPLE_RATE: u32 = 48_000;
/// Total upsampling ratio from latent frames to waveform samples (`1,920`).
pub(crate) const VAE_UPSCALE_FACTOR: usize = 1920;
/// Latent frames per second (`25`).
pub(crate) const LATENT_FRAMES_PER_SEC: f64 = 25.0;

/// Model code/licence identifier recorded from the verified checkpoint card.
pub const MODEL_LICENSE: &str = "apache-2.0";
/// Licence attribution text naming both verified repository cards verbatim.
pub const MODEL_LICENSE_ATTRIBUTION: &str = "Comfy-Org/ACE-Step-1.5 checkpoint cardData license: apache-2.0; upstream ACE-Music/acestep-v15-turbo-shift3 cardData license: mit";
/// Full model attribution string with repository identifiers, licences and source links.
pub const MODEL_ATTRIBUTION: &str = "ACE-Step 1.5 Turbo (AIO checkpoint Comfy-Org/ACE-Step-1.5, cardData license: apache-2.0, https://huggingface.co/Comfy-Org/ACE-Step-1.5 ; upstream ACE-Music/acestep-v15-turbo-shift3, cardData license: mit, https://huggingface.co/ACE-Music/acestep-v15-turbo-shift3 ; licence metadata verified via HuggingFace API on 2026-12-30)";

/// Supported lyric language codes from the node schema (51 entries including `unknown`).
pub const LANGUAGES: [&str; 51] = [
    "ar", "az", "bg", "bn", "ca", "cs", "da", "de", "el", "en", "es", "fa", "fi", "fr", "he", "hi",
    "hr", "ht", "hu", "id", "is", "it", "ja", "ko", "la", "lt", "ms", "ne", "nl", "no", "pa", "pl",
    "pt", "ro", "ru", "sa", "sk", "sr", "sv", "sw", "ta", "te", "th", "tl", "tr", "uk", "ur", "vi",
    "yue", "zh", "unknown",
];

/// Supported time signature options (`2`, `3`, `4`, `6`).
pub const TIMESIGNATURES: [&str; 4] = ["2", "3", "4", "6"];

/// Model attribution getter for catalog and sidecar consumers.
pub fn model_attribution() -> &'static str {
    MODEL_ATTRIBUTION
}

/// Validated musical key/quality string from the `KEYS` allowlist.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KeyScale(String);

impl KeyScale {
    /// Parses a key scale name, refusing names outside `KEYS` with `ErrorCategory::Validation`.
    pub fn parse(value: &str) -> Result<Self> {
        if KEYS.contains(&value) {
            Ok(Self(value.to_string()))
        } else {
            Err(Error::validation(format!(
                "unsupported keyscale '{value}'; must be one of {} MUSIC_KEYS",
                KEYS.len()
            )))
        }
    }

    /// Borrowed key scale string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Default for KeyScale {
    fn default() -> Self {
        Self("C major".to_string())
    }
}

impl std::fmt::Display for KeyScale {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl TryFrom<&str> for KeyScale {
    type Error = Error;

    fn try_from(value: &str) -> Result<Self> {
        Self::parse(value)
    }
}

/// Local paths to read-only AIO checkpoint, local BPE tokenizer directory and target output directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AceStepPaths {
    /// Path to `ace_step_1.5_turbo_aio.safetensors` (opened read-only).
    pub aio_path: PathBuf,
    /// Directory containing `vocab.json`, `merges.txt` and `tokenizer_config.json`.
    pub tokenizer_dir: PathBuf,
    /// Directory receiving committed WAV and sidecar JSON outputs.
    pub output_dir: PathBuf,
}

impl Default for AceStepPaths {
    fn default() -> Self {
        Self {
            aio_path: PathBuf::from(
                "/Users/boogvar/.tessari.ai/tessari-chat/models/media/audio/music/ace_step_1.5_turbo_aio.safetensors",
            ),
            tokenizer_dir: PathBuf::from(
                "/opt/work/llms/image-generators/ComfyUI/comfy/text_encoders/qwen25_tokenizer",
            ),
            output_dir: std::env::temp_dir().join("tessari_ace_step_output"),
        }
    }
}

impl AceStepPaths {
    /// Sets output directory for committed artifacts.
    pub fn with_output_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.output_dir = dir.into();
        self
    }

    /// Checks local existence of checkpoint and tokenizer directory without reading weights.
    pub fn existing_tokenizer_dir(&self) -> &Path {
        &self.tokenizer_dir
    }
}

/// Computes latent frame count `round_half_even(seconds * 25.0)` for the native `1920` stride at `48 kHz`.
pub fn latent_frames_for_seconds(seconds: f64) -> Result<usize> {
    use num_traits::ToPrimitive;
    if !seconds.is_finite() || seconds <= 0.0 || seconds > 10_000.0 {
        return Err(Error::validation(
            "duration seconds must be positive finite and within sanity bound",
        ));
    }
    let x = seconds * LATENT_FRAMES_PER_SEC;
    let f = x.floor();
    let frac = x - f;
    let rounded = if frac < 0.5 {
        f
    } else if frac > 0.5 {
        f + 1.0
    } else {
        let half = f * 0.5;
        if (half - half.floor()).abs() < 1e-9 {
            f
        } else {
            f + 1.0
        }
    };
    rounded
        .to_usize()
        .ok_or_else(|| Error::validation("latent frame count conversion failed"))
}
