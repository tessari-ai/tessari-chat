//! Music generation request value object, defaults, range validation and declarative UI controls.

use crate::contract::control::{ControlGroup, ControlSpec, ControlType, EnumOption};
use crate::error::{Error, Result};
use crate::job::SeedSpec;

use super::config::{KeyScale, KEYS, LANGUAGES, TIMESIGNATURES};

/// Input parameters for native music synthesis (node schema ranges plus Turbo planner defaults).
#[derive(Clone, Debug, PartialEq)]
pub struct MusicRequest {
    /// Genre/instrument/mood caption tags.
    pub tags: String,
    /// Lyrics text optionally containing `[verse]`/`[chorus]` markers.
    pub lyrics: String,
    /// Lyric language code from `LANGUAGES` (e.g. `"en"`, `"ru"`).
    pub language: String,
    /// Tempo in BPM when provided (`10..=300`); `None` omits BPM from CoT and emits `N/A` in caption metas.
    pub bpm: Option<u32>,
    /// Optional musical key/scale from `KEYS`; `None` omits key from CoT and emits `N/A` in cap.
    pub keyscale: Option<KeyScale>,
    /// Time signature string (`"2"`, `"3"`, `"4"` or `"6"`), default `"4"`.
    pub timesignature: String,
    /// Requested duration in seconds (`1.0..=240.0` finite, default `15.0`).
    pub duration_sec: f64,
    /// Outer denoising steps (`1..=200`, default `8`).
    pub steps: u32,
    /// Seed choice (fixed or random) for planner codes and initial latent noise.
    pub seed: SeedSpec,
    /// Whether the 5 Hz audio-code planner runs (default `true`).
    pub generate_audio_codes: bool,
    /// Internal planner classifier-free guidance scale (default `1.5`).
    pub cfg_scale: f64,
    /// Planner sampling temperature (default `0.85`).
    pub temperature: f64,
    /// Planner nucleus probability `top_p` (default `0.9`).
    pub top_p: f64,
    /// Planner top-k cutoff (`0` disables, default `50`).
    pub top_k: usize,
    /// Planner min-p relative probability cutoff (default `0.0`).
    pub min_p: f64,
    /// Outer KSampler CFG scale on velocity outputs (default `1.0` uses positive branch only).
    pub cfg: f64,
}

impl Default for MusicRequest {
    fn default() -> Self {
        Self {
            tags: String::new(),
            lyrics: String::new(),
            language: "en".to_string(),
            bpm: Some(120),
            keyscale: Some(KeyScale::default()),
            timesignature: "4".to_string(),
            duration_sec: 15.0,
            steps: 8,
            seed: SeedSpec::Fixed(0),
            generate_audio_codes: true,
            cfg_scale: 1.5,
            temperature: 0.85,
            top_p: 0.9,
            top_k: 50,
            min_p: 0.0,
            cfg: 1.0,
        }
    }
}

impl MusicRequest {
    /// Validates all ranges and allowlists before any checkpoint read or tensor allocation.
    pub fn validate(&self) -> Result<()> {
        if self.tags.chars().count() > 4000 || self.lyrics.chars().count() > 8000 {
            return Err(Error::validation(
                "tags or lyrics exceed maximum character length",
            ));
        }
        if !LANGUAGES.contains(&self.language.as_str()) {
            return Err(Error::validation(format!(
                "unsupported language '{}'",
                self.language
            )));
        }
        if !TIMESIGNATURES.contains(&self.timesignature.as_str()) {
            return Err(Error::validation(format!(
                "unsupported timesignature '{}'",
                self.timesignature
            )));
        }
        if let Some(bpm) = self.bpm {
            if !(10..=300).contains(&bpm) {
                return Err(Error::validation("bpm must be within 10..=300"));
            }
        }
        if let Some(ks) = &self.keyscale {
            if !KEYS.contains(&ks.as_str()) {
                return Err(Error::validation("keyscale must belong to MUSIC_KEYS"));
            }
        }
        if !self.duration_sec.is_finite() || !(1.0..=240.0).contains(&self.duration_sec) {
            return Err(Error::validation(
                "duration_sec must be finite within 1.0..=240.0",
            ));
        }
        if !(1..=200).contains(&self.steps) {
            return Err(Error::validation("steps must be within 1..=200"));
        }
        if !self.cfg_scale.is_finite() || !(0.0..=100.0).contains(&self.cfg_scale) {
            return Err(Error::validation(
                "planner cfg_scale must be finite within 0..=100",
            ));
        }
        if !self.temperature.is_finite() || !(0.0..=2.0).contains(&self.temperature) {
            return Err(Error::validation("temperature must be finite within 0..=2"));
        }
        if !self.top_p.is_finite() || !(0.0..=2000.0).contains(&self.top_p) || self.top_p < 0.0 {
            return Err(Error::validation("top_p must be finite and non-negative"));
        }
        if self.top_k > 64_001 {
            return Err(Error::validation("top_k exceeds candidate vocabulary size"));
        }
        if !self.min_p.is_finite() || !(0.0..=1.0).contains(&self.min_p) {
            return Err(Error::validation("min_p must be finite within 0..=1"));
        }
        if !self.cfg.is_finite() || !(0.0..=100.0).contains(&self.cfg) {
            return Err(Error::validation("outer cfg must be finite within 0..=100"));
        }
        Ok(())
    }
}

fn enum_opts(values: &[&str]) -> Vec<EnumOption> {
    values
        .iter()
        .map(|v| EnumOption {
            value: (*v).to_string(),
            label: (*v).to_string(),
        })
        .collect()
}

/// Declarative UI descriptors for the exact nine music controls.
pub fn ace_step_control_specs() -> Vec<ControlSpec> {
    let grp = ControlGroup::Music;
    vec![
        ControlSpec {
            key: "tags".to_string(),
            label: "Music tags".to_string(),
            group: grp,
            control: ControlType::Text {
                default: String::new(),
                max_len: 4000,
                multiline: true,
            },
        },
        ControlSpec {
            key: "lyrics".to_string(),
            label: "Lyrics".to_string(),
            group: grp,
            control: ControlType::Text {
                default: String::new(),
                max_len: 8000,
                multiline: true,
            },
        },
        ControlSpec {
            key: "language".to_string(),
            label: "Lyric language".to_string(),
            group: grp,
            control: ControlType::Choice {
                default: "en".to_string(),
                options: enum_opts(&LANGUAGES),
            },
        },
        ControlSpec {
            key: "bpm".to_string(),
            label: "BPM".to_string(),
            group: grp,
            control: ControlType::IntRange {
                default: 120,
                min: 10,
                max: 300,
                step: 1,
            },
        },
        ControlSpec {
            key: "keyscale".to_string(),
            label: "Key / scale".to_string(),
            group: grp,
            control: ControlType::Choice {
                default: "C major".to_string(),
                options: enum_opts(&KEYS),
            },
        },
        ControlSpec {
            key: "timesignature".to_string(),
            label: "Time signature".to_string(),
            group: grp,
            control: ControlType::Choice {
                default: "4".to_string(),
                options: enum_opts(&TIMESIGNATURES),
            },
        },
        ControlSpec {
            key: "duration_sec".to_string(),
            label: "Duration (seconds)".to_string(),
            group: grp,
            control: ControlType::FloatRange {
                default: 15.0,
                min: 1.0,
                max: 240.0,
                step: 0.5,
            },
        },
        ControlSpec {
            key: "steps".to_string(),
            label: "Denoising steps".to_string(),
            group: grp,
            control: ControlType::IntRange {
                default: 8,
                min: 1,
                max: 200,
                step: 1,
            },
        },
        ControlSpec {
            key: "seed".to_string(),
            label: "Seed".to_string(),
            group: grp,
            control: ControlType::IntRange {
                default: 0,
                min: 0,
                max: 2_147_483_647,
                step: 1,
            },
        },
    ]
}
