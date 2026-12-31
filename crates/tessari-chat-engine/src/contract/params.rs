//! Typed per-modality generation parameters and pre-flight job requests.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::job::{JobId, SeedSpec};

use super::descriptor::ModelDescriptor;
use super::ids::{FamilyId, Modality, TaskKind};
use super::weights::{validate_files_for_slots, ModelFileSpec};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImageParams {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg: f64,
    pub seed: SeedSpec,
    pub variations: u32,
}

impl ImageParams {
    pub fn validate(&self) -> Result<()> {
        if self.prompt.trim().is_empty() {
            return Err(Error::validation("image prompt must not be empty"));
        }
        if self.width == 0
            || self.height == 0
            || !self.width.is_multiple_of(8)
            || !self.height.is_multiple_of(8)
        {
            return Err(Error::validation(
                "image width and height must be positive multiples of 8",
            ));
        }
        if self.steps == 0 {
            return Err(Error::validation("steps must be positive"));
        }
        if !self.cfg.is_finite() || self.cfg < 0.0 {
            return Err(Error::validation("cfg must be finite and non-negative"));
        }
        if self.variations == 0 || self.variations > 50 {
            return Err(Error::validation("variations must be in 1..=50"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VideoParams {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: u32,
    pub steps: u32,
    pub cfg: f64,
    pub seed: SeedSpec,
}

impl VideoParams {
    pub fn validate(&self) -> Result<()> {
        if self.prompt.trim().is_empty() {
            return Err(Error::validation("video prompt must not be empty"));
        }
        if self.width == 0
            || self.height == 0
            || !self.width.is_multiple_of(8)
            || !self.height.is_multiple_of(8)
        {
            return Err(Error::validation(
                "video width and height must be positive multiples of 8",
            ));
        }
        if self.frames == 0 {
            return Err(Error::validation("frames must be positive"));
        }
        if self.fps == 0 {
            return Err(Error::validation("fps must be positive"));
        }
        if self.steps == 0 {
            return Err(Error::validation("steps must be positive"));
        }
        if !self.cfg.is_finite() || self.cfg < 0.0 {
            return Err(Error::validation("cfg must be finite and non-negative"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpeechParams {
    pub text: String,
    pub language: String,
    pub voice: Option<String>,
    pub style_instruct: Option<String>,
    pub exaggeration: f64,
    pub cfg_weight: f64,
    pub temperature: f64,
    pub seed: SeedSpec,
}

impl SpeechParams {
    pub fn validate(&self) -> Result<()> {
        if self.text.trim().is_empty() {
            return Err(Error::validation("speech text must not be empty"));
        }
        if !self.exaggeration.is_finite() || self.exaggeration < 0.0 {
            return Err(Error::validation(
                "exaggeration must be finite and non-negative",
            ));
        }
        if !self.cfg_weight.is_finite() || self.cfg_weight < 0.0 {
            return Err(Error::validation(
                "cfg_weight must be finite and non-negative",
            ));
        }
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            return Err(Error::validation("temperature must be finite and positive"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MusicParams {
    pub tags: String,
    pub lyrics: String,
    pub language: String,
    pub duration_sec: f64,
    pub bpm: Option<u32>,
    pub keyscale: Option<String>,
    pub timesignature: Option<String>,
    pub steps: u32,
    pub seed: SeedSpec,
}

impl MusicParams {
    pub fn validate(&self) -> Result<()> {
        if self.tags.trim().is_empty() {
            return Err(Error::validation("music tags must not be empty"));
        }
        if !self.duration_sec.is_finite() || self.duration_sec < 1.0 || self.duration_sec > 600.0 {
            return Err(Error::validation(
                "duration_sec must be finite and in 1..=600",
            ));
        }
        if self.steps == 0 {
            return Err(Error::validation("steps must be positive"));
        }
        if self.bpm.is_some_and(|bpm| bpm == 0) {
            return Err(Error::validation("bpm must be positive when specified"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SfxParams {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub duration_sec: f64,
    pub steps: u32,
    pub seed: SeedSpec,
}

impl SfxParams {
    pub fn validate(&self) -> Result<()> {
        if self.prompt.trim().is_empty() {
            return Err(Error::validation("sfx prompt must not be empty"));
        }
        if !self.duration_sec.is_finite() || self.duration_sec <= 0.0 || self.duration_sec > 600.0 {
            return Err(Error::validation(
                "duration_sec must be finite and in (0, 600]",
            ));
        }
        if self.steps == 0 {
            return Err(Error::validation("steps must be positive"));
        }
        Ok(())
    }
}

/// Typed payload enum covering every modality parameter set (never untyped JSON).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "modality", rename_all = "snake_case")]
pub enum JobPayload {
    Image(ImageParams),
    Video(VideoParams),
    Speech(SpeechParams),
    Music(MusicParams),
    Sfx(SfxParams),
}

impl JobPayload {
    pub fn modality(&self) -> Modality {
        match self {
            Self::Image(_) => Modality::Image,
            Self::Video(_) => Modality::Video,
            Self::Speech(_) | Self::Music(_) | Self::Sfx(_) => Modality::Audio,
        }
    }

    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Image(p) => p.validate(),
            Self::Video(p) => p.validate(),
            Self::Speech(p) => p.validate(),
            Self::Music(p) => p.validate(),
            Self::Sfx(p) => p.validate(),
        }
    }
}

/// Pre-flight job request binding a model family, task, payload and weight files.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JobRequest {
    pub job_id: JobId,
    pub family_id: FamilyId,
    pub task: TaskKind,
    pub files: Vec<ModelFileSpec>,
    pub payload: JobPayload,
}

impl JobRequest {
    /// Validate request internal consistency against target model descriptor BEFORE loading weights.
    pub fn validate_against(&self, descriptor: &ModelDescriptor) -> Result<()> {
        if self.family_id != descriptor.family_id {
            return Err(Error::validation(
                "job family_id does not match descriptor family_id",
            ));
        }
        if !descriptor.tasks.contains(&self.task) {
            return Err(Error::Unsupported {
                feature: format!(
                    "task {} not offered by model {}",
                    self.task.code(),
                    descriptor.model_id
                ),
            });
        }
        if self.task.modality() != descriptor.modality
            || self.payload.modality() != self.task.modality()
        {
            return Err(Error::validation(
                "payload or task modality mismatches descriptor modality",
            ));
        }
        self.payload.validate()?;
        validate_files_for_slots(&descriptor.slots, &self.files)?;
        Ok(())
    }
}
