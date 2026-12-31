//! SFX synthesis request types with always-explicit duration_sec.

use crate::contract::SfxParams;
use crate::job::SeedSpec;

#[derive(Clone, Debug, PartialEq)]
pub struct SfxRequest {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub duration_sec: f64,
    pub steps: u32,
    pub guidance_scale: f32,
    pub apg_scale: f32,
    pub seed: SeedSpec,
    pub sampler_mode: String,
    pub duration_padding_seconds: f64,
}

impl Default for SfxRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            negative_prompt: None,
            duration_sec: 5.0,
            steps: 8,
            guidance_scale: 1.0,
            apg_scale: 1.0,
            seed: SeedSpec::Random,
            sampler_mode: "pingpong".to_string(),
            duration_padding_seconds: 6.0,
        }
    }
}

impl SfxRequest {
    pub fn from_params(params: &SfxParams) -> Self {
        Self {
            prompt: params.prompt.clone(),
            negative_prompt: params.negative_prompt.clone(),
            duration_sec: params.duration_sec,
            steps: params.steps,
            seed: params.seed,
            ..Default::default()
        }
    }

    pub fn default_for_prompt(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            ..Default::default()
        }
    }

    pub fn effective_duration_sec(&self, max_seconds: f64) -> f64 {
        self.duration_sec.min(max_seconds)
    }
}
