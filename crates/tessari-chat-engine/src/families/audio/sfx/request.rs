//! SFX synthesis request types with always-explicit duration_sec.

use crate::contract::SfxParams;
use crate::job::SeedSpec;

#[derive(Clone, Debug, PartialEq)]
/// Typed SFX synthesis request with mandatory explicit `duration_sec`.
pub struct SfxRequest {
    /// Text prompt describing the content to synthesize.
    pub prompt: String,
    /// Optional negative prompt describing features to avoid.
    pub negative_prompt: Option<String>,
    /// Duration in seconds for this record or request (always explicit).
    pub duration_sec: f64,
    /// Number of denoising solver steps.
    pub steps: u32,
    /// Guidance scale applied to velocity predictions.
    pub guidance_scale: f32,
    /// Adaptive projected guidance strength factor.
    pub apg_scale: f32,
    /// Seed policy used to draw initial noise deterministically.
    pub seed: SeedSpec,
    /// Solver mode selector (`"pingpong"` or `"euler"`).
    pub sampler_mode: String,
    /// Extra temporal padding in seconds before rounding latent length.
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
    /// Builds a request from contract params, forwarding `duration_sec` verbatim.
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

    /// Builds a request for `prompt` with explicit default duration `5.0` seconds.
    pub fn default_for_prompt(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            ..Default::default()
        }
    }

    /// Returns requested duration clamped to the model maximum seconds.
    pub fn effective_duration_sec(&self, max_seconds: f64) -> f64 {
        self.duration_sec.min(max_seconds)
    }
}
