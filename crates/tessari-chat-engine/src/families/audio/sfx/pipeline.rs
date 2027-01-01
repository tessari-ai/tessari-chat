//! SFX phase orchestration seam (condition -> sample -> decode -> postprocess/write).

use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::families::audio::chatterbox::AudioArtifact;

use super::config::StableAudioConfig;
use super::request::SfxRequest;
use super::sidecar::SfxSidecarRecord;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SfxPhaseState {
    pub duration_sec: f64,
    pub sample_rate: u32,
    pub seed: u64,
    pub audio_samples: Vec<f32>,
    pub artifact: Option<AudioArtifact>,
    pub sidecar: Option<SfxSidecarRecord>,
    pub completed: Vec<String>,
}

pub trait SfxPhaseHooks {
    fn condition(
        &mut self,
        req: &SfxRequest,
        cfg: &StableAudioConfig,
        state: &mut SfxPhaseState,
    ) -> Result<()>;
    fn sample(
        &mut self,
        req: &SfxRequest,
        cfg: &StableAudioConfig,
        state: &mut SfxPhaseState,
    ) -> Result<()>;
    fn decode(
        &mut self,
        req: &SfxRequest,
        cfg: &StableAudioConfig,
        state: &mut SfxPhaseState,
    ) -> Result<()>;
    fn write(
        &mut self,
        req: &SfxRequest,
        cfg: &StableAudioConfig,
        state: &mut SfxPhaseState,
    ) -> Result<()>;
}

/// Runs condition -> sample -> decode -> write with cancellation checks before and after every phase.
///
/// Cancellation before `write` never touches the filesystem, so cancelled runs leave zero output files.
pub fn run_sfx_phases(
    hooks: &mut dyn SfxPhaseHooks,
    req: &SfxRequest,
    cfg: &StableAudioConfig,
    cancel: &CancelToken,
) -> Result<SfxPhaseState> {
    if !req.duration_sec.is_finite() || req.duration_sec <= 0.0 {
        return Err(Error::validation(
            "SFX duration_sec must be finite and positive",
        ));
    }
    let seed = req.seed.resolve_batch_seed()?;
    let mut state = SfxPhaseState {
        duration_sec: req.duration_sec,
        sample_rate: cfg.sample_rate,
        seed,
        ..Default::default()
    };

    cancel.check()?;
    hooks.condition(req, cfg, &mut state)?;
    state.completed.push("condition".to_string());

    cancel.check()?;
    hooks.sample(req, cfg, &mut state)?;
    state.completed.push("sample".to_string());

    cancel.check()?;
    hooks.decode(req, cfg, &mut state)?;
    state.completed.push("decode".to_string());

    cancel.check()?;
    hooks.write(req, cfg, &mut state)?;
    cancel.check()?;
    state.completed.push("write".to_string());
    Ok(state)
}
