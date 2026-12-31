//! SFX phase orchestration seam (condition -> sample -> decode -> postprocess/write).

use crate::cancel::CancelToken;
use crate::error::Result;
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

pub fn run_sfx_phases(
    _hooks: &mut dyn SfxPhaseHooks,
    _req: &SfxRequest,
    _cfg: &StableAudioConfig,
    _cancel: &CancelToken,
) -> Result<SfxPhaseState> {
    Ok(SfxPhaseState::default())
}
