//! SFX phase orchestration seam (condition -> sample -> decode -> postprocess/write).

use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::families::audio::chatterbox::AudioArtifact;

use super::config::StableAudioConfig;
use super::request::SfxRequest;
use super::sidecar::SfxSidecarRecord;

#[derive(Clone, Debug, Default, PartialEq)]
/// Mutable state carried through ordered SFX generation phases.
pub struct SfxPhaseState {
    /// Duration in seconds for this record or request (always explicit).
    pub duration_sec: f64,
    /// Audio sample rate in hertz.
    pub sample_rate: u32,
    /// Seed policy used to draw initial noise deterministically.
    pub seed: u64,
    /// Decoded interleaved floating-point waveform samples.
    pub audio_samples: Vec<f32>,
    /// Committed WAV artifact metadata once written.
    pub artifact: Option<AudioArtifact>,
    /// Committed typed sidecar record once written.
    pub sidecar: Option<SfxSidecarRecord>,
    /// Ordered list of completed phase names.
    pub completed: Vec<String>,
}

/// Public interface type definition.
pub trait SfxPhaseHooks {
    /// Runs prompt/seconds conditioning and releases encoder weights before diffusion sampling.
    fn condition(
        &mut self,
        req: &SfxRequest,
        cfg: &StableAudioConfig,
        state: &mut SfxPhaseState,
    ) -> Result<()>;
    /// Runs latent diffusion sampling for the explicit request duration and releases DiT weights before decode.
    fn sample(
        &mut self,
        req: &SfxRequest,
        cfg: &StableAudioConfig,
        state: &mut SfxPhaseState,
    ) -> Result<()>;
    /// Decodes latents into waveform samples and releases decoder weights before file write.
    fn decode(
        &mut self,
        req: &SfxRequest,
        cfg: &StableAudioConfig,
        state: &mut SfxPhaseState,
    ) -> Result<()>;
    /// Writes validated waveform and sidecar files to disk via staged temp files and rename commit.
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
