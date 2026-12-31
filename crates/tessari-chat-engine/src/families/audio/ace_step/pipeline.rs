//! Music backend trait, lazy phase-ordered synthesis engine and pure phase orchestration seam.

use std::path::{Path, PathBuf};

use candle_core::Device;

use crate::cancel::CancelToken;
use crate::error::Result;
use crate::progress::ProgressSink;

use super::config::AceStepPaths;
use super::request::MusicRequest;
pub use crate::families::audio::chatterbox::sidecar::AudioArtifact;

/// Trait for music generation backends producing a committed WAV plus sidecar artifact.
pub trait MusicBackend {
    /// Generates music honoring cancellation and streaming progress events.
    fn generate(
        &mut self,
        req: &MusicRequest,
        cancel: &CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> Result<AudioArtifact>;
}

/// Labeled phases of the sequential music memory pipeline (exact drop order enforced).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PhaseStep {
    /// Condition text encode phase.
    Condition,
    /// Planner audio code phase.
    Planner,
    /// Drop text/planner language models before DiT phase.
    DropPlanner,
    /// Load DiT weights phase.
    DitLoad,
    /// Run DiT denoising phase.
    DitSample,
    /// Drop DiT weights before VAE decode phase.
    DropDit,
    /// Load VAE decoder weights phase.
    VaeLoad,
    /// Decode VAE waveform phase.
    VaeDecode,
    /// Commit staged WAV and sidecar phase.
    Commit,
}

type PhaseFn<'a> = Box<dyn FnMut(&CancelToken, &mut dyn ProgressSink) -> Result<()> + 'a>;

/// Ordered phase callbacks executed by `run_music_phases` with cancellation checks between phases.
pub(crate) struct MusicPhaseHooks<'a> {
    pub(crate) entries: Vec<(PhaseStep, PhaseFn<'a>)>,
}

/// Executes phase callbacks in given order checking cancellation before and after each phase.
pub(crate) fn run_music_phases(
    hooks: &mut MusicPhaseHooks<'_>,
    cancel: &CancelToken,
    progress: &mut dyn ProgressSink,
) -> Result<()> {
    cancel.check()?;
    for (label, hook) in hooks.entries.iter_mut() {
        let _ = label;
        cancel.check()?;
        hook(cancel, progress)?;
        cancel.check()?;
    }
    Ok(())
}

/// Native pure-Rust ACE-Step 1.5 Turbo music engine loading components lazily in memory-bounded phases.
#[derive(Debug)]
pub struct AceStepMusicEngine {
    pub(crate) paths: AceStepPaths,
    pub(crate) device: Device,
}

impl AceStepMusicEngine {
    /// Opens default Metal compute device and stores local paths without loading checkpoint weights.
    pub fn new(paths: AceStepPaths) -> Result<Self> {
        let device = crate::metal_device(0)?;
        Ok(Self { paths, device })
    }

    /// Constructs engine with explicit candle compute device (useful for tests and caller device sharing).
    pub fn with_device(paths: AceStepPaths, device: Device) -> Self {
        Self { paths, device }
    }

    /// Overrides output directory receiving committed WAV and sidecar JSON.
    pub fn set_output_dir(&mut self, dir: impl Into<PathBuf>) {
        self.paths.output_dir = dir.into();
    }

    /// Current output directory reference.
    pub fn output_dir(&self) -> &Path {
        &self.paths.output_dir
    }

    /// Compute device reference.
    pub fn device(&self) -> &Device {
        &self.device
    }
}

impl MusicBackend for AceStepMusicEngine {
    fn generate(
        &mut self,
        req: &MusicRequest,
        cancel: &CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> Result<AudioArtifact> {
        req.validate()?;
        cancel.check()?;
        super::synth::generate_music(self, req, cancel, progress)
    }
}
