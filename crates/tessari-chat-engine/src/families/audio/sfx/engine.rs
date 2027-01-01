//! SfxEngine orchestrating native SFX generation via run_sfx_phases and implementing SfxBackend.

use std::path::PathBuf;

use candle_core::Device;

use crate::cancel::CancelToken;
use crate::contract::ModelDescriptor;
use crate::error::{Error, Result};
use crate::families::audio::chatterbox::AudioArtifact;
use crate::progress::{ProgressSink, ProgressSnapshot, Stage};
use crate::weights::gguf::PackedGguf;

use super::config::{StableAudioConfig, T5GemmaConfig};
use super::descriptor::sfx_descriptor;
use super::pipeline::run_sfx_phases;
use super::request::SfxRequest;
use super::runner::SfxPhaseRunner;

/// Backend trait for sound-effect synthesis from typed requests.
pub trait SfxBackend {
    /// Runs native synthesis for a validated request with cancellation and progress reporting, returning the written WAV artifact.
    fn generate(
        &mut self,
        req: &SfxRequest,
        cancel: &CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> Result<AudioArtifact>;
}

/// Lazy native SFX synthesis engine executing phase-separated GGUF inference.
pub struct SfxEngine {
    model_gguf: PathBuf,
    output_dir: PathBuf,
    device: Device,
    last_resident_bytes: u64,
}

impl SfxEngine {
    /// Construct a lazy engine handle; GGUF headers/tensors are read only on `generate`.
    pub fn new(model_gguf: PathBuf, device: Option<Device>) -> Result<Self> {
        if model_gguf.as_os_str().is_empty() {
            return Err(Error::validation("SFX model_gguf path must not be empty"));
        }
        let dev = match device {
            Some(d) => d,
            None => crate::metal_device(0).unwrap_or(Device::Cpu),
        };
        Ok(Self {
            model_gguf,
            output_dir: std::env::temp_dir().join("tessari-sfx-engine"),
            device: dev,
            last_resident_bytes: 0,
        })
    }

    /// Returns the validated catalog `ModelDescriptor` for this engine family.
    pub fn model_descriptor() -> Result<ModelDescriptor> {
        sfx_descriptor()
    }

    /// Sets the directory into which generated WAV and sidecar files are committed.
    pub fn set_output_dir(&mut self, dir: PathBuf) {
        self.output_dir = dir;
    }

    /// Returns the last tracked resident weight footprint in bytes (0 before first load).
    pub fn resident_bytes(&self) -> u64 {
        self.last_resident_bytes
    }

    /// Returns the path to the GGUF weight file backing this engine.
    pub fn model_gguf(&self) -> &std::path::Path {
        &self.model_gguf
    }

    /// Runs native synthesis for a validated request with cancellation and progress reporting, returning the written WAV artifact.
    pub fn generate(
        &mut self,
        req: &SfxRequest,
        cancel: &CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> Result<AudioArtifact> {
        cancel.check()?;
        if req.prompt.trim().is_empty() {
            return Err(Error::validation("sfx prompt must not be empty"));
        }
        if !self.model_gguf.is_file() {
            return Err(Error::WeightsNotFound {
                name: self.model_gguf.display().to_string(),
            });
        }
        progress.report(ProgressSnapshot::indeterminate(
            Stage::LoadingTextEncoder,
            "loading SFX prompt encoder",
        ));
        let packed = PackedGguf::open(&self.model_gguf)?;
        let sa_cfg = StableAudioConfig::from_json_bytes(packed.sidecar("model_config.json")?)?;
        let t5_cfg = T5GemmaConfig::from_json_bytes(
            packed.sidecar("t5gemma-b-b-ul2/config.json").or_else(|_| {
                packed
                    .sidecars()
                    .iter()
                    .find(|(k, _)| k.starts_with("t5gemma") && k.ends_with("/config.json"))
                    .map(|(_, v)| v.as_slice())
                    .ok_or_else(|| Error::validation("T5Gemma config sidecar missing"))
            })?,
        )?;
        self.last_resident_bytes = std::fs::metadata(&self.model_gguf)
            .map(|m| m.len())
            .unwrap_or(0);

        let mut runner = SfxPhaseRunner::new(
            packed,
            sa_cfg.clone(),
            t5_cfg,
            self.device.clone(),
            self.output_dir.clone(),
            cancel.clone(),
        )?;
        progress.report(ProgressSnapshot::indeterminate(
            Stage::Sampling,
            "sampling sound effect latents",
        ));
        let state = run_sfx_phases(&mut runner, req, &sa_cfg, cancel)?;
        cancel.check()?;
        progress.report(ProgressSnapshot::indeterminate(
            Stage::Done,
            "sound effect generation complete",
        ));
        state
            .artifact
            .ok_or_else(|| Error::validation("SFX pipeline finished without artifact"))
    }
}

impl SfxBackend for SfxEngine {
    fn generate(
        &mut self,
        req: &SfxRequest,
        cancel: &CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> Result<AudioArtifact> {
        self.generate(req, cancel, progress)
    }
}
