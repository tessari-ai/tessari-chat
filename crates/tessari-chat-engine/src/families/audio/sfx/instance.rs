//! Lazy ModelInstance and job-request mapper for SFX family.

use std::path::PathBuf;

use num_traits::ToPrimitive;

use crate::cancel::CancelToken;
use crate::contract::{
    Artifact, ArtifactKind, FamilyId, JobPayload, JobRequest, MediaMeta, RunOutcome,
    RuntimeCapabilities, TaskKind,
};
use crate::error::{Error, Result};
use crate::job::SeedSpec;
use crate::progress::ProgressSink;
use crate::registry::ModelInstance;

use super::engine::SfxEngine;
use super::request::SfxRequest;

/// Lazy `ModelInstance` handle for SFX jobs with fast preflight refusal and cached engine.
pub struct SfxInstance {
    pub(crate) id: FamilyId,
    pub(crate) caps: RuntimeCapabilities,
    pub(crate) paths: Vec<PathBuf>,
    pub(crate) device: candle_core::Device,
    pub(crate) resident: u64,
    pub(crate) loaded: bool,
    pub(crate) engine: Option<SfxEngine>,
    pub(crate) output_dir: PathBuf,
}

impl SfxInstance {
    /// Constructs an unloaded lazy instance handle that touches weights only after preflight validation succeeds.
    pub fn new_lazy(
        id: FamilyId,
        caps: RuntimeCapabilities,
        paths: Vec<PathBuf>,
        device: candle_core::Device,
    ) -> Self {
        Self {
            id,
            caps,
            paths,
            device,
            resident: 0,
            loaded: false,
            engine: None,
            output_dir: std::env::temp_dir().join("tessari-sfx-instance"),
        }
    }

    /// Sets the directory into which generated WAV and sidecar files are committed.
    pub fn set_output_dir(&mut self, dir: PathBuf) {
        self.output_dir = dir.clone();
        if let Some(eng) = self.engine.as_mut() {
            eng.set_output_dir(dir);
        }
    }

    /// Returns true while no model weights have been loaded into memory.
    pub fn engine_not_loaded(&self) -> bool {
        self.engine.is_none() && !self.loaded
    }
}

/// Maps and validates a `JobRequest` with an `Sfx` payload into a typed `SfxRequest`.
pub fn sfx_request_from_job(job: &JobRequest) -> Result<SfxRequest> {
    match &job.payload {
        JobPayload::Sfx(params) => {
            params.validate()?;
            Ok(SfxRequest::from_params(params))
        }
        _ => Err(Error::validation("SFX job requires an Sfx payload")),
    }
}

impl ModelInstance for SfxInstance {
    fn family_id(&self) -> &FamilyId {
        &self.id
    }

    fn capabilities(&self) -> &RuntimeCapabilities {
        &self.caps
    }

    fn resident_bytes(&self) -> u64 {
        self.resident
    }

    fn validate_runtime_request(&self, request: &JobRequest) -> Result<()> {
        if request.family_id != self.id {
            return Err(Error::validation(
                "job family_id does not match SFX instance",
            ));
        }
        if request.task != TaskKind::SoundEffect
            || !self.caps.available_tasks.contains(&request.task)
        {
            return Err(Error::Unsupported {
                feature: format!("task {} not supported by SFX instance", request.task.code()),
            });
        }
        let _ = sfx_request_from_job(request)?;
        Ok(())
    }

    fn run(
        &mut self,
        request: &JobRequest,
        cancel: &CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> Result<RunOutcome> {
        self.validate_runtime_request(request)?;
        cancel.check()?;
        let mut req = sfx_request_from_job(request)?;
        let seed = req.seed.resolve_batch_seed()?;
        req.seed = SeedSpec::Fixed(seed);
        let gguf_path = self
            .paths
            .first()
            .cloned()
            .ok_or_else(|| Error::WeightsNotFound {
                name: "SFX model GGUF slot".to_string(),
            })?;
        if self.engine.is_none() {
            let mut eng = SfxEngine::new(gguf_path, Some(self.device.clone()))?;
            eng.set_output_dir(self.output_dir.clone());
            self.engine = Some(eng);
        }
        let eng = self
            .engine
            .as_mut()
            .ok_or_else(|| Error::validation("SFX engine missing after lazy init"))?;
        let art = eng.generate(&req, cancel, progress)?;
        self.loaded = true;
        self.resident = eng.resident_bytes();
        let duration_ms = (art.duration_sec * 1000.0).round().to_u64().unwrap_or(0);
        let samples = (art.duration_sec * f64::from(art.sample_rate))
            .round()
            .to_u64()
            .unwrap_or(0);
        Ok(RunOutcome::Completed {
            artifacts: vec![Artifact {
                id: uuid::Uuid::new_v4().simple().to_string(),
                kind: ArtifactKind::Audio,
                path: art.path,
                thumb_path: None,
                recipe_path: art.sidecar_path,
                batch_seed: seed,
                item_seed: seed,
                duration_ms,
                sha256: art.sha256,
                meta: MediaMeta::Audio {
                    sample_rate: art.sample_rate,
                    channels: art.channels,
                    samples,
                },
            }],
        })
    }
}
