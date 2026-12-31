//! Lazy ModelInstance and job-request mapper for SFX family.

use std::path::PathBuf;

use crate::cancel::CancelToken;
use crate::contract::{FamilyId, JobRequest, RunOutcome, RuntimeCapabilities, TaskKind};
use crate::error::Result;
use crate::progress::ProgressSink;
use crate::registry::ModelInstance;

use super::request::SfxRequest;

pub struct SfxInstance {
    pub(crate) id: FamilyId,
    pub(crate) caps: RuntimeCapabilities,
    pub(crate) paths: Vec<PathBuf>,
    pub(crate) device: candle_core::Device,
    pub(crate) resident: u64,
    pub(crate) loaded: bool,
}

impl SfxInstance {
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
        }
    }

    pub fn engine_not_loaded(&self) -> bool {
        !self.loaded
    }
}

pub fn sfx_request_from_job(_job: &JobRequest) -> Result<SfxRequest> {
    Ok(SfxRequest::default())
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

    fn validate_runtime_request(&self, _request: &JobRequest) -> Result<()> {
        let _ = TaskKind::SoundEffect;
        Ok(())
    }

    fn run(
        &mut self,
        _request: &JobRequest,
        _cancel: &CancelToken,
        _progress: &mut dyn ProgressSink,
    ) -> Result<RunOutcome> {
        let _ = (&self.device, &self.paths);
        Ok(RunOutcome::Completed {
            artifacts: Vec::new(),
        })
    }
}
