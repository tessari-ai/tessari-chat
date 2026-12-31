//! Lazy ModelInstance and job-request mapper for Qwen3-TTS family.

use std::path::PathBuf;

use candle_core::Device;

use crate::cancel::CancelToken;
use crate::contract::{FamilyId, JobRequest, RunOutcome, RuntimeCapabilities};
use crate::error::Result;
use crate::progress::ProgressSink;
use crate::registry::ModelInstance;

use super::config::TtsModelType;
use super::request::Qwen3TtsRequest;

pub struct Qwen3Instance {
    pub(crate) id: FamilyId,
    pub(crate) caps: RuntimeCapabilities,
    pub(crate) gguf_path: PathBuf,
    pub(crate) variant: TtsModelType,
    pub(crate) device: Device,
}

impl Qwen3Instance {
    pub fn new_lazy(
        id: FamilyId,
        caps: RuntimeCapabilities,
        gguf_path: PathBuf,
        variant: TtsModelType,
        device: Device,
    ) -> Self {
        Self {
            id,
            caps,
            gguf_path,
            variant,
            device,
        }
    }

    pub fn engine_not_loaded(&self) -> bool {
        let _ = (&self.gguf_path, self.variant, &self.device);
        true
    }
}

pub fn qwen3_request_from_job(_job: &JobRequest) -> Result<Qwen3TtsRequest> {
    Ok(Qwen3TtsRequest::default())
}

impl ModelInstance for Qwen3Instance {
    fn family_id(&self) -> &FamilyId {
        &self.id
    }

    fn capabilities(&self) -> &RuntimeCapabilities {
        &self.caps
    }

    fn resident_bytes(&self) -> u64 {
        0
    }

    fn validate_runtime_request(&self, _request: &JobRequest) -> Result<()> {
        Ok(())
    }

    fn run(
        &mut self,
        _request: &JobRequest,
        _cancel: &CancelToken,
        _progress: &mut dyn ProgressSink,
    ) -> Result<RunOutcome> {
        Ok(RunOutcome::Completed {
            artifacts: Vec::new(),
        })
    }
}
