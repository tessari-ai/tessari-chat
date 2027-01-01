//! Object-safe contracts implemented by every model family plugin and loaded instance.

use candle_core::Device;

use crate::cancel::CancelToken;
use crate::compute::PrecisionPolicy;
use crate::contract::{
    JobPayload, JobRequest, ModelDescriptor, ModelFileSpec, RunOutcome, RuntimeCapabilities,
};
use crate::error::{Error, Result};
use crate::memory::MemoryBudget;
use crate::progress::ProgressSink;

use super::super::contract::FamilyId;

/// Context passed to a family plugin when instantiating weights from local files.
#[derive(Clone, Debug)]
pub struct LoadContext {
    pub device: Device,
    pub precision: PrecisionPolicy,
    pub budget: Option<MemoryBudget>,
}

/// Factory for a model family; registered once and shared across load requests.
pub trait FamilyPlugin: Send + Sync {
    /// Declarative model metadata, slots, controls and supported tasks.
    fn descriptor(&self) -> &ModelDescriptor;

    /// Instantiate a loaded model from validated local weight files on `ctx.device`.
    fn load(&self, files: &[ModelFileSpec], ctx: &LoadContext) -> Result<Box<dyn ModelInstance>>;
}

/// Loaded model instance owned and driven by one worker thread.
///
/// Implementors must release weight buffers in `Drop` (RAII) so dropping an instance
/// deterministically frees model memory without external process teardown.
pub trait ModelInstance: Send {
    fn family_id(&self) -> &FamilyId;

    /// Runtime capabilities of this loaded instance (can differ from preview catalog if optional slots absent).
    fn capabilities(&self) -> &RuntimeCapabilities;

    /// Estimated resident memory bytes held by this instance right now.
    fn resident_bytes(&self) -> u64;

    /// Execute one job (or multi-item run inside payload) honoring cancellation and progress reporting.
    fn run(
        &mut self,
        request: &JobRequest,
        cancel: &CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> Result<RunOutcome>;

    /// Pre-flight validation against loaded runtime capabilities (no weights touched on failure).
    fn validate_runtime_request(&self, request: &JobRequest) -> Result<()> {
        if &request.family_id != self.family_id() {
            return Err(Error::validation(
                "job family_id does not match loaded model family",
            ));
        }
        if !self.capabilities().available_tasks.contains(&request.task) {
            return Err(Error::Unsupported {
                feature: format!(
                    "task {} is unavailable on this loaded instance",
                    request.task.code()
                ),
            });
        }
        if request.payload.modality() != request.task.modality() {
            return Err(Error::validation(
                "payload modality does not match requested task modality",
            ));
        }
        request.payload.validate()?;
        Ok(())
    }
}

/// Helper for family implementations to validate request payload vs family descriptor before weight load.
pub fn validate_payload_shape(
    task_modality: super::super::contract::Modality,
    payload: &JobPayload,
) -> Result<()> {
    if payload.modality() != task_modality {
        return Err(Error::validation(
            "payload modality mismatches task modality",
        ));
    }
    payload.validate()
}
