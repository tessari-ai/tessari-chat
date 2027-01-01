//! Typed control commands, events and load request spec for the media worker actor.

use tokio::sync::oneshot;

use tessari_chat_engine::contract::{FamilyId, Modality, ModelFileSpec};
use tessari_chat_engine::job::JobId;
use tessari_chat_engine::session::{JobSnapshot, JobStatus};

use crate::Result;

use super::state::HostSnapshot;

#[derive(Clone, Debug)]
pub struct LoadRequestSpec {
    pub label: String,
    pub family_id: FamilyId,
    pub model_id: String,
    pub modality: Modality,
    pub estimated_bytes: u64,
    pub files: Vec<ModelFileSpec>,
}

pub enum ControlCommand {
    CancelJob {
        job_id: JobId,
    },
    SetKeepLoaded {
        keep: bool,
        reply: oneshot::Sender<Result<()>>,
    },
    LoadModel {
        spec: LoadRequestSpec,
        reply: oneshot::Sender<Result<String>>,
    },
    UnloadNow {
        reply: oneshot::Sender<Result<bool>>,
    },
    GetSnapshot {
        reply: oneshot::Sender<HostSnapshot>,
    },
    GetJob {
        job_id: JobId,
        reply: oneshot::Sender<Option<JobSnapshot>>,
    },
    ListRecentJobs {
        limit: usize,
        reply: oneshot::Sender<Vec<JobSnapshot>>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaEvent {
    pub job_id: String,
    pub status: JobStatus,
}
