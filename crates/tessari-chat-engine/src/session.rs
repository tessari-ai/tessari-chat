//! Typed backend-neutral request payloads, job specification and status snapshots.

use serde::{Deserialize, Serialize};

use crate::contract::{FamilyId, JobPayload, JobRequest, ModelFileSpec, TaskKind};
use crate::error::{Error, Result};
use crate::job::JobId;
pub use crate::requests::{
    AudioMode, AudioRequest, PhotoMode, PhotoRequest, VideoMode, VideoRequest,
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelRef {
    pub family_id: FamilyId,
    pub model_id: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MediaJobSpec {
    Photo(PhotoRequest),
    Video(VideoRequest),
    Audio(AudioRequest),
}

impl MediaJobSpec {
    pub fn to_payload(&self) -> Result<JobPayload> {
        match self {
            Self::Photo(r) => r.to_payload(),
            Self::Video(r) => r.to_payload(),
            Self::Audio(r) => r.to_payload(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MediaJob {
    pub job_id: JobId,
    pub target_model: ModelRef,
    pub task: TaskKind,
    pub spec: MediaJobSpec,
    pub files: Vec<ModelFileSpec>,
    pub runs: u32,
}

impl MediaJob {
    pub fn to_job_request(&self) -> Result<JobRequest> {
        if self.runs == 0 {
            return Err(Error::validation("media job runs must be >= 1"));
        }
        let payload = self.spec.to_payload()?;
        if self.task.modality() != payload.modality() {
            return Err(Error::validation(
                "job task modality mismatches payload modality",
            ));
        }
        Ok(JobRequest {
            job_id: self.job_id.clone(),
            family_id: self.target_model.family_id.clone(),
            task: self.task,
            files: self.files.clone(),
            payload,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Queued,
    LoadingModel,
    Running {
        phase: String,
        step: u32,
        total_steps: u32,
    },
    Succeeded,
    Failed,
    Cancelled,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobSnapshot {
    pub job_id: String,
    pub status: JobStatus,
    pub completed_items: u32,
    pub total_items: u32,
    pub error_summary: Option<String>,
    pub report_error_banner: bool,
    pub partial_errors: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::job::SeedSpec;

    #[test]
    fn media_job_to_job_request_checks_task_and_modality_agree() -> Result<()> {
        let fx = MediaJob {
            job_id: JobId::parse("job-fx-1")?,
            target_model: ModelRef {
                family_id: FamilyId::new("stable-audio-sfx")?,
                model_id: "stable-audio-3-small-sfx".into(),
            },
            task: TaskKind::SoundEffect,
            spec: MediaJobSpec::Audio(AudioRequest {
                mode: AudioMode::SoundEffect,
                text_or_prompt: "rain".into(),
                language: None,
                voice: None,
                style_instruct: None,
                duration_sec: Some(5.0),
                steps: 8,
                seed: SeedSpec::Fixed(1),
            }),
            files: Vec::new(),
            runs: 2,
        };
        let jr = fx.to_job_request()?;
        assert_eq!(jr.task, TaskKind::SoundEffect);
        assert_eq!(jr.family_id.as_str(), "stable-audio-sfx");
        let mut wrong = fx.clone();
        wrong.task = TaskKind::TextToImage;
        assert!(wrong.to_job_request().is_err());
        let mut zero_runs = fx;
        zero_runs.runs = 0;
        assert!(zero_runs.to_job_request().is_err());
        Ok(())
    }

    #[test]
    fn job_snapshot_serializes_cleanly() -> Result<()> {
        let snap = JobSnapshot {
            job_id: "j1".into(),
            status: JobStatus::Cancelled,
            completed_items: 2,
            total_items: 5,
            error_summary: None,
            report_error_banner: false,
            partial_errors: Vec::new(),
        };
        let s =
            serde_json::to_string(&snap).map_err(|e| Error::validation(format!("encode: {e}")))?;
        assert!(s.contains("cancelled"));
        let back: JobSnapshot =
            serde_json::from_str(&s).map_err(|e| Error::validation(format!("decode: {e}")))?;
        assert_eq!(back, snap);
        Ok(())
    }
}
