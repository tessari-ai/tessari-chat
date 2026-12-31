//! Output artifact descriptors and terminal run outcomes (never losing completed items).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactKind {
    Image,
    Video,
    Audio,
}

/// Media-specific factual properties of a produced artifact.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "media_kind", rename_all = "snake_case")]
pub enum MediaMeta {
    Image {
        width: u32,
        height: u32,
    },
    Video {
        width: u32,
        height: u32,
        frames: u32,
        fps: u32,
    },
    Audio {
        sample_rate: u32,
        channels: u16,
        samples: u64,
    },
}

/// Produced file on disk with recipe/sidecar pointers and reproduction metadata.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Artifact {
    pub id: String,
    pub kind: ArtifactKind,
    pub path: PathBuf,
    pub thumb_path: Option<PathBuf>,
    pub recipe_path: PathBuf,
    pub batch_seed: u64,
    pub item_seed: u64,
    pub duration_ms: u64,
    pub sha256: String,
    pub meta: MediaMeta,
}

/// Non-fatal failure of one item inside a multi-item run (series/edit batch).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ItemFailure {
    pub item_index: u32,
    pub code: String,
    pub message: String,
}

/// Terminal outcome of a model run; partial and cancelled runs retain completed artifacts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum RunOutcome {
    Completed {
        artifacts: Vec<Artifact>,
    },
    Partial {
        artifacts: Vec<Artifact>,
        failures: Vec<ItemFailure>,
    },
    Cancelled {
        completed: Vec<Artifact>,
    },
}

impl RunOutcome {
    /// Borrow all produced artifacts regardless of terminal status.
    pub fn all_artifacts(&self) -> &[Artifact] {
        match self {
            Self::Completed { artifacts } | Self::Partial { artifacts, .. } => artifacts,
            Self::Cancelled { completed } => completed,
        }
    }

    /// Count of items that failed non-fatally (zero for Completed and Cancelled).
    pub fn failure_count(&self) -> usize {
        match self {
            Self::Partial { failures, .. } => failures.len(),
            Self::Completed { .. } | Self::Cancelled { .. } => 0,
        }
    }

    /// True when run was stopped by user/system cancellation (not a hard failure).
    pub fn was_cancelled(&self) -> bool {
        matches!(self, Self::Cancelled { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn art(id: &str, seed: u64) -> Artifact {
        Artifact {
            id: id.into(),
            kind: ArtifactKind::Image,
            path: PathBuf::from(format!("/tmp/{id}.png")),
            thumb_path: None,
            recipe_path: PathBuf::from(format!("/tmp/{id}.json")),
            batch_seed: 100,
            item_seed: seed,
            duration_ms: 1200,
            sha256: "ab".into(),
            meta: MediaMeta::Image {
                width: 512,
                height: 512,
            },
        }
    }

    #[test]
    fn outcomes_preserve_completed_artifacts_and_flags() {
        let a0 = art("a0", 100);
        let a2 = art("a2", 102);
        let partial = RunOutcome::Partial {
            artifacts: vec![a0.clone(), a2.clone()],
            failures: vec![ItemFailure {
                item_index: 1,
                code: "backend_error".into(),
                message: "oom step".into(),
            }],
        };
        assert_eq!(partial.all_artifacts(), &[a0.clone(), a2.clone()]);
        assert_eq!(partial.failure_count(), 1);
        assert!(!partial.was_cancelled());

        let cancelled = RunOutcome::Cancelled {
            completed: vec![a0.clone()],
        };
        assert_eq!(cancelled.all_artifacts(), &[a0]);
        assert_eq!(cancelled.failure_count(), 0);
        assert!(cancelled.was_cancelled());

        let done = RunOutcome::Completed { artifacts: vec![] };
        assert!(done.all_artifacts().is_empty());
        assert_eq!(done.failure_count(), 0);
        assert!(!done.was_cancelled());
    }
}
