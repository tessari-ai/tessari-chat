//! Pure mapping between engine `JobRequest`/`RunOutcome` contracts and photo `PhotoPlan`/`SeriesOutcome`.

use std::path::Path;

use crate::contract::{
    Artifact, ArtifactKind, JobPayload, JobRequest, MediaMeta, RunOutcome, TaskKind,
};
use crate::job::SeedSpec;
use crate::prompt::AnchorMode;

use super::accelerator::{AccelerationConfig, DEFAULT_BASE_SHIFT};
use super::request::{PhotoPlan, PhotoPlanMode, SeriesOutcome, SeriesStatus};
use crate::error::{Error, Result};
use crate::media_io::sha256_file_hex;

/// Build a typed `PhotoPlan` from a validated `JobRequest` carrying `JobPayload::Image`.
pub(crate) fn photo_plan_from_job_request(
    request: &JobRequest,
    output_dir: &Path,
) -> Result<PhotoPlan> {
    let params = match &request.payload {
        JobPayload::Image(p) => p,
        _ => return Err(Error::validation("job payload must be JobPayload::Image")),
    };
    params.validate()?;
    let mode = match request.task {
        TaskKind::TextToImage => PhotoPlanMode::Series,
        TaskKind::ImageEdit | TaskKind::ImageReference => {
            return Err(Error::validation(
                "edit/reference tasks require explicit reference image inputs; pass refs via PhotoPlan.refs and render_series",
            ));
        }
        _ => {
            return Err(Error::validation(
                "job task is not an image generation task",
            ))
        }
    };
    let seed = params.seed.resolve_batch_seed()?;
    Ok(PhotoPlan {
        mode,
        base_prompt: params.prompt.clone(),
        negative_text: params.negative_prompt.clone().unwrap_or_default(),
        style: String::new(),
        scenes: Vec::new(),
        count: params.variations,
        width: params.width,
        height: params.height,
        size_label: "auto".to_string(),
        batch_seed: SeedSpec::Fixed(seed),
        anchor_mode: AnchorMode::None,
        composition_variety: false,
        refs: Vec::new(),
        steps: params.steps,
        cfg: params.cfg,
        shift: DEFAULT_BASE_SHIFT,
        acceleration: AccelerationConfig::off(),
        output_dir: output_dir.to_path_buf(),
    })
}

/// Map orchestrator `SeriesOutcome` onto typed `RunOutcome` preserving artifacts and failures.
pub(crate) fn series_outcome_to_run_outcome(outcome: &SeriesOutcome) -> Result<RunOutcome> {
    let mut artifacts = Vec::with_capacity(outcome.items.len());
    for item in &outcome.items {
        artifacts.push(Artifact {
            id: item.id.clone(),
            kind: ArtifactKind::Image,
            path: item.path.clone(),
            thumb_path: item.thumb_path.clone(),
            recipe_path: item.path.with_extension("json"),
            batch_seed: item.batch_seed,
            item_seed: item.seed,
            duration_ms: item.duration_ms,
            sha256: sha256_file_hex(&item.path)?,
            meta: MediaMeta::Image {
                width: item.width,
                height: item.height,
            },
        });
    }
    match outcome.status {
        SeriesStatus::Completed => Ok(RunOutcome::Completed { artifacts }),
        SeriesStatus::Partial => Ok(RunOutcome::Partial {
            artifacts,
            failures: outcome.failures.clone(),
        }),
        SeriesStatus::Cancelled => Ok(RunOutcome::Cancelled {
            completed: artifacts,
        }),
    }
}
