//! Orchestrator loop over `PhotoRunner` with anchor chaining, seed policy and cancel semantics.

use std::path::PathBuf;

use crate::cancel::CancelToken;
use crate::contract::ItemFailure;
use crate::error::{Error, Result};
use crate::job::{frame_seed, JobId};
use crate::progress::{ProgressSnapshot, Stage};
use crate::prompt::{data, edit_full_prompt, portrait_crop_box, should_chain_anchor, AnchorMode};

use super::planning::{build_planned_jobs, target_tokens_for};
use super::request::{
    GeneratedImageMeta, PhotoFrameSpec, PhotoPlan, PhotoPlanMode, RenderedImage, SeriesOutcome,
    SeriesStatus,
};

/// Pluggable per-frame renderer (production pipeline or recording test fakes).
pub trait PhotoRunner {
    /// Render one frame from validated spec (runner decodes refs lazily and saves PNG+thumb+recipe).
    fn render(&mut self, req: PhotoFrameSpec) -> Result<RenderedImage>;
}

fn to_usize(n: u32) -> usize {
    usize::try_from(n).unwrap_or(usize::MAX)
}

/// Run all planned frames through `runner` with exact seed, anchor and cancellation rules.
pub fn run_photo_series(
    runner: &mut dyn PhotoRunner,
    plan: PhotoPlan,
    cancel: &CancelToken,
    progress: &mut dyn FnMut(ProgressSnapshot),
) -> Result<SeriesOutcome> {
    // Validate acceleration, count and geometry constraints before the first runner call.
    let _ = plan
        .acceleration
        .resolve(plan.steps, plan.cfg, plan.shift, 64)?;
    let jobs = build_planned_jobs(&plan)?;
    if cancel.check().is_err() {
        return Ok(SeriesOutcome {
            status: SeriesStatus::Cancelled,
            items: Vec::new(),
            failures: Vec::new(),
        });
    }
    let batch_seed = plan.batch_seed.resolve_batch_seed()?;
    let batch_id = JobId::new().to_string();
    let total_jobs = jobs.len();
    let is_collage = plan.mode.is_collage();
    let is_edit_like = matches!(plan.mode, PhotoPlanMode::Edit | PhotoPlanMode::BatchEdit);
    let mode_label = plan.mode.prompt_mode_label();

    let mut items: Vec<GeneratedImageMeta> = Vec::with_capacity(jobs.len());
    let mut failures: Vec<ItemFailure> = Vec::new();
    // First frame anchor tuple: (job_id, output PNG path, width, height).
    let mut frame0: Option<(String, PathBuf, u32, u32)> = None;

    for job in jobs {
        if cancel.check().is_err() {
            return Ok(SeriesOutcome {
                status: SeriesStatus::Cancelled,
                items,
                failures,
            });
        }
        let seed = frame_seed(batch_seed, job.job_index)?;
        let job_id = format!("{batch_id}-{}", job.job_index);
        let target_tokens = target_tokens_for(job.width, job.height)?;
        let sampling =
            plan.acceleration
                .resolve(plan.steps, plan.cfg, plan.shift, target_tokens)?;
        let steps = sampling.steps;
        let cfg = sampling.cfg;

        let mut full_prompt = job.full_prompt.clone();
        let mut anchor_image: Option<PathBuf> = None;
        let mut anchor_crop: Option<(u32, u32, u32, u32)> = None;
        let mut anchor_source_job_id: Option<String> = None;
        let input_count = job.input_refs.len();
        let mut extra_refs: Vec<PathBuf> = Vec::new();

        if should_chain_anchor(
            to_usize(job.job_index),
            plan.anchor_mode.is_enabled(),
            is_collage,
        ) {
            if let Some((f0_job_id, f0_path, fw, fh)) = &frame0 {
                if is_edit_like {
                    if input_count < 3 {
                        extra_refs.push(f0_path.clone());
                        anchor_source_job_id = Some(f0_job_id.clone());
                        if plan.anchor_mode == AnchorMode::PortraitHeadShoulders {
                            anchor_crop = Some(portrait_crop_box(*fw, *fh));
                        }
                        if matches!(plan.mode, PhotoPlanMode::Edit) {
                            full_prompt = edit_full_prompt(
                                &job.scene_prompt,
                                &plan.base_prompt,
                                &mode_label,
                                true,
                            );
                        } else {
                            full_prompt = format!(
                                "{}{}",
                                data::EDIT_STYLE_ANCHOR_PREFIX,
                                job.base_prompt_without_style_anchor
                            );
                        }
                    }
                } else {
                    anchor_image = Some(f0_path.clone());
                    anchor_source_job_id = Some(f0_job_id.clone());
                    if plan.anchor_mode == AnchorMode::PortraitHeadShoulders {
                        anchor_crop = Some(portrait_crop_box(*fw, *fh));
                    }
                }
            }
        }

        let spec = PhotoFrameSpec {
            job_id,
            job_index: job.job_index,
            batch_seed,
            seed,
            full_prompt,
            negative_text: job.negative_text,
            width: job.width,
            height: job.height,
            steps,
            cfg,
            sampling,
            accelerator_mode: plan.acceleration.mode_label(),
            accelerator_profile_id: plan.acceleration.profile_id(),
            anchor_image,
            anchor_crop,
            anchor_source_job_id,
            input_refs: job.input_refs,
            extra_refs,
            style: plan.style.clone(),
            mode: plan.mode.slug().to_string(),
            series_mode: mode_label.clone(),
            anchor_mode: plan.anchor_mode,
            output_dir: plan.output_dir.clone(),
        };
        progress(ProgressSnapshot::indeterminate(
            Stage::Sampling,
            format!(
                "rendering frame {}/{}",
                job.job_index.saturating_add(1),
                total_jobs
            ),
        ));
        match runner.render(spec) {
            Ok(rendered) => {
                if job.job_index == 0 && frame0.is_none() {
                    frame0 = Some((
                        rendered.job_id.clone(),
                        rendered.path.clone(),
                        rendered.width,
                        rendered.height,
                    ));
                }
                items.push(GeneratedImageMeta {
                    id: rendered.id,
                    job_id: rendered.job_id,
                    path: rendered.path,
                    thumb_path: rendered.thumb_path,
                    width: rendered.width,
                    height: rendered.height,
                    index_in_batch: job.job_index,
                    batch_seed,
                    seed,
                    duration_ms: rendered.duration_ms,
                });
            }
            Err(Error::Cancelled) => {
                return Ok(SeriesOutcome {
                    status: SeriesStatus::Cancelled,
                    items,
                    failures,
                });
            }
            Err(e) => {
                failures.push(ItemFailure {
                    item_index: job.job_index,
                    code: e.code().to_string(),
                    message: format!("frame {}: {e}", job.job_index),
                });
            }
        }
    }

    if items.is_empty() {
        let joined: Vec<String> = failures.iter().map(|f| f.message.clone()).collect();
        return Err(Error::Conflict {
            message: format!(
                "all {total_jobs} photo frames failed: {}",
                joined.join("; ")
            ),
        });
    }
    let status = if failures.is_empty() {
        SeriesStatus::Completed
    } else {
        SeriesStatus::Partial
    };
    Ok(SeriesOutcome {
        status,
        items,
        failures,
    })
}
