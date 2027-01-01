//! Job admission, Won't-fit confirmation, cancellation, stale-result and host transitions (pure).

use super::effects::{MediaEffect, StudioLoadSpec};
use super::messages::MediaMsg;
use super::model::{
    FitBadgeKind, JobOutcome, JobPhase, JobPlanSummary, MediaStudioModel, SeedMode,
};
use super::{jobbuild, text};

fn is_current_operation(model: &MediaStudioModel, operation_id: u64) -> bool {
    operation_id == model.active_op_id
}

fn start_job_with_seed(model: &mut MediaStudioModel, batch_seed: u64) -> Vec<MediaEffect> {
    model.op_counter = model.op_counter.saturating_add(1);
    let op_id = model.op_counter;
    let job_id_str = format!("media-{op_id}-{batch_seed}");
    let prompt = model.draft().prompt.clone();
    let family_id = model
        .selected_catalog_row()
        .map(|r| r.descriptor.family_id.as_str().to_string())
        .unwrap_or_default();
    let load_spec = model.selected_catalog_row().and_then(|r| {
        if model
            .resident_models
            .iter()
            .any(|m| m == &r.descriptor.model_id)
        {
            None
        } else {
            Some(StudioLoadSpec {
                label: r.descriptor.display_name.clone(),
                family_id: r.descriptor.family_id.clone(),
                model_id: r.descriptor.model_id.clone(),
                modality: r.descriptor.modality,
                estimated_bytes: r.current_quant().map(|q| q.bytes).unwrap_or(0),
                files: Vec::new(),
            })
        }
    });
    match jobbuild::job_from_model(model, &job_id_str, batch_seed) {
        Ok(job) => {
            let total = job.runs.max(1);
            model.active_op_id = op_id;
            model.fit_confirm_open = false;
            model.phase = JobPhase::Running;
            model.active_job_id = Some(job_id_str);
            model.active_batch_seed = batch_seed;
            model.progress_step = 0;
            model.progress_total_steps = 0;
            model.completed_items = 0;
            model.total_items = total;
            model.partial_error_count = 0;
            model.error_banner = None;
            model.inline_error = None;
            model.stage_label = "Preparing".to_string();
            model.elapsed_secs = 0;
            model.last_plan = Some(JobPlanSummary {
                prompt,
                family_id,
                batch_seed,
                total_items: total,
            });
            let mut fx = Vec::with_capacity(2);
            if let Some(spec) = load_spec {
                fx.push(MediaEffect::LoadHostModel {
                    operation_id: op_id,
                    spec,
                });
            }
            fx.push(MediaEffect::SubmitJob {
                operation_id: op_id,
                job,
                batch_seed,
            });
            fx
        }
        Err(e) => {
            model.inline_error = Some(e);
            Vec::new()
        }
    }
}

pub(crate) fn handle_job_or_host(
    model: &mut MediaStudioModel,
    msg: MediaMsg,
) -> Result<Vec<MediaEffect>, MediaMsg> {
    match msg {
        MediaMsg::GeneratePressed => {
            if let Some(reason) = model.disabled_reason() {
                model.inline_error = Some(text::disabled_text(reason).to_string());
                return Ok(Vec::new());
            }
            let wont_fit = model
                .selected_catalog_row()
                .map(|r| r.fit_badge() == FitBadgeKind::No)
                .unwrap_or(false);
            if wont_fit && !model.fit_confirm_open {
                model.fit_confirm_open = true;
                model.confirm_batch_seed = match model.draft().seed {
                    SeedMode::Fixed(s) => s,
                    SeedMode::Random => model.draft_mut().next_random_u64(),
                };
                return Ok(Vec::new());
            }
            let seed = match model.draft().seed {
                SeedMode::Fixed(s) => s,
                SeedMode::Random => model.draft_mut().next_random_u64(),
            };
            Ok(start_job_with_seed(model, seed))
        }
        MediaMsg::FitConfirmAccepted => {
            model.fit_confirm_open = false;
            let seed = if model.confirm_batch_seed != 0 {
                model.confirm_batch_seed
            } else {
                model.draft_mut().next_random_u64()
            };
            model.confirm_batch_seed = 0;
            Ok(start_job_with_seed(model, seed))
        }
        MediaMsg::FitConfirmCancelled => {
            model.fit_confirm_open = false;
            model.confirm_batch_seed = 0;
            Ok(Vec::new())
        }
        MediaMsg::StopPressed => {
            if model.phase == JobPhase::Running {
                model.phase = JobPhase::Stopping;
                if let Some(jid) = model.active_job_id.clone() {
                    return Ok(vec![MediaEffect::CancelJob {
                        job_id: jid,
                        operation_id: model.active_op_id,
                    }]);
                }
            }
            Ok(Vec::new())
        }
        MediaMsg::RetryLastPressed => {
            if let Some(reason) = model.disabled_reason() {
                model.inline_error = Some(text::disabled_text(reason).to_string());
                return Ok(Vec::new());
            }
            let seed = model
                .last_plan
                .as_ref()
                .map(|p| p.batch_seed)
                .unwrap_or_else(|| model.draft_mut().next_random_u64());
            Ok(start_job_with_seed(model, seed))
        }
        MediaMsg::JobProgress {
            operation_id,
            step,
            total_steps,
            stage,
            completed_items,
            total_items,
        } => {
            if is_current_operation(model, operation_id) {
                model.progress_step = step;
                model.progress_total_steps = total_steps;
                model.stage_label = stage;
                model.completed_items = completed_items;
                model.total_items = total_items;
            }
            Ok(Vec::new())
        }
        MediaMsg::ElapsedTick {
            operation_id,
            elapsed_secs,
        } => {
            if is_current_operation(model, operation_id) {
                model.elapsed_secs = elapsed_secs;
            }
            Ok(Vec::new())
        }
        MediaMsg::JobFinished {
            operation_id,
            outcome,
            error_summary,
            partial_errors,
            ..
        } => {
            if !is_current_operation(model, operation_id) {
                return Ok(Vec::new());
            }
            match outcome {
                JobOutcome::Cancelled => {
                    let user_stopped = model.phase == JobPhase::Stopping;
                    model.phase = JobPhase::Idle;
                    model.stage_label = "Stopped".to_string();
                    model.error_banner = if user_stopped {
                        None
                    } else {
                        Some(error_summary.unwrap_or_else(|| {
                            "Generation stopped unexpectedly. Completed items are kept — retry to continue."
                                .to_string()
                        }))
                    };
                    Ok(Vec::new())
                }
                JobOutcome::Failed => {
                    model.phase = JobPhase::Failed;
                    model.partial_error_count =
                        u32::try_from(partial_errors.len()).unwrap_or(u32::MAX);
                    model.stage_label = "Failed".to_string();
                    model.error_banner = Some(error_summary.unwrap_or_else(|| {
                        format!(
                            "Generation failed after {} completed items. Completed items are kept — retry to run again.",
                            model.completed_items
                        )
                    }));
                    Ok(Vec::new())
                }
                JobOutcome::Succeeded => {
                    model.phase = JobPhase::Idle;
                    model.stage_label = "Completed".to_string();
                    model.error_banner = None;
                    Ok(vec![MediaEffect::LoadGallery])
                }
            }
        }
        MediaMsg::HostSnapshotUpdated {
            loading,
            resident_models,
        } => {
            model.host_loading = loading;
            model.resident_models = resident_models;
            Ok(Vec::new())
        }
        MediaMsg::CatalogLoaded { rows } => {
            model.catalog = rows;
            let still_valid = model.selected_catalog_row().is_some();
            if !still_valid {
                model.selected_family_id = model
                    .catalog
                    .iter()
                    .find(|r| r.descriptor.modality == model.modality.engine_modality())
                    .or_else(|| model.catalog.first())
                    .map(|r| r.descriptor.family_id.as_str().to_string());
            }
            Ok(Vec::new())
        }
        MediaMsg::DownloadCancelPressed => {
            model.download_key = None;
            Ok(vec![MediaEffect::CancelModelDownload])
        }
        MediaMsg::DownloadProgress { key, label } => {
            if model.download_key.as_deref() == Some(key.as_str()) || model.download_key.is_none() {
                model.download_label = label;
            }
            Ok(Vec::new())
        }
        MediaMsg::DownloadFinished { key, ok, message } => {
            if model.download_key.as_deref() == Some(key.as_str()) {
                model.download_key = None;
            }
            if ok {
                model.notice = Some(message);
                return Ok(vec![MediaEffect::ScanLocalMediaFolders]);
            }
            model.inline_error = Some(message);
            Ok(Vec::new())
        }
        MediaMsg::PersistResult { ok, message } => {
            if ok {
                model.settings_notice = None;
            } else {
                model.settings_notice = message;
            }
            Ok(Vec::new())
        }
        MediaMsg::EffectNotice(s) => {
            model.notice = Some(s);
            Ok(Vec::new())
        }
        MediaMsg::EffectError(e) => {
            model.error_banner = Some(e);
            Ok(Vec::new())
        }
        MediaMsg::DismissNotices => {
            model.notice = None;
            model.inline_error = None;
            model.builder_error = None;
            Ok(Vec::new())
        }
        other => Err(other),
    }
}
