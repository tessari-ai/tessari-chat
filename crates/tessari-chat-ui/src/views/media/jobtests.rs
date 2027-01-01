//! Media Studio pure unit tests (jobtests).

use std::path::PathBuf;

use tessari_chat_engine::fit::FitLevel;
use tessari_chat_engine::prompt::package::GuideLang;

use super::effects::MediaEffect;
use super::jobbuild;
use super::messages::MediaMsg;
use super::model::*;
use super::testsupport as ts;
use super::update::update;

#[test]
fn disabled_reason_priority_order() {
    let mut m = ts::ready_image(FitLevel::Good);
    m.mode = StudioMode::TextToSpeech;
    m.modality = ModalityTab::Audios;
    m.runtime_connected = false;
    m.host_loading = true;
    m.draft_mut().voice = String::new();
    m.draft_mut().prompt = String::new();
    assert_eq!(m.disabled_reason(), Some(DisabledReason::NoEngine));
    m.runtime_connected = true;
    let saved_row = m.catalog[0].clone();
    m.catalog.clear();
    m.selected_family_id = None;
    assert_eq!(
        m.disabled_reason(),
        Some(DisabledReason::NoModel),
        "no selected model is NoModel"
    );
    m.catalog = vec![saved_row.clone()];
    m.selected_family_id = Some(saved_row.descriptor.family_id.as_str().to_string());
    assert_eq!(m.disabled_reason(), Some(DisabledReason::ModelLoading));
    m.host_loading = false;
    assert_eq!(m.disabled_reason(), Some(DisabledReason::NeedsVoiceRef));
    m.draft_mut().voice = "Vivian".to_string();
    assert_eq!(m.disabled_reason(), Some(DisabledReason::PromptEmpty));
    m.draft_mut().prompt = "hello".to_string();
    assert_eq!(m.disabled_reason(), None);
}

#[test]
fn reference_limit_3_keeps_existing_refs_and_shows_error() {
    let mut m = ts::ready_image(FitLevel::Good);
    m.mode = StudioMode::EditImage;
    let ps: Vec<PathBuf> = (0..4)
        .map(|i| PathBuf::from(format!("/tmp/ref{i}.png")))
        .collect();
    update(&mut m, MediaMsg::SourceImagesAdded(ps[..3].to_vec()));
    assert_eq!(m.draft().source_images.len(), 3);
    update(&mut m, MediaMsg::SourceImagesAdded(vec![ps[3].clone()]));
    assert_eq!(
        m.draft().source_images,
        ps[..3].to_vec(),
        "4th ref must not drop or reorder existing refs"
    );
    assert_eq!(m.inline_error.as_deref(), Some("Up to 3 reference images"));
    assert_eq!(
        m.draft().prompt,
        "A lighthouse at dusk",
        "failed ref add must not wipe prompt draft"
    );
    update(&mut m, MediaMsg::SourceImageRemoved(ps[1].clone()));
    assert_eq!(m.draft().source_images.len(), 2);
    assert!(
        m.inline_error.is_none(),
        "removing a ref clears limit error and re-enables adding"
    );
}

#[test]
fn batch_edit_limit_50_rejects_51() {
    let mut m = ts::ready_image(FitLevel::Good);
    m.mode = StudioMode::BatchPhotoEdit;
    let first50: Vec<PathBuf> = (0..50)
        .map(|i| PathBuf::from(format!("/tmp/b{i}.png")))
        .collect();
    update(&mut m, MediaMsg::SourceImagesAdded(first50));
    assert_eq!(m.draft().source_images.len(), 50);
    update(
        &mut m,
        MediaMsg::SourceImagesAdded(vec![PathBuf::from("/tmp/b50.png")]),
    );
    assert_eq!(
        m.draft().source_images.len(),
        50,
        "51st image must be rejected"
    );
    assert!(m.inline_error.as_deref().unwrap_or("").contains("50"));
    let mut bad_draft = m.draft().clone();
    bad_draft
        .source_images
        .push(PathBuf::from("/tmp/extra51.png"));
    let res = jobbuild::job_from_draft(
        &bad_draft,
        StudioMode::BatchPhotoEdit,
        &m.catalog[0].descriptor,
        "job-bad-51",
        1,
        Vec::new(),
    );
    assert!(
        res.is_err(),
        "job builder itself must refuse >50 batch images"
    );
}

#[test]
fn wont_fit_requires_confirmation_and_cancel_starts_nothing() {
    let mut m = ts::ready_image(FitLevel::No);
    let effects = update(&mut m, MediaMsg::GeneratePressed);
    assert!(
        effects.is_empty(),
        "unconfirmed Won't fit Generate must start nothing"
    );
    assert!(
        m.fit_confirm_open,
        "Won't fit must open memory confirmation"
    );
    assert_eq!(m.phase, JobPhase::Idle);
    let cancel_fx = update(&mut m, MediaMsg::FitConfirmCancelled);
    assert!(
        cancel_fx.is_empty(),
        "cancel confirmation emits no submit/load effect"
    );
    assert!(!m.fit_confirm_open && m.phase == JobPhase::Idle && m.active_job_id.is_none());
}

#[test]
fn wont_fit_confirm_accept_starts_job() {
    let mut m = ts::ready_image(FitLevel::No);
    update(&mut m, MediaMsg::GeneratePressed);
    let effects = update(&mut m, MediaMsg::FitConfirmAccepted);
    assert!(effects
        .iter()
        .any(|e| matches!(e, MediaEffect::SubmitJob { .. })));
    assert_eq!(m.phase, JobPhase::Running);
    assert!(!m.fit_confirm_open);
}

#[test]
fn stop_press_transitions_to_stopping_and_suppresses_user_cancel_error_toast() {
    let mut m = ts::ready_image(FitLevel::Good);
    let op = ts::start_running_job(&mut m);
    assert_eq!(m.phase, JobPhase::Running);
    let fx = update(&mut m, MediaMsg::StopPressed);
    assert_eq!(m.phase, JobPhase::Stopping);
    assert!(fx
        .iter()
        .any(|e| matches!(e, MediaEffect::CancelJob { .. })));
    update(
        &mut m,
        MediaMsg::JobFinished {
            operation_id: op,
            outcome: JobOutcome::Cancelled,
            error_summary: Some("cancelled by user".into()),
            report_error_banner: true,
            partial_errors: Vec::new(),
        },
    );
    assert_eq!(m.phase, JobPhase::Idle);
    assert!(
        m.error_banner.is_none(),
        "user Stop cancel must suppress error banner"
    );
}

#[test]
fn unexpected_cancel_shows_error_banner() {
    let mut m = ts::ready_image(FitLevel::Good);
    let op = ts::start_running_job(&mut m);
    update(
        &mut m,
        MediaMsg::JobFinished {
            operation_id: op,
            outcome: JobOutcome::Cancelled,
            error_summary: Some("engine exited".into()),
            report_error_banner: false,
            partial_errors: Vec::new(),
        },
    );
    assert!(
        m.error_banner.is_some(),
        "unexpected external cancel shows error banner"
    );
}

#[test]
fn partial_series_failure_keeps_completed_items_and_shows_error_count() {
    let mut m = ts::ready_image(FitLevel::Good);
    let op = ts::start_running_job(&mut m);
    update(
        &mut m,
        MediaMsg::JobProgress {
            operation_id: op,
            step: 20,
            total_steps: 20,
            stage: "Decoding VAE".into(),
            completed_items: 3,
            total_items: 5,
        },
    );
    update(
        &mut m,
        MediaMsg::JobFinished {
            operation_id: op,
            outcome: JobOutcome::Failed,
            error_summary: Some("item 4 failed".into()),
            report_error_banner: true,
            partial_errors: vec!["err4".into(), "err5".into()],
        },
    );
    assert_eq!(
        m.completed_items, 3,
        "completed outputs preserved on partial failure"
    );
    assert_eq!(m.partial_error_count, 2);
    assert_eq!(m.error_banner.as_deref(), Some("item 4 failed"));
}

#[test]
fn stale_reply_ignored_after_new_operation() {
    let mut m = ts::ready_image(FitLevel::Good);
    let old_op = ts::start_running_job(&mut m);
    update(&mut m, MediaMsg::GeneratePressed);
    let new_op = m.active_op_id;
    assert_ne!(new_op, old_op, "new Generate must assign new operation id");
    update(
        &mut m,
        MediaMsg::JobProgress {
            operation_id: old_op,
            step: 9,
            total_steps: 9,
            stage: "Old".into(),
            completed_items: 1,
            total_items: 1,
        },
    );
    update(
        &mut m,
        MediaMsg::JobFinished {
            operation_id: old_op,
            outcome: JobOutcome::Failed,
            error_summary: Some("stale failure".into()),
            report_error_banner: true,
            partial_errors: Vec::new(),
        },
    );
    assert_eq!(
        m.phase,
        JobPhase::Running,
        "stale finish from old op must not stop newer job"
    );
    assert!(m.error_banner.is_none());
    assert_eq!(m.progress_step, 0, "stale progress must be discarded");
}

#[test]
fn stale_reply_ignored_after_modality_switch() {
    let mut m = ts::ready_image(FitLevel::Good);
    m.builder_lang = GuideLang::En;
    update(&mut m, MediaMsg::IdeaEdited("cinematic portrait".into()));
    let fx = update(&mut m, MediaMsg::ComposeRequested);
    let compose_op = fx
        .iter()
        .find_map(|e| match e {
            MediaEffect::ComposePrompt(c) => Some(c.operation_id),
            _ => None,
        })
        .expect("ComposeRequested must emit ComposePrompt effect");
    update(&mut m, MediaMsg::ModalitySelected(ModalityTab::Videos));
    update(
        &mut m,
        MediaMsg::ComposeFinished {
            operation_id: compose_op,
            result: Ok(ts::valid_package_text()),
        },
    );
    assert!(
        m.builder_preview.is_none(),
        "stale compose after modality switch must not populate preview"
    );
    assert_ne!(
        m.draft().prompt,
        ts::main_block_text(),
        "stale compose must never overwrite draft"
    );
}
