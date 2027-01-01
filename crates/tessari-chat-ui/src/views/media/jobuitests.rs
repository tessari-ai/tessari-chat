//! W010-C GPUI window tests for Generate/Stop/Cancel/Retry flow and memory controls.

use gpui::TestAppContext;
use tessari_chat_engine::fit::FitLevel;

use super::effects::MediaEffect;
use super::messages::MediaMsg;
use super::model::{IdleUnloadChoice, JobOutcome, JobPhase, MemoryFreeChoice};
use super::{testsupport as ts, windowhelp as wh};

#[gpui::test]
fn generate_and_stop_buttons_state_flow(cx: &mut TestAppContext) {
    let (view, vtc, rec) = wh::mount_rec(cx);
    wh::set_model(&view, vtc, ts::ready_image(FitLevel::Good));
    assert!(vtc.debug_bounds("media-generate-btn").is_some());
    assert!(vtc.debug_bounds("media-stop-btn").is_none());

    rec.clear();
    wh::click(vtc, "media-generate-btn");
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.phase),
        JobPhase::Running
    );
    assert!(rec
        .effects()
        .iter()
        .any(|e| matches!(e, MediaEffect::SubmitJob { .. })));
    assert!(vtc.debug_bounds("media-stop-btn").is_some());
    assert!(vtc.debug_bounds("media-generate-btn").is_none());

    wh::click(vtc, "media-stop-btn");
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.phase),
        JobPhase::Stopping
    );
    assert!(rec
        .effects()
        .iter()
        .any(|e| matches!(e, MediaEffect::CancelJob { .. })));
    let op = view.read_with(vtc, |v, _| v.media.model.active_op_id);
    view.update(vtc, |v, cx| {
        v.apply_media_async(
            MediaMsg::JobFinished {
                operation_id: op,
                outcome: JobOutcome::Cancelled,
                error_summary: Some("user cancel".to_string()),
                report_error_banner: false,
                partial_errors: Vec::new(),
            },
            cx,
        )
    });
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.phase),
        JobPhase::Idle
    );
    assert!(view.read_with(vtc, |v, _| v.media.model.error_banner.is_none()));
    wh::draw(vtc);
    assert!(vtc.debug_bounds("media-job-error-text").is_none());

    view.update(vtc, |v, cx| {
        v.apply_media_async(MediaMsg::GeneratePressed, cx)
    });
    vtc.run_until_parked();
    let op2 = view.read_with(vtc, |v, _| v.media.model.active_op_id);
    assert_ne!(op2, op);
    view.update(vtc, |v, cx| {
        v.apply_media_async(
            MediaMsg::JobProgress {
                operation_id: op2,
                step: 2,
                total_steps: 8,
                stage: "Sampling".to_string(),
                completed_items: 0,
                total_items: 1,
            },
            cx,
        );
        v.apply_media_async(
            MediaMsg::ElapsedTick {
                operation_id: op2,
                elapsed_secs: 4,
            },
            cx,
        );
    });
    wh::draw(vtc);
    assert!(vtc.debug_bounds("media-progress-track").is_some());
    assert!(vtc.debug_bounds("media-progress-fill").is_some());
    assert!(vtc.debug_bounds("media-progress-eta").is_some());
    assert!(vtc.debug_bounds("media-indeterminate-note").is_none());

    view.update(vtc, |v, cx| {
        v.apply_media_async(
            MediaMsg::JobProgress {
                operation_id: op2,
                step: 0,
                total_steps: 0,
                stage: "Encoding prompt".to_string(),
                completed_items: 0,
                total_items: 1,
            },
            cx,
        )
    });
    wh::draw(vtc);
    assert!(vtc.debug_bounds("media-progress-fill").is_none());
    assert!(vtc.debug_bounds("media-indeterminate-note").is_some());
    assert!(vtc.debug_bounds("media-progress-eta").is_none());

    view.update(vtc, |v, cx| {
        v.apply_media_async(
            MediaMsg::JobFinished {
                operation_id: op2,
                outcome: JobOutcome::Failed,
                error_summary: Some("backend crashed mid-step".to_string()),
                report_error_banner: true,
                partial_errors: Vec::new(),
            },
            cx,
        )
    });
    wh::draw(vtc);
    assert!(vtc.debug_bounds("media-job-error-text").is_some());
    assert!(vtc.debug_bounds("media-retry-btn").is_some());
    let batch_seed = view.read_with(vtc, |v, _| {
        v.media
            .model
            .last_plan
            .as_ref()
            .map(|p| p.batch_seed)
            .unwrap_or(0)
    });
    rec.clear();
    wh::click(vtc, "media-retry-btn");
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.phase),
        JobPhase::Running
    );
    assert!(rec
        .effects()
        .iter()
        .any(|e| matches!(e, MediaEffect::SubmitJob { batch_seed: s, .. } if *s == batch_seed)));
}

#[gpui::test]
fn advanced_settings_controls_update_state(cx: &mut TestAppContext) {
    let (view, vtc, rec) = wh::mount_rec(cx);
    wh::set_model(&view, vtc, ts::ready_image(FitLevel::Good));
    assert!(vtc.debug_bounds("media-keep-loaded-switch").is_some());
    rec.clear();

    wh::click(vtc, "media-keep-loaded-switch");
    assert!(view.read_with(vtc, |v, _| v.media.model.draft().keep_loaded));
    assert!(rec
        .effects()
        .iter()
        .any(|e| matches!(e, MediaEffect::SetHostKeepLoaded(true))));
    assert!(rec
        .effects()
        .iter()
        .any(|e| matches!(e, MediaEffect::PersistSettings)));

    wh::click(vtc, "media-idle-0");
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.draft().idle_unload),
        IdleUnloadChoice::Never
    );
    wh::click(vtc, "media-free-always");
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.draft().free_memory),
        MemoryFreeChoice::Always
    );
    assert!(rec
        .effects()
        .iter()
        .any(|e| matches!(e, MediaEffect::UnloadHostModel)));
    let pc = rec.persist_count.lock().map(|n| *n).unwrap_or(0);
    assert!(
        pc >= 3,
        "settings changes reach persist_settings port ({pc})"
    );
}
