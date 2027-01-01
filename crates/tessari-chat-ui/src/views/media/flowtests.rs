//! GPUI window tests for Cancel flow and classified empty-state CTA branches.

use std::sync::{Arc, Mutex};

use gpui::{TestAppContext, VisualTestContext};
use tessari_chat_engine::contract::{Modality, TaskKind};
use tessari_chat_engine::fit::FitLevel;

use crate::views::test_store::FakeStore;
use crate::views::RootView;

use super::effects::MediaEffect;
use super::messages::MediaMsg;
use super::model::{JobOutcome, JobPhase, ModalityTab};
use super::ports::{MediaEventSink, MediaRuntimePort};
use super::{testsupport as ts, text};

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|w, cx| {
        w.draw(cx).clear(cx);
    });
}

fn click_sel(vtc: &mut VisualTestContext, sel: &str) {
    let key: &'static str = Box::leak(sel.to_string().into_boxed_str());
    let b = vtc
        .debug_bounds(key)
        .unwrap_or_else(|| panic!("selector {sel} must be rendered"));
    vtc.simulate_click(b.center(), gpui::Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
}

fn mount_with_fake_port(
    cx: &mut TestAppContext,
) -> (
    gpui::Entity<RootView>,
    &mut VisualTestContext,
    Arc<Mutex<Vec<MediaEffect>>>,
) {
    struct FakePort {
        fx: Arc<Mutex<Vec<MediaEffect>>>,
    }
    impl MediaRuntimePort for FakePort {
        fn execute(&self, effect: MediaEffect, _sink: MediaEventSink) {
            if let Ok(mut g) = self.fx.lock() {
                g.push(effect);
            }
        }
    }

    let recorded: Arc<Mutex<Vec<MediaEffect>>> = Arc::new(Mutex::new(Vec::new()));
    cx.update(gpui_component::init);
    let store = Arc::new(FakeStore::default());
    let (view, vtc) = cx.add_window_view(move |w, cx| RootView::new(store, w, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(gpui::size(gpui::px(1600.0), gpui::px(2400.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    view.update(vtc, |v, cx| {
        v.attach_media_runtime(
            Arc::new(FakePort {
                fx: Arc::clone(&recorded),
            }),
            cx,
        );
    });
    click_sel(vtc, "new-media-trigger");
    click_sel(vtc, "new-media-item-photo");
    (view, vtc, recorded)
}

#[gpui::test]
fn cancel_flow_stop_button_emits_cancel_job_and_suppresses_error_banner_in_window(
    cx: &mut TestAppContext,
) {
    let (view, vtc, recorded) = mount_with_fake_port(cx);
    let row = ts::make_row(
        "flow-local",
        Modality::Image,
        vec![TaskKind::TextToImage],
        false,
        FitLevel::Good,
        Vec::new(),
    );
    view.update(vtc, |v, cx| v.set_media_catalog(vec![row], cx));
    click_sel(vtc, "model-select-flow-local");
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.modality),
        ModalityTab::Images
    );

    let prompt_ent = view.read_with(vtc, |v, _| v.media.inputs.prompt.clone());
    vtc.update(|w, cx| prompt_ent.update(cx, |s, cx| s.focus(w, cx)));
    vtc.simulate_input("lighthouse series");
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.draft().prompt.clone()),
        "lighthouse series"
    );
    assert!(
        view.read_with(vtc, |v, _| v.media.model.disabled_reason().is_none()),
        "Generate must be enabled once local model and prompt set"
    );

    click_sel(vtc, "media-generate-btn");
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.phase),
        JobPhase::Running
    );
    let (op_id, job_id) = view.read_with(vtc, |v, _| {
        (
            v.media.model.active_op_id,
            v.media.model.active_job_id.clone(),
        )
    });
    let jid = job_id.clone().expect("active job id after Generate click");
    assert!(vtc.debug_bounds("media-stop-btn").is_some());
    assert!(vtc.debug_bounds("media-progress-stop").is_some());

    click_sel(vtc, "media-stop-btn");
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.phase),
        JobPhase::Stopping
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.stage_label.clone()),
        "Preparing"
    );
    click_sel(vtc, "media-progress-stop");
    let cancel_count = recorded
        .lock()
        .map(|g| {
            g.iter()
                .filter(|e| {
                    matches!(
                        e,
                        MediaEffect::CancelJob {
                            job_id: id,
                            operation_id
                        } if id == &jid && *operation_id == op_id
                    )
                })
                .count()
        })
        .unwrap_or(0);
    assert_eq!(
        cancel_count, 1,
        "repeated stop click must emit exactly one CancelJob"
    );

    view.update(vtc, |v, cx| {
        v.apply_media_async(
            MediaMsg::JobFinished {
                operation_id: op_id,
                outcome: JobOutcome::Cancelled,
                error_summary: Some("cancelled by user".to_string()),
                report_error_banner: false,
                partial_errors: Vec::new(),
            },
            cx,
        );
    });
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.phase),
        JobPhase::Idle
    );
    assert!(view.read_with(vtc, |v, _| v.media.model.error_banner.is_none()));
    assert!(
        vtc.debug_bounds("media-job-error-text").is_none(),
        "user-initiated cancel never renders error banner"
    );
    assert!(vtc.debug_bounds("media-stop-btn").is_none());
    assert!(vtc.debug_bounds("media-generate-btn").is_some());
}

#[gpui::test]
fn empty_state_cta_click_dispatches_download_and_select_branches_in_window(
    cx: &mut TestAppContext,
) {
    let (view, vtc, recorded) = mount_with_fake_port(cx);

    let remote = ts::make_row(
        "flow-remote",
        Modality::Image,
        vec![TaskKind::TextToImage],
        true,
        FitLevel::Good,
        Vec::new(),
    );
    view.update(vtc, |v, cx| v.set_media_catalog(vec![remote], cx));
    assert_eq!(
        view.read_with(vtc, |v, _| {
            let m = &v.media.model;
            text::empty_state_cta_label(
                m.catalog.iter().any(|r| r.installed_locally),
                m.selected_catalog_row()
                    .map(|r| r.can_download())
                    .unwrap_or(false),
            )
        }),
        text::DOWNLOAD
    );
    click_sel(vtc, "media-empty-cta");
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.download_key.clone()),
        Some("flow-remote:q5".to_string())
    );
    assert!(
        recorded
            .lock()
            .map(|g| g.iter().any(
                |e| matches!(e, MediaEffect::StartModelDownload(s) if s.key == "flow-remote:q5")
            ))
            .unwrap_or(false),
        "Download CTA emits StartModelDownload to runtime port"
    );

    view.update(vtc, |v, cx| {
        v.apply_media_async(
            MediaMsg::ModelSelected {
                family_id: "flow-remote".to_string(),
                quant_id: Some("q5".to_string()),
            },
            cx,
        )
    });
    let local = ts::make_row(
        "flow-installed",
        Modality::Image,
        vec![TaskKind::TextToImage],
        false,
        FitLevel::Good,
        Vec::new(),
    );
    view.update(vtc, |v, cx| {
        let mut rows = v.media.model.catalog.clone();
        rows.push(local);
        v.set_media_catalog(rows, cx);
        v.apply_media_async(
            MediaMsg::ModelSelected {
                family_id: "flow-installed".to_string(),
                quant_id: Some("q5".to_string()),
            },
            cx,
        );
    });
    assert_eq!(
        view.read_with(vtc, |v, _| {
            let m = &v.media.model;
            text::empty_state_cta_label(m.catalog.iter().any(|r| r.installed_locally), false)
        }),
        text::SELECT
    );
    view.update(vtc, |v, cx| {
        v.apply_media_async(
            MediaMsg::ModelSelected {
                family_id: "flow-remote".to_string(),
                quant_id: Some("q5".to_string()),
            },
            cx,
        )
    });
    click_sel(vtc, "media-empty-cta");
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.selected_family_id.clone()),
        Some("flow-installed".to_string()),
        "Select CTA picks an installed local model"
    );

    assert_eq!(
        text::empty_state_cta_label(false, false),
        "Import local model"
    );
    view.update(vtc, |v, cx| {
        v.set_media_catalog(Vec::new(), cx);
        v.apply_media_async(MediaMsg::ImportLocalModelClicked, cx);
    });
    assert!(
        view.read_with(vtc, |v, _| v
            .media
            .last_effects
            .iter()
            .any(|e| matches!(e, MediaEffect::PromptPaths(_)))),
        "Import-local branch routes through PromptPaths"
    );
}
