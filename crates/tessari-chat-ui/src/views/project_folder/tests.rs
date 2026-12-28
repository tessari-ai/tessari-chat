//! Window tests for project settings gear, modal folder picker and default chat mode.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use gpui::{point, size, Modifiers, TestAppContext, VisualTestContext};
use tessari_chat_core::chats::{ChatMode, ChatProject};
use tessari_chat_types::ProjectId;

use crate::app::Message;
use crate::views::queue_window_store::QueueWindowStore;
use crate::views::root::{ChatStore, RootView};
use crate::views::test_store;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn click_selector(vtc: &mut VisualTestContext, selector: &str) {
    let b = vtc
        .debug_bounds(Box::leak(selector.to_string().into_boxed_str()))
        .unwrap_or_else(|| panic!("missing debug bounds for {selector}"));
    let pos = point(
        b.origin.x + b.size.width / 2.0,
        b.origin.y + b.size.height / 2.0,
    );
    vtc.simulate_click(pos, Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
}

fn has_selector(vtc: &mut VisualTestContext, selector: &str) -> bool {
    vtc.debug_bounds(Box::leak(selector.to_string().into_boxed_str()))
        .is_some()
}

fn mount_with_project<'a>(
    cx: &'a mut TestAppContext,
    project: &ChatProject,
) -> (
    gpui::Entity<RootView>,
    &'a mut VisualTestContext,
    Arc<QueueWindowStore>,
) {
    cx.update(gpui_component::init);
    let chat = test_store::sample_chat(1);
    let mut ws = QueueWindowStore::new(chat);
    ws.project_rows = Mutex::new(vec![project.clone()]);
    let store = Arc::new(ws);
    let dyn_store: Arc<dyn ChatStore> = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(1280.0.into(), 1000.0.into()));
    view.update(vtc, |v, cx| {
        v.dispatch(Message::ProjectsLoaded(vec![project.clone()]), cx);
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc, store)
}

#[gpui::test]
fn project_settings_gear_opens_modal_and_sidebar_hides_folder_path(cx: &mut TestAppContext) {
    let project = ChatProject::new(
        ProjectId::new(),
        "Proj A".to_string(),
        std::time::SystemTime::now(),
    )
    .with_default_working_dir(Some("/opt/work/code/example".to_string()));
    let pid = project.id();
    let (_view, vtc, _store) = mount_with_project(cx, &project);

    assert!(
        has_selector(vtc, &format!("project-settings-{pid}")),
        "project header renders settings gear selector project-settings-{pid}"
    );
    assert!(
        !has_selector(vtc, &format!("project-default-dir-{pid}")),
        "sidebar no longer renders inline Folder path picker before modal opens"
    );
    assert!(
        !has_selector(vtc, "project-settings-modal-panel"),
        "project settings modal closed initially"
    );

    click_selector(vtc, &format!("project-settings-{pid}"));
    assert!(
        has_selector(vtc, "project-settings-modal-panel"),
        "clicking gear opens project settings modal"
    );
    assert!(
        has_selector(vtc, &format!("project-default-dir-{pid}")),
        "modal contains Choose folder picker control"
    );
    assert!(
        has_selector(vtc, &format!("project-settings-mode-chat-{pid}"))
            && has_selector(vtc, &format!("project-settings-mode-coding-{pid}")),
        "modal contains Chat and Coding default mode options"
    );
}

#[gpui::test]
fn project_settings_modal_sets_clears_folder_and_switches_default_mode(cx: &mut TestAppContext) {
    let project = ChatProject::new(
        ProjectId::new(),
        "Modes Proj".to_string(),
        std::time::SystemTime::now(),
    );
    let pid = project.id();
    let (view, vtc, store) = mount_with_project(cx, &project);
    let dir_calls = Arc::clone(&store.project_default_dir_calls);
    let mode_calls = Arc::clone(&store.project_default_mode_calls);

    click_selector(vtc, &format!("project-settings-{pid}"));
    click_selector(vtc, &format!("project-default-dir-{pid}"));
    assert!(
        vtc.did_prompt_for_paths(),
        "Choose folder button opens native directory picker"
    );
    let opts_ok = std::cell::Cell::new(false);
    vtc.simulate_path_prompt_response(|opts| {
        opts_ok.set(!opts.files && opts.directories && !opts.multiple);
        Some(vec![PathBuf::from("/tmp/w5-project-default")])
    });
    for _ in 0..4 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    assert!(
        opts_ok.get(),
        "prompt requests directories only, single selection"
    );
    let recorded = dir_calls.lock().map(|c| c.clone()).unwrap_or_default();
    assert!(
        recorded
            .iter()
            .any(|(p, d)| *p == pid && d.as_deref() == Some("/tmp/w5-project-default")),
        "picked folder saved via set_project_default_dir: {recorded:?}"
    );
    assert!(
        has_selector(vtc, "project-settings-modal-panel"),
        "modal stays open after choosing folder"
    );

    let clear_sel = format!("project-default-dir-clear-{pid}");
    assert!(
        has_selector(vtc, &clear_sel),
        "Clear button rendered inside modal once folder is set"
    );
    click_selector(vtc, &clear_sel);
    for _ in 0..4 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    let recorded2 = dir_calls.lock().map(|c| c.clone()).unwrap_or_default();
    assert!(
        recorded2.iter().any(|(p, d)| *p == pid && d.is_none()),
        "Clear dispatches None to set_project_default_dir"
    );
    assert!(
        !has_selector(vtc, &clear_sel),
        "Clear button hidden after folder cleared"
    );
    assert!(
        has_selector(vtc, "project-settings-modal-panel"),
        "modal stays open after clearing folder"
    );

    click_selector(vtc, &format!("project-settings-mode-coding-{pid}"));
    for _ in 0..4 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    let modes = mode_calls.lock().map(|c| c.clone()).unwrap_or_default();
    assert!(
        modes
            .iter()
            .any(|(p, m)| *p == pid && *m == ChatMode::Coding),
        "Coding click persisted via store: {modes:?}"
    );
    assert!(
        view.read_with(vtc, |v, _| v
            .state
            .projects
            .iter()
            .any(|p| p.id() == pid && p.default_chat_mode() == ChatMode::Coding)),
        "state.projects reflects Coding default mode"
    );

    click_selector(vtc, &format!("project-settings-mode-chat-{pid}"));
    for _ in 0..4 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    assert!(
        view.read_with(vtc, |v, _| v
            .state
            .projects
            .iter()
            .any(|p| p.id() == pid && p.default_chat_mode() == ChatMode::Chat)),
        "Chat click switches project default mode back to Chat"
    );

    click_selector(vtc, "project-settings-close");
    assert!(
        !has_selector(vtc, "project-settings-modal-panel"),
        "close button dismisses project settings modal"
    );
}
