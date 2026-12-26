//! Window tests for project default folder picker, clear button and store call.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use gpui::{point, size, Modifiers, TestAppContext, VisualTestContext};
use tessari_chat_core::chats::ChatProject;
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

#[gpui::test]
fn project_folder_picker_sets_and_clears_default_via_store(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let chat = test_store::sample_chat(1);
    let project = ChatProject::new(
        ProjectId::new(),
        "Proj A".to_string(),
        std::time::SystemTime::now(),
    );
    let pid = project.id();
    let mut ws = QueueWindowStore::new(chat);
    ws.project_rows = Mutex::new(vec![project.clone()]);
    let calls = Arc::clone(&ws.project_default_dir_calls);
    let store = Arc::new(ws);
    let dyn_store: Arc<dyn ChatStore> = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(1280.0.into(), 1000.0.into()));
    view.update(vtc, |v, cx| {
        v.dispatch(Message::ProjectsLoaded(vec![project]), cx);
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);

    let sel = format!("project-default-dir-{pid}");
    let has_btn = vtc
        .debug_bounds(Box::leak(sel.clone().into_boxed_str()))
        .is_some();
    assert!(
        has_btn,
        "project header renders default folder button with debug_selector {sel}"
    );
    click_selector(vtc, &sel);
    assert!(
        vtc.did_prompt_for_paths(),
        "folder button opens native directory picker"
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
    let recorded = calls.lock().map(|c| c.clone()).unwrap_or_default();
    assert!(
        recorded
            .iter()
            .any(|(p, d)| *p == pid && d.as_deref() == Some("/tmp/w5-project-default")),
        "picked folder dispatched to set_project_default_dir: {recorded:?}"
    );
    assert!(
        view.read_with(vtc, |v, _| {
            v.state.projects.iter().any(|p| {
                p.id() == pid && p.default_working_dir() == Some("/tmp/w5-project-default")
            })
        }),
        "RootView state.projects reflects updated project default folder"
    );

    let clear_sel = format!("project-default-dir-clear-{pid}");
    assert!(
        vtc.debug_bounds(Box::leak(clear_sel.clone().into_boxed_str()))
            .is_some(),
        "Clear button visible when default set"
    );
    click_selector(vtc, &clear_sel);
    for _ in 0..4 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    let recorded2 = calls.lock().map(|c| c.clone()).unwrap_or_default();
    assert!(
        recorded2.iter().any(|(p, d)| *p == pid && d.is_none()),
        "Clear dispatches None to set_project_default_dir"
    );
    assert!(view.read_with(vtc, |v, _| v
        .state
        .projects
        .iter()
        .any(|p| p.id() == pid && p.default_working_dir().is_none())));
}
