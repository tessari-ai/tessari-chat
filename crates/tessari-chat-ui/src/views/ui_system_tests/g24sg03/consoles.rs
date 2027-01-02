//! T-09 window tests: console submenu switch/close and persisted Settings source selection.

use super::{draw_now, mount_root, try_click};
use crate::app::{Message, NavSection};
use crate::views::workspace_panel::model::resolved_console_sources;
use gpui::TestAppContext;

#[test]
fn console_submenu_lists_switches_and_closes_multiple_consoles() {
    // Pure model regression kept under exact T-09 test name; pane tab superseded by Terminal per G24-AMEND-3.
    let mut s = crate::views::workspace_panel::model::WorkspacePanelState::default();
    let initial_ids = s.open_console_ids();
    assert!(
        initial_ids.len() >= 2,
        "default console model holds >=2 sources"
    );
    s.select_console("model_server");
    assert_eq!(s.active_console_id.as_deref(), Some("model_server"));
    s.close_console("model_server");
    let ids = s.open_console_ids();
    assert!(!ids.iter().any(|id| id == "model_server") && ids.iter().any(|id| id == "app"));
    assert_eq!(s.active_console_id.as_deref(), Some("app"));
}

#[gpui::test]
fn settings_console_source_section_selects_and_persists_app_sources(cx: &mut TestAppContext) {
    let (store, view, vtc) = mount_root(cx);
    view.update(vtc, |v, cx| {
        v.preview_open = true;
        v.state.settings_screen = crate::app::SettingsScreen::Context;
        v.dispatch(Message::Nav(NavSection::Settings), cx);
    });
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);

    assert!(
        vtc.debug_bounds("settings-console-sources-section")
            .is_some(),
        "Settings must show settings-console-sources-section"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| resolved_console_sources(
            &v.state.app_settings.workspace_console_sources
        )),
        vec!["app".to_string(), "model_server".to_string()],
        "fresh settings resolve to default app + model_server sources"
    );

    assert!(
        try_click(vtc, "console-source-toggle-agent_tools"),
        "agent_tools source toggle button rendered and clickable"
    );
    for _ in 0..4 {
        vtc.run_until_parked();
    }
    let in_state = view.read_with(vtc, |v, _| {
        v.state.app_settings.workspace_console_sources.clone()
    });
    assert!(
        in_state
            .as_ref()
            .map(|v| v.iter().any(|s| s == "agent_tools"))
            .unwrap_or(false),
        "toggling agent_tools adds it to state settings, got {in_state:?}"
    );
    let persisted = store
        .app_settings
        .lock()
        .map(|g| g.workspace_console_sources.clone())
        .unwrap_or(None);
    assert_eq!(
        persisted, in_state,
        "persisted FakeStore app_settings workspace_console_sources must equal toggled selection after save task parked"
    );
    assert!(
        persisted
            .as_ref()
            .map(|v| v.iter().any(|s| s == "agent_tools") && v.iter().any(|s| s == "app"))
            .unwrap_or(false),
        "persisted list contains both prior app source and newly selected agent_tools"
    );

    assert!(
        try_click(vtc, "console-source-toggle-app"),
        "app source toggle button clickable"
    );
    for _ in 0..4 {
        vtc.run_until_parked();
    }
    let persisted2 = store
        .app_settings
        .lock()
        .map(|g| g.workspace_console_sources.clone())
        .unwrap_or(None);
    assert!(
        persisted2
            .as_ref()
            .map(|v| !v.iter().any(|s| s == "app") && v.iter().any(|s| s == "agent_tools"))
            .unwrap_or(false),
        "toggling app OFF persists removal of only app source, got {persisted2:?}"
    );
    assert!(
        view.read_with(vtc, |v, _| v.workspace_panel.open_console_ids())
            .iter()
            .any(|id| id == "agent_tools"),
        "enabled agent_tools source feeds a console instance in workspace panel"
    );
}
