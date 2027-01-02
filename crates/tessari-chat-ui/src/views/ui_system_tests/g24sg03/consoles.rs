//! T-09 window tests: console submenu switch/close and persisted Settings source selection.

use super::{draw_now, mount_root, try_click};
use crate::app::{Message, NavSection};
use crate::views::workspace_panel::model::resolved_console_sources;
use gpui::TestAppContext;

#[gpui::test]
fn console_submenu_lists_switches_and_closes_multiple_consoles(cx: &mut TestAppContext) {
    let (_store, view, vtc) = mount_root(cx);
    view.update(vtc, |v, cx| {
        v.preview_open = true;
        v.workspace_panel.tab = crate::views::workspace_panel::model::WorkspaceTab::Consoles;
        v.workspace_panel.console_menu_open = false;
        cx.notify();
    });
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);

    assert!(
        vtc.debug_bounds("workspace-consoles-pane").is_some(),
        "workspace-consoles-pane must render when Consoles tab active"
    );
    let initial_ids = view.read_with(vtc, |v, _| v.workspace_panel.open_console_ids());
    assert!(
        initial_ids.len() >= 2,
        "initial state has >=2 simultaneous consoles open, got {initial_ids:?}"
    );

    assert!(
        try_click(vtc, "console-submenu-toggle"),
        "console submenu toggle clickable"
    );
    assert!(
        view.read_with(vtc, |v, _| v.workspace_panel.console_menu_open),
        "submenu open state set"
    );
    assert!(
        vtc.debug_bounds("consoles-submenu").is_some(),
        "consoles-submenu popup list renders"
    );
    assert!(
        vtc.debug_bounds("console-item-app").is_some(),
        "app console listed in submenu"
    );
    assert!(
        vtc.debug_bounds("console-item-model_server").is_some(),
        "model_server console listed in submenu"
    );

    assert!(
        try_click(vtc, "console-select-model_server"),
        "model_server select button clickable in submenu"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.workspace_panel.active_console_id.clone()),
        Some("model_server".to_string()),
        "selecting model_server in submenu switches active console"
    );
    assert!(
        vtc.debug_bounds("console-active-output").is_some(),
        "active console output box rendered"
    );

    assert!(
        try_click(vtc, "console-close-model_server"),
        "model_server close button clickable in submenu"
    );
    let after_close_ids = view.read_with(vtc, |v, _| v.workspace_panel.open_console_ids());
    assert!(
        !after_close_ids.iter().any(|id| id == "model_server"),
        "closing model_server removes ONLY model_server from open consoles, got {after_close_ids:?}"
    );
    assert!(
        after_close_ids.iter().any(|id| id == "app"),
        "remaining app console stays open after closing model_server (individual close, not close-all)"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.workspace_panel.active_console_id.clone()),
        Some("app".to_string()),
        "active console falls back to remaining app console after closing active"
    );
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
