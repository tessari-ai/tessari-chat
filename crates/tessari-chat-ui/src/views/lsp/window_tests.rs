//! Window tests for Settings -> LSP tab and its LSP diagnostics card / Install buttons.

use std::sync::Arc;

use gpui::{Entity, TestAppContext, VisualTestContext};

use super::card::lsp_server_catalog;
use crate::app::{Message, NavSection, SettingsScreen};
use crate::views::test_store::FakeStore;
use crate::views::RootView;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn click_selector(vtc: &mut VisualTestContext, selector: &str) {
    let leaked: &'static str = Box::leak(selector.to_string().into_boxed_str());
    let b = vtc.debug_bounds(leaked);
    assert!(b.is_some(), "expected debug selector '{selector}' rendered");
    if let Some(bounds) = b {
        vtc.simulate_click(bounds.center(), gpui::Modifiers::default());
        vtc.run_until_parked();
        draw_now(vtc);
    }
}

fn mount_screen(
    cx: &mut TestAppContext,
    store: Arc<FakeStore>,
    screen: SettingsScreen,
) -> (Entity<RootView>, &mut VisualTestContext) {
    let (view, vtc) = cx.add_window_view({
        let s = store.clone();
        move |window, cx| RootView::new(s, window, cx)
    });
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        v.dispatch(Message::SetSettingsScreen(screen), cx);
    });
    vtc.simulate_resize(gpui::size(gpui::px(1600.0), gpui::px(3600.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

#[gpui::test]
fn lsp_card_renders_controls_server_rows_and_toggles(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let store = Arc::new(FakeStore::default());
    let (view, vtc) = mount_screen(cx, store, SettingsScreen::Lsp);

    assert!(vtc.debug_bounds("lsp-diagnostics-toggle").is_some());
    assert!(vtc.debug_bounds("lsp-diagnostics-status").is_some());
    assert!(vtc.debug_bounds("lsp-trusted-add").is_some());
    assert!(
        vtc.debug_bounds("lsp-install-folder").is_some(),
        "LSP install folder path (<data root>/lsp) must be visibly rendered"
    );
    for (id, _, _) in lsp_server_catalog() {
        let sel = format!("lsp-install-{id}");
        assert!(
            vtc.debug_bounds(Box::leak(sel.clone().into_boxed_str()))
                .is_some(),
            "Install button rendered for {id}"
        );
    }

    click_selector(&mut *vtc, "lsp-diagnostics-toggle");
    assert!(
        view.read_with(vtc, |v, _| v.state.app_settings.lsp_diagnostics.enabled),
        "toggle enables LSP diagnostics in AppSettings"
    );
    click_selector(&mut *vtc, "lsp-diagnostics-toggle");
    assert!(
        !view.read_with(vtc, |v, _| v.state.app_settings.lsp_diagnostics.enabled),
        "second toggle disables LSP diagnostics"
    );
}

#[gpui::test]
fn lsp_dedicated_nav_tab_hosts_card_and_defaults_does_not(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let labels: Vec<&str> = crate::views::settings::settings_nav_items()
        .into_iter()
        .map(|(_, l)| l)
        .collect();
    assert_eq!(
        labels,
        vec![
            "Context",
            "System prompt",
            "Defaults",
            "Models",
            "MCP",
            "LSP",
            // Explicit user directive: Settings Downloads page sits after LSP.
            "Downloads",
            "SSH",
            "Appearance",
            "Plugins",
        ],
        "LSP sits right after MCP in Settings rail"
    );

    let store = Arc::new(FakeStore::default());
    let (view, vtc) = mount_screen(cx, store, SettingsScreen::Defaults);
    assert!(vtc.debug_bounds("settings-nav-LSP").is_some());
    assert!(
        vtc.debug_bounds("lsp-diagnostics-toggle").is_none(),
        "Defaults must NOT render lsp-diagnostics-toggle"
    );
    assert!(vtc.debug_bounds("lsp-diagnostics-status").is_none());
    for (id, _, _) in lsp_server_catalog() {
        let sel = format!("lsp-install-{id}");
        assert!(
            vtc.debug_bounds(Box::leak(sel.into_boxed_str())).is_none(),
            "Defaults must NOT render {id} Install button"
        );
    }

    click_selector(&mut *vtc, "settings-nav-LSP");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.settings_screen),
        SettingsScreen::Lsp
    );
    assert!(vtc.debug_bounds("lsp-diagnostics-toggle").is_some());
    assert!(vtc.debug_bounds("lsp-diagnostics-status").is_some());
    for (id, _, _) in lsp_server_catalog() {
        let sel = format!("lsp-install-{id}");
        assert!(vtc.debug_bounds(Box::leak(sel.into_boxed_str())).is_some());
    }

    // Scripted install click from the LSP tab runs bridge to completion and clears busy.
    click_selector(&mut *vtc, "lsp-install-rust");
    let (busy, note) = view.read_with(vtc, |v, _| {
        (
            v.lsp_install_busy.clone(),
            v.lsp_install_notes.get("rust").cloned().unwrap_or_default(),
        )
    });
    assert!(busy.is_none(), "install busy cleared after completion");
    assert!(
        note.starts_with("Install failed:"),
        "store result note displayed on LSP tab: {note}"
    );
    draw_now(&mut *vtc);
    assert!(vtc.debug_bounds("lsp-install-note-rust").is_some());
}

#[gpui::test]
fn lsp_trusted_remove_and_install_result_paths_update_settings_and_notes(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let store = Arc::new(FakeStore::default());
    let (view, vtc) = mount_screen(cx, store, SettingsScreen::Lsp);

    view.update(vtc, |v, cx| {
        let mut updated = v.state.app_settings.clone();
        updated.lsp_diagnostics.trusted_roots =
            vec!["/tmp/trust-a".to_string(), "/tmp/trust-b".to_string()];
        v.state.app_settings = updated;
        cx.notify();
    });
    draw_now(&mut *vtc);
    assert!(vtc.debug_bounds("lsp-trusted-remove-1").is_some());
    click_selector(&mut *vtc, "lsp-trusted-remove-0");
    let roots = view.read_with(vtc, |v, _| {
        v.state.app_settings.lsp_diagnostics.trusted_roots.clone()
    });
    assert_eq!(
        roots,
        vec!["/tmp/trust-b".to_string()],
        "Remove drops selected root"
    );

    // Clicking Install on FakeStore (default Err) runs background task, clears busy and shows error note.
    click_selector(&mut *vtc, "lsp-install-python");
    let note = view.read_with(vtc, |v, _| {
        assert!(
            v.lsp_install_busy.is_none(),
            "busy cleared after install result"
        );
        v.lsp_install_notes
            .get("python")
            .cloned()
            .unwrap_or_default()
    });
    assert!(
        note.starts_with("Install failed:"),
        "non-color failure note shown from store result: {note}"
    );
    draw_now(&mut *vtc);
    assert!(vtc.debug_bounds("lsp-install-note-python").is_some());

    // Success result sets matching binary override slot in AppSettings and persists via message.
    view.update(vtc, |v, cx| {
        v.apply_lsp_install_result(
            "typescript",
            Ok("/tmp/managed/typescript-langserver".to_string()),
            cx,
        );
        cx.notify();
    });
    vtc.run_until_parked();
    let ts_path = view.read_with(vtc, |v, _| {
        v.state.app_settings.lsp_diagnostics.ts_server_path.clone()
    });
    assert_eq!(ts_path, "/tmp/managed/typescript-langserver");
    let rust_path = view.read_with(vtc, |v, _| {
        v.state
            .app_settings
            .lsp_diagnostics
            .rust_analyzer_path
            .clone()
    });
    assert_eq!(
        rust_path, "",
        "typescript install does not touch rust override"
    );
}
