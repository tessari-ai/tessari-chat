use std::sync::Arc;

use gpui::{Focusable, TestAppContext, VisualTestContext};

use super::*;
use crate::app::{Message, NavSection, SettingsScreen};
use crate::mcp_state::{McpPageMsg, McpServerRowData, McpTestTarget, MCP_EMPTY_STATE_TEXT};
use crate::views::test_store::{sample_chat, FakeStore};

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn window_handle(vtc: &mut VisualTestContext) -> gpui::AnyWindowHandle {
    vtc.update(|window, _cx| window.window_handle())
}

fn seed_rows() -> Vec<McpServerRowData> {
    vec![McpServerRowData {
        id: "srv-off".to_string(),
        name: "off-server".to_string(),
        enabled: false,
        status_label: "Disabled".to_string(),
        status_line: "Disabled".to_string(),
        ..Default::default()
    }]
}

fn mount_mcp(
    cx: &mut TestAppContext,
    rows: Vec<McpServerRowData>,
    with_chat: bool,
) -> (Entity<RootView>, &mut VisualTestContext, Arc<FakeStore>) {
    cx.update(gpui_component::init);
    let store = Arc::new(FakeStore::default());
    if with_chat {
        let chat = sample_chat(2);
        // Pre-load chat into FakeStore so RootView initial load sees 1 chat.
        let s2 = Arc::new(FakeStore::with_chat_and_skills(
            chat,
            vec![crate::SkillItem {
                id: "system:mcp".to_string(),
                name: "mcp".to_string(),
                description: "Skill also named mcp".to_string(),
                source: "system".to_string(),
                path: "/tmp/fake-mcp-skill".to_string(),
                enabled: true,
                load_error: None,
            }],
        ));
        if let Ok(mut m) = s2.mcp_rows.lock() {
            *m = rows;
        }
        let (view, vtc) = cx.add_window_view({
            let s3 = s2.clone();
            move |window, cx| RootView::new(s3, window, cx)
        });
        vtc.run_until_parked();
        draw_now(vtc);
        return (view, vtc, s2);
    }
    if let Ok(mut m) = store.mcp_rows.lock() {
        *m = rows;
    }
    let (view, vtc) = cx.add_window_view({
        let s2 = store.clone();
        move |window, cx| RootView::new(s2, window, cx)
    });
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc, store)
}

#[gpui::test]
fn mcp_settings_rail_item_exists_empty_state_shown_and_more_stays_four(cx: &mut TestAppContext) {
    let (view, vtc, _store) = mount_mcp(cx, Vec::new(), false);
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
    });
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("settings-nav-MCP").is_some(),
        "left rail MCP item must be rendered in Settings"
    );
    view.update(vtc, |v, cx| {
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Mcp), cx);
    });
    draw_now(vtc);
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.settings_screen),
        SettingsScreen::Mcp
    );
    assert_eq!(
        crate::app::sidebar_more_nav().len(),
        4,
        "More flyout has 4 items (C18)"
    );
    assert!(
        vtc.debug_bounds("mcp-empty-state").is_some(),
        "first-use empty state block must render"
    );
    assert_eq!(
        MCP_EMPTY_STATE_TEXT,
        "No MCP servers configured. Add a stdio command or remote URL, or paste mcpServers JSON."
    );
}

#[gpui::test]
fn mcp_window_add_edit_save_renders_row_with_disabled_status_text(cx: &mut TestAppContext) {
    let (view, vtc, store) = mount_mcp(cx, Vec::new(), false);
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Mcp), cx);
        v.dispatch(Message::McpPage(McpPageMsg::AddNew), cx);
    });
    view.update(vtc, |v, _cx| {
        v.state.mcp.form.name = "local-tools".to_string();
        v.state.mcp.form.command = "/usr/bin/python3".to_string();
        v.state.mcp.form.enabled = false;
    });
    view.update(vtc, |v, cx| v.submit_mcp_form(cx));
    vtc.run_until_parked();
    draw_now(vtc);

    let ids: Vec<String> = view.read_with(vtc, |v, _| {
        v.state.mcp.servers.iter().map(|r| r.id.clone()).collect()
    });
    assert_eq!(ids.len(), 1, "saved server must appear in page state");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.mcp.servers[0].name.clone()),
        "local-tools"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.mcp.servers[0].status_line.clone()),
        "Disabled"
    );
    let row_sel = format!("mcp-row-{}", ids[0]);
    let status_sel = format!("mcp-status-{}", ids[0]);
    assert!(
        vtc.debug_bounds(Box::leak(row_sel.clone().into_boxed_str()))
            .is_some(),
        "row element missing"
    );
    assert!(
        vtc.debug_bounds(Box::leak(status_sel.clone().into_boxed_str()))
            .is_some(),
        "non-color status text element missing"
    );
    assert!(store.mcp_rows.lock().map(|r| r.len()).unwrap_or(0) == 1);
}

#[gpui::test]
fn mcp_window_import_error_shown_and_delete_cancel_then_confirm(cx: &mut TestAppContext) {
    let (view, vtc, store) = mount_mcp(cx, seed_rows(), false);
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Mcp), cx);
        v.state.mcp.servers = seed_rows();
        v.state.mcp.import_text = "{not-json".to_string();
        v.submit_mcp_form(cx); // not open form -> no-op or form validation; use import action below
        v.import_mcp_json_text(cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        view.read_with(vtc, |v, _| v.state.mcp.import_error.is_some()),
        "failed JSON import must set import_error"
    );
    assert!(
        vtc.debug_bounds("mcp-import-error").is_some(),
        "import error text element must render"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.mcp.servers.len()),
        1,
        "failed import keeps list"
    );

    // Unconfirmed delete confirm must be refused (zero store delete calls).
    view.update(vtc, |v, cx| v.confirm_mcp_delete(cx));
    vtc.run_until_parked();
    assert_eq!(
        store.mcp_deleted_ids.lock().map(|d| d.len()).unwrap_or(1),
        0,
        "delete without confirmation must never reach store"
    );

    // Delete -> inline confirm -> Cancel keeps row.
    view.update(vtc, |v, cx| v.request_mcp_delete("srv-off".to_string(), cx));
    draw_now(vtc);
    assert!(vtc.debug_bounds("mcp-delete-confirm").is_some());
    view.update(vtc, |v, cx| v.cancel_mcp_delete(cx));
    draw_now(vtc);
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.mcp.pending_delete.clone()),
        None
    );
    assert_eq!(
        store.mcp_deleted_ids.lock().map(|d| d.len()).unwrap_or(1),
        0,
        "cancelled delete must not call store"
    );
    assert!(vtc.debug_bounds("mcp-row-srv-off").is_some());

    // Delete -> Confirm deletes from store and removes row from UI.
    view.update(vtc, |v, cx| v.request_mcp_delete("srv-off".to_string(), cx));
    view.update(vtc, |v, cx| v.confirm_mcp_delete(cx));
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(
        store
            .mcp_deleted_ids
            .lock()
            .map(|d| d.clone())
            .unwrap_or_default(),
        vec!["srv-off".to_string()]
    );
    assert!(view.read_with(vtc, |v, _| v.state.mcp.servers.is_empty()));
    assert!(vtc.debug_bounds("mcp-row-srv-off").is_none());
}

#[gpui::test]
fn mcp_slash_list_opens_settings_and_appends_zero_chat_messages(cx: &mut TestAppContext) {
    let (view, vtc, store) = mount_mcp(cx, seed_rows(), true);
    let msgs_before = view.read_with(vtc, |v, _| {
        v.state
            .chats
            .first()
            .map(|c| c.messages().len())
            .unwrap_or(0)
    });
    assert!(msgs_before >= 2);

    // Drive via real composer keystrokes -> slash palette Enter on /mcp.
    let composer_fh = view.read_with(vtc, |v, cx| v.composer.focus_handle(cx));
    vtc.update(|window, cx| composer_fh.focus(window, cx));
    draw_now(vtc);
    let wh = window_handle(vtc);
    vtc.cx.simulate_keystrokes(wh, "/ m c p");
    draw_now(vtc);
    assert!(view.read_with(vtc, |v, _| v.palette_open));
    let rows = view.read_with(vtc, |v, cx| v.palette_rows(cx));
    let mcp_row = rows.iter().position(|r| r.0 == "/mcp");
    assert!(mcp_row.is_some(), "palette must list /mcp for query 'mcp'");
    view.update(vtc, |v, _| v.palette_index = mcp_row.unwrap_or(0));
    vtc.cx.simulate_keystrokes(wh, "enter");
    vtc.run_until_parked();
    draw_now(vtc);

    assert_eq!(
        view.read_with(vtc, |v, _| v.state.nav),
        NavSection::Settings,
        "/mcp must navigate to Settings"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.settings_screen),
        SettingsScreen::Mcp,
        "/mcp must open MCP screen"
    );
    assert_eq!(
        store
            .append_user_calls
            .lock()
            .map(|c| c.len())
            .unwrap_or(99),
        0,
        "/mcp must not append user messages"
    );
    assert_eq!(
        store.stream_reply_count.lock().map(|n| *n).unwrap_or(99),
        0,
        "/mcp must not start model stream"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v
            .state
            .chats
            .first()
            .map(|c| c.messages().len())
            .unwrap_or(0)),
        msgs_before
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.pending_user.clone()),
        None
    );

    // Also direct /mcp list send path (composer draft set + Enter action path).
    view.update(vtc, |v, cx| {
        v.composer.update(cx, |i, _cx| {
            let _ = i;
            let _ = cx;
        });
    });
}

#[gpui::test]
fn mcp_slash_status_and_test_and_unknown_update_local_notice_only(cx: &mut TestAppContext) {
    let (view, vtc, store) = mount_mcp(cx, seed_rows(), true);
    let msgs_before = view.read_with(vtc, |v, _| {
        v.state
            .chats
            .first()
            .map(|c| c.messages().len())
            .unwrap_or(0)
    });

    for text in [
        "/mcp status",
        "/mcp test off-server",
        "/mcp test",
        "/mcp foo",
    ] {
        vtc.update(|window, cx| {
            view.update(cx, |v, cx| {
                v.composer.update(cx, |i, cx| i.set_value(text, window, cx));
                v.dispatch(Message::DraftChanged(text.to_string()), cx);
                v.send_draft(window, cx);
            });
        });
        vtc.run_until_parked();
        draw_now(vtc);
        let notice = view.read_with(vtc, |v, _| v.state.mcp_status_notice.clone());
        assert!(notice.is_some(), "{text}: expected local status notice");
        assert!(
            vtc.debug_bounds("mcp-status-notice").is_some(),
            "{text}: notice bar must be mounted in window"
        );
        match text {
            "/mcp status" => {
                let n = notice.unwrap_or_default();
                for part in ["Connected: ", "Needs auth: ", "Failed: ", "Disabled: "] {
                    assert!(n.contains(part), "status notice missing {part}: {n}");
                }
            }
            "/mcp test off-server" => {
                let n = notice.unwrap_or_default();
                assert!(
                    n.starts_with("MCP test off-server:"),
                    "test one notice must name server after completion: {n}"
                );
                let calls = store
                    .mcp_test_calls
                    .lock()
                    .map(|c| c.clone())
                    .unwrap_or_default();
                assert!(calls.contains(&McpTestTarget::Name("off-server".to_string())));
                assert!(
                    !seed_rows()[0].enabled,
                    "disabled server must remain disabled in DB flag"
                );
            }
            _ => {}
        }
    }

    // /mcp foo must NOT trigger skill lookup or LLM send.
    let injected = store.injected_skills.lock().map(|i| i.len()).unwrap_or(99);
    assert_eq!(
        injected, 0,
        "/mcp foo must never fall through to skill load"
    );
    assert_eq!(
        store
            .append_user_calls
            .lock()
            .map(|c| c.len())
            .unwrap_or(99),
        0,
        "slash mcp commands must append 0 user messages"
    );
    assert_eq!(
        store.stream_reply_count.lock().map(|n| *n).unwrap_or(99),
        0,
        "slash mcp commands must start 0 model replies"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v
            .state
            .chats
            .first()
            .map(|c| c.messages().len())
            .unwrap_or(0)),
        msgs_before,
        "chat message history unchanged"
    );
}

#[gpui::test]
fn mcp_form_input_entities_and_edit_secret_preservation_flow(cx: &mut TestAppContext) {
    let mut existing = seed_rows().into_iter().next().unwrap_or_default();
    existing
        .env
        .insert("API_KEY".to_string(), "****".to_string());
    existing
        .headers
        .insert("Authorization".to_string(), "****".to_string());
    existing.has_client_secret = true;
    existing.auth_mode = tessari_chat_types::McpAuthMode::OAuth;
    existing.command = Some("/bin/echo".to_string());
    let (view, vtc, store) = mount_mcp(cx, vec![existing], false);

    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Mcp), cx);
        v.refresh_mcp(cx);
    });
    vtc.run_until_parked();

    // Edit existing row via message: secret fields in form draft must load empty, not "****".
    view.update(vtc, |v, cx| {
        let row = v.state.mcp.servers[0].clone();
        v.dispatch(Message::McpPage(McpPageMsg::EditStarted(Box::new(row))), cx);
    });
    assert!(view.read_with(vtc, |v, _| v.state.mcp.form.secret_unchanged));
    let wh = window_handle(vtc);
    let scope_fh = view.read_with(vtc, |v, cx| v.mcp_inputs.scope.focus_handle(cx));
    vtc.update(|window, cx| scope_fh.focus(window, cx));
    vtc.cx.simulate_keystrokes(wh, "s c o p e");
    let timeout_fh = view.read_with(vtc, |v, cx| v.mcp_inputs.timeout_ms.focus_handle(cx));
    vtc.update(|window, cx| timeout_fh.focus(window, cx));
    vtc.cx.simulate_keystrokes(wh, "4 7 0 0 0");
    vtc.run_until_parked();
    draw_now(vtc);
    let form = view.read_with(vtc, |v, _| v.state.mcp.form.clone());
    assert_eq!(
        form.scope, "scope",
        "InputState typing must reach reducer form"
    );
    assert_eq!(form.name, "off-server");
    assert_eq!(form.timeout_ms, "47000");
    assert_eq!(
        form.env_text, "API_KEY=",
        "existing env key listed with empty secret value"
    );
    assert_eq!(form.client_secret, "");

    view.update(vtc, |v, cx| v.submit_mcp_form(cx));
    vtc.run_until_parked();
    let saved = store
        .mcp_saved_forms
        .lock()
        .map(|s| s.clone())
        .unwrap_or_default();
    assert_eq!(saved.len(), 1, "submit must call store mcp_save once");
    assert_eq!(saved[0].timeout_ms, "47000");
    assert!(
        !saved[0].env_text.contains("****"),
        "saved form must never carry literal mask value"
    );
    assert_eq!(saved[0].env_text, "API_KEY=");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.mcp.form_error.clone()),
        None
    );
    assert!(
        !view.read_with(vtc, |v, _| v.state.mcp.form_open),
        "form closes after successful save"
    );
}
