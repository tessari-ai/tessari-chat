use std::sync::Arc;

use gpui::{Entity, Focusable, TestAppContext, VisualTestContext};
use gpui_component::input::InputState;

use super::*;
use crate::app::{Message, NavSection, SettingsScreen};
use crate::mcp_market::{McpPageTab, MCP_CATALOG, MCP_PATH_ARG_KEY};
use crate::views::test_store::FakeStore;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn window_handle(vtc: &mut VisualTestContext) -> gpui::AnyWindowHandle {
    vtc.update(|window, _cx| window.window_handle())
}

fn mount_mcp_market(
    cx: &mut TestAppContext,
) -> (Entity<RootView>, &mut VisualTestContext, Arc<FakeStore>) {
    cx.update(gpui_component::init);
    let store = Arc::new(FakeStore::default());
    let (view, vtc) = cx.add_window_view({
        let s = store.clone();
        move |window, cx| RootView::new(s, window, cx)
    });
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Mcp), cx);
    });
    vtc.simulate_resize(gpui::size(gpui::px(1600.0), gpui::px(3600.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc, store)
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

fn focus_entity(vtc: &mut VisualTestContext, entity: &Entity<InputState>) {
    let fh = entity.read_with(vtc, |e, cx| e.focus_handle(cx));
    vtc.update(|window, cx| fh.focus(window, cx));
}

fn saved_forms_count(store: &Arc<FakeStore>) -> usize {
    store.mcp_saved_forms.lock().map(|s| s.len()).unwrap_or(0)
}

#[gpui::test]
fn mcp_market_tabs_switch_and_more_stays_four(cx: &mut TestAppContext) {
    let (view, vtc, _store) = mount_mcp_market(cx);
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.mcp.market.tab),
        McpPageTab::Servers,
        "MCP page opens on Servers tab by default"
    );
    assert!(vtc.debug_bounds("mcp-tab-Servers").is_some());
    assert!(vtc.debug_bounds("mcp-tab-Market").is_some());
    assert!(vtc.debug_bounds("mcp-market-panel").is_none());
    assert!(vtc.debug_bounds("mcp-tab-Servers").is_some());
    assert_eq!(
        crate::app::sidebar_more_nav().len(),
        4,
        "More has 4 items (without Chats per C18)"
    );

    click_selector(vtc, "mcp-tab-Market");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.mcp.market.tab),
        McpPageTab::Market
    );
    assert!(vtc.debug_bounds("mcp-market-panel").is_some());
    assert!(vtc.debug_bounds("mcp-add-server-btn").is_none());
    for e in MCP_CATALOG {
        assert!(
            vtc.debug_bounds(Box::leak(
                format!("mcp-market-card-{}", e.id).into_boxed_str()
            ))
            .is_some(),
            "card for {} rendered on Market tab",
            e.id
        );
    }

    click_selector(vtc, "mcp-tab-Servers");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.mcp.market.tab),
        McpPageTab::Servers
    );
    assert!(vtc.debug_bounds("mcp-market-panel").is_none());
    assert!(vtc.debug_bounds("mcp-tab-Servers").is_some());
}

#[gpui::test]
fn mcp_market_search_filters_via_keystrokes_and_no_results_clear(cx: &mut TestAppContext) {
    let (view, vtc, _store) = mount_mcp_market(cx);
    click_selector(vtc, "mcp-tab-Market");

    let search_entity = view.read_with(vtc, |v, _| v.mcp_market_inputs.search.clone());
    focus_entity(vtc, &search_entity);
    let wh = window_handle(vtc);
    vtc.cx.simulate_keystrokes(wh, "b r a v e");
    vtc.run_until_parked();
    draw_now(vtc);

    assert_eq!(
        view.read_with(vtc, |v, _| v.state.mcp.market.query.clone()),
        "brave",
        "typing into search box updates market query via InputEvent::Change"
    );
    assert!(vtc.debug_bounds("mcp-market-card-brave-search").is_some());
    assert!(vtc.debug_bounds("mcp-market-card-memory").is_none());

    vtc.cx.simulate_keystrokes(wh, "z z z z");
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(vtc.debug_bounds("mcp-market-no-results").is_some());
    assert!(vtc.debug_bounds("mcp-market-card-brave-search").is_none());

    click_selector(vtc, "mcp-market-clear-search");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.mcp.market.query.clone()),
        ""
    );
    assert!(vtc.debug_bounds("mcp-market-no-results").is_none());
    for e in MCP_CATALOG {
        assert!(vtc
            .debug_bounds(Box::leak(
                format!("mcp-market-card-{}", e.id).into_boxed_str()
            ))
            .is_some());
    }
}

#[gpui::test]
fn mcp_market_add_memory_activates_added_and_duplicate_guard_zero_store_calls(
    cx: &mut TestAppContext,
) {
    let (view, vtc, store) = mount_mcp_market(cx);
    click_selector(vtc, "mcp-tab-Market");

    click_selector(vtc, "mcp-market-add-memory");
    assert_eq!(saved_forms_count(&store), 1, "one click Add saves once");
    let saved_active = store
        .mcp_saved_forms
        .lock()
        .map(|s| s.first().map(|f| f.enabled).unwrap_or(false))
        .unwrap_or(false);
    assert!(
        saved_active,
        "Market Add saves with enabled=true on first click"
    );
    let rows = store.mcp_rows.lock().map(|r| r.clone()).unwrap_or_default();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].name, "memory");
    assert!(rows[0].enabled, "saved row active immediately after Add");
    assert!(vtc.debug_bounds("mcp-market-added-memory").is_some());

    // Local duplicate guard: invoking Add again for already-added catalog id makes 0 store calls.
    view.update(vtc, |v, cx| v.add_market_entry("memory", cx));
    vtc.run_until_parked();
    assert_eq!(
        saved_forms_count(&store),
        1,
        "duplicate Add refused locally with 0 extra mcp_save calls"
    );
}

#[gpui::test]
fn mcp_market_brave_secret_required_masked_and_never_echoed(cx: &mut TestAppContext) {
    let (view, vtc, store) = mount_mcp_market(cx);
    click_selector(vtc, "mcp-tab-Market");

    // Filter to Brave first so its card sits at the top of the viewport.
    let search_entity = view.read_with(vtc, |v, _| v.mcp_market_inputs.search.clone());
    focus_entity(vtc, &search_entity);
    let wh0 = window_handle(vtc);
    vtc.cx.simulate_keystrokes(wh0, "b r a v e");
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(vtc.debug_bounds("mcp-market-card-brave-search").is_some());

    click_selector(vtc, "mcp-market-add-brave-search");
    assert!(vtc.debug_bounds("mcp-market-error").is_some());
    assert_eq!(
        saved_forms_count(&store),
        0,
        "blank required secret refuses before store.mcp_save"
    );

    let sec_entity = view
        .read_with(vtc, |v, _| {
            v.mcp_market_inputs
                .field_entity("brave-search", "BRAVE_API_KEY")
        })
        .unwrap_or_else(|| panic!("brave secret input entity exists"));
    focus_entity(vtc, &sec_entity);
    let wh = window_handle(vtc);
    vtc.cx
        .simulate_keystrokes(wh, "s e c r e t - b r a v e - 9 9");
    vtc.run_until_parked();
    draw_now(vtc);

    let typed = view.read_with(vtc, |v, _| {
        v.state
            .mcp
            .market
            .values_for_entry("brave-search")
            .get("BRAVE_API_KEY")
            .cloned()
            .unwrap_or_default()
    });
    assert_eq!(
        typed, "secret-brave-99",
        "real keystrokes into masked entity reach market field state"
    );

    click_selector(vtc, "mcp-market-add-brave-search");
    assert_eq!(saved_forms_count(&store), 1);
    let env_text = store
        .mcp_saved_forms
        .lock()
        .ok()
        .and_then(|s| s.last().map(|f| f.env_text.clone()))
        .unwrap_or_default();
    assert_eq!(env_text, "BRAVE_API_KEY=secret-brave-99");
    assert!(vtc.debug_bounds("mcp-market-added-brave-search").is_some());
    assert!(
        view.read_with(vtc, |v, _| v
            .state
            .mcp
            .market
            .values_for_entry("brave-search")
            .is_empty()),
        "secret draft cleared after successful add"
    );
    let notice = view.read_with(vtc, |v, _| {
        v.state.mcp.market.notice.clone().unwrap_or_default()
    });
    let error = view.read_with(vtc, |v, _| {
        v.state.mcp.market.error.clone().unwrap_or_default()
    });
    assert!(!notice.contains("secret-brave-99") && !error.contains("secret-brave-99"));
}

#[gpui::test]
fn mcp_market_filesystem_path_required_and_add_activates(cx: &mut TestAppContext) {
    let (view, vtc, store) = mount_mcp_market(cx);
    click_selector(vtc, "mcp-tab-Market");

    click_selector(vtc, "mcp-market-add-filesystem");
    assert!(vtc.debug_bounds("mcp-market-error").is_some());
    assert_eq!(saved_forms_count(&store), 0);

    let path_entity = view
        .read_with(vtc, |v, _| {
            v.mcp_market_inputs
                .field_entity("filesystem", MCP_PATH_ARG_KEY)
        })
        .unwrap_or_else(|| panic!("filesystem path input entity exists"));
    focus_entity(vtc, &path_entity);
    let wh = window_handle(vtc);
    vtc.cx.simulate_keystrokes(wh, "/ t m p");
    vtc.run_until_parked();

    click_selector(vtc, "mcp-market-add-filesystem");
    assert_eq!(saved_forms_count(&store), 1);
    let last = store
        .mcp_saved_forms
        .lock()
        .ok()
        .and_then(|s| s.last().cloned())
        .unwrap_or_else(|| panic!("saved draft present"));
    assert!(last.enabled, "valid path Add activates immediately");
    assert_eq!(
        last.args_text.lines().collect::<Vec<_>>(),
        vec!["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.mcp.market.tab),
        McpPageTab::Market
    );

    // After one-click active Add, the same button is Disable and turns the server off cleanly.
    click_selector(vtc, "mcp-market-enable-filesystem");
    let rows_after_disable = store.mcp_rows.lock().map(|r| r.clone()).unwrap_or_default();
    let fs_after = rows_after_disable
        .iter()
        .find(|r| r.name == "filesystem")
        .unwrap_or_else(|| panic!("filesystem row still present after Disable"));
    assert!(!fs_after.enabled, "Disable flips enabled=false");
    assert_eq!(fs_after.status_label, "Disabled");
}

#[gpui::test]
fn mcp_servers_card_shows_auth_hint_and_disable_toggle_on_loaded_rows(cx: &mut TestAppContext) {
    let mut needs_auth_row = crate::mcp_state::McpServerRowData {
        id: "srv-auth".to_string(),
        name: "github".to_string(),
        enabled: true,
        transport: tessari_chat_types::McpTransport::Http,
        url: Some("https://api.githubcopilot.com/mcp/".to_string()),
        auth_mode: tessari_chat_types::McpAuthMode::OAuth,
        status_label: "Needs auth".to_string(),
        status_line: "Needs auth".to_string(),
        ..Default::default()
    };
    needs_auth_row.url = Some("https://api.githubcopilot.com/mcp/".to_string());
    let (view, vtc, _store) = mount_mcp_market_with_rows(cx, vec![needs_auth_row]);
    assert!(
        vtc.debug_bounds("mcp-auth-hint-srv-auth").is_some(),
        "Needs auth hint rendered on Servers card"
    );
    // Toggle row off via existing set_mcp_enabled store action (Disable) and verify card updates.
    view.update(vtc, |v, cx| {
        v.set_mcp_enabled("srv-auth".to_string(), false, cx)
    });
    vtc.run_until_parked();
    draw_now(vtc);
    let enabled_now = view.read_with(vtc, |v, _| {
        v.state
            .mcp
            .servers
            .first()
            .map(|r| r.enabled)
            .unwrap_or(true)
    });
    assert!(
        !enabled_now,
        "Disable toggle turns loaded server off in store and UI rows"
    );
}

fn mount_mcp_market_with_rows(
    cx: &mut TestAppContext,
    rows: Vec<crate::mcp_state::McpServerRowData>,
) -> (Entity<RootView>, &mut VisualTestContext, Arc<FakeStore>) {
    cx.update(gpui_component::init);
    let store = Arc::new(FakeStore::default());
    if let Ok(mut m) = store.mcp_rows.lock() {
        *m = rows;
    }
    let (view, vtc) = cx.add_window_view({
        let s = store.clone();
        move |window, cx| RootView::new(s, window, cx)
    });
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Mcp), cx);
        v.refresh_mcp(cx);
    });
    vtc.simulate_resize(gpui::size(gpui::px(1600.0), gpui::px(3600.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc, store)
}

#[gpui::test]
fn mcp_market_add_buttons_recover_after_delete_and_stay_per_entry_during_add(
    cx: &mut TestAppContext,
) {
    let (view, vtc, store) = mount_mcp_market(cx);
    click_selector(vtc, "mcp-tab-Market");
    click_selector(vtc, "mcp-market-add-memory");
    assert_eq!(
        saved_forms_count(&store),
        1,
        "initial Market Add saved memory"
    );
    let mem_row_id = view
        .read_with(vtc, |v, _| {
            v.state
                .mcp
                .servers
                .iter()
                .find(|r| r.name == "memory")
                .map(|r| r.id.clone())
        })
        .expect("memory row saved");

    view.update(vtc, |v, cx| {
        v.request_mcp_delete(mem_row_id.clone(), cx);
        v.confirm_mcp_delete(cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        store
            .mcp_deleted_ids
            .lock()
            .map(|d| d.contains(&mem_row_id))
            .unwrap_or(false),
        "mcp_delete reached store"
    );
    assert!(
        !view.read_with(vtc, |v, _| v.state.mcp.busy),
        "page busy cleared after delete completes"
    );
    assert!(vtc.debug_bounds("mcp-market-add-memory").is_some());
    click_selector(vtc, "mcp-market-add-memory");
    assert_eq!(
        saved_forms_count(&store),
        2,
        "Add after delete dispatches a fresh mcp_save instead of early-returning on stuck busy"
    );

    view.update(vtc, |v, cx| {
        v.dispatch(
            Message::McpPage(crate::mcp_state::McpPageMsg::Market(
                crate::mcp_market::McpMarketMsg::AddStarted("notion".to_string()),
            )),
            cx,
        );
    });
    draw_now(vtc);
    assert!(view.read_with(vtc, |v, _| v.state.mcp.market.is_adding("notion")));
    click_selector(vtc, "mcp-market-add-cloudflare-docs");
    let names: Vec<String> = store
        .mcp_saved_forms
        .lock()
        .map(|s| s.iter().map(|f| f.name.clone()).collect())
        .unwrap_or_default();
    assert!(
        names.iter().any(|n| n == "cloudflare-docs"),
        "other card's Add stays clickable while notion is adding: {names:?}"
    );
}
