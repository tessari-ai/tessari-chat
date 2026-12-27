//! W3 Settings Plugins management window tests (tabs, forms, actions, review, errors).

use std::sync::Arc;

use gpui::{point, px, size, Modifiers, TestAppContext, VisualTestContext};
use gpui_component::input::InputState;

use super::plugins_window_store::PluginsWindowStore;
use super::root::ChatStore;
use super::RootView;
use crate::app::{Message, NavSection, SettingsScreen};
use crate::plugin_state::{
    MarketplaceEntryItem, MarketplaceItem, PluginItem, PluginOverviewData, PluginsTab,
};
use crate::views::test_store;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn has_bounds(vtc: &mut VisualTestContext, selector: &str) -> bool {
    vtc.debug_bounds(Box::leak(selector.to_string().into_boxed_str()))
        .is_some()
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

fn set_input(vtc: &mut VisualTestContext, entity: &gpui::Entity<InputState>, value: &str) {
    let owned = value.to_string();
    vtc.update(|window, cx| {
        entity.update(cx, |s, cx| s.set_value(owned, window, cx));
    });
    vtc.run_until_parked();
    draw_now(vtc);
}

fn mount_plugins(
    cx: &mut TestAppContext,
    overview: PluginOverviewData,
) -> (
    gpui::Entity<RootView>,
    &mut VisualTestContext,
    Arc<PluginsWindowStore>,
) {
    cx.update(gpui_component::init);
    let chat = test_store::sample_chat(2);
    let store = Arc::new(PluginsWindowStore::new(chat, overview));
    let dyn_store: Arc<dyn ChatStore> = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1300.0), px(950.0)));
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Plugins), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc, store)
}

fn calls_of(store: &PluginsWindowStore) -> Vec<String> {
    store.calls.lock().map(|c| c.clone()).unwrap_or_default()
}

fn sample_plugin(id: &str, name: &str) -> PluginItem {
    PluginItem {
        id: id.to_string(),
        name: name.to_string(),
        display_name: name.to_string(),
        description: format!("Description of {name}"),
        version: "1.2.0".to_string(),
        origin: "git".to_string(),
        plugin_dir: format!("/tmp/plugins/{name}"),
        enabled: true,
        is_git: true,
        trust_command_hooks: false,
        pending_capability_review: false,
        skills_count: 3,
        commands_count: 2,
        mcp_servers_count: 1,
        declarative_hooks_count: 4,
        command_hooks_count: 2,
        skills_preview: vec![format!("{name}:skill-a"), format!("{name}:skill-b")],
        commands_preview: vec![format!("/{name}:cmd-a")],
        mcp_names: vec![format!("{name}:mcp-1")],
        ..Default::default()
    }
}

#[test]
fn pg2p_plugins_ui_tabs_and_three_install_forms_render() {
    let mut cx = TestAppContext::single();
    let (view, vtc, _store) = mount_plugins(&mut cx, PluginOverviewData::default());
    assert!(vtc.debug_bounds("settings-screen-description").is_some());
    for slug in ["installed", "marketplaces", "add"] {
        assert!(
            has_bounds(vtc, &format!("plugins-tab-{slug}")),
            "tab {slug} rendered"
        );
    }
    assert!(
        has_bounds(vtc, "plugin-empty-state"),
        "Installed tab empty state shown"
    );

    click_selector(vtc, "plugins-tab-add");
    assert_eq!(
        view.read_with(vtc, |v, _| v.plugins_tab),
        PluginsTab::AddPlugin,
        "Add plugin tab selected on click"
    );
    for sel in [
        "plugins-install-folder-btn",
        "plugins-install-folder-choose-btn",
        "plugins-install-folder-selected",
        "plugins-git-clone-btn",
        "plugins-git-url-input",
        "plugins-git-ref-input",
        "plugins-link-external-btn",
        "plugins-external-folder-choose-btn",
        "plugins-external-folder-selected",
        "plugins-home-drop-hint",
    ] {
        assert!(has_bounds(vtc, sel), "Add plugin control {sel} rendered");
    }

    click_selector(vtc, "plugins-tab-marketplaces");
    assert_eq!(
        view.read_with(vtc, |v, _| v.plugins_tab),
        PluginsTab::Marketplaces
    );
    assert!(has_bounds(vtc, "plugins-marketplace-input"));
    assert!(has_bounds(vtc, "plugins-add-marketplace-btn"));
    assert!(has_bounds(vtc, "marketplace-empty-state"));
}

#[test]
fn pg2p_plugins_ui_three_install_methods_and_marketplace_install_dispatch() {
    let mut cx = TestAppContext::single();
    let (view, vtc, store) = mount_plugins(&mut cx, PluginOverviewData::default());

    click_selector(vtc, "plugins-tab-add");
    click_selector(vtc, "plugins-install-folder-choose-btn");
    vtc.simulate_path_prompt_response(|_| {
        Some(vec![std::path::PathBuf::from("/tmp/source-plugin-folder")])
    });
    vtc.run_until_parked();
    click_selector(vtc, "plugins-install-folder-btn");
    vtc.run_until_parked();
    draw_now(vtc);
    let calls = calls_of(&store);
    assert!(
        calls
            .iter()
            .any(|c| c == "install_folder:/tmp/source-plugin-folder"),
        "folder copy install dispatched: {calls:?}"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.plugins_tab),
        PluginsTab::Installed,
        "after install switches to Installed tab"
    );
    assert!(
        has_bounds(vtc, "plugin-card-0"),
        "installed plugin card rendered"
    );

    click_selector(vtc, "plugins-tab-add");
    let git_url = view.read_with(vtc, |v, _| v.plugin_git_url_input.clone());
    let git_ref = view.read_with(vtc, |v, _| v.plugin_git_ref_input.clone());
    set_input(vtc, &git_url, "file:///tmp/origin-repo.git");
    set_input(vtc, &git_ref, "v1.2");
    click_selector(vtc, "plugins-git-clone-btn");
    vtc.run_until_parked();
    assert!(
        calls_of(&store)
            .iter()
            .any(|c| c == "install_git:file:///tmp/origin-repo.git:v1.2"),
        "git clone install dispatched"
    );

    click_selector(vtc, "plugins-tab-add");
    click_selector(vtc, "plugins-external-folder-choose-btn");
    vtc.simulate_path_prompt_response(|_| {
        Some(vec![std::path::PathBuf::from(
            "/opt/work/code/ai-agent-framework",
        )])
    });
    vtc.run_until_parked();
    click_selector(vtc, "plugins-link-external-btn");
    vtc.run_until_parked();
    assert!(
        calls_of(&store)
            .iter()
            .any(|c| c == "register_external:/opt/work/code/ai-agent-framework"),
        "external folder link dispatched"
    );

    click_selector(vtc, "plugins-tab-marketplaces");
    let mkt_input = view.read_with(vtc, |v, _| v.plugin_marketplace_input.clone());
    set_input(vtc, &mkt_input, "/tmp/local-marketplace");
    click_selector(vtc, "plugins-add-marketplace-btn");
    vtc.run_until_parked();
    assert!(
        calls_of(&store)
            .iter()
            .any(|c| c == "add_marketplace:/tmp/local-marketplace"),
        "add marketplace dispatched"
    );
}

#[test]
fn pg2p_plugins_ui_card_controls_and_review_flow_work() {
    let mut p1 = sample_plugin("git-1", "git-plug");
    p1.pending_capability_review = true;
    let mut cx = TestAppContext::single();
    let (view, vtc, store) = mount_plugins(
        &mut cx,
        PluginOverviewData {
            plugins: vec![p1],
            ..Default::default()
        },
    );

    for sel in [
        "plugin-card-0",
        "plugin-status-0",
        "plugin-counts-0",
        "plugin-toggle-0",
        "plugin-update-0",
        "plugin-trust-0",
        "plugin-remove-0",
        "plugin-review-warning-0",
        "plugin-apply-review-0",
        "plugin-badge-0",
    ] {
        assert!(has_bounds(vtc, sel), "plugin card control {sel} rendered");
    }

    click_selector(vtc, "plugin-apply-review-0");
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        calls_of(&store).iter().any(|c| c == "apply_review:git-1"),
        "apply review dispatched"
    );
    assert!(!view.read_with(vtc, |v, _| v.plugin_items[0].pending_capability_review));
    assert!(
        !has_bounds(vtc, "plugin-review-warning-0"),
        "review warning row hidden after apply"
    );

    click_selector(vtc, "plugin-trust-0");
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        view.read_with(vtc, |v, _| v.plugin_items[0].trust_command_hooks),
        "trust toggled on via card button"
    );

    click_selector(vtc, "plugin-toggle-0");
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        calls_of(&store)
            .iter()
            .any(|c| c == "set_enabled:git-1:false"),
        "disable dispatched"
    );
    assert!(!view.read_with(vtc, |v, _| v.plugin_items[0].enabled));

    click_selector(vtc, "plugin-update-0");
    vtc.run_until_parked();
    assert!(
        calls_of(&store).iter().any(|c| c == "update_git:git-1"),
        "git update dispatched"
    );

    click_selector(vtc, "plugin-remove-0");
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        calls_of(&store).iter().any(|c| c == "remove:git-1"),
        "remove dispatched"
    );
    assert!(view.read_with(vtc, |v, _| v.plugin_items.is_empty()));
    assert!(
        has_bounds(vtc, "plugin-empty-state"),
        "empty state visible after last plugin removed"
    );
}

#[test]
fn pg2p_plugins_ui_marketplace_entries_supported_and_unsupported() {
    let mkt = MarketplaceItem {
        name: "test-market".to_string(),
        description: "Marketplace desc".to_string(),
        local_root: "/tmp/test-market".to_string(),
        is_git: true,
        entries: vec![
            MarketplaceEntryItem {
                name: "good-entry".to_string(),
                description: "Good plugin".to_string(),
                version: "1.0.0".to_string(),
                source_label: "./good".to_string(),
                supported: true,
                unsupported_reason: None,
            },
            MarketplaceEntryItem {
                name: "npm-entry".to_string(),
                description: "Npm plugin".to_string(),
                version: "".to_string(),
                source_label: "npm".to_string(),
                supported: false,
                unsupported_reason: Some("unsupported marketplace source type: npm".to_string()),
            },
        ],
    };
    let mut cx = TestAppContext::single();
    let (_view, vtc, store) = mount_plugins(
        &mut cx,
        PluginOverviewData {
            marketplaces: vec![mkt],
            ..Default::default()
        },
    );

    click_selector(vtc, "plugins-tab-marketplaces");
    assert!(has_bounds(vtc, "market-card-0"));
    assert!(has_bounds(vtc, "market-update-0"));
    assert!(has_bounds(vtc, "market-remove-0"));
    assert!(
        has_bounds(vtc, "market-install-0-0"),
        "supported entry has Install button"
    );
    assert!(
        !has_bounds(vtc, "market-install-0-1"),
        "unsupported npm entry has NO Install button"
    );
    assert!(
        has_bounds(vtc, "market-unsupported-0-1"),
        "unsupported reason text rendered with selector"
    );

    click_selector(vtc, "market-install-0-0");
    vtc.run_until_parked();
    assert!(
        calls_of(&store)
            .iter()
            .any(|c| c == "market_install:test-market:good-entry"),
        "supported marketplace install dispatched"
    );

    click_selector(vtc, "plugins-tab-marketplaces");
    click_selector(vtc, "market-update-0");
    click_selector(vtc, "market-remove-0");
    let calls = calls_of(&store);
    assert!(
        calls.iter().any(|c| c == "update_marketplace:test-market"),
        "marketplace update dispatched: {calls:?}"
    );
    assert!(
        calls.iter().any(|c| c == "remove_marketplace:test-market"),
        "marketplace remove dispatched"
    );
}

#[test]
fn pg2p_plugins_ui_store_error_shown_as_non_color_error_banner() {
    let mut cx = TestAppContext::single();
    let (view, vtc, store) = mount_plugins(&mut cx, PluginOverviewData::default());
    store
        .fail_next
        .store(true, std::sync::atomic::Ordering::SeqCst);
    click_selector(vtc, "plugins-tab-add");
    click_selector(vtc, "plugins-install-folder-choose-btn");
    vtc.simulate_path_prompt_response(|_| Some(vec![std::path::PathBuf::from("/tmp/bad-plugin")]));
    vtc.run_until_parked();
    click_selector(vtc, "plugins-install-folder-btn");
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        view.read_with(vtc, |v, _| v.plugins_error.is_some()),
        "store Err lands in plugins_error"
    );
    assert!(
        has_bounds(vtc, "plugins-error-banner"),
        "non-color error banner visible on failure"
    );
}

#[test]
fn c12_marketplaces_tab_offers_folder_git_and_link_sources_like_add_tab() {
    let mut cx = TestAppContext::single();
    let (view, vtc, store) = mount_plugins(&mut cx, PluginOverviewData::default());
    vtc.simulate_resize(size(px(1400.0), px(2600.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    click_selector(&mut *vtc, "plugins-tab-marketplaces");

    // Marketplace add input stays, and all three source forms render even with 0 marketplaces.
    for sel in [
        "plugins-add-marketplace-btn",
        "plugins-install-folder-choose-btn",
        "plugins-install-folder-btn",
        "plugins-git-url-input",
        "plugins-git-clone-btn",
        "plugins-external-folder-choose-btn",
        "plugins-link-external-btn",
    ] {
        assert!(
            has_bounds(&mut *vtc, sel),
            "Marketplaces tab renders source selector {sel}"
        );
    }

    // 1. Copy folder via native picker path prompt -> install_folder store call and Installed overview.
    click_selector(&mut *vtc, "plugins-install-folder-choose-btn");
    vtc.simulate_path_prompt_response(|_| {
        Some(vec![std::path::PathBuf::from("/tmp/market-src-folder")])
    });
    vtc.run_until_parked();
    click_selector(&mut *vtc, "plugins-install-folder-btn");
    vtc.run_until_parked();
    assert!(
        calls_of(&store)
            .iter()
            .any(|c| c == "install_folder:/tmp/market-src-folder"),
        "Marketplaces copy-from-folder dispatched: {:?}",
        calls_of(&store)
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.plugins_tab),
        PluginsTab::Installed
    );

    // 2. Clone git repo via shared URL input -> install_git store call.
    click_selector(&mut *vtc, "plugins-tab-marketplaces");
    let git_url = view.read_with(vtc, |v, _| v.plugin_git_url_input.clone());
    set_input(&mut *vtc, &git_url, "file:///tmp/market-repo.git");
    click_selector(&mut *vtc, "plugins-git-clone-btn");
    vtc.run_until_parked();
    assert!(
        calls_of(&store)
            .iter()
            .any(|c| c == "install_git:file:///tmp/market-repo.git:"),
        "Marketplaces git clone dispatched: {:?}",
        calls_of(&store)
    );

    // 3. Link folder in place via picker prompt -> register_external store call.
    click_selector(&mut *vtc, "plugins-tab-marketplaces");
    click_selector(&mut *vtc, "plugins-external-folder-choose-btn");
    vtc.simulate_path_prompt_response(|_| {
        Some(vec![std::path::PathBuf::from("/tmp/market-link-folder")])
    });
    vtc.run_until_parked();
    click_selector(&mut *vtc, "plugins-link-external-btn");
    vtc.run_until_parked();
    assert!(
        calls_of(&store)
            .iter()
            .any(|c| c == "register_external:/tmp/market-link-folder"),
        "Marketplaces link-folder dispatched: {:?}",
        calls_of(&store)
    );
}
