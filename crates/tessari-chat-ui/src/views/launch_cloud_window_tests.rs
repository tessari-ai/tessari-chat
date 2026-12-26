//! Headless GPUI window tests for Launch Local/Cloud tabs and cloud connect flow.

use std::sync::Arc;

use gpui::{Bounds, Focusable, Modifiers, TestAppContext, VisualTestContext};

use crate::app::{Message, NavSection};
use crate::cloud_state::CloudProviderRowData;
use crate::launch_cloud_state::LaunchTab;
use crate::views::test_store::FakeStore;
use crate::views::RootView;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn click_sel(vtc: &mut VisualTestContext, selector: &'static str) {
    let b: Bounds<gpui::Pixels> = vtc
        .debug_bounds(selector)
        .unwrap_or_else(|| panic!("expected selector {selector} rendered"));
    vtc.simulate_click(b.center(), Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
}

fn mount_launch(
    cx: &mut TestAppContext,
    store: Arc<FakeStore>,
) -> (gpui::Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::ActiveModel), cx);
    });
    vtc.simulate_resize(gpui::size(gpui::px(1600.0), gpui::px(3600.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

fn seed_kimi_row() -> CloudProviderRowData {
    CloudProviderRowData {
        id: "kimi-1".to_string(),
        preset_id: "kimi-subscription".to_string(),
        display_name: "Kimi (Subscription / Kimi Code)".to_string(),
        base_url: "https://api.kimi.ai/coding/v1".to_string(),
        enabled: true,
        protocol_family: tessari_chat_types::ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        models: vec![
            tessari_chat_types::CloudModelOption {
                id: "k3.2-flash".to_string(),
                label: "K3.2 Flash".to_string(),
                context_length: Some(1_048_576),
                owned_by: None,
                supports_images: None,
            },
            tessari_chat_types::CloudModelOption {
                id: "k3.1-pro".to_string(),
                label: "K3.1 Pro".to_string(),
                context_length: Some(262_144),
                owned_by: None,
                supports_images: None,
            },
        ],
        models_fetched_at_ms: Some(1_700_000_000_000),
        has_api_key: true,
        api_key_mask: Some("****".to_string()),
        status_text: "Configured - not verified".to_string(),
        region_hint: "Subscription plan".to_string(),
        ..Default::default()
    }
}

#[test]
fn launch_tabs_use_plain_labels_and_server_tab_tokens() {
    assert_eq!(
        super::page_tabs::page_tab_label("Local model"),
        "Local model"
    );
    assert_eq!(
        super::page_tabs::page_tab_label("Cloud provider"),
        "Cloud provider"
    );
    assert!(!super::page_tabs::page_tab_label("Local model").contains('['));
    for theme in [crate::theme::Theme::dark(), crate::theme::Theme::light()] {
        let t = theme.colors;
        assert_eq!(
            super::page_tabs::page_tab_style(true, &theme),
            (gpui::FontWeight::BOLD, t.surface_hover, t.accent)
        );
        assert_eq!(
            super::page_tabs::page_tab_style(false, &theme),
            (gpui::FontWeight::NORMAL, t.surface_base, t.text_primary)
        );
    }
}

#[gpui::test]
fn launch_default_opens_local_model_tab_selected_and_renders_local_controls(
    cx: &mut TestAppContext,
) {
    let (view, vtc) = mount_launch(cx, Arc::new(FakeStore::default()));
    assert_eq!(
        view.read_with(vtc, |v, _| v.cloud_ui.tab),
        LaunchTab::LocalModel
    );
    assert!(
        vtc.debug_bounds("launch-tab-local").is_some(),
        "local tab button must render"
    );
    assert!(
        vtc.debug_bounds("launch-tab-cloud").is_some(),
        "cloud tab button must render"
    );
    assert!(
        vtc.debug_bounds("model-select-wrap").is_some(),
        "local model select visible by default"
    );
    assert!(
        vtc.debug_bounds("context-select-wrap").is_some(),
        "local context control visible"
    );
    assert!(
        vtc.debug_bounds("load-selected").is_some(),
        "local launch button visible"
    );
    assert!(vtc.debug_bounds("cloud-provider-panel").is_none());
}

#[gpui::test]
fn launch_click_cloud_tab_hides_local_controls_and_shows_cloud_panel_and_egress(
    cx: &mut TestAppContext,
) {
    let store = Arc::new(FakeStore::default());
    store
        .cloud
        .seed_row(seed_kimi_row(), "test-key-0001-secretvalue");
    let (view, vtc) = mount_launch(cx, store);
    click_sel(vtc, "launch-tab-cloud");
    assert_eq!(
        view.read_with(vtc, |v, _| v.cloud_ui.tab),
        LaunchTab::CloudProvider
    );
    assert!(
        vtc.debug_bounds("model-select-wrap").is_none(),
        "local model select hidden on cloud tab"
    );
    assert!(
        vtc.debug_bounds("load-selected").is_none(),
        "local launch button hidden on cloud tab"
    );
    assert!(vtc.debug_bounds("cloud-provider-panel").is_some());
    assert!(
        vtc.debug_bounds("cloud-egress-notice").is_some(),
        "egress notice rendered"
    );
    assert!(vtc.debug_bounds("cloud-launch-preset-openrouter").is_none());
    assert!(vtc
        .debug_bounds("cloud-launch-preset-kimi-subscription")
        .is_none());
    assert!(vtc.debug_bounds("cloud-launch-preset-moonshot").is_none());
    assert!(
        vtc.debug_bounds("cloud-logo-kimi-subscription").is_some(),
        "provider logo rendered on saved provider selector chip"
    );
    assert!(vtc.debug_bounds("cloud-connect-btn").is_some());
    click_sel(vtc, "launch-tab-local");
    assert_eq!(
        view.read_with(vtc, |v, _| v.cloud_ui.tab),
        LaunchTab::LocalModel
    );
    assert!(vtc.debug_bounds("model-select-wrap").is_some());
    assert!(vtc.debug_bounds("cloud-provider-panel").is_none());
}

#[gpui::test]
fn launch_more_flyout_has_five_items_including_providers() {
    assert_eq!(crate::app::sidebar_more_nav().len(), 5);
}

#[gpui::test]
fn launch_model_picker_and_connect_calls_bridge_and_updates_engine_label(cx: &mut TestAppContext) {
    let store = Arc::new(FakeStore::default());
    store.cloud.seed_row(seed_kimi_row(), "test-key-0001");
    let store_for_check = Arc::clone(&store);
    let (view, vtc) = mount_launch(cx, store);
    click_sel(vtc, "launch-tab-cloud");
    click_sel(vtc, "cloud-launch-row-kimi-1");
    assert!(
        vtc.debug_bounds("cloud-model-item-0").is_some(),
        "model picker row rendered"
    );
    click_sel(vtc, "cloud-model-item-0");
    assert_eq!(
        view.read_with(vtc, |v, _| v.cloud_ui.model_id.clone()),
        "k3.2-flash"
    );
    click_sel(vtc, "cloud-connect-btn");
    vtc.run_until_parked();
    draw_now(vtc);
    let calls = store_for_check
        .cloud
        .connect_calls
        .lock()
        .unwrap_or_else(|e| panic!("{e}"))
        .clone();
    assert_eq!(
        calls,
        vec![("kimi-1".to_string(), "k3.2-flash".to_string())]
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.engine_label.clone())
            .as_deref(),
        Some("Kimi (Subscription / Kimi Code) / k3.2-flash")
    );
}

#[gpui::test]
fn launch_cloud_tab_never_renders_raw_key_in_status_or_accessible_labels(cx: &mut TestAppContext) {
    let key = "sk-kimi-RAWKEY9999secret";
    let mut r = seed_kimi_row();
    r.status_text = "Configured - not verified".to_string();
    let store = Arc::new(FakeStore::default());
    store.cloud.seed_row(r, key);
    let (view, vtc) = mount_launch(cx, store);
    click_sel(vtc, "launch-tab-cloud");
    let texts = view.read_with(vtc, |v, _| {
        let mut all: Vec<String> = v
            .cloud_ui
            .rows
            .iter()
            .map(|r| format!("{} {} {}", r.status_text, r.display_name, r.base_url))
            .collect();
        if let Some(s) = &v.cloud_ui.status_line {
            all.push(s.clone());
        }
        all
    });
    for t in texts {
        assert!(!t.contains(key), "raw key leaked in row/status string: {t}");
    }
    assert!(!view
        .read_with(vtc, |v, _| format!("{:?}", v.cloud_ui.form))
        .contains(key));
}

#[gpui::test]
fn launch_narrower_window_keeps_tab_and_connect_buttons_inside_viewport(cx: &mut TestAppContext) {
    let store = Arc::new(FakeStore::default());
    store.cloud.seed_row(seed_kimi_row(), "test-key-0001");
    let (_view, vtc) = mount_launch(cx, store);
    click_sel(vtc, "launch-tab-cloud");
    click_sel(vtc, "cloud-launch-row-kimi-1");
    vtc.simulate_resize(gpui::size(gpui::px(1100.0), gpui::px(3600.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    for sel in ["launch-tab-cloud", "cloud-connect-btn"] {
        let b = vtc
            .debug_bounds(sel)
            .unwrap_or_else(|| panic!("{sel} missing at narrow width"));
        assert!(b.size.height > gpui::px(0.0), "{sel} has non-zero height");
        assert!(
            b.right() <= gpui::px(1100.0),
            "{sel} right edge {:?} exceeds 1100px viewport",
            b.right()
        );
        assert!(b.origin.x >= gpui::px(0.0));
    }
}

#[gpui::test]
fn launch_manage_navigates_to_providers_page_and_preserves_draft(cx: &mut TestAppContext) {
    let (view, vtc) = mount_launch(cx, Arc::new(FakeStore::default()));
    click_sel(vtc, "launch-tab-cloud");
    click_sel(vtc, "cloud-manage-open");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.nav),
        NavSection::CloudProviders
    );
    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.cloud_open_add_form("kimi-subscription".to_string(), window, cx)
        });
    });
    vtc.run_until_parked();
    draw_now(vtc);
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::ActiveModel), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(
        view.read_with(vtc, |v, _| v.cloud_ui.form.preset_id.clone()),
        "kimi-subscription"
    );
    assert!(vtc.debug_bounds("cloud-manage-open").is_some());
}
#[test]
fn launch_cloud_tabs_source_guard_uses_shared_page_tabs_and_no_block_on() {
    let src = include_str!("launch_cloud_tab.rs");
    assert_eq!(
        src.matches("super::page_tabs::page_tab_button(").count(),
        2,
        "both tabs must call shared page_tab_button"
    );
    assert!(!src.contains("block_on"), "UI view must never block_on");
    assert!(
        !src.contains("[*]") && !src.contains("[ ]"),
        "no bracket prefixes on tabs"
    );
    assert!(
        src.contains("provider_logo_bytes") || src.contains("logo_chip_button"),
        "preset chips carry provider logos"
    );
    let form_src = include_str!("cloud_provider_form.rs");
    assert!(
        !form_src.contains("block_on"),
        "form view must never block_on"
    );
    assert!(
        form_src.contains("InputContentType::Password"),
        "API key input must be password masked"
    );
}

#[gpui::test]
fn providers_page_add_form_focuses_api_key_field(cx: &mut TestAppContext) {
    let (view, vtc) = mount_launch(cx, Arc::new(FakeStore::default()));
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::CloudProviders), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    click_sel(vtc, "cloud-add-provider-btn");
    vtc.run_until_parked();
    draw_now(vtc);
    let ke = view.read_with(vtc, |v, _| v.cloud_inputs.api_key.clone());
    let kh = ke.read_with(vtc, |e, cx| e.focus_handle(cx));
    assert!(
        vtc.update(|w, _| kh.is_focused(w)),
        "opening Add form focuses the API key field"
    );
}
