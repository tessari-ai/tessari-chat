//! Headless window tests for the standalone Cloud providers page and select-only Launch tab.

use std::sync::Arc;

use gpui::{Bounds, Modifiers, TestAppContext, VisualTestContext};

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

fn kimi_row() -> CloudProviderRowData {
    let mut r = super::cloud_manage_window_tests::sample_row("kimi-1");
    r.preset_id = "kimi-subscription".to_string();
    r.display_name = "Kimi (Subscription / Kimi Code)".to_string();
    r.models = vec![tessari_chat_types::CloudModelOption {
        id: "k3.2-flash".to_string(),
        label: "K3.2 Flash".to_string(),
        context_length: Some(1_048_576),
        owned_by: None,
        supports_images: None,
    }];
    r
}

fn mount(
    cx: &mut TestAppContext,
    store: Arc<FakeStore>,
) -> (gpui::Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(gpui::size(gpui::px(1600.0), gpui::px(3600.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

#[gpui::test]
fn more_providers_item_navigates_to_standalone_cloud_page_and_closes_flyout(
    cx: &mut TestAppContext,
) {
    let store = Arc::new(FakeStore::default());
    store.cloud.seed_row(kimi_row(), "test-key-0001");
    let (view, vtc) = mount(cx, store);

    let nav = crate::app::sidebar_more_nav();
    assert_eq!(
        nav.len(),
        4,
        "More flyout has 4 items without Chats per C18"
    );
    let fourth = nav
        .get(3)
        .copied()
        .unwrap_or_else(|| panic!("4th More item missing"));
    assert_eq!(fourth.0, NavSection::CloudProviders);
    assert_eq!(fourth.1, "Providers");
    assert!(!fourth.2.is_empty() && !fourth.2.contains('\u{fe0f}'));

    click_sel(vtc, "bottom-nav-more");
    assert!(vtc.debug_bounds("more-item-Providers").is_some());
    click_sel(vtc, "more-item-Providers");

    assert_eq!(
        view.read_with(vtc, |v, _| v.state.nav),
        NavSection::CloudProviders
    );
    assert!(!view.read_with(vtc, |v, _| v.state.sidebar_more_open));
    assert!(vtc.debug_bounds("cloud-manage-scroll").is_some());
    assert!(vtc.debug_bounds("cloud-add-provider-btn").is_some());
    assert!(
        vtc.debug_bounds("cloud-manage-back").is_none(),
        "standalone Providers page must not render Back to launch"
    );
    assert!(vtc.debug_bounds("cloud-card-kimi-1").is_some());
    assert!(
        vtc.debug_bounds("active-model-scroll").is_none(),
        "Providers page renders on its own route, not inside Launch"
    );
}

#[gpui::test]
fn providers_page_opens_add_form_and_presets_on_its_own_route(cx: &mut TestAppContext) {
    let (view, vtc) = mount(cx, Arc::new(FakeStore::default()));
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::CloudProviders), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);

    assert_eq!(
        view.read_with(vtc, |v, _| v.state.nav),
        NavSection::CloudProviders
    );
    assert!(vtc.debug_bounds("cloud-manage-back").is_none());
    click_sel(vtc, "cloud-add-provider-btn");
    assert!(view.read_with(vtc, |v, _| v.cloud_ui.form_open));
    assert!(vtc.debug_bounds("cloud-form-save").is_some());
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.nav),
        NavSection::CloudProviders
    );

    click_sel(vtc, "cloud-preset-kimi-subscription");
    assert_eq!(
        view.read_with(vtc, |v, _| v.cloud_ui.form.base_url.clone()),
        "https://api.kimi.ai/coding/v1"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.nav),
        NavSection::CloudProviders
    );
}

#[gpui::test]
fn launch_cloud_tab_lists_only_saved_providers_model_and_connect(cx: &mut TestAppContext) {
    let store = Arc::new(FakeStore::default());
    store.cloud.seed_row(kimi_row(), "test-key-0001");
    let store_check = store.clone();
    let (view, vtc) = mount(cx, store);
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::ActiveModel), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    click_sel(vtc, "launch-tab-cloud");

    assert_eq!(
        view.read_with(vtc, |v, _| v.cloud_ui.tab),
        LaunchTab::CloudProvider
    );
    assert!(vtc.debug_bounds("cloud-launch-preset-openrouter").is_none());
    assert!(vtc
        .debug_bounds("cloud-launch-preset-kimi-subscription")
        .is_none());
    assert!(vtc.debug_bounds("cloud-launch-fetch").is_none());
    assert!(vtc.debug_bounds("cloud-launch-test").is_none());
    assert!(
        vtc.debug_bounds("cloud-form-save").is_none(),
        "provider creation form never renders inside Launch"
    );
    assert!(vtc.debug_bounds("cloud-launch-row-kimi-1").is_some());
    assert!(vtc.debug_bounds("cloud-connect-btn").is_some());
    assert!(vtc.debug_bounds("cloud-model-id-input").is_some());
    assert!(vtc.debug_bounds("cloud-egress-notice").is_some());

    click_sel(vtc, "cloud-launch-row-kimi-1");
    assert_eq!(
        view.read_with(vtc, |v, _| v.cloud_ui.selected_row_id.clone()),
        Some("kimi-1".to_string())
    );
    click_sel(vtc, "cloud-connect-btn");
    let calls = store_check
        .cloud
        .connect_calls
        .lock()
        .unwrap_or_else(|e| panic!("{e}"))
        .clone();
    assert_eq!(
        calls,
        vec![("kimi-1".to_string(), "k3.2-flash".to_string())]
    );
}

#[gpui::test]
fn launch_empty_state_and_manage_button_navigate_to_providers_page(cx: &mut TestAppContext) {
    let (view, vtc) = mount(cx, Arc::new(FakeStore::default()));
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::ActiveModel), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    click_sel(vtc, "launch-tab-cloud");

    assert!(vtc
        .debug_bounds("cloud-launch-open-providers-empty")
        .is_some());
    click_sel(vtc, "cloud-launch-open-providers-empty");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.nav),
        NavSection::CloudProviders
    );
    assert!(vtc.debug_bounds("cloud-add-provider-btn").is_some());

    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::ActiveModel), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    click_sel(vtc, "launch-tab-cloud");
    click_sel(vtc, "cloud-manage-open");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.nav),
        NavSection::CloudProviders
    );
    assert!(vtc.debug_bounds("cloud-manage-back").is_none());
    assert!(vtc.debug_bounds("cloud-add-provider-btn").is_some());
}

#[test]
fn source_guards_no_launch_manage_mode_and_no_preset_grid_in_launch() {
    let models_src = include_str!("models.rs");
    assert!(
        !models_src.contains("LaunchPageMode"),
        "Launch models.rs must not branch on LaunchPageMode"
    );
    let tab_src = include_str!("launch_cloud_tab.rs");
    assert!(
        !tab_src.contains("cloud-launch-preset-") && !tab_src.contains("cloud_open_add_for_launch"),
        "Launch cloud tab must not render preset-creation chips or open add forms"
    );
}
