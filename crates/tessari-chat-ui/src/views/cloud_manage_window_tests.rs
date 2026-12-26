//! Headless GPUI window tests for Cloud providers management page.

use std::sync::Arc;

use gpui::{Bounds, Modifiers, TestAppContext, VisualTestContext};
use tessari_chat_types::{CloudModelOption, ProtocolFamily};

use crate::app::{Message, NavSection};
use crate::cloud_state::{CloudProviderRowData, CloudTestResultData, CloudTestStatus};
use crate::launch_cloud_reducer::{empty_state_kind, region_options};
use crate::launch_cloud_state::EmptyCloudKind;
use crate::views::test_store::FakeStore;
use crate::views::RootView;

pub(super) fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

pub(super) fn click_sel(vtc: &mut VisualTestContext, selector: &'static str) {
    let b: Bounds<gpui::Pixels> = vtc
        .debug_bounds(selector)
        .unwrap_or_else(|| panic!("expected selector {selector} rendered"));
    vtc.simulate_click(b.center(), Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
}

pub(super) fn mount_manage_launch(
    cx: &mut TestAppContext,
    store: Arc<FakeStore>,
) -> (gpui::Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::CloudProviders), cx);
    });
    vtc.simulate_resize(gpui::size(gpui::px(1600.0), gpui::px(3600.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

pub(super) fn sample_row(id: &str) -> CloudProviderRowData {
    CloudProviderRowData {
        id: id.to_string(),
        preset_id: "openrouter".to_string(),
        display_name: "OpenRouter".to_string(),
        base_url: "https://openrouter.ai/api/v1".to_string(),
        enabled: true,
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        models: vec![CloudModelOption {
            id: "cached-model-1".to_string(),
            label: "Cached Model 1".to_string(),
            context_length: Some(8192),
            owned_by: None,
            supports_images: None,
        }],
        models_fetched_at_ms: Some(1_700_000_000_000),
        has_api_key: true,
        api_key_mask: Some("****".to_string()),
        status_text: "Configured - not verified".to_string(),
        ..Default::default()
    }
}

pub(super) fn set_input(
    vtc: &mut VisualTestContext,
    entity: &gpui::Entity<gpui_component::input::InputState>,
    field: crate::launch_cloud_state::CloudField,
    value: &str,
    view: &gpui::Entity<RootView>,
) {
    vtc.update(|window, cx| {
        entity.update(cx, |s, cx| s.set_value(value.to_string(), window, cx));
    });
    view.update(vtc, |v, cx| {
        crate::launch_cloud_reducer::reduce_cloud(
            &mut v.cloud_ui,
            crate::launch_cloud_reducer::CloudUiMsg::FieldEdited(field, value.to_string()),
        );
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
}

#[gpui::test]
fn cloud_manage_open_lists_saved_cards_with_non_color_status_and_group_role(
    cx: &mut TestAppContext,
) {
    let store = Arc::new(FakeStore::default());
    store.cloud.seed_row(sample_row("r1"), "test-key-0001");
    let (view, vtc) = mount_manage_launch(cx, store);
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.nav),
        NavSection::CloudProviders
    );
    assert!(vtc.debug_bounds("cloud-manage-back").is_none());
    assert!(
        vtc.debug_bounds("cloud-card-r1").is_some(),
        "saved provider card rendered"
    );
    assert!(vtc.debug_bounds("cloud-edit-r1").is_some());
    assert!(vtc.debug_bounds("cloud-test-r1").is_some());
    assert!(vtc.debug_bounds("cloud-fetch-r1").is_some());
    assert!(vtc.debug_bounds("cloud-delete-r1").is_some());
    assert!(
        vtc.debug_bounds("cloud-manage-egress").is_some(),
        "egress notice on manage page"
    );
    assert_eq!(crate::app::sidebar_more_nav().len(), 5);
}

#[gpui::test]
fn cloud_manage_three_state_test_texts_and_failed_fetch_keeps_models(cx: &mut TestAppContext) {
    let store = Arc::new(FakeStore::default());
    store.cloud.seed_row(sample_row("r1"), "test-key-0001");
    {
        let mut q = store
            .cloud
            .test_results
            .lock()
            .unwrap_or_else(|e| panic!("{e}"));
        q.push_back(Ok(CloudTestResultData {
            status: CloudTestStatus::InvalidKey,
            status_text: "Key invalid".to_string(),
            detail: "rejected".to_string(),
        }));
        q.push_back(Ok(CloudTestResultData {
            status: CloudTestStatus::Unverified,
            status_text: "Not verified: provider rate limit hit (retry in a moment)".to_string(),
            detail: "429".to_string(),
        }));
    }
    {
        let mut q = store
            .cloud
            .fetch_results
            .lock()
            .unwrap_or_else(|e| panic!("{e}"));
        q.push_back(Err("network unreachable".to_string()));
    }
    let (view, vtc) = mount_manage_launch(cx, store);
    click_sel(vtc, "cloud-test-r1");
    assert_eq!(
        view.read_with(vtc, |v, _| v.cloud_ui.row_test_status.get("r1").cloned())
            .as_deref(),
        Some("Key invalid")
    );
    click_sel(vtc, "cloud-test-r1");
    assert_eq!(
        view.read_with(vtc, |v, _| v.cloud_ui.row_test_status.get("r1").cloned())
            .as_deref(),
        Some("Not verified: provider rate limit hit (retry in a moment)")
    );
    click_sel(vtc, "cloud-fetch-r1");
    assert_eq!(
        view.read_with(vtc, |v, _| v.cloud_ui.rows[0].models.len()),
        1,
        "cached models kept on failed fetch"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.cloud_ui.stale_models_rows.get("r1").cloned())
            .as_deref(),
        Some("Showing previously cached models")
    );
}

#[gpui::test]
fn cloud_manage_delete_inline_confirm_cancel_and_user_cleared_empty(cx: &mut TestAppContext) {
    let store = Arc::new(FakeStore::default());
    store.cloud.seed_row(sample_row("r1"), "test-key-0001");
    let check = Arc::clone(&store);
    let (view, vtc) = mount_manage_launch(cx, store);
    click_sel(vtc, "cloud-delete-r1");
    assert_eq!(
        view.read_with(vtc, |v, _| v.cloud_ui.confirm_delete_id.clone()),
        Some("r1".to_string())
    );
    click_sel(vtc, "cloud-cancel-delete-r1");
    assert_eq!(
        check
            .cloud
            .deleted_ids
            .lock()
            .unwrap_or_else(|e| panic!("{e}"))
            .len(),
        0
    );
    assert!(vtc.debug_bounds("cloud-card-r1").is_some());
    click_sel(vtc, "cloud-delete-r1");
    click_sel(vtc, "cloud-confirm-delete-r1");
    assert_eq!(
        check
            .cloud
            .deleted_ids
            .lock()
            .unwrap_or_else(|e| panic!("{e}"))
            .as_slice(),
        ["r1"]
    );
    assert!(view.read_with(vtc, |v, _| v.cloud_ui.rows.is_empty()));
    assert_eq!(
        empty_state_kind(&view.read_with(vtc, |v, _| v.cloud_ui.clone()), 0),
        Some(EmptyCloudKind::UserCleared)
    );
    assert!(vtc.debug_bounds("cloud-empty-add-btn").is_some());
}

#[gpui::test]
fn cloud_manage_openrouter_and_both_kimi_presets_distinct_urls_regions_and_curated(
    cx: &mut TestAppContext,
) {
    let (_view, vtc) = mount_manage_launch(cx, Arc::new(FakeStore::default()));
    click_sel(vtc, "cloud-preset-kimi-subscription");
    assert_eq!(
        _view.read_with(vtc, |v, cx| v
            .cloud_inputs
            .base_url
            .read(cx)
            .value()
            .to_string()),
        "https://api.kimi.ai/coding/v1"
    );
    assert!(
        vtc.debug_bounds("cloud-form-model-seed-0").is_some(),
        "curated model seeds visible"
    );
    assert!(
        vtc.debug_bounds("cloud-logo-kimi-subscription").is_some(),
        "Kimi logo rendered beside preset chip"
    );
    assert!(
        vtc.debug_bounds("cloud-family-openai").is_some()
            && vtc.debug_bounds("cloud-family-anthropic").is_some()
    );
    click_sel(vtc, "cloud-family-anthropic");
    assert_eq!(
        _view.read_with(vtc, |v, _| v.cloud_ui.form.protocol_family),
        ProtocolFamily::AnthropicMessages
    );
    click_sel(vtc, "cloud-family-openai");
    click_sel(vtc, "cloud-region-china");
    assert_eq!(
        _view.read_with(vtc, |v, _| v.cloud_ui.form.base_url.clone()),
        "https://api.kimi.com/coding/v1"
    );
    assert_eq!(
        region_options("kimi-subscription")[0].1,
        "https://api.kimi.ai/coding/v1"
    );

    click_sel(vtc, "cloud-preset-moonshot");
    assert_eq!(
        _view.read_with(vtc, |v, _| v.cloud_ui.form.base_url.clone()),
        "https://api.moonshot.ai/v1"
    );
    click_sel(vtc, "cloud-region-china");
    assert_eq!(
        _view.read_with(vtc, |v, _| v.cloud_ui.form.base_url.clone()),
        "https://api.moonshot.cn/v1"
    );
    click_sel(vtc, "cloud-preset-openrouter");
    assert_eq!(
        _view.read_with(vtc, |v, _| v.cloud_ui.form.base_url.clone()),
        "https://openrouter.ai/api/v1"
    );
}

#[gpui::test]
fn kimi_default_model_and_save_triggers_model_pull_without_extra_click(cx: &mut TestAppContext) {
    let store = Arc::new(FakeStore::default());
    let check = Arc::clone(&store);
    let (view, vtc) = mount_manage_launch(cx, store);
    click_sel(vtc, "cloud-preset-kimi-subscription");
    let key_entity = view.read_with(vtc, |v, _| v.cloud_inputs.api_key.clone());
    set_input(
        vtc,
        &key_entity,
        crate::launch_cloud_state::CloudField::ApiKey,
        "sk-kimi-sub-test-key-123",
        &view,
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.cloud_ui.form.base_url.clone()),
        "https://api.kimi.ai/coding/v1"
    );
    click_sel(vtc, "cloud-form-save");
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(
        check
            .cloud
            .saved_forms
            .lock()
            .unwrap_or_else(|e| panic!("{e}"))
            .len(),
        1
    );
    let fetches = check
        .cloud
        .fetch_ids
        .lock()
        .unwrap_or_else(|e| panic!("{e}"))
        .clone();
    assert_eq!(
        fetches.len(),
        1,
        "models are pulled automatically after saving provider"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.cloud_ui.model_id.clone()),
        "k3.2-flash"
    );
    assert_eq!(crate::app::sidebar_more_nav().len(), 5);
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.nav),
        NavSection::CloudProviders
    );
}
