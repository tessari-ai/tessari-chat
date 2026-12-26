//! Pure unit tests for Launch cloud reducer, form validation and status helpers.

use tessari_chat_types::ProtocolFamily;

use crate::cloud_state::{
    CloudFetchResultData, CloudProviderRowData, CloudTestResultData, CloudTestStatus,
};
use crate::launch_cloud_reducer::{
    api_key_label, cleartext_warning_for, empty_state_copy, empty_state_kind, models_cached_label,
    reduce_cloud, region_options, validate_form_for_save, CloudUiMsg,
};
use crate::launch_cloud_state::{
    card_padding_px, cloud_tab_transition_ms, CloudBusyKind, CloudField, EmptyCloudKind,
    LaunchCloudState, LaunchTab,
};

fn row(id: &str, preset: &str, name: &str) -> CloudProviderRowData {
    CloudProviderRowData {
        id: id.to_string(),
        preset_id: preset.to_string(),
        display_name: name.to_string(),
        base_url: "https://api.example.com/v1".to_string(),
        enabled: true,
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        models: vec![tessari_chat_types::CloudModelOption {
            id: "m-one".to_string(),
            label: "M One".to_string(),
            context_length: Some(4096),
            owned_by: None,
            supports_images: None,
        }],
        has_api_key: true,
        api_key_mask: Some("****".to_string()),
        status_text: "Configured - not verified".to_string(),
        ..Default::default()
    }
}

#[test]
fn launch_tab_default_is_local_model_and_dials_map_static_tokens() {
    assert_eq!(LaunchTab::default(), LaunchTab::LocalModel);
    let s = LaunchCloudState::default();
    assert_eq!(s.tab, LaunchTab::LocalModel);
    assert_eq!(s.model_id, "k3.2-flash");
    assert_eq!(cloud_tab_transition_ms(), 0);
    assert_eq!(card_padding_px(4.0), (16.0, 12.0));
}

#[test]
fn cloud_ui_msg_constants_do_not_leak_secret_and_egress_text_names_all_three() {
    let t = crate::cloud_state::data_egress_notice_text();
    assert!(t.contains("prompts") && t.contains("tool outputs") && t.contains("attached files"));
    let (vis, aria) = api_key_label("openrouter", "https://openrouter.ai/api/v1", false);
    assert!(vis.contains("required"), "{vis}");
    assert!(aria.contains("required"), "{aria}");
    assert!(!vis.contains("test-key") && !aria.contains("test-key"));
    let (vis_loop, _) = api_key_label("custom", "http://127.0.0.1:8099/v1", false);
    assert!(
        vis_loop.to_ascii_lowercase().contains("optional"),
        "{vis_loop}"
    );
}

#[test]
fn reducer_tab_switch_preserves_draft_and_close_form_focus_intent() {
    let mut s = LaunchCloudState::default();
    reduce_cloud(
        &mut s,
        CloudUiMsg::OpenAddForm("kimi-subscription".to_string()),
    );
    let draft_before = s.form.clone();
    assert!(s.form_open && s.form.preset_id == "kimi-subscription");
    reduce_cloud(&mut s, CloudUiMsg::SelectTab(LaunchTab::CloudProvider));
    assert_eq!(s.tab, LaunchTab::CloudProvider);
    assert!(s.form_open);
    assert_eq!(s.form, draft_before, "unsaved draft survives tab switch");
    reduce_cloud(&mut s, CloudUiMsg::CloseForm);
    assert!(!s.form_open);
    assert_eq!(
        s.focus_request,
        Some(crate::launch_cloud_state::FocusTarget::AddButton)
    );
}
#[test]
fn reducer_region_and_protocol_choice_update_form_and_invalidate_stale_seq() {
    let mut s = LaunchCloudState::default();
    reduce_cloud(
        &mut s,
        CloudUiMsg::OpenAddForm("kimi-subscription".to_string()),
    );
    let seq_before = s.op_seq;
    let opts = region_options("kimi-subscription");
    assert_eq!(opts.len(), 2);
    assert_eq!(opts[0].1, "https://api.kimi.ai/coding/v1");
    assert_eq!(opts[1].1, "https://api.kimi.com/coding/v1");
    reduce_cloud(
        &mut s,
        CloudUiMsg::SelectRegion {
            base_url: opts[1].1.to_string(),
        },
    );
    assert_eq!(s.form.base_url, "https://api.kimi.com/coding/v1");
    assert!(
        s.op_seq > seq_before,
        "region change invalidates in-flight form ops"
    );
    reduce_cloud(
        &mut s,
        CloudUiMsg::SelectProtocolFamily(ProtocolFamily::AnthropicMessages),
    );
    assert_eq!(s.form.protocol_family, ProtocolFamily::AnthropicMessages);
    let m_opts = region_options("moonshot");
    assert_eq!(m_opts[0].1, "https://api.moonshot.ai/v1");
    assert_eq!(m_opts[1].1, "https://api.moonshot.cn/v1");
}

#[test]
fn reducer_ignores_stale_test_and_fetch_results_by_operation_seq() {
    let mut s = LaunchCloudState {
        rows: vec![row("r1", "openrouter", "OpenRouter")],
        ..Default::default()
    };
    reduce_cloud(
        &mut s,
        CloudUiMsg::FetchStarted {
            seq: 10,
            row_id: "r1".to_string(),
        },
    );
    assert!(s.is_busy(CloudBusyKind::Fetch, "r1"));
    reduce_cloud(
        &mut s,
        CloudUiMsg::TestStarted {
            seq: 11,
            target: "r1".to_string(),
        },
    );
    let good = CloudTestResultData {
        status: CloudTestStatus::Verified,
        status_text: "Key verified".to_string(),
        detail: "ok".to_string(),
    };
    reduce_cloud(
        &mut s,
        CloudUiMsg::TestFinished {
            seq: 11,
            target: "r1".to_string(),
            result: Ok(good),
        },
    );
    assert_eq!(
        s.test_status.as_ref().map(|t| t.status_text.as_str()),
        Some("Key verified")
    );
    let stale_fetch = CloudFetchResultData {
        rows: vec![],
        model_count: 0,
        pagination_truncated: false,
        status_text: "STALE_SHOULD_NOT_APPLY".to_string(),
    };
    reduce_cloud(
        &mut s,
        CloudUiMsg::FetchFinished {
            seq: 10,
            row_id: "r1".to_string(),
            result: Ok(stale_fetch),
        },
    );
    assert_ne!(s.status_line.as_deref(), Some("STALE_SHOULD_NOT_APPLY"));
}

#[test]
fn reducer_failed_fetch_keeps_cached_models_and_sets_stale_note() {
    let mut s = LaunchCloudState {
        rows: vec![row("r1", "openrouter", "OpenRouter")],
        ..Default::default()
    };
    reduce_cloud(
        &mut s,
        CloudUiMsg::FetchStarted {
            seq: 20,
            row_id: "r1".to_string(),
        },
    );
    reduce_cloud(
        &mut s,
        CloudUiMsg::FetchFinished {
            seq: 20,
            row_id: "r1".to_string(),
            result: Err("rate limit".to_string()),
        },
    );
    assert_eq!(s.rows.len(), 1, "failed fetch never wipes cached rows");
    assert_eq!(s.rows[0].models.len(), 1);
    assert_eq!(
        s.stale_models_rows.get("r1").map(String::as_str),
        Some("Showing previously cached models")
    );
    assert!(!s.is_busy(CloudBusyKind::Fetch, "r1"));
    assert!(s.status_line.as_deref().unwrap_or("").contains("couldn"));
}

#[test]
fn reducer_save_success_closes_form_and_requests_followup_model_fetch() {
    let mut s = LaunchCloudState::default();
    reduce_cloud(&mut s, CloudUiMsg::OpenAddForm("openrouter".to_string()));
    reduce_cloud(&mut s, CloudUiMsg::SaveStarted { seq: 30 });
    let rows = vec![row("r9", "openrouter", "OpenRouter")];
    reduce_cloud(
        &mut s,
        CloudUiMsg::SaveFinished {
            seq: 30,
            result: Ok((rows, Some("r9".to_string()))),
        },
    );
    assert!(!s.form_open, "form closes on confirmed save");
    assert_eq!(s.rows.len(), 1);
    assert_eq!(s.rows[0].api_key_mask.as_deref(), Some("****"));
    assert!(s
        .status_line
        .as_deref()
        .unwrap_or("")
        .starts_with("Saved locally."));
}

#[test]
fn form_validation_refuses_blank_key_without_store_write_and_allows_mask_edit() {
    let mut s = LaunchCloudState::default();
    reduce_cloud(
        &mut s,
        CloudUiMsg::OpenAddForm("kimi-subscription".to_string()),
    );
    assert!(
        validate_form_for_save(&s).is_err(),
        "blank key on create must fail locally"
    );
    s.form.api_key = "test-key-0001".to_string();
    assert!(validate_form_for_save(&s).is_ok());
    let mut edit = LaunchCloudState::default();
    reduce_cloud(&mut edit, CloudUiMsg::OpenEditForm("r1".to_string()));
    edit.rows = vec![row("r1", "openrouter", "OpenRouter")];
    edit.form.api_key = String::new();
    assert!(
        validate_form_for_save(&edit).is_ok(),
        "blank key on edit keeps stored key"
    );
}

#[test]
fn cleartext_warning_and_empty_state_classifications_match_design() {
    assert!(cleartext_warning_for("http://example.com/v1").is_some());
    assert!(cleartext_warning_for("http://127.0.0.1:8080/v1").is_none());
    assert!(cleartext_warning_for("https://example.com/v1").is_none());

    let s = LaunchCloudState::default();
    assert_eq!(empty_state_kind(&s, 0), Some(EmptyCloudKind::FirstUse));
    let s_del = LaunchCloudState {
        last_deleted_name: Some("OpenRouter".to_string()),
        ..Default::default()
    };
    assert_eq!(
        empty_state_kind(&s_del, 0),
        Some(EmptyCloudKind::UserCleared)
    );
    let nr = empty_state_copy(EmptyCloudKind::UserCleared, "");
    assert!(nr.0.contains("removed") && nr.2.contains("Add"));

    let filter_s = LaunchCloudState {
        model_filter: "zzz-no-match".to_string(),
        ..Default::default()
    };
    assert_eq!(
        empty_state_kind(&filter_s, 0),
        Some(EmptyCloudKind::NoResults)
    );

    let perm_s = LaunchCloudState {
        test_status: Some(CloudTestResultData {
            status: CloudTestStatus::Unverified,
            status_text:
                "Not verified: access forbidden (check key permissions, budget limits or region)"
                    .to_string(),
            detail: "d".to_string(),
        }),
        ..Default::default()
    };
    assert_eq!(
        empty_state_kind(&perm_s, 0),
        Some(EmptyCloudKind::NoPermissions)
    );

    let err_s = LaunchCloudState {
        rows_error: Some("db unavailable".to_string()),
        ..Default::default()
    };
    assert_eq!(
        empty_state_kind(&err_s, 0),
        Some(EmptyCloudKind::ErrorEmpty)
    );

    assert_eq!(models_cached_label(1, true), "1 model cached");
    assert_eq!(models_cached_label(5, true), "5 models cached");
    assert!(models_cached_label(3, false).contains("curated"));
}

#[test]
fn cloud_busy_and_form_errors_clear_on_completion() {
    let mut s = LaunchCloudState::default();
    reduce_cloud(&mut s, CloudUiMsg::SaveStarted { seq: 40 });
    assert!(s.is_busy(CloudBusyKind::Save, "form"));
    reduce_cloud(
        &mut s,
        CloudUiMsg::SaveFinished {
            seq: 40,
            result: Err("API key is required".to_string()),
        },
    );
    assert!(
        !s.is_busy(CloudBusyKind::Save, "form"),
        "pending flag cleared on error"
    );
    assert!(
        s.form_error.is_some(),
        "inline form error rendered on failure"
    );
    let _ = CloudField::BaseUrl;
}
