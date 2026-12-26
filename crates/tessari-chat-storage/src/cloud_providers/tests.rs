//! Tests for cloud providers domain CRUD, masking, Debug redaction and rules.

use std::collections::BTreeMap;

use tessari_chat_types::{CloudProviderDraft, ProtocolFamily, CLOUD_SECRET_MASK};

use super::entity::{CloudProviderEntity, CLOUD_PROVIDER_SCHEMA_VERSION};
use crate::Error;

pub(super) fn unwrap_ok<T>(r: crate::Result<T>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("unexpected storage error: {e}"),
    }
}

pub(super) fn expect_validation_err<T: std::fmt::Debug>(r: crate::Result<T>) -> String {
    match r {
        Err(Error::Validation(msg)) => msg,
        Err(other) => panic!("expected Error::Validation, got error variant: {other}"),
        Ok(v) => panic!("expected Error::Validation, got Ok: {v:?}"),
    }
}

pub(super) async fn test_service() -> super::service::CloudProvidersService {
    match crate::Storage::in_memory().await {
        Ok(s) => s.cloud_providers(),
        Err(e) => panic!("open in_memory storage failed: {e}"),
    }
}

pub(super) fn openrouter_draft(name: &str, key: &str) -> CloudProviderDraft {
    CloudProviderDraft {
        preset_id: "openrouter".to_string(),
        display_name: name.to_string(),
        base_url: "https://openrouter.ai/api/v1".to_string(),
        api_key: key.to_string(),
        enabled: true,
        custom_headers: BTreeMap::from([(
            "HTTP-Referer".to_string(),
            "https://app.example".to_string(),
        )]),
        ..CloudProviderDraft::for_preset("openrouter")
    }
}

fn all_view_strings(v: &super::service::CloudProviderView) -> String {
    format!("{v:?}")
}

#[tokio::test]
async fn cloud_providers_crud_create_update_list_sorted_masked_and_defaults() {
    let svc = test_service().await;
    let beta = unwrap_ok(
        svc.create(openrouter_draft("  Beta  ", "key-beta-111"))
            .await,
    );
    let alpha = unwrap_ok(svc.create(openrouter_draft("Alpha", "key-alpha-222")).await);
    assert_eq!(beta.display_name, "Beta");
    assert_eq!(beta.schema_version, CLOUD_PROVIDER_SCHEMA_VERSION);
    assert!(beta.has_api_key);
    assert_eq!(beta.api_key_mask.as_deref(), Some("****"));
    assert!(beta.enabled);
    assert_eq!(beta.base_url, "https://openrouter.ai/api/v1");
    assert_eq!(beta.protocol_family, ProtocolFamily::OpenaiChatCompletions);
    assert!(
        beta.models_cache.is_empty(),
        "openrouter has no curated seeds on create"
    );

    let listed = unwrap_ok(svc.list().await);
    assert_eq!(listed.len(), 2);
    assert_eq!(listed[0].id, alpha.id, "sorted by display_name ascending");
    assert_eq!(listed[1].id, beta.id);
    for row in &listed {
        assert!(!all_view_strings(row).contains("key-beta-111"));
        assert!(!all_view_strings(row).contains("key-alpha-222"));
    }

    let mut edit = openrouter_draft("Beta Renamed", "");
    edit.enabled = false;
    edit.settings_extra = BTreeMap::from([("custom_note".to_string(), "abc".to_string())]);
    let updated = unwrap_ok(svc.update(&beta.id, edit).await);
    assert_eq!(updated.display_name, "Beta Renamed");
    assert!(!updated.enabled);
    assert_eq!(updated.created_at_ms, beta.created_at_ms);
    assert!(updated.updated_at_ms >= beta.updated_at_ms);
    assert_eq!(
        updated
            .settings_extra
            .get("custom_note")
            .map(String::as_str),
        Some("abc")
    );
    let fetched = unwrap_ok(svc.get(&beta.id).await);
    assert_eq!(fetched, Some(updated));
    let rec = unwrap_ok(svc.get_record(&beta.id).await).unwrap_or_else(|| panic!("record missing"));
    assert_eq!(rec.api_key, "key-beta-111");
}

#[tokio::test]
async fn cloud_providers_validation_refuses_blank_name_unknown_preset_bad_url_and_reserved_headers()
{
    let svc = test_service().await;
    expect_validation_err(svc.create(openrouter_draft("   ", "key-ok-123")).await);

    let mut unknown = openrouter_draft("X", "key-ok-123");
    unknown.preset_id = "not-a-real-preset".to_string();
    expect_validation_err(svc.create(unknown).await);

    for bad_url in [
        "ftp://example.com/v1",
        "https://user:pass@example.com/v1",
        "https://example.com/v1?api_key=leak",
        "https://",
        "not a url",
    ] {
        let mut d = openrouter_draft("BadUrl", "key-ok-123");
        d.base_url = bad_url.to_string();
        expect_validation_err(svc.create(d).await);
    }

    for header in ["Authorization", "Host", "content-length", "bad header"] {
        let mut d = openrouter_draft("Hdr", "key-ok-123");
        d.custom_headers = BTreeMap::from([(header.to_string(), "v".to_string())]);
        expect_validation_err(svc.create(d).await);
    }

    let mut shadow = openrouter_draft("Shadow", "key-ok-123");
    shadow
        .settings_extra
        .insert("api-key".to_string(), "other".to_string());
    expect_validation_err(svc.create(shadow).await);
}

#[tokio::test]
async fn cloud_providers_blank_and_literal_mask_update_preserve_stored_key_and_mask_never_created()
{
    let svc = test_service().await;
    let created = unwrap_ok(
        svc.create(openrouter_draft("KeepKey", "stored-key-777"))
            .await,
    );
    for edit_key in ["", "   ", CLOUD_SECRET_MASK] {
        let mut d = openrouter_draft("KeepKey", edit_key);
        d.custom_headers =
            BTreeMap::from([("HTTP-Referer".to_string(), CLOUD_SECRET_MASK.to_string())]);
        let updated = unwrap_ok(svc.update(&created.id, d).await);
        assert_eq!(updated.api_key_mask.as_deref(), Some("****"));
        let rec = unwrap_ok(svc.get_record(&created.id).await)
            .unwrap_or_else(|| panic!("record missing"));
        assert_eq!(
            rec.api_key, "stored-key-777",
            "edit key {edit_key:?} must preserve"
        );
        assert_eq!(
            rec.custom_headers.get("HTTP-Referer").map(String::as_str),
            Some("https://app.example"),
            "masked header value preserves stored header"
        );
    }

    let replaced = unwrap_ok(
        svc.update(&created.id, openrouter_draft("KeepKey", "new-key-888"))
            .await,
    );
    assert!(replaced.has_api_key);
    let rec =
        unwrap_ok(svc.get_record(&created.id).await).unwrap_or_else(|| panic!("record missing"));
    assert_eq!(rec.api_key, "new-key-888");
}

#[tokio::test]
async fn cloud_providers_literal_mask_on_create_is_refused() {
    let svc = test_service().await;
    expect_validation_err(svc.create(openrouter_draft("MaskKey", "****")).await);
    let all = unwrap_ok(svc.list().await);
    assert!(all.is_empty(), "rejected create never writes a row");
}

#[tokio::test]
async fn cloud_providers_custom_loopback_allows_empty_key_and_non_loopback_refuses_empty_key() {
    let svc = test_service().await;
    let mut remote_custom = CloudProviderDraft::for_preset("custom");
    remote_custom.preset_id = "custom".to_string();
    remote_custom.display_name = "Custom remote".to_string();
    remote_custom.base_url = "https://llm-gateway.example.com/v1".to_string();
    remote_custom.api_key = String::new();
    expect_validation_err(svc.create(remote_custom).await);

    for loop_url in ["http://127.0.0.1:8080/v1", "http://localhost:11434/v1"] {
        let mut local_custom = CloudProviderDraft::for_preset("custom");
        local_custom.preset_id = "custom".to_string();
        local_custom.display_name = format!("Local {loop_url}");
        local_custom.base_url = loop_url.to_string();
        local_custom.api_key = String::new();
        let v = unwrap_ok(svc.create(local_custom).await);
        assert!(!v.has_api_key);
        assert_eq!(v.api_key_mask, None);
    }
}

#[tokio::test]
async fn cloud_providers_view_debug_and_draft_debug_never_leak_api_key_or_header_values() {
    let key = "super-secret-api-key-424242";
    let hdr_secret = "header-secret-919191";
    let entity = CloudProviderEntity {
        id: "row-1".to_string(),
        preset_id: "openrouter".to_string(),
        api_key: key.to_string(),
        custom_headers: BTreeMap::from([("X-Custom-Auth".to_string(), hdr_secret.to_string())]),
        ..CloudProviderEntity::default()
    };
    let entity_dbg = format!("{entity:?}");
    assert!(!entity_dbg.contains(key), "entity Debug leaked api_key");
    assert!(
        !entity_dbg.contains(hdr_secret),
        "entity Debug leaked header"
    );

    let draft_dbg = format!("{:?}", openrouter_draft("Dbg", key));
    assert!(!draft_dbg.contains(key), "draft Debug leaked api_key");

    let svc = test_service().await;
    let mut d = openrouter_draft("DbgRow", key);
    d.custom_headers = BTreeMap::from([("X-Custom-Auth".to_string(), hdr_secret.to_string())]);
    let view = unwrap_ok(svc.create(d).await);
    assert!(!format!("{view:?}").contains(key));
    assert!(!format!("{view:?}").contains(hdr_secret));
    assert_eq!(
        view.custom_headers.get("X-Custom-Auth").map(String::as_str),
        Some("****")
    );
    let rec = unwrap_ok(svc.get_record(&view.id).await).unwrap_or_else(|| panic!("record missing"));
    let rec_dbg = format!("{rec:?}");
    assert!(!rec_dbg.contains(key), "record Debug leaked api_key");
    assert!(!rec_dbg.contains(hdr_secret), "record Debug leaked header");
}

#[tokio::test]
async fn cloud_providers_error_messages_never_include_api_key_or_header_values() {
    let svc = test_service().await;
    let key = "secret-key-err-5555";
    let mut d = openrouter_draft("ErrTest", key);
    d.base_url = format!("https://user-{key}@example.com/v1");
    let err_msg = match svc.create(d).await {
        Err(Error::Validation(msg)) => msg,
        Err(other) => panic!("expected Error::Validation for userinfo URL, got {other}"),
        Ok(v) => panic!("expected validation error, got view {}", v.id),
    };
    assert!(
        !err_msg.contains(key),
        "error message leaked api key: {err_msg}"
    );
}

#[tokio::test]
async fn cloud_providers_curated_seeds_for_kimi_subscription_have_context_only_where_verified() {
    let svc = test_service().await;
    let mut d = CloudProviderDraft::for_preset("kimi-subscription");
    d.api_key = "kimi-sub-test-key".to_string();
    let v = unwrap_ok(svc.create(d).await);
    assert!(v.has_api_key);
    assert!(
        v.supports_model_listing,
        "models fetched live; curated seeds are initial defaults"
    );
    assert!(
        v.models_fetched_at_ms.is_none(),
        "curated seed is not a live fetch"
    );
    let ids: Vec<&str> = v.models_cache.iter().map(|m| m.id.as_str()).collect();
    for expected in [
        "k3.2-flash",
        "k3.1-pro",
        "k3.1-pro-highspeed",
        "k3",
        "k3-256k",
        "kimi-for-coding",
        "kimi-for-coding-highspeed",
    ] {
        assert!(ids.contains(&expected), "missing curated model {expected}");
    }
    for m in &v.models_cache {
        if m.id == "k3.1-pro-highspeed" {
            assert_eq!(
                m.context_length, None,
                "unverified context size never guessed"
            );
        }
        if m.id == "k3.2-flash" {
            assert_eq!(m.context_length, Some(1_048_576));
        }
        assert!(!m.label.is_empty());
    }
}

#[tokio::test]
async fn cloud_providers_replace_models_cache_and_update_preserve_cache_rules() {
    let svc = test_service().await;
    let created = unwrap_ok(
        svc.create(openrouter_draft("CacheRow", "key-cache-1"))
            .await,
    );
    let models = vec![
        tessari_chat_types::CloudModelOption {
            id: "m-b".to_string(),
            label: "M B".to_string(),
            context_length: Some(8192),
            owned_by: Some("org".to_string()),
            supports_images: None,
        },
        tessari_chat_types::CloudModelOption {
            id: "m-b".to_string(),
            label: "Duplicate ignored".to_string(),
            context_length: Some(1),
            owned_by: None,
            supports_images: None,
        },
        tessari_chat_types::CloudModelOption {
            id: "m-a".to_string(),
            label: "M A".to_string(),
            context_length: None,
            owned_by: None,
            supports_images: None,
        },
    ];
    let updated = unwrap_ok(svc.replace_models_cache(&created.id, models).await);
    assert_eq!(updated.models_cache.len(), 2);
    assert_eq!(updated.models_cache[0].id, "m-b", "first-seen order kept");
    assert_eq!(updated.models_cache[1].id, "m-a");
    assert!(updated.models_fetched_at_ms.is_some());

    let after_edit = unwrap_ok(
        svc.update(&created.id, openrouter_draft("CacheRow", "key-cache-2"))
            .await,
    );
    assert_eq!(
        after_edit.models_cache, updated.models_cache,
        "form edit never wipes models_cache"
    );
    assert_eq!(
        after_edit.models_fetched_at_ms,
        updated.models_fetched_at_ms
    );
}

#[tokio::test]
async fn cloud_providers_delete_is_idempotent_and_keeps_other_rows() {
    let svc = test_service().await;
    let a = unwrap_ok(svc.create(openrouter_draft("A", "k-a-1")).await);
    let b = unwrap_ok(svc.create(openrouter_draft("B", "k-b-1")).await);
    unwrap_ok(svc.delete(&a.id).await);
    unwrap_ok(svc.delete(&a.id).await);
    unwrap_ok(svc.delete("nonexistent-id").await);
    let rows = unwrap_ok(svc.list().await);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].id, b.id);
    assert_eq!(unwrap_ok(svc.get(&a.id).await), None);
}

#[tokio::test]
async fn cloud_providers_unknown_schema_version_refused_not_silently_reset() {
    use std::sync::Arc;
    use tessari_chat_constants::CLOUD_PROVIDERS_KEYSPACE;
    use tessarikv::DbOptions;

    let opts = match DbOptions::builder()
        .create_if_missing(true)
        .create_missing_keyspaces(true)
        .keyspace(CLOUD_PROVIDERS_KEYSPACE, super::keyspace_options())
        .build()
    {
        Ok(o) => o,
        Err(e) => panic!("build db options failed: {e}"),
    };
    let dir =
        std::env::temp_dir().join(format!("tessari-cloud-schema-ver-{}", uuid::Uuid::new_v4()));
    let db = match ::tessarikv::Db::open(&dir, opts).await {
        Ok(d) => Arc::new(d),
        Err(e) => panic!("open raw db failed: {e}"),
    };
    let repo = match super::tessarikv::TessariKvCloudProvidersRepository::new(db).await {
        Ok(r) => Arc::new(r),
        Err(e) => panic!("repo open failed: {e}"),
    };
    let future_row = CloudProviderEntity {
        id: "future-row".to_string(),
        preset_id: "openrouter".to_string(),
        display_name: "Future".to_string(),
        base_url: "https://openrouter.ai/api/v1".to_string(),
        schema_version: CLOUD_PROVIDER_SCHEMA_VERSION + 50,
        ..CloudProviderEntity::default()
    };
    unwrap_ok(super::repository::CloudProvidersRepository::save(&*repo, &future_row).await);
    let svc = super::service::CloudProvidersService::new(repo);
    expect_validation_err(svc.get("future-row").await);
    expect_validation_err(svc.list().await);
    drop(svc);
    let _ = std::fs::remove_dir_all(&dir);
}
