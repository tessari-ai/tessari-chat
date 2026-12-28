//! GOAL-019 C04 durable storage tests for subscription presets and serde backward compatibility.

use std::collections::BTreeMap;

use tessari_chat_types::{CloudModelOption, CloudProviderDraft, ProtocolFamily};

use super::entity::{CloudProviderEntity, CLOUD_PROVIDER_SCHEMA_VERSION};

fn unwrap_ok<T, E: std::fmt::Display>(r: Result<T, E>) -> T {
    r.unwrap_or_else(|e| panic!("unexpected result error: {e}"))
}

#[tokio::test]
async fn test_c04_minimax_subscription_override_survives_create_update_and_reopen() {
    let dir =
        std::env::temp_dir().join(format!("tessari-cloud-sub-reopen-{}", uuid::Uuid::new_v4()));
    let id;
    let models = vec![CloudModelOption {
        id: "MiniMax-M4".to_string(),
        label: "MiniMax-M4 (M Plan)".to_string(),
        context_length: Some(524_288),
        owned_by: None,
        supports_images: None,
    }];
    {
        let storage = unwrap_ok(crate::Storage::open_tessarikv(&dir).await);
        let mut d = CloudProviderDraft::for_preset("minimax-subscription");
        d.api_key = "sk-cp-storage-test-key-0001".to_string();
        d.protocol_family = ProtocolFamily::OpenaiChatCompletions;
        d.base_url = "https://api.minimax.io/v1".to_string();
        d.supports_model_listing = true;
        d.custom_headers = BTreeMap::from([("X-Sub-Tag".to_string(), "mplan".to_string())]);
        d.models_cache = models.clone();
        let created = unwrap_ok(storage.cloud_providers().create(d).await);
        id = created.id.clone();
        assert_eq!(
            created.protocol_family,
            ProtocolFamily::OpenaiChatCompletions,
            "storage must preserve selected protocol family for override-capable subscription preset"
        );
        assert_eq!(created.base_url, "https://api.minimax.io/v1");
        drop(storage);
    }

    {
        let reopen_deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut tick = tokio::time::interval(std::time::Duration::from_millis(20));
        let storage2 = loop {
            tick.tick().await;
            match crate::Storage::open_tessarikv(&dir).await {
                Ok(s) => break s,
                Err(e) => {
                    let locked = e.to_string().contains("locked");
                    if !locked || tokio::time::Instant::now() >= reopen_deadline {
                        panic!("reopen storage failed: {e}");
                    }
                }
            }
        };
        let svc = storage2.cloud_providers();
        let rec = unwrap_ok(svc.get_record(&id).await).expect("reopened record present");
        assert_eq!(rec.preset_id, "minimax-subscription");
        assert_eq!(rec.protocol_family, ProtocolFamily::OpenaiChatCompletions);
        assert_eq!(rec.base_url, "https://api.minimax.io/v1");
        assert_eq!(rec.models_cache, models);
        assert_eq!(
            rec.custom_headers.get("X-Sub-Tag").map(String::as_str),
            Some("mplan")
        );
        assert_eq!(rec.api_key, "sk-cp-storage-test-key-0001");

        // Update via edit keeping masked key placeholder -> stored raw key retained.
        let mut edit_draft = CloudProviderDraft::for_preset("minimax-subscription");
        edit_draft.api_key = tessari_chat_types::CLOUD_SECRET_MASK.to_string();
        edit_draft.protocol_family = ProtocolFamily::AnthropicMessages;
        edit_draft.base_url = "https://api.minimax.io/anthropic/v1".to_string();
        edit_draft.models_cache = models.clone();
        let updated = unwrap_ok(svc.update(&id, edit_draft).await);
        assert_eq!(updated.protocol_family, ProtocolFamily::AnthropicMessages);
        let rec2 = unwrap_ok(svc.get_record(&id).await).expect("updated record");
        assert_eq!(rec2.api_key, "sk-cp-storage-test-key-0001");
        assert_eq!(rec2.protocol_family, ProtocolFamily::AnthropicMessages);

        // CloudProviderEntity serde roundtrip (CloudProviderRecord intentionally non-Serialize).
        let entity = CloudProviderEntity {
            id: rec2.id.clone(),
            preset_id: rec2.preset_id.clone(),
            display_name: rec2.display_name.clone(),
            base_url: rec2.base_url.clone(),
            api_key: rec2.api_key.clone(),
            enabled: rec2.enabled,
            protocol_family: rec2.protocol_family,
            supports_model_listing: rec2.supports_model_listing,
            models_cache: rec2.models_cache.clone(),
            models_fetched_at_ms: rec2.models_fetched_at_ms,
            custom_headers: rec2.custom_headers.clone(),
            settings_extra: rec2.settings_extra.clone(),
            schema_version: CLOUD_PROVIDER_SCHEMA_VERSION,
            created_at_ms: rec2.created_at_ms,
            updated_at_ms: rec2.updated_at_ms,
        };
        let json = serde_json::to_string(&entity).expect("serialize entity");
        let decoded: CloudProviderEntity = serde_json::from_str(&json).expect("deserialize entity");
        let rt = super::convert::to_record(decoded).expect("entity to record");
        assert_eq!(rt, rec2);

        // Pre-goal JSON fixture (subset of legacy fields; #[serde(default)] fills rest).
        let pre_goal_fixture = serde_json::json!({
            "id": "legacy-pre-goal-1",
            "preset_id": "openrouter",
            "display_name": "OpenRouter",
            "base_url": "https://openrouter.ai/api/v1",
            "api_key": "legacy-key"
        });
        let legacy: CloudProviderEntity =
            serde_json::from_value(pre_goal_fixture).expect("pre-goal JSON fixture deserializes");
        assert_eq!(legacy.preset_id, "openrouter");
        assert_eq!(
            legacy.protocol_family,
            ProtocolFamily::OpenaiChatCompletions
        );
        assert!(legacy.supports_model_listing);
        assert_eq!(legacy.schema_version, CLOUD_PROVIDER_SCHEMA_VERSION);
        drop(storage2);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_c04_non_listing_subscription_presets_seed_official_curated_models() {
    let storage = unwrap_ok(crate::Storage::in_memory().await);
    let svc = storage.cloud_providers();
    for (pid, first_model) in [
        ("qwen-subscription", "qwen3.7-plus"),
        ("volcengine-coding-subscription", "ark-code-latest"),
        ("mimo-subscription", "mimo-v2.6-pro"),
    ] {
        let mut d = CloudProviderDraft::for_preset(pid);
        d.api_key = "test-sub-key-1234".to_string();
        let v = unwrap_ok(svc.create(d).await);
        assert!(!v.supports_model_listing, "{pid} must keep listing=false");
        assert_eq!(v.protocol_family, ProtocolFamily::OpenaiChatCompletions);
        assert!(
            v.models_cache.iter().any(|m| m.id == first_model),
            "{pid} create must seed official curated model {first_model}, got {:?}",
            v.models_cache.iter().map(|m| &m.id).collect::<Vec<_>>()
        );
    }
}
