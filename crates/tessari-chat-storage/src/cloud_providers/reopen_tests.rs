//! Durable reopen tests for `cloud_providers` on real TessariKV (temp dirs).

use super::tests::{openrouter_draft, unwrap_ok};
use tessari_chat_types::{CloudModelOption, CloudProviderDraft};

#[tokio::test]
async fn cloud_providers_tessarikv_reopen_round_trip_survives_drop_and_keeps_existing_domains() {
    let dir = std::env::temp_dir().join(format!("tessari-cloud-reopen-{}", uuid::Uuid::new_v4()));
    let id;
    let models = vec![CloudModelOption {
        id: "model/cached".to_string(),
        label: "Cached Model".to_string(),
        context_length: Some(32_768),
        owned_by: Some("vendor".to_string()),
        supports_images: None,
    }];
    {
        let storage = match crate::Storage::open_tessarikv(&dir).await {
            Ok(s) => s,
            Err(e) => panic!("open storage failed: {e}"),
        };
        let _chat = unwrap_ok(
            storage
                .chats()
                .create_chat(Some("pre-existing chat".to_string()), None)
                .await,
        );
        let mut d: CloudProviderDraft = openrouter_draft("Durable OR", "durable-key-1234");
        d.settings_extra =
            std::collections::BTreeMap::from([("note".to_string(), "saved extra".to_string())]);
        let created = unwrap_ok(storage.cloud_providers().create(d).await);
        id = created.id.clone();
        unwrap_ok(
            storage
                .cloud_providers()
                .replace_models_cache(&id, models.clone())
                .await,
        );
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
                        panic!("reopen storage failed (locked={locked}): {e}");
                    }
                }
            }
        };

        let svc = storage2.cloud_providers();
        let view = match unwrap_ok(svc.get(&id).await) {
            Some(v) => v,
            None => panic!("reopened row missing"),
        };
        assert_eq!(view.display_name, "Durable OR");
        assert_eq!(view.models_cache, models);
        assert!(view.models_fetched_at_ms.is_some());
        assert_eq!(view.api_key_mask.as_deref(), Some("****"));
        assert_eq!(
            view.settings_extra.get("note").map(String::as_str),
            Some("saved extra")
        );
        assert!(!format!("{view:?}").contains("durable-key-1234"));
        let rec = match unwrap_ok(svc.get_record(&id).await) {
            Some(r) => r,
            None => panic!("reopened record missing"),
        };
        assert_eq!(rec.api_key, "durable-key-1234");
        assert_eq!(
            rec.custom_headers.get("HTTP-Referer").map(String::as_str),
            Some("https://app.example")
        );

        // Existing domains and pre-existing rows still work with the new keyspace present.
        let chats = unwrap_ok(storage2.chats().list_chats().await);
        assert_eq!(chats.len(), 1, "existing chats keyspace intact");
        let _mcp = unwrap_ok(storage2.mcp_servers().list().await);
        drop(storage2);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
