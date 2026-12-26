//! `StorageStore` bridge integration tests for Test connection and Fetch models.

use std::path::PathBuf;
use std::sync::Arc;

use futures::stream::{self, BoxStream};
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_infrastructure::models_discovery::ModelDiscovery;
use tessari_chat_infrastructure::server::ServerSettings;
use tessari_chat_storage::Storage;
use tessari_chat_types::{CloudModelOption, EngineId};
use tessari_chat_ui::cloud_state::{CloudProviderFormDraft, CloudTestStatus, CLOUD_UI_SECRET_MASK};
use tessari_chat_ui::views::ChatStore;

use crate::mcp_manager_http_fixture::{LHttpResp, LoopbackHttp};
use crate::store::{StorageServices, StorageStore};

const KEY: &str = "test-key-0001";

struct NoopEngine;

impl Engine for NoopEngine {
    fn stream_chat(
        &self,
        _request: ChatRequest,
    ) -> BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        Box::pin(stream::iter(vec![Ok(EngineEvent::Done)]))
    }
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

async fn make_store() -> (StorageStore, Storage, TempDirGuard) {
    let storage = Storage::in_memory()
        .await
        .unwrap_or_else(|e| panic!("in-memory storage failed: {e}"));
    let services = StorageServices {
        chats: storage.chats(),
        skills: storage.skills(),
        engines: storage.engines(),
        model_settings: storage.model_settings(),
        settings: storage.settings(),
        mcp_servers: storage.mcp_servers(),
        cloud_providers: storage.cloud_providers(),
    };
    let root = std::env::temp_dir().join(format!(
        "tessari-cloud-models-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or_default()
    ));
    let _ = std::fs::create_dir_all(&root);
    let store = StorageStore::new(
        services,
        root.join("engines"),
        Vec::new(),
        Arc::new(NoopEngine),
        EngineId::new("fake"),
        "fake".to_string(),
        ModelDiscovery::default(),
    );
    (store, storage, TempDirGuard(root))
}

fn preset_form(preset: &str, base_url: &str, key: &str) -> CloudProviderFormDraft {
    let mut form = CloudProviderFormDraft::for_preset(preset);
    form.base_url = base_url.to_string();
    form.api_key = key.to_string();
    form
}

async fn ok_or_panic<T>(r: std::result::Result<T, String>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("expected Ok, got Err({e})"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn storage_store_test_connection_uses_stored_key_when_form_blank_and_mutates_nothing() {
    let srv = LoopbackHttp::start(|req| {
        if req.path == "/v1/models" {
            LHttpResp::json(200, &serde_json::json!({"data":[{"id":"live-1"}]}))
        } else {
            LHttpResp::status_only(404)
        }
    });
    let (store, storage, _tmp) = make_store().await;
    let rows = ok_or_panic(
        store
            .cloud_save(preset_form("moonshot", &srv.url("/v1"), KEY))
            .await,
    )
    .await;
    assert_eq!(rows.len(), 1);
    let id = rows[0].id.clone();
    let seed = vec![CloudModelOption {
        id: "cached-m1".to_string(),
        label: "Cached".to_string(),
        context_length: Some(8192),
        owned_by: None,
        supports_images: None,
    }];
    storage
        .cloud_providers()
        .replace_models_cache(&id, seed.clone())
        .await
        .unwrap_or_else(|e| panic!("seed cache failed: {e}"));
    let before = storage
        .cloud_providers()
        .get_record(&id)
        .await
        .unwrap_or_else(|e| panic!("get_record: {e}"))
        .unwrap_or_else(|| panic!("record exists"));

    for form_key in [String::new(), CLOUD_UI_SECRET_MASK.to_string()] {
        let mut form = preset_form("moonshot", &srv.url("/v1"), &form_key);
        form.editing_id = Some(id.clone());
        let out = ok_or_panic(store.cloud_test_connection(form).await).await;
        assert_eq!(out.status, CloudTestStatus::Verified, "{out:?}");
        assert_eq!(out.status_text, "Key verified");
        assert!(!out.detail.contains(KEY));
        assert!(!format!("{out:?}").contains(KEY));
    }

    let reqs = srv.snapshot();
    assert_eq!(reqs.len(), 2);
    for r in &reqs {
        assert_eq!(r.method, "GET");
        assert_eq!(
            r.headers.get("authorization").map(String::as_str),
            Some("Bearer test-key-0001")
        );
    }

    // Own local Server port loop-guard: base pointing at our configured Server port is refused with 0 requests.
    let own_srv =
        LoopbackHttp::start(|_| LHttpResp::json(200, &serde_json::json!({"data":[{"id":"x"}]})));
    let own_port = own_srv.addr.port();
    storage
        .settings()
        .set::<ServerSettings>(
            "server_settings",
            &ServerSettings {
                port: own_port,
                ..ServerSettings::default()
            },
        )
        .await
        .unwrap_or_else(|e| panic!("set server_settings: {e}"));
    let own_form = preset_form("moonshot", &own_srv.url("/v1"), KEY);
    let own_err = store
        .cloud_test_connection(own_form)
        .await
        .expect_err("own server port must refuse");
    assert!(own_err.contains("validation"), "{own_err}");
    assert_eq!(
        own_srv.snapshot().len(),
        0,
        "own-Server loop guard must refuse before HTTP"
    );

    let after = storage
        .cloud_providers()
        .get_record(&id)
        .await
        .unwrap_or_else(|e| panic!("get_record: {e}"))
        .unwrap_or_else(|| panic!("record exists"));
    assert_eq!(after.models_cache, before.models_cache);
    assert_eq!(after.models_fetched_at_ms, before.models_fetched_at_ms);
    assert_eq!(after.updated_at_ms, before.updated_at_ms);
    assert_eq!(after.api_key, KEY);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn storage_store_fetch_models_success_updates_cache_and_timestamp() {
    let srv = LoopbackHttp::start(|_| {
        LHttpResp::json(
            200,
            &serde_json::json!({"data":[
                {"id":"live-a","context_length":262144,"owned_by":"org"},
                {"id":"live-b","name":"B Model"}
            ]}),
        )
    });
    let (store, storage, _tmp) = make_store().await;
    let rows = ok_or_panic(
        store
            .cloud_save(preset_form("moonshot", &srv.url("/v1"), KEY))
            .await,
    )
    .await;
    let id = rows[0].id.clone();

    let out = ok_or_panic(store.cloud_fetch_models(id.clone()).await).await;
    assert_eq!(out.model_count, 2);
    assert!(!out.pagination_truncated);
    assert_eq!(out.rows.len(), 1);
    assert_eq!(out.rows[0].models.len(), 2);
    assert!(out.rows[0].models_fetched_at_ms.is_some());
    assert!(!format!("{out:?}").contains(KEY));
    assert_eq!(srv.snapshot().len(), 1);
    assert_eq!(srv.snapshot()[0].path, "/v1/models");

    let rec = storage
        .cloud_providers()
        .get_record(&id)
        .await
        .unwrap_or_else(|e| panic!("get_record: {e}"))
        .unwrap_or_else(|| panic!("record exists"));
    assert_eq!(
        rec.models_cache
            .iter()
            .map(|m| m.id.as_str())
            .collect::<Vec<_>>(),
        vec!["live-a", "live-b"]
    );
    assert!(rec.models_fetched_at_ms.is_some());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn storage_store_failed_or_empty_fetch_never_wipes_saved_models_cache() {
    let mode = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let m = Arc::clone(&mode);
    let srv = LoopbackHttp::start(move |_| match m.load(std::sync::atomic::Ordering::SeqCst) {
        0 => LHttpResp::json(
            401,
            &serde_json::json!({"error":{"message":"unauthorized"}}),
        ),
        1 => LHttpResp::json(500, &serde_json::json!({"error":{"message":"boom"}})),
        2 => LHttpResp::Raw {
            status: 200,
            headers: vec![("Content-Type".to_string(), "application/json".to_string())],
            body: b"not-json {".to_vec(),
        },
        _ => LHttpResp::json(200, &serde_json::json!({"data":[]})),
    });
    let (store, storage, _tmp) = make_store().await;
    let rows = ok_or_panic(
        store
            .cloud_save(preset_form("moonshot", &srv.url("/v1"), KEY))
            .await,
    )
    .await;
    let id = rows[0].id.clone();
    storage
        .cloud_providers()
        .replace_models_cache(
            &id,
            vec![CloudModelOption {
                id: "m1".to_string(),
                label: "m1".to_string(),
                context_length: None,
                owned_by: None,
                supports_images: None,
            }],
        )
        .await
        .unwrap_or_else(|e| panic!("seed cache: {e}"));
    let seeded = storage
        .cloud_providers()
        .get_record(&id)
        .await
        .unwrap_or_else(|e| panic!("get_record: {e}"))
        .unwrap_or_else(|| panic!("record exists"));

    let prefixes = ["unauthorized", "unavailable", "malformed_response"];
    for (idx, prefix) in prefixes.iter().enumerate() {
        mode.store(idx, std::sync::atomic::Ordering::SeqCst);
        let err = store
            .cloud_fetch_models(id.clone())
            .await
            .expect_err("failed fetch returns Err");
        assert!(
            err.starts_with(prefix),
            "expected category prefix {prefix}, got: {err}"
        );
        assert!(!err.contains(KEY));
        let now = storage
            .cloud_providers()
            .get_record(&id)
            .await
            .unwrap_or_else(|e| panic!("get_record: {e}"))
            .unwrap_or_else(|| panic!("record exists"));
        assert_eq!(
            now.models_cache, seeded.models_cache,
            "cache wiped on failure {prefix}"
        );
        assert_eq!(now.models_fetched_at_ms, seeded.models_fetched_at_ms);
    }

    mode.store(3, std::sync::atomic::Ordering::SeqCst);
    let empty_out = ok_or_panic(store.cloud_fetch_models(id.clone()).await).await;
    assert!(
        empty_out.status_text.contains("kept existing model list"),
        "{}",
        empty_out.status_text
    );
    assert_eq!(
        empty_out.rows[0].models.len(),
        1,
        "existing cached model must still be listed"
    );
    let after_empty = storage
        .cloud_providers()
        .get_record(&id)
        .await
        .unwrap_or_else(|e| panic!("get_record: {e}"))
        .unwrap_or_else(|| panic!("record exists"));
    assert_eq!(after_empty.models_cache, seeded.models_cache);
    assert_eq!(
        after_empty.models_fetched_at_ms,
        seeded.models_fetched_at_ms
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn storage_store_fetch_models_redacts_key_in_bridge_error_string() {
    let srv = LoopbackHttp::start(|_| {
        LHttpResp::json(
            401,
            &serde_json::json!({"error":{"message": format!("token {KEY} rejected")}}),
        )
    });
    let (store, storage, _tmp) = make_store().await;
    let rows = ok_or_panic(
        store
            .cloud_save(preset_form("moonshot", &srv.url("/v1"), KEY))
            .await,
    )
    .await;
    let id = rows[0].id.clone();
    let err = store
        .cloud_fetch_models(id.clone())
        .await
        .expect_err("401 fetch fails");
    assert!(err.starts_with("unauthorized"), "{err}");
    assert!(!err.contains(KEY), "raw key in bridge error: {err}");
    assert!(!format!("{err:?}").contains(KEY));
    let rec = storage
        .cloud_providers()
        .get_record(&id)
        .await
        .unwrap_or_else(|e| panic!("get_record: {e}"))
        .unwrap_or_else(|| panic!("record exists"));
    assert!(rec.models_cache.is_empty());
    assert_eq!(rec.models_fetched_at_ms, None);
}
