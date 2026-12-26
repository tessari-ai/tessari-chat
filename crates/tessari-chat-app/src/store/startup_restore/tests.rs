use std::sync::Arc;

use serde_json::Value;
use tessari_chat_storage::Storage;
use tessari_chat_types::{CloudModelOption, CloudSelection};
use tessari_chat_ui::views::ChatStore;

use super::{
    clear_last_cloud_selection, complete_local_load_result, persist_last_cloud_selection,
    read_last_cloud_selection, startup_restore_plan, StartupRestoreAction,
};
use crate::cloud_engine_test_support::{make_store, ok_or_panic, sse_chunk, sse_reply_raw, KEY};
use crate::mcp_manager_http_fixture::LoopbackHttp;

fn sel() -> CloudSelection {
    CloudSelection {
        provider_id: "prov-1".to_string(),
        model_id: "model-a".to_string(),
    }
}

#[test]
fn startup_restore_plan_decision_pure() {
    assert_eq!(
        startup_restore_plan(None),
        StartupRestoreAction::KeepParamsOnly
    );
    assert_eq!(
        startup_restore_plan(Some(&CloudSelection {
            provider_id: "  p1 ".to_string(),
            model_id: " m1 ".to_string(),
        })),
        StartupRestoreAction::ReconnectCloud {
            provider_id: "p1".to_string(),
            model_id: "m1".to_string(),
        }
    );
    for bad in [
        CloudSelection {
            provider_id: "   ".to_string(),
            model_id: "m".to_string(),
        },
        CloudSelection {
            provider_id: "p".to_string(),
            model_id: "".to_string(),
        },
    ] {
        assert_eq!(
            startup_restore_plan(Some(&bad)),
            StartupRestoreAction::KeepParamsOnly
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn persist_and_clear_roundtrip_leaves_app_settings_untouched() {
    let storage = Storage::in_memory().await.expect("in_memory");
    let settings = storage.settings();
    settings
        .set(
            "app_settings",
            &serde_json::json!({"last_model_path": "/tmp/keep.gguf"}),
        )
        .await
        .expect("seed app_settings");
    assert_eq!(read_last_cloud_selection(&settings).await, None);

    persist_last_cloud_selection(&settings, &sel())
        .await
        .expect("persist");
    assert_eq!(
        read_last_cloud_selection(&settings).await,
        Some(sel()),
        "persisted selection read back"
    );

    clear_last_cloud_selection(&settings).await.expect("clear");
    assert_eq!(
        read_last_cloud_selection(&settings).await,
        None,
        "cleared selection reads None"
    );

    let app_json: Value = settings
        .get("app_settings")
        .await
        .expect("get app_settings")
        .expect("present");
    assert_eq!(
        app_json["last_model_path"],
        Value::from("/tmp/keep.gguf"),
        "app_settings / last_model_path never modified by selection memory"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn complete_local_load_result_clears_on_success_and_preserves_on_failure() {
    let storage = Storage::in_memory().await.expect("in_memory");
    let settings = storage.settings();

    persist_last_cloud_selection(&settings, &sel())
        .await
        .expect("seed 1");
    let ok_out = complete_local_load_result(&settings, Ok("local-label".to_string())).await;
    assert_eq!(ok_out.as_deref(), Ok("local-label"));
    assert_eq!(
        read_last_cloud_selection(&settings).await,
        None,
        "successful local load clears saved cloud selection"
    );

    persist_last_cloud_selection(&settings, &sel())
        .await
        .expect("seed 2");
    let err_out = complete_local_load_result(&settings, Err("no binary".to_string())).await;
    assert_eq!(err_out, Err("no binary".to_string()));
    assert_eq!(
        read_last_cloud_selection(&settings).await,
        Some(sel()),
        "failed local load keeps cloud restore memory"
    );
}

fn start_sse_server(text: &str) -> LoopbackHttp {
    let owned = text.to_string();
    LoopbackHttp::start(move |_| {
        sse_reply_raw(format!(
            "{}data: [DONE]\n\n",
            sse_chunk(&owned, Some("stop"))
        ))
    })
}

async fn seed_provider_with_model(
    store: &crate::StorageStore,
    storage: &Storage,
    base_url: &str,
    model_id: &str,
) -> String {
    let rows = ok_or_panic(
        store
            .cloud_save({
                let mut f =
                    tessari_chat_ui::cloud_state::CloudProviderFormDraft::for_preset("moonshot");
                f.base_url = base_url.to_string();
                f.api_key = KEY.to_string();
                f
            })
            .await,
    )
    .await;
    let id = rows[0].id.clone();
    storage
        .cloud_providers()
        .replace_models_cache(
            &id,
            vec![CloudModelOption {
                id: model_id.to_string(),
                label: model_id.to_string(),
                context_length: Some(262_144),
                owned_by: None,
                supports_images: None,
            }],
        )
        .await
        .expect("seed models cache");
    id
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cloud_connect_persists_selection_on_success_only_and_keeps_app_settings() {
    let srv = start_sse_server("OK_CLOUD");
    let (store, storage, _tmp) = make_store().await;
    let id = seed_provider_with_model(&store, &storage, &srv.url("/v1"), "kimi-cloud-w8").await;
    storage
        .settings()
        .set(
            "app_settings",
            &serde_json::json!({"last_model_path": "/tmp/local.gguf"}),
        )
        .await
        .expect("seed app_settings");
    let before: Value = storage
        .settings()
        .get("app_settings")
        .await
        .unwrap_or_else(|e| panic!("get before: {e}"))
        .unwrap_or(Value::Null);

    let label = ok_or_panic(
        store
            .cloud_connect(id.clone(), "  kimi-cloud-w8  ".to_string())
            .await,
    )
    .await;
    assert!(label.ends_with(" / kimi-cloud-w8"));
    assert_eq!(
        read_last_cloud_selection(&storage.settings()).await,
        Some(CloudSelection {
            provider_id: id,
            model_id: "kimi-cloud-w8".to_string()
        }),
        "successful cloud_connect persists provider_id + trimmed model_id"
    );

    let failed = store
        .cloud_connect(
            "nonexistent-provider-w8".to_string(),
            "other-model".to_string(),
        )
        .await;
    assert!(failed.is_err(), "unknown provider fails");
    assert_eq!(
        read_last_cloud_selection(&storage.settings())
            .await
            .map(|s| s.model_id),
        Some("kimi-cloud-w8".to_string()),
        "failed cloud_connect never overwrites previously saved selection"
    );
    let after: Value = storage
        .settings()
        .get("app_settings")
        .await
        .unwrap_or_else(|e| panic!("get after: {e}"))
        .unwrap_or(Value::Null);
    assert_eq!(
        before, after,
        "app_settings row untouched by selection persistence"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn restore_startup_engine_reconnects_cloud_and_streams_with_same_model() {
    let srv = start_sse_server("RESTORED_ENGINE_REPLY");
    let (store1, storage, tmp) = make_store().await;
    let id = seed_provider_with_model(&store1, &storage, &srv.url("/v1"), "kimi-cloud-w8").await;
    ok_or_panic(store1.cloud_connect(id, "kimi-cloud-w8".to_string()).await).await;

    let placeholder = Arc::new(tessari_chat_infrastructure::engines::EchoEngine::new(
        "PLACEHOLDER_INITIAL".to_string(),
    ));
    let store2 =
        crate::stream_error_survival_tests::build_store_with_engine(&tmp.0, &storage, placeholder);
    assert_eq!(
        store2.engine_label().await,
        "w1-fail-engine",
        "fresh store starts with constructor fixture label before restore"
    );

    let restored = store2.restore_startup_engine_impl().await;
    let (label, window) = match restored {
        Ok(Some(v)) => v,
        other => panic!("expected startup reconnect Ok(Some), got {other:?}"),
    };
    assert!(
        label.contains("kimi-cloud-w8"),
        "reconnected label names saved model: {label}"
    );
    assert_eq!(
        window,
        Some(262_144),
        "restored context window from model cache"
    );

    let chat = ok_or_panic(store2.create_chat(None).await).await;
    let stream = store2.stream_reply(
        chat.id(),
        "ping after restart".to_string(),
        Vec::new(),
        tessari_chat_ui::ComposerMode::Auto,
        Default::default(),
        None,
    );
    let events = tokio::time::timeout(
        std::time::Duration::from_secs(15),
        futures::StreamExt::collect::<Vec<_>>(stream),
    )
    .await
    .expect("restored engine stream finishes within timeout");
    let errs: Vec<String> = events
        .iter()
        .filter_map(|e| e.as_ref().err().cloned())
        .collect();
    assert!(
        errs.is_empty(),
        "no stream errors after reconnect: {errs:?}"
    );
    let reqs = srv.snapshot();
    assert_eq!(
        reqs.len(),
        1,
        "restored cloud engine sent real request to loopback endpoint"
    );
    let body: Value = serde_json::from_str(&reqs[0].raw_body).expect("parse outbound body json");
    assert_eq!(
        body.get("model").and_then(Value::as_str),
        Some("kimi-cloud-w8"),
        "restored engine bound to exact saved model id: {body}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn restore_startup_engine_absent_or_failed_selection_never_wipes_or_loads_local() {
    let storage = Storage::in_memory().await.expect("in_memory");
    let base = std::env::temp_dir().join(format!("w8-norestore-{}", std::process::id()));
    let placeholder = Arc::new(tessari_chat_infrastructure::engines::EchoEngine::new(
        "INITIAL_ECHO".to_string(),
    ));
    let store =
        crate::stream_error_survival_tests::build_store_with_engine(&base, &storage, placeholder);

    let none_out = store.restore_startup_engine_impl().await;
    assert_eq!(
        none_out,
        Ok(None),
        "no saved cloud selection -> KeepParamsOnly Ok(None)"
    );
    assert_eq!(
        store.engine_label().await,
        "w1-fail-engine",
        "active engine untouched when nothing to restore"
    );

    persist_last_cloud_selection(
        &storage.settings(),
        &CloudSelection {
            provider_id: "missing-provider-w8".to_string(),
            model_id: "ghost-model".to_string(),
        },
    )
    .await
    .expect("seed missing provider selection");
    let failed = store.restore_startup_engine_impl().await;
    assert!(failed.is_err(), "missing provider reconnect returns Err");
    assert_eq!(
        read_last_cloud_selection(&storage.settings())
            .await
            .map(|s| s.provider_id),
        Some("missing-provider-w8".to_string()),
        "failed startup reconnect never wipes saved selection"
    );
    assert_eq!(
        store.engine_label().await,
        "w1-fail-engine",
        "failed reconnect leaves active engine untouched"
    );
}
