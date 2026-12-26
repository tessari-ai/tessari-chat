//! ISSUE-20261226-3 W9 store-level integration test: cloud_connect -> context_window
//! -> stream_reply loopback SSE usage round-trip with real StorageStore.

use serde_json::{json, Value};
use tessari_chat_types::CloudModelOption;

use crate::mcp_manager_http_fixture::LoopbackHttp;

use super::cloud_engine_test_support::{
    make_store, ok_or_panic, run_text_stream, sse_reply_raw, KEY,
};
use tessari_chat_ui::views::{ChatStore, StreamEvent};

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn issue3_cloud_connect_kimi_context_window_and_stream_usage_round_trip() {
    // Kimi-style stream without tool calls (ChatOnly mode) so a single HTTP round completes.
    let mut sse = String::new();
    for (delta, finish) in [
        (json!({"reasoning_content": "Plan step one. "}), Value::Null),
        (json!({"reasoning_content": "Plan step two."}), Value::Null),
        (json!({"content": "Done."}), Value::Null),
        (json!({}), Value::String("stop".to_string())),
    ] {
        sse.push_str(
            &format!("data: {}", json!({
                "id": "kimi-c1", "object": "chat.completion.chunk", "created": 1, "model": "k3.2-flash",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                "usage": null
            }))
        );
        sse.push_str("\n\n");
    }
    sse.push_str(&format!(
        "data: {}",
        json!({
            "id": "kimi-c1", "object": "chat.completion.chunk", "created": 1, "model": "k3.2-flash",
            "choices": [],
            "usage": {
                "prompt_tokens": 50_000,
                "completion_tokens": 93,
                "total_tokens": 50_093,
                "completion_tokens_details": {"reasoning_tokens": 71}
            }
        })
    ));
    sse.push_str("\n\ndata: [DONE]\n\n");

    let sse_for_handler = sse.clone();
    let srv = LoopbackHttp::start(move |_| sse_reply_raw(sse_for_handler.clone()));
    let (store, _storage, _tmp) = make_store().await;

    let rows = ok_or_panic(
        store
            .cloud_save({
                let mut f = tessari_chat_ui::cloud_state::CloudProviderFormDraft::for_preset(
                    "kimi-subscription",
                );
                f.base_url = srv.url("/v1");
                f.api_key = KEY.to_string();
                f
            })
            .await,
    )
    .await;
    let id = rows[0].id.clone();

    let label = ok_or_panic(
        store
            .cloud_connect(id.clone(), "k3.2-flash".to_string())
            .await,
    )
    .await;
    assert!(
        label.contains("k3.2-flash"),
        "cloud label includes model id: {label}"
    );

    // Curated seed for kimi-subscription k3.2-flash is 1_048_576 (verified on Kimi Code models doc).
    assert_eq!(
        store.context_window().await,
        Some(1_048_576),
        "cloud context_window() resolves curated k3.2-flash window"
    );

    // Live models_cache context_length overrides curated seed when present.
    _storage
        .cloud_providers()
        .replace_models_cache(
            &id,
            vec![CloudModelOption {
                id: "k3.2-flash".to_string(),
                label: "K3.2 Flash".to_string(),
                context_length: Some(524_288),
                owned_by: None,
                supports_images: None,
            }],
        )
        .await
        .unwrap_or_else(|e| panic!("seed models cache: {e}"));
    ok_or_panic(
        store
            .cloud_connect(id.clone(), "k3.2-flash".to_string())
            .await,
    )
    .await;
    assert_eq!(
        store.context_window().await,
        Some(524_288),
        "models_cache context_length takes precedence"
    );
    // Non-empty cache for a DIFFERENT model id: cache miss for k3.2-flash -> curated 1_048_576.
    _storage
        .cloud_providers()
        .replace_models_cache(
            &id,
            vec![CloudModelOption {
                id: "other-model".to_string(),
                label: "Other".to_string(),
                context_length: Some(262_144),
                owned_by: None,
                supports_images: None,
            }],
        )
        .await
        .unwrap_or_else(|e| panic!("seed other models cache: {e}"));
    ok_or_panic(
        store
            .cloud_connect(id.clone(), "k3.2-flash".to_string())
            .await,
    )
    .await;
    assert_eq!(
        store.context_window().await,
        Some(1_048_576),
        "cache miss for model id falls back to curated k3.2-flash window"
    );

    ok_or_panic(store.cloud_connect(id, "k3.2-flash".to_string()).await).await;
    let chat = ok_or_panic(store.create_chat(None).await).await;
    let events = run_text_stream(&store, chat.id(), "hello cloud").await;
    let errs: Vec<&String> = events.iter().filter_map(|e| e.as_ref().err()).collect();
    assert!(errs.is_empty(), "no stream errors: {errs:?}");

    let http_reqs: Vec<_> = srv
        .snapshot()
        .into_iter()
        .filter(|r| r.path.ends_with("/chat/completions"))
        .collect();
    assert_eq!(
        http_reqs.len(),
        1,
        "ChatOnly stream should make one HTTP chat completion request: {:?}",
        http_reqs.iter().map(|r| &r.path).collect::<Vec<_>>()
    );
    assert_eq!(
        http_reqs[0].json.get("stream_options").and_then(|s| s.get("include_usage")),
        Some(&json!(true)),
        "StorageStore::stream_reply cloud HTTP request must include stream_options.include_usage=true"
    );

    let usages: Vec<(u64, u64, u64)> = events
        .iter()
        .filter_map(|ev| match ev {
            Ok(StreamEvent::Usage {
                prompt_tokens,
                completion_tokens,
                reasoning_tokens,
            }) => Some((*prompt_tokens, *completion_tokens, *reasoning_tokens)),
            _ => None,
        })
        .collect();
    assert_eq!(
        usages,
        vec![(50_000, 93, 71)],
        "worker forwards per-round prompt/completion/reasoning usage once: {events:?}"
    );
}
