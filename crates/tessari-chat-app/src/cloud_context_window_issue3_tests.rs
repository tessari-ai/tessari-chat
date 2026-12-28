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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn kimi_k32_flash_without_modality_metadata_sends_image_pixels_on_wire() {
    use futures::StreamExt;
    let sse = concat!(
        "data: {\"id\":\"k1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"k3.2-flash\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}],\"usage\":null}\n\n",
        "data: {\"id\":\"k1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"k3.2-flash\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":null}\n\n",
        "data: [DONE]\n\n"
    )
    .to_string();
    let sse_clone = sse.clone();
    let srv = LoopbackHttp::start(move |_| sse_reply_raw(sse_clone.clone()));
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

    // Real Kimi /models row shape: context_length present, no modality fields.
    _storage
        .cloud_providers()
        .replace_models_cache(
            &id,
            vec![CloudModelOption {
                id: "k3.2-flash".to_string(),
                label: "k3.2-flash".to_string(),
                context_length: Some(1_048_576),
                owned_by: None,
                supports_images: None,
            }],
        )
        .await
        .unwrap_or_else(|e| panic!("seed models cache: {e}"));
    ok_or_panic(store.cloud_connect(id, "k3.2-flash".to_string()).await).await;

    let png_path =
        std::env::temp_dir().join(format!("tessari-kimi-img-test-{}.png", std::process::id()));
    std::fs::write(
        &png_path,
        [
            137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1,
            8, 6, 0, 0, 0, 31, 21, 196, 137, 0, 0, 0, 13, 73, 68, 65, 84, 120, 218, 99, 100, 248,
            207, 80, 15, 0, 3, 134, 1, 128, 90, 52, 125, 107, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66,
            96, 130,
        ],
    )
    .unwrap_or_else(|e| panic!("write png: {e}"));
    let path_str = png_path.to_string_lossy().into_owned();

    let chat = ok_or_panic(store.create_chat(None).await).await;
    let fut = async {
        let mut s = store.stream_reply(
            chat.id(),
            "What is in this image?".to_string(),
            vec![path_str.clone()],
            tessari_chat_ui::ComposerMode::ChatOnly,
            tessari_chat_ui::ComposerEffort::High,
            None,
        );
        let mut out = Vec::new();
        while let Some(ev) = s.next().await {
            out.push(ev);
            if out.len() > 100 {
                break;
            }
        }
        out
    };
    let events = tokio::time::timeout(std::time::Duration::from_secs(15), fut)
        .await
        .unwrap_or_else(|_| panic!("stream timed out"));
    let _ = std::fs::remove_file(&png_path);

    let errs: Vec<&String> = events.iter().filter_map(|e| e.as_ref().err()).collect();
    assert!(errs.is_empty(), "stream errors: {errs:?}");
    let reqs: Vec<_> = srv
        .snapshot()
        .into_iter()
        .filter(|r| r.path.ends_with("/chat/completions"))
        .collect();
    assert_eq!(reqs.len(), 1, "one chat completion HTTP request expected");
    let body = &reqs[0].json;
    let messages = body
        .get("messages")
        .and_then(|m| m.as_array())
        .cloned()
        .unwrap_or_default();
    let has_image_url_part = messages.iter().any(|m| {
        m.get("content")
            .and_then(|c| c.as_array())
            .map(|parts| {
                parts.iter().any(|p| {
                    p.get("type").and_then(|t| t.as_str()) == Some("image_url")
                        && p.get("image_url")
                            .and_then(|u| u.get("url"))
                            .and_then(|u| u.as_str())
                            .map(|u| u.starts_with("data:image/png;base64,"))
                            .unwrap_or(false)
                })
            })
            .unwrap_or(false)
    });
    assert!(
        has_image_url_part,
        "k3.2-flash must receive native image_url pixels on wire, got messages: {messages:?}"
    );
}
