//! Full `stream_reply` tool-call round through a connected cloud OpenAI adapter.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use serde_json::{json, Value};
use tessari_chat_types::CloudModelOption;
use tessari_chat_ui::views::ChatStore;
use tessari_chat_ui::{ComposerEffort, ComposerMode};

use crate::mcp_manager_http_fixture::LoopbackHttp;

use super::cloud_engine_test_support::{make_store, ok_or_panic, sse_reply_raw, KEY};

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cloud_tool_round_executes_read_and_sends_bound_tool_result_back() {
    let counter = Arc::new(AtomicUsize::new(0));
    let c = Arc::clone(&counter);
    let srv = LoopbackHttp::start(move |_| {
        let n = c.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            let chunk1 = json!({
                "id": "r1", "object": "chat.completion.chunk", "created": 1, "model": "kimi-k2",
                "choices": [{"index": 0, "delta": {"tool_calls": [
                    {"index": 0, "id": "tc_read_1", "function": {"name": "read", "arguments": "{\"file_path\":\"a.txt\"}"}}
                ]}, "finish_reason": "tool_calls"}]
            });
            let body = format!("data: {chunk1}\n\ndata: [DONE]\n\n");
            sse_reply_raw(body)
        } else {
            let chunk2 = json!({
                "id": "r2", "object": "chat.completion.chunk", "created": 1, "model": "kimi-k2",
                "choices": [{"index": 0, "delta": {"content": "TOOL_ROUND_DONE"}, "finish_reason": "stop"}]
            });
            sse_reply_raw(format!("data: {chunk2}\n\ndata: [DONE]\n\n"))
        }
    });
    let (store, storage, tmp) = make_store().await;
    let work_dir = tmp.0.join("chat-work");
    std::fs::create_dir_all(&work_dir).unwrap_or_else(|e| panic!("mkdir work: {e}"));
    std::fs::write(work_dir.join("a.txt"), "DISK_MARKER_CONTENT_123\n")
        .unwrap_or_else(|e| panic!("write a.txt: {e}"));

    let rows = ok_or_panic(
        store
            .cloud_save({
                let mut f =
                    tessari_chat_ui::cloud_state::CloudProviderFormDraft::for_preset("moonshot");
                f.base_url = srv.url("/v1");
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
                id: "kimi-k2".to_string(),
                label: "k2".to_string(),
                context_length: Some(64000),
                owned_by: None,
                supports_images: None,
            }],
        )
        .await
        .unwrap_or_else(|e| panic!("seed cache: {e}"));
    let _ = ok_or_panic(store.cloud_connect(id, "kimi-k2".to_string()).await).await;

    let chat = ok_or_panic(store.create_chat(None).await).await;
    let chat_id = chat.id();
    ok_or_panic(
        store
            .set_chat_working_dir(chat_id, work_dir.to_string_lossy().into_owned())
            .await,
    )
    .await;

    let events = tokio::time::timeout(Duration::from_secs(25), async {
        let mut s = store.stream_reply(
            chat_id,
            "Read a.txt".to_string(),
            Vec::new(),
            ComposerMode::AskFirst,
            ComposerEffort::High,
            None,
        );
        let mut out = Vec::new();
        while let Some(ev) = s.next().await {
            out.push(ev);
        }
        out
    })
    .await
    .unwrap_or_else(|_| panic!("tool-round stream_reply timed out"));
    let errs: Vec<&String> = events.iter().filter_map(|e| e.as_ref().err()).collect();
    assert!(
        errs.is_empty(),
        "tool round must finish without stream errors: {errs:?}"
    );

    assert_eq!(
        srv.snapshot().len(),
        2,
        "exactly 2 chat POST rounds (tool round + final answer): counter={}",
        counter.load(Ordering::SeqCst)
    );
    let reqs = srv.snapshot();
    let b1: Value =
        serde_json::from_str(&reqs[0].raw_body).unwrap_or_else(|e| panic!("body1 json: {e}"));
    assert_eq!(b1.get("model").and_then(Value::as_str), Some("kimi-k2"));
    let tool_names: Vec<&str> = b1
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|t| {
            t.get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
        })
        .collect();
    assert!(
        tool_names.contains(&"read"),
        "read tool schema offered on wire: {tool_names:?}"
    );

    let b2: Value =
        serde_json::from_str(&reqs[1].raw_body).unwrap_or_else(|e| panic!("body2 json: {e}"));
    assert_eq!(b2.get("model").and_then(Value::as_str), Some("kimi-k2"));
    let msgs2 = b2
        .get("messages")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("messages2 array"));
    let assistant_tc = msgs2
        .iter()
        .find(|m| m.get("tool_calls").is_some())
        .unwrap_or_else(|| panic!("assistant tool_calls on round 2: {b2}"));
    let tc_id = assistant_tc
        .get("tool_calls")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(|c| c.get("id"))
        .and_then(Value::as_str)
        .unwrap_or("");
    assert_eq!(
        tc_id, "tc_read_1",
        "engine tool call id preserved on follow-up wire"
    );
    let tool_msg = msgs2
        .iter()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("tool"))
        .unwrap_or_else(|| panic!("role tool message on round 2: {b2}"));
    assert_eq!(
        tool_msg.get("tool_call_id").and_then(Value::as_str),
        Some("tc_read_1"),
        "tool_call_id bound to originating call"
    );
    let tc_content = tool_msg
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        tc_content.contains("DISK_MARKER_CONTENT_123"),
        "read tool result contains real file content: {tc_content}"
    );

    let saved = storage
        .chats()
        .get_chat(chat_id)
        .await
        .unwrap_or_else(|e| panic!("get chat: {e}"));
    let assistant_final: String = saved
        .messages()
        .iter()
        .filter(|m| m.role() == tessari_chat_core::chats::Role::Assistant)
        .map(|m| m.content())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        assistant_final.contains("TOOL_ROUND_DONE"),
        "final assistant answer persisted: {assistant_final}"
    );
}
