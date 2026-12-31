//! Integration checks for store-level queue steering and owner-scoped background sync.

use serde_json::Value;
use tessari_chat_core::chats::Role;
use tessari_chat_infrastructure::tools::{JobRecord, JobRegistry, JobStatus};
use tessari_chat_ui::views::ChatStore;

use crate::cloud_engine_test_support::{make_store, ok_or_panic, sse_reply_raw, KEY};
use crate::mcp_manager_http_fixture::LoopbackHttp;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn queue_steering_store_stream_boundary_injects_text_and_non_user_notices() {
    use futures::StreamExt;
    let sse = r#"data: {"id":"q1","object":"chat.completion.chunk","created":1,"model":"k3.2-flash","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":null}]}

data: {"id":"q1","object":"chat.completion.chunk","created":1,"model":"k3.2-flash","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]

"#.to_string();
    let srv = LoopbackHttp::start(move |_| sse_reply_raw(sse.clone()));
    let (store, storage, _tmp) = make_store().await;
    let mut f =
        tessari_chat_ui::cloud_state::CloudProviderFormDraft::for_preset("kimi-subscription");
    f.base_url = srv.url("/v1");
    f.api_key = KEY.to_string();
    let rows = ok_or_panic(store.cloud_save(f).await).await;
    ok_or_panic(
        store
            .cloud_connect(rows[0].id.clone(), "k3.2-flash".to_string())
            .await,
    )
    .await;
    let chat = ok_or_panic(store.create_chat(None).await).await;

    store.enqueue_steer_text("STEERED-WIRE-MARKER-42");
    store.enqueue_steer_queue_command("/cmd-held-1");
    store.report_background_job_completion("bg-int-1", "completed", "BG-RESULT-MARKER-99");

    let errors = tokio::time::timeout(std::time::Duration::from_secs(15), async {
        let mut s = store.stream_reply(
            chat.id(),
            "ORIG-PROMPT-1".to_string(),
            Vec::new(),
            tessari_chat_ui::ComposerMode::ChatOnly,
            tessari_chat_ui::ComposerEffort::High,
            None,
        );
        let mut errs = Vec::new();
        while let Some(ev) = s.next().await {
            if let Err(e) = ev {
                errs.push(e);
            }
        }
        errs
    })
    .await
    .unwrap_or_else(|_| panic!("stream timed out"));
    assert!(errors.is_empty(), "stream errors: {errors:?}");

    let reqs: Vec<_> = srv
        .snapshot()
        .into_iter()
        .filter(|r| r.path.ends_with("/chat/completions"))
        .collect();
    assert!(!reqs.is_empty());
    let msgs = reqs[0]
        .json
        .get("messages")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("messages array"));
    fn role_of(m: &Value) -> &str {
        m.get("role").and_then(Value::as_str).unwrap_or("")
    }
    fn body_of(m: &Value) -> &str {
        m.get("content").and_then(Value::as_str).unwrap_or("")
    }
    let wire_user_texts: Vec<&str> = msgs
        .iter()
        .filter(|m| role_of(m) == "user")
        .map(body_of)
        .collect();
    assert_eq!(
        wire_user_texts
            .iter()
            .filter(|t| t.contains("STEERED-WIRE-MARKER-42"))
            .count(),
        1,
        "steered text reaches model exactly once: {wire_user_texts:?}"
    );
    assert_eq!(
        wire_user_texts
            .iter()
            .filter(|t| t.contains("ORIG-PROMPT-1"))
            .count(),
        1
    );
    assert!(
        wire_user_texts.iter().all(|t| !t.contains("/cmd-held-1")),
        "command never steered as user text"
    );
    let wire_sys: String = msgs
        .iter()
        .filter(|m| role_of(m) == "system")
        .map(body_of)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        wire_sys.contains("BG-RESULT-MARKER-99")
            || msgs
                .iter()
                .any(|m| body_of(m).contains("BG-RESULT-MARKER-99")),
        "background result reached model context on wire"
    );
    // part1.rs wire_history maps non-leading System rows to user role in place on wire (Strata rule);
    // OpenCode does the same with <background-result> XML: every wire carrier must keep the tag.
    let bg_carriers: Vec<&str> = msgs
        .iter()
        .map(body_of)
        .filter(|c| c.contains("BG-RESULT-MARKER-99"))
        .collect();
    assert!(
        !bg_carriers.is_empty(),
        "background completion visible in model request"
    );
    assert!(bg_carriers.iter().all(|c| c.contains("<background-result")), "every wire carrier wraps notice in explicit <background-result> XML tag (never bare user speech): {bg_carriers:?}");

    let stored = storage
        .chats()
        .get_chat(chat.id())
        .await
        .unwrap_or_else(|e| panic!("get chat: {e}"));
    let db_user: Vec<&str> = stored
        .messages()
        .iter()
        .filter(|m| m.role() == Role::User)
        .map(|m| m.content())
        .collect();
    assert_eq!(
        db_user
            .iter()
            .filter(|t| t.contains("STEERED-WIRE-MARKER-42"))
            .count(),
        1,
        "steered text stored as one user row, no duplicate turn"
    );
    assert!(
        db_user
            .iter()
            .all(|t| !t.contains("BG-RESULT-MARKER-99") && !t.contains("/cmd-held-1")),
        "background result never stored as user speech"
    );
    assert!(
        stored
            .messages()
            .iter()
            .any(|m| m.role() == Role::System && m.content().contains("BG-RESULT-MARKER-99")),
        "notice stored as non-user system row"
    );
    assert!(
        store.steer_queue_pending_count() >= 1,
        "queued command still held after turn"
    );
    let _ = store.pump_next_store_command(chat.id(), |raw| format!("ran {raw}"));
}

#[test]
fn queue_steering_owner_scoped_background_jobs_never_leak_across_owners() {
    let registry = JobRegistry::new();
    let mut rec_a = JobRecord::new("j-owner-a", "sleep a", Some("chat-A".to_string()));
    rec_a.pgid = None;
    let mut rec_b = JobRecord::new("j-owner-b", "sleep b", Some("chat-B".to_string()));
    rec_b.pgid = None;
    let rec_none = JobRecord::new("j-owner-none", "sleep n", None);
    registry.insert_job(rec_a);
    registry.insert_job(rec_b);
    registry.insert_job(rec_none);
    for id in ["j-owner-a", "j-owner-b", "j-owner-none"] {
        registry.settle_external(id, JobStatus::Completed, Some("done".to_string()));
    }

    let snap_a = registry.terminal_jobs_snapshot_for_owner("chat-A");
    let ids_a: Vec<&str> = snap_a.iter().map(|(id, _, _)| id.as_str()).collect();
    assert_eq!(ids_a, vec!["j-owner-a"], "chat-A must only see its own terminal background jobs, never chat-B or ownerless jobs (got {ids_a:?})");
    assert_eq!(
        registry.active_count(Some("chat-A")),
        0,
        "owner A active_count after completion is 0"
    );
}
