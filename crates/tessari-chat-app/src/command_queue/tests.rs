//! Verifies chat bubble/DB keep raw `/command args` while model receives expanded body.

use serde_json::Value;
use tessari_chat_core::chats::Role;
use tessari_chat_ui::views::ChatStore;

use crate::cloud_engine_test_support::{make_store, ok_or_panic, sse_reply_raw, KEY};
use crate::mcp_manager_http_fixture::LoopbackHttp;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn queued_command_keeps_raw_user_message_in_db_and_expanded_body_in_model_wire() {
    use futures::StreamExt;

    let sse = concat!(
        "data: {\"id\":\"q1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"k3.2-flash\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"done\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"q1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"k3.2-flash\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n"
    )
    .to_string();
    let sse_clone = sse.clone();
    let srv = LoopbackHttp::start(move |_| sse_reply_raw(sse_clone.clone()));
    let (store, storage, _tmp) = make_store().await;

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
    ok_or_panic(
        store
            .cloud_connect(rows[0].id.clone(), "k3.2-flash".to_string())
            .await,
    )
    .await;

    let chat = ok_or_panic(store.create_chat(None).await).await;
    let raw_command = "/plugin:ship prod east".to_string();
    let expanded = "EXPANDED MARKER 9F2C7B
Deploy step body for model only"
        .to_string();

    let fut = async {
        let mut s = store.stream_reply(
            chat.id(),
            raw_command.clone(),
            Vec::new(),
            tessari_chat_ui::ComposerMode::ChatOnly,
            tessari_chat_ui::ComposerEffort::High,
            Some(("command /plugin:ship".to_string(), expanded.clone())),
        );
        let mut errors = Vec::new();
        while let Some(ev) = s.next().await {
            if let Err(e) = ev {
                errors.push(e);
            }
        }
        errors
    };
    let errors = tokio::time::timeout(std::time::Duration::from_secs(15), fut)
        .await
        .expect("stream finished within timeout");
    assert!(errors.is_empty(), "stream errors: {errors:?}");

    let stored = storage
        .chats()
        .get_chat(chat.id())
        .await
        .unwrap_or_else(|e| panic!("load stored chat: {e}"));
    let user_texts: Vec<&str> = stored
        .messages()
        .iter()
        .filter(|m| m.role() == Role::User)
        .map(|m| m.content())
        .collect();
    assert_eq!(
        user_texts,
        vec![raw_command.as_str()],
        "stored Role::User bubble content is ONLY the raw typed command"
    );
    assert!(
        stored
            .messages()
            .iter()
            .all(|m| !m.content().contains("EXPANDED MARKER 9F2C7B")),
        "expanded body is never persisted into chat messages"
    );

    let reqs: Vec<_> = srv
        .snapshot()
        .into_iter()
        .filter(|r| r.path.ends_with("/chat/completions"))
        .collect();
    assert!(
        !reqs.is_empty(),
        "at least one chat completion HTTP call recorded"
    );
    let msgs = reqs[0]
        .json
        .get("messages")
        .and_then(Value::as_array)
        .expect("messages array on wire");
    fn role_of(m: &Value) -> &str {
        m.get("role").and_then(Value::as_str).unwrap_or("")
    }
    let sys_joined: String = msgs
        .iter()
        .filter(|m| role_of(m) == "system")
        .map(|m| m.to_string())
        .collect();
    assert!(
        sys_joined.contains("EXPANDED MARKER 9F2C7B"),
        "expanded command body reaches model in system instruction text"
    );
    let user_msgs: Vec<&Value> = msgs.iter().filter(|m| role_of(m) == "user").collect();
    assert_eq!(
        user_msgs.len(),
        1,
        "one user message on wire: {user_msgs:?}"
    );
    assert!(
        user_msgs[0].to_string().contains("/plugin:ship prod east"),
        "wire user message carries raw command: {user_msgs:?}"
    );
    assert!(
        !user_msgs[0].to_string().contains("EXPANDED MARKER 9F2C7B"),
        "wire user message must NOT contain expanded body"
    );
}

#[test]
fn slash_command_enter_routing_busy_idle_and_local_only_table() {
    use tessari_chat_ui::commands::{
        classify_slash_enter_route, is_local_only_system_command, SlashEnterRoute,
    };
    use tessari_chat_ui::send_queue::SendQueue;

    assert!(!is_local_only_system_command("compact"));
    assert!(!is_local_only_system_command("bgv-autopilot"));

    let pred = |cmd: &str| cmd == "/local-test-only";
    // Table of (name, input, busy, expected route)
    let cases = [
        (
            "busy slash queues",
            "/cmd",
            true,
            SlashEnterRoute::EnqueueCommand,
        ),
        (
            "idle slash runs route",
            "/cmd",
            false,
            SlashEnterRoute::RunCommand,
        ),
        (
            "busy local-only handles locally",
            "/local-test-only",
            true,
            SlashEnterRoute::HandleLocalOnly,
        ),
        (
            "idle local-only handles locally",
            "/local-test-only",
            false,
            SlashEnterRoute::HandleLocalOnly,
        ),
        (
            "busy plain text is plain",
            "hello",
            true,
            SlashEnterRoute::PlainMessage,
        ),
        (
            "idle plain text is plain",
            "hello",
            false,
            SlashEnterRoute::PlainMessage,
        ),
    ];
    for (name, input, busy, expected) in cases {
        let got = classify_slash_enter_route(input, busy, &pred);
        assert_eq!(got, expected, "case {name}: route mismatch");

        // Simulate side effects of the chosen route against a real SendQueue and fake chat counter.
        let mut q = SendQueue::new();
        let chat = tessari_chat_types::ChatId::new();
        let mut chat_turns_started = 0u32;
        let mut local_handled = 0u32;
        let len_before = q.items(chat).len();
        match got {
            SlashEnterRoute::EnqueueCommand => {
                q.enqueue_command(chat, input.to_string(), Vec::new());
            }
            SlashEnterRoute::RunCommand => {
                chat_turns_started += 1;
            }
            SlashEnterRoute::HandleLocalOnly => {
                local_handled += 1;
            }
            SlashEnterRoute::PlainMessage => {
                chat_turns_started += 1;
            }
        }
        let len_after = q.items(chat).len();
        match expected {
            SlashEnterRoute::EnqueueCommand => {
                assert_eq!(len_after, len_before + 1, "case {name}: queue length +1");
                assert_eq!(chat_turns_started, 0, "case {name}: 0 immediate chat turns");
                assert_eq!(local_handled, 0);
            }
            SlashEnterRoute::RunCommand | SlashEnterRoute::PlainMessage => {
                assert_eq!(len_after, len_before, "case {name}: no queue growth");
                assert_eq!(chat_turns_started, 1);
                assert_eq!(local_handled, 0);
            }
            SlashEnterRoute::HandleLocalOnly => {
                assert_eq!(len_after, len_before, "case {name}: 0 queue additions");
                assert_eq!(chat_turns_started, 0, "case {name}: 0 chat sends");
                assert_eq!(local_handled, 1);
            }
        }
    }
}
