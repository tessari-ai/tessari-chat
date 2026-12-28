//! End-to-end chat loop integration tests for namespaced `mcp__` MCP tools
//! over a real loopback SSE OpenAI engine and real Python stdio MCP child servers.

#[path = "mcp_loop_common/mod.rs"]
mod common;

use common::{
    assert_wire_adjacency, make_env, read_events, text_turn, tool_content_for, tool_turn,
};
use futures::StreamExt;
use tessari_chat_core::chats::Role;
use tessari_chat_ui::views::{ChatStore, StreamEvent};
use tessari_chat_ui::{ComposerEffort, ComposerMode};

async fn wait_for_condition<F: Fn() -> bool>(cond: F) -> bool {
    let mut interval = tokio::time::interval(std::time::Duration::from_millis(20));
    let r = tokio::time::timeout(std::time::Duration::from_secs(8), async move {
        loop {
            if cond() {
                return true;
            }
            interval.tick().await;
        }
    })
    .await;
    r.unwrap_or(false)
}

fn count_tool_calls(log_path: &std::path::Path, name: &str) -> usize {
    read_events(log_path)
        .iter()
        .filter(|e| e["event"] == "tools_call" && e["tool_name"] == name)
        .count()
}

fn mcp_tool_names_on_wire(body: &serde_json::Value) -> Vec<String> {
    body.get("tools")
        .and_then(|v| v.as_array())
        .into_iter()
        .flatten()
        .filter_map(|t| t["function"]["name"].as_str().map(str::to_string))
        .filter(|n| n.starts_with("mcp__"))
        .collect()
}

fn builtin_tool_count_on_wire(body: &serde_json::Value) -> usize {
    body.get("tools")
        .and_then(|v| v.as_array())
        .into_iter()
        .flatten()
        .filter(|t| {
            !t["function"]["name"]
                .as_str()
                .unwrap_or("")
                .starts_with("mcp__")
        })
        .count()
}

#[tokio::test]
async fn mcp_loop_mode_matrix_offers_and_gates_with_wire_adjacency() {
    // 1. Chat only: refuses with exact Chat only text, 0 MCP on wire, 0 fixture calls, adjacency kept.
    {
        let env = make_env(
            vec![
                tool_turn("call_co", "mcp__mcp-e2e__echo", r#"{"text":"hi"}"#),
                text_turn("chat only done"),
            ],
            true,
        )
        .await;
        let stream = env.store.stream_reply(
            env.chat_id,
            "call echo".to_string(),
            Vec::new(),
            ComposerMode::ChatOnly,
            ComposerEffort::High,
            None,
        );
        let events = tokio::time::timeout(
            std::time::Duration::from_secs(25),
            stream.collect::<Vec<_>>(),
        )
        .await
        .unwrap_or_else(|_| panic!("ChatOnly stream timed out"));
        assert!(
            events.iter().all(Result::is_ok),
            "ChatOnly stream errors: {events:?}"
        );
        let bodies: Vec<serde_json::Value> = env.http.bodies.try_iter().collect();
        assert_eq!(
            bodies.len(),
            2,
            "ChatOnly expected 2 LLM rounds, got {}",
            bodies.len()
        );
        assert!(mcp_tool_names_on_wire(&bodies[0]).is_empty());
        assert_eq!(
            count_tool_calls(&env.log_path, "echo"),
            0,
            "fixture must get 0 echo calls in ChatOnly"
        );
        let content = tool_content_for(&bodies[1], "call_co");
        assert_eq!(
            content, "error: tools are disabled in Chat only mode",
            "ChatOnly refusal text: {content}"
        );
        assert_wire_adjacency(&bodies[1]);
        let _ = env.mgr.shutdown().await;
    }

    // 2. Read only: tool annotated readOnlyHint=true on server STILL refused as mutating; 0 MCP on wire; 24 built-ins.
    {
        let env = make_env(
            vec![
                tool_turn("call_ro", "mcp__mcp-e2e__ro_hint", "{}"),
                text_turn("read only done"),
            ],
            true,
        )
        .await;
        let stream = env.store.stream_reply(
            env.chat_id,
            "call ro hint".to_string(),
            Vec::new(),
            ComposerMode::ReadOnly,
            ComposerEffort::High,
            None,
        );
        let events = tokio::time::timeout(
            std::time::Duration::from_secs(25),
            stream.collect::<Vec<_>>(),
        )
        .await
        .unwrap_or_else(|_| panic!("ReadOnly stream timed out"));
        assert!(events.iter().all(Result::is_ok));
        let bodies: Vec<serde_json::Value> = env.http.bodies.try_iter().collect();
        assert_eq!(bodies.len(), 2);
        assert!(
            mcp_tool_names_on_wire(&bodies[0]).is_empty(),
            "ReadOnly must offer 0 MCP schemas"
        );
        assert_eq!(
            builtin_tool_count_on_wire(&bodies[0]),
            24,
            "built-in ReadOnly offer at 24"
        );
        assert_eq!(
            count_tool_calls(&env.log_path, "ro_hint"),
            0,
            "readOnlyHint must not bypass ReadOnly refusal"
        );
        let content = tool_content_for(&bodies[1], "call_ro");
        assert_eq!(
            content, "error: write tools are disabled in Read only mode",
            "ReadOnly refusal: {content}"
        );
        assert_wire_adjacency(&bodies[1]);
        let _ = env.mgr.shutdown().await;
    }

    // 3. Auto: executes original tool name (with '__' inside!) on enabled Connected server, untrusted frame, adjacency.
    {
        let env = make_env(
            vec![
                tool_turn("call_auto", "mcp__mcp-e2e__a__b", r#"{"value":7}"#),
                text_turn("auto summary"),
            ],
            true,
        )
        .await;
        let stream = env.store.stream_reply(
            env.chat_id,
            "run a__b with value 7".to_string(),
            Vec::new(),
            ComposerMode::Auto,
            ComposerEffort::High,
            None,
        );
        let events = tokio::time::timeout(
            std::time::Duration::from_secs(25),
            stream.collect::<Vec<_>>(),
        )
        .await
        .unwrap_or_else(|_| panic!("Auto stream timed out"));
        assert!(events.iter().all(Result::is_ok), "Auto events: {events:?}");
        let bodies: Vec<serde_json::Value> = env.http.bodies.try_iter().collect();
        assert_eq!(bodies.len(), 2);
        let offered = mcp_tool_names_on_wire(&bodies[0]);
        assert_eq!(
            offered.len(),
            4,
            "Auto offers AUTO_MCP_TOOL_BUDGET=4 MCP schemas (5 exist), got {offered:?}"
        );
        assert!(
            offered.contains(&"mcp__mcp-e2e__a__b".to_string()),
            "prompt-mentioned a__b offered: {offered:?}"
        );
        assert!(
            offered.iter().all(|n| n.starts_with("mcp__mcp-e2e__")),
            "disabled server mcp-disabled must not contribute tools"
        );
        // Auto native ceiling = AUTO_TURN_TOOL_BUDGET (13 content) + 1 tool_search meta.
        assert!(
            builtin_tool_count_on_wire(&bodies[0]) <= 14,
            "Auto built-in focus stays <=14 (13 content + tool_search meta)"
        );

        let calls: Vec<serde_json::Value> = read_events(&env.log_path)
            .into_iter()
            .filter(|e| e["event"] == "tools_call")
            .collect();
        assert_eq!(
            calls.len(),
            1,
            "exactly 1 tools/call reached fixture: {calls:?}"
        );
        assert_eq!(
            calls[0]["tool_name"], "a__b",
            "fixture must receive original tool name a__b, not wire name"
        );
        assert_eq!(calls[0]["args"]["value"], serde_json::json!(7));

        let content = tool_content_for(&bodies[1], "call_auto");
        assert!(
            content.starts_with("MCP tool result (untrusted external data"),
            "untrusted wrapper present: {}",
            &content[..content.len().min(120)]
        );
        assert!(
            content.contains("DUNDER:7"),
            "fixture output in model tool message: {content}"
        );
        assert_wire_adjacency(&bodies[1]);
        let _ = env.mgr.shutdown().await;
    }
}

#[tokio::test]
async fn mcp_loop_ask_first_offers_up_to_16_and_approval_allow_deny() {
    // Allow path
    {
        let env = make_env(
            vec![
                tool_turn("call_allow", "mcp__mcp-e2e__echo", r#"{"text":"allow-ok"}"#),
                text_turn("allow summary"),
            ],
            false,
        )
        .await;
        let mut stream = env.store.stream_reply(
            env.chat_id,
            "run echo".to_string(),
            Vec::new(),
            ComposerMode::AskFirst,
            ComposerEffort::High,
            None,
        );
        let mut approvals_seen = 0usize;
        loop {
            let next =
                tokio::time::timeout(std::time::Duration::from_secs(20), stream.next()).await;
            match next {
                Ok(Some(item)) => {
                    assert!(item.is_ok(), "stream item error: {item:?}");
                    if let Ok(StreamEvent::ToolApproval { name, .. }) = item {
                        assert!(
                            name.starts_with("mcp__"),
                            "approval card carries mcp__ wire name: {name}"
                        );
                        approvals_seen += 1;
                        env.store.resolve_tool_approval(true, false).await;
                    }
                }
                Ok(None) => break,
                Err(_) => panic!("AskFirst allow stream timed out waiting for event/approval"),
            }
        }
        assert_eq!(
            approvals_seen, 1,
            "AskFirst must prompt approval once for MCP tool"
        );
        assert_eq!(
            count_tool_calls(&env.log_path, "echo"),
            1,
            "approved MCP call executed on fixture"
        );
        let bodies: Vec<serde_json::Value> = env.http.bodies.try_iter().collect();
        assert_eq!(
            mcp_tool_names_on_wire(&bodies[0]).len(),
            5,
            "AskFirst offers all 5 fixture tools (<=16 cap)"
        );
        assert!(tool_content_for(&bodies[1], "call_allow").contains("ECHO:allow-ok"));
        assert_wire_adjacency(&bodies[1]);
        let _ = env.mgr.shutdown().await;
    }

    // Deny path
    {
        let env = make_env(
            vec![
                tool_turn("call_deny", "mcp__mcp-e2e__echo", r#"{"text":"deny-me"}"#),
                text_turn("deny summary"),
            ],
            false,
        )
        .await;
        let mut stream = env.store.stream_reply(
            env.chat_id,
            "run echo".to_string(),
            Vec::new(),
            ComposerMode::AskFirst,
            ComposerEffort::High,
            None,
        );
        loop {
            let next =
                tokio::time::timeout(std::time::Duration::from_secs(20), stream.next()).await;
            match next {
                Ok(Some(item)) => {
                    if let Ok(StreamEvent::ToolApproval { .. }) = item {
                        env.store.resolve_tool_approval(false, false).await;
                    }
                }
                Ok(None) => break,
                Err(_) => panic!("AskFirst deny stream timed out"),
            }
        }
        assert_eq!(
            count_tool_calls(&env.log_path, "echo"),
            0,
            "denied MCP call must never reach fixture"
        );
        let bodies: Vec<serde_json::Value> = env.http.bodies.try_iter().collect();
        let content = tool_content_for(&bodies[1], "call_deny");
        assert!(
            content.contains("not approved by the user"),
            "denial text bound to tool_call_id: {content}"
        );
        assert_wire_adjacency(&bodies[1]);
        let _ = env.mgr.shutdown().await;
    }
}

#[tokio::test]
async fn mcp_loop_cancel_during_hang_sends_stdio_cancel_and_preserves_next_turn_adjacency() {
    let env = make_env(
        vec![
            tool_turn("call_hang_1", "mcp__mcp-e2e__hang", "{}"),
            text_turn("After stop clean"),
        ],
        false,
    )
    .await;

    let stream = env.store.stream_reply(
        env.chat_id,
        "run hang".to_string(),
        Vec::new(),
        ComposerMode::Auto,
        ComposerEffort::High,
        None,
    );
    let collector = tokio::spawn(async move { stream.collect::<Vec<_>>().await });

    let log_path = env.log_path.clone();
    let saw_hang = wait_for_condition(|| count_tool_calls(&log_path, "hang") >= 1).await;
    assert!(
        saw_hang,
        "fixture must receive hanging tools/call before Stop"
    );

    let hang_rid = read_events(&env.log_path)
        .into_iter()
        .find(|e| e["event"] == "tools_call" && e["tool_name"] == "hang")
        .map(|e| e["rid"].clone())
        .unwrap_or(serde_json::Value::Null);
    assert!(!hang_rid.is_null(), "captured fixture JSON-RPC request id");

    env.store.cancel_reply();

    let collected = tokio::time::timeout(std::time::Duration::from_secs(12), collector)
        .await
        .unwrap_or_else(|_| panic!("turn 1 must finish promptly after cancel_reply()"))
        .unwrap_or_else(|e| panic!("collector task join failed: {e}"));
    assert!(
        collected.iter().all(Result::is_ok),
        "turn 1 stream results: {collected:?}"
    );

    let cancel_log = log_path.clone();
    let got_cancel = wait_for_condition(|| {
        read_events(&cancel_log)
            .iter()
            .any(|e| e["event"] == "cancel" && e["requestId"] == hang_rid)
    })
    .await;
    assert!(
        got_cancel,
        "stdio server must observe notifications/cancelled with exact requestId {hang_rid}"
    );

    // Cancelled tool row bound in stored chat history.
    let chat = env
        .store
        .load_chats()
        .await
        .unwrap_or_default()
        .into_iter()
        .find(|c| c.id() == env.chat_id);
    let has_bound_tool_row = chat
        .as_ref()
        .map(|c| {
            c.messages().iter().any(|m| {
                m.role() == Role::System
                    && m.content().starts_with("[tool mcp__mcp-e2e__hang]")
                    && m.content().contains("aborted before dispatch")
            })
        })
        .unwrap_or(false);
    assert!(
        has_bound_tool_row,
        "cancelled MCP call must leave a bound tool row in history"
    );

    // Next user turn re-queries model with complete wire adjacency for prior turn's tool_calls.
    let s2 = env.store.stream_reply(
        env.chat_id,
        "next turn after stop".to_string(),
        Vec::new(),
        ComposerMode::Auto,
        ComposerEffort::High,
        None,
    );
    let ev2 = tokio::time::timeout(std::time::Duration::from_secs(20), s2.collect::<Vec<_>>())
        .await
        .unwrap_or_else(|_| panic!("turn 2 timed out"));
    assert!(
        ev2.iter().all(Result::is_ok),
        "turn 2 stream errors: {ev2:?}"
    );
    let bodies: Vec<serde_json::Value> = env.http.bodies.try_iter().collect();
    assert_eq!(
        bodies.len(),
        2,
        "turn 1 made 1 LLM call (stopped before round 2) and turn 2 made 1, got {bodies:?}"
    );
    assert_wire_adjacency(&bodies[1]);
    assert!(!tool_content_for(&bodies[1], "call_hang_1").is_empty());
    let _ = env.mgr.shutdown().await;
}

#[tokio::test]
async fn mcp_loop_oversized_result_spills_full_text_and_recovers_middle() {
    let env = make_env(
        vec![
            tool_turn("call_big", "mcp__mcp-e2e__big", "{}"),
            text_turn("big handled"),
        ],
        false,
    )
    .await;
    let stream = env.store.stream_reply(
        env.chat_id,
        "run big output tool".to_string(),
        Vec::new(),
        ComposerMode::Auto,
        ComposerEffort::High,
        None,
    );
    let events = tokio::time::timeout(
        std::time::Duration::from_secs(25),
        stream.collect::<Vec<_>>(),
    )
    .await
    .unwrap_or_else(|_| panic!("big MCP stream timed out"));
    assert!(
        events.iter().all(Result::is_ok),
        "big MCP events: {events:?}"
    );
    let bodies: Vec<serde_json::Value> = env.http.bodies.try_iter().collect();
    assert_eq!(
        bodies.len(),
        2,
        "expected 2 model rounds, got {}",
        bodies.len()
    );
    assert_wire_adjacency(&bodies[1]);
    let content = tool_content_for(&bodies[1], "call_big");
    assert!(
        content.contains("full output saved to ") && content.contains("omitted"),
        "MCP tool result must point to spill file with omitted count: {}",
        &content[..content.len().min(200)]
    );
    assert!(
        content.chars().count() <= 8_192,
        "projected MCP text must be <=8192 chars, got {}",
        content.chars().count()
    );
    let path = content
        .split("full output saved to ")
        .nth(1)
        .and_then(|s| s.split(" (").next())
        .expect("spill path in MCP result");
    let spilled = std::fs::read_to_string(path).expect("read MCP spill file");
    // MCP transport/framing caps session text at 32k chars; spill keeps that ENTIRE
    // pre-projection session string byte-for-byte (previously injected inline whole).
    assert!(
        spilled.starts_with("MCP tool result (untrusted external data")
            && spilled.chars().count() >= 31_900
            && spilled.contains(&"x".repeat(30_000)),
        "spill file must hold full pre-projection MCP session string, got {} chars",
        spilled.chars().count()
    );
    assert!(content.len() < spilled.len());
    let _ = env.mgr.shutdown().await;
}
