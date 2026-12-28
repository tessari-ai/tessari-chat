//! Bounded untrusted `mcp__` results, unknown route refusal, and 39 built-in catalog guard.

#[path = "mcp_loop_common/mod.rs"]
mod common;

use common::{
    assert_wire_adjacency, make_env, read_events, text_turn, tool_content_for, tool_turn,
};
use futures::StreamExt;
use tessari_chat_infrastructure::tools::tool_specs;
use tessari_chat_ui::views::ChatStore;
use tessari_chat_ui::{ComposerEffort, ComposerMode};

#[tokio::test]
async fn mcp_loop_big_output_untrusted_bounded_and_unknown_route_and_specs_39() {
    assert_eq!(
        tool_specs().len(),
        39,
        "built-in tool_specs() must remain 39"
    );
    // GOAL-020 C06 (B2): big MCP outputs now project to bounded <=8 KiB inline head+tail
    // with full pre-projection MCP session text preserved verbatim in a spill file.
    {
        let env = make_env(
            vec![
                tool_turn("call_big", "mcp__mcp-e2e__big", "{}"),
                text_turn("big summary"),
            ],
            false,
        )
        .await;
        let stream = env.store.stream_reply(
            env.chat_id,
            "run big".to_string(),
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
        .unwrap_or_else(|_| panic!("big stream timed out"));
        assert!(events.iter().all(Result::is_ok));
        let bodies: Vec<serde_json::Value> = env.http.bodies.try_iter().collect();
        assert_wire_adjacency(&bodies[1]);
        let content = tool_content_for(&bodies[1], "call_big");
        let n_chars = content.chars().count();
        assert!(
            n_chars <= 8_192,
            "GOAL-020 C06: MCP inline content must be bounded <=8192 chars, got {n_chars}"
        );
        assert!(
            content.contains("full output saved to ") && content.contains("omitted"),
            "spill cut marker with path and omission count must be inline: {content}"
        );
        assert!(content.contains("MCP tool result (untrusted external data"));
        assert!(!content.contains('\u{0}') && !content.contains('\u{7}'));
        let path = content
            .split("full output saved to ")
            .nth(1)
            .and_then(|s| s.split(" (").next())
            .expect("spill path in MCP cut marker");
        let spilled = std::fs::read_to_string(path).expect("read full MCP spill file");
        assert!(
            spilled.chars().count() >= 31_000
                && spilled.contains("truncated")
                && spilled.len() > content.len()
                && spilled.starts_with("MCP tool result (untrusted external data"),
            "spill file must preserve complete pre-projection MCP session text incl. middle and truncation marker"
        );
        let _ = env.mgr.shutdown().await;
    }

    // Unknown mcp__ name hallucinated by model -> bound error row, 0 fixture calls, adjacency preserved.
    {
        let env = make_env(
            vec![
                tool_turn("call_unknown", "mcp__mcp-e2e__does_not_exist", "{}"),
                text_turn("unknown summary"),
            ],
            false,
        )
        .await;
        let stream = env.store.stream_reply(
            env.chat_id,
            "run nonexistent".to_string(),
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
        .unwrap_or_else(|_| panic!("unknown route stream timed out"));
        assert!(events.iter().all(Result::is_ok));
        let total_calls: usize = read_events(&env.log_path)
            .iter()
            .filter(|e| e["event"] == "tools_call")
            .count();
        assert_eq!(
            total_calls, 0,
            "unknown route must never dispatch to MCP server"
        );
        let bodies: Vec<serde_json::Value> = env.http.bodies.try_iter().collect();
        assert_wire_adjacency(&bodies[1]);
        let content = tool_content_for(&bodies[1], "call_unknown");
        assert!(
            content.contains("error: unknown MCP tool"),
            "exact unknown MCP refusal, got {content}"
        );
        assert!(content.contains("does_not_exist"));
        let _ = env.mgr.shutdown().await;
    }
}

#[tokio::test]
async fn mcp_loop_disabled_tool_not_offered_and_refused_locally_with_adjacency() {
    let env = make_env(
        vec![
            tool_turn("call_dis_echo", "mcp__mcp-e2e__echo", "{\"value\":7}"),
            text_turn("disabled summary"),
        ],
        false,
    )
    .await;
    let rows = env
        .store
        .mcp_list()
        .await
        .unwrap_or_else(|e| panic!("list: {e}"));
    let row = rows
        .iter()
        .find(|r| r.name == "mcp-e2e")
        .unwrap_or_else(|| panic!("mcp-e2e row"));
    let map = env
        .store
        .mcp_set_tool_enabled(row.id.clone(), "echo".to_string(), false)
        .await
        .unwrap_or_else(|e| panic!("disable echo via store: {e}"));
    assert!(map
        .get(&row.id)
        .map(|s| s.contains("echo"))
        .unwrap_or(false));

    let stream = env.store.stream_reply(
        env.chat_id,
        "call echo".to_string(),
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
    .unwrap_or_else(|_| panic!("disabled stream timed out"));
    assert!(events.iter().all(Result::is_ok));

    let bodies: Vec<serde_json::Value> = env.http.bodies.try_iter().collect();
    assert!(bodies.len() >= 2, "expected 2 LLM rounds");
    let wire_tools: Vec<&str> = bodies[0]["tools"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|t| t["function"]["name"].as_str())
        .collect();
    assert!(
        !wire_tools.contains(&"mcp__mcp-e2e__echo"),
        "disabled MCP tool must NOT be offered on wire, got {wire_tools:?}"
    );
    let fixture_echo_calls: usize = read_events(&env.log_path)
        .iter()
        .filter(|e| e["event"] == "tools_call" && e["tool_name"] == "echo")
        .count();
    assert_eq!(
        fixture_echo_calls, 0,
        "disabled tool must never dispatch to server"
    );
    assert_wire_adjacency(&bodies[1]);
    let content = tool_content_for(&bodies[1], "call_dis_echo");
    assert!(
        content.contains("error: MCP tool") && content.contains("disabled by user"),
        "exact disabled MCP refusal bound to tool_call_id, got {content}"
    );
    let _ = env.mgr.shutdown().await;
}
