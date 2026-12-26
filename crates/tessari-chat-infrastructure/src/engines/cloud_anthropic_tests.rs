//! Pure wire and SSE decoder tests for CloudAnthropicEngine.

use std::collections::VecDeque;

use serde_json::{json, Value};
use tessari_chat_core::chats::{ChatMessage, Role};
use tessari_chat_core::engines::{ChatRequest, EngineEvent, ToolSpec};
use tessari_chat_core::Error as CoreError;
use tessari_chat_types::{ChatId, EngineId, MessageId};

use super::cloud_anthropic::{build_anthropic_body_json, ANTHROPIC_DEFAULT_MAX_TOKENS};
use super::cloud_anthropic_sse::AnthStreamDecoder;

const KEY: &str = "test-key-0001";

fn msg(role: Role, content: &str) -> ChatMessage {
    ChatMessage::new(
        MessageId::new(),
        ChatId::new(),
        role,
        content,
        std::time::SystemTime::now(),
    )
    .unwrap_or_else(|e| panic!("msg: {e}"))
}

fn req(messages: Vec<ChatMessage>) -> ChatRequest {
    ChatRequest::new(
        ChatId::new(),
        EngineId::new("cloud-a"),
        messages,
        "Anthropic / wrong-id",
    )
    .unwrap_or_else(|e| panic!("req: {e}"))
}

fn read_tool() -> ToolSpec {
    ToolSpec {
        name: "read".to_string(),
        description: "Read file".to_string(),
        parameters_json:
            r#"{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}"#
                .to_string(),
    }
}

#[test]
fn anth_body_system_model_max_tokens_and_no_sampling_fields() {
    let r = req(vec![msg(Role::System, "sys one"), msg(Role::User, "hello")])
        .with_tools(vec![read_tool()]);
    let bytes = build_anthropic_body_json(&r, "claude-test-1", None, false)
        .unwrap_or_else(|e| panic!("b1: {e}"));
    let raw = String::from_utf8(bytes).unwrap_or_else(|e| panic!("utf8: {e}"));
    let v: Value = serde_json::from_str(&raw).unwrap_or_else(|e| panic!("json: {e}"));
    assert_eq!(
        v.get("model").and_then(Value::as_str),
        Some("claude-test-1")
    );
    assert_eq!(v.get("stream").and_then(Value::as_bool), Some(true));
    assert_eq!(
        v.get("max_tokens").and_then(Value::as_u64),
        Some(u64::from(ANTHROPIC_DEFAULT_MAX_TOKENS))
    );
    assert_eq!(v.get("system").and_then(Value::as_str), Some("sys one"));
    for forbidden in [
        "temperature",
        "top_p",
        "thinking",
        "stream_options",
        "tool_choice",
    ] {
        assert!(
            v.get(forbidden).is_none(),
            "forbidden field {forbidden} present: {raw}"
        );
    }
    let tools = v
        .get("tools")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("tools array"));
    assert_eq!(tools[0].get("name").and_then(Value::as_str), Some("read"));
    assert!(
        tools[0]
            .get("input_schema")
            .and_then(|s| s.get("properties"))
            .is_some(),
        "input_schema present: {tools:?}"
    );
    assert!(
        tools[0].get("parameters").is_none(),
        "OpenAI `parameters` key not sent to Anthropic"
    );

    let capped =
        build_anthropic_body_json(&r, "m", Some(4096), false).unwrap_or_else(|e| panic!("b2: {e}"));
    let vc: Value = serde_json::from_str(&String::from_utf8_lossy(&capped))
        .unwrap_or_else(|e| panic!("jc: {e}"));
    assert_eq!(
        vc.get("max_tokens").and_then(Value::as_u64),
        Some(4096),
        "max_tokens capped by context window"
    );

    let big_win = build_anthropic_body_json(&r, "m", Some(2_000_000), false)
        .unwrap_or_else(|e| panic!("b3: {e}"));
    let vb: Value = serde_json::from_str(&String::from_utf8_lossy(&big_win))
        .unwrap_or_else(|e| panic!("jb: {e}"));
    assert_eq!(
        vb.get("max_tokens").and_then(Value::as_u64),
        Some(u64::from(ANTHROPIC_DEFAULT_MAX_TOKENS))
    );
}

#[test]
fn anth_body_parallel_tool_results_merge_and_roles_alternate() {
    let rec = super::encode_tool_turn_record(
        "",
        &[
            (
                "c1".to_string(),
                "read".to_string(),
                "{\"path\":\"a\"}".to_string(),
            ),
            (
                "c2".to_string(),
                "read".to_string(),
                "{\"path\":\"b\"}".to_string(),
            ),
        ],
    );
    let r = req(vec![
        msg(Role::System, "sys"),
        msg(Role::User, "read both"),
        msg(Role::Assistant, &rec),
        msg(Role::System, "[tool read] out-a"),
        msg(Role::System, "[tool read] out-b"),
        msg(Role::User, "thanks"),
    ]);
    let bytes =
        build_anthropic_body_json(&r, "m", None, false).unwrap_or_else(|e| panic!("body: {e}"));
    let v: Value = serde_json::from_str(&String::from_utf8_lossy(&bytes))
        .unwrap_or_else(|e| panic!("json: {e}"));
    let msgs = v
        .get("messages")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("messages array"));
    let mut prev_role = "";
    for m in msgs {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        assert_ne!(
            role, prev_role,
            "adjacent roles must alternate in Anthropic messages: {msgs:?}"
        );
        prev_role = role;
        assert_ne!(role, "system", "system never inside messages array");
    }
    assert_eq!(
        msgs.first()
            .and_then(|m| m.get("role"))
            .and_then(Value::as_str),
        Some("user")
    );
    let assistant_tools = msgs
        .iter()
        .find(|m| {
            m.get("content")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .any(|b| b.get("type").and_then(Value::as_str) == Some("tool_use"))
                })
                .unwrap_or(false)
        })
        .unwrap_or_else(|| panic!("assistant tool_use message missing: {v}"));
    let tuse_blocks: Vec<&Value> = assistant_tools
        .get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|b| b.get("type").and_then(Value::as_str) == Some("tool_use"))
        .collect();
    assert_eq!(tuse_blocks.len(), 2);
    assert!(
        tuse_blocks[0]
            .get("input")
            .map(|i| i.is_object())
            .unwrap_or(false),
        "tool_use input is object"
    );

    let tr_msg = msgs
        .iter()
        .find(|m| {
            m.get("content")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .any(|b| b.get("type").and_then(Value::as_str) == Some("tool_result"))
                })
                .unwrap_or(false)
        })
        .unwrap_or_else(|| panic!("tool_result user message missing: {v}"));
    assert_eq!(tr_msg.get("role").and_then(Value::as_str), Some("user"));
    let tr_blocks: Vec<&Value> = tr_msg
        .get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|b| b.get("type").and_then(Value::as_str) == Some("tool_result"))
        .collect();
    assert_eq!(
        tr_blocks.len(),
        2,
        "two consecutive tool results merged into ONE user message: {tr_msg}"
    );
    assert_eq!(
        tr_blocks[0].get("tool_use_id").and_then(Value::as_str),
        Some("c1")
    );
    assert_eq!(
        tr_blocks[1].get("tool_use_id").and_then(Value::as_str),
        Some("c2")
    );
}

#[test]
fn anth_body_refuses_non_user_first_or_empty_without_fabricating() {
    let r_assistant_first = req(vec![
        msg(Role::Assistant, "prior answer"),
        msg(Role::User, "go"),
    ]);
    let err1 = build_anthropic_body_json(&r_assistant_first, "m", None, false);
    assert!(
        matches!(err1, Err(CoreError::Validation(_))),
        "non-user first refused with Validation (no fabricated user text): {err1:?}"
    );

    let mut r_empty = req(vec![msg(Role::User, "x")]);
    r_empty.messages = Vec::new();
    let err2 = build_anthropic_body_json(&r_empty, "m", None, false);
    assert!(
        matches!(err2, Err(CoreError::Validation(_))),
        "empty messages refused with Validation: {err2:?}"
    );
}

fn drain_decoder(
    pending: &mut VecDeque<Result<EngineEvent, CoreError>>,
    into: &mut Vec<Result<EngineEvent, CoreError>>,
) {
    while let Some(ev) = pending.pop_front() {
        into.push(ev);
    }
}

#[test]
fn anth_sse_usage_latest_and_finish_before_done() {
    let mut d = AnthStreamDecoder::new();
    let mut pending = VecDeque::new();
    let mut out = Vec::new();
    for ev in [
        json!({"type": "message_start", "message": {"usage": {"input_tokens": 12, "output_tokens": 1}}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi"}}),
        json!({"type": "message_delta", "delta": {"stop_reason": null}, "usage": {"output_tokens": 30}}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 34}}),
        json!({"type": "message_stop"}),
    ] {
        d.push(&mut pending, &ev.to_string(), KEY);
        drain_decoder(&mut pending, &mut out);
    }
    d.finish_eof(&mut pending, true);
    drain_decoder(&mut pending, &mut out);

    let usage: Vec<(u64, u64, u64)> = out
        .iter()
        .filter_map(|e| match e {
            Ok(EngineEvent::Usage {
                prompt_tokens,
                completion_tokens,
                reasoning_tokens,
            }) => Some((*prompt_tokens, *completion_tokens, *reasoning_tokens)),
            _ => None,
        })
        .collect();
    assert_eq!(
        usage,
        vec![(12, 34, 0)],
        "output_tokens uses latest cumulative value, never summed; emitted once"
    );
    let fin: Vec<&str> = out
        .iter()
        .filter_map(|e| match e {
            Ok(EngineEvent::FinishReason { reason }) => Some(reason.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(
        fin,
        vec!["stop"],
        "end_turn mapped to stop and emitted once"
    );
    assert!(
        matches!(out.last(), Some(Ok(EngineEvent::Done))),
        "Done last: {out:?}"
    );
    let fin_pos = out
        .iter()
        .position(|e| matches!(e, Ok(EngineEvent::FinishReason { .. })))
        .unwrap_or(usize::MAX);
    let u_pos = out
        .iter()
        .position(|e| matches!(e, Ok(EngineEvent::Usage { .. })))
        .unwrap_or(usize::MAX);
    assert!(
        fin_pos < u_pos && u_pos < out.len() - 1,
        "FinishReason before Usage before Done: {out:?}"
    );
    assert!(d.is_done());
}

#[test]
fn anth_sse_tool_blocks_and_unread_on_bad_json() {
    let mut d = AnthStreamDecoder::new();
    let mut pending = VecDeque::new();
    let mut out = Vec::new();
    for ev in [
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "bash"}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "{\"com"}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "mand\":\"ls\"}"}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "toolu_2", "name": "read"}}),
        json!({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{\"broken"}}),
        json!({"type": "content_block_stop", "index": 1}),
        json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 9}}),
        json!({"type": "message_stop"}),
    ] {
        d.push(&mut pending, &ev.to_string(), KEY);
        drain_decoder(&mut pending, &mut out);
    }
    drain_decoder(&mut pending, &mut out);
    let calls: Vec<(&str, &str, &str)> = out
        .iter()
        .filter_map(|e| match e {
            Ok(EngineEvent::ToolCall {
                id,
                name,
                arguments,
            }) => Some((id.as_str(), name.as_str(), arguments.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(
        calls,
        vec![("toolu_1", "bash", "{\"command\":\"ls\"}")],
        "only valid object tool emitted: {out:?}"
    );
    assert_eq!(
        out.iter()
            .filter(|e| matches!(e, Ok(EngineEvent::UnreadToolCall)))
            .count(),
        1,
        "malformed tool yields one UnreadToolCall"
    );
    let fin_pos = out
        .iter()
        .position(
            |e| matches!(e, Ok(EngineEvent::FinishReason { reason }) if reason == "tool_calls"),
        )
        .unwrap_or_else(|| panic!("FinishReason tool_calls missing: {out:?}"));
    assert!(out
        .iter()
        .any(|e| matches!(e, Ok(EngineEvent::ToolCall { .. }))));
    assert!(fin_pos < out.len() - 1 && matches!(out.last(), Some(Ok(EngineEvent::Done))));
}

#[test]
fn anth_sse_ping_ignored_and_error_redacted_no_done() {
    let mut d = AnthStreamDecoder::new();
    let mut pending = VecDeque::new();
    let mut out = Vec::new();
    for ev in [
        json!({"type": "ping"}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "thinking..."}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "answer"}}),
        json!({"type": "error", "error": {"type": "overloaded_error", "message": format!("key {KEY} overloaded")}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "AFTER_ERROR"}}),
        json!({"type": "message_stop"}),
    ] {
        d.push(&mut pending, &ev.to_string(), KEY);
        drain_decoder(&mut pending, &mut out);
    }
    d.finish_eof(&mut pending, true);
    drain_decoder(&mut pending, &mut out);

    assert!(
        out.iter()
            .any(|e| matches!(e, Ok(EngineEvent::Reasoning { delta }) if delta == "thinking...")),
        "thinking_delta mapped to Reasoning: {out:?}"
    );
    assert!(
        out.iter()
            .any(|e| matches!(e, Ok(EngineEvent::Token { delta }) if delta == "answer")),
        "token before error kept"
    );
    assert!(
        !out.iter()
            .any(|e| matches!(e, Ok(EngineEvent::Token { delta }) if delta == "AFTER_ERROR")),
        "events after error ignored"
    );
    assert!(
        !out.iter().any(|e| matches!(e, Ok(EngineEvent::Done))),
        "no Done after error event"
    );
    let errs: Vec<String> = out
        .iter()
        .filter_map(|e| match e {
            Err(err) => Some(err.to_string()),
            _ => None,
        })
        .collect();
    assert_eq!(errs.len(), 1, "exactly one error emitted: {out:?}");
    assert!(
        !errs[0].contains(KEY),
        "error event key redacted: {}",
        errs[0]
    );
    assert!(d.is_failed(), "decoder marked failed after error");
}
