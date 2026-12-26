//! Unit tests for CloudOpenAiEngine constructor guards and body serialization.

use std::collections::BTreeMap;

use serde_json::Value;
use tessari_chat_core::chats::{ChatMessage, Role};
use tessari_chat_core::engines::{ChatRequest, Engine, ReasoningEffort, ToolSpec};
use tessari_chat_core::Error as CoreError;
use tessari_chat_types::{ChatId, EngineId, MessageId};

use super::cloud_openai::{build_openai_body_json, CloudOpenAiEngine};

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
        EngineId::new("cloud-test"),
        messages,
        "Provider label / wrong-model",
    )
    .unwrap_or_else(|e| panic!("req: {e}"))
}

fn tool_spec() -> ToolSpec {
    ToolSpec {
        name: "read".to_string(),
        description: "Read a file".to_string(),
        parameters_json:
            r#"{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}"#
                .to_string(),
    }
}

#[test]
fn cloud_openai_ctor_rejects_invalid_urls_own_ports_and_blank_model() {
    let cases = [
        ("ftp://127.0.0.1/v1", "m1", vec![], "non-http scheme"),
        ("http://user:pass@127.0.0.1/v1", "m1", vec![], "userinfo"),
        ("http://bad host/v1", "m1", vec![], "space in host"),
        (
            "http://127.0.0.1:48731/v1",
            "m1",
            vec![48731_u16],
            "own server port",
        ),
        ("https://api.openai.com/v1", "   ", vec![], "blank model id"),
    ];
    for (base, model, ports, why) in cases {
        let r = CloudOpenAiEngine::new(
            EngineId::new("c"),
            base.to_string(),
            model.to_string(),
            KEY.to_string(),
            BTreeMap::new(),
            &ports,
        );
        assert!(r.is_err(), "expected refusal for {why}: {base}");
    }
    let ok = CloudOpenAiEngine::new(
        EngineId::new("c"),
        "http://127.0.0.1:49222/v1/".to_string(),
        "m1".to_string(),
        KEY.to_string(),
        BTreeMap::new(),
        &[],
    );
    assert!(ok.is_ok(), "valid loopback base with other port accepted");
}

#[test]
fn cloud_openai_body_binds_model_and_omits_sampling_and_thinking_fields() {
    let eng = CloudOpenAiEngine::new(
        EngineId::new("c"),
        "http://127.0.0.1:49223/v1".to_string(),
        "kimi-k2".to_string(),
        KEY.to_string(),
        BTreeMap::new(),
        &[],
    )
    .unwrap_or_else(|e| panic!("new: {e}"))
    .with_context_window(4096);
    assert_eq!(eng.context_window(), Some(4096));

    let r = req(vec![msg(Role::User, "hello")])
        .with_thinking_off(true)
        .with_effort(Some(ReasoningEffort::High));
    let bytes =
        build_openai_body_json(&r, "kimi-k2", false).unwrap_or_else(|e| panic!("body: {e}"));
    let raw = String::from_utf8(bytes).unwrap_or_else(|e| panic!("utf8: {e}"));
    let v: Value = serde_json::from_str(&raw).unwrap_or_else(|e| panic!("json: {e}"));
    assert_eq!(v.get("model").and_then(Value::as_str), Some("kimi-k2"));
    assert_eq!(v.get("stream").and_then(Value::as_bool), Some(true));
    assert_eq!(
        v.get("stream_options")
            .and_then(|s| s.get("include_usage"))
            .and_then(Value::as_bool),
        Some(true),
        "OpenAI-compatible cloud body requests top-level streaming usage: {raw}"
    );
    for forbidden in [
        "chat_template_kwargs",
        "temperature",
        "top_p",
        "reasoning_effort",
        "max_tokens",
    ] {
        assert!(
            v.get(forbidden).is_none(),
            "forbidden field {forbidden} present: {raw}"
        );
    }
    assert!(!raw.contains("chat_template_kwargs"));
}

#[test]
fn cloud_openai_body_serializes_tools_and_omits_empty() {
    let r1 = req(vec![msg(Role::User, "use tool")]).with_tools(vec![tool_spec()]);
    let b1 = build_openai_body_json(&r1, "m-tools", false).unwrap_or_else(|e| panic!("b1: {e}"));
    let v1: Value =
        serde_json::from_str(&String::from_utf8_lossy(&b1)).unwrap_or_else(|e| panic!("j1: {e}"));
    let tools = v1
        .get("tools")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("tools array missing: {v1}"));
    assert_eq!(tools.len(), 1);
    assert_eq!(
        tools[0].get("type").and_then(Value::as_str),
        Some("function")
    );
    let func = tools[0]
        .get("function")
        .unwrap_or_else(|| panic!("function obj missing"));
    assert_eq!(func.get("name").and_then(Value::as_str), Some("read"));
    assert_eq!(
        func.get("description").and_then(Value::as_str),
        Some("Read a file")
    );
    let params = func
        .get("parameters")
        .unwrap_or_else(|| panic!("parameters missing"));
    assert!(
        params
            .get("properties")
            .and_then(|p| p.get("path"))
            .is_some(),
        "parameters schema kept: {params}"
    );

    let r2 = req(vec![msg(Role::User, "plain")]);
    let b2 = build_openai_body_json(&r2, "m-tools", false).unwrap_or_else(|e| panic!("b2: {e}"));
    let v2: Value =
        serde_json::from_str(&String::from_utf8_lossy(&b2)).unwrap_or_else(|e| panic!("j2: {e}"));
    assert!(v2.get("tools").is_none(), "empty tools key omitted: {v2}");
}

#[test]
fn cloud_openai_body_folds_system_and_binds_tool_call_ids() {
    let record = super::encode_tool_turn_record(
        "",
        &[(
            "call_a".to_string(),
            "read".to_string(),
            "{\"path\":\"a.txt\"}".to_string(),
        )],
    );
    let messages = vec![
        msg(Role::System, "You are helpful."),
        msg(Role::User, "read it"),
        msg(Role::Assistant, &record),
        msg(Role::System, "[tool read] file-body"),
        msg(Role::User, "next"),
    ];
    let r = req(messages);
    let bytes = build_openai_body_json(&r, "m-x", false).unwrap_or_else(|e| panic!("body: {e}"));
    let v: Value = serde_json::from_str(&String::from_utf8_lossy(&bytes))
        .unwrap_or_else(|e| panic!("json: {e}"));
    let msgs = v
        .get("messages")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("messages array"));
    assert_eq!(
        msgs.first()
            .and_then(|m| m.get("role"))
            .and_then(Value::as_str),
        Some("system")
    );
    let assistant_with_calls = msgs
        .iter()
        .find(|m| m.get("tool_calls").is_some())
        .unwrap_or_else(|| panic!("assistant tool_calls message missing: {v}"));
    let call_id = assistant_with_calls
        .get("tool_calls")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(|c| c.get("id"))
        .and_then(Value::as_str)
        .unwrap_or("");
    assert_eq!(call_id, "call_a");
    let tool_rows: Vec<&Value> = msgs
        .iter()
        .filter(|m| m.get("role").and_then(Value::as_str) == Some("tool"))
        .collect();
    assert_eq!(tool_rows.len(), 1);
    assert_eq!(
        tool_rows[0].get("tool_call_id").and_then(Value::as_str),
        Some("call_a")
    );
    let _ = CoreError::Engine("x".to_string());
}
