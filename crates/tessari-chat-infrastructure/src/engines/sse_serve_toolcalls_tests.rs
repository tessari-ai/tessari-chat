//! End-to-end loopback SSE test with qwen4_fast `serve.py` chunk layout (RU-5 closure).

use futures::StreamExt;
use tessari_chat_core::chats::{ChatMessage, Role};
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_types::{ChatId, EngineId, MessageId};

use super::loopback_testkit::{LoopbackServer, TestReply};
use super::OpenAiCompatibleEngine;

#[tokio::test]
async fn serve_py_sse_multi_chunk_tool_calls_and_reasoning_reassemble_over_loopback() {
    // serve.py wraps each delta in an OpenAI chat.completion.chunk with `data: {...}\n\n` and `[DONE]`.
    let chunks = [
        serde_json::json!({"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"qwen4-fast","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"plan "}}]}).to_string(),
        serde_json::json!({"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"qwen4-fast","choices":[{"index":0,"delta":{"reasoning_content":"next"}}]}).to_string(),
        serde_json::json!({"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"qwen4-fast","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_srv1","type":"function","function":{"name":"read_","arguments":"{\"pa"}}]}}]}).to_string(),
        serde_json::json!({"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"qwen4-fast","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"file","arguments":"th\": \"src/mai"}}]}}]}).to_string(),
        serde_json::json!({"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"qwen4-fast","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"n.rs\"}"}}]}}]}).to_string(),
        serde_json::json!({"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"qwen4-fast","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}).to_string(),
    ];
    let body = chunks
        .iter()
        .map(|c| format!("data: {c}\n\n"))
        .collect::<String>()
        + "data: [DONE]\n\n";
    let server = LoopbackServer::start(move |_| TestReply::text(200, "text/event-stream", &body));

    let engine = OpenAiCompatibleEngine::new(
        EngineId::new("qwen4_fast_test"),
        server.url("/v1"),
        "qwen4-fast",
    )
    .expect("engine");
    let chat_id = ChatId::new();
    let msg = ChatMessage::new(
        MessageId::new(),
        chat_id,
        Role::User,
        "read src/main.rs",
        std::time::SystemTime::now(),
    )
    .expect("user message");
    let req = ChatRequest::new(
        chat_id,
        EngineId::new("qwen4_fast_test"),
        vec![msg],
        "qwen4-fast",
    )
    .expect("request");
    let events: Vec<_> = engine.stream_chat(req).collect().await;
    for ev in &events {
        assert!(ev.is_ok(), "no stream error expected: {ev:?}");
    }
    let calls: Vec<_> = events
        .iter()
        .filter_map(|ev| match ev.as_ref().ok()? {
            EngineEvent::ToolCall {
                id,
                name,
                arguments,
            } => Some((id.as_str(), name.as_str(), arguments.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(
        calls.len(),
        1,
        "exactly one assembled tool call: {events:?}"
    );
    assert_eq!(calls[0].0, "call_srv1");
    assert_eq!(calls[0].1, "read_file");
    let args: serde_json::Value = serde_json::from_str(calls[0].2).expect("valid args json");
    assert_eq!(args["path"], "src/main.rs");
    let reasoning: String = events
        .iter()
        .filter_map(|ev| match ev.as_ref().ok()? {
            EngineEvent::Reasoning { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(reasoning, "plan next", "reasoning_content deltas joined");
    assert!(
        events.iter().any(|ev| matches!(ev, Ok(EngineEvent::Done))),
        "Done emitted"
    );
}
