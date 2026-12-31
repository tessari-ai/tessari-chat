//! ISSUE-20261226-3 W9 tests: CloudOpenAiEngine requests standard include_usage and
//! decodes Kimi reasoning + final statistics chunk exactly once per round.

use std::collections::BTreeMap;
use std::time::Duration;

use futures::StreamExt;
use serde_json::{json, Value};
use tessari_chat_core::chats::{ChatMessage, Role};
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_core::Result as CoreResult;
use tessari_chat_types::{ChatId, EngineId, MessageId};

use super::cloud_openai::{build_openai_body_json, CloudOpenAiEngine};
use super::loopback_testkit::{LoopbackServer, TestReply};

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

fn req(model_label: &str) -> ChatRequest {
    ChatRequest::new(
        ChatId::new(),
        EngineId::new("cloud-o"),
        vec![msg(Role::User, "hello kimi")],
        model_label,
    )
    .unwrap_or_else(|e| panic!("req: {e}"))
}

fn make_engine(base: &str) -> CloudOpenAiEngine {
    CloudOpenAiEngine::new(
        EngineId::new("cloud-o"),
        base.to_string(),
        "k3.2-flash".to_string(),
        KEY.to_string(),
        BTreeMap::new(),
        &[],
    )
    .unwrap_or_else(|e| panic!("engine new: {e}"))
}

async fn collect_all(engine: &CloudOpenAiEngine, r: ChatRequest) -> Vec<CoreResult<EngineEvent>> {
    let fut = async {
        let mut s = engine.stream_chat(r);
        let mut out = Vec::new();
        while let Some(ev) = s.next().await {
            out.push(ev);
            if out.len() > 100 {
                break;
            }
        }
        out
    };
    tokio::time::timeout(Duration::from_secs(10), fut)
        .await
        .unwrap_or_else(|_| panic!("stream collection timed out"))
}

#[test]
fn issue3_cloud_openai_body_sends_include_usage_true_boolean() {
    let bytes = build_openai_body_json(&req("label"), "k3.2-flash", false)
        .unwrap_or_else(|e| panic!("body: {e}"));
    let v: Value = serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("json: {e}"));
    assert_eq!(
        v.get("stream_options").and_then(|s| s.get("include_usage")),
        Some(&Value::Bool(true)),
        "stream_options.include_usage must be explicit boolean true for top-level usage: {v}"
    );
    if let Some(opts) = v.get("stream_options").and_then(Value::as_object) {
        assert!(
            opts.get("include_usage").is_some_and(Value::is_boolean),
            "include_usage must be a JSON boolean (never null or string): {opts:?}"
        );
    }
    for forbidden in [
        "chat_template_kwargs",
        "temperature",
        "top_p",
        "reasoning_effort",
        "max_tokens",
    ] {
        assert!(
            v.get(forbidden).is_none(),
            "local-only field {forbidden} must stay absent: {raw}",
            raw = String::from_utf8_lossy(&bytes)
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn issue3_kimi_sse_reasoning_and_final_usage_emitted_once_per_round() {
    // Exact Kimi pattern documented in platform.moonshot.ai/docs/api/chat.md and
    // streaming guide: intermediate usage:null chunks, reasoning_content deltas,
    // non-standard choice.usage on finish chunk plus final choices:[] top-level usage.
    let stream = format!(
        "data: {}\n\ndata: {}\n\ndata: {}\n\ndata: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
        json!({"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"think "},"finish_reason":null}],"usage":null}),
        json!({"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"reasoning_content":"more","content":"Hello "},"finish_reason":null}],"usage":null}),
        json!({"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"world"},"finish_reason":null}],"usage":null}),
        json!({"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls","usage":{"prompt_tokens":373,"completion_tokens":93,"total_tokens":466,"completion_tokens_details":{"reasoning_tokens":71}}}],"usage":null}),
        json!({"id":"c1","object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":373,"completion_tokens":93,"total_tokens":466,"completion_tokens_details":{"reasoning_tokens":71}}}),
    );
    let stream_for_server = stream.clone();
    let srv = LoopbackServer::start(move |_| {
        TestReply::text(200, "text/event-stream", &stream_for_server)
    });
    let eng = make_engine(&srv.url("/v1"));
    let events = collect_all(&eng, req("Kimi / k3.2-flash")).await;

    assert!(
        events.iter().all(Result::is_ok),
        "stream had errors: {events:?}"
    );

    let reqs = srv.snapshot();
    assert_eq!(reqs.len(), 1, "one chat completions POST expected");
    let body_v: Value =
        serde_json::from_slice(&reqs[0].body).unwrap_or_else(|e| panic!("request body json: {e}"));
    assert_eq!(
        body_v
            .get("stream_options")
            .and_then(|s| s.get("include_usage")),
        Some(&Value::Bool(true)),
        "wire request must ask provider for top-level streaming usage"
    );

    let usage: Vec<(u64, u64, u64)> = events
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
        vec![(373, 93, 71)],
        "top-level usage emitted exactly once even with duplicate choice.usage present"
    );

    let reasoning: String = events
        .iter()
        .filter_map(|e| match e {
            Ok(EngineEvent::Reasoning { delta }) => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(reasoning, "think more");

    let text: String = events
        .iter()
        .filter_map(|e| match e {
            Ok(EngineEvent::Token { delta }) => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "Hello world");

    let done_positions: Vec<usize> = events
        .iter()
        .enumerate()
        .filter(|(_, e)| matches!(e, Ok(EngineEvent::Done)))
        .map(|(i, _)| i)
        .collect();
    assert_eq!(
        done_positions,
        vec![events.len().saturating_sub(1)],
        "Done emitted exactly once and last: {events:?}"
    );
}

#[test]
fn context_meter_choice_usage_only_round_emits_real_prompt_tokens() {
    use super::openai::StreamDecoder;
    let mut dec = StreamDecoder::default();
    let mut out = std::collections::VecDeque::new();
    dec.push(
        &mut out,
        r#"{"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":null}],"usage":null}"#,
    );
    dec.push(
        &mut out,
        r#"{"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop","usage":{"prompt_tokens":694250,"completion_tokens":512,"completion_tokens_details":{"reasoning_tokens":210}}}],"usage":null}"#,
    );
    dec.push(&mut out, "[DONE]");

    let usages: Vec<(u64, u64, u64)> = out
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
        usages,
        vec![(694250, 512, 210)],
        "stop round carrying usage only in choice.usage with top-level null must emit real Usage"
    );
}

#[test]
fn context_meter_top_zero_fallback_and_dedup_and_missing_fields_safe() {
    use super::openai::StreamDecoder;
    let mut dec = StreamDecoder::default();
    let mut out = std::collections::VecDeque::new();
    dec.push(
        &mut out,
        r#"{"id":"c1","choices":[{"index":0,"delta":{},"finish_reason":"stop","usage":{"prompt_tokens":700100,"completion_tokens":40}}],"usage":{"prompt_tokens":0,"completion_tokens":40}}"#,
    );
    // Same usage snapshot repeated at top-level right after choice fallback: must dedup to one.
    dec.push(
        &mut out,
        r#"{"id":"c1","choices":[],"usage":{"prompt_tokens":700100,"completion_tokens":40}}"#,
    );
    // Partial usage object missing prompt_tokens: must not fail whole chunk / poison stream.
    dec.push(
        &mut out,
        r#"{"id":"c1","choices":[{"index":0,"delta":{"content":"x"},"finish_reason":null}],"usage":{"completion_tokens":50}}"#,
    );
    dec.push(&mut out, "[DONE]");

    let usages: Vec<(u64, u64, u64)> = out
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
        usages,
        vec![(700100, 40, 0)],
        "zero top-level prompt falls back to choice.usage, identical snapshots deduped"
    );
    assert!(
        out.iter().all(|e| e.is_ok()),
        "partial usage object missing prompt_tokens must not emit Err: {out:?}"
    );
    assert!(
        !dec.failed,
        "stream decoder must not fail on partial usage object"
    );
}
