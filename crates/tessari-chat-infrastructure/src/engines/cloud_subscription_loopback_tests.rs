//! GOAL-019 C03 loopback wire, model-list, Test connection and redaction tests for subscription presets.

use std::collections::BTreeMap;
use std::time::Duration;

use futures::StreamExt;
use tessari_chat_core::chats::{ChatMessage, Role};
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_types::{ChatId, EngineId, MessageId, ProtocolFamily};

use super::cloud_anthropic::CloudAnthropicEngine;
use super::cloud_http::CloudTestCategory;
use super::cloud_models::{fetch_models, test_connection, CloudFetchInput};
use super::cloud_openai::CloudOpenAiEngine;
use super::loopback_testkit::{LoopbackServer, TestReply};
use tessari_chat_types::cloud_preset;

const SECRET: &str = "SECRET_SUB_PLANT_KEY_741258";

fn msg(role: Role, text: &str) -> ChatMessage {
    ChatMessage::new(
        MessageId::new(),
        ChatId::new(),
        role,
        text,
        std::time::SystemTime::now(),
    )
    .expect("valid chat message")
}

fn preset_path_suffix(default_base_url: &str) -> &str {
    match default_base_url.find("://") {
        Some(i) => match default_base_url[i + 3..].find('/') {
            Some(j) => &default_base_url[i + 3 + j..],
            None => "",
        },
        None => "",
    }
}

fn collect_errors(events: &[tessari_chat_core::Result<EngineEvent>]) -> Vec<String> {
    events
        .iter()
        .filter_map(|e| e.as_ref().err().map(|err| format!("{err}")))
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_c03_minimax_subscription_models_listing_path_query_and_headers() {
    let srv = LoopbackServer::start(|_req| {
        TestReply::json(
            200,
            r#"{"data":[{"id":"MiniMax-M4","display_name":"MiniMax-M4"}]}"#,
        )
    });
    let p = cloud_preset("minimax-subscription").expect("minimax-subscription preset exists");
    assert!(p.supports_model_listing);
    assert_eq!(p.protocol_family, ProtocolFamily::AnthropicMessages);
    let suffix = preset_path_suffix(p.default_base_url);
    assert_eq!(suffix, "/anthropic/v1");
    let base = format!("{}{}", srv.base_url, suffix);
    assert!(
        srv.base_url.starts_with("http://127.0.0.1:"),
        "loopback server binds 127.0.0.1:0 ephemeral loopback address"
    );
    let input = CloudFetchInput::for_preset("minimax-subscription", &base, SECRET);
    assert_eq!(
        input.protocol_family,
        ProtocolFamily::AnthropicMessages,
        "for_preset must pick Anthropic default from minimax-subscription"
    );
    let res = fetch_models(&input)
        .await
        .expect("models fetch ok on loopback");
    assert_eq!(
        res.models.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
        vec!["MiniMax-M4"]
    );
    let reqs = srv.snapshot();
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].path, "/anthropic/v1/models");
    assert!(
        reqs[0].query.contains("limit="),
        "Anthropic list appends limit query: {}",
        reqs[0].query
    );
    assert_eq!(reqs[0].header("x-api-key"), Some(SECRET));
    assert!(reqs[0].header("anthropic-version").is_some());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_c03_four_subscription_presets_chat_wire_paths_headers_and_secret_redaction() {
    let cases = [
        ("minimax-subscription", "/anthropic/v1/messages"),
        ("qwen-subscription", "/v1/chat/completions"),
        (
            "volcengine-coding-subscription",
            "/api/coding/v3/chat/completions",
        ),
        ("mimo-subscription", "/v1/chat/completions"),
    ];
    for (preset_id, expected_wire_path) in cases {
        let p = cloud_preset(preset_id).unwrap_or_else(|| panic!("preset {preset_id} must exist"));
        let srv = LoopbackServer::start(move |_req| {
            TestReply::json(
                401,
                &format!(r#"{{"error":{{"message":"bad key {SECRET}"}}}}"#),
            )
        });
        let base = format!("{}{}", srv.base_url, preset_path_suffix(p.default_base_url));
        let engine: Box<dyn Engine> = match p.protocol_family {
            ProtocolFamily::AnthropicMessages => Box::new(
                CloudAnthropicEngine::new(
                    EngineId::new("cloud-sub-a"),
                    base,
                    p.curated_models[0].id.to_string(),
                    SECRET.to_string(),
                    BTreeMap::new(),
                    &[],
                )
                .expect("anthropic engine builds"),
            ),
            ProtocolFamily::OpenaiChatCompletions => Box::new(
                CloudOpenAiEngine::new(
                    EngineId::new("cloud-sub-o"),
                    base,
                    p.curated_models[0].id.to_string(),
                    SECRET.to_string(),
                    BTreeMap::new(),
                    &[],
                )
                .expect("openai engine builds"),
            ),
        };
        let req = ChatRequest::new(
            ChatId::new(),
            EngineId::new("cloud-sub-test"),
            vec![msg(Role::User, "ping")],
            p.curated_models[0].id.to_string(),
        )
        .expect("valid chat request");
        let events = tokio::time::timeout(Duration::from_secs(10), async {
            let mut s = engine.stream_chat(req);
            let mut out = Vec::new();
            while let Some(ev) = s.next().await {
                out.push(ev);
                if out.len() > 20 {
                    break;
                }
            }
            out
        })
        .await
        .expect("stream finishes within 10s");
        let errs = collect_errors(&events);
        assert!(!errs.is_empty(), "{preset_id}: expected 401 error surfaced");
        for e in &errs {
            assert!(
                !e.contains(SECRET),
                "{preset_id}: error string leaked secret API key: {e}"
            );
        }
        let reqs = srv.snapshot();
        assert_eq!(reqs.len(), 1, "{preset_id}: one HTTP request on loopback");
        assert_eq!(reqs[0].path, expected_wire_path, "{preset_id} chat path");
        assert_eq!(reqs[0].method, "POST");
        match p.protocol_family {
            ProtocolFamily::AnthropicMessages => {
                assert_eq!(
                    reqs[0].header("x-api-key"),
                    Some(SECRET),
                    "{preset_id} x-api-key"
                );
                assert!(reqs[0].header("anthropic-version").is_some());
                assert_eq!(
                    reqs[0].header("authorization"),
                    None,
                    "{preset_id} no Bearer leak"
                );
            }
            ProtocolFamily::OpenaiChatCompletions => {
                assert_eq!(
                    reqs[0].header("authorization"),
                    Some(format!("Bearer {SECRET}").as_str()),
                    "{preset_id} Bearer header"
                );
                assert_eq!(
                    reqs[0].header("x-api-key"),
                    None,
                    "{preset_id} no x-api-key leak"
                );
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_c03_unsupported_model_listing_test_connection_unverified_and_redacted() {
    for (status, body) in [
        (200, r#"{"data":[{"id":"public-model-without-key-check"}]}"#),
        (
            404,
            r#"{"error":{"message":"no route for SECRET_SUB_PLANT_KEY_741258"}}"#,
        ),
    ] {
        let srv = LoopbackServer::start(move |_req| TestReply::json(status, body));
        let mut input = CloudFetchInput::for_preset("qwen-subscription", &srv.base_url, SECRET);
        input.protocol_family = ProtocolFamily::OpenaiChatCompletions;
        input.supports_model_listing = false;
        let outcome = test_connection(&input)
            .await
            .expect("test_connection returns outcome");
        assert_eq!(
            outcome.status,
            CloudTestCategory::Unverified,
            "supports_model_listing=false must report honest Unverified, got {:?} ({}) for HTTP {status}",
            outcome.status,
            outcome.status_text
        );
        let whole = format!("{} {}", outcome.status_text, outcome.detail);
        assert!(
            !whole.contains("key accepted") && !whole.contains("Key verified"),
            "must never claim verified key on unchecked catalog: {whole}"
        );
        assert!(
            !whole.contains(SECRET),
            "outcome strings must redact API key: {whole}"
        );
    }
}
