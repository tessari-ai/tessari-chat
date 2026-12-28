//! Catalog expansion tests: 25 presets, non-fail-open public catalog Test and loopback paths.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use futures::StreamExt;
use serde_json::json;
use tessari_chat_core::chats::{ChatMessage, Role};
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_types::{cloud_preset, cloud_preset_catalog, EngineId, MessageId, ProtocolFamily};

use super::cloud_http::{key_check_url, models_urls, CloudTestCategory, CloudTimeouts};
use super::cloud_models::{fetch_models, test_connection, CloudFetchInput};
use super::cloud_openai::CloudOpenAiEngine;
use super::loopback_testkit::{LoopbackServer, TestReply};

const KEY: &str = "test-key-0001";

const NEW_PRESETS: [(&str, &str); 13] = [
    ("nvidia", "https://integrate.api.nvidia.com/v1"),
    ("huggingface", "https://router.huggingface.co/v1"),
    ("meta", "https://api.meta.ai/v1"),
    ("zai", "https://api.z.ai/api/paas/v4"),
    ("siliconflow", "https://api.siliconflow.com/v1"),
    ("volcengine-ark", "https://ark.cn-beijing.volces.com/api/v3"),
    ("stepfun", "https://api.stepfun.com/v1"),
    ("deepinfra", "https://api.deepinfra.com/v1/openai"),
    ("requesty", "https://router.requesty.ai/v1"),
    ("ollama-cloud", "https://ollama.com/v1"),
    ("aimlapi", "https://api.aimlapi.com/v1"),
    ("edenai", "https://api.edenai.run/v3"),
    ("vercel-gateway", "https://ai-gateway.vercel.sh/v1"),
];

const PUBLIC_CATALOG_IDS: [&str; 6] = [
    "deepinfra",
    "requesty",
    "ollama-cloud",
    "aimlapi",
    "edenai",
    "vercel-gateway",
];

const KEY_REQUIRED_NEW_IDS: [&str; 6] = [
    "nvidia",
    "meta",
    "zai",
    "siliconflow",
    "volcengine-ark",
    "stepfun",
];

fn fetch_input(base: &str, preset_id: &str, api_key: &str) -> CloudFetchInput {
    let p = cloud_preset(preset_id).unwrap_or_else(|| panic!("preset {preset_id} exists"));
    CloudFetchInput {
        base_url: base.to_string(),
        api_key: api_key.to_string(),
        preset_id: preset_id.to_string(),
        protocol_family: p.protocol_family,
        supports_model_listing: p.supports_model_listing,
        custom_headers: BTreeMap::new(),
        own_server_ports: Vec::new(),
        timeouts: CloudTimeouts::default(),
    }
}

fn url_suffix(base: &str) -> String {
    let u = reqwest::Url::parse(base).unwrap_or_else(|e| panic!("parse {base}: {e}"));
    u.path().trim_end_matches('/').to_string()
}

#[test]
fn expanded_catalog_has_29_unique_presets_with_explicit_listing_contract() {
    assert_eq!(
        cloud_preset_catalog().len(),
        29,
        "GOAL-019 C02 adds 4 subscription presets to the 25 base presets"
    );
    let mut ids = BTreeSet::new();
    let mut short_labels = BTreeSet::new();
    for p in cloud_preset_catalog() {
        assert!(ids.insert(p.id), "duplicate preset id {}", p.id);
        assert!(
            short_labels.insert(p.short_label),
            "duplicate short label {}",
            p.short_label
        );
        // GOAL-019: pre-existing 25 presets keep listing=true; new subscription presets
        // pin their own documented listing flag (`minimax-subscription` true, others false).
        if !matches!(
            p.id,
            "minimax-subscription"
                | "qwen-subscription"
                | "volcengine-coding-subscription"
                | "mimo-subscription"
        ) {
            assert!(p.supports_model_listing, "{} lists models live", p.id);
        }
        assert!(
            p.default_base_url.starts_with("https://"),
            "{} uses https",
            p.id
        );
        assert!(!p.region_hint.is_empty(), "{} has region hint", p.id);
    }
    assert_eq!(ids.len(), 29);
    for (id, base) in NEW_PRESETS {
        let p = cloud_preset(id).unwrap_or_else(|| panic!("preset {id} exists"));
        assert_eq!(p.default_base_url, base, "{id} default base URL");
        assert_eq!(
            p.protocol_family,
            ProtocolFamily::OpenaiChatCompletions,
            "{id} OpenAI wire"
        );
    }
    let zai = cloud_preset("zai").unwrap_or_else(|| panic!("zai"));
    assert_eq!(zai.alt_base_urls, &["https://open.bigmodel.cn/api/paas/v4"]);
    let sf = cloud_preset("siliconflow").unwrap_or_else(|| panic!("siliconflow"));
    assert_eq!(sf.alt_base_urls, &["https://api.siliconflow.cn/v1"]);
    assert!(
        cloud_preset("custom").is_none(),
        "custom stays outside preset catalog"
    );
}

#[test]
fn huggingface_key_check_url_and_related_host_guard() {
    let hf = cloud_preset("huggingface").unwrap_or_else(|| panic!("hf"));
    let kc = hf
        .key_check
        .unwrap_or_else(|| panic!("hf key_check present"));
    let url = key_check_url(hf.default_base_url, &kc).unwrap_or_else(|e| panic!("kurl: {e}"));
    assert_eq!(url, "https://huggingface.co/api/whoami-v2");
    assert!(
        key_check_url("https://attacker.invalid/v1", &kc).is_err(),
        "cross-host key_check refuses unrelated base host"
    );
    assert!(cloud_preset("nvidia")
        .unwrap_or_else(|| panic!("nv"))
        .key_check
        .is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn loopback_public_catalog_presets_fetch_models_but_never_false_verify_test() {
    for preset_id in PUBLIC_CATALOG_IDS {
        let suffix = url_suffix(
            cloud_preset(preset_id)
                .unwrap_or_else(|| panic!("p {preset_id}"))
                .default_base_url,
        );
        let models_path = format!("{suffix}/models");
        let expected_path = models_path.clone();
        let srv = LoopbackServer::start(move |req| {
            if req.path == expected_path {
                return TestReply::json(
                    200,
                    r#"{"object":"list","data":[{"id":"pub-model-1"},{"id":"pub-model-2"}]}"#,
                );
            }
            TestReply::json(404, r#"{"error":"wrong path"}"#)
        });
        let loop_base = srv.url(&suffix);
        let fetched = fetch_models(&fetch_input(&loop_base, preset_id, "bogus-key"))
            .await
            .unwrap_or_else(|e| panic!("public fetch {preset_id} must succeed: {e}"));
        assert_eq!(fetched.models.len(), 2, "{preset_id} pulls models live");

        let out = test_connection(&fetch_input(&loop_base, preset_id, "bogus-key"))
            .await
            .unwrap_or_else(|e| panic!("test {preset_id}: {e}"));
        assert_eq!(
            out.status,
            CloudTestCategory::Unverified,
            "{preset_id} public model catalog must never report Key verified on a bogus key: {}",
            out.status_text
        );
        assert!(
            out.status_text.starts_with("Not verified"),
            "{preset_id} status_text={}",
            out.status_text
        );
        assert!(
            !out.detail.is_empty(),
            "{preset_id} gives next action in detail"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn loopback_key_required_new_presets_verify_good_and_reject_bad_key() {
    for preset_id in KEY_REQUIRED_NEW_IDS {
        let suffix = url_suffix(
            cloud_preset(preset_id)
                .unwrap_or_else(|| panic!("p {preset_id}"))
                .default_base_url,
        );
        let expected_models = format!("{suffix}/models");
        let srv = LoopbackServer::start(move |req| {
            if req.path != expected_models {
                return TestReply::json(404, r#"{"error":"wrong path"}"#);
            }
            if req.header("authorization") == Some("Bearer test-key-0001") {
                return TestReply::json(200, r#"{"data":[{"id":"good-model-1"}]}"#);
            }
            TestReply::json(
                401,
                r#"{"error":{"message":"Invalid API key","type":"invalid_api_key"}}"#,
            )
        });
        let loop_base = srv.url(&suffix);
        let ok = test_connection(&fetch_input(&loop_base, preset_id, KEY))
            .await
            .unwrap_or_else(|e| panic!("test ok {preset_id}: {e}"));
        assert_eq!(
            ok.status,
            CloudTestCategory::Verified,
            "{preset_id} good key verified: {}",
            ok.status_text
        );
        assert_eq!(ok.status_text, "Key verified");

        let bad = test_connection(&fetch_input(&loop_base, preset_id, "test-key-0001-wrong"))
            .await
            .unwrap_or_else(|e| panic!("test bad {preset_id}: {e}"));
        assert_eq!(
            bad.status,
            CloudTestCategory::InvalidKey,
            "{preset_id} bad key must be InvalidKey"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn loopback_all_13_new_presets_models_and_chat_hit_exact_suffixes() {
    const PINNED_PATHS: [(&str, &str); 13] = [
        ("nvidia", "/v1"),
        ("huggingface", "/v1"),
        ("meta", "/v1"),
        ("zai", "/api/paas/v4"),
        ("siliconflow", "/v1"),
        ("volcengine-ark", "/api/v3"),
        ("stepfun", "/v1"),
        ("deepinfra", "/v1/openai"),
        ("requesty", "/v1"),
        ("ollama-cloud", "/v1"),
        ("aimlapi", "/v1"),
        ("edenai", "/v3"),
        ("vercel-gateway", "/v1"),
    ];
    let chunk = json!({
        "id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m1",
        "choices": [{"index": 0, "delta": {"content": "CATALOG_EXP_OK"}, "finish_reason": "stop"}]
    });
    let sse = format!("data: {chunk}\n\ndata: [DONE]\n\n");
    for (preset_id, pinned_suffix) in PINNED_PATHS {
        let p = cloud_preset(preset_id).unwrap_or_else(|| panic!("preset {preset_id} exists"));
        let parsed = reqwest::Url::parse(p.default_base_url)
            .unwrap_or_else(|e| panic!("url {preset_id}: {e}"));
        assert_eq!(
            parsed.path(),
            pinned_suffix,
            "{preset_id} default URL path must equal independently pinned suffix"
        );
        let suffix = pinned_suffix;
        let expected_models_path = format!("{suffix}/models");
        let expected_chat_path = format!("{suffix}/chat/completions");
        let models_path_guard = expected_models_path.clone();
        let chat_path_guard = expected_chat_path.clone();
        let sse_reply = sse.clone();
        let srv = LoopbackServer::start(move |req| {
            if req.path == models_path_guard {
                return TestReply::json(200, r#"{"data":[{"id":"m1","context_length":65536}]}"#);
            }
            if req.path == chat_path_guard {
                return TestReply::text(200, "text/event-stream", &sse_reply);
            }
            TestReply::json(404, r#"{"error":"wrong suffix for preset"}"#)
        });

        let loop_base = srv.url(suffix);
        let fetched = fetch_models(&fetch_input(&loop_base, preset_id, KEY))
            .await
            .unwrap_or_else(|e| panic!("fetch_models {preset_id}: {e}"));
        assert_eq!(fetched.models[0].id, "m1");

        let eng = CloudOpenAiEngine::new(
            EngineId::new("catalog-eng"),
            loop_base,
            "m1".to_string(),
            KEY.to_string(),
            BTreeMap::new(),
            &[],
        )
        .unwrap_or_else(|e| panic!("engine new {preset_id}: {e}"));
        let m = ChatMessage::new(
            MessageId::new(),
            tessari_chat_types::ChatId::new(),
            Role::User,
            "ping".to_string(),
            std::time::SystemTime::now(),
        )
        .unwrap_or_else(|e| panic!("msg: {e}"));
        let cr = ChatRequest::new(
            tessari_chat_types::ChatId::new(),
            EngineId::new("catalog-eng"),
            vec![m],
            "m1".to_string(),
        )
        .unwrap_or_else(|e| panic!("req: {e}"));
        let events = tokio::time::timeout(Duration::from_secs(10), async {
            let mut s = eng.stream_chat(cr);
            let mut out = Vec::new();
            while let Some(ev) = s.next().await {
                out.push(ev);
                if out.len() > 50 {
                    break;
                }
            }
            out
        })
        .await
        .unwrap_or_else(|_| panic!("stream timed out {preset_id}"));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, Ok(EngineEvent::Token { delta: t }) if t == "CATALOG_EXP_OK")),
            "{preset_id} token missing"
        );
        assert!(
            events.iter().any(|e| matches!(e, Ok(EngineEvent::Done))),
            "{preset_id} Done missing"
        );

        let snap = srv.snapshot();
        let paths: Vec<&str> = snap.iter().map(|r| r.path.as_str()).collect();
        assert_eq!(
            paths,
            vec![expected_models_path.as_str(), expected_chat_path.as_str()],
            "{preset_id} paths"
        );
    }
}

#[test]
fn featured_25_presets_exact_default_base_urls_and_protocol_families_match_sources() {
    let expected = [
        (
            "openrouter",
            "https://openrouter.ai/api/v1",
            ProtocolFamily::OpenaiChatCompletions,
        ),
        (
            "kimi-subscription",
            "https://api.kimi.ai/coding/v1",
            ProtocolFamily::OpenaiChatCompletions,
        ),
        (
            "moonshot",
            "https://api.moonshot.ai/v1",
            ProtocolFamily::OpenaiChatCompletions,
        ),
        (
            "openai",
            "https://api.openai.com/v1",
            ProtocolFamily::OpenaiChatCompletions,
        ),
        (
            "anthropic",
            "https://api.anthropic.com/v1",
            ProtocolFamily::AnthropicMessages,
        ),
        (
            "gemini",
            "https://generativelanguage.googleapis.com/v1beta/openai",
            ProtocolFamily::OpenaiChatCompletions,
        ),
        (
            "deepseek",
            "https://api.deepseek.com/v1",
            ProtocolFamily::OpenaiChatCompletions,
        ),
        (
            "groq",
            "https://api.groq.com/openai/v1",
            ProtocolFamily::OpenaiChatCompletions,
        ),
        (
            "xai",
            "https://api.x.ai/v1",
            ProtocolFamily::OpenaiChatCompletions,
        ),
        (
            "mistral",
            "https://api.mistral.ai/v1",
            ProtocolFamily::OpenaiChatCompletions,
        ),
        (
            "qwen",
            "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
            ProtocolFamily::OpenaiChatCompletions,
        ),
        (
            "minimax",
            "https://api.minimax.io/v1",
            ProtocolFamily::OpenaiChatCompletions,
        ),
        (
            "nvidia",
            "https://integrate.api.nvidia.com/v1",
            ProtocolFamily::OpenaiChatCompletions,
        ),
        (
            "huggingface",
            "https://router.huggingface.co/v1",
            ProtocolFamily::OpenaiChatCompletions,
        ),
        (
            "meta",
            "https://api.meta.ai/v1",
            ProtocolFamily::OpenaiChatCompletions,
        ),
        (
            "zai",
            "https://api.z.ai/api/paas/v4",
            ProtocolFamily::OpenaiChatCompletions,
        ),
        (
            "siliconflow",
            "https://api.siliconflow.com/v1",
            ProtocolFamily::OpenaiChatCompletions,
        ),
        (
            "volcengine-ark",
            "https://ark.cn-beijing.volces.com/api/v3",
            ProtocolFamily::OpenaiChatCompletions,
        ),
        (
            "stepfun",
            "https://api.stepfun.com/v1",
            ProtocolFamily::OpenaiChatCompletions,
        ),
        (
            "deepinfra",
            "https://api.deepinfra.com/v1/openai",
            ProtocolFamily::OpenaiChatCompletions,
        ),
        (
            "requesty",
            "https://router.requesty.ai/v1",
            ProtocolFamily::OpenaiChatCompletions,
        ),
        (
            "ollama-cloud",
            "https://ollama.com/v1",
            ProtocolFamily::OpenaiChatCompletions,
        ),
        (
            "aimlapi",
            "https://api.aimlapi.com/v1",
            ProtocolFamily::OpenaiChatCompletions,
        ),
        (
            "edenai",
            "https://api.edenai.run/v3",
            ProtocolFamily::OpenaiChatCompletions,
        ),
        (
            "vercel-gateway",
            "https://ai-gateway.vercel.sh/v1",
            ProtocolFamily::OpenaiChatCompletions,
        ),
    ];
    assert_eq!(expected.len(), 25);
    assert_eq!(
        cloud_preset_catalog().len(),
        expected.len() + 4,
        "GOAL-019 appends 4 subscription presets without changing the 25 original literals"
    );
    for (id, base, fam) in expected {
        let p = cloud_preset(id).unwrap_or_else(|| panic!("preset {id}"));
        assert_eq!(p.default_base_url, base, "{id} base");
        assert_eq!(p.protocol_family, fam, "{id} family");
        let urls = models_urls(base).unwrap_or_else(|e| panic!("urls {id}: {e}"));
        assert_eq!(
            urls.first().map(String::as_str),
            Some(format!("{base}/models").as_str()),
            "{id} models url"
        );
    }
}
