//! W1 TDD RED tests: partial round survival on stream error, core tool budget, cloud context resolution.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use futures::stream::{self, BoxStream};
use futures::StreamExt;
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_storage::Storage;
use tessari_chat_types::CloudModelOption;
use tessari_chat_types::EngineId;
use tessari_chat_ui::views::{ChatStore, StreamEvent};
use tessari_chat_ui::ComposerMode;

use crate::cloud_bridge::cloud_context_window_for_model;
use crate::loop_guard::{focus_tools_for_turn, AUTO_TURN_TOOL_BUDGET};
use crate::store::{StorageServices, StorageStore};

const PROMPT_NAMED_TOOLS_DROPS_BASH: &str =
    "call skill read_skill_ref web_search web_fetch glob read then run cargo build";
const CORE_NINE: [&str; 9] = [
    "read",
    "write",
    "edit",
    "glob",
    "grep",
    "bash",
    "skill",
    "todo_write",
    "read_skill_ref",
];

struct PartialThenFailEngine {
    calls: AtomicUsize,
}

impl Engine for PartialThenFailEngine {
    fn stream_chat(
        &self,
        _request: ChatRequest,
    ) -> BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        let n = self.calls.fetch_add(1, Ordering::SeqCst);
        let items: Vec<tessari_chat_core::Result<EngineEvent>> = if n == 0 {
            vec![
                Ok(EngineEvent::ToolCall {
                    id: "call_glob_1".to_string(),
                    name: "glob".to_string(),
                    arguments: "{\"pattern\":\"Cargo.toml\"}".to_string(),
                }),
                Ok(EngineEvent::FinishReason {
                    reason: "tool_calls".to_string(),
                }),
                Ok(EngineEvent::Done),
            ]
        } else {
            vec![
                Ok(EngineEvent::Reasoning { delta: "thinking about partial result".to_string() }),
                Ok(EngineEvent::Token { delta: "Partial answer before drop".to_string() }),
                Err(tessari_chat_core::Error::Engine(
                    "error sending request for url (https://api.kimi.ai/coding/v1/chat/completions)".to_string(),
                )),
            ]
        };
        Box::pin(stream::iter(items))
    }

    fn context_window(&self) -> Option<u64> {
        None
    }
}

pub(crate) fn build_store_with_engine(
    base: &std::path::Path,
    storage: &Storage,
    engine: Arc<dyn Engine>,
) -> StorageStore {
    let services = StorageServices {
        chats: storage.chats(),
        skills: storage.skills(),
        engines: storage.engines(),
        model_settings: storage.model_settings(),
        settings: storage.settings(),
        mcp_servers: storage.mcp_servers(),
        cloud_providers: storage.cloud_providers(),
    };
    StorageStore::new(
        services,
        base.join("engines"),
        vec![("installed", base.join("skills"))],
        engine,
        EngineId::new("w1-fail-engine"),
        "w1-fail-engine".to_string(),
        tessari_chat_infrastructure::models_discovery::ModelDiscovery::default(),
    )
}

#[test]
fn w1ux_failed_round_persists_partial_text_and_emits_store_synced_chat() {
    crate::runtime::tokio_runtime().block_on(async {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let n = SEQ.fetch_add(1, Ordering::SeqCst);
        let base = std::env::temp_dir().join(format!("w1-stream-fail-{}-{n}", std::process::id()));
        let storage = Storage::in_memory().await.expect("in_memory storage");
        let engine = Arc::new(PartialThenFailEngine { calls: AtomicUsize::new(0) });
        let store = build_store_with_engine(&base, &storage, engine);
        let chat = store.create_chat(None).await.expect("create chat");
        let cid = chat.id();

        let mut stream = store.stream_reply(
            cid,
            "Inspect folder".to_string(),
            Vec::new(),
            ComposerMode::Auto,
            Default::default(),
            None,
        );
        let events = tokio::time::timeout(std::time::Duration::from_secs(20), async {
            let mut out = Vec::new();
            while let Some(ev) = stream.next().await {
                out.push(ev);
            }
            out
        })
        .await
        .expect("stream drain within 20s");

        assert!(events.iter().any(Result::is_err), "expected turn error event");

        let persisted = storage.chats().get_chat(cid).await.expect("get persisted chat");
        let has_partial = persisted
            .messages()
            .iter()
            .any(|m| m.role() == tessari_chat_core::chats::Role::Assistant
                && m.content().contains("Partial answer before drop"));
        assert!(
            has_partial,
            "partial assistant text produced before network drop must be persisted on error; rows={:?}",
            persisted.messages().iter().map(|m| (m.role(), m.content())).collect::<Vec<_>>()
        );

        let has_synced_chat_event = events.iter().any(|e| {
            matches!(e, Ok(StreamEvent::Chat(c)) if c.messages().iter().any(|m| m.content().contains("Partial answer before drop")))
        });
        assert!(
            has_synced_chat_event,
            "worker must emit a fresh store-backed StreamEvent::Chat carrying persisted rows after error"
        );
        let _ = std::fs::remove_dir_all(PathBuf::from(&base));
    });
}

#[test]
fn w1ux_focus_auto_never_starves_core_nine_including_bash() {
    let focused = focus_tools_for_turn(ComposerMode::Auto, PROMPT_NAMED_TOOLS_DROPS_BASH);
    let names: Vec<&str> = focused.iter().map(|t| t.name.as_str()).collect();
    for core in CORE_NINE {
        assert!(
            names.contains(&core),
            "core tool {core} starved by focus budget; got {names:?}"
        );
    }
    assert!(focused.len() <= AUTO_TURN_TOOL_BUDGET);
}

#[test]
fn w1ux_cloud_context_window_resolution_falls_back_to_curated_and_default() {
    let cache = vec![CloudModelOption {
        id: "m-cache".to_string(),
        label: "m-cache".to_string(),
        context_length: Some(262_144),
        owned_by: None,
        supports_images: None,
    }];
    assert_eq!(
        cloud_context_window_for_model(&cache, "kimi-subscription", "m-cache"),
        Some(262_144),
        "control arm: live models_cache context_length must win"
    );
    assert_eq!(
        cloud_context_window_for_model(&[], "kimi-subscription", "k3.2-flash"),
        Some(1_048_576),
        "curated preset context_length must be used when models_cache lacks it"
    );
    assert_eq!(
        cloud_context_window_for_model(&[], "custom", "unknown-model"),
        Some(131_072),
        "unknown cloud model must still get conservative default window for context meter"
    );
}

struct ToolSearchProbeEngine {
    seen_tools: std::sync::Mutex<Vec<Vec<String>>>,
    query_args: String,
}

impl Engine for ToolSearchProbeEngine {
    fn stream_chat(
        &self,
        request: ChatRequest,
    ) -> BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        let names: Vec<String> = request.tools.iter().map(|t| t.name.clone()).collect();
        let n = self
            .seen_tools
            .lock()
            .map(|mut v| {
                v.push(names);
                v.len()
            })
            .unwrap_or(1);
        if n == 1 {
            let args = self.query_args.clone();
            Box::pin(stream::iter(vec![
                Ok(EngineEvent::ToolCall {
                    id: "ts-1".to_string(),
                    name: "tool_search".to_string(),
                    arguments: args,
                }),
                Ok(EngineEvent::Done),
            ]))
        } else {
            Box::pin(stream::iter(vec![
                Ok(EngineEvent::Token {
                    delta: "done".to_string(),
                }),
                Ok(EngineEvent::Done),
            ]))
        }
    }

    fn context_window(&self) -> Option<u64> {
        None
    }
}

fn run_tool_search_probe(
    query_args: String,
) -> (Vec<Vec<String>>, Vec<tessari_chat_core::chats::ChatMessage>) {
    crate::runtime::tokio_runtime().block_on(async {
        static SEQ: AtomicUsize = AtomicUsize::new(500);
        let n = SEQ.fetch_add(1, Ordering::SeqCst);
        let base = std::env::temp_dir().join(format!("w1-tool-search-{}-{n}", std::process::id()));
        let storage = Storage::in_memory().await.expect("in_memory storage");
        let engine = Arc::new(ToolSearchProbeEngine {
            seen_tools: std::sync::Mutex::new(Vec::new()),
            query_args,
        });
        let store = build_store_with_engine(&base, &storage, engine.clone());
        let chat = store.create_chat(None).await.expect("create chat");
        let mut s = store.stream_reply(
            chat.id(),
            "Prepare utility work".to_string(),
            Vec::new(),
            ComposerMode::Auto,
            Default::default(),
            None,
        );
        tokio::time::timeout(std::time::Duration::from_secs(20), async {
            while let Some(_ev) = s.next().await {}
        })
        .await
        .expect("drain within 20s");
        let seen = engine
            .seen_tools
            .lock()
            .map(|v| v.clone())
            .unwrap_or_default();
        let persisted = storage
            .chats()
            .get_chat(chat.id())
            .await
            .expect("get chat")
            .messages()
            .to_vec();
        let _ = std::fs::remove_dir_all(&base);
        (seen, persisted)
    })
}

// GOAL-020 B1 user directive + KV cache prefix stability: top-level tools stay
// frozen across all rounds of a turn; loaded schemas arrive in tool_search result.
#[test]
fn w1ux_tool_search_query_keeps_tools_frozen_and_returns_schema() {
    let prompt = "Prepare utility work";
    let initial_focused = focus_tools_for_turn(ComposerMode::Auto, prompt);
    let target_spec = tessari_chat_infrastructure::tools::tool_specs()
        .into_iter()
        .find(|s| !initial_focused.iter().any(|o| o.name == s.name))
        .expect("at least one non-focused catalog tool exists");
    let target = target_spec.name.clone();
    let query_args = serde_json::json!({ "query": target }).to_string();
    let (seen, persisted) = run_tool_search_probe(query_args);
    assert!(seen.len() >= 2, "expected 2 model rounds, saw {seen:?}");
    let r1 = &seen[0];
    assert!(
        r1.iter().any(|n| n == "tool_search"),
        "default Auto tool list must include tool_search meta tool; r1 has {} tools",
        r1.len()
    );
    assert!(
        r1.iter().all(|n| n != &target),
        "precondition: {target} not in initial focused tools {r1:?}"
    );
    let r2 = &seen[1];
    assert_eq!(
        r1, r2,
        "top-level offered tools must stay byte-identical after tool_search (KV cache prefix)"
    );
    assert!(
        r2.len() <= 14,
        "Auto native offer stays bounded at <=14 incl. tool_search: {}",
        r2.len()
    );
    assert!(
        persisted
            .iter()
            .any(|m| m.content().contains("[tool tool_search")
                && m.content().contains(&target_spec.parameters_json)
                && !m.content().contains("no such tool")),
        "tool_search result must carry target parameters_json schema: {:?}",
        persisted.iter().map(|m| m.content()).collect::<Vec<_>>()
    );
}

#[test]
fn w1ux_tool_search_load_all_keeps_tools_frozen_with_bounded_schemas() {
    let (seen, persisted) = run_tool_search_probe(
        "{\"query\":\"zzzz-no-such-tool-qqq\",\"load_all\":true}".to_string(),
    );
    assert!(seen.len() >= 2, "expected 2 model rounds");
    let expected_total = tessari_chat_infrastructure::tools::tool_specs().len();
    assert_eq!(expected_total, 42);
    let r1 = &seen[0];
    let r2 = &seen[1];
    assert_eq!(
        r1, r2,
        "load_all must not mutate top-level tools offered to engine"
    );
    assert!(
        r2.len() <= 14,
        "offered tools stay bounded <=14: {}",
        r2.len()
    );
    let ts_result = persisted
        .iter()
        .map(|m| m.content())
        .find(|c| c.contains("[tool tool_search"))
        .expect("persisted tool_search result");
    assert_eq!(
        ts_result.matches("Parameters (JSON schema):").count(),
        8,
        "load_all result must cap inline schemas at 8 with more-matches note: {ts_result}"
    );
    assert!(
        ts_result.contains("Showing 8 of"),
        "truncated load_all schema list must note remaining matches: {ts_result}"
    );
}

#[test]
fn w1ux_tool_search_empty_query_without_load_all_does_not_dump_catalog() {
    let pool = crate::loop_guard::offered_tools_for_mode(ComposerMode::Auto);
    let plain_empty = crate::loop_guard::search_catalog_tools(&pool, &[], "", false);
    assert!(
        plain_empty.is_empty(),
        "empty query without load_all must not dump the whole catalog (got {} tools)",
        plain_empty.len()
    );
    let plain_miss =
        crate::loop_guard::search_catalog_tools(&pool, &[], "zzzz-no-such-tool-qqq", false);
    assert!(
        plain_miss.is_empty(),
        "non-matching query must match 0 tools"
    );
    let all = crate::loop_guard::search_catalog_tools(&pool, &[], "zzzz-no-such-tool-qqq", true);
    assert_eq!(
        all.len(),
        tessari_chat_infrastructure::tools::tool_specs().len(),
        "load_all=true must load all catalog specs even with non-matching query"
    );

    let ro_pool = crate::loop_guard::offered_tools_for_mode(ComposerMode::ReadOnly);
    let ro_loaded = crate::loop_guard::search_catalog_tools(&ro_pool, &[], "bash write edit", true);
    assert!(
        ro_loaded
            .iter()
            .all(|spec| spec.name != "bash" && spec.name != "write" && spec.name != "edit"),
        "tool_search must never load tools outside the mode pool: {ro_loaded:?}"
    );
    let ro_loaded_all = crate::loop_guard::search_catalog_tools(&ro_pool, &[], "", true);
    assert!(ro_loaded_all
        .iter()
        .all(|s| ro_pool.iter().any(|p| p.name == s.name)));
}

struct TwoToolRoundEngine {
    calls: AtomicUsize,
}

impl Engine for TwoToolRoundEngine {
    fn stream_chat(
        &self,
        _request: ChatRequest,
    ) -> BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        let n = self.calls.fetch_add(1, Ordering::SeqCst);
        let items: Vec<tessari_chat_core::Result<EngineEvent>> = if n == 0 {
            vec![
                Ok(EngineEvent::ToolCall {
                    id: "c_write_1".to_string(),
                    name: "write".to_string(),
                    arguments: r#"{"file_path":"w2_probe.txt","content":"abc"}"#.to_string(),
                }),
                Ok(EngineEvent::ToolCall {
                    id: "c_glob_1".to_string(),
                    name: "glob".to_string(),
                    arguments: r#"{"pattern":"w2ux_no_match_*.zz"}"#.to_string(),
                }),
                Ok(EngineEvent::FinishReason {
                    reason: "tool_calls".to_string(),
                }),
                Ok(EngineEvent::Done),
            ]
        } else {
            vec![
                Ok(EngineEvent::Token {
                    delta: "done".to_string(),
                }),
                Ok(EngineEvent::FinishReason {
                    reason: "stop".to_string(),
                }),
                Ok(EngineEvent::Done),
            ]
        };
        Box::pin(stream::iter(items))
    }

    fn context_window(&self) -> Option<u64> {
        None
    }
}

#[test]
fn w2ux_worker_emits_tool_call_arguments_and_tool_finished_outcomes() {
    crate::runtime::tokio_runtime().block_on(async {
        static SEQ: AtomicUsize = AtomicUsize::new(900);
        let n = SEQ.fetch_add(1, Ordering::SeqCst);
        let base = std::env::temp_dir().join(format!("w2-tool-ev-{}-{n}", std::process::id()));
        let storage = Storage::in_memory().await.expect("in_memory storage");
        let engine = Arc::new(TwoToolRoundEngine {
            calls: AtomicUsize::new(0),
        });
        let store = build_store_with_engine(&base, &storage, engine);
        let chat = store.create_chat(None).await.expect("create chat");
        let mut s = store.stream_reply(
            chat.id(),
            "Run two tools in ReadOnly".to_string(),
            Vec::new(),
            ComposerMode::ReadOnly,
            Default::default(),
            None,
        );
        let events = tokio::time::timeout(std::time::Duration::from_secs(20), async {
            let mut out = Vec::new();
            while let Some(ev) = s.next().await {
                out.push(ev);
            }
            out
        })
        .await
        .expect("stream finishes within 20s");
        let mut saw_write_args = false;
        let mut finished: Vec<(String, bool)> = Vec::new();
        for ev in events.into_iter().flatten() {
            match ev {
                StreamEvent::ToolCall {
                    name, arguments, ..
                } if name == "write" => {
                    if arguments.contains("w2_probe.txt") {
                        saw_write_args = true;
                    }
                }
                StreamEvent::ToolFinished { name, failed, .. } => {
                    finished.push((name, failed));
                }
                _ => {}
            }
        }
        assert!(
            saw_write_args,
            "worker ToolCall event must carry full arguments JSON for target/size labels"
        );
        assert!(
            finished.iter().any(|(n, f)| n == "write" && *f),
            "write refused in ReadOnly must emit ToolFinished(failed=true), got {finished:?}"
        );
        assert!(
            finished.iter().any(|(n, f)| n == "glob" && !*f),
            "glob success must emit ToolFinished(failed=false), got {finished:?}"
        );
        let _ = std::fs::remove_dir_all(&base);
    });
}
