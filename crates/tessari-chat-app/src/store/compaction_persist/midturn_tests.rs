//! Regression tests for mid-turn context threshold and missing-usage estimation.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use futures::stream::BoxStream;
use tessari_chat_core::chats::Role;
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_ui::app_settings::ContextFillAction;
use tessari_chat_ui::ComposerMode;

use super::behavior_tests::seed_titled_chat;
use super::load_compaction;
use crate::hook_test_support::{
    build_store, new_chat_with_dir, open_storage, run_turn, text_turn, tool_turn, write_file,
    RecordingEngine, TempDir,
};

struct MidTurnEngine {
    inner: Arc<RecordingEngine>,
    window: u64,
}

impl Engine for MidTurnEngine {
    fn stream_chat(
        &self,
        request: ChatRequest,
    ) -> BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        self.inner.stream_chat(request)
    }

    fn context_window(&self) -> Option<u64> {
        Some(self.window)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn auto_compact_fires_between_tool_rounds_before_next_model_call() {
    let dir = TempDir::new("compact-mid-turn");
    let storage = open_storage(&dir.0).await;
    let chat = new_chat_with_dir(&storage, &dir.0).await;
    let chat_id = chat.id();
    for i in 0..26 {
        storage
            .chats()
            .append_message_with_reasoning(
                chat_id,
                Role::User,
                format!("EARLY_LINE_{i:02}_{}", "a".repeat(115)),
                Vec::new(),
                None,
            )
            .await
            .unwrap_or_else(|e| panic!("seed msg {i}: {e}"));
    }
    write_file(&dir.0.join("big.txt"), &"0123456789abcdef\n".repeat(900));

    let mut settings = tessari_chat_ui::app_settings::AppSettings::default();
    settings.context.action = ContextFillAction::CompactHistory;
    settings.context.compact_threshold_pct = 20;
    settings.context.keep_recent_messages = 2;
    storage
        .settings()
        .set("app_settings", &settings)
        .await
        .unwrap_or_else(|e| panic!("save app_settings: {e}"));

    // Round 1 reports 2400/4000 = 60% usage (<80% threshold); read tool output then
    // pushes the next prompt over the 80% threshold BEFORE round 2 is sent.
    let engine = Arc::new(MidTurnEngine {
        inner: RecordingEngine::new(vec![
            rd_script_rebuild(),
            text_turn("MID_TURN_SUMMARY_MARKER"),
            text_turn("FINAL_AFTER_COMPACT"),
        ]),
        window: 4_000,
    });

    let store = build_store(&dir.0, &storage, engine.clone());
    let events = run_turn(&store, chat_id, "inspect big file", ComposerMode::Auto).await;
    let event_summary: Vec<String> = events
        .iter()
        .map(|e| {
            let s = format!("{e:?}");
            s.chars().take(120).collect::<String>()
        })
        .collect();

    let requests = engine.inner.requests();
    assert_eq!(
        requests.len(),
        3,
        "expected round-1 tool call, mid-turn summary call, then final round-2 reply; got {} model calls; events: {event_summary:?}",
        requests.len()
    );
    let last_prompt = engine.inner.request_text(requests.len().saturating_sub(1));
    assert!(
        last_prompt.contains("MID_TURN_SUMMARY_MARKER"),
        "round-2 model prompt must include mid-turn summary; event summary: {event_summary:?}"
    );
    assert!(
        !last_prompt.contains("EARLY_LINE_00_"),
        "round-2 model prompt must no longer carry compacted early messages"
    );
}

fn rd_script_rebuild() -> Vec<EngineEvent> {
    let mut s = tool_turn("rd_mid", "read", r#"{"file_path":"big.txt","limit":600}"#);
    s.insert(
        1,
        EngineEvent::Usage {
            prompt_tokens: 2400,
            completion_tokens: 12,
            reasoning_tokens: 0,
        },
    );
    s
}

struct ZeroUsageEngine {
    calls: AtomicUsize,
    window: u64,
}

impl Engine for ZeroUsageEngine {
    fn stream_chat(
        &self,
        _request: ChatRequest,
    ) -> BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        let n = self.calls.fetch_add(1, Ordering::SeqCst);
        let events = if n == 0 {
            vec![
                EngineEvent::Token {
                    delta: "ok".to_string(),
                },
                EngineEvent::Usage {
                    prompt_tokens: 0,
                    completion_tokens: 3,
                    reasoning_tokens: 0,
                },
                EngineEvent::Done,
            ]
        } else {
            vec![
                EngineEvent::Token {
                    delta: "ZERO_USAGE_SUMMARY".to_string(),
                },
                EngineEvent::Done,
            ]
        };
        Box::pin(futures::stream::iter(events.into_iter().map(Ok)))
    }

    fn context_window(&self) -> Option<u64> {
        Some(self.window)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn auto_compact_does_not_treat_zero_provider_usage_as_empty_context() {
    let dir = TempDir::new("compact-zero-usage");
    let storage = open_storage(&dir.0).await;
    let chat_id = seed_titled_chat(&storage, "dense chat", 26, 400).await;

    let mut settings = tessari_chat_ui::app_settings::AppSettings::default();
    settings.context.action = ContextFillAction::CompactHistory;
    settings.context.compact_threshold_pct = 20;
    settings.context.keep_recent_messages = 2;
    storage
        .settings()
        .set("app_settings", &settings)
        .await
        .unwrap_or_else(|e| panic!("save app_settings: {e}"));

    let engine = Arc::new(ZeroUsageEngine {
        calls: AtomicUsize::new(0),
        window: 2_000,
    });
    let store = build_store(&dir.0, &storage, engine.clone());
    let _ = run_turn(&store, chat_id, "next prompt", ComposerMode::ChatOnly).await;

    assert!(
        load_compaction(&storage.settings(), chat_id)
            .await
            .is_some(),
        "with window=2000 and ~10K chars history, threshold must trigger from estimate even when provider usage is 0"
    );
    assert!(
        engine.calls.load(Ordering::SeqCst) >= 2,
        "summary model call must have run for compacted chat"
    );
}
