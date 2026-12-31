//! Regression tests for compaction truthfulness, model resolution, mid-turn threshold
//! and missing-usage estimation (user directives 2026-12-29).

use std::sync::{Arc, Mutex};

use futures::stream::BoxStream;
use tessari_chat_core::chats::Role;
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_types::ChatId;

use super::load_compaction;
use crate::hook_test_support::{build_store, open_storage, TempDir};
use tessari_chat_storage::Storage;

struct ModelNameProbeEngine {
    models: Mutex<Vec<String>>,
}

impl Engine for ModelNameProbeEngine {
    fn stream_chat(
        &self,
        request: ChatRequest,
    ) -> BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        if let Ok(mut list) = self.models.lock() {
            list.push(request.model.clone());
        }
        Box::pin(futures::stream::iter([
            Ok(EngineEvent::Token {
                delta: "PROBE_SUMMARY".to_string(),
            }),
            Ok(EngineEvent::Done),
        ]))
    }
}

struct FailingSummaryEngine;

impl Engine for FailingSummaryEngine {
    fn stream_chat(
        &self,
        _request: ChatRequest,
    ) -> BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        Box::pin(futures::stream::iter(vec![Err(
            tessari_chat_core::Error::Engine("simulated provider 404 model_not_found".to_string()),
        )]))
    }
}

pub(super) async fn seed_titled_chat(
    storage: &Storage,
    title: &str,
    count: usize,
    chars_per_msg: usize,
) -> ChatId {
    let chat = storage
        .chats()
        .create_chat(Some(title.to_string()), None)
        .await
        .unwrap_or_else(|e| panic!("create chat: {e}"));
    for i in 0..count {
        let body = format!(
            "EARLY_LINE_{i:02}_{}",
            "word ".repeat(chars_per_msg / 5 + 1)
        );
        storage
            .chats()
            .append_message_with_reasoning(chat.id(), Role::User, body, Vec::new(), None)
            .await
            .unwrap_or_else(|e| panic!("append msg {i}: {e}"));
    }
    chat.id()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn manual_compact_uses_engine_model_id_not_chat_title() {
    let dir = TempDir::new("compact-model-name");
    let storage = open_storage(&dir.0).await;
    let chat_id = seed_titled_chat(&storage, "My Russian Project Title", 26, 20).await;
    let engine = Arc::new(ModelNameProbeEngine {
        models: Mutex::new(Vec::new()),
    });
    let store = build_store(&dir.0, &storage, engine.clone());

    let result = store.compact_chat(chat_id).await;
    assert_eq!(
        result,
        Ok(true),
        "control: compaction must apply on 26 messages"
    );
    let models = engine.models.lock().map(|m| m.clone()).unwrap_or_default();
    assert_eq!(models.len(), 1, "one summary model call expected");
    assert_ne!(
        models[0], "My Russian Project Title",
        "summary request must never send chat title as model name"
    );
    assert_eq!(
        models[0], "pg6-scripted",
        "manual compact must resolve model from engine/store context like a normal turn"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn manual_compact_summary_failure_surfaces_err_not_false() {
    let dir = TempDir::new("compact-err");
    let storage = open_storage(&dir.0).await;
    let long_chat = seed_titled_chat(&storage, "long chat", 26, 20).await;
    let store = build_store(&dir.0, &storage, Arc::new(FailingSummaryEngine));

    let result = store.compact_chat(long_chat).await;
    assert!(
        result.is_err(),
        "summary model failure must be Err surfaced to user, got {result:?}"
    );
    let err_text = result.err().unwrap_or_default();
    assert!(
        err_text.contains("simulated provider 404"),
        "error must preserve underlying provider reason, got {err_text:?}"
    );
    assert!(
        load_compaction(&storage.settings(), long_chat)
            .await
            .is_none(),
        "failed summary must not persist a checkpoint"
    );

    // Control arm: genuinely short chat (<= keep_recent) stays non-error Ok(false).
    let short_chat = seed_titled_chat(&storage, "short chat", 2, 5).await;
    let short_store = build_store(&dir.0, &storage, Arc::new(FailingSummaryEngine));
    assert_eq!(
        short_store.compact_chat(short_chat).await,
        Ok(false),
        "not-applicable short chat must remain Ok(false) (distinct from failure)"
    );
}

struct FlakyOnceTransientEngine {
    calls: std::sync::atomic::AtomicUsize,
}

impl Engine for FlakyOnceTransientEngine {
    fn stream_chat(
        &self,
        _request: ChatRequest,
    ) -> BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        let n = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let items: Vec<tessari_chat_core::Result<EngineEvent>> = if n == 0 {
            vec![Err(tessari_chat_core::Error::Engine(
                "error sending request for url: connection reset by peer".to_string(),
            ))]
        } else {
            vec![
                Ok(EngineEvent::Token {
                    delta: "RETRIED_SUMMARY_OK".to_string(),
                }),
                Ok(EngineEvent::Done),
            ]
        };
        Box::pin(futures::stream::iter(items))
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn manual_compact_records_slash_command_row_and_retries_transient_failure() {
    let dir = TempDir::new("compact-transient-retry");
    let storage = open_storage(&dir.0).await;
    let chat_id = seed_titled_chat(&storage, "chat", 26, 20).await;
    let engine = Arc::new(FlakyOnceTransientEngine {
        calls: std::sync::atomic::AtomicUsize::new(0),
    });
    let store = build_store(&dir.0, &storage, engine.clone());
    assert_eq!(
        store.compact_chat(chat_id).await,
        Ok(true),
        "transient failure must be retried"
    );
    assert_eq!(
        engine.calls.load(std::sync::atomic::Ordering::SeqCst),
        2,
        "exactly one retry ran (first failed, second succeeded)"
    );

    let chat = storage
        .chats()
        .get_chat(chat_id)
        .await
        .unwrap_or_else(|e| panic!("get chat: {e}"));
    assert!(
        chat.messages()
            .iter()
            .any(|m| m.role() == Role::User && m.content() == "/compact"),
        "/compact must be persisted as a user row in chat history"
    );

    let answer_engine =
        crate::hook_test_support::RecordingEngine::new(vec![crate::hook_test_support::text_turn(
            "ok after compact",
        )]);
    let store2 = build_store(&dir.0, &storage, answer_engine.clone());
    crate::hook_test_support::run_turn(
        &store2,
        chat_id,
        "first message after compaction",
        tessari_chat_ui::ComposerMode::ChatOnly,
    )
    .await;
    let wire = answer_engine.request_text(0);
    assert!(
        wire.contains("RETRIED_SUMMARY_OK"),
        "wire leads with compacted summary: {wire}"
    );
    assert!(
        wire.contains("/compact"),
        "persisted /compact row reaches model context: {wire}"
    );
    assert!(
        wire.contains("first message after compaction"),
        "first message after compaction reaches model context"
    );
    assert!(
        !wire.contains("EARLY_LINE_00_"),
        "pre-compact row stays hidden"
    );
}
