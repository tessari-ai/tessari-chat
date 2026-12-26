//! TDD tests for persistent, repeatable, truthful compaction (`W9-NB-1..3`).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use futures::stream;
use futures::stream::BoxStream;
use tessari_chat_core::chats::Role;
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_ui::app_settings::ContextFillAction;
use tessari_chat_ui::ComposerMode;

use super::{from_unix_ms, load_compaction, unix_ms, CHAT_COMPACTION_KEY_PREFIX};
use crate::hook_test_support::{
    build_store, open_storage, run_turn, text_turn, RecordingEngine, TempDir,
};
use tessari_chat_storage::Storage;

async fn seed_chat_messages(storage: &Storage, count: usize) -> tessari_chat_types::ChatId {
    let chat = storage
        .chats()
        .create_chat(Some("compaction tdd chat".to_string()), None)
        .await
        .unwrap_or_else(|e| panic!("create chat: {e}"));
    for i in 0..count {
        let role = if i % 2 == 0 {
            Role::User
        } else {
            Role::Assistant
        };
        storage
            .chats()
            .append_message_with_reasoning(
                chat.id(),
                role,
                format!("EARLY_LINE_{i:02}_payload"),
                Vec::new(),
                None,
            )
            .await
            .unwrap_or_else(|e| panic!("append message {i}: {e}"));
    }
    chat.id()
}

fn summary_events(text: &str) -> Vec<EngineEvent> {
    vec![
        EngineEvent::Token {
            delta: text.to_string(),
        },
        EngineEvent::Done,
    ]
}

struct WindowSummaryEngine {
    window: u64,
    prompt_tokens: u64,
    calls: AtomicUsize,
}

impl Engine for WindowSummaryEngine {
    fn stream_chat(
        &self,
        _request: ChatRequest,
    ) -> BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        let n = self.calls.fetch_add(1, Ordering::SeqCst);
        let events = if n == 0 {
            vec![
                EngineEvent::Token {
                    delta: "first answer".to_string(),
                },
                EngineEvent::Usage {
                    prompt_tokens: self.prompt_tokens,
                    completion_tokens: 5,
                    reasoning_tokens: 0,
                },
                EngineEvent::Done,
            ]
        } else {
            summary_events("SUMMARY_FOR_AUTO_FILL")
        };
        Box::pin(stream::iter(events.into_iter().map(Ok)))
    }

    fn context_window(&self) -> Option<u64> {
        Some(self.window)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compaction_persists_and_applies_in_fresh_store_without_ram_map() {
    let dir = TempDir::new("nb1-persist");
    let storage = open_storage(&dir.0).await;
    let chat_id = seed_chat_messages(&storage, 26).await;
    let engine1 = RecordingEngine::new(vec![summary_events("PERSISTED_SUMMARY_MARKER_1")]);
    let store1 = build_store(&dir.0, &storage, engine1.clone());
    assert_eq!(store1.compact_chat(chat_id).await, Ok(true));
    assert_eq!(engine1.call_count(), 1);

    assert!(CHAT_COMPACTION_KEY_PREFIX.starts_with("chat_compaction:"));
    let saved = load_compaction(&storage.settings(), chat_id).await;
    let saved =
        saved.unwrap_or_else(|| panic!("compaction checkpoint must be persisted in settings"));
    assert_eq!(saved.summary, "PERSISTED_SUMMARY_MARKER_1");

    // Fresh StorageStore has a brand-new empty RAM `compactions` map (restart condition).
    let engine2 = RecordingEngine::new(vec![text_turn("post restart answer")]);
    let store2 = build_store(&dir.0, &storage, engine2.clone());
    assert!(store2
        .compactions
        .lock()
        .map(|m| m.is_empty())
        .unwrap_or(false));
    let events = run_turn(
        &store2,
        chat_id,
        "after restart prompt",
        ComposerMode::ChatOnly,
    )
    .await;
    assert!(!events.is_empty(), "stream produced events");
    let wire = engine2.request_text(0);
    assert!(
        wire.contains("Summary of the earlier conversation:")
            && wire.contains("PERSISTED_SUMMARY_MARKER_1"),
        "fresh store wire history must lead with persisted summary note, got: {wire}"
    );
    assert!(
        !wire.contains("EARLY_LINE_00_payload"),
        "pre-compaction row must stay hidden from model wire after restart: {wire}"
    );
    assert!(
        wire.contains("EARLY_LINE_25_payload"),
        "kept recent tail row must remain visible after restart: {wire}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn second_compact_on_same_chat_updates_summary_checkpoint() {
    let dir = TempDir::new("nb2-repeat");
    let storage = open_storage(&dir.0).await;
    let chat_id = seed_chat_messages(&storage, 26).await;
    let engine = RecordingEngine::new(vec![
        summary_events("SUMMARY_ROUND_ONE"),
        summary_events("SUMMARY_ROUND_TWO"),
    ]);
    let store = build_store(&dir.0, &storage, engine.clone());
    assert_eq!(store.compact_chat(chat_id).await, Ok(true));
    let second = store.compact_chat(chat_id).await;
    assert_eq!(
        second,
        Ok(true),
        "second /compact on same chat must run again instead of one-shot lock"
    );
    assert_eq!(
        engine.call_count(),
        2,
        "both summary model calls must actually run"
    );
    let saved = load_compaction(&storage.settings(), chat_id)
        .await
        .unwrap_or_else(|| panic!("updated compaction must persist"));
    assert_eq!(
        saved.summary, "SUMMARY_ROUND_TWO",
        "second compaction overwrites prior summary"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn auto_compact_unapplied_emits_notify_only_not_compacted_banner() {
    let dir = TempDir::new("nb3-false");
    let storage = open_storage(&dir.0).await;
    // Only 2 messages -> <= keep_recent (2) so compaction returns false.
    let chat_id = seed_chat_messages(&storage, 2).await;
    let mut settings = tessari_chat_ui::app_settings::AppSettings::default();
    settings.context.action = ContextFillAction::CompactHistory;
    settings.context.compact_threshold_pct = 20;
    settings.context.keep_recent_messages = 4;
    storage
        .settings()
        .set("app_settings", &settings)
        .await
        .unwrap_or_else(|e| panic!("save app_settings: {e}"));
    let engine = Arc::new(WindowSummaryEngine {
        window: 1000,
        prompt_tokens: 950,
        calls: AtomicUsize::new(0),
    });
    let store = build_store(&dir.0, &storage, engine.clone());
    let events = run_turn(
        &store,
        chat_id,
        "small chat question",
        ComposerMode::ChatOnly,
    )
    .await;
    let fills: Vec<ContextFillAction> = events
        .iter()
        .filter_map(|e| match e {
            crate::store::StreamEvent::ContextFill { action, .. } => Some(*action),
            _ => None,
        })
        .collect();
    assert_eq!(
        fills,
        vec![ContextFillAction::NotifyOnly],
        "unapplied auto-compact must emit NotifyOnly (truthful X% full banner), got fills {fills:?}"
    );
    assert_eq!(
        engine.calls.load(Ordering::SeqCst),
        1,
        "no summary model call should run when nothing to compact"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn auto_compact_applied_emits_compact_history_control() {
    let dir = TempDir::new("nb3-true");
    let storage = open_storage(&dir.0).await;
    let chat_id = seed_chat_messages(&storage, 26).await;
    let mut settings = tessari_chat_ui::app_settings::AppSettings::default();
    settings.context.action = ContextFillAction::CompactHistory;
    settings.context.compact_threshold_pct = 20;
    settings.context.keep_recent_messages = 2;
    storage
        .settings()
        .set("app_settings", &settings)
        .await
        .unwrap_or_else(|e| panic!("save app_settings: {e}"));
    let engine = Arc::new(WindowSummaryEngine {
        window: 1000,
        prompt_tokens: 950,
        calls: AtomicUsize::new(0),
    });
    let store = build_store(&dir.0, &storage, engine.clone());
    let events = run_turn(
        &store,
        chat_id,
        "long chat question",
        ComposerMode::ChatOnly,
    )
    .await;
    let fills: Vec<ContextFillAction> = events
        .iter()
        .filter_map(|e| match e {
            crate::store::StreamEvent::ContextFill { action, .. } => Some(*action),
            _ => None,
        })
        .collect();
    assert_eq!(
        engine.calls.load(Ordering::SeqCst),
        2,
        "control: summary model call DID run for long chat"
    );
    assert_eq!(
        fills,
        vec![ContextFillAction::CompactHistory],
        "control: applied auto-compact must still emit CompactHistory, got {fills:?}"
    );
}

#[test]
fn unix_ms_roundtrip_preserves_exact_millisecond_boundary() {
    use std::time::{Duration, UNIX_EPOCH};
    let t0 = UNIX_EPOCH + Duration::from_millis(1_700_000_000_123);
    assert_eq!(unix_ms(t0), 1_700_000_000_123);
    assert_eq!(from_unix_ms(unix_ms(t0)), Some(t0));
    let pre_epoch = UNIX_EPOCH - Duration::from_millis(5);
    assert_eq!(unix_ms(pre_epoch), 0);
}
