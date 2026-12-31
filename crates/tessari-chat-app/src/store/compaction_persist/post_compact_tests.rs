//! Post-compaction first message and slash command transcript/context integration tests.

use std::sync::Arc;

use tessari_chat_core::chats::Role;
use tessari_chat_core::engines::Engine;
use tessari_chat_ui::ComposerMode;

use crate::hook_test_support::{
    build_store, open_storage, run_turn, text_turn, RecordingEngine, TempDir,
};

fn dyn_eng<T: Engine + 'static>(engine: Arc<T>) -> Arc<dyn Engine> {
    engine
}

async fn seed_chat(
    storage: &tessari_chat_storage::Storage,
    count: usize,
) -> tessari_chat_types::ChatId {
    let chat = storage
        .chats()
        .create_chat(Some("post-compact tests".to_string()), None)
        .await
        .unwrap_or_else(|e| panic!("create chat: {e}"));
    for i in 0..count {
        storage
            .chats()
            .append_message(
                chat.id(),
                Role::User,
                format!("OLD_PRE_LINE_{i:02}"),
                Vec::new(),
            )
            .await
            .unwrap_or_else(|e| panic!("seed {i}: {e}"));
    }
    chat.id()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn post_compact_first_message_persisted_in_transcript_and_outgoing_wire() {
    let dir = TempDir::new("post-compact-first-msg");
    let storage = open_storage(&dir.0).await;
    let chat_id = seed_chat(&storage, 30).await;
    let mut settings = tessari_chat_ui::app_settings::AppSettings::default();
    settings.context.keep_recent_messages = 6;
    storage
        .settings()
        .set("app_settings", &settings)
        .await
        .unwrap_or_else(|e| panic!("save settings: {e}"));

    let summary_engine = RecordingEngine::new(vec![text_turn("SUMMARY_MARKER_POST_C")]);
    let store1 = build_store(&dir.0, &storage, dyn_eng(summary_engine));
    assert_eq!(
        store1.compact_chat(chat_id).await,
        Ok(true),
        "compaction applies"
    );

    let msg = "FIRST_USER_MESSAGE_RIGHT_AFTER_COMPACT_777";
    let answer_engine = RecordingEngine::new(vec![text_turn("assistant ack after compact")]);
    let store2 = build_store(&dir.0, &storage, dyn_eng(answer_engine.clone()));
    run_turn(&store2, chat_id, msg, ComposerMode::ChatOnly).await;

    let chat = storage
        .chats()
        .get_chat(chat_id)
        .await
        .unwrap_or_else(|e| panic!("load chat: {e}"));
    let hits: Vec<_> = chat
        .messages()
        .iter()
        .filter(|m| m.role() == Role::User && m.content() == msg)
        .collect();
    assert_eq!(
        hits.len(),
        1,
        "1/1 message persisted in visible transcript, got {}",
        hits.len()
    );

    let wire = answer_engine.request_text(0);
    assert!(
        wire.contains(msg),
        "message must reach outgoing model request wire: {wire}"
    );
    assert!(
        wire.contains("SUMMARY_MARKER_POST_C") && !wire.contains("OLD_PRE_LINE_00"),
        "wire carries summary and hides compacted old rows"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn slash_command_history_and_context_for_compact_and_custom_slash() {
    let dir = TempDir::new("slash-history-context");
    let storage = open_storage(&dir.0).await;
    let chat_id = seed_chat(&storage, 30).await;
    let mut settings = tessari_chat_ui::app_settings::AppSettings::default();
    settings.context.keep_recent_messages = 6;
    storage
        .settings()
        .set("app_settings", &settings)
        .await
        .unwrap_or_else(|e| panic!("save settings: {e}"));

    let custom_cmd = "/custom-skill arg-one alpha";
    let eng1 = RecordingEngine::new(vec![text_turn("custom command reply")]);
    let store1 = build_store(&dir.0, &storage, dyn_eng(eng1.clone()));
    run_turn(&store1, chat_id, custom_cmd, ComposerMode::ChatOnly).await;
    {
        let chat = storage
            .chats()
            .get_chat(chat_id)
            .await
            .unwrap_or_else(|e| panic!("c1: {e}"));
        assert!(
            chat.messages()
                .iter()
                .any(|m| m.role() == Role::User && m.content() == custom_cmd),
            "custom /... command stored as visible user message"
        );
        assert!(
            eng1.request_text(0).contains(custom_cmd),
            "custom command in model context"
        );
    }

    let compact_eng = RecordingEngine::new(vec![text_turn("COMPACT_SUM_XYZ")]);
    let store_c = build_store(&dir.0, &storage, dyn_eng(compact_eng));
    assert_eq!(store_c.compact_chat(chat_id).await, Ok(true));

    let chat_after = storage
        .chats()
        .get_chat(chat_id)
        .await
        .unwrap_or_else(|e| panic!("c2: {e}"));
    assert!(
        chat_after
            .messages()
            .iter()
            .any(|m| m.role() == Role::User && m.content() == "/compact"),
        "/compact must be recorded as visible user message in transcript"
    );

    let eng2 = RecordingEngine::new(vec![text_turn("after compact reply")]);
    let store2 = build_store(&dir.0, &storage, dyn_eng(eng2.clone()));
    run_turn(
        &store2,
        chat_id,
        "follow-up after compact",
        ComposerMode::ChatOnly,
    )
    .await;
    let wire = eng2.request_text(0);
    assert!(
        wire.contains("/compact"),
        "/compact entry must be in model context sequence: {wire}"
    );
    assert!(
        wire.contains("follow-up after compact"),
        "follow-up in context"
    );
}
