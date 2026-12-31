//! Store integration test for `todo_reminder` context injection without visible chat DB spam.

use std::sync::Arc;

use tessari_chat_core::engines::Engine;
use tessari_chat_ui::ComposerMode;

use crate::hook_test_support::{
    build_store, new_chat_with_dir, open_storage, run_turn, text_turn, tool_turn, write_file,
    RecordingEngine, TempDir,
};

fn dyn_eng<T: Engine + 'static>(e: Arc<T>) -> Arc<dyn Engine> {
    e
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn todo_reminder_injects_current_open_todos_into_model_wire_without_chat_spam() {
    let dir = TempDir::new("todo-reminder-wire");
    let storage = open_storage(&dir.0).await;
    let chat = new_chat_with_dir(&storage, &dir.0).await;
    let chat_id = chat.id();
    write_file(&dir.0.join("note.txt"), "hello reminder test\n");

    let todos_args = serde_json::json!({
        "todos": [
            {"content": "Write integration spec alpha", "status": "in_progress"},
            {"content": "Run benchmark beta", "status": "pending"},
            {"content": "Setup env gamma", "status": "completed"}
        ]
    })
    .to_string();

    let mut scripts = Vec::new();
    // Round 1: todo_write sets list (1 done, 2 open).
    scripts.push(tool_turn("call-todo-1", "todo_write", &todos_args));
    // Rounds 2..7: read tool calls to exceed default stale_rounds_threshold (4) without todo_write.
    for i in 0..6u32 {
        scripts.push(tool_turn(
            &format!("call-read-{i}"),
            "read",
            "{\"file_path\":\"note.txt\"}",
        ));
    }
    scripts.push(text_turn("FINAL_TODO_REMINDER_REPLY_OK"));

    let engine = RecordingEngine::new(scripts);
    let store = build_store(&dir.0, &storage, dyn_eng(engine.clone()));
    run_turn(&store, chat_id, "work on plan", ComposerMode::Auto).await;

    // Find a model request containing the reminder marker and verify it carries current open items.
    let reqs = engine.requests();
    assert!(!reqs.is_empty(), "engine received model requests");
    let mut found_reminder_wire = None;
    for i in 0..reqs.len() {
        let txt = engine.request_text(i);
        if txt.contains("Todo reminder") {
            found_reminder_wire = Some(txt);
            break;
        }
    }
    let wire = found_reminder_wire.unwrap_or_else(|| {
        panic!(
            "no model request wire contained Todo reminder across {} requests",
            reqs.len()
        )
    });
    let start = wire.find("Todo reminder").unwrap_or(0);
    let end = (start + 900).min(wire.len());
    let seg = &wire[start..end];
    assert!(
        seg.contains("Write integration spec alpha"),
        "reminder carries open item alpha: {seg}"
    );
    assert!(
        seg.contains("Run benchmark beta"),
        "reminder carries open item beta: {seg}"
    );
    assert!(
        !seg.contains("Setup env gamma"),
        "completed item not listed in reminder body: {seg}"
    );

    // Zero visible chat DB spam: reminder never persisted as a chat row.
    let saved_chat = storage
        .chats()
        .get_chat(chat_id)
        .await
        .unwrap_or_else(|e| panic!("get chat: {e}"));
    assert!(
        saved_chat
            .messages()
            .iter()
            .all(|m| !m.content().contains("Todo reminder")),
        "ephemeral reminder must never be persisted into visible chat messages"
    );

    // Persisted todo state reflects todo_write (UI loads same state).
    let saved_tasks = crate::store::skills_1::todo::load_chat_tasks(&storage.settings(), chat_id)
        .await
        .unwrap_or_else(|e| panic!("load tasks: {e}"));
    assert_eq!(saved_tasks.len(), 3, "todo_write saved 3 tasks");
}
