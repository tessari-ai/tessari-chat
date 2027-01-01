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

fn seed_tasks() -> Vec<tessari_chat_ui::TaskItem> {
    vec![
        tessari_chat_ui::TaskItem {
            content: "Implement freshness hook".to_string(),
            done: false,
        },
        tessari_chat_ui::TaskItem {
            content: "Run unit tests".to_string(),
            done: false,
        },
    ]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn todo_fresh_empty_list_plan_nudge_wires_once_and_never_in_chat_only() {
    let dir = TempDir::new("todo-fresh-empty");
    let storage = open_storage(&dir.0).await;
    let chat = new_chat_with_dir(&storage, &dir.0).await;
    let chat_id = chat.id();
    write_file(&dir.0.join("note.txt"), "alpha\n");

    // Case 1: Auto mode, 6 tool rounds without todo_write -> exactly one empty-plan nudge reaches wire, zero DB spam.
    let mut scripts = Vec::new();
    for i in 0..8u32 {
        scripts.push(tool_turn(
            &format!("e-{i}"),
            "read",
            "{\"file_path\":\"note.txt\"}",
        ));
    }
    scripts.push(text_turn("FINAL_EMPTY_PLAN_REPLY"));
    let engine = RecordingEngine::new(scripts);
    let store = build_store(&dir.0, &storage, dyn_eng(engine.clone()));
    run_turn(
        &store,
        chat_id,
        "do a long multi-step investigation",
        ComposerMode::Auto,
    )
    .await;

    let reqs = engine.requests();
    let empty_nudges = reqs
        .iter()
        .enumerate()
        .map(|(i, _)| engine.request_text(i))
        .filter(|t| t.contains("Todo reminder") && t.contains("no task list"))
        .count();
    assert_eq!(
        empty_nudges, 1,
        "empty-list plan nudge must appear in exactly one model request across multi-round turn, got {empty_nudges}"
    );
    let saved = storage
        .chats()
        .get_chat(chat_id)
        .await
        .unwrap_or_else(|e| panic!("get chat: {e}"));
    assert!(saved
        .messages()
        .iter()
        .all(|m| !m.content().contains("Todo reminder")));

    // Case 2: ChatOnly mode with many tool attempts -> zero Todo reminder notices on wire and zero TodoList events.
    let dir2 = TempDir::new("todo-fresh-chat-only");
    let storage2 = open_storage(&dir2.0).await;
    let chat2 = new_chat_with_dir(&storage2, &dir2.0).await;
    let cid2 = chat2.id();
    write_file(&dir2.0.join("note.txt"), "alpha\n");
    crate::store::skills_1::todo::save_chat_tasks(&storage2.settings(), cid2, &seed_tasks())
        .await
        .unwrap_or_else(|e| panic!("seed tasks: {e}"));
    let mut scripts2 = Vec::new();
    for i in 0..6u32 {
        scripts2.push(tool_turn(
            &format!("c-{i}"),
            "read",
            "{\"file_path\":\"note.txt\"}",
        ));
    }
    scripts2.push(text_turn("CHAT_ONLY_REPLY"));
    let engine2 = RecordingEngine::new(scripts2);
    let store2 = build_store(&dir2.0, &storage2, dyn_eng(engine2.clone()));
    let events = run_turn(&store2, cid2, "chat about code", ComposerMode::ChatOnly).await;
    assert!(
        engine2.requests().len() >= 2,
        "ChatOnly fixture should execute tool-attempt rounds so suppression is meaningfully tested"
    );
    for i in 0..engine2.requests().len() {
        let txt = engine2.request_text(i);
        assert!(
            !txt.contains("Todo reminder") && !txt.contains("Todo end-of-turn check"),
            "ChatOnly must never receive todo_write reminders, found in request {i}: {txt}"
        );
    }
    assert!(
        events
            .iter()
            .all(|e| !matches!(e, tessari_chat_ui::views::StreamEvent::TodoListFor { .. })),
        "ChatOnly must not emit TodoList events"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn todo_fresh_turn_end_continuation_bounded_and_skipped_when_fresh_or_chat_only() {
    // Case A: stale open tasks + work after seed + first text reply -> exactly one continuation round, last request carries notice.
    let dir = TempDir::new("todo-fresh-end-a");
    let storage = open_storage(&dir.0).await;
    let chat = new_chat_with_dir(&storage, &dir.0).await;
    let cid = chat.id();
    write_file(&dir.0.join("note.txt"), "x\n");
    crate::store::skills_1::todo::save_chat_tasks(&storage.settings(), cid, &seed_tasks())
        .await
        .unwrap_or_else(|e| panic!("seed: {e}"));
    let scripts = vec![
        tool_turn("r0", "read", "{\"file_path\":\"note.txt\"}"),
        text_turn("First closing reply"),
        text_turn("Second closing reply after freshness check"),
        text_turn("Must not be reached if bounded to one extra round"),
    ];
    let engine = RecordingEngine::new(scripts);
    let store = build_store(&dir.0, &storage, dyn_eng(engine.clone()));
    run_turn(&store, cid, "continue implementation", ComposerMode::Auto).await;
    let reqs = engine.requests();
    assert_eq!(
        reqs.len(),
        3,
        "expected initial model call -> text reply -> exactly one freshness continuation -> stop, got {} requests",
        reqs.len()
    );
    let last_wire = engine.request_text(reqs.len() - 1);
    assert!(
        last_wire.contains("Todo end-of-turn check") && last_wire.contains("todo_write"),
        "final model request wire must carry end-of-turn freshness notice: {last_wire}"
    );
    let saved = storage
        .chats()
        .get_chat(cid)
        .await
        .unwrap_or_else(|e| panic!("get: {e}"));
    assert!(
        saved
            .messages()
            .iter()
            .all(|m| !m.content().contains("Todo end-of-turn check")),
        "turn-end notice must not be persisted as visible chat message"
    );

    // Case B: model calls todo_write in last tool round before closing text -> no extra continuation.
    let dir_b = TempDir::new("todo-fresh-end-b");
    let storage_b = open_storage(&dir_b.0).await;
    let chat_b = new_chat_with_dir(&storage_b, &dir_b.0).await;
    let cid_b = chat_b.id();
    let todos_args = serde_json::json!({
        "todos": [
            {"content": "Implement freshness hook", "status": "completed"},
            {"content": "Run unit tests", "status": "in_progress"}
        ]
    })
    .to_string();
    let scripts_b = vec![
        tool_turn("tw-last", "todo_write", &todos_args),
        text_turn("Fresh closing reply"),
    ];
    let engine_b = RecordingEngine::new(scripts_b);
    let store_b = build_store(&dir_b.0, &storage_b, dyn_eng(engine_b.clone()));
    run_turn(&store_b, cid_b, "finish step", ComposerMode::Auto).await;
    assert_eq!(
        engine_b.requests().len(),
        2,
        "model that just updated todo_write in its final tool round must not get an extra turn-end nag"
    );
}
