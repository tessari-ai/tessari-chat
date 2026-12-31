// Inline tests moved verbatim from store.rs.

use super::parse_todo_tasks;

#[test]
fn parses_task_checklist_arguments() {
    let tasks = parse_todo_tasks(
        r#"{"tasks":[{"content":"scan folder","status":"done"},{"content":"write summary","status":"pending"}]}"#,
    );
    assert_eq!(tasks.len(), 2);
    assert!(tasks[0].done);
    assert!(!tasks[1].done);
    assert_eq!(tasks[1].content, "write summary");
    assert!(parse_todo_tasks("not json").is_empty());
    assert!(parse_todo_tasks(r#"{"tasks":"nope"}"#).is_empty());
    assert!(parse_todo_tasks(r#"{"tasks":"nope"}"#).is_empty());
}

#[test]
fn parses_dsh_todos_completed_in_progress_pending_statuses() {
    let tasks = parse_todo_tasks(
        r#"{"todos":[{"content":"scan","status":"completed"},{"content":"build","status":"in_progress"},{"content":"test","status":"pending"}]}"#,
    );
    assert_eq!(tasks.len(), 3);
    assert!(tasks[0].done, "completed maps to done=true");
    assert!(!tasks[1].done, "in_progress maps to done=false");
    assert!(!tasks[2].done, "pending maps to done=false");
    assert_eq!(tasks[1].content, "build");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn todo_write_persists_checklist_for_chat_restore() {
    use tessari_chat_core::chats::ChatMode;
    use tessari_chat_ui::ComposerMode;

    use crate::hook_test_support::{
        build_store, new_chat_with_dir, open_storage, run_turn, text_turn, tool_turn, TempDir,
    };

    let dir = TempDir::new("todo-persist-restore");
    let storage = open_storage(&dir.0).await;
    let chat = new_chat_with_dir(&storage, &dir.0).await;
    let chat_id = chat.id();
    storage
        .chats()
        .set_chat_mode(chat_id, ChatMode::Coding)
        .await
        .unwrap_or_else(|e| panic!("set coding mode: {e}"));

    let engine = crate::hook_test_support::RecordingEngine::new(vec![
        tool_turn(
            "td1",
            "todo_write",
            r#"{"todos":[{"content":"scan weights","status":"completed"},{"content":"build engine","status":"in_progress"}]}"#,
        ),
        text_turn("checklist updated"),
    ]);
    let store = build_store(&dir.0, &storage, engine);
    let _ = run_turn(&store, chat_id, "plan tasks", ComposerMode::Auto).await;

    let key = format!("chat_todo:{chat_id}");
    let saved: Option<serde_json::Value> = storage
        .settings()
        .get(&key)
        .await
        .unwrap_or_else(|e| panic!("read saved todo list: {e}"));
    let saved =
        saved.unwrap_or_else(|| panic!("todo_write must persist checklist under key {key}"));
    let arr = saved
        .as_array()
        .unwrap_or_else(|| panic!("persisted checklist must be a JSON array, got {saved}"));
    assert_eq!(arr.len(), 2);
    assert_eq!(arr[0]["content"], "scan weights");
    assert_eq!(arr[0]["done"], true);
    assert_eq!(arr[1]["content"], "build engine");
    assert_eq!(arr[1]["done"], false);
}
