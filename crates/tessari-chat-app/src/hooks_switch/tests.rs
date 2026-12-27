//! Tests for master hook suppression and emission row persistence rules.

use std::sync::Arc;

use tessari_chat_core::chats::Role;
use tessari_chat_infrastructure::plugins::hooks::{parse_rules_values, HookEmission, HookEvent};
use tessari_chat_storage::Storage;
use tessari_chat_types::ChatId;
use tessari_chat_ui::views::ChatStore;

use crate::hook_runtime::{ActivePluginHooks, HookEventInput, HookRuntimeHandle, HookSnapshotData};
use crate::hook_test_support::{
    build_store, make_hook_plugin, text_turn, write_file, RecordingEngine, TempDir,
};

fn test_handle(cwd: &std::path::Path) -> HookRuntimeHandle {
    let items = vec![
        serde_json::json!({
            "id": "ctx-rule", "event": "UserPromptSubmit",
            "when": {"type": "text_matches", "field": "prompt", "pattern": "CTX", "mode": "contains"},
            "then": [{"type": "inject_context", "text": "CTX_GUIDANCE_BODY"}]
        }),
        serde_json::json!({
            "id": "deny-edit-always", "event": "PreToolUse", "matcher": "Edit|Write",
            "when": {"type": "mode_is", "mode": "auto"},
            "then": [{"type": "deny", "reason": "EDIT_DENIED_BY_HOOK"}]
        }),
    ];
    let (rules, warns) = parse_rules_values(&items);
    assert!(warns.is_empty(), "parse warnings: {warns:?}");
    let h = HookRuntimeHandle::default();
    if let Ok(mut g) = h.inner.snapshot.write() {
        *g = Arc::new(HookSnapshotData {
            plugins: vec![ActivePluginHooks {
                plugin_name: "pack".to_string(),
                plugin_root: cwd.to_path_buf(),
                data_dir: cwd.join("data"),
                declarative: rules,
                command_hooks: Vec::new(),
            }],
        });
    }
    h
}

fn pre_edit_input(cwd: &std::path::Path) -> HookEventInput {
    let mut inp = HookEventInput::base(HookEvent::PreToolUse, cwd.to_path_buf(), "auto");
    inp.tool_name = "edit".to_string();
    inp.tool_input_json = r#"{"file_path":"src/a.rs","content":"x"}"#.to_string();
    inp
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_master_switch_off_suppresses_fire_and_on_restores_it() {
    let t = TempDir::new("master-fire");
    let h = test_handle(&t.0);
    let cid = ChatId::new();
    h.set_chat_hooks_allowed(cid, true);

    let on_edit = h.fire(cid, pre_edit_input(&t.0)).await;
    assert!(
        on_edit
            .deny_reason
            .as_deref()
            .is_some_and(|d| d.contains("EDIT_DENIED_BY_HOOK")),
        "control: hook denies edit while master enabled: {:?}",
        on_edit.deny_reason
    );

    h.set_hooks_enabled(false);

    assert!(
        !h.hooks_enabled(),
        "hooks_enabled() reflects disabled master switch"
    );
    let off_edit = h.fire(cid, pre_edit_input(&t.0)).await;
    assert!(
        off_edit.deny_reason.is_none(),
        "master switch off must suppress PreToolUse denies: {:?}",
        off_edit.deny_reason
    );
    let mut prompt_in = HookEventInput::base(HookEvent::UserPromptSubmit, t.0.clone(), "auto");
    prompt_in.prompt = "CTX please".to_string();
    let off_prompt = h.fire(cid, prompt_in).await;
    assert!(
        off_prompt.context_notes.is_empty(),
        "no context notes injected while hooks disabled"
    );
    assert!(
        off_prompt.emissions.is_empty(),
        "no emissions produced while hooks disabled"
    );

    h.set_hooks_enabled(true);
    assert!(
        h.hooks_enabled(),
        "re-enabling master switch restores enabled state"
    );
    let re_on = h.fire(cid, pre_edit_input(&t.0)).await;
    assert!(
        re_on.deny_reason.is_some(),
        "hooks deny again after re-enable"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_persist_emissions_skips_context_kind_and_keeps_notice_and_blocked() {
    let _t = TempDir::new("emit-persist");
    let storage = Storage::in_memory()
        .await
        .unwrap_or_else(|e| panic!("in_memory: {e}"));
    let chats = storage.chats();
    let chat = chats
        .create_chat(None, None)
        .await
        .unwrap_or_else(|e| panic!("create chat: {e}"));
    let h = HookRuntimeHandle::default();
    h.set_chat_hooks_allowed(chat.id(), true);

    let emissions = vec![
        HookEmission {
            plugin_name: "pack".into(),
            rule_id: "r-ctx".into(),
            event: "SessionStart".into(),
            kind: "context".into(),
            text: "CTX_ONLY_GUIDANCE_SHOULD_NOT_BE_DB_ROW".into(),
        },
        HookEmission {
            plugin_name: "pack".into(),
            rule_id: "r-notice".into(),
            event: "UserPromptSubmit".into(),
            kind: "notice".into(),
            text: "NOTICE_ROW_VISIBLE".into(),
        },
        HookEmission {
            plugin_name: "pack".into(),
            rule_id: "r-block".into(),
            event: "PreToolUse".into(),
            kind: "blocked".into(),
            text: "BLOCKED_ROW_VISIBLE".into(),
        },
    ];
    let wrote = h.persist_emissions(&chats, chat.id(), &emissions).await;

    assert!(wrote, "notice and blocked rows still persisted");
    let saved = chats
        .get_chat(chat.id())
        .await
        .unwrap_or_else(|e| panic!("get chat: {e}"));
    let hook_bodies: Vec<&str> = saved
        .messages()
        .iter()
        .filter(|m| m.role() == Role::System && m.content().contains("plugin_hook"))
        .map(|m| m.content())
        .collect();
    assert_eq!(
        hook_bodies.len(),
        2,
        "exactly notice + blocked persisted, got {hook_bodies:?}"
    );
    assert!(hook_bodies.iter().any(|s| s.contains("NOTICE_ROW_VISIBLE")));
    assert!(hook_bodies
        .iter()
        .any(|s| s.contains("BLOCKED_ROW_VISIBLE")));
    assert!(
        hook_bodies
            .iter()
            .all(|s| !s.contains("CTX_ONLY_GUIDANCE_SHOULD_NOT_BE_DB_ROW")),
        "inject_context guidance must NOT be persisted as a chat row"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_storage_store_master_switch_persists_and_keeps_plugin_skills() {
    let t = TempDir::new("store-master");
    let storage = Storage::in_memory()
        .await
        .unwrap_or_else(|e| panic!("in_memory: {e}"));
    let engine = RecordingEngine::new(vec![text_turn("ok")]);
    let store = build_store(&t.0, &storage, engine);
    let plug = t.0.join("plug-master");
    make_hook_plugin(
        &plug,
        "masterpack",
        serde_json::json!({"version":1,"hooks":[]}),
    );
    let cwd = t.0.join("work");
    std::fs::create_dir_all(&cwd).unwrap_or_else(|e| panic!("mkdir cwd: {e}"));
    write_file(&cwd.join("keep.txt"), "keep");

    store
        .register_external_plugin(plug.to_string_lossy().into_owned())
        .await
        .unwrap_or_else(|e| panic!("link plugin: {e}"));
    let _ = store.refresh_skills().await;

    assert!(
        store
            .load_plugin_overview()
            .await
            .unwrap_or_else(|e| panic!("init overview: {e}"))
            .hooks_enabled,
        "master hooks switch defaults to enabled when setting absent"
    );

    let ov = store
        .set_plugins_hooks_enabled(false)
        .await
        .unwrap_or_else(|e| panic!("disable hooks: {e}"));

    assert!(
        !ov.hooks_enabled,
        "overview reports hooks disabled after toggle off"
    );
    assert!(
        !store
            .load_plugin_overview()
            .await
            .unwrap_or_else(|e| panic!("overview off: {e}"))
            .hooks_enabled,
        "fresh overview reads persisted hooks=false"
    );
    let stored: Option<bool> = storage
        .settings()
        .get("plugins.hooks_enabled")
        .await
        .unwrap_or_else(|e| panic!("read setting: {e}"));
    assert_eq!(
        stored,
        Some(false),
        "hooks disabled setting persisted to settings store"
    );

    assert_eq!(
        ov.plugins.len(),
        1,
        "exactly one linked plugin listed when hooks off"
    );
    let plug_row = ov
        .plugins
        .first()
        .unwrap_or_else(|| panic!("plugin row still listed when hooks off: {ov:?}"));
    assert!(
        plug_row.enabled,
        "plugin itself stays enabled (not disabled)"
    );
    assert!(
        plug_row.skills_count > 0,
        "plugin skills still present when hooks disabled"
    );

    let ov_back = store
        .set_plugins_hooks_enabled(true)
        .await
        .unwrap_or_else(|e| panic!("enable hooks: {e}"));
    assert!(ov_back.hooks_enabled);
    let stored_on: Option<bool> = storage
        .settings()
        .get("plugins.hooks_enabled")
        .await
        .unwrap_or_else(|e| panic!("read setting: {e}"));
    assert_eq!(
        stored_on,
        Some(true),
        "hooks enabled setting persisted back to true"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_stream_reply_master_off_runs_tool_and_on_blocks_read() {
    use crate::hook_test_support::{new_chat_with_dir, open_storage, run_turn, tool_turn};
    use tessari_chat_ui::ComposerMode;

    let t = TempDir::new("e2e-master");
    let storage = open_storage(&t.0.join("db")).await;
    let engine = RecordingEngine::new(vec![
        tool_turn("t1", "read", r#"{"file_path":"keep.txt"}"#),
        text_turn("OFF_REPLY"),
        tool_turn("t2", "read", r#"{"file_path":"keep.txt"}"#),
        text_turn("ON_REPLY"),
    ]);
    let store = build_store(&t.0, &storage, engine.clone());
    let plug = t.0.join("e2e-plug");
    make_hook_plugin(
        &plug,
        "e2epack",
        serde_json::json!({"version":1,"hooks":[
            {"id":"ss-ctx","event":"SessionStart","when":{"type":"mode_is","mode":"auto"},"then":[{"type":"inject_context","text":"SS_GUIDANCE_SHOULD_NOT_APPEAR_WHEN_OFF_901"}]},
            {"id":"block-read","event":"PreToolUse","matcher":"Read","when":{"type":"mode_is","mode":"auto"},"then":[{"type":"deny","reason":"READ_HOOK_BLOCKED_902"}]}
        ]}),
    );
    let cwd = t.0.join("work");
    std::fs::create_dir_all(&cwd).unwrap_or_else(|e| panic!("mkdir cwd: {e}"));
    write_file(&cwd.join("keep.txt"), "KEEP_FILE_MARKER_77");
    store
        .register_external_plugin(plug.to_string_lossy().into_owned())
        .await
        .unwrap_or_else(|e| panic!("link: {e}"));
    store.refresh_hook_runtime().await;
    let chat = new_chat_with_dir(&storage, &cwd).await;

    store
        .set_plugins_hooks_enabled(false)
        .await
        .unwrap_or_else(|e| panic!("hooks off: {e}"));
    let _ = run_turn(
        &store,
        chat.id(),
        "first turn hooks off",
        ComposerMode::Auto,
    )
    .await;

    assert_eq!(
        engine.call_count(),
        2,
        "read tool round and final answer executed with hooks off"
    );
    let req1 = engine.request_text(1);
    assert!(
        req1.contains("KEEP_FILE_MARKER_77"),
        "read executed with hooks off: {req1}"
    );
    assert!(
        !req1.contains("SS_GUIDANCE_SHOULD_NOT_APPEAR_WHEN_OFF_901"),
        "SessionStart context not injected with hooks off"
    );
    let after_off = storage
        .chats()
        .get_chat(chat.id())
        .await
        .unwrap_or_else(|e| panic!("get chat: {e}"));
    let off_hook_rows = after_off
        .messages()
        .iter()
        .filter(|m| m.content().contains("[tool plugin_hook "))
        .count();
    assert_eq!(
        off_hook_rows, 0,
        "zero plugin_hook rows persisted while master switch off"
    );

    store
        .set_plugins_hooks_enabled(true)
        .await
        .unwrap_or_else(|e| panic!("hooks on: {e}"));
    let _ = run_turn(
        &store,
        chat.id(),
        "second turn hooks on",
        ComposerMode::Auto,
    )
    .await;

    assert_eq!(
        engine.call_count(),
        4,
        "second turn also completed two rounds"
    );
    let req3 = engine.request_text(3);
    assert!(
        req3.contains("READ_HOOK_BLOCKED_902"),
        "after re-enabling master switch the read block hook denies read again: {req3}"
    );
}
