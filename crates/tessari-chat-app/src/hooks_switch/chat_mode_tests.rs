//! Per-chat `Chat`/`Coding` gating at `HookRuntimeHandle` and manual PreCompact seam.

use std::sync::Arc;

use tessari_chat_core::chats::ChatMode;
use tessari_chat_infrastructure::plugins::hooks::{parse_rules_values, HookEmission, HookEvent};
use tessari_chat_storage::Storage;
use tessari_chat_ui::views::ChatStore;

use crate::hook_runtime::{ActivePluginHooks, HookEventInput, HookRuntimeHandle, HookSnapshotData};
use crate::hook_test_support::{
    build_store, make_hook_plugin, open_storage, RecordingEngine, TempDir,
};

fn handle_with_rules(cwd: &std::path::Path, items: &serde_json::Value) -> HookRuntimeHandle {
    let rules_json = items.get("hooks").cloned().unwrap_or_else(|| items.clone());
    let arr = rules_json.as_array().cloned().unwrap_or_default();
    let (rules, warns) = parse_rules_values(&arr);
    assert!(warns.is_empty(), "parse warnings: {warns:?}");
    assert_eq!(rules.len(), arr.len(), "all rules compiled");
    let h = HookRuntimeHandle::default();
    if let Ok(mut g) = h.inner.snapshot.write() {
        *g = Arc::new(HookSnapshotData {
            plugins: vec![ActivePluginHooks {
                plugin_name: "chatmode-pack".to_string(),
                plugin_root: cwd.to_path_buf(),
                data_dir: cwd.join("data"),
                declarative: rules,
                command_hooks: Vec::new(),
            }],
        });
    }
    h
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn handle_gates_events_tracker_and_emissions_by_chat_permission() {
    let t = TempDir::new("cm-handle");
    let h = handle_with_rules(
        &t.0,
        &serde_json::json!([
            {"id":"up-note","event":"UserPromptSubmit",
             "when":{"type":"mode_is","mode":"auto"},
             "then":[{"type":"inject_context","text":"UP_CTX"}]},
            {"id":"pre-edit","event":"PreToolUse","matcher":"Edit",
             "when":{"type":"mode_is","mode":"auto"},
             "then":[{"type":"deny","reason":"EDIT_DENIED_MODE_TEST"}]}
        ]),
    );
    let storage = Storage::in_memory().await.expect("in_memory");
    let chat = storage.chats().create_chat(None, None).await.expect("chat");
    let cid = chat.id();

    assert!(
        !h.chat_hooks_allowed(cid),
        "unregistered chat defaults to hooks off"
    );

    let mut up = HookEventInput::base(HookEvent::UserPromptSubmit, t.0.clone(), "auto");
    up.prompt = "hello".to_string();
    let off_up = h.fire(cid, up.clone()).await;
    assert!(
        off_up.context_notes.is_empty() && off_up.emissions.is_empty(),
        "no UP hooks in Chat mode"
    );

    h.record_injected_skill(cid, "alpha");
    h.record_tool_outcome(
        cid,
        "read",
        r#"{"path":"/x/skills/beta/SKILL.md"}"#,
        "body",
        false,
    );
    assert!(
        h.inner
            .loaded
            .lock()
            .map(|m| !m.contains_key(&cid))
            .unwrap_or(false),
        "skill/ref tracker not populated while chat hooks disabled"
    );
    assert!(
        !h.try_mark_session_started(cid),
        "session start not marked while hooks disabled"
    );
    let em = vec![HookEmission {
        plugin_name: "p".into(),
        rule_id: "r".into(),
        event: "UserPromptSubmit".into(),
        kind: "notice".into(),
        text: "NOTICE".into(),
    }];
    assert!(
        !h.persist_emissions(&storage.chats(), cid, &em).await,
        "emissions not persisted in Chat mode"
    );
    let saved = storage.chats().get_chat(chat.id()).await.expect("get");
    assert!(
        saved.messages().is_empty(),
        "zero DB rows from hook emissions in Chat mode"
    );

    h.set_chat_hooks_allowed(cid, true);
    assert!(
        h.chat_hooks_allowed(cid) && h.try_mark_session_started(cid),
        "Coding allows hooks"
    );
    let mut pre = HookEventInput::base(HookEvent::PreToolUse, t.0.clone(), "auto");
    pre.tool_name = "edit".to_string();
    pre.tool_input_json = r#"{"file_path":"a.rs"}"#.to_string();
    let on_pre = h.fire(cid, pre.clone()).await;
    assert_eq!(on_pre.deny_reason.as_deref(), Some("EDIT_DENIED_MODE_TEST"));
    assert!(
        h.persist_emissions(&storage.chats(), cid, &em).await,
        "emissions persisted in Coding mode"
    );

    h.set_chat_hooks_allowed(cid, false);
    let off_again = h.fire(cid, pre).await;
    assert!(
        off_again.deny_reason.is_none() && off_again.emissions.is_empty(),
        "switching back to Chat blocks hooks immediately"
    );
    assert!(
        h.inner
            .flags
            .lock()
            .map(|m| !m.contains_key(&cid))
            .unwrap_or(false)
            && h.inner
                .started
                .lock()
                .map(|s| !s.contains(&cid))
                .unwrap_or(true),
        "switching to Chat clears per-chat hook flags and started marker"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn manual_compact_precompact_hook_respects_chat_mode() {
    let t = TempDir::new("cm-precompact");
    let storage = open_storage(&t.0.join("db")).await;
    let engine = RecordingEngine::new(vec![]);
    let store = build_store(&t.0, &storage, engine);
    let plug = t.0.join("pc-plug");
    make_hook_plugin(
        &plug,
        "pcpack",
        serde_json::json!({"version":1,"hooks":[
            {"id":"pc-note","event":"PreCompact",
             "when":{"type":"mode_is","mode":"manual"},
             "then":[{"type":"notify","text":"MANUAL_PC_HOOK_NOTICE_6"}]}
        ]}),
    );
    let cwd = t.0.join("work");
    std::fs::create_dir_all(&cwd).expect("mkdir cwd");
    store
        .register_external_plugin(plug.to_string_lossy().into_owned())
        .await
        .expect("link");
    store.refresh_hook_runtime().await;

    let chat = storage
        .chats()
        .create_chat(Some("pc".into()), None)
        .await
        .expect("chat");
    storage
        .chats()
        .set_chat_working_dir(chat.id(), cwd.to_string_lossy().into_owned())
        .await
        .expect("wdir");

    let _ = store.compact_chat(chat.id()).await;
    assert!(
        !store
            .hook_audit_snapshot()
            .iter()
            .any(|a| a.matched && a.event == "PreCompact"),
        "manual PreCompact hook must NOT fire in default Chat mode"
    );

    let _ = <crate::store::StorageStore as ChatStore>::set_chat_mode(
        &store,
        chat.id(),
        ChatMode::Coding,
    )
    .await
    .expect("switch to Coding");
    let _ = store.compact_chat(chat.id()).await;
    assert!(
        store
            .hook_audit_snapshot()
            .iter()
            .any(|a| a.matched && a.event == "PreCompact"),
        "manual PreCompact hook MUST fire in Coding mode"
    );
}
