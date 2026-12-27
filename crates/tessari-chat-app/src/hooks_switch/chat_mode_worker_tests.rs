//! Per-chat `Chat` vs `Coding` hook suppression across full stream worker turns.

use tessari_chat_core::chats::ChatMode;
use tessari_chat_ui::views::{ChatStore, StreamEvent};
use tessari_chat_ui::ComposerMode;

use crate::hook_test_support::{
    build_store, make_hook_plugin, open_storage, run_turn, text_turn, tool_turn, write_file,
    write_json, RecordingEngine, TempDir,
};

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn worker_chat_mode_blocks_all_hooks_and_coding_runs_them_and_back() {
    let t = TempDir::new("cm-worker");
    let storage = open_storage(&t.0.join("db")).await;
    let engine = RecordingEngine::new(vec![
        tool_turn("t1", "read", r#"{"file_path":"keep.txt"}"#),
        text_turn("R1"),
        tool_turn("t2", "read", r#"{"file_path":"keep.txt"}"#),
        text_turn("R2"),
        tool_turn("t3", "read", r#"{"file_path":"keep.txt"}"#),
        text_turn("R3"),
    ]);
    let store = build_store(&t.0, &storage, engine.clone());
    let plug = t.0.join("pack");
    make_hook_plugin(
        &plug,
        "cmpack",
        serde_json::json!({"version":1,"hooks":[
            {"id":"ss","event":"SessionStart","when":{"type":"mode_is","mode":"auto"},"then":[{"type":"notify","text":"SS_HOOK_NOTICE_1"}]},
            {"id":"up","event":"UserPromptSubmit","when":{"type":"mode_is","mode":"auto"},"then":[{"type":"notify","text":"UP_HOOK_NOTICE_2"}]},
            {"id":"pre","event":"PreToolUse","matcher":"Read","when":{"type":"mode_is","mode":"auto"},"then":[{"type":"deny","reason":"READ_CHATMODE_DENY_3"}]},
            {"id":"post","event":"PostToolUse","matcher":"Read","when":{"type":"mode_is","mode":"auto"},"then":[{"type":"notify","text":"POST_HOOK_NOTICE_4"}]},
            {"id":"stop","event":"Stop","when":{"type":"mode_is","mode":"auto"},"then":[{"type":"notify","text":"STOP_HOOK_NOTICE_5"}]}
        ]}),
    );
    let cwd = t.0.join("work");
    std::fs::create_dir_all(&cwd).expect("mkdir cwd");
    write_file(&cwd.join("keep.txt"), "KEEP_77");
    store
        .register_external_plugin(plug.to_string_lossy().into_owned())
        .await
        .expect("link");
    store.refresh_hook_runtime().await;

    let chat = storage
        .chats()
        .create_chat(Some("default chat mode".into()), None)
        .await
        .expect("chat");
    storage
        .chats()
        .set_chat_working_dir(chat.id(), cwd.to_string_lossy().into_owned())
        .await
        .expect("wdir");
    assert_eq!(chat.chat_mode(), ChatMode::Chat);

    let ev1 = run_turn(&store, chat.id(), "turn one", ComposerMode::Auto).await;
    assert!(ev1.iter().any(|e| matches!(e, StreamEvent::ToolFinished { name, failed, .. } if name == "read" && !*failed)), "read tool itself still runs in Chat mode");
    assert!(
        !ev1.iter()
            .any(|e| matches!(e, StreamEvent::PluginHookNotice(_))),
        "zero hook notices in Chat mode: {ev1:?}"
    );
    let after1 = storage.chats().get_chat(chat.id()).await.expect("get1");
    assert!(
        !after1
            .messages()
            .iter()
            .any(|m| m.content().contains("plugin_hook")),
        "zero plugin_hook rows persisted in Chat mode"
    );
    assert!(
        !store.hook_audit_snapshot().iter().any(|a| a.matched),
        "zero matched hook audit rows in Chat mode: {:?}",
        store.hook_audit_snapshot()
    );

    let updated = <crate::store::StorageStore as ChatStore>::set_chat_mode(
        &store,
        chat.id(),
        ChatMode::Coding,
    )
    .await
    .expect("switch to Coding");
    assert_eq!(updated.chat_mode(), ChatMode::Coding);
    assert_eq!(
        storage
            .chats()
            .get_chat(chat.id())
            .await
            .expect("db reload")
            .chat_mode(),
        ChatMode::Coding,
        "Coding persisted in chat row"
    );

    let ev2 = run_turn(&store, chat.id(), "turn two coding", ComposerMode::Auto).await;
    assert!(ev2.iter().any(|e| matches!(e, StreamEvent::ToolFinished { name, failed, .. } if name == "read" && *failed)), "read blocked by PreToolUse hook in Coding mode: {ev2:?}");
    for needle in ["SS_HOOK_NOTICE_1", "UP_HOOK_NOTICE_2"] {
        assert!(
            ev2.iter()
                .any(|e| matches!(e, StreamEvent::PluginHookNotice(n) if n.contains(needle))),
            "{needle} emitted in Coding mode: {ev2:?}"
        );
    }

    <crate::store::StorageStore as ChatStore>::set_chat_mode(&store, chat.id(), ChatMode::Chat)
        .await
        .expect("switch back to Chat");
    let ev3 = run_turn(&store, chat.id(), "turn three chat", ComposerMode::Auto).await;
    assert!(ev3.iter().any(|e| matches!(e, StreamEvent::ToolFinished { name, failed, .. } if name == "read" && !*failed)), "read unblocked again in Chat mode: {ev3:?}");
    assert!(
        !ev3.iter()
            .any(|e| matches!(e, StreamEvent::PluginHookNotice(_))),
        "zero hook notices after switching back to Chat: {ev3:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn chat_mode_never_spawns_trusted_command_hook_but_coding_does() {
    let t = TempDir::new("cm-cmdhook");
    let storage = open_storage(&t.0.join("db")).await;
    let engine = RecordingEngine::new(vec![]);
    let store = build_store(&t.0, &storage, engine.clone());
    let plug = t.0.join("cmdplug");
    std::fs::create_dir_all(&plug).expect("mkdir plug");
    write_json(
        &plug.join(".claude-plugin/plugin.json"),
        &serde_json::json!({"name":"cmdpackcm","version":"1.0.0"}),
    );
    let count_file = t.0.join("cmd-runs.txt");
    let script = plug.join("hook.sh");
    write_file(
        &script,
        &format!("#!/bin/sh\necho run >> '{}'\n", count_file.display()),
    );
    write_json(
        &plug.join("hooks/hooks.json"),
        &serde_json::json!({"hooks":{"PreToolUse":[{"matcher":"bash","hooks":[{"type":"command","command":"/bin/sh","args":[script.to_string_lossy().to_string()],"timeout":5}]}]}}),
    );
    let cwd = t.0.join("work");
    std::fs::create_dir_all(&cwd).expect("mkdir cwd");

    let ov = store
        .register_external_plugin(plug.to_string_lossy().into_owned())
        .await
        .expect("link");
    let pid = ov.plugins[0].id.clone();
    store
        .set_plugin_command_trust(pid, true)
        .await
        .expect("trust on");
    store.refresh_hook_runtime().await;

    let chat = storage
        .chats()
        .create_chat(Some("cmd chat".into()), None)
        .await
        .expect("chat");
    storage
        .chats()
        .set_chat_working_dir(chat.id(), cwd.to_string_lossy().into_owned())
        .await
        .expect("wdir");

    engine.scripts.lock().expect("lock").push_back(tool_turn(
        "b1",
        "bash",
        r#"{"command":"echo hi1","description":"hi"}"#,
    ));
    engine
        .scripts
        .lock()
        .expect("lock")
        .push_back(text_turn("done1"));
    let ev1 = run_turn(&store, chat.id(), "run bash one", ComposerMode::Auto).await;
    assert!(ev1.iter().any(|e| matches!(e, StreamEvent::ToolFinished { name, failed, .. } if name == "bash" && !*failed)));
    assert!(
        !count_file.exists(),
        "trusted command hook script NEVER spawns in Chat mode"
    );

    <crate::store::StorageStore as ChatStore>::set_chat_mode(&store, chat.id(), ChatMode::Coding)
        .await
        .expect("Coding");
    engine.scripts.lock().expect("lock").push_back(tool_turn(
        "b2",
        "bash",
        r#"{"command":"echo hi2","description":"hi"}"#,
    ));
    engine
        .scripts
        .lock()
        .expect("lock")
        .push_back(text_turn("done2"));
    let _ = run_turn(&store, chat.id(), "run bash two", ComposerMode::Auto).await;
    let runs = std::fs::read_to_string(&count_file)
        .map(|s| s.lines().count())
        .unwrap_or(0);
    assert_eq!(
        runs, 1,
        "control arm: same trusted command hook DOES spawn in Coding mode"
    );
}
