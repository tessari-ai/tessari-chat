//! Worker birth-site integration tests for hooks on real StorageStore (part 2).

use serde_json::json;
use tessari_chat_ui::tool_blocks::parse_stored_tool_result;
use tessari_chat_ui::views::{ChatStore, StreamEvent};
use tessari_chat_ui::ComposerMode;

use super::hook_test_support::*;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pg6_post_tool_use_notes_once_into_next_round_and_notice_event() {
    let t = TempDir::new("post");
    let storage = open_storage(&t.0.join("db")).await;
    let cwd = t.0.join("work");
    std::fs::create_dir_all(&cwd).unwrap_or_else(|e| panic!("mkdir: {e}"));
    let plug = t.0.join("post-plugin");
    make_hook_plugin(
        &plug,
        "postpack",
        json!({"version":1,"hooks":[{
            "id":"post1","event":"PostToolUse","matcher":"glob",
            "when":{"type":"tool_is","names":["glob"]},
            "then":[{"type":"inject_context","text":"POST_TOOL_NEXT_ROUND_NOTE"},{"type":"notify","text":"post-tool hook fired"}]
        }]}),
    );
    let engine = RecordingEngine::new(vec![
        tool_turn("c1", "glob", r#"{"pattern":"*.rs"}"#),
        text_turn("final after glob"),
    ]);
    let store = build_store(&t.0, &storage, engine.clone());
    store
        .register_external_plugin(plug.to_string_lossy().into_owned())
        .await
        .unwrap_or_else(|e| panic!("link: {e}"));
    store.refresh_hook_runtime().await;

    let chat = new_chat_with_dir(&storage, &cwd).await;
    let events = run_turn(&store, chat.id(), "list files", ComposerMode::Auto).await;
    assert_eq!(engine.call_count(), 2);
    assert!(
        !engine.request_text(0).contains("POST_TOOL_NEXT_ROUND_NOTE"),
        "round 1 predates PostToolUse hook"
    );
    let r1_text = engine.request_text(1);
    assert!(
        r1_text.contains("POST_TOOL_NEXT_ROUND_NOTE"),
        "PostToolUse inject_context reaches next model round"
    );
    assert_eq!(
        r1_text.matches("POST_TOOL_NEXT_ROUND_NOTE").count(),
        1,
        "notice drained once, not duplicated in standing texts"
    );
    assert!(
        events.iter().any(
            |e| matches!(e, StreamEvent::PluginHookNotice(s) if s.contains("post-tool hook fired"))
        ),
        "notify action emitted PluginHookNotice stream event"
    );

    let chat_after = storage
        .chats()
        .get_chat(chat.id())
        .await
        .unwrap_or_else(|e| panic!("get chat: {e}"));
    let hook_rows = chat_after
        .messages()
        .iter()
        .filter(|m| {
            parse_stored_tool_result(m.content()).is_some_and(|(n, _, _)| n == "plugin_hook")
        })
        .count();
    assert!(
        hook_rows >= 1,
        "PostToolUse return also persisted as chat hook message row"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pg6_skill_loaded_and_skill_ref_loaded_track_real_tools() {
    let t = TempDir::new("skilltrack");
    let storage = open_storage(&t.0.join("db")).await;
    let cwd = t.0.join("work");
    std::fs::create_dir_all(&cwd).unwrap_or_else(|e| panic!("mkdir: {e}"));
    let plug = t.0.join("track-plugin");
    make_hook_plugin(
        &plug,
        "pack",
        json!({"version":1,"hooks":[{
            "id":"skill-ref-gate","event":"PreToolUse","matcher":"Bash",
            "when":{"all":[
                {"type":"skill_loaded","name":"pack:alpha"},
                {"type":"skill_ref_loaded","skill":"pack:alpha","ref":"references/topic.md"}
            ]},
            "then":[{"type":"deny","reason":"skill and ref both loaded gate"}]
        }]}),
    );
    write_file(
        &plug.join("skills/alpha/references/topic.md"),
        "Reference body for topic.\n",
    );
    let before_sentinel = t.0.join("sentinel_before_ref.txt");
    let after_sentinel = t.0.join("sentinel_after_ref.txt");
    let engine = RecordingEngine::new(vec![
        tool_turn("c1", "skill", r#"{"name":"pack:alpha"}"#),
        tool_turn("c2", "bash", &json!({"description":"touch before sentinel","command":format!("touch {}", before_sentinel.to_string_lossy())}).to_string()),
        tool_turn("c3", "read_skill_ref", r#"{"skill":"pack:alpha","file":"references/topic.md"}"#),
        tool_turn("c4", "bash", &json!({"description":"touch after sentinel","command":format!("touch {}", after_sentinel.to_string_lossy())}).to_string()),
        text_turn("finished tracking test"),
    ]);
    let store = build_store(&t.0, &storage, engine.clone());
    store
        .register_external_plugin(plug.to_string_lossy().into_owned())
        .await
        .unwrap_or_else(|e| panic!("link: {e}"));
    store
        .sync_plugins_and_skills()
        .await
        .unwrap_or_else(|e| panic!("sync plugin skills: {e}"));
    store.refresh_hook_runtime().await;

    let chat = new_chat_with_dir(&storage, &cwd).await;
    run_turn(&store, chat.id(), "load skill and ref", ComposerMode::Auto).await;

    assert!(
        before_sentinel.exists(),
        "bash BEFORE ref loaded ran because skill_ref_loaded was false (control arm)"
    );
    assert!(
        !after_sentinel.exists(),
        "bash AFTER skill+ref loaded denied by hook -> sentinel never created"
    );
    assert_eq!(
        engine.call_count(),
        5,
        "5 rounds (skill, bash1, read_ref, bash2 denied, final text)"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pg6_declarative_hook_item_toggle_changes_worker_outcome() {
    let t = TempDir::new("tog");
    let storage = open_storage(&t.0.join("db")).await;
    let cwd = t.0.join("work");
    std::fs::create_dir_all(&cwd).unwrap_or_else(|e| panic!("mkdir: {e}"));
    let plug = t.0.join("tog-plugin");
    make_hook_plugin(
        &plug,
        "togpack",
        json!({"version":1,"hooks":[
            {"id":"tog-rule","event":"UserPromptSubmit","when":{"not":{"type":"flag_set","flag":"never"}},"then":[{"type":"inject_context","text":"TOGGLABLE_NOTE_42"}]},
            {"id":"keep-rule","event":"UserPromptSubmit","when":{"not":{"type":"flag_set","flag":"never"}},"then":[{"type":"inject_context","text":"KEEP_RULE_NOTE_99"}]}
        ]}),
    );
    let engine = RecordingEngine::new(vec![]);
    let store = build_store(&t.0, &storage, engine.clone());
    let ov = store
        .register_external_plugin(plug.to_string_lossy().into_owned())
        .await
        .unwrap_or_else(|e| panic!("link: {e}"));
    let pid = ov.plugins[0].id.clone();
    store.refresh_hook_runtime().await;

    let chat = new_chat_with_dir(&storage, &cwd).await;
    run_turn(&store, chat.id(), "turn one", ComposerMode::Auto).await;
    assert!(engine.request_text(0).contains("TOGGLABLE_NOTE_42"));

    store
        .set_plugin_hook_item_enabled(pid.clone(), "tog-rule".to_string(), false)
        .await
        .unwrap_or_else(|e| panic!("disable rule item: {e}"));
    assert!(
        store.refresh_hook_runtime().await > 0,
        "other rule keeps snapshot non-empty"
    );
    let calls_before = engine.call_count();
    run_turn(&store, chat.id(), "turn two", ComposerMode::Auto).await;
    assert_eq!(engine.call_count(), calls_before + 1);
    let last_req = engine.request_text(calls_before);
    assert!(
        !last_req.contains("TOGGLABLE_NOTE_42"),
        "individually disabled rule no longer injected in worker"
    );
    assert!(
        last_req.contains("KEEP_RULE_NOTE_99"),
        "sibling rule stays active when one rule disabled"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pg6_command_hook_trust_and_item_toggle_gate_execution() {
    let t = TempDir::new("cmdtrust");
    let storage = open_storage(&t.0.join("db")).await;
    let cwd = t.0.join("work");
    std::fs::create_dir_all(&cwd).unwrap_or_else(|e| panic!("mkdir: {e}"));
    let plug = t.0.join("cmd-plugin");
    write_json(
        &plug.join(".claude-plugin/plugin.json"),
        &json!({"name":"cmdpack","version":"1.0.0","description":"pure Claude command hook fixture"}),
    );
    let count_file = t.0.join("cmd-hook-count.txt");
    let script = plug.join("hook-script.sh");
    write_file(
        &script,
        &format!("#!/bin/sh\necho run >> '{}'\nprintf '%s' '{{\"hookSpecificOutput\":{{\"additionalContext\":\"CMD_HOOK_CONTEXT_OK\"}}}}'\n", count_file.display()),
    );
    write_json(
        &plug.join("hooks/hooks.json"),
        &json!({"hooks":{"PreToolUse":[{"matcher":"bash","hooks":[{"type":"command","command":"/bin/sh","args":[script.to_string_lossy().to_string()],"timeout":5}]}]}}),
    );

    let engine = RecordingEngine::new(vec![]);
    let store = build_store(&t.0, &storage, engine.clone());
    let ov = store
        .register_external_plugin(plug.to_string_lossy().into_owned())
        .await
        .unwrap_or_else(|e| panic!("link: {e}"));
    let pid = ov.plugins[0].id.clone();
    assert!(
        !ov.plugins[0].trust_command_hooks,
        "command hooks untrusted by default"
    );

    store.refresh_hook_runtime().await;
    engine
        .scripts
        .lock()
        .map(|mut q| {
            q.push_back(tool_turn(
                "t-bash0",
                "bash",
                r#"{"description":"say hi0","command":"echo hi0"}"#,
            ));
            q.push_back(text_turn("after untrusted bash"));
        })
        .unwrap_or_else(|e| panic!("lock: {e}"));
    let untrusted_events = run_turn(
        &store,
        new_chat_with_dir(&storage, &cwd).await.id(),
        "run bash echo",
        ComposerMode::Auto,
    )
    .await;
    assert!(
        untrusted_events.iter().any(|e| matches!(e, StreamEvent::ToolFinished { name, failed, .. } if name == "bash" && !*failed)),
        "control arm: bash tool itself DID run in untrusted turn (PreToolUse seam exercised)"
    );
    assert!(
        !count_file.exists(),
        "untrusted command hook NEVER executes script even when matcher tool bash runs"
    );

    store
        .set_plugin_command_trust(pid.clone(), true)
        .await
        .unwrap_or_else(|e| panic!("trust on: {e}"));
    store.refresh_hook_runtime().await;
    let chat2 = new_chat_with_dir(&storage, &cwd).await;
    // Make engine call bash in this turn so PreToolUse fires on bash.
    engine
        .scripts
        .lock()
        .map(|mut q| {
            q.push_front(text_turn("after trusted bash"));
            q.push_front(tool_turn(
                "t-bash",
                "bash",
                r#"{"description":"say hi","command":"echo hi"}"#,
            ));
        })
        .unwrap_or_else(|e| panic!("lock: {e}"));
    run_turn(
        &store,
        chat2.id(),
        "trigger bash for trusted hook",
        ComposerMode::Auto,
    )
    .await;
    let runs_after_trust = std::fs::read_to_string(&count_file)
        .map(|s| s.lines().count())
        .unwrap_or(0);
    assert_eq!(
        runs_after_trust, 1,
        "trusted command hook executed once on bash PreToolUse"
    );

    // Disable specific command hook entry while trust stays true -> no further runs.
    store
        .set_plugin_command_item_enabled(pid.clone(), "PreToolUse#0".to_string(), false)
        .await
        .unwrap_or_else(|e| panic!("disable cmd item: {e}"));
    store.refresh_hook_runtime().await;
    engine
        .scripts
        .lock()
        .map(|mut q| {
            q.push_back(tool_turn(
                "t-bash2",
                "bash",
                r#"{"description":"say hi2","command":"echo hi2"}"#,
            ));
            q.push_back(text_turn("after disabled bash"));
        })
        .unwrap_or_else(|e| panic!("lock: {e}"));
    run_turn(
        &store,
        new_chat_with_dir(&storage, &cwd).await.id(),
        "bash while item disabled",
        ComposerMode::Auto,
    )
    .await;
    let runs_after_item_off = std::fs::read_to_string(&count_file)
        .map(|s| s.lines().count())
        .unwrap_or(0);
    assert_eq!(
        runs_after_item_off, 1,
        "disabled command hook item not executed despite plugin trust on"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pg6_stop_hook_deny_causes_at_most_one_bounded_continuation() {
    let t = TempDir::new("stop");
    let storage = open_storage(&t.0.join("db")).await;
    let cwd = t.0.join("work");
    std::fs::create_dir_all(&cwd).unwrap_or_else(|e| panic!("mkdir: {e}"));
    let plug = t.0.join("stop-plugin");
    make_hook_plugin(
        &plug,
        "stoppack",
        json!({"version":1,"hooks":[{
            "id":"stop-guard","event":"Stop",
            "when":{"all":[
                {"type":"text_matches","field":"last_assistant_message","pattern":"NEED_MORE_WORK","mode":"contains"},
                {"not":{"type":"flag_set","flag":"stop_hop_done"}}
            ]},
            "then":[{"type":"set_flag","flag":"stop_hop_done"},{"type":"deny","reason":"stop hook requests one more pass"}]
        }]}),
    );
    let engine = RecordingEngine::new(vec![
        text_turn("draft with NEED_MORE_WORK"),
        text_turn("final clean completion"),
        text_turn("THIRD CALL MUST NEVER HAPPEN"),
    ]);
    let store = build_store(&t.0, &storage, engine.clone());
    store
        .register_external_plugin(plug.to_string_lossy().into_owned())
        .await
        .unwrap_or_else(|e| panic!("link: {e}"));
    store.refresh_hook_runtime().await;

    let chat = new_chat_with_dir(&storage, &cwd).await;
    run_turn(&store, chat.id(), "finish carefully", ComposerMode::Auto).await;
    assert_eq!(
        engine.call_count(),
        2,
        "Stop deny caused exactly one bounded continuation, never a third round"
    );
    let chat_after = storage
        .chats()
        .get_chat(chat.id())
        .await
        .unwrap_or_else(|e| panic!("get chat: {e}"));
    let assistant_texts: Vec<&str> = chat_after
        .messages()
        .iter()
        .filter(|m| m.role() == tessari_chat_core::chats::Role::Assistant)
        .map(|m| m.content())
        .collect();
    assert!(assistant_texts
        .iter()
        .any(|t| t.contains("final clean completion")));
    assert!(!assistant_texts
        .iter()
        .any(|t| t.contains("THIRD CALL MUST NEVER HAPPEN")));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pg6_pre_compact_hook_fires_on_manual_compact() {
    let t = TempDir::new("precompact");
    let storage = open_storage(&t.0.join("db")).await;
    let cwd = t.0.join("work");
    std::fs::create_dir_all(&cwd).unwrap_or_else(|e| panic!("mkdir: {e}"));
    let plug = t.0.join("pc-plugin");
    make_hook_plugin(
        &plug,
        "pcpack",
        json!({"version":1,"hooks":[{
            "id":"pc-notify","event":"PreCompact","matcher":"manual",
            "when":{"not":{"type":"flag_set","flag":"never_flag"}},
            "then":[{"type":"notify","text":"precompact hook notified"}]
        }]}),
    );
    let engine = RecordingEngine::new(vec![text_turn("summary of earlier conversation")]);
    let store = build_store(&t.0, &storage, engine.clone());
    store
        .register_external_plugin(plug.to_string_lossy().into_owned())
        .await
        .unwrap_or_else(|e| panic!("link: {e}"));
    store.refresh_hook_runtime().await;

    let chat = new_chat_with_dir(&storage, &cwd).await;
    for i in 0..40 {
        storage
            .chats()
            .append_message(
                chat.id(),
                tessari_chat_core::chats::Role::User,
                format!("message number {i}"),
                Vec::new(),
            )
            .await
            .unwrap_or_else(|e| panic!("append seed msg: {e}"));
    }
    tokio::time::timeout(
        std::time::Duration::from_secs(20),
        store.compact_chat(chat.id()),
    )
    .await
    .unwrap_or_else(|_| panic!("compact_chat timed out"))
    .unwrap_or_else(|e| panic!("compact_chat failed: {e}"));

    let fires = store
        .hook_audit_snapshot()
        .into_iter()
        .filter(|a| a.event == "PreCompact" && a.rule_id == "pc-notify" && a.matched)
        .count();
    assert_eq!(
        fires, 1,
        "PreCompact hook fired once on manual compact call"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pg6_stop_unconditional_deny_bounded_to_single_continuation() {
    let t = TempDir::new("stopuncond");
    let storage = open_storage(&t.0.join("db")).await;
    let cwd = t.0.join("work");
    std::fs::create_dir_all(&cwd).unwrap_or_else(|e| panic!("mkdir: {e}"));
    let plug = t.0.join("stop-uncond-plugin");
    make_hook_plugin(
        &plug,
        "stopuncondpack",
        json!({"version":1,"hooks":[{
            "id":"stop-always","event":"Stop",
            "when":{"type":"mode_is","mode":"auto"},
            "then":[{"type":"deny","reason":"unconditional stop block"}]
        }]}),
    );
    let engine = RecordingEngine::new(vec![
        text_turn("pass one output"),
        text_turn("pass two output"),
        text_turn("pass three must never persist"),
        text_turn("pass four must never persist"),
    ]);
    let store = build_store(&t.0, &storage, engine.clone());
    store
        .register_external_plugin(plug.to_string_lossy().into_owned())
        .await
        .unwrap_or_else(|e| panic!("link: {e}"));
    store.refresh_hook_runtime().await;

    let chat = new_chat_with_dir(&storage, &cwd).await;
    run_turn(&store, chat.id(), "finish pass", ComposerMode::Auto).await;
    assert_eq!(
        engine.call_count(),
        2,
        "unconditional Stop deny without session flag must still stop after ONE continuation"
    );
    let chat_after = storage
        .chats()
        .get_chat(chat.id())
        .await
        .unwrap_or_else(|e| panic!("get chat: {e}"));
    let assistant_texts: Vec<&str> = chat_after
        .messages()
        .iter()
        .filter(|m| m.role() == tessari_chat_core::chats::Role::Assistant)
        .map(|m| m.content())
        .collect();
    assert!(assistant_texts
        .iter()
        .any(|x| x.contains("pass two output")));
    assert!(
        !assistant_texts
            .iter()
            .any(|x| x.contains("pass three must never persist")),
        "third model pass never ran"
    );
}
