//! Live StorageStore worker proof for committed BGV hook fixture (Variant A).

use tessari_chat_ui::tool_blocks::{hook_row_status_label, parse_stored_tool_result};
use tessari_chat_ui::views::{ChatStore, StreamEvent};
use tessari_chat_ui::ComposerMode;

use super::hook_test_support::*;

const RULES_BYTES: &[u8] = include_bytes!("test_fixtures/bgv_tessari_hooks.json");

fn make_real_bgv_plugin(dir: &std::path::Path) {
    write_json(
        &dir.join(".tessari-plugin/plugin.json"),
        &serde_json::json!({
            "name": "bgv-ai-agent-framework",
            "version": "2.0.0",
            "description": "Variant A generic hook rules fixture for live worker test",
            "tessariHooks": "./.tessari-plugin/hooks.json"
        }),
    );
    std::fs::create_dir_all(dir.join(".tessari-plugin")).unwrap_or_else(|e| panic!("mkdir: {e}"));
    std::fs::write(dir.join(".tessari-plugin/hooks.json"), RULES_BYTES)
        .unwrap_or_else(|e| panic!("write fixture hooks.json: {e}"));
    let back = std::fs::read(dir.join(".tessari-plugin/hooks.json")).unwrap_or_default();
    assert_eq!(
        back, RULES_BYTES,
        "live plugin hooks.json byte-equal to committed fixture"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pg6_bgv_live_fixture_gates_block_enabled_write_and_skip_disabled() {
    let t = TempDir::new("bgv-live-write");
    let storage = open_storage(&t.0.join("db")).await;
    let cwd = t.0.join("work");
    std::fs::create_dir_all(&cwd).unwrap_or_else(|e| panic!("mkdir: {e}"));
    write_file(
        &cwd.join(".bgv/05_project_profile.md"),
        "Architecture tier: standard\n",
    );
    let plug = t.0.join("real-bgv-plugin");
    make_real_bgv_plugin(&plug);

    let target = cwd.join("probe_target.rs");
    let write_call = |id: &str| {
        tool_turn(
            id,
            "write",
            &serde_json::json!({"file_path": "probe_target.rs", "content": "pub const PROBE: u8 = 1;\n"})
                .to_string(),
        )
    };
    let engine = RecordingEngine::new(vec![
        write_call("w-en"),
        text_turn("enabled finished"),
        write_call("w-dis"),
        text_turn("disabled finished"),
    ]);
    let store = build_store(&t.0, &storage, engine.clone());
    let ov = store
        .register_external_plugin(plug.to_string_lossy().into_owned())
        .await
        .unwrap_or_else(|e| panic!("register external: {e}"));
    let pid = ov.plugins[0].id.clone();
    assert!(
        store.refresh_hook_runtime().await > 0,
        "real fixture rules loaded from plugin folder"
    );

    let chat1 = new_chat_with_dir(&storage, &cwd).await;
    let ev1 = run_turn(&store, chat1.id(), "create rust module", ComposerMode::Auto).await;
    assert!(
        !target.exists(),
        "enabled BGV fixture PreToolUse gate blocked write before file creation"
    );
    assert!(
        ev1.iter().any(|e| matches!(e, StreamEvent::ToolFinished { name, failed, .. } if name == "write" && *failed)),
        "write ToolFinished emitted with failed=true on hook deny"
    );
    assert!(
        store
            .hook_audit_snapshot()
            .iter()
            .any(|a| a.matched && a.event == "PreToolUse"),
        "fixture PreToolUse rules recorded matched audit entries on real worker"
    );

    let chat1_after = storage
        .chats()
        .get_chat(chat1.id())
        .await
        .unwrap_or_else(|e| panic!("chat: {e}"));
    let mut saw_blocked_hook_row = false;
    let mut saw_rust_refs_refusal = false;
    for m in chat1_after.messages() {
        if let Some((n, _, out)) = parse_stored_tool_result(m.content()) {
            if n == "plugin_hook" && out.starts_with("blocked:") {
                saw_blocked_hook_row = true;
            }
            if out.contains("concurrency-primitives.md")
                && out.contains("project-structure-canon.md")
                && out.contains("async-patterns.md")
            {
                saw_rust_refs_refusal = true;
            }
        }
    }
    assert!(
        saw_blocked_hook_row,
        "hook firing surfaced as blocked hook message in chat"
    );
    assert!(
        saw_rust_refs_refusal,
        "blocked write names all three required Rust reference files"
    );
    let blocks = tessari_chat_ui::tool_blocks::build_turn_blocks(chat1_after.messages());
    assert!(blocks.iter().any(|b| matches!(b, tessari_chat_ui::tool_blocks::TurnBlock::ToolGroup(g) if g.calls.iter().any(|c| c.name == "plugin_hook" && hook_row_status_label(c) == "blocked"))));

    store
        .set_plugin_enabled(pid, false)
        .await
        .unwrap_or_else(|e| panic!("disable plugin: {e}"));
    assert_eq!(
        store.refresh_hook_runtime().await,
        0,
        "disabling plugin unloads all hook rules"
    );

    let chat2 = new_chat_with_dir(&storage, &cwd).await;
    let ev2 = run_turn(
        &store,
        chat2.id(),
        "create rust module again",
        ComposerMode::Auto,
    )
    .await;
    assert!(
        target.exists(),
        "disabled plugin produced zero hook blocks; write tool created target file: {ev2:?}"
    );
    assert_eq!(
        std::fs::read_to_string(&target).unwrap_or_default(),
        "pub const PROBE: u8 = 1;\n",
        "disabled run wrote exact content from tool input"
    );
    assert!(ev2.iter().any(|e| matches!(e, StreamEvent::ToolFinished { name, failed, .. } if name == "write" && !*failed)));
}
