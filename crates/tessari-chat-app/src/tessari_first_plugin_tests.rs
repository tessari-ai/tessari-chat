//! W6 PG7 first plugin tests: portable temp-copy overlay/link/hook isolation test
//! plus ignored live smoke test against /opt/work/code/ai-agent-framework in place.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use tessari_chat_ui::views::{ChatStore, StreamEvent};
use tessari_chat_ui::ComposerMode;

use super::hook_test_support::{
    build_store, new_chat_with_dir, open_storage, run_turn, text_turn, tool_turn, write_file,
    write_json, RecordingEngine, TempDir,
};

const RULES_BYTES: &[u8] = include_bytes!("test_fixtures/bgv_tessari_hooks.json");
const LIVE_ROOT: &str = "/opt/work/code/ai-agent-framework";

fn expected_rule_count() -> usize {
    let raw = std::str::from_utf8(RULES_BYTES).unwrap_or("");
    let (rules, warnings) = tessari_chat_infrastructure::plugins::hooks::parse_rules_json(raw);
    assert!(
        warnings.is_empty(),
        "fixture rules parse without warnings: {warnings:?}"
    );
    assert!(
        rules.len() <= 8,
        "lean hook set ceiling exceeded: {}",
        rules.len()
    );
    rules.len()
}

fn seed_profile(cwd: &Path) {
    write_file(
        &cwd.join(".bgv/05_project_profile.md"),
        "Architecture tier: standard\n",
    );
}

fn write_scripted_store(
    t: &TempDir,
    storage: &tessari_chat_storage::Storage,
    tag: &str,
) -> (Arc<RecordingEngine>, crate::store::StorageStore) {
    let write_call = tool_turn(
        &format!("{tag}-w"),
        "write",
        &serde_json::json!({"file_path": "probe_w6_target.rs", "content": "pub const W6: u8 = 1;\n"})
            .to_string(),
    );
    let engine = RecordingEngine::new(vec![write_call, text_turn("finished")]);
    let store = build_store(&t.0, storage, engine.clone());
    (engine, store)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tessari_portable_plugin_overlay_in_place_and_hooks_isolated() {
    let t = TempDir::new("w6-portable");
    let storage = open_storage(&t.0.join("db")).await;
    let plug = t.0.join("external-bgv-analog");
    write_json(
        &plug.join(".claude-plugin/plugin.json"),
        &serde_json::json!({"name": "claude-base-name", "version": "1.0.0"}),
    );
    write_json(
        &plug.join(".tessari-plugin/plugin.json"),
        &serde_json::json!({
            "name": "w6portable",
            "version": "2.0.0",
            "description": "Portable overlay plugin fixture",
            "skills": ["./skills"],
            "commands": ["./commands"],
            "tessariHooks": "./.tessari-plugin/hooks.json"
        }),
    );
    write_file(
        &plug.join("skills/alpha/SKILL.md"),
        "---\nname: alpha\ndescription: Alpha skill\n---\nALPHA W6 BODY\n",
    );
    write_file(
        &plug.join("skills/beta/SKILL.md"),
        "---\nname: beta\ndescription: Beta skill\n---\nBETA W6 BODY\n",
    );
    write_file(
        &plug.join("commands/hello.md"),
        "PORTABLE HELLO BODY $ARGUMENTS\n",
    );
    write_file(
        &plug.join(".tessari-plugin/hooks.json"),
        std::str::from_utf8(RULES_BYTES).unwrap_or("{}"),
    );
    let sentinel = t.0.join("untrusted_command_hook_ran.marker");
    write_json(
        &plug.join("hooks/hooks.json"),
        &serde_json::json!({
            "hooks": {
                "PreToolUse": [{
                    "matcher": "write",
                    "hooks": [{
                        "type": "command",
                        "command": "/usr/bin/touch",
                        "args": [sentinel.to_string_lossy()]
                    }]
                }]
            }
        }),
    );

    let (_engine, store) = write_scripted_store(&t, &storage, "port");
    let ov = store
        .register_external_plugin(plug.to_string_lossy().to_string())
        .await
        .unwrap_or_else(|e| panic!("register external portable plugin: {e}"));
    let row = ov
        .plugins
        .iter()
        .find(|p| p.name == "w6portable")
        .unwrap_or_else(|| panic!("w6portable row in overview: {:?}", ov.plugins));
    assert_eq!(row.origin, "external", "origin label external");
    assert_eq!(
        row.name, "w6portable",
        "tessari overlay name overrides claude base name"
    );
    let canon_plug = plug
        .canonicalize()
        .unwrap_or_else(|e| panic!("canon plug: {e}"));
    assert_eq!(
        PathBuf::from(&row.plugin_dir),
        canon_plug,
        "external plugin linked by directory in place (never copied into plugins home)"
    );
    assert!(row.enabled, "linked plugin enabled by default");
    assert!(
        !row.trust_command_hooks,
        "trust_command_hooks defaults to false"
    );
    assert_eq!(
        row.skills_count, 2,
        "skills scanned once without duplicates: {row:?}"
    );
    assert_eq!(row.commands_count, 1, "commands count exact: {row:?}");
    assert_eq!(
        row.command_hooks_count, 0,
        "native overlay plugin inventories no Claude command hooks"
    );

    let skill_rows = storage
        .skills()
        .list()
        .await
        .unwrap_or_else(|e| panic!("skills list: {e}"));
    for expected in ["w6portable:alpha", "w6portable:beta"] {
        assert!(
            skill_rows
                .iter()
                .any(|s| s.name == expected && s.source.as_str() == "plugin"),
            "namespaced plugin skill {expected} synced: {skill_rows:?}"
        );
    }
    let (md_name, md_text) = store
        .skill_markdown("w6portable:alpha".to_string())
        .await
        .unwrap_or_else(|e| panic!("skill_markdown namespaced: {e}"));
    assert_eq!(md_name, "w6portable:alpha");
    assert!(md_text.contains("ALPHA W6 BODY"));
    assert!(
        store.skill_markdown("alpha".to_string()).await.is_err(),
        "bare unprefixed alpha must not resolve to plugin skill"
    );

    let rendered = store
        .render_plugin_command("w6portable:hello".to_string(), "ARGS-X".to_string())
        .await
        .unwrap_or_else(|e| panic!("render plugin command: {e}"));
    assert!(
        rendered.contains("PORTABLE HELLO BODY"),
        "plugin command body rendered: {rendered}"
    );

    // Reduced declarative rules load; untrusted external command hooks contribute 0 active units.
    assert_eq!(
        store.refresh_hook_runtime().await,
        expected_rule_count(),
        "reduced declarative rules active and 0 untrusted command hooks active"
    );

    let cwd = t.0.join("work");
    std::fs::create_dir_all(&cwd).unwrap_or_else(|e| panic!("mkdir cwd: {e}"));
    seed_profile(&cwd);
    let chat = new_chat_with_dir(&storage, &cwd).await;
    let events = run_turn(&store, chat.id(), "write rust probe", ComposerMode::Auto).await;
    assert!(
        !cwd.join("probe_w6_target.rs").exists(),
        "declarative PreToolUse rule from overlay hooks.json blocked write: {events:?}"
    );
    assert!(
        !sentinel.exists(),
        "native-source plugin never pulls Claude hooks/hooks.json so script is never spawned"
    );
    assert!(
        events.iter().any(|e| matches!(e, StreamEvent::ToolFinished { name, failed, .. } if name == "write" && *failed)),
        "hook denial emitted failed=true ToolFinished"
    );

    store
        .set_plugin_enabled(row.id.clone(), false)
        .await
        .unwrap_or_else(|e| panic!("disable plugin: {e}"));
    assert_eq!(
        store.refresh_hook_runtime().await,
        0,
        "disabled plugin unloads all declarative rules (activation isolation)"
    );
    assert!(
        plug.join(".tessari-plugin/hooks.json").is_file(),
        "Remove/disable never deletes external plugin files"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires local /opt/work/code/ai-agent-framework checkout"]
async fn tessari_live_bgv_plugin_path_smoke() {
    let live = Path::new(LIVE_ROOT);
    let manifest_p = live.join(".tessari-plugin/plugin.json");
    let hooks_p = live.join(".tessari-plugin/hooks.json");
    let readme_p = live.join(".tessari-plugin/README.md");
    assert!(
        manifest_p.is_file(),
        "live .tessari-plugin/plugin.json exists"
    );
    assert!(hooks_p.is_file(), "live .tessari-plugin/hooks.json exists");
    assert!(readme_p.is_file(), "live .tessari-plugin/README.md exists");
    for superseded in [
        "integrations/tessari",
        "hooks/tessari-hooks.json",
        "docs/tessari-plugin.md",
    ] {
        assert!(
            !live.join(superseded).exists(),
            "superseded path must stay absent: {superseded}"
        );
    }
    let live_hooks_bytes = std::fs::read(&hooks_p).unwrap_or_default();
    assert_eq!(
        live_hooks_bytes, RULES_BYTES,
        "live hooks.json must be byte-equal to committed fixture bgv_tessari_hooks.json"
    );
    let mv: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&manifest_p).unwrap_or_default())
            .unwrap_or_else(|e| panic!("manifest json parse: {e}"));
    assert_eq!(
        mv.get("name").and_then(|v| v.as_str()),
        Some("bgv-ai-agent-framework")
    );
    assert_eq!(mv.get("skills"), Some(&serde_json::json!(["./skills"])));
    assert_eq!(mv.get("commands"), Some(&serde_json::json!(["./commands"])));
    assert_eq!(
        mv.get("tessariHooks").and_then(|v| v.as_str()),
        Some("./.tessari-plugin/hooks.json")
    );
    assert!(
        mv.get("mcpServers").is_none(),
        "manifest declares no mcpServers"
    );

    let parsed = tessari_chat_infrastructure::plugins::parse_plugin_dir(live)
        .unwrap_or_else(|e| panic!("parse live plugin dir: {e}"));
    assert_eq!(parsed.name, "bgv-ai-agent-framework");
    assert_eq!(
        parsed.declarative_rules_raw.len(),
        expected_rule_count(),
        "reduced declarative rules parsed from live tessariHooks"
    );
    assert!(
        parsed.command_hooks.is_empty(),
        "native tessariHooks plugin does not inventory root Claude hooks/hooks.json: count {}",
        parsed.command_hooks.len()
    );
    assert_eq!(
        parsed.command_hooks_raw,
        serde_json::json!({}),
        "native tessariHooks plugin has empty command_hooks_raw"
    );
    assert!(
        parsed
            .skills
            .iter()
            .all(|s| s.name.starts_with("bgv-ai-agent-framework:")),
        "all live skills namespaced bgv-ai-agent-framework:<name> (count {})",
        parsed.skills.len()
    );
    assert!(
        parsed
            .commands
            .iter()
            .all(|c| c.name.starts_with("bgv-ai-agent-framework:")),
        "all live commands namespaced bgv-ai-agent-framework:<name> (count {})",
        parsed.commands.len()
    );

    let t = TempDir::new("w6-live");
    let storage = open_storage(&t.0.join("db")).await;
    let (_engine, store) = write_scripted_store(&t, &storage, "live");
    let ov = store
        .register_external_plugin(LIVE_ROOT.to_string())
        .await
        .unwrap_or_else(|e| panic!("link live external plugin by directory: {e}"));
    let row = ov
        .plugins
        .iter()
        .find(|p| p.name == "bgv-ai-agent-framework")
        .unwrap_or_else(|| panic!("live plugin row present: {:?}", ov.plugins));
    assert_eq!(row.origin, "external");
    let canon_live = live
        .canonicalize()
        .unwrap_or_else(|e| panic!("canon live: {e}"));
    assert_eq!(
        PathBuf::from(&row.plugin_dir),
        canon_live,
        "live plugin linked from its exact storage directory without moving"
    );
    assert!(
        row.enabled && !row.trust_command_hooks,
        "enabled, untrusted command hooks by default: {row:?}"
    );
    assert_eq!(
        row.command_hooks_count, 0,
        "native plugin overview reports 0 Claude command hooks"
    );
    assert_eq!(
        row.skills_count,
        parsed.skills.len(),
        "overview skills_count matches parsed"
    );
    assert_eq!(
        row.commands_count,
        parsed.commands.len(),
        "overview commands_count matches parsed"
    );

    let sync = store
        .sync_plugins_and_skills()
        .await
        .unwrap_or_else(|e| panic!("sync plugins and skills: {e}"));
    assert!(
        sync.plugins.iter().any(|p| p.id == row.id),
        "linked live plugin persists across overview sync"
    );

    assert_eq!(
        store.refresh_hook_runtime().await,
        expected_rule_count(),
        "all reduced declarative rules from live .tessari-plugin/hooks.json active and 0 untrusted command hooks"
    );

    let cwd = t.0.join("work");
    std::fs::create_dir_all(&cwd).unwrap_or_else(|e| panic!("mkdir cwd: {e}"));
    seed_profile(&cwd);
    let chat = new_chat_with_dir(&storage, &cwd).await;
    let events = run_turn(&store, chat.id(), "create rust module", ComposerMode::Auto).await;
    assert!(
        !cwd.join("probe_w6_target.rs").exists(),
        "declarative rules from live linked plugin blocked write on real StorageStore worker: {events:?}"
    );
    assert!(
        store
            .hook_audit_snapshot()
            .iter()
            .any(|a| a.matched && a.event == "PreToolUse"),
        "live plugin hook firing recorded in matched audit log"
    );

    store
        .set_plugin_enabled(row.id.clone(), false)
        .await
        .unwrap_or_else(|e| panic!("disable live plugin: {e}"));
    assert_eq!(
        store.refresh_hook_runtime().await,
        0,
        "disable removes all active live rules"
    );
}

#[test]
fn docs_plugin_hook_examples_all_parse() {
    let guide = include_str!("../../../docs/plugins-and-hooks.md");
    let mut blocks = Vec::new();
    for seg in guide.split("<!-- hook-example -->").skip(1) {
        let start_marker = "```json\n";
        let s = seg
            .find(start_marker)
            .unwrap_or_else(|| panic!("json fence after marker"));
        let rest = &seg[s + start_marker.len()..];
        let e = rest
            .find("```")
            .unwrap_or_else(|| panic!("closing json fence"));
        blocks.push(&rest[..e]);
    }
    assert_eq!(
        blocks.len(),
        8,
        "all 8 marked hook example blocks extracted"
    );
    let mut events = std::collections::BTreeSet::new();
    for (i, raw) in blocks.iter().enumerate() {
        let (rules, warnings) = tessari_chat_infrastructure::plugins::hooks::parse_rules_json(raw);
        assert!(
            warnings.is_empty(),
            "example {i} parse warnings: {warnings:?}"
        );
        assert!(!rules.is_empty(), "example {i} produced rules");
        for r in &rules {
            events.insert(r.event.as_str());
        }
    }
    for ev in [
        "SessionStart",
        "UserPromptSubmit",
        "PreToolUse",
        "PostToolUse",
        "PreCompact",
        "Stop",
    ] {
        assert!(
            events.contains(ev),
            "guide examples cover event {ev}: {events:?}"
        );
    }
}
