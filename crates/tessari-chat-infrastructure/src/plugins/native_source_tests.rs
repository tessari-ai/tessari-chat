//! Native-source plugin tests: native manifest/`tessariHooks` suppresses Claude command hooks.

use serde_json::json;

use super::parse_plugin_dir;
use super::test_support::{write_file, TempDir};

fn write_root_claude_hooks(root: &std::path::Path, marker_cmd: &str) {
    write_file(
        &root.join("hooks/hooks.json"),
        &json!({
            "hooks": {
                "PreToolUse": [
                    {"matcher": "Bash", "hooks": [
                        {"type": "command", "command": marker_cmd},
                        {"type": "command", "command": "echo second"}
                    ]},
                    {"hooks": [{"type": "command", "command": "echo third"}]}
                ]
            }
        })
        .to_string(),
    );
}

#[test]
fn native_manifest_with_tessari_hooks_skips_claude_command_hooks() {
    let t = TempDir::new("native-full");
    let root = &t.0;
    write_file(
        &root.join(".claude-plugin/plugin.json"),
        &json!({
            "name": "claude-base",
            "hooks": {"PostToolUse": [{"hooks": [{"type": "command", "command": "echo claude-manifest"}]}]}
        })
        .to_string(),
    );
    write_file(
        &root.join(".tessari-plugin/plugin.json"),
        &json!({"name": "bgv-native", "tessariHooks": "./.tessari-plugin/hooks.json"}).to_string(),
    );
    write_file(
        &root.join(".tessari-plugin/hooks.json"),
        &json!({"version": 1, "hooks": [
            {"id": "n1", "event": "PreToolUse", "when": {"type": "tool_is", "names": ["bash"]}, "then": [{"type": "notify", "text": "a"}]},
            {"id": "n2", "event": "Stop", "when": {"type": "always"}, "then": [{"type": "notify", "text": "b"}]}
        ]})
        .to_string(),
    );
    write_root_claude_hooks(root, "echo claude-root");

    let p = parse_plugin_dir(root).expect("parse native plugin dir");
    assert_eq!(p.name, "bgv-native");
    assert!(
        p.command_hooks.is_empty(),
        "native tessariHooks plugin must not inventory Claude command hooks: {:?}",
        p.command_hooks
    );
    assert_eq!(
        p.command_hooks_raw,
        json!({}),
        "command_hooks_raw must be empty object for native plugin"
    );
    assert_eq!(
        p.declarative_rules_raw.len(),
        2,
        "declared native declarative rules still load"
    );
}

#[test]
fn native_plugin_json_without_tessari_hooks_still_skips_claude_hooks() {
    let t = TempDir::new("native-dir-only");
    let root = &t.0;
    write_file(
        &root.join(".tessari-plugin/plugin.json"),
        &json!({"name": "native-dir-only"}).to_string(),
    );
    write_root_claude_hooks(root, "echo claude-root");

    let p = parse_plugin_dir(root).expect("parse native-dir plugin");
    assert!(
        p.command_hooks.is_empty(),
        ".tessari-plugin/plugin.json presence suppresses Claude hooks: {:?}",
        p.command_hooks
    );
    assert_eq!(p.command_hooks_raw, json!({}));
}

#[test]
fn pure_claude_plugin_keeps_command_hooks_and_trust_defaults() {
    let t = TempDir::new("pure-claude");
    let root = &t.0;
    write_file(
        &root.join(".claude-plugin/plugin.json"),
        &json!({"name": "pure-claude"}).to_string(),
    );
    write_root_claude_hooks(root, "echo claude-a");

    let p = parse_plugin_dir(root).expect("parse pure Claude plugin");
    assert_eq!(
        p.command_hooks.len(),
        3,
        "pure Claude plugin command hooks remain inventoried"
    );
    assert!(p.command_hooks_raw.get("PreToolUse").is_some());
    assert_eq!(
        p.command_hooks[0].0, "PreToolUse#0",
        "command hook keys stable for trust toggles"
    );
}

#[test]
fn repeated_loads_keep_native_rules_once_and_ignore_claude_hook_edits() {
    let t = TempDir::new("native-repeat");
    let root = &t.0;
    write_file(
        &root.join(".tessari-plugin/plugin.json"),
        &json!({"name": "repeat-native", "tessariHooks": [{"id": "r1", "event": "Stop", "when": {"type": "always"}, "then": [{"type": "notify", "text": "x"}]}]}).to_string(),
    );
    write_root_claude_hooks(root, "echo first-cmd");

    let p1 = parse_plugin_dir(root).expect("load 1");
    let p2 = parse_plugin_dir(root).expect("load 2");
    assert_eq!(p1.declarative_rules_raw.len(), 1);
    assert_eq!(
        p2.declarative_rules_raw.len(),
        1,
        "native rule not duplicated"
    );

    write_root_claude_hooks(root, "echo changed-cmd");
    let p3 = parse_plugin_dir(root).expect("load after Claude hooks edit");
    assert!(p3.command_hooks.is_empty());
    assert_eq!(
        p1.capability_fingerprint(),
        p3.capability_fingerprint(),
        "editing Claude hooks/hooks.json must not change native plugin capability fingerprint"
    );
}
