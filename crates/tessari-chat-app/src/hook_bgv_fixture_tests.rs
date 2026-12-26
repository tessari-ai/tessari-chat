//! Validation and behavior tests for the committed BGV Variant A hook rules fixture.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;
use tessari_chat_infrastructure::plugins::hooks::{
    evaluate_declarative, parse_rules_json, HookAction, HookEvalContext, HookEvent, HookOutcome,
    HookSessionState, LoadedContextTracker,
};

use super::hook_test_support::{write_file, TempDir};

const RULES_JSON: &str = include_str!("test_fixtures/bgv_tessari_hooks.json");
const CASES_JSON: &str = include_str!("test_fixtures/bgv_tessari_hook_cases.json");
const EXPECTED_RULES: usize = 81;

fn field_str<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key).and_then(Value::as_str).unwrap_or("")
}

fn build_loaded(v: &Value) -> LoadedContextTracker {
    let mut loaded = LoadedContextTracker::default();
    if let Some(arr) = v.get("skills").and_then(Value::as_array) {
        for s in arr {
            if let Some(name) = s.as_str() {
                loaded.record_injected_skill(name);
            }
        }
    }
    if let Some(arr) = v.get("refs").and_then(Value::as_array) {
        for pair in arr {
            if let Some(items) = pair.as_array() {
                if let (Some(sk), Some(rf)) = (
                    items.first().and_then(Value::as_str),
                    items.get(1).and_then(Value::as_str),
                ) {
                    loaded.refs.insert((sk.to_string(), rf.to_string()));
                }
            }
        }
    }
    loaded
}

fn eval_single(
    rule: &tessari_chat_infrastructure::plugins::hooks::CompiledRule,
    v: &Value,
    cwd: &std::path::Path,
    plugin_root: &std::path::Path,
    state: &mut HookSessionState,
) -> HookOutcome {
    let loaded = build_loaded(v);
    let tool_input_json =
        serde_json::to_string(&v["tool_input"]).unwrap_or_else(|_| "{}".to_string());
    let tool_input_json = tool_input_json.as_str();
    let env_map: BTreeMap<String, String> = v
        .get("env")
        .and_then(Value::as_object)
        .map(|m| {
            m.iter()
                .filter_map(|(k, val)| val.as_str().map(|s| (k.clone(), s.to_string())))
                .collect()
        })
        .unwrap_or_default();
    let mode = field_str(v, "mode");
    let mode = if mode.is_empty() { "auto" } else { mode };
    let ctx = HookEvalContext {
        event: rule.event,
        session_source: field_str(v, "session_source"),
        trigger: field_str(v, "trigger"),
        prompt: field_str(v, "prompt"),
        tool_name: field_str(v, "tool_name"),
        tool_input_json,
        tool_output: field_str(v, "tool_output"),
        context_text: field_str(v, "context_text"),
        last_assistant_message: field_str(v, "last_assistant_message"),
        cwd,
        plugin_root,
        mode,
        context_tokens: v.get("context_tokens").and_then(Value::as_u64),
        context_window_tokens: v
            .get("context_window_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(200_000),
        loaded: &loaded,
    };
    let env_lookup = |name: &str| env_map.get(name).cloned();
    evaluate_declarative(
        std::slice::from_ref(rule),
        rule.event,
        "bgv-ai-agent-framework",
        &ctx,
        state,
        &env_lookup,
    )
}

#[test]
fn pg6_bgv_fixture_parses_cleanly_with_expected_budget_and_unique_ids() {
    assert!(
        RULES_JSON.is_ascii(),
        "committed hooks fixture must be pure ASCII"
    );
    let (rules, warnings) = parse_rules_json(RULES_JSON);
    assert!(
        warnings.is_empty(),
        "fixture must compile with zero warnings: {warnings:?}"
    );
    assert_eq!(
        rules.len(),
        EXPECTED_RULES,
        "expected {EXPECTED_RULES} generic JSON rules"
    );
    let ids: BTreeSet<&str> = rules.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(
        ids.len(),
        EXPECTED_RULES,
        "all rule ids unique (for disabled_hook_ids toggles)"
    );
    for ev in [
        HookEvent::SessionStart,
        HookEvent::UserPromptSubmit,
        HookEvent::PreToolUse,
        HookEvent::PostToolUse,
        HookEvent::PreCompact,
        HookEvent::Stop,
    ] {
        assert!(
            rules.iter().any(|r| r.event == ev),
            "event {ev:?} covered in fixture"
        );
    }
}

#[test]
fn pg6_bgv_fixture_all_rules_pass_positive_and_negative_cases() {
    let (rules, warnings) = parse_rules_json(RULES_JSON);
    assert!(warnings.is_empty());
    let cases: Value =
        serde_json::from_str(CASES_JSON).unwrap_or_else(|e| panic!("cases json: {e}"));
    let arr = cases.as_array().cloned().unwrap_or_default();
    assert!(
        arr.len() >= 150,
        "rich case corpus expected, got {}",
        arr.len()
    );

    let t_root = TempDir::new("bgv-cases-root");
    let mut seen_ids = BTreeSet::new();
    for (idx, case) in arr.iter().enumerate() {
        let rid = field_str(case, "rule_id");
        seen_ids.insert(rid.to_string());
        let rule = rules
            .iter()
            .find(|r| r.id == rid)
            .unwrap_or_else(|| panic!("case references missing rule {rid}"));
        let case_dir = t_root.0.join(format!("c{idx}"));
        std::fs::create_dir_all(&case_dir).unwrap_or_else(|e| panic!("mkdir case dir: {e}"));
        let plugin_root = case_dir.join("plugin-root");
        std::fs::create_dir_all(&plugin_root).unwrap_or_else(|e| panic!("mkdir plugin root: {e}"));
        if let Some(files) = case.get("files").and_then(Value::as_object) {
            for (rel, content) in files {
                write_file(&case_dir.join(rel), content.as_str().unwrap_or(""));
            }
        }
        let mut state = HookSessionState::default();
        if let Some(seed) = case.get("seed_flags").and_then(Value::as_array) {
            for f in seed {
                if let Some(s) = f.as_str() {
                    state.flags.insert(s.to_string());
                }
            }
        }
        let out = eval_single(rule, case, &case_dir, &plugin_root, &mut state);
        let matched = out.audit.iter().any(|a| a.matched);
        let expect_matched = case
            .get("expect_matched")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        assert_eq!(
            matched, expect_matched,
            "case #{idx} rule {rid} expect_matched={expect_matched}, audit={:?}, out.context={:?}",
            out.audit, out.context_notes
        );
        if expect_matched {
            assert!(
                out.audit.iter().all(|a| a.error.is_none()),
                "rule {rid} positive case must not hit condition errors: {:?}",
                out.audit
            );
            let has_deny = rule
                .then
                .iter()
                .any(|a| matches!(a, HookAction::Deny { .. }));
            if has_deny {
                assert!(
                    out.deny_reason.is_some() || out.downgraded,
                    "rule {rid} deny action must yield deny_reason or downgraded note"
                );
            }
        }
    }
    assert_eq!(
        seen_ids.len(),
        EXPECTED_RULES,
        "every rule covered by case corpus"
    );
}

#[test]
fn pg6_bgv_fixture_bash_evidence_flags_unlock_commit_gate_across_events() {
    let (rules, _) = parse_rules_json(RULES_JSON);
    let find = |id: &str| {
        rules
            .iter()
            .find(|r| r.id == id)
            .cloned()
            .unwrap_or_else(|| panic!("missing {id}"))
    };
    let be_q = find("bgv-bash-evidence-quality");
    let be_t = find("bgv-bash-evidence-tests");
    let cg_block = find("bgv-commit-gate-block");

    let t = TempDir::new("bgv-chain");
    let plugin_root = t.0.join("plugin");
    std::fs::create_dir_all(&plugin_root).unwrap_or_else(|e| panic!("mkdir: {e}"));
    let mut state = HookSessionState::default();

    let before =
        serde_json::json!({"tool_name": "bash", "tool_input": {"command": "git commit -m x"}});
    let before_out = eval_single(&cg_block, &before, &t.0, &plugin_root, &mut state);
    assert!(
        before_out.deny_reason.is_some(),
        "commit blocked before quality/tests flags"
    );

    let q_input = serde_json::json!({"tool_name": "bash", "tool_input": {"command": "cargo clippy --workspace -- -D warnings"}, "tool_output": "   Compiling app\n    Finished `dev` profile"});
    let q_out = eval_single(&be_q, &q_input, &t.0, &plugin_root, &mut state);
    assert!(q_out
        .audit
        .iter()
        .any(|a| a.matched && a.rule_id == "bgv-bash-evidence-quality"));
    assert!(
        state.flags.contains("bgv-g-quality"),
        "BE-01 set bgv-g-quality flag"
    );

    let t_input = serde_json::json!({"tool_name": "bash", "tool_input": {"command": "cargo test --workspace"}, "tool_output": "test result: ok. 42 passed; 0 failed; 0 ignored"});
    let t_out = eval_single(&be_t, &t_input, &t.0, &plugin_root, &mut state);
    assert!(t_out
        .audit
        .iter()
        .any(|a| a.matched && a.rule_id == "bgv-bash-evidence-tests"));
    assert!(
        state.flags.contains("bgv-g-tests"),
        "BE-02 set bgv-g-tests flag"
    );

    let after_out = eval_single(&cg_block, &before, &t.0, &plugin_root, &mut state);
    assert!(
        after_out.deny_reason.is_none(),
        "commit gate unblocks after QUALITY+TESTS flags recorded"
    );
}

struct FixtureCall<'a> {
    event: HookEvent,
    session_source: &'a str,
    tool_name: &'a str,
    file_path: &'a str,
}

fn run_fixture_event(
    rules: &[tessari_chat_infrastructure::plugins::hooks::CompiledRule],
    call: FixtureCall<'_>,
    cwd: &std::path::Path,
    plugin_root: &std::path::Path,
    state: &mut HookSessionState,
    loaded: &LoadedContextTracker,
) -> HookOutcome {
    let mut tool_input = serde_json::json!({});
    if !call.file_path.is_empty() {
        tool_input = serde_json::json!({"file_path": call.file_path, "content": "x"});
    }
    let input_json = tool_input.to_string();
    let ctx = HookEvalContext {
        event: call.event,
        session_source: call.session_source,
        trigger: "",
        prompt: "edit code",
        tool_name: call.tool_name,
        tool_input_json: &input_json,
        tool_output: "",
        context_text: "",
        last_assistant_message: "",
        cwd,
        plugin_root,
        mode: "auto",
        context_tokens: None,
        context_window_tokens: 200_000,
        loaded,
    };
    evaluate_declarative(
        rules,
        call.event,
        "bgv-ai-agent-framework",
        &ctx,
        state,
        &|_| None,
    )
}

fn fixture_rules_of(
    all: &[tessari_chat_infrastructure::plugins::hooks::CompiledRule],
    event: HookEvent,
) -> Vec<tessari_chat_infrastructure::plugins::hooks::CompiledRule> {
    all.iter().filter(|r| r.event == event).cloned().collect()
}

#[test]
fn test_fixture_relative_bgv_plan_write_is_exempt_from_pretooluse_denies() {
    let (rules, w) = parse_rules_json(RULES_JSON);
    assert!(w.is_empty());
    let pre = fixture_rules_of(&rules, HookEvent::PreToolUse);
    let t_root = TempDir::new("rel-bgv-exempt");
    let cwd = &t_root.0;
    let plug = t_root.0.join("plugin-root");
    std::fs::create_dir_all(&plug).unwrap_or_else(|e| panic!("mkdir: {e}"));
    write_file(&cwd.join(".bgv/05_project_profile.md"), "profile");
    // Deliberately NO .bgv/plans/ACTIVE_PLAN.md yet: model is writing its first plan file.
    // Governor skill and rust ref seeded so only path-exemption gates are under test.
    let mut loaded = LoadedContextTracker::default();
    loaded.record_injected_skill("bgv-using-framework");
    loaded.refs.insert((
        "bgv-rust-developer".to_string(),
        "references/rust-tooling-and-checks.md".to_string(),
    ));
    let mut state = HookSessionState::default();

    let out = run_fixture_event(
        &pre,
        FixtureCall {
            event: HookEvent::PreToolUse,
            session_source: "",
            tool_name: "write",
            file_path: ".bgv/plans/2026-12-27/plan.md",
        },
        cwd,
        &plug,
        &mut state,
        &loaded,
    );

    assert!(
        out.deny_reason.is_none(),
        "relative .bgv path must be exempt from framing/plan/pre-code denies, got deny: {:?}",
        out.deny_reason
    );
}

#[test]
fn test_fixture_non_bgv_folder_does_not_block_edits_even_without_plan_flags() {
    let (rules, w) = parse_rules_json(RULES_JSON);
    assert!(w.is_empty());
    let pre = fixture_rules_of(&rules, HookEvent::PreToolUse);
    let t_root = TempDir::new("non-bgv-cwd");
    let cwd = &t_root.0;
    let plug = t_root.0.join("plugin-root");
    std::fs::create_dir_all(&plug).unwrap_or_else(|e| panic!("mkdir: {e}"));
    std::fs::create_dir_all(cwd.join("src")).unwrap_or_else(|e| panic!("mkdir src: {e}"));
    // Governor skill loaded and rust refs read so skill-presence and rust-ref gates are satisfied;
    // only framing / pre-code gates would deny here.
    let mut loaded = LoadedContextTracker::default();
    loaded.record_injected_skill("bgv-using-framework");
    loaded.refs.insert((
        "bgv-rust-developer".to_string(),
        "references/rust-tooling-and-checks.md".to_string(),
    ));
    let mut state = HookSessionState::default();

    let out = run_fixture_event(
        &pre,
        FixtureCall {
            event: HookEvent::PreToolUse,
            session_source: "startup",
            tool_name: "write",
            file_path: "src/main.rs",
        },
        cwd,
        &plug,
        &mut state,
        &loaded,
    );

    assert!(
        out.deny_reason.is_none(),
        "non-BGV folder without .bgv/05_project_profile.md must not hard-block Edit/Write: {:?}",
        out.deny_reason
    );
}

#[test]
fn test_fixture_startup_session_start_prepopulates_framing_when_plan_exists() {
    let (rules, w) = parse_rules_json(RULES_JSON);
    assert!(w.is_empty());
    let ss = fixture_rules_of(&rules, HookEvent::SessionStart);
    let t_root = TempDir::new("ss-startup-plan");
    let cwd = &t_root.0;
    let plug = t_root.0.join("plugin-root");
    std::fs::create_dir_all(&plug).unwrap_or_else(|e| panic!("mkdir: {e}"));
    write_file(&cwd.join(".bgv/plans/ACTIVE_PLAN.md"), "pointer");
    let loaded = LoadedContextTracker::default();
    let mut state = HookSessionState::default();

    let _ = run_fixture_event(
        &ss,
        FixtureCall {
            event: HookEvent::SessionStart,
            session_source: "startup",
            tool_name: "",
            file_path: "",
        },
        cwd,
        &plug,
        &mut state,
        &loaded,
    );

    assert!(
        state.flags.contains("bgv-g-framing"),
        "startup SessionStart with ACTIVE_PLAN.md on disk must pre-populate bgv-g-framing: {:?}",
        state.flags
    );
}

#[test]
fn test_fixture_governor_missing_reminder_fires_once_not_every_prompt() {
    let (rules, w) = parse_rules_json(RULES_JSON);
    assert!(w.is_empty());
    let up = fixture_rules_of(&rules, HookEvent::UserPromptSubmit);
    let t_root = TempDir::new("prompt-once");
    let cwd = &t_root.0;
    let plug = t_root.0.join("plugin-root");
    std::fs::create_dir_all(&plug).unwrap_or_else(|e| panic!("mkdir: {e}"));
    write_file(&cwd.join(".bgv/05_project_profile.md"), "profile");
    let loaded = LoadedContextTracker::default();
    let mut state = HookSessionState::default();

    let mut matches = 0usize;
    for _ in 0..2 {
        let out = run_fixture_event(
            &up,
            FixtureCall {
                event: HookEvent::UserPromptSubmit,
                session_source: "user_prompt",
                tool_name: "",
                file_path: "",
            },
            cwd,
            &plug,
            &mut state,
            &loaded,
        );
        matches += out
            .audit
            .iter()
            .filter(|a| a.matched && a.rule_id == "bgv-skill-presence-prompt")
            .count();
    }

    assert_eq!(
        matches, 1,
        "governor-not-loaded reminder must fire at most once per session, not on every prompt"
    );
}

#[test]
fn test_fixture_non_bgv_plan_warning_fires_once_not_every_edit() {
    let (rules, w) = parse_rules_json(RULES_JSON);
    assert!(w.is_empty());
    let pre = fixture_rules_of(&rules, HookEvent::PreToolUse);
    let t_root = TempDir::new("nobg-warn-once");
    let cwd = &t_root.0;
    let plug = t_root.0.join("plugin-root");
    std::fs::create_dir_all(&plug).unwrap_or_else(|e| panic!("mkdir: {e}"));
    let loaded = LoadedContextTracker::default();
    let mut state = HookSessionState::default();

    let mut matches = 0usize;
    for _ in 0..2 {
        let out = run_fixture_event(
            &pre,
            FixtureCall {
                event: HookEvent::PreToolUse,
                session_source: "",
                tool_name: "edit",
                file_path: "src/a.rs",
            },
            cwd,
            &plug,
            &mut state,
            &loaded,
        );
        matches += out
            .audit
            .iter()
            .filter(|a| a.matched && a.rule_id == "bgv-plan-gate-no-bgv")
            .count();
    }

    assert_eq!(
        matches, 1,
        "non-BGV plan warning must fire at most once per session, not on every edit"
    );
}
