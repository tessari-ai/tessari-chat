//! Validation and behavior tests for the reduced 4-rule BGV hook fixture.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;
use tessari_chat_infrastructure::plugins::hooks::{
    evaluate_declarative, parse_rules_json, parse_rules_values, HookAction, HookEvalContext,
    HookEvent, HookOutcome, HookSessionState, LoadedContextTracker,
};

use super::hook_test_support::{write_file, TempDir};

const RULES_JSON: &str = include_str!("test_fixtures/bgv_tessari_hooks.json");
const CASES_JSON: &str = include_str!("test_fixtures/bgv_tessari_hook_cases.json");
const EXPECTED_RULES: usize = 4;
const MAX_ALLOWED_RULES: usize = 8;
const BASELINE_PATHS: [&str; 4] = [
    ".bgv/05_project_profile.md",
    ".bgv/06_repo_policy.yaml",
    ".bgv/bootstrap/last-check.md",
    ".bgv/plans/ACTIVE_PLAN.md",
];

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
    eval_with_loaded(rule, v, cwd, plugin_root, state, &loaded)
}

fn eval_with_loaded(
    rule: &tessari_chat_infrastructure::plugins::hooks::CompiledRule,
    v: &Value,
    cwd: &std::path::Path,
    plugin_root: &std::path::Path,
    state: &mut HookSessionState,
    loaded: &LoadedContextTracker,
) -> HookOutcome {
    let tool_input_json = serde_json::to_string(&v["tool_input"]).unwrap_or_else(|_| "{}".into());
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
        tool_input_json: &tool_input_json,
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
        loaded,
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

fn seed_baseline(cwd: &std::path::Path) {
    for p in BASELINE_PATHS {
        write_file(&cwd.join(p), "marker\n");
    }
}

#[test]
fn pg6_bgv_fixture_parses_cleanly_with_expected_budget_and_unique_ids() {
    assert!(RULES_JSON.is_ascii(), "fixture must be pure ASCII");
    let (rules, warnings) = parse_rules_json(RULES_JSON);
    assert!(
        warnings.is_empty(),
        "fixture must compile with zero warnings: {warnings:?}"
    );
    assert_eq!(
        rules.len(),
        EXPECTED_RULES,
        "expected exactly {EXPECTED_RULES} lean rules"
    );
    assert!(
        rules.len() <= MAX_ALLOWED_RULES,
        "hard ceiling {MAX_ALLOWED_RULES}: never 60+ rules"
    );
    let ids: BTreeSet<&str> = rules.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(ids.len(), EXPECTED_RULES, "all rule ids unique");
    for ev in [
        HookEvent::SessionStart,
        HookEvent::UserPromptSubmit,
        HookEvent::PreToolUse,
    ] {
        assert!(rules.iter().any(|r| r.event == ev), "event {ev:?} present");
    }
    for ev in [
        HookEvent::PostToolUse,
        HookEvent::PreCompact,
        HookEvent::Stop,
    ] {
        assert!(
            !rules.iter().any(|r| r.event == ev),
            "reduced pack emits no {ev:?} fan-out rules"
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
        arr.len() >= 32,
        "case corpus expected >=32, got {}",
        arr.len()
    );

    let t_root = TempDir::new("bgv-cases-root");
    let mut counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for (idx, case) in arr.iter().enumerate() {
        let rid = field_str(case, "rule_id");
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
        let entry = counts.entry(rid.to_string()).or_insert((0, 0));
        if expect_matched {
            entry.0 += 1;
            assert!(
                out.audit.iter().all(|a| a.error.is_none()),
                "positive case 0 condition errors"
            );
            if rule
                .then
                .iter()
                .any(|a| matches!(a, HookAction::Deny { .. }))
            {
                assert!(
                    out.deny_reason.is_some() || out.downgraded,
                    "deny rule must deny"
                );
            }
        } else {
            entry.1 += 1;
        }
    }
    assert_eq!(
        counts.len(),
        EXPECTED_RULES,
        "every rule covered by case corpus"
    );
    for (rid, (pos, neg)) in &counts {
        assert!(
            *pos >= 4 && *neg >= 4,
            "rule {rid} needs >=4 pos and >=4 neg cases, got {pos}/{neg}"
        );
    }
}

#[test]
fn pg6_bgv_fixture_combinators_and_multi_action_rule() {
    let custom = serde_json::json!([
        {
            "id": "combo", "event": "PreToolUse", "matcher": "Edit",
            "when": {"all": [
                {"type": "flag_set", "flag": "base"},
                {"any": [{"type": "flag_set", "flag": "left"}, {"type": "flag_set", "flag": "right"}]},
                {"not": {"type": "flag_set", "flag": "blocked"}}
            ]},
            "then": [
                {"type": "set_flag", "flag": "ran"},
                {"type": "inject_context", "text": "CTX_COMBO"},
                {"type": "notify", "text": "NTF_COMBO"}
            ]
        }
    ]);
    let vals: Vec<Value> = custom.as_array().cloned().unwrap_or_default();
    let (rules, w) = parse_rules_values(&vals);
    assert!(w.is_empty() && rules.len() == 1);
    let r = &rules[0];
    let input =
        serde_json::json!({"tool_name":"edit","tool_input":{"file_path":"a.txt"},"mode":"auto"});

    for (seeds, should_match) in [
        (vec!["base", "left"], true),
        (vec!["base", "right"], true),
        (vec!["base"], false),
        (vec!["base", "left", "blocked"], false),
        (vec!["left"], false),
    ] {
        let mut st = HookSessionState::default();
        for s in &seeds {
            st.flags.insert((*s).to_string());
        }
        let t = TempDir::new("combo");
        let out = eval_single(r, &input, &t.0, &t.0, &mut st);
        let matched = out.audit.iter().any(|a| a.matched);
        assert_eq!(matched, should_match, "combo seeds={seeds:?}");
        if should_match {
            assert!(st.flags.contains("ran"), "set_flag action ran");
            assert!(out.context_notes.iter().any(|c| c.contains("CTX_COMBO")));
            assert!(out.notices.iter().any(|n| n.contains("NTF_COMBO")));
        }
    }
}

#[test]
fn pg6_bgv_fixture_session_start_bootstrap_recommendation_no_pileup() {
    let (rules, w) = parse_rules_json(RULES_JSON);
    assert!(w.is_empty());
    let ss: Vec<_> = rules
        .iter()
        .filter(|r| r.event == HookEvent::SessionStart)
        .cloned()
        .collect();
    assert_eq!(ss.len(), 1, "exactly one SessionStart rule");
    let input = serde_json::json!({"session_source":"startup","mode":"auto"});

    let t = TempDir::new("ss-healthy");
    seed_baseline(&t.0);
    let mut st = HookSessionState::default();
    for src in ["startup", "resume", "compact"] {
        let mut v = input.clone();
        v["session_source"] = Value::String(src.to_string());
        let out = eval_single(&ss[0], &v, &t.0, &t.0, &mut st);
        assert!(
            out.context_notes.is_empty() && out.notices.is_empty() && out.deny_reason.is_none(),
            "healthy baseline ({src}) has zero hook output, even without CLAUDE.md: {out:?}"
        );
    }

    let mut st2 = HookSessionState::default();
    let out_missing_one = eval_single(&ss[0], &input, &t.0, &t.0, &mut st2);
    // t.0 already has all 4 files -> still silent; remove one marker below in fresh dirs.
    assert!(out_missing_one.context_notes.is_empty());
    for (i, missing) in BASELINE_PATHS.iter().enumerate() {
        let dir = TempDir::new(&format!("ss-miss-{i}"));
        seed_baseline(&dir.0);
        std::fs::remove_file(dir.0.join(missing)).expect("remove one baseline file");
        let mut s = HookSessionState::default();
        let out = eval_single(&ss[0], &input, &dir.0, &dir.0, &mut s);
        assert_eq!(
            out.context_notes.len(),
            1,
            "exactly one recommendation when {missing} missing"
        );
        assert!(
            out.context_notes[0].contains("bgv-bootstrap")
                && out.context_notes[0].contains("bgv-project-bootstrap")
        );
        assert!(out.deny_reason.is_none() && out.notices.is_empty());
    }

    let empty_dir = TempDir::new("ss-all-missing");
    let mut s = HookSessionState::default();
    let out_all = eval_single(&ss[0], &input, &empty_dir.0, &empty_dir.0, &mut s);
    assert_eq!(
        out_all.context_notes.len(),
        1,
        "even with all 4 files missing only ONE context note fires"
    );
}

#[test]
fn pg6_bgv_fixture_workflow_recommendation_once_and_only_when_missing() {
    let (rules, w) = parse_rules_json(RULES_JSON);
    assert!(w.is_empty());
    let up: Vec<_> = rules
        .iter()
        .filter(|r| r.event == HookEvent::UserPromptSubmit)
        .cloned()
        .collect();
    assert_eq!(up.len(), 1, "exactly one UserPromptSubmit rule");
    let t = TempDir::new("up-check");
    write_file(&t.0.join(".bgv/05_project_profile.md"), "profile");
    let input = serde_json::json!({"prompt":"hello","mode":"auto"});

    let mut st = HookSessionState::default();
    let empty_loaded = LoadedContextTracker::default();
    let first = eval_with_loaded(&up[0], &input, &t.0, &t.0, &mut st, &empty_loaded);
    assert_eq!(
        first.context_notes.len(),
        1,
        "missing skill+ref recommends once"
    );
    assert!(st.flags.contains("bgv-wf-rec-warned"), "once-flag recorded");
    let second = eval_with_loaded(&up[0], &input, &t.0, &t.0, &mut st, &empty_loaded);
    assert!(
        second.context_notes.is_empty(),
        "second prompt in same session silent"
    );

    let mut loaded_full = LoadedContextTracker::default();
    loaded_full.record_injected_skill("bgv-using-framework");
    loaded_full.refs.insert((
        "bgv-using-framework".into(),
        "references/workflow-governance.md".into(),
    ));
    let mut st_ok = HookSessionState::default();
    let ok = eval_with_loaded(&up[0], &input, &t.0, &t.0, &mut st_ok, &loaded_full);
    assert!(
        ok.context_notes.is_empty(),
        "skill + workflow ref both loaded -> silent"
    );
    assert!(
        !st_ok.flags.contains("bgv-wf-rec-warned"),
        "silent healthy check does not burn once-flag"
    );
}

#[test]
fn pg6_bgv_fixture_rust_gate_and_sleep_gate_are_surgical() {
    let (rules, w) = parse_rules_json(RULES_JSON);
    assert!(w.is_empty());
    let pre: Vec<_> = rules
        .iter()
        .filter(|r| r.event == HookEvent::PreToolUse)
        .cloned()
        .collect();
    assert_eq!(
        pre.len(),
        2,
        "exactly two PreToolUse rules (rust refs + sleep)"
    );
    let t = TempDir::new("pre-gates");

    let rs_input = serde_json::json!({"tool_name":"write","tool_input":{"file_path":"src/lib.rs","content":"fn a(){}"},"mode":"auto"});
    let mut st = HookSessionState::default();
    let mut rs_out = HookOutcome::default();
    for r in &pre {
        let o = eval_single(r, &rs_input, &t.0, &t.0, &mut st);
        rs_out = tessari_chat_infrastructure::plugins::hooks::merge_hook_outcomes(vec![rs_out, o]);
    }
    let deny = rs_out.deny_reason.clone().unwrap_or_default();
    for name in [
        "concurrency-primitives.md",
        "project-structure-canon.md",
        "async-patterns.md",
    ] {
        assert!(deny.contains(name), "deny names missing ref {name}: {deny}");
    }
    assert_eq!(
        rs_out.audit.iter().filter(|a| a.matched).count(),
        1,
        "exactly one rule matched on rust gate"
    );

    let mut loaded = LoadedContextTracker::default();
    for rf in [
        "concurrency-primitives.md",
        "project-structure-canon.md",
        "async-patterns.md",
    ] {
        loaded
            .refs
            .insert(("bgv-rust-developer".into(), format!("references/{rf}")));
    }
    let mut st2 = HookSessionState::default();
    let mut allowed_out = HookOutcome::default();
    for r in &pre {
        let o = eval_with_loaded(r, &rs_input, &t.0, &t.0, &mut st2, &loaded);
        allowed_out =
            tessari_chat_infrastructure::plugins::hooks::merge_hook_outcomes(vec![allowed_out, o]);
    }
    assert!(
        allowed_out.deny_reason.is_none(),
        "all 3 refs loaded -> rs write allowed: {:?}",
        allowed_out.deny_reason
    );

    let sleep_input =
        serde_json::json!({"tool_name":"bash","tool_input":{"command":"sleep 2"},"mode":"auto"});
    let mut st3 = HookSessionState::default();
    let mut sleep_deny = false;
    for r in &pre {
        let o = eval_single(r, &sleep_input, &t.0, &t.0, &mut st3);
        if o.deny_reason
            .as_deref()
            .is_some_and(|d| d.contains("sleep"))
        {
            sleep_deny = true;
        }
    }
    assert!(sleep_deny, "local shell sleep still denied");
}
