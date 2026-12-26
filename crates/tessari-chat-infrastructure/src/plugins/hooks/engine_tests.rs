//! Core generic evaluator, conditions, session flags and action tests.

use serde_json::json;

use super::test_ctx::CtxFixture;
use super::*;

fn parse_all(items: Vec<serde_json::Value>) -> Vec<CompiledRule> {
    let (r, w) = parse_rules_values(&items);
    assert!(w.is_empty(), "parse warnings: {w:?}");
    r
}

fn run_one(
    rule_json: serde_json::Value,
    ctx: &HookEvalContext<'_>,
    state: &mut HookSessionState,
) -> HookOutcome {
    let rules = parse_all(vec![rule_json]);
    evaluate_declarative(&rules, ctx.event, "pack", ctx, state, &|k| {
        if k == "SAFE_HOME" {
            Some("/safe".to_string())
        } else {
            None
        }
    })
}

#[test]
fn pg6_text_match_modes_and_64kib_input_caps() {
    let fx = CtxFixture::new("text");
    for (op, pat, prompt, expected) in [
        ("contains", "world", "hello world", true),
        ("equals", "hello", "hello world", false),
        ("equals", "hello", "hello", true),
        ("prefix", "hel", "hello", true),
        ("suffix", "llo", "hello", true),
        ("wildcard", "h?llo *", "hello world", true),
    ] {
        let r = json!({"event":"UserPromptSubmit","when":{"type":"text_matches","field":"prompt","pattern":pat,"mode":op},"then":[{"type":"notify","text":"m"}]});
        let out = run_one(
            r,
            &fx.context(HookEvent::UserPromptSubmit, prompt),
            &mut HookSessionState::default(),
        );
        assert_eq!(out.notices.len(), usize::from(expected), "{op} {pat}");
    }
    let ic = json!({"event":"UserPromptSubmit","when":{"type":"text_matches","field":"prompt","pattern":"WORLD","mode":"contains","ignore_case":true},"then":[{"type":"notify","text":"m"}]});
    assert_eq!(
        run_one(
            ic,
            &fx.context(HookEvent::UserPromptSubmit, "hello world"),
            &mut HookSessionState::default()
        )
        .notices
        .len(),
        1
    );

    let tail_prompt = format!("{}{TAIL_MARK}", "x".repeat(70_000));
    let tail_rule = json!({"event":"UserPromptSubmit","when":{"type":"text_matches","field":"prompt","pattern":TAIL_MARK,"mode":"contains"},"then":[{"type":"notify","text":"m"}]});
    assert_eq!(
        run_one(
            tail_rule,
            &fx.context(HookEvent::UserPromptSubmit, &tail_prompt),
            &mut HookSessionState::default()
        )
        .notices
        .len(),
        0,
        "prompt keeps first 64KiB"
    );

    let out_tail = format!("{}{TAIL_MARK}", "y".repeat(70_000));
    let mut ctx = fx.context(HookEvent::PostToolUse, "");
    ctx.tool_output = &out_tail;
    let orule = json!({"event":"PostToolUse","when":{"type":"text_matches","field":"tool_output","pattern":TAIL_MARK,"mode":"contains"},"then":[{"type":"notify","text":"m"}]});
    assert_eq!(
        run_one(orule, &ctx, &mut HookSessionState::default())
            .notices
            .len(),
        1,
        "tool_output keeps last 64KiB"
    );

    ctx.tool_input_json = r#"{"file_path":"/tmp/work/a.rs","command":"cargo test"}"#;
    let fp_rule = json!({"event":"PostToolUse","when":{"all":[{"type":"text_matches","field":"file_path","pattern":"/a.rs","mode":"suffix"},{"type":"text_matches","field":"command","pattern":"cargo test","mode":"equals"}]},"then":[{"type":"notify","text":"m"}]});
    assert_eq!(
        run_one(fp_rule, &ctx, &mut HookSessionState::default())
            .notices
            .len(),
        1
    );
}

const TAIL_MARK: &str = "TAIL_MARK";

#[test]
fn pg6_tool_is_skill_loaded_and_skill_ref_loaded_from_tracker() {
    let mut fx = CtxFixture::new("track");
    fx.loaded.record_tool_outcome(
        "skill",
        r#"{"name":"pack:alpha"}"#,
        "<skill_content name=\"pack:alpha\">body</skill_content>",
        false,
    );
    assert!(fx.loaded.skills.contains("pack:alpha"));
    fx.loaded
        .record_tool_outcome("skill", r#"{"name":"pack:beta"}"#, "error: unknown", true);
    assert!(!fx.loaded.skills.contains("pack:beta"));

    let mut c1 = fx.context(HookEvent::UserPromptSubmit, "");
    c1.tool_name = "edit";
    let tool_rule = json!({"event":"UserPromptSubmit","when":{"type":"tool_is","names":["Edit"]},"then":[{"type":"notify","text":"m"}]});
    assert_eq!(
        run_one(tool_rule, &c1, &mut HookSessionState::default())
            .notices
            .len(),
        1
    );

    let sl_rule = json!({"event":"UserPromptSubmit","when":{"type":"skill_loaded","name":"alpha"},"then":[{"type":"notify","text":"m"}]});
    assert_eq!(
        run_one(
            sl_rule,
            &fx.context(HookEvent::UserPromptSubmit, ""),
            &mut HookSessionState::default()
        )
        .notices
        .len(),
        1
    );

    fx.loaded.record_tool_outcome(
        "read_skill_ref",
        r#"{"skill":"pack:alpha","file":"references/topic.md"}"#,
        "ref body",
        false,
    );
    fx.loaded.record_tool_outcome(
        "read_skill_ref",
        r#"{"skill":"pack:alpha","file":"references/fail.md"}"#,
        "error: missing",
        true,
    );
    let sr_rule = json!({"event":"UserPromptSubmit","when":{"type":"skill_ref_loaded","skill":"alpha","ref":"references/topic.md"},"then":[{"type":"notify","text":"m"}]});
    assert_eq!(
        run_one(
            sr_rule,
            &fx.context(HookEvent::UserPromptSubmit, ""),
            &mut HookSessionState::default()
        )
        .notices
        .len(),
        1
    );
    let sr_fail = json!({"event":"UserPromptSubmit","when":{"type":"skill_ref_loaded","skill":"alpha","ref":"references/fail.md"},"then":[{"type":"notify","text":"m"}]});
    assert_eq!(
        run_one(
            sr_fail,
            &fx.context(HookEvent::UserPromptSubmit, ""),
            &mut HookSessionState::default()
        )
        .notices
        .len(),
        0
    );

    fx.loaded.clear_window();
    assert_eq!(run_one(json!({"event":"UserPromptSubmit","when":{"type":"skill_loaded","name":"alpha"},"then":[{"type":"notify","text":"m"}]}), &fx.context(HookEvent::UserPromptSubmit, ""), &mut HookSessionState::default()).notices.len(), 0);
}

#[test]
fn pg6_generic_session_flags_enable_cross_event_rules() {
    let fx = CtxFixture::new("flags");
    let mark_rule = json!({"id":"mark","event":"PostToolUse","when":{"all":[{"type":"tool_is","names":["Bash"]},{"type":"text_matches","field":"tool_output","pattern":"test result: ok","mode":"contains"}]},"then":[{"type":"set_flag","flag":"my_tests_passed"}]});
    let check_rule = json!({"id":"chk","event":"PreToolUse","when":{"all":[{"type":"text_matches","field":"command","pattern":"commit","mode":"contains"},{"not":{"type":"flag_set","flag":"my_tests_passed"}}]},"then":[{"type":"deny","reason":"run tests first"}]});
    let rules = parse_all(vec![mark_rule, check_rule]);
    let mut st = HookSessionState::default();

    let mut commit_ctx = fx.context(HookEvent::PreToolUse, "");
    commit_ctx.tool_input_json = r#"{"command":"git commit -m x"}"#;
    let blocked = evaluate_declarative(
        &rules,
        HookEvent::PreToolUse,
        "pack",
        &commit_ctx,
        &mut st,
        &|_| None,
    );
    assert!(
        blocked.deny_reason.is_some(),
        "before tests pass flag, commit denied"
    );

    let mut test_ctx = fx.context(HookEvent::PostToolUse, "");
    test_ctx.tool_name = "bash";
    test_ctx.tool_output = "test result: ok. 5 passed; 0 failed";
    evaluate_declarative(
        &rules,
        HookEvent::PostToolUse,
        "pack",
        &test_ctx,
        &mut st,
        &|_| None,
    );
    assert!(st.flags.contains("my_tests_passed"));

    let after = evaluate_declarative(
        &rules,
        HookEvent::PreToolUse,
        "pack",
        &commit_ctx,
        &mut st,
        &|_| None,
    );
    assert!(
        after.deny_reason.is_none(),
        "after flag set by PostToolUse, commit allowed"
    );

    let clear = parse_all(vec![
        json!({"event":"Stop","when":{"type":"flag_set","flag":"my_tests_passed"},"then":[{"type":"clear_flag","flag":"my_tests_passed"}]}),
    ]);
    evaluate_declarative(
        &clear,
        HookEvent::Stop,
        "pack",
        &fx.context(HookEvent::Stop, ""),
        &mut st,
        &|_| None,
    );
    assert!(st.flags.is_empty(), "clear_flag removed generic flag");
}

#[test]
fn pg6_env_mode_context_pct_and_combinators() {
    let fx = CtxFixture::new("env");
    let r = json!({"event":"UserPromptSubmit","when":{"all":[{"type":"env_equals","name":"SAFE_HOME","value":"/safe"},{"type":"mode_is","mode":"read_only"},{"type":"context_pct_gte","percent":80}]},"then":[{"type":"notify","text":"m"}]});
    let mut ctx = fx.context(HookEvent::UserPromptSubmit, "");
    ctx.mode = "read_only";
    ctx.context_tokens = Some(820_000);
    assert_eq!(
        run_one(r, &ctx, &mut HookSessionState::default())
            .notices
            .len(),
        1
    );

    let mut ctx2 = fx.context(HookEvent::UserPromptSubmit, "");
    ctx2.context_tokens = None;
    let r2 = json!({"event":"UserPromptSubmit","when":{"any":[{"type":"context_pct_gte","percent":80},{"type":"env_is_set","name":"SAFE_HOME"}]},"then":[{"type":"notify","text":"m"}]});
    assert_eq!(
        run_one(r2, &ctx2, &mut HookSessionState::default())
            .notices
            .len(),
        1,
        "any branch on non-secret env works when context pct unknown"
    );
}

#[test]
fn pg6_actions_plain_text_no_template_expansion_and_emissions() {
    let fx = CtxFixture::new("actions");
    let r = json!({"id":"act1","event":"PreToolUse","when":{"type":"tool_is","names":["bash"]},"then":[
        {"type":"inject_context","text":"note $HOME and ${SECRET_TOKEN} stay literal"},
        {"type":"notify","text":"watch"},
        {"type":"set_flag","flag":"custom_flag"}
    ]});
    let mut st = HookSessionState::default();
    let out = run_one(r, &fx.context(HookEvent::PreToolUse, ""), &mut st);
    assert!(out.deny_reason.is_none());
    assert_eq!(
        out.context_notes,
        vec!["note $HOME and ${SECRET_TOKEN} stay literal".to_string()]
    );
    assert_eq!(out.notices, vec!["watch".to_string()]);
    assert!(st.flags.contains("custom_flag"));
    assert_eq!(out.emissions.len(), 2);
    assert!(out
        .emissions
        .iter()
        .any(|e| e.kind == "context" && e.rule_id == "act1" && e.plugin_name == "pack"));
}

#[test]
fn pg6_deny_downgrade_per_event_rules() {
    let fx = CtxFixture::new("deny");
    for (ev, downgraded, has_deny) in [
        (HookEvent::PreToolUse, false, true),
        (HookEvent::UserPromptSubmit, false, true),
        (HookEvent::SessionStart, true, false),
        (HookEvent::PostToolUse, true, false),
        (HookEvent::PreCompact, true, false),
        (HookEvent::Stop, false, true),
    ] {
        let r = json!({"id":"d1","event":ev.as_str(),"when":{"type":"flag_set","flag":"go"},"then":[{"type":"deny","reason":"stop it"}]});
        let mut st = HookSessionState::default();
        st.flags.insert("go".to_string());
        let out = run_one(r, &fx.context(ev, ""), &mut st);
        assert_eq!(out.downgraded, downgraded, "downgraded for {ev:?}");
        assert_eq!(
            out.deny_reason.is_some(),
            has_deny,
            "deny_reason for {ev:?}"
        );
        assert!(out
            .emissions
            .iter()
            .any(|e| e.kind == "blocked" && e.text.contains("stop it")));
    }
}

#[test]
fn pg6_context_cap_10000_char_boundary_safe_and_merge_cap() {
    let fx = CtxFixture::new("cap");
    let chunk = "\u{0436}".repeat(6_000);
    let mut st = HookSessionState::default();
    st.flags.insert("a".to_string());
    let rules = parse_all(vec![
        json!({"event":"Stop","when":{"type":"flag_set","flag":"a"},"then":[{"type":"inject_context","text":chunk}]}),
        json!({"event":"Stop","when":{"type":"flag_set","flag":"a"},"then":[{"type":"inject_context","text":"b".repeat(6_000)}]}),
    ]);
    let out = evaluate_declarative(
        &rules,
        HookEvent::Stop,
        "pack",
        &fx.context(HookEvent::Stop, ""),
        &mut st,
        &|_| None,
    );
    let total: usize = out.context_notes.iter().map(|s| s.chars().count()).sum();
    assert_eq!(total, MAX_CONTEXT_INJECT_CHARS);
    let m = merge_hook_outcomes(vec![out.clone(), out]);
    let mtotal: usize = m.context_notes.iter().map(|s| s.chars().count()).sum();
    assert_eq!(mtotal, MAX_CONTEXT_INJECT_CHARS);
}

#[test]
fn pg6_session_source_and_precompact_trigger_matchers() {
    let fx = CtxFixture::new("matchers");
    let ss = json!({"event":"SessionStart","matcher":"resume|compact","when":{"type":"context_pct_gte","percent":0},"then":[{"type":"notify","text":"m"}]});
    let mut ctx = fx.context(HookEvent::SessionStart, "");
    ctx.context_tokens = Some(10);
    assert_eq!(
        run_one(ss.clone(), &ctx, &mut HookSessionState::default())
            .notices
            .len(),
        0
    );
    ctx.session_source = "compact";
    assert_eq!(
        run_one(ss, &ctx, &mut HookSessionState::default())
            .notices
            .len(),
        1
    );

    let pc = json!({"event":"PreCompact","matcher":"manual","when":{"type":"context_pct_gte","percent":0},"then":[{"type":"notify","text":"m"}]});
    let mut ctx_pc = fx.context(HookEvent::PreCompact, "");
    ctx_pc.context_tokens = Some(10);
    assert_eq!(
        run_one(pc, &ctx_pc, &mut HookSessionState::default())
            .notices
            .len(),
        1
    );
}

#[test]
fn pg6_session_flag_store_is_bounded() {
    let fx = CtxFixture::new("flagcap");
    let mut st = HookSessionState::default();
    for i in 0..(MAX_SESSION_FLAGS + 20) {
        st.flags.insert(format!("flag_{i}"));
    }
    let r = json!({"event":"Stop","when":{"type":"context_pct_gte","percent":0},"then":[{"type":"set_flag","flag":"one_more_flag"}]});
    let mut ctx = fx.context(HookEvent::Stop, "");
    ctx.context_tokens = Some(1);
    run_one(r, &ctx, &mut st);
    assert!(
        st.flags.len() <= MAX_SESSION_FLAGS,
        "session flag set bounded to {MAX_SESSION_FLAGS}"
    );
}

#[test]
fn test_file_contains_missing_target_file_evaluates_false_without_condition_error() {
    let fx = CtxFixture::new("fc-missing");
    let state = &mut HookSessionState::default();

    let positive = run_one(
        json!({"event":"UserPromptSubmit","when":{"type":"file_contains","path":"missing-policy.yaml","pattern":"agent_memory"},"then":[{"type":"notify","text":"hit"}]}),
        &fx.context(HookEvent::UserPromptSubmit, "hi"),
        state,
    );
    assert!(
        positive.audit.iter().all(|a| a.error.is_none()),
        "missing target file must not produce condition error: {:?}",
        positive.audit
    );
    assert_eq!(
        positive.notices.len(),
        0,
        "missing file does not contain pattern"
    );

    let negated = run_one(
        json!({"event":"UserPromptSubmit","when":{"not":{"type":"file_contains","path":"missing-policy.yaml","pattern":"agent_memory"}},"then":[{"type":"notify","text":"not-hit"}]}),
        &fx.context(HookEvent::UserPromptSubmit, "hi"),
        state,
    );
    assert!(
        negated.audit.iter().all(|a| a.error.is_none()),
        "not of missing file_contains must not error: {:?}",
        negated.audit
    );
    assert_eq!(
        negated.notices.len(),
        1,
        "not of false on missing file must be true"
    );

    std::fs::write(fx.cwd.join("policy.yaml"), "other: value")
        .unwrap_or_else(|e| panic!("write: {e}"));
    let present_no_match = run_one(
        json!({"event":"UserPromptSubmit","when":{"type":"file_contains","path":"policy.yaml","pattern":"agent_memory"},"then":[{"type":"notify","text":"hit"}]}),
        &fx.context(HookEvent::UserPromptSubmit, "hi"),
        state,
    );
    assert_eq!(present_no_match.notices.len(), 0);
}

#[test]
fn test_context_pct_gte_unknown_zero_window_returns_false() {
    let fx = CtxFixture::new("ctx-pct-zero-win");
    let mut ctx = fx.context(HookEvent::PostToolUse, "");
    ctx.context_tokens = Some(900_000);
    ctx.context_window_tokens = 0;

    let out = run_one(
        json!({"event":"PostToolUse","when":{"type":"context_pct_gte","percent":80},"then":[{"type":"notify","text":"ctx80"}]}),
        &ctx,
        &mut HookSessionState::default(),
    );

    assert!(
        out.notices.is_empty(),
        "unknown window (0) must never produce context percentage verdict, got {:?}",
        out.notices
    );

    ctx.context_window_tokens = 1_000_000;
    let out_real = run_one(
        json!({"event":"PostToolUse","when":{"type":"context_pct_gte","percent":80},"then":[{"type":"notify","text":"ctx80"}]}),
        &ctx,
        &mut HookSessionState::default(),
    );
    assert_eq!(
        out_real.notices.len(),
        1,
        "90% of 1M still fires once window known"
    );
}

#[test]
fn test_read_tool_of_skill_reference_marks_skill_ref_loaded() {
    let mut tracker = LoadedContextTracker::default();
    tracker.record_tool_outcome(
        "read",
        r#"{"file_path":"/repo/.claude/skills/bgv-rust-developer/references/rust-tooling-and-checks.md"}"#,
        "ref body",
        false,
    );

    assert!(
        tracker.refs.iter().any(|(sk, rf)| {
            sk == "bgv-rust-developer" && rf == "references/rust-tooling-and-checks.md"
        }),
        "Read of skill reference file must record ref in tracker: {:?}",
        tracker.refs
    );

    let loaded = tracker.clone();
    let fx = CtxFixture::new("read-ref-rule");
    let mut eval_ctx = fx.context(HookEvent::PreToolUse, "");
    eval_ctx.loaded = &loaded;
    eval_ctx.tool_name = "edit";
    eval_ctx.tool_input_json = r#"{"file_path":"src/lib.rs"}"#;
    let rule = json!({
        "event":"PreToolUse",
        "when":{"type":"skill_ref_loaded","skill":"bgv-rust-developer","ref":"references/rust-tooling-and-checks.md"},
        "then":[{"type":"notify","text":"ref-known"}]
    });
    let out = evaluate_declarative(
        &parse_all(vec![rule]),
        HookEvent::PreToolUse,
        "pack",
        &eval_ctx,
        &mut HookSessionState::default(),
        &|_| None,
    );
    assert_eq!(
        out.notices.len(),
        1,
        "skill_ref_loaded predicate satisfied via Read"
    );

    let mut plain = LoadedContextTracker::default();
    plain.record_tool_outcome(
        "read",
        r#"{"file_path":"/project/src/references/rust-tooling-and-checks.md"}"#,
        "x",
        false,
    );
    plain.record_tool_outcome(
        "read",
        r#"{"file_path":"/repo/skills/other-skill/references/topic.md"}"#,
        "err",
        true,
    );
    assert!(
        plain.refs.is_empty(),
        "non-skill or failed reads never mark skill refs: {:?}",
        plain.refs
    );
}
