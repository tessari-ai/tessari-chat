//! Regression tests for declarative context-budget hook rules and `context_tokens` input.

use std::collections::BTreeMap;

use tessari_chat_infrastructure::plugins::hooks::{
    evaluate_declarative, parse_rules_json, CompiledRule, HookAction, HookEvalContext, HookEvent,
    HookOutcome, HookSessionState,
};

use crate::store::compaction_persist::hook_budget::HookContextBudget;

const RULES_JSON: &str = include_str!("test_fixtures/bgv_tessari_hooks.json");

fn post_tool_context_rules() -> Vec<CompiledRule> {
    let (rules, warnings) = parse_rules_json(RULES_JSON);
    assert!(warnings.is_empty(), "rules parse cleanly: {warnings:?}");
    rules
        .into_iter()
        .filter(|r| r.event == HookEvent::PostToolUse)
        .filter(|r| r.id.starts_with("bgv-context-budget-"))
        .collect()
}

fn fire_post_tool(
    rules: &[CompiledRule],
    context_tokens: u64,
    window: u64,
    state: &mut HookSessionState,
    cwd: &std::path::Path,
) -> HookOutcome {
    let input_json = r#"{"file_path":"x.rs"}"#.to_string();
    let loaded = tessari_chat_infrastructure::plugins::hooks::LoadedContextTracker::default();
    let ctx = HookEvalContext {
        event: HookEvent::PostToolUse,
        session_source: "",
        trigger: "",
        prompt: "",
        tool_name: "edit",
        tool_input_json: &input_json,
        tool_output: "ok",
        context_text: "",
        last_assistant_message: "",
        cwd,
        plugin_root: cwd,
        mode: "auto",
        context_tokens: Some(context_tokens),
        context_window_tokens: window,
        loaded: &loaded,
    };
    let env: BTreeMap<String, String> = BTreeMap::new();
    evaluate_declarative(
        rules,
        HookEvent::PostToolUse,
        "bgv-ai-agent-framework",
        &ctx,
        state,
        &|k| env.get(k).cloned(),
    )
}

#[test]
fn bgv_post_tool_context_rules_exist_and_never_deny() {
    let rules = post_tool_context_rules();
    assert!(
        rules.len() >= 3,
        "expected context reset + 80% + 90% PostToolUse rules, got {rules:?}"
    );
    for r in &rules {
        assert!(
            !r.then.iter().any(|a| matches!(a, HookAction::Deny { .. })),
            "context budget rule {} must inform, not deny",
            r.id
        );
    }
}

#[test]
fn bgv_context_rules_fire_once_per_band_and_rearm_below_80() {
    let rules = post_tool_context_rules();
    let cwd = std::env::temp_dir();
    let window = 1_000_000u64;
    let mut st = HookSessionState::default();

    assert!(
        fire_post_tool(&rules, 700_000, window, &mut st, &cwd)
            .context_notes
            .is_empty(),
        "70% is below 80% band"
    );

    let at_82 = fire_post_tool(&rules, 820_000, window, &mut st, &cwd);
    assert!(at_82.deny_reason.is_none(), "context hook never blocks");
    let text82 = at_82.context_notes.join("\n");
    assert!(
        text82.contains("80") && text82.to_lowercase().contains("checkpoint"),
        "82% delivers 80% checkpoint instruction, got: {text82}"
    );
    assert!(
        text82.to_lowercase().contains("wait") && text82.contains("/compact"),
        "80% text tells agent not to compact itself and to wait for user commands: {text82}"
    );

    assert!(
        fire_post_tool(&rules, 840_000, window, &mut st, &cwd)
            .context_notes
            .is_empty(),
        "still inside 80% band with flag set -> no repeat spam"
    );

    let at_91 = fire_post_tool(&rules, 910_000, window, &mut st, &cwd);
    let text91 = at_91.context_notes.join("\n");
    assert!(
        text91.contains("90") && text91.to_lowercase().contains("immediately"),
        "91% escalates to 90% immediate band, got: {text91}"
    );
    assert!(
        fire_post_tool(&rules, 930_000, window, &mut st, &cwd)
            .context_notes
            .is_empty(),
        "repeated 90% band tick must not spam"
    );

    assert!(
        fire_post_tool(&rules, 400_000, window, &mut st, &cwd)
            .context_notes
            .is_empty(),
        "below 80% silently re-arms flags without context text"
    );
    assert!(
        !st.flags.contains("context_80") && !st.flags.contains("context_90"),
        "flags cleared after drop below 80%"
    );

    assert!(
        !fire_post_tool(&rules, 815_000, window, &mut st, &cwd)
            .context_notes
            .is_empty(),
        "re-enters 80% after compaction/re-arm -> fires again"
    );
}

#[test]
fn hook_budget_survives_zero_prompt_reports_and_resets_on_compaction() {
    let mut budget = HookContextBudget::default();
    budget.record_model_round(850_000, "short reply", "", "");
    assert!(
        (850_000..850_100).contains(&budget.current_tokens()),
        "prompt anchor plus small round output: {}",
        budget.current_tokens()
    );

    let big_output = "x".repeat(200_000);
    budget.record_tool_result(&big_output);
    let after_tool = budget.current_tokens();
    assert!(
        after_tool > 880_000,
        "tool result growth reflected in budget: {after_tool}"
    );

    // Provider returns prompt_tokens = 0 on the next model round: budget must NOT collapse to 0.
    budget.record_model_round(0, "another round", "thinking", "{}");
    assert!(
        budget.current_tokens() >= after_tool,
        "zero-usage provider round must not zero out context seen by hooks: {}",
        budget.current_tokens()
    );

    budget.reset_after_compaction(300_000);
    assert_eq!(
        budget.current_tokens(),
        300_000,
        "compaction resets budget to post-compaction estimate"
    );
}

#[test]
fn hook_budget_seeds_once_from_history_when_provider_never_reports_usage() {
    let mut budget = HookContextBudget::default();
    budget.ensure_seeded(|| 700_000);
    assert_eq!(budget.current_tokens(), 700_000);

    budget.record_model_round(0, "reply", "", "{}");
    budget.record_tool_result(&"y".repeat(80_000));
    let tracked = budget.current_tokens();
    assert!(
        tracked > 700_000,
        "zero-only provider still tracks history baseline + growth: {tracked}"
    );

    // Subsequent lazy seed on later rounds must not overwrite live tracking.
    budget.ensure_seeded(|| 1_000);
    assert_eq!(budget.current_tokens(), tracked);
}

#[test]
fn hook_budget_tool_growth_is_calibrated_and_reset_by_real_prompt() {
    let mut b = HookContextBudget::default();
    // 8000 ASCII chars -> est 2000 -> calibrated x5/4 = 2500 tokens.
    b.record_tool_result(&"a".repeat(8000));
    let grew = b.current_tokens();
    assert!(
        (2450..=2550).contains(&grew),
        "calibrated tool growth ~2500, got {grew}"
    );
    // A real provider prompt re-anchors and discards estimated growth.
    b.record_model_round(400_000, "ok", "", "");
    assert!((400_000..400_050).contains(&b.current_tokens()));
}

#[test]
fn stream_round_usage_accum_takes_last_nonzero_not_sum() {
    let (mut p, mut c) = (0u64, 0u64);
    crate::store::stream_2::accumulate_round_usage(&mut p, &mut c, 373, 93);
    crate::store::stream_2::accumulate_round_usage(&mut p, &mut c, 373, 93);
    assert_eq!(
        (p, c),
        (373, 93),
        "duplicate usage frames never double-count"
    );
    crate::store::stream_2::accumulate_round_usage(&mut p, &mut c, 0, 0);
    assert_eq!((p, c), (373, 93), "zero usage never erases real usage");
    crate::store::stream_2::accumulate_round_usage(&mut p, &mut c, 500, 100);
    assert_eq!((p, c), (500, 100));
}

#[test]
fn compaction_resets_all_context_band_flags_for_chat() {
    let handle = crate::hook_runtime::HookRuntimeHandle::default();
    let chat = tessari_chat_types::ChatId::new();
    let mut st = HookSessionState::default();
    for f in [
        "context_75",
        "context_80",
        "context_85",
        "context_90",
        "other_keep",
    ] {
        st.flags.insert(f.to_string());
    }
    if let Ok(mut map) = handle.inner.flags.lock() {
        map.insert(chat, st);
    }
    handle.reset_context_band_flags(chat);
    let left = handle
        .inner
        .flags
        .lock()
        .ok()
        .and_then(|m| m.get(&chat).cloned());
    let left = left.unwrap_or_default();
    assert!(left.flags.contains("other_keep"));
    assert!(!left.flags.iter().any(|f| f.starts_with("context_")));
}
