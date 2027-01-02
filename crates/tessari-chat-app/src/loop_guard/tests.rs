use super::*;
use tessari_chat_infrastructure::tools::is_read_only;

#[test]
fn test_repeat_chain_resets_on_different_call_and_canonicalizes_key_order() {
    let mut guard = LoopGuard::new();
    assert!(guard
        .observe_call("list_files", r#"{"b":2,"a":1}"#)
        .is_none());
    assert!(guard
        .observe_call("list_files", r#"{ "a": 1, "b": 2 }"#)
        .is_none());

    // A different call in between resets the consecutive chain.
    assert!(guard.observe_call("get_working_dir", "{}").is_none());
    assert!(guard
        .observe_call("list_files", r#"{"a":1,"b":2}"#)
        .is_none());
    assert!(guard.observe_call("list_files", "{}").is_none());

    // Three permutations of the same object keys are ONE chain: 3rd triggers gentle.
    let mut canonical_guard = LoopGuard::new();
    assert!(canonical_guard
        .observe_call("list_files", r#"{"b":2,"a":1}"#)
        .is_none());
    assert!(canonical_guard
        .observe_call("list_files", r#"{ "a": 1, "b": 2 }"#)
        .is_none());
    assert!(canonical_guard
        .observe_call("list_files", r#"{"a":1,"b":2}"#)
        .is_some());
}

#[test]
fn test_third_consecutive_repeat_gives_gentle_reminder_fifth_detailed_no_stop() {
    let mut guard = LoopGuard::new();
    let mut reminders = Vec::new();
    for round in 1..=8 {
        if let Some(text) = guard.observe_call("list_files", "{}") {
            reminders.push((round, text));
        }
    }
    let rounds: Vec<u32> = reminders.iter().map(|(r, _)| *r).collect();
    assert_eq!(
        rounds,
        vec![3, 5, 8],
        "DSH default thresholds [3, 5, 8]: {reminders:?}"
    );
    assert!(reminders[0]
        .1
        .contains("repeating the exact same tool call"));
    assert!(reminders[1].1.contains("consecutive_calls: 5"));
    assert!(reminders[1].1.contains("list_files"));
}

#[test]
fn test_different_arg_calls_in_5s_never_stop() {
    let mut guard = LoopGuard::new();
    for i in 0..40u64 {
        let args = format!(r#"{{"file_path":"file_{i}.txt"}}"#);
        guard.observe_call_at("read", &args, i * 100);
        assert_eq!(
            guard.end_step(),
            None,
            "different file_path calls must never hit a round/progress stop (i={i})"
        );
    }
}

#[test]
fn test_identical_canonical_calls_16_in_60s_stop_as_tight_repeat() {
    let mut guard = LoopGuard::new();
    for i in 0..15u64 {
        let args = if i.is_multiple_of(2) {
            r#"{"pattern":"*.same","path":"."}"#
        } else {
            r#"{ "path": ".", "pattern": "*.same" }"#
        };
        guard.observe_call_at("glob", args, i * 500);
        assert_eq!(
            guard.end_step(),
            None,
            "15 identical calls inside 60 s are still below threshold {i}"
        );
    }
    guard.observe_call_at("glob", r#"{"path":".","pattern":"*.same"}"#, 8_000);
    assert_eq!(
        guard.end_step(),
        Some(LoopStop::TightRepeatLoop),
        "16th canonical-identical call within 60 s triggers TightRepeatLoop"
    );
    let note = LoopStop::TightRepeatLoop.note();
    assert!(
        note.contains("16") && note.contains("60 s"),
        "note names count and window: {note}"
    );
}

#[test]
fn test_identical_calls_spaced_over_160s_never_stop() {
    let mut guard = LoopGuard::new();
    for i in 0..16u64 {
        let elapsed_ms = i * 10_000;
        guard.observe_call_at("glob", r#"{"pattern":"*.same"}"#, elapsed_ms);
        assert_eq!(
            guard.end_step(),
            None,
            "identical calls spaced 10 s apart (t={elapsed_ms} ms) are not a 60 s tight loop"
        );
    }
}

#[test]
fn test_interleaved_below_threshold_never_stops_but_tight_cluster_does() {
    let mut guard = LoopGuard::new();
    for i in 0..60u64 {
        let name = match i % 4 {
            0 => ("glob", r#"{"pattern":"A"}"#),
            1 => ("glob", r#"{"pattern":"B"}"#),
            2 => ("glob", r#"{"pattern":"A2"}"#),
            _ => ("read", r#"{"file_path":"C"}"#),
        };
        guard.observe_call_at(name.0, name.1, i * 50);
        assert_eq!(
            guard.end_step(),
            None,
            "interleaved keys stay below threshold"
        );
    }

    let mut tight = LoopGuard::new();
    for i in 0..48u64 {
        let key = i % 12;
        tight.observe_call_at("read", &format!(r#"{{"file_path":"f_{key}.rs"}}"#), i * 50);
        assert_eq!(
            tight.end_step(),
            None,
            "12 interleaved keys of count 4 never reach 16"
        );
    }
    for i in 0..15u64 {
        tight.observe_call_at("glob", r#"{"pattern":"hot"}"#, 3_000 + i * 10);
        assert_eq!(tight.end_step(), None, "15 hot calls still below threshold");
    }
    tight.observe_call_at("glob", r#"{"pattern":"hot"}"#, 3_160);
    assert_eq!(tight.end_step(), Some(LoopStop::TightRepeatLoop));
}

#[test]
fn test_recovery_cutoffs_and_unread_nudge_without_small_caps() {
    let mut guard = LoopGuard::new();
    for i in 0..12u64 {
        let decision = guard.request_recovery_at(false, i * 1_000);
        assert!(
            matches!(decision, RecoveryDecision::Nudge(ref text) if text.contains("cut off")),
            "length cutoff {i} must return CUTOFF_NUDGE, got {decision:?}"
        );
    }

    let mut unread_guard = LoopGuard::new();
    for i in 0..15u64 {
        let decision = unread_guard.request_recovery_at(true, i * 1_000);
        assert!(
            matches!(decision, RecoveryDecision::Nudge(ref text) if text.contains("could not be read")),
            "unread fix {i} below 16 in 60 s must Nudge, got {decision:?}"
        );
        assert_eq!(unread_guard.end_step(), None);
    }
    assert_eq!(
        unread_guard.request_recovery_at(true, 15_500),
        RecoveryDecision::Stop(LoopStop::TightRepeatLoop),
        "16th identical recovery inside 60 s stops as TightRepeatLoop"
    );
}

#[test]
fn test_varied_queries_with_same_result_shape_never_stop() {
    let mut guard = LoopGuard::new();
    for i in 0..30u64 {
        let args = format!(r#"{{"pattern":"query_{i}"}}"#);
        guard.observe_call_at("grep", &args, i * 200);
        assert_eq!(
            guard.end_step(),
            None,
            "30 varied requests never stop from identical result text or progress counters"
        );
    }
}

#[test]
fn test_tool_error_result_detects_nonzero_exit_and_error_prefix() {
    assert!(!is_tool_error_result("run_command", "fine\n[exit 0]"));
    assert!(is_tool_error_result("run_command", "bad\n[exit 1]"));
    assert!(is_tool_error_result("run_command", "killed\n[exit signal]"));
    assert!(!is_tool_error_result(
        "run_command",
        "mentions [exit 1] mid line"
    ));
    assert!(is_tool_error_result("read_file", "error: no such file"));
    assert!(!is_tool_error_result("list_files", "a.txt\nb.txt"));
}

#[test]
fn test_offered_tools_match_composer_mode() {
    assert!(offered_tools_for_mode(ComposerMode::ChatOnly).is_empty());

    let read_only = offered_tools_for_mode(ComposerMode::ReadOnly);
    assert!(!read_only.is_empty());
    assert!(read_only.iter().all(|t| is_read_only(&t.name)));
    assert!(!read_only.iter().any(|t| t.name == "write"
        || t.name == "edit"
        || t.name == "bash"
        || t.name == "job_kill"));
    assert!(read_only.iter().any(|t| t.name == "job_output"));
    assert!(read_only.iter().any(|t| t.name == "job_list"));
    // draw_table and ReportFindings are read-only offered schemas on top of 22 Strata read-only dsh.
    assert_eq!(
        read_only.len(),
        24,
        "22 Strata read-only + draw_table + ReportFindings = 24"
    );
    assert!(read_only.iter().any(|t| t.name == "draw_table"));

    for mode in [ComposerMode::Auto, ComposerMode::AskFirst] {
        let tools = offered_tools_for_mode(mode);
        assert_eq!(
            tools.len(),
            42,
            "offered tools = 35 dsh + read_skill_ref + draw_table + NotebookEdit + ReportFindings + 3 UI panel tools"
        );
        assert!(tools.iter().any(|t| t.name == "draw_table"));
    }
}

#[test]
fn test_agent_system_prompt_carries_os_working_dir_and_completion_rule() {
    let chat_only = agent_system_prompt_for(ComposerMode::ChatOnly, Some("/tmp/x"))
        .expect("built-in prompt always present, even in ChatOnly");
    assert!(!chat_only.trim().is_empty());
    let prompt = agent_system_prompt_for(ComposerMode::Auto, Some("/tmp/work-x")).expect("prompt");
    assert!(prompt.contains("/tmp/work-x"));
    assert!(prompt.contains("Never end a turn right after a tool result"));
    assert!(prompt.contains("todo_write"));
    #[cfg(target_os = "macos")]
    assert!(prompt.contains("macOS"));
    assert!(!prompt.starts_with("[system]"));
}

#[test]
fn test_builtin_prompt_for_every_mode_uses_dsh_names_and_sections() {
    for mode in [
        ComposerMode::ChatOnly,
        ComposerMode::ReadOnly,
        ComposerMode::AskFirst,
        ComposerMode::Auto,
    ] {
        let text = agent_system_prompt_for(mode, Some("/tmp/wd-x")).expect("always non-empty");
        assert!(text.contains("/tmp/wd-x"));
        for old in [
            "list_files",
            "find_files",
            "search_in_files",
            "run_command",
            "list_skills",
        ] {
            assert!(
                !text.contains(old),
                "old tool name {old} leaked in prompt: {text}"
            );
        }
        if mode != ComposerMode::ChatOnly {
            for needle in [
                "Use the read tool — not shell commands like cat, sed, head, or tail",
                "Use the glob tool — not shell find",
                "Use the grep tool — not shell grep or rg",
                "Check the [exit code: N] marker on every bash result",
                "Read a file before editing it",
                "`skill`",
                "read_skill_ref",
            ] {
                assert!(
                    text.contains(needle),
                    "missing dsh guidance {needle} in {mode:?}"
                );
            }
        }
    }
}

#[test]
fn test_bash_exit_code_marker_detected_as_tool_error() {
    assert!(is_tool_error_result("bash", "out\n[exit code: 2]"));
    assert!(
        is_tool_error_result("bash", "[timed out after 120000ms]")
            || is_tool_error_result("bash", "bad\n[exit code: 1]")
    );
    assert!(!is_tool_error_result("bash", "ok output"));
}

#[test]
fn test_no_such_tool_correction_lists_tools_and_suggests_close_match() {
    let declared = vec![
        "read_file".to_string(),
        "write_file".to_string(),
        "list_files".to_string(),
    ];
    let text = no_such_tool_correction("read_fiel", &declared);
    assert!(text.contains("Tool error: no such tool: read_fiel. Nothing was run."));
    assert!(text.contains("read_file, write_file, list_files"));
    assert!(text.contains("Did you mean read_file?"), "{text}");

    let far = no_such_tool_correction("zzzzzzzzz", &declared);
    assert!(!far.contains("Did you mean"), "{far}");
}

#[test]
fn clean_assistant_text_removes_closed_and_unclosed_tool_call_markup() {
    let mixed = "Let me check. <tool_call><function=read_limit><parameter=limit>200</parameter></function></tool_call> Done.";
    let cleaned = clean_assistant_text(mixed);
    assert!(
        cleaned.contains("Let me check.") && cleaned.contains("Done."),
        "{cleaned}"
    );
    assert!(
        !cleaned.contains("<tool_call>") && !cleaned.contains("read_limit"),
        "{cleaned}"
    );
    let unclosed = clean_assistant_text("Intro\n<tool_call><function=read>\nraw json");
    assert_eq!(unclosed, "Intro\n");
}

#[test]
fn builtin_prompt_is_compact_and_explicit_about_task_and_folder() {
    let p = agent_system_prompt_for(ComposerMode::Auto, Some("/tmp/work-y")).expect("prompt");
    assert!(p.contains("Working folder: /tmp/work-y"), "{p}");
    assert!(p.contains("never a system prompt"), "{p}");
    assert!(p.contains("description") && p.contains("command"), "{p}");
    // Budget 4250: 13 verbatim dsh prompt sections added across B3-B6 plus smaller-module guidance.
    assert!(
        p.len() < 4250,
        "built-in prompt should stay bounded with exact dsh sections, got {} chars",
        p.len()
    );
}

#[test]
fn clean_assistant_text_preserves_preamble_spacing_verbatim() {
    assert_eq!(clean_assistant_text("Let me check. "), "Let me check. ");
    let c = clean_assistant_text("Before <tool_call><function=read></function></tool_call> after");
    assert_eq!(c, "Before  after");
}

#[test]
fn builtin_prompt_encourages_smaller_modules_for_large_writes_within_budget() {
    let p = agent_system_prompt_for(ComposerMode::Auto, Some("/tmp/work-y")).expect("prompt");
    assert!(
        p.contains("smaller modules"),
        "prompt must guide local models to write large code as smaller modules (prompt len={}): {p}",
        p.len()
    );
    assert!(
        p.len() < 4250,
        "prompt exceeds 4100 byte budget: {}",
        p.len()
    );
}

#[test]
fn notebook_and_findings_prompt_guidance_present_outside_chat_only() {
    for mode in [
        ComposerMode::ReadOnly,
        ComposerMode::AskFirst,
        ComposerMode::Auto,
    ] {
        let p = agent_system_prompt_for(mode, Some("/tmp/work-y")).unwrap_or_default();
        assert!(
            p.contains("NotebookEdit"),
            "{mode:?} prompt mentions NotebookEdit"
        );
        assert!(
            p.contains("ReportFindings"),
            "{mode:?} prompt mentions ReportFindings"
        );
    }
    let c =
        agent_system_prompt_for(ComposerMode::ChatOnly, Some("/tmp/work-y")).unwrap_or_default();
    assert!(
        !c.contains("NotebookEdit") && !c.contains("ReportFindings"),
        "Chat only prompt omits external tool guidance"
    );
}

#[test]
fn draw_table_prompt_guidance_present_in_non_chat_only_modes_only() {
    for mode in [
        ComposerMode::Auto,
        ComposerMode::AskFirst,
        ComposerMode::ReadOnly,
    ] {
        let prompt = agent_system_prompt_for(mode, Some("/tmp/work")).expect("prompt");
        assert!(
            prompt.contains("draw_table"),
            "{mode:?} prompt missing draw_table guidance"
        );
    }
    let chat_only =
        agent_system_prompt_for(ComposerMode::ChatOnly, Some("/tmp/work")).expect("prompt");
    assert!(
        !chat_only.contains("draw_table"),
        "Chat only prompt must not guide draw_table"
    );
}

#[test]
fn ui_panel_focus_keywords_summon_by_name_and_intent() {
    let cases = [
        (
            "sidebar_control",
            "widen or narrow the left sidebar",
            "left sidebar",
        ),
        (
            "open_file_in_panel",
            "show this file in the right panel",
            "in the right panel",
        ),
        (
            "browser_control",
            "control the embedded browser panel",
            "embedded browser",
        ),
    ];
    for (name, natural_prompt, phrase_kw) in cases {
        let kws = super::focus_keywords::focus_keywords(name);
        assert!(
            kws.contains(&name),
            "focus_keywords({name}) must include exact tool name {name}"
        );
        assert!(
            kws.contains(&phrase_kw) && natural_prompt.contains(phrase_kw),
            "focus_keywords({name}) must include intent phrase '{phrase_kw}' present in prompt"
        );
        let by_name = focus_tools_for_turn(ComposerMode::Auto, name);
        assert!(
            by_name.iter().any(|s| s.name == name),
            "focus_tools_for_turn must summon {name} by explicit name"
        );
        let by_intent = focus_tools_for_turn(ComposerMode::Auto, natural_prompt);
        assert!(
            by_intent.iter().any(|s| s.name == name),
            "focus_tools_for_turn must summon {name} by natural intent prompt '{natural_prompt}'"
        );
    }
    let read_kws = super::focus_keywords::focus_keywords("read");
    assert!(
        !read_kws.contains(&"in the right panel"),
        "read keywords must not absorb right-panel phrase"
    );
    let web_kws = super::focus_keywords::focus_keywords("web_fetch");
    assert!(
        !web_kws.contains(&"embedded browser"),
        "web_fetch keywords must not absorb embedded browser phrase"
    );
}
