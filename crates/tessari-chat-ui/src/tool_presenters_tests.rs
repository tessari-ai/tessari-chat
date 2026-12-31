//! Pure tests for per-family tool presenters (`R-006`).

use super::{group_status_text, present_item, PresenterBody, RowPresenter};
use crate::tool_blocks::{row_verb, target_from_args, CallStatus, ToolCallItem, ToolGroup};

const OFFERED_36: [&str; 36] = [
    "ask_user_question",
    "bash",
    "create_goal",
    "edit",
    "get_goal",
    "glob",
    "grep",
    "job_kill",
    "job_list",
    "job_output",
    "present",
    "read",
    "read_image",
    "read_skill_ref",
    "skill",
    "todo_write",
    "update_goal",
    "working_directory",
    "write",
    "web_fetch",
    "web_search",
    "str_replace_editor",
    "terminal_open",
    "terminal_send",
    "terminal_read",
    "terminal_signal",
    "terminal_close",
    "terminal_list",
    "load_workspace_dependencies",
    "subagent",
    "subagent_fork",
    "list_agents",
    "send_message",
    "interrupt_agent",
    "list_subagent_models",
    "workflow",
];

fn sample_args(name: &str) -> &'static str {
    match name {
        "bash" => r#"{"command":"cargo test","description":"Run Rust tests"}"#,
        "read" => r#"{"file_path":"src/main.rs","offset":10,"limit":5}"#,
        "write" => r#"{"file_path":"src/lib.rs","content":"pub fn x() {}\n"}"#,
        "edit" => r#"{"file_path":"src/lib.rs","old_string":"a","new_string":"b"}"#,
        "glob" => r#"{"pattern":"**/*.rs","path":"crates"}"#,
        "grep" => r#"{"pattern":"foo","path":"src","include":"*.rs"}"#,
        "skill" => r#"{"name":"bgv-rust-developer"}"#,
        "todo_write" => {
            r#"{"todos":[{"content":"Do A","status":"completed"},{"content":"Do B","status":"in_progress"},{"content":"Do C","status":"pending"}]}"#
        }
        "read_skill_ref" => r#"{"skill":"my-skill","file":"references/a.md"}"#,
        "job_output" => r#"{"job_id":"job-7"}"#,
        "job_list" => r#"{}"#,
        "job_kill" => r#"{"job_id":"job-8"}"#,
        "get_goal" => r#"{}"#,
        "create_goal" => r#"{"objective":"Build feature"}"#,
        "update_goal" => r#"{"goal_id":"g1","revision":1,"action":"pause"}"#,
        "present" => r#"{"files":[{"path":"out/report.md","description":"Report"}]}"#,
        "working_directory" => r#"{"cd":"src"}"#,
        "read_image" => r#"{"file_path":"img/logo.png"}"#,
        "web_fetch" => r#"{"url":"https://example.com/docs"}"#,
        "web_search" => r#"{"queries":["gpui layout","rust icons"]}"#,
        "ask_user_question" => {
            r#"{"questions":[{"id":"q1","question":"Pick one","options":[{"label":"A"}]},{"id":"q2","question":"Notes?"}]}"#
        }
        "str_replace_editor" => {
            r#"{"command":"str_replace","path":"/work/a.rs","old_str":"x","new_str":"y"}"#
        }
        "terminal_open" => r#"{"type":"bash","name":"dev"}"#,
        "terminal_send" => r#"{"sessionId":"pty-3","text":"ls"}"#,
        "terminal_read" => r#"{"sessionId":"pty-3","offset":0,"count":50}"#,
        "terminal_signal" => r#"{"sessionId":"pty-3","signal":"SIGINT"}"#,
        "terminal_close" => r#"{"sessionId":"pty-3"}"#,
        "terminal_list" => r#"{}"#,
        "load_workspace_dependencies" => r#"{}"#,
        "subagent" => r#"{"description":"Inspect config","prompt":"Find files"}"#,
        "subagent_fork" => r#"{"description":"Fork check","prompt":"Check code"}"#,
        "list_agents" => r#"{}"#,
        "send_message" => r#"{"agent_id":"a-1","message":"Continue"}"#,
        "interrupt_agent" => r#"{"agent_id":"a-1"}"#,
        "list_subagent_models" => r#"{}"#,
        "workflow" => r#"{"script":"return 1","meta":{"name":"my-flow","description":"desc"}}"#,
        _ => r#"{}"#,
    }
}

fn item(name: &str, args: &str, output: &str, status: CallStatus) -> ToolCallItem {
    ToolCallItem {
        key: format!("m1:0-{name}"),
        result_message_id: None,
        call_id: Some("c1".to_string()),
        name: name.to_string(),
        verb: row_verb(name),
        target: target_from_args(name, args),
        status,
        output: output.to_string(),
        size_label: None,
        arguments: args.to_string(),
    }
}

#[test]
fn all_36_offered_tools_have_clean_verbs_and_targets() {
    assert_eq!(OFFERED_36.len(), 36);
    let mut sorted = OFFERED_36.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), 36, "36 distinct tool names");

    for name in OFFERED_36 {
        let verb = row_verb(name);
        let target = target_from_args(name, sample_args(name));
        assert!(!verb.trim().is_empty(), "{name} verb empty");
        assert!(!verb.contains('_'), "{name} verb has underscore: {verb}");
        assert_ne!(verb, "Other", "{name} fell back to generic verb");
        assert!(
            !target.trim().is_empty(),
            "{name} target empty with sample args {}",
            sample_args(name)
        );
    }

    assert_eq!(row_verb("ask_user_question"), "Ask user");
    assert_eq!(row_verb("str_replace_editor"), "Editor");
    assert_eq!(row_verb("terminal_send"), "Terminal input");
    let r_target = target_from_args(
        "read",
        r#"{"file_path":"src/main.rs","offset":10,"limit":5}"#,
    );
    assert!(
        r_target.contains("src/main.rs") && r_target.contains("10") && r_target.contains("14"),
        "{r_target}"
    );
    assert!(target_from_args("terminal_send", sample_args("terminal_send")).contains("pty-3"));
    let ws = target_from_args("web_search", sample_args("web_search"));
    assert!(ws.contains("gpui layout") && ws.contains("+1 more"), "{ws}");
    let wf = target_from_args("workflow", sample_args("workflow"));
    assert!(wf.contains("my-flow"), "{wf}");
    let qa = target_from_args("ask_user_question", sample_args("ask_user_question"));
    assert!(qa.contains('2'), "{qa}");
}

#[test]
fn group_status_text_never_duplicates_failed_summary() {
    let failed_group = ToolGroup {
        anchor: tessari_chat_types::MessageId::new(),
        calls: vec![
            item(
                "write",
                sample_args("write"),
                "error: boom",
                CallStatus::Failed,
            ),
            item("write", sample_args("write"), "ok", CallStatus::Done),
        ],
        summary: "Wrote 2 files (1 failed)".to_string(),
        failed_count: 1,
        default_open: false,
    };
    let st = group_status_text(&failed_group);
    assert_eq!(
        st, "",
        "failed count must appear once via summary, got status {st}"
    );
    assert!(failed_group.summary.contains("(1 failed)"));
    assert_eq!(failed_group.summary.matches("1 failed").count(), 1);

    let pending_group = ToolGroup {
        failed_count: 0,
        summary: "Ran a command".to_string(),
        calls: vec![item("bash", sample_args("bash"), "", CallStatus::Pending)],
        ..failed_group.clone()
    };
    assert_eq!(group_status_text(&pending_group), "running...");
    let done_group = ToolGroup {
        calls: vec![item("bash", sample_args("bash"), "ok", CallStatus::Done)],
        ..pending_group.clone()
    };
    assert_eq!(group_status_text(&done_group), "done");
}

#[test]
fn bash_tail_preview_keeps_last_5_lines_and_counts_hidden() {
    let out: String = (1..=10).map(|i| format!("line{i}\n")).collect();
    let it = item("bash", sample_args("bash"), &out, CallStatus::Done);
    let p = present_item(&it, false);
    match p.body {
        PresenterBody::Text(t) => {
            assert_eq!(t.lines.len(), 5, "{t:?}");
            assert_eq!(t.hidden_lines, 5, "{t:?}");
            assert_eq!(t.lines.last().map(String::as_str), Some("line10"), "{t:?}");
            assert_eq!(t.lines.first().map(String::as_str), Some("line6"), "{t:?}");
        }
        other => panic!("expected Text body, got {other:?}"),
    }
    let pe = present_item(&it, true);
    match pe.body {
        PresenterBody::Text(t) => {
            assert_eq!(t.lines.len(), 10);
            assert_eq!(t.hidden_lines, 0);
        }
        other => panic!("expected expanded Text body, got {other:?}"),
    }
}

#[test]
fn search_expanded_caps_at_15_with_hidden_count() {
    let out: String = (0..22)
        .map(|i| format!("src/file{i}.rs: match line\n"))
        .collect();
    let it = item("grep", sample_args("grep"), &out, CallStatus::Done);
    match present_item(&it, true).body {
        PresenterBody::Text(t) => {
            assert_eq!(t.lines.len(), 15);
            assert_eq!(t.hidden_lines, 7);
            assert_eq!(t.lines.len() + t.hidden_lines, 22);
        }
        other => panic!("expected Text body, got {other:?}"),
    }
    match present_item(&it, false).body {
        PresenterBody::Text(t) => {
            assert_eq!(t.lines.len(), 5);
            assert_eq!(t.hidden_lines, 17);
        }
        other => panic!("expected collapsed Text body, got {other:?}"),
    }
}

#[test]
fn todo_write_builds_checklist_model_without_raw_json_summary() {
    let it = item(
        "todo_write",
        sample_args("todo_write"),
        "Updated 3 todos",
        CallStatus::Done,
    );
    let p: RowPresenter = present_item(&it, false);
    assert!(
        !p.summary.contains('{'),
        "summary leaked JSON: {}",
        p.summary
    );
    assert!(p.summary.contains("1/3"), "summary: {}", p.summary);
    match p.body {
        PresenterBody::Checklist(c) => {
            assert_eq!(c.done, 1);
            assert_eq!(c.total, 3);
            assert_eq!(c.rows.len(), 3);
            assert_eq!(c.hidden_items, 0);
            assert_eq!(c.rows[0].marker, "[x]");
            assert_eq!(c.rows[0].status_label, "completed");
            assert_eq!(c.rows[1].marker, "[>]");
            assert_eq!(c.rows[1].status_label, "in_progress");
            assert_eq!(c.rows[2].marker, "[ ]");
            assert_eq!(c.rows[2].text, "Do C");
        }
        other => panic!("expected Checklist body, got {other:?}"),
    }

    let big_todos: Vec<String> = (0..60)
        .map(|i| format!(r#"{{"content":"Task {i}","status":"pending"}}"#))
        .collect();
    let big_args = format!(r#"{{"todos":[{}]}}"#, big_todos.join(","));
    let big_it = item("todo_write", &big_args, "ok", CallStatus::Done);
    match present_item(&big_it, false).body {
        PresenterBody::Checklist(c) => {
            assert_eq!(c.rows.len(), 8);
            assert_eq!(c.hidden_items, 52);
            assert_eq!(c.rows.len() + c.hidden_items, c.total);
        }
        other => panic!("expected Checklist body, got {other:?}"),
    }
    match present_item(&big_it, true).body {
        PresenterBody::Checklist(c) => {
            assert_eq!(c.rows.len(), 50);
            assert_eq!(c.hidden_items, 10);
        }
        other => panic!("expected expanded Checklist body, got {other:?}"),
    }

    let malformed = item("todo_write", "not json", "plain message", CallStatus::Done);
    let mp = present_item(&malformed, false);
    assert!(matches!(mp.body, PresenterBody::Text(_)));
}

#[test]
fn ask_user_question_parses_qa_pairs_and_dismissed_summary() {
    let args = sample_args("ask_user_question");
    let out = r#"{"answers":[{"id":"q1","selected":["A"]},{"id":"q2","selected":[],"custom":"see docs"}]}"#;
    let it = item("ask_user_question", args, out, CallStatus::Done);
    let p = present_item(&it, true);
    assert!(
        !p.summary.contains('{'),
        "summary leaked raw JSON: {}",
        p.summary
    );
    match p.body {
        PresenterBody::Questions(q) => {
            assert_eq!(q.pairs.len(), 2);
            assert_eq!(q.pairs[0].question, "Pick one");
            assert!(q.pairs[0].answer.contains('A'));
            assert!(q.pairs[1].answer.contains("see docs"), "{:?}", q.pairs[1]);
        }
        other => panic!("expected Questions body, got {other:?}"),
    }

    let dismissed_out = r#"{"answers":[{"id":"q1","selected":[]},{"id":"q2","selected":[]}]}"#;
    let dp = present_item(
        &item("ask_user_question", args, dismissed_out, CallStatus::Done),
        false,
    );
    assert!(
        dp.summary.to_lowercase().contains("dismissed"),
        "summary: {}",
        dp.summary
    );
}

#[test]
fn web_search_parses_sources_markdown_bullets_into_typed_sources() {
    let mut out = String::from("Notice about untrusted data\n\nSome summary text\n\nSources:\n");
    for i in 0..14 {
        if i == 0 {
            out.push_str("- [Rust site](https://www.rust-lang.org/tools) \u{2014} snippet text\n");
        } else {
            out.push_str(&format!("- [Source {i}](https://example{i}.org/page)\n"));
        }
    }
    let it = item(
        "web_search",
        sample_args("web_search"),
        &out,
        CallStatus::Done,
    );
    match present_item(&it, true).body {
        PresenterBody::Sources {
            items,
            hidden_items,
        } => {
            assert_eq!(items.len(), 10);
            assert_eq!(hidden_items, 4);
            assert_eq!(items[0].title, "Rust site");
            assert_eq!(items[0].url, "https://www.rust-lang.org/tools");
            assert_eq!(items[0].host, "www.rust-lang.org");
        }
        other => panic!("expected Sources body, got {other:?}"),
    }
    let empty_it = item(
        "web_search",
        sample_args("web_search"),
        "Notice\n\nNo results found.",
        CallStatus::Done,
    );
    assert!(matches!(
        present_item(&empty_it, false).body,
        PresenterBody::Text(_)
    ));
}

#[test]
fn web_fetch_splits_header_and_bounded_body() {
    let body: String = (0..30).map(|i| format!("p{i}\n")).collect();
    let out = format!("Fetched https://example.com/a (HTTP 200)\n\n{body}");
    let it = item(
        "web_fetch",
        sample_args("web_fetch"),
        &out,
        CallStatus::Done,
    );
    let p = present_item(&it, false);
    assert_eq!(p.summary, "Fetched https://example.com/a (HTTP 200)");
    match p.body {
        PresenterBody::Text(t) => {
            assert_eq!(t.lines.len(), 10);
            assert_eq!(t.hidden_lines, 20);
        }
        other => panic!("expected Text body, got {other:?}"),
    }
}

#[test]
fn skill_summary_is_summary_only_without_body_preview() {
    // Updated for explicit C06 / CB-06 user contract (replaces old <skill_content> preview shown in screenshot S4).
    let out = "<skill_content name=\"bgv-rust-developer\">\nbody line\n<skill_resources>\nrefs\n</skill_resources>\n</skill_content>\n";
    let it = item("skill", sample_args("skill"), out, CallStatus::Done);
    for expanded in [false, true] {
        let p = present_item(&it, expanded);
        assert_eq!(
            p.body,
            PresenterBody::None,
            "C06 skill body must be None (expanded={expanded})"
        );
        assert!(
            p.summary.contains("bgv-rust-developer"),
            "summary names skill: {}",
            p.summary
        );
        assert!(
            p.summary.contains("done"),
            "summary keeps done status: {}",
            p.summary
        );
    }
}

#[test]
fn terminal_expanded_tail_caps_200_lines() {
    let out: String = (0..250).map(|i| format!("l{i}\n")).collect();
    let it = item(
        "terminal_read",
        sample_args("terminal_read"),
        &out,
        CallStatus::Done,
    );
    match present_item(&it, true).body {
        PresenterBody::Text(t) => {
            assert_eq!(t.lines.len(), 200);
            assert_eq!(t.hidden_lines, 50);
            assert_eq!(t.lines.first().map(String::as_str), Some("l50"));
        }
        other => panic!("expected Text body, got {other:?}"),
    }
    match present_item(&it, false).body {
        PresenterBody::Text(t) => {
            assert_eq!(t.lines.len(), 3);
            assert_eq!(t.hidden_lines, 247);
        }
        other => panic!("expected collapsed Text body, got {other:?}"),
    }
}

#[test]
fn present_builds_deliverables_from_arguments() {
    let args = r#"{"files":[{"path":"out/a.md","description":"Doc A"},{"path":"src/b.rs"}]}"#;
    let it = item("present", args, "Presented 2 files", CallStatus::Done);
    match present_item(&it, true).body {
        PresenterBody::Deliverables {
            items,
            hidden_items,
        } => {
            assert_eq!(items.len(), 2);
            assert_eq!(hidden_items, 0);
            assert_eq!(items[0].name, "a.md");
            assert_eq!(items[0].path, "out/a.md");
            assert_eq!(items[0].description, "Doc A");
            assert_eq!(items[1].name, "b.rs");
        }
        other => panic!("expected Deliverables body, got {other:?}"),
    }
}

#[test]
fn failed_row_produces_bounded_error_preview_without_expansion() {
    let long = "x".repeat(300);
    let out = format!("error: row 2 has 3 cells\n{long}\nextra context");
    let it = item("draw_table", "{}", &out, CallStatus::Failed);
    let p = present_item(&it, false);
    let ep = p
        .error_preview
        .expect("failed rows carry visible error preview");
    assert_eq!(
        ep.lines().count(),
        2,
        "error preview capped at 2 lines: {ep}"
    );
    assert!(
        ep.chars().count() <= 325,
        "each line capped to 160 chars: len {}",
        ep.chars().count()
    );

    let ok_it = item("bash", sample_args("bash"), "fine output", CallStatus::Done);
    assert!(present_item(&ok_it, false).error_preview.is_none());
}

#[test]
fn legacy_tool_names_get_clean_verbs_and_targets() {
    assert_eq!(row_verb("list_files"), "Glob");
    assert_eq!(row_verb("read_file"), "Read");
    assert_eq!(row_verb("run_command"), "Bash");
    assert!(!target_from_args("get_working_dir", "{}").trim().is_empty());
    assert_eq!(
        target_from_args("read_file", r#"{"file_path":"a.txt"}"#),
        "a.txt"
    );
}
