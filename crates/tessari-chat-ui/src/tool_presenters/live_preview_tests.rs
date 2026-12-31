//! Pure presenter tests for W4: C06 skill summary only, C07 bash command preview, C13 Write tail.

use super::live_preview::{
    bash_command_line, expanded_text_body, extract_partial_json_string, is_skill_summary_tool,
    truncate_command_head,
};
use super::{present_item, PresenterBody, TextPreviewModel};
use crate::tool_blocks::{target_from_args, CallStatus, ToolCallItem};

fn item(name: &str, args: &str, output: &str, status: CallStatus) -> ToolCallItem {
    ToolCallItem {
        key: format!("test-{name}"),
        result_message_id: None,
        call_id: Some("call-1".to_string()),
        verb: crate::tool_blocks::row_verb(name),
        target: target_from_args(name, args),
        name: name.to_string(),
        status,
        output: output.to_string(),
        size_label: None,
        arguments: args.to_string(),
    }
}

fn text_lines(body: &PresenterBody) -> &TextPreviewModel {
    match body {
        PresenterBody::Text(t) => t,
        other => panic!("expected PresenterBody::Text, got {other:?}"),
    }
}

#[test]
fn skill_tool_block_summary_only_presenter_all_states() {
    assert!(is_skill_summary_tool("skill"));
    assert!(is_skill_summary_tool("read_skill_ref"));
    assert!(!is_skill_summary_tool("read"));
    assert!(!is_skill_summary_tool("bash"));

    let raw_out = "<skill_content name=\"bgv-rust-developer\">\nline body\n<skill_resources>\nBase directory: /x\n</skill_resources>\n</skill_content>\n";
    for (name, args, label) in [
        (
            "skill",
            r#"{"name":"bgv-rust-developer"}"#,
            "bgv-rust-developer",
        ),
        (
            "read_skill_ref",
            r#"{"skill":"bgv-rust-developer","file":"references/concurrency-primitives.md"}"#,
            "concurrency-primitives",
        ),
    ] {
        for status in [CallStatus::Done, CallStatus::Pending, CallStatus::Failed] {
            let it = item(name, args, raw_out, status);
            for expanded in [false, true] {
                let p = present_item(&it, expanded);
                assert_eq!(
                    p.body,
                    PresenterBody::None,
                    "{name} ({status:?}, expanded={expanded}) must have suppressed body"
                );
                assert!(
                    !p.summary.contains("<skill_content>")
                        && !p.summary.contains("<skill_resources>")
                );
            }
        }
        let done_p = present_item(&item(name, args, raw_out, CallStatus::Done), true);
        assert!(
            done_p.summary.contains(label) && done_p.summary.contains("done"),
            "summary line must carry skill/ref name and done status: {}",
            done_p.summary
        );
    }
    let s = present_item(
        &item(
            "skill",
            r#"{"name":"bgv-rust-developer"}"#,
            raw_out,
            CallStatus::Done,
        ),
        true,
    );
    assert!(
        s.summary.contains("skill loaded"),
        "skill summary line includes 'skill loaded' wording per CB-06: {}",
        s.summary
    );
}

#[test]
fn bash_running_command_preview_truncation_and_status_pure() {
    let long_cmd = format!(
        "cargo test --workspace --offline -- --test-threads=1 {}",
        "module_case_".repeat(20)
    );
    assert!(long_cmd.chars().count() > 200);

    let head100 = truncate_command_head(&long_cmd, 100);
    assert!(
        head100.ends_with('…'),
        "long command head must end with ellipsis: {head100}"
    );
    assert_eq!(
        head100.chars().count(),
        101,
        "exact cap chars plus ellipsis"
    );
    assert_eq!(
        head100.chars().take(100).collect::<String>(),
        long_cmd.chars().take(100).collect::<String>(),
        "head prefix preserved before ellipsis"
    );

    let args =
        serde_json::json!({"command": long_cmd, "description": "Run workspace tests"}).to_string();
    let pending = item("bash", &args, "", CallStatus::Pending);
    for expanded in [false, true] {
        let p = present_item(&pending, expanded);
        let tm = text_lines(&p.body);
        let first = &tm.lines[0];
        assert!(
            first.contains(&long_cmd[..60]) && first.ends_with('…'),
            "running bash first line keeps head command prefix with ellipsis ({expanded}): {first}"
        );
        assert!(
            tm.lines.iter().any(|l| l.contains("running")),
            "running bash body includes running status indicator: {:?}",
            tm.lines
        );
    }

    let short_cmd = "git status --short";
    let short_it = item(
        "bash",
        &serde_json::json!({"command": short_cmd}).to_string(),
        "",
        CallStatus::Pending,
    );
    let ps = present_item(&short_it, true);
    let tms = text_lines(&ps.body);
    assert!(
        tms.lines[0].contains(short_cmd) && !tms.lines[0].ends_with('…'),
        "short command not truncated: {}",
        tms.lines[0]
    );

    // Completion: output result rendered AND command line remains available.
    let done = item(
        "bash",
        &args,
        "test result: ok. 42 passed\n",
        CallStatus::Done,
    );
    assert!(bash_command_line(&done).contains("cargo test --workspace"));
    let pd = present_item(&done, true);
    let expanded_text = expanded_text_body(&done, &pd, false).expect("expanded bash body string");
    assert!(
        expanded_text.contains("cargo test --workspace") && expanded_text.contains("42 passed"),
        "completed expanded bash text must include command and result output: {expanded_text}"
    );
}

fn partial_write_args(content: &str) -> String {
    let quoted = serde_json::to_string(content).expect("json encode content");
    let open_quote_only = &quoted[..quoted.len() - 1];
    format!("{{\"file_path\":\"src/t.rs\",\"content\":{open_quote_only}")
}

#[test]
fn write_running_tail_preview_partial_json_window_and_escapes() {
    let c8 = (1..=8)
        .map(|i| format!("l{i}"))
        .collect::<Vec<_>>()
        .join("\n");
    let it8 = item("write", &partial_write_args(&c8), "", CallStatus::Pending);
    let p8 = present_item(&it8, true);
    assert_eq!(
        text_lines(&p8.body).lines,
        vec!["l4", "l5", "l6", "l7", "l8"],
        "running write expanded body equals exact last 5 lines of partial content"
    );
    assert_eq!(text_lines(&p8.body).hidden_lines, 3);
    assert_eq!(
        expanded_text_body(&it8, &p8, false).as_deref(),
        Some("l4\nl5\nl6\nl7\nl8"),
        "view body text equals exact last 5 lines joined"
    );

    let c10 = (1..=10)
        .map(|i| format!("l{i}"))
        .collect::<Vec<_>>()
        .join("\n");
    let it10 = item("write", &partial_write_args(&c10), "", CallStatus::Pending);
    assert_eq!(
        text_lines(&present_item(&it10, true).body).lines,
        vec!["l6", "l7", "l8", "l9", "l10"],
        "preview advances as partial content grows"
    );

    // Escapes and blank lines preserved inside decoded code lines (quotes, backslashes, indentation).
    let code = "fn a() {}\n\nfn b() {\n    let s = \"hi\\path\";\n}\n// end";
    let it_code = item("write", &partial_write_args(code), "", CallStatus::Pending);
    assert_eq!(
        text_lines(&present_item(&it_code, true).body).lines,
        vec!["", "fn b() {", "    let s = \"hi\\path\";", "}", "// end"],
        "blank line and indentation preserved, escaped quotes/backslashes decoded"
    );

    // Boundary incomplete unicode escape at end of partial buffer is held back safely.
    let raw_incomplete_u = "{\"file_path\":\"a.rs\",\"content\":\"l1\\nl2\\nl3\\nl4\\nl5\\nl6\\u00";
    let dec = extract_partial_json_string(raw_incomplete_u, "content")
        .expect("partial decode before incomplete escape");
    assert_eq!(dec, "l1\nl2\nl3\nl4\nl5\nl6");

    let raw_trailing_slash = "{\"content\":\"l1\\nl2\\nabc\\";
    let dec2 = extract_partial_json_string(raw_trailing_slash, "content")
        .expect("decode before trailing backslash");
    assert_eq!(dec2, "l1\nl2\nabc");

    let raw_unicode = "{\"content\":\"\\u0041\\u00e9\\ud83d\\ude00\\nline2";
    let dec3 = extract_partial_json_string(raw_unicode, "content").expect("unicode decode");
    assert_eq!(dec3, "Aé😀\nline2");

    // Escape-safety sweep: every char-boundary prefix of complex JSON never panics.
    let nasty = "{\"file_path\":\"x\\\"y.rs\",\"content\":\"a\\nb\\t\\\"c\\\"\\\\ \\u0041\\ud83d\\ude00\\nnext\"}";
    for cut in (0..=nasty.len()).filter(|i| nasty.is_char_boundary(*i)) {
        let _ = extract_partial_json_string(&nasty[..cut], "content");
    }
    assert_eq!(
        extract_partial_json_string(nasty, "content").as_deref(),
        Some("a\nb\t\"c\"\\ A😀\nnext"),
        "complete JSON string field decodes exactly"
    );

    // Final result on completion (not live tail, not "(no output)").
    let full_args = serde_json::json!({"file_path": "src/t.rs", "content": c8}).to_string();
    let done = item(
        "write",
        &full_args,
        "Wrote 123 bytes to src/t.rs",
        CallStatus::Done,
    );
    let pd = present_item(&done, true);
    assert_eq!(
        expanded_text_body(&done, &pd, false).as_deref(),
        Some("Wrote 123 bytes to src/t.rs"),
        "completed write expanded body shows final result"
    );
}
