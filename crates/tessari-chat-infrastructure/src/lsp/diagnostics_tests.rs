use super::*;

fn sample_items() -> Vec<DiagnosticItem> {
    vec![
        DiagnosticItem {
            line: 4,
            character: 2,
            severity: DiagnosticSeverity::Warning,
            code: Some("1046".to_string()),
            message: "warn B".to_string(),
        },
        DiagnosticItem {
            line: 0,
            character: 26,
            severity: DiagnosticSeverity::Error,
            code: Some("E0308".to_string()),
            message: "expected u32, found &'static str".to_string(),
        },
        DiagnosticItem {
            line: 1,
            character: 0,
            severity: DiagnosticSeverity::Information,
            code: None,
            message: "note C".to_string(),
        },
    ]
}

#[test]
fn parse_pull_full_unchanged_and_code_variants() {
    let body = br#"{"kind":"full","items":[{"range":{"start":{"line":0,"character":26}},"severity":1,"code":"E0308","message":"expected u32"},{"range":{"start":{"line":2,"character":4}},"severity":2,"code":1046,"message":"warn"},"severity3":{"x":1}}]}"#;
    // Use valid JSON with a third item having omitted severity and hint severity 4.
    let valid = serde_json::json!({
        "kind": "full",
        "items": [
            {"range": {"start": {"line": 0, "character": 26}}, "severity": 1, "code": "E0308", "message": "expected u32"},
            {"range": {"start": {"line": 2, "character": 4}}, "severity": 2, "code": 1046, "message": "warn"},
            {"range": {"start": {"line": 3, "character": 1}}, "severity": 4, "message": "hint"},
            {"range": {"start": {"line": 4, "character": 1}}, "message": "no severity"}
        ]
    });
    let _ = body;
    let bytes = serde_json::to_vec(&valid).expect("serialize");
    let (unchanged, items) = parse_pull_report(&bytes).expect("parse full");
    assert!(!unchanged);
    assert_eq!(items.len(), 4);
    assert_eq!(items[0].severity, DiagnosticSeverity::Error);
    assert_eq!(items[0].code.as_deref(), Some("E0308"));
    assert_eq!(items[1].code.as_deref(), Some("1046"));
    assert_eq!(items[2].severity, DiagnosticSeverity::Hint);
    assert_eq!(items[3].severity, DiagnosticSeverity::Information);

    let (unch, empty) =
        parse_pull_report(br#"{"kind":"unchanged","resultId":"abc"}"#).expect("unchanged");
    assert!(unch);
    assert!(empty.is_empty());
    assert!(parse_pull_report(b"not json").is_err());
}

#[test]
fn parse_push_params_extracts_uri_and_items() {
    let raw = br#"{"uri":"file:///tmp/a.rs","version":3,"diagnostics":[{"range":{"start":{"line":1,"character":2}},"severity":1,"message":"bad"}]}"#;
    let (uri, items) = parse_push_params(raw).expect("push parse");
    assert_eq!(uri, "file:///tmp/a.rs");
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].line, 1);
    assert!(
        parse_push_params(br#"{"diagnostics":[]}"#).is_err(),
        "missing uri must be refused"
    );
}

#[test]
fn format_ready_notice_exact_lines_and_deterministic_severity_sort() {
    let text = "abcdefghijklmnopqrstuvwxyz0123456789\nline one\nline two\nline three\nabcd1234\n";
    let out = format_diagnostic_notice(
        "src/lib.rs",
        "rust-analyzer",
        CheckStatus::Ready,
        &sample_items(),
        text,
        PositionEncoding::Utf8,
    );
    let lines: Vec<&str> = out.split('\n').collect();
    assert_eq!(
        lines[0],
        "LSP post-edit (rust-analyzer, status=ready): src/lib.rs - 3 issue(s)"
    );
    assert_eq!(
        lines[1],
        "  - src/lib.rs:1:27 [error] E0308 expected u32, found &'static str"
    );
    assert_eq!(lines[2], "  - src/lib.rs:5:3 [warning] 1046 warn B");
    assert_eq!(lines[3], "  - src/lib.rs:2:1 [info] note C");
    assert_eq!(lines.len(), 4, "only header + 3 item lines expected: {out}");
    assert_eq!(
        format_diagnostic_notice(
            "src/lib.rs",
            "rust-analyzer",
            CheckStatus::Clean,
            &[],
            text,
            PositionEncoding::Utf8
        ),
        ""
    );
}

#[test]
fn format_caps_eight_item_lines_and_two_thousand_chars_with_multibyte_and_newlines() {
    let mut items = Vec::new();
    for i in 0..40u32 {
        items.push(DiagnosticItem {
            line: i,
            character: 0,
            severity: DiagnosticSeverity::Error,
            code: Some("E1000".to_string()),
            message: format!(
                "ошибка {i} 🚀
вторая строка	{}",
                "я".repeat(400)
            ),
        });
    }
    let out = format_diagnostic_notice(
        "src/длинный.rs",
        "rust-analyzer",
        CheckStatus::Ready,
        &items,
        "x\ny\n",
        PositionEncoding::Utf16,
    );
    assert!(out.is_char_boundary(out.len()));
    assert!(
        out.chars().count() <= MAX_NOTICE_CHARS,
        "notice char count {} exceeds {MAX_NOTICE_CHARS}",
        out.chars().count()
    );
    let diag_lines = out.split('\n').filter(|l| l.starts_with("  - ")).count();
    assert!(
        diag_lines <= MAX_NOTICE_ITEMS,
        "diagnostic lines {diag_lines} exceed cap"
    );
    assert!(diag_lines >= 1);
    assert!(
        !out.contains("вторая строка\t"),
        "tabs/newlines must be flattened to spaces"
    );
    assert!(
        out.contains("more") || out.ends_with("..."),
        "truncation marker expected: {out}"
    );

    // Control arm: with cap constants bypassed only two items never mention 'more' omitted count.
    let two = format_diagnostic_notice(
        "src/длинный.rs",
        "rust-analyzer",
        CheckStatus::Ready,
        &items[..2],
        "x\ny\n",
        PositionEncoding::Utf16,
    );
    assert_ne!(two, out);
    assert!(
        !two.contains("more issue(s) omitted"),
        "small item set must not print omitted line: {two}"
    );
}

#[test]
fn non_clean_status_texts_are_honest_and_clean_is_empty() {
    let pt = format_diagnostic_notice(
        "src/a.rs",
        "rust-analyzer",
        CheckStatus::PendingTimeout,
        &[],
        "x",
        PositionEncoding::Utf8,
    );
    assert!(
        pt.contains("status=pending_timeout") && pt.contains("not confirmed clean"),
        "{pt}"
    );
    assert!(!pt.contains("status=clean"));
    let ni = format_diagnostic_notice(
        "src/a.ts",
        "typescript-language-server",
        CheckStatus::NotInstalled,
        &[],
        "x",
        PositionEncoding::Utf8,
    );
    assert!(
        ni.contains("status=not_installed") && ni.contains("no auto-download"),
        "{ni}"
    );
}
