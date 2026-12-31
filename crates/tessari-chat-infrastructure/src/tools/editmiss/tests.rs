//! TDD tests for OpenCode edit miss hints (`opencode_edit_miss_hint` filter).

#[test]
fn opencode_edit_miss_hint_already_applied_guard() {
    let new_s = "let payment_total = compute_total(cart, currency, tax_rate);";
    let source = "fn start() {}\n    let payment_total = compute_total(cart, currency, tax_rate);\nfn end() {}\n".to_string();
    let hint = super::edit_miss_hint(&source, "let legacy_total = 0;", new_s);
    assert!(
        hint.is_some(),
        "expected miss hint for already-applied edit"
    );
    assert!(
        hint.as_deref()
            .unwrap_or("")
            .contains("newString is already in the file"),
        "already-applied notice must explain newString is already present"
    );
}

#[test]
fn opencode_edit_miss_hint_shifted_block_first_diff() {
    let lines: Vec<String> = (0..40)
        .map(|i| format!("let unique_token_{i:02} = {};", i * 7 + 13))
        .collect();
    let source = lines.join("\n");
    let mut old_block: Vec<String> = (10..15)
        .map(|i| format!("let unique_token_{i:02} = {};", i * 7 + 13))
        .collect();
    old_block[2] = "let changed_token_here = 424242;".to_string();
    let old_s = old_block.join("\n");
    let h = super::edit_miss_hint(&source, &old_s, "let new_value = 1;").unwrap_or_default();
    assert!(
        h.contains("The closest lines in the file:"),
        "hint formats numbered window: {h}"
    );
    assert!(
        h.contains("13: "),
        "hint includes first-diff line number 13: {h}"
    );
    assert!(
        h.contains("unique_token_12"),
        "hint includes actual file content at first diff: {h}"
    );
}

#[test]
fn opencode_edit_miss_hint_crlf_and_indent_whitespace() {
    let file_lines: Vec<String> = (0..20)
        .map(|i| format!("        fn handle_item_{i:02}(ctx: &Ctx) -> Result<()> {{ Ok(()) }}"))
        .collect();
    let source = file_lines.join("\r\n");
    let old_s = "fn handle_item_07(ctx: &Ctx) -> Result<()> { Ok(()) }\nfn handle_item_08(ctx: &Ctx) -> Result<()> { Ok(()) }\nfn wrong_signature_xyz() {}";
    let h = super::edit_miss_hint(
        &source,
        old_s,
        "fn handle_item_07(ctx: &Ctx) -> Result<i32>",
    )
    .unwrap_or_default();
    assert!(
        h.contains("The closest lines in the file:"),
        "CRLF file gets line window: {h}"
    );
    assert!(
        h.contains("8: ") && h.contains("handle_item_07"),
        "line numbers count LF-normalized rows starting 1 (item_07 = row 8): {h}"
    );
}

#[test]
fn opencode_edit_miss_hint_short_bigram_window() {
    let source = concat!(
        "fn start_connection_pool(config: &PoolConfig) {\n",
        "    let pool_maximum_connections_limit = 42;\n",
        "    establish_socket_transport_binding();\n",
        "    verify_handshake_token_checksum();\n",
        "    release_all_background_threads_now();\n"
    );
    let old_s =
        "let pool_maximum_connections_limited = 42;\nestablish_socket_transport_bindings();";
    let hint = super::edit_miss_hint(source, old_s, "let pool_max = 10;");
    let h = hint.as_deref().unwrap_or("");
    assert!(
        hint.is_some() && !h.is_empty(),
        "bigram fallback returns hint for short near-miss: {h}"
    );
    assert!(
        h.contains("2: ") && h.contains("pool_maximum_connections_limit"),
        "bigram fallback points to matching line 2: {h}"
    );
}

#[test]
fn opencode_edit_miss_hint_unicode_utf8_safe() {
    let long_line: String = "🦀мир ".repeat(48);
    assert_eq!(long_line.chars().count(), 240);
    let source = format!("header\n{long_line}\nfooter\n");
    let old_s = format!("{long_line}XYZ!");
    let h = super::edit_miss_hint(&source, &old_s, "замена").unwrap_or_default();
    assert!(!h.is_empty(), "unicode miss produces non-empty hint");
    assert!(
        std::str::from_utf8(h.as_bytes()).is_ok(),
        "hint is valid UTF-8"
    );
    assert!(
        h.contains('…'),
        "line >200 chars is ellipsized safely on char boundary: {}",
        &h[..h.len().min(120)]
    );
}

#[test]
fn opencode_edit_miss_hint_fs_edit_error_includes_hint() {
    let mut p = std::env::temp_dir();
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(1);
    p.push(format!(
        "tessari-edit-miss-{}-{stamp}.rs",
        std::process::id()
    ));
    let body =
        "fn alpha() {\n    let first_unique_marker = 11;\n    let second_unique_marker = 22;\n}\n";
    std::fs::write(&p, body).expect("write temp file");
    let err = super::super::fs_ops::edit(
        &p,
        "    let first_unique_marker = 99;",
        "    let other = 2;",
        false,
    )
    .expect_err("edit with missing old_string must fail");
    let _ = std::fs::remove_file(&p);
    assert!(
        err.contains("old_string was not found"),
        "base not-found error preserved: {err}"
    );
    assert!(
        err.contains("The closest lines in the file:"),
        "fs_ops::edit error appends actionable missHint window: {err}"
    );
    assert!(
        err.contains("first_unique_marker"),
        "hint contains real nearby source lines: {err}"
    );
}
