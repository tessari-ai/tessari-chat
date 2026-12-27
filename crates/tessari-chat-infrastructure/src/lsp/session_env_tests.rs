use super::*;
#[test]
fn env_allowlist_strips_secrets_and_keeps_path_home() {
    let vars = vec![
        ("PATH".to_string(), "/usr/bin".to_string()),
        ("HOME".to_string(), "/Users/u".to_string()),
        ("OPENAI_API_KEY".to_string(), "secret".to_string()),
        ("GITHUB_TOKEN".to_string(), "secret2".to_string()),
        ("AWS_SECRET_ACCESS_KEY".to_string(), "secret3".to_string()),
        ("RUST_LOG".to_string(), "debug".to_string()),
    ];
    let clean = filter_safe_env(vars);
    assert_eq!(clean.len(), 2);
    assert_eq!(clean.get("PATH").map(String::as_str), Some("/usr/bin"));
    assert_eq!(clean.get("HOME").map(String::as_str), Some("/Users/u"));
    assert!(!clean.contains_key("OPENAI_API_KEY"));
    assert!(!clean.contains_key("GITHUB_TOKEN"));
    assert!(!clean.contains_key("RUST_LOG"));
}

#[test]
fn test_lsp_safe_child_env_strips_secrets_and_adds_node_bin_dirs() {
    let vars = vec![
        (
            "PATH".to_string(),
            "/usr/bin:/bin:/usr/sbin:/sbin".to_string(),
        ),
        ("HOME".to_string(), "/Users/u".to_string()),
        ("OPENAI_API_KEY".to_string(), "secret".to_string()),
    ];
    let env = crate::lsp::session_util::lsp_safe_child_env(vars);
    assert_eq!(env.get("HOME").map(String::as_str), Some("/Users/u"));
    assert!(!env.contains_key("OPENAI_API_KEY"));
    let path = env.get("PATH").map(String::as_str).unwrap_or_default();
    assert!(
        path.split(':').any(|d| d == "/opt/homebrew/bin"),
        "LSP child PATH must include Homebrew bin for node shebangs: {path}"
    );
    assert!(path.split(':').any(|d| d == "/usr/bin"));
}

#[test]
fn server_request_reply_shapes_match_lsp_contract() {
    let id = serde_json::json!(42);
    for m in [
        "window/workDoneProgress/create",
        "window/showMessageRequest",
        "client/registerCapability",
        "client/unregisterCapability",
        "workspace/diagnostic/refresh",
    ] {
        let r = server_request_reply(&id, m, None);
        assert_eq!(r.get("id"), Some(&id), "{m}");
        assert!(r.get("error").is_none(), "{m} must not be an error: {r}");
        assert!(
            r.get("result").is_some_and(Value::is_null),
            "{m} result must be null: {r}"
        );
    }
    let cfg = server_request_reply(
        &id,
        "workspace/configuration",
        Some(&serde_json::json!({"items": [{"section":"a"},{"section":"b"}]})),
    );
    assert_eq!(
        cfg.get("result").and_then(Value::as_array).map(Vec::len),
        Some(2)
    );
    let unk = server_request_reply(&id, "custom/unknown", None);
    assert_eq!(
        unk.get("error")
            .and_then(|e| e.get("code"))
            .and_then(Value::as_i64),
        Some(-32601)
    );
    assert_eq!(unk.get("id"), Some(&id));
}
