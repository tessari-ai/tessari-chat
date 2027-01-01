//! TDD tests for bash timeout policy (`opencode_bash_timeout_bg` filter).

use std::path::PathBuf;
use std::time::Instant;

use serde_json::json;

use super::super::job_ops::{execute_bash_tool, execute_job_tool, BASH_SCHEMA_PROPS};
use super::{should_escalate_to_sigkill, stop_grace_ms, timeout_action_from_args, TimeoutAction};

fn temp_workdir(tag: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(1);
    p.push(format!(
        "tessari-bash-ta-{tag}-{}-{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&p).expect("create temp workdir");
    p
}

fn extract_job_id(text: &str) -> String {
    let marker = "moved to background job ";
    let Some(pos) = text.find(marker) else {
        return String::new();
    };
    let rest = &text[pos + marker.len()..];
    let end = rest
        .find(|c: char| c == ']' || c.is_whitespace())
        .unwrap_or(rest.len());
    rest[..end].to_string()
}

#[test]
fn opencode_bash_timeout_bg_timeout_action_arg_parser_and_schema_prop() {
    assert_eq!(
        timeout_action_from_args(&json!({})),
        Ok(TimeoutAction::Background),
        "default timeout action moves to background"
    );
    assert_eq!(
        timeout_action_from_args(&json!({"timeoutAction": "background"})),
        Ok(TimeoutAction::Background)
    );
    assert_eq!(
        timeout_action_from_args(&json!({"timeoutAction": "kill"})),
        Ok(TimeoutAction::Kill)
    );
    assert!(
        timeout_action_from_args(&json!({"timeoutAction": "explode"})).is_err(),
        "unknown timeoutAction string rejected"
    );
    assert!(
        timeout_action_from_args(&json!({"timeoutAction": 5})).is_err(),
        "non-string timeoutAction rejected"
    );

    assert!(
        BASH_SCHEMA_PROPS
            .iter()
            .any(|(k, ty)| *k == "timeoutAction" && *ty == "string"),
        "BASH_SCHEMA_PROPS exposes optional string timeoutAction parameter"
    );
}

#[test]
fn opencode_bash_timeout_bg_invalid_timeout_action_rejected_by_bash_tool() {
    let dir = temp_workdir("valid-kill-fast");
    let reg = std::sync::Arc::new(super::super::jobs::JobRegistry::new());
    let ok_res = execute_bash_tool(
        &json!({"description":"fast echo","command":"printf 'valid_ta_ok\\n'","timeoutMs":5000,"timeoutAction":"kill"}),
        std::slice::from_ref(&dir),
        None,
        &reg,
        None,
    );
    assert!(
        ok_res.is_ok(),
        "valid timeoutAction kill accepted by schema/validation: {ok_res:?}"
    );
    assert!(
        ok_res.as_deref().unwrap_or("").contains("valid_ta_ok"),
        "fast command still runs normally and returns stdout: {ok_res:?}"
    );

    let bad = execute_bash_tool(
        &json!({"description":"bad ta","command":"printf hi","timeoutMs":5000,"timeoutAction":"explode"}),
        std::slice::from_ref(&dir),
        None,
        &reg,
        None,
    );
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        bad.is_err(),
        "invalid timeoutAction value rejected by bash domain validation"
    );
}

#[test]
fn opencode_bash_timeout_bg_default_promotes_with_no_duplicate_instruction() {
    let dir = temp_workdir("default-promote");
    let reg = std::sync::Arc::new(super::super::jobs::JobRegistry::new());
    let res = execute_bash_tool(
        &json!({
            "description":"long print",
            "command":"python3 -c 'import select; print(\"early-line\", flush=True); select.select([],[],[],0.8); print(\"late-finished-marker\", flush=True)'",
            "timeoutMs":200
        }),
        std::slice::from_ref(&dir),
        None,
        &reg,
        None,
    );
    let text = res.expect("default timeout promote returns rendered result");
    assert!(
        text.contains("moved to background job bash-"),
        "default still moves timed-out command to background job: {text}"
    );
    assert!(
        text.contains("Do not start another copy"),
        "promoted result explicitly warns model not to start another copy: {text}"
    );
    assert_eq!(
        stop_grace_ms(),
        3_000,
        "grace escalation constant is 3000 ms (3s)"
    );

    let job_id = extract_job_id(&text);
    assert!(
        job_id.starts_with("bash-"),
        "job id parsed from promoted result: {job_id}"
    );
    let waited = execute_job_tool(
        "job_output",
        &json!({"job_id": job_id, "wait": true, "timeout_ms": 5000}),
        None,
        &reg,
        None,
    )
    .expect("job_output wait for promoted command");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        waited.contains("late-finished-marker"),
        "promoted process kept running to completion (not killed): {waited}"
    );
}

#[test]
fn opencode_bash_timeout_bg_explicit_kill_mode_kills_and_does_not_promote() {
    let dir = temp_workdir("explicit-kill");
    let reg = std::sync::Arc::new(super::super::jobs::JobRegistry::new());
    let start = Instant::now();
    let res = execute_bash_tool(
        &json!({
            "description":"blocking tail with kill timeout",
            "command":"tail -f /dev/null",
            "timeoutMs":200,
            "timeoutAction":"kill"
        }),
        std::slice::from_ref(&dir),
        None,
        &reg,
        None,
    );
    let elapsed = start.elapsed();
    let _ = std::fs::remove_dir_all(&dir);
    let text = res.expect("explicit kill timeout returns rendered timeout result");
    assert!(
        text.contains("timed out after"),
        "kill mode reports timed out marker: {text}"
    );
    assert!(
        !text.contains("moved to background job"),
        "kill mode never promotes to background job: {text}"
    );
    assert!(
        elapsed.as_secs() < 15,
        "kill timeout finished promptly without waiting for infinite block: {elapsed:?}"
    );
}

#[test]
fn opencode_bash_timeout_bg_grace_escalation_threshold_pure() {
    assert_eq!(stop_grace_ms(), 3_000);
    assert!(!should_escalate_to_sigkill(0));
    assert!(
        !should_escalate_to_sigkill(2_999),
        "must not SIGKILL before 3s grace elapsed"
    );
    assert!(
        should_escalate_to_sigkill(3_000),
        "escalate to SIGKILL at 3s grace boundary"
    );
    assert!(
        should_escalate_to_sigkill(3_500),
        "escalate to SIGKILL past 3s grace"
    );
}
