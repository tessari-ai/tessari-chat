//! Detector unit tests for `T-22` / `C22` (`terminal_chat_lock` filter).

use super::detector::{detect_terminal_chat_signal, TerminalSignalInput};

#[test]
fn terminal_chat_lock_detector_locks_only_researched_terminal_signals() {
    let closed = TerminalSignalInput {
        session_closed: true,
        ..Default::default()
    };
    let r1 = detect_terminal_chat_signal(&closed).expect("session_closed must lock");
    assert!(!r1.is_empty());

    let gone = TerminalSignalInput {
        http_status: Some(410),
        is_stateful_conversation_resource: true,
        ..Default::default()
    };
    let r2 = detect_terminal_chat_signal(&gone).expect("stateful 410 Gone must lock");
    assert!(r2.contains("410"), "reason names 410: {r2}");

    let non_session_410 = TerminalSignalInput {
        http_status: Some(410),
        is_stateful_conversation_resource: false,
        ..Default::default()
    };
    assert_eq!(
        detect_terminal_chat_signal(&non_session_410),
        None,
        "410 on non-conversation resource never locks"
    );
}

#[test]
fn terminal_chat_lock_detector_infinite_chat_and_context_full_never_lock() {
    let cases: Vec<TerminalSignalInput> = vec![
        TerminalSignalInput {
            finish_reason: Some("stop".into()),
            used_percent: Some(99),
            ..Default::default()
        },
        TerminalSignalInput {
            finish_reason: Some("length".into()),
            used_percent: Some(95),
            ..Default::default()
        },
        TerminalSignalInput {
            finish_reason: Some("max_tokens".into()),
            ..Default::default()
        },
        TerminalSignalInput {
            used_percent: Some(85),
            ..Default::default()
        },
        TerminalSignalInput {
            compactable_context_overflow: true,
            http_status: Some(400),
            ..Default::default()
        },
        TerminalSignalInput {
            provider_error_code: Some("context_length_exceeded".into()),
            http_status: Some(400),
            ..Default::default()
        },
        TerminalSignalInput {
            provider_error_code: Some("prompt_too_long".into()),
            http_status: Some(400),
            ..Default::default()
        },
        TerminalSignalInput {
            provider_error_code: Some("invalid_request_error".into()),
            http_status: Some(400),
            ..Default::default()
        },
        TerminalSignalInput {
            http_status: Some(429),
            ..Default::default()
        },
        TerminalSignalInput {
            http_status: Some(529),
            ..Default::default()
        },
        TerminalSignalInput {
            http_status: Some(500),
            ..Default::default()
        },
        TerminalSignalInput {
            http_status: Some(503),
            ..Default::default()
        },
        TerminalSignalInput {
            http_status: Some(404),
            ..Default::default()
        },
        TerminalSignalInput {
            provider_error_code: Some("exceeded_current_quota_error".into()),
            ..Default::default()
        },
        TerminalSignalInput {
            provider_error_code: Some("insufficient_quota".into()),
            ..Default::default()
        },
        TerminalSignalInput {
            http_status: Some(413),
            provider_error_code: Some("request_too_large".into()),
            compactable_context_overflow: true,
            ..Default::default()
        },
    ];
    for (idx, c) in cases.iter().enumerate() {
        assert_eq!(
            detect_terminal_chat_signal(c),
            None,
            "false positive case #{idx}: {c:?}"
        );
    }
}
