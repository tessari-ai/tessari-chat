//! Researched terminal-chat detector (positive allow-list vs non-terminal guards).

/// Typed terminal candidate input; deliberately carries NO assistant prose text field.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TerminalSignalInput {
    pub session_closed: bool,
    pub http_status: Option<u16>,
    pub is_stateful_conversation_resource: bool,
    pub provider_error_code: Option<String>,
    pub compactable_context_overflow: bool,
    pub finish_reason: Option<String>,
    pub used_percent: Option<u8>,
}

const COMPACTABLE_CODES: &[&str] = &[
    "context_length_exceeded",
    "prompt_too_long",
    "input_too_long",
    "request_too_large",
    "payload_too_large",
];

const QUOTA_BILLING_CODES: &[&str] = &[
    "exceeded_current_quota_error",
    "insufficient_quota",
    "billing_hard_limit_reached",
];

/// Returns a terminal lock reason only for allow-listed non-continuable signals.
pub fn detect_terminal_chat_signal(input: &TerminalSignalInput) -> Option<String> {
    // Explicit session lifecycle closed state (OpenCode `lifecycle.isClosed()`) is terminal.
    if input.session_closed {
        return Some("session lifecycle closed (isClosed)".to_string());
    }
    // Compactable context overflow routes to compaction, never a terminal lock.
    if input.compactable_context_overflow {
        return None;
    }
    if let Some(code) = input.provider_error_code.as_deref() {
        if COMPACTABLE_CODES.contains(&code) || QUOTA_BILLING_CODES.contains(&code) {
            return None;
        }
    }
    if let Some(status) = input.http_status {
        if matches!(status, 429 | 500 | 502 | 503 | 504 | 529) || status == 404 || status == 413 {
            return None;
        }
    }
    if input.http_status == Some(410) && input.is_stateful_conversation_resource {
        return Some("conversation resource gone (HTTP 410)".to_string());
    }
    // finish_reason and used_percent are intentionally never lock triggers (infinite-chat safety).
    let _ = (&input.finish_reason, input.used_percent);
    None
}
