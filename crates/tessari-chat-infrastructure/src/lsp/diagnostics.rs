//! Narrow LSP diagnostic types, typed deserialization and compact non-color summaries.

use serde::Deserialize;

use super::error::{LspError, LspResult};
use super::position::{display_line_col, PositionEncoding};

/// Hard character cap for a whole post-edit LSP notice pushed into model context.
pub const MAX_NOTICE_CHARS: usize = 2_000;
/// Maximum diagnostic item lines rendered in one notice.
pub const MAX_NOTICE_ITEMS: usize = 8;
/// Per-diagnostic message character cap after whitespace/control flattening.
pub const MAX_LINE_MESSAGE_CHARS: usize = 300;

/// Severity bucket with non-color text label.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagnosticSeverity {
    /// LSP severity 1.
    Error,
    /// LSP severity 2.
    Warning,
    /// LSP severity 3 or unspecified severity.
    Information,
    /// LSP severity 4.
    Hint,
}

impl DiagnosticSeverity {
    /// Non-color lowercase label (`error`, `warning`, `info`, `hint`).
    pub fn label(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warning => "warning",
            Self::Information => "info",
            Self::Hint => "hint",
        }
    }

    fn rank(self) -> u8 {
        match self {
            Self::Error => 0,
            Self::Warning => 1,
            Self::Information => 2,
            Self::Hint => 3,
        }
    }
}

/// Parsed diagnostic ready for formatting and position conversion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagnosticItem {
    /// 0-based start line.
    pub line: u32,
    /// 0-based start column in the negotiated `positionEncoding`.
    pub character: u32,
    /// Severity bucket.
    pub severity: DiagnosticSeverity,
    /// Optional diagnostic code (string or integer rendered as text).
    pub code: Option<String>,
    /// Raw diagnostic message.
    pub message: String,
}

/// Status of one post-edit diagnostic pass; only explicit signals yield `Clean`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckStatus {
    /// Feature disabled, remote chat, untrusted root or non-applicable file.
    Skipped,
    /// Confirmed clean by progress/refresh/push completion signal after sync.
    Clean,
    /// Fresh diagnostics produced by server pull or push.
    Ready,
    /// Budget expired without readiness confirmation - never reported clean.
    PendingTimeout,
    /// Fresh check failed/timed out and previously known non-empty items are returned.
    Stale,
    /// Server binary is not installed on this machine (no auto-download attempted).
    NotInstalled,
}

impl CheckStatus {
    /// Stable snake_case token.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Skipped => "skipped",
            Self::Clean => "clean",
            Self::Ready => "ready",
            Self::PendingTimeout => "pending_timeout",
            Self::Stale => "stale",
            Self::NotInstalled => "not_installed",
        }
    }
}

/// Result of checking one document after a successful edit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocumentCheckOutcome {
    /// Check status classification.
    pub status: CheckStatus,
    /// Diagnostic items associated with the status.
    pub items: Vec<DiagnosticItem>,
}

#[derive(Debug, Deserialize)]
struct RawPosition {
    line: u32,
    character: u32,
}

#[derive(Debug, Deserialize)]
struct RawRange {
    start: RawPosition,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawCode {
    Text(String),
    Number(serde_json::Number),
}

#[derive(Debug, Deserialize)]
struct RawDiagnostic {
    range: RawRange,
    #[serde(default)]
    severity: Option<u32>,
    #[serde(default)]
    code: Option<RawCode>,
    message: String,
}

impl From<RawDiagnostic> for DiagnosticItem {
    fn from(r: RawDiagnostic) -> Self {
        let severity = match r.severity {
            Some(1) => DiagnosticSeverity::Error,
            Some(2) => DiagnosticSeverity::Warning,
            Some(4) => DiagnosticSeverity::Hint,
            _ => DiagnosticSeverity::Information,
        };
        let code = r.code.map(|c| match c {
            RawCode::Text(s) => s,
            RawCode::Number(n) => n.to_string(),
        });
        Self {
            line: r.range.start.line,
            character: r.range.start.character,
            severity,
            code,
            message: r.message,
        }
    }
}

#[derive(Debug, Deserialize)]
struct RawPullReport {
    kind: String,
    #[serde(default)]
    items: Vec<RawDiagnostic>,
}

/// Parses `textDocument/diagnostic` response bytes once into typed structs.
/// Returns `(is_unchanged, items)`. Client does not send `previousResultId`; `unchanged` handled defensively.
pub fn parse_pull_report(body: &[u8]) -> LspResult<(bool, Vec<DiagnosticItem>)> {
    let report: RawPullReport = serde_json::from_slice(body)?;
    convert_pull_report(report)
}

#[derive(Debug, Deserialize)]
struct RawPullEnvelope {
    result: RawPullReport,
}

pub(crate) fn parse_pull_envelope(frame_json: &[u8]) -> LspResult<(bool, Vec<DiagnosticItem>)> {
    let env: RawPullEnvelope = serde_json::from_slice(frame_json)?;
    convert_pull_report(env.result)
}

fn convert_pull_report(report: RawPullReport) -> LspResult<(bool, Vec<DiagnosticItem>)> {
    match report.kind.as_str() {
        "full" => Ok((false, report.items.into_iter().map(Into::into).collect())),
        "unchanged" => Ok((true, Vec::new())),
        other => Err(LspError::Protocol(format!(
            "unknown diagnostic report kind: {other}"
        ))),
    }
}

#[derive(Debug, Deserialize)]
struct RawPushParams {
    uri: String,
    #[serde(default)]
    diagnostics: Vec<RawDiagnostic>,
}

#[derive(Debug, Deserialize)]
struct RawPushEnvelope {
    params: RawPushParams,
}

/// Parses `textDocument/publishDiagnostics` params directly from raw params JSON bytes.
pub fn parse_push_params(params_json: &[u8]) -> LspResult<(String, Vec<DiagnosticItem>)> {
    let p: RawPushParams = serde_json::from_slice(params_json)?;
    Ok((p.uri, p.diagnostics.into_iter().map(Into::into).collect()))
}

/// Parses a whole `textDocument/publishDiagnostics` notification frame directly into typed structs.
pub(crate) fn parse_push_envelope(frame_json: &[u8]) -> LspResult<(String, Vec<DiagnosticItem>)> {
    let env: RawPushEnvelope = serde_json::from_slice(frame_json)?;
    Ok((
        env.params.uri,
        env.params.diagnostics.into_iter().map(Into::into).collect(),
    ))
}

fn clean_inline(raw: &str, max_chars: usize) -> String {
    let mapped: String = raw
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let joined = mapped.split_whitespace().collect::<Vec<_>>().join(" ");
    if joined.chars().count() <= max_chars {
        return joined;
    }
    let keep = max_chars.saturating_sub(3);
    let mut out: String = joined.chars().take(keep).collect();
    out.push_str("...");
    out
}

fn cap_notice(out: String) -> String {
    if out.chars().count() <= MAX_NOTICE_CHARS {
        return out;
    }
    let keep = MAX_NOTICE_CHARS.saturating_sub(3);
    let mut trimmed: String = out.chars().take(keep).collect();
    trimmed.push_str("...");
    trimmed
}

/// Formats a compact, non-color summary capped at `MAX_NOTICE_CHARS` characters
/// and `MAX_NOTICE_ITEMS` diagnostic lines. Returns `""` for `Clean`/`Skipped`.
pub fn format_diagnostic_notice(
    rel_path: &str,
    server_label: &str,
    status: CheckStatus,
    items: &[DiagnosticItem],
    text: &str,
    enc: PositionEncoding,
) -> String {
    match status {
        CheckStatus::Clean | CheckStatus::Skipped => return String::new(),
        CheckStatus::NotInstalled => {
            return cap_notice(format!(
                "LSP post-edit ({server_label}, status=not_installed): language server binary not installed on PATH; check skipped (no auto-download)"
            ));
        }
        CheckStatus::PendingTimeout => {
            let rel = clean_inline(rel_path, 160);
            return cap_notice(format!(
                "LSP post-edit ({server_label}, status=pending_timeout): {rel} - server still indexing or pull timed out; diagnostics not confirmed clean"
            ));
        }
        CheckStatus::Ready | CheckStatus::Stale => {}
    }
    if items.is_empty() {
        return String::new();
    }
    let rel = clean_inline(rel_path, 160);
    let n = items.len();
    let mut out = if status == CheckStatus::Stale {
        format!("LSP post-edit ({server_label}, status=stale): {rel} - {n} cached issue(s) (freshness not confirmed; may be stale)")
    } else {
        format!("LSP post-edit ({server_label}, status=ready): {rel} - {n} issue(s)")
    };
    let mut sorted: Vec<&DiagnosticItem> = items.iter().collect();
    sorted.sort_by_key(|d| (d.severity.rank(), d.line, d.character));
    for item in sorted.into_iter().take(MAX_NOTICE_ITEMS) {
        let (line1, col1) = display_line_col(text, item.line, item.character, enc);
        let msg = clean_inline(&item.message, MAX_LINE_MESSAGE_CHARS);
        let code_part = item
            .code
            .as_deref()
            .map(|c| format!("{} ", clean_inline(c, 40)))
            .unwrap_or_default();
        out.push('\n');
        out.push_str(&format!(
            "  - {rel}:{line1}:{col1} [{}] {code_part}{msg}",
            item.severity.label()
        ));
    }
    if n > MAX_NOTICE_ITEMS {
        out.push('\n');
        out.push_str(&format!(
            "  ({} more issue(s) omitted)",
            n.saturating_sub(MAX_NOTICE_ITEMS)
        ));
    }
    cap_notice(out)
}

#[cfg(test)]
#[path = "diagnostics_tests.rs"]
mod diagnostics_tests;
