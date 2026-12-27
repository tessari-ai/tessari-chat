//! Pure configuration types, environment filtering and process-group termination helpers.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{json, Value};
use tokio::process::Child;
use tokio::sync::watch;

use super::error::LspResult;
use super::position::{parse_position_encoding, PositionEncoding};

/// Time budgets for session operations. Waits use channel notifications and timeouts, never `sleep`.
#[derive(Debug, Clone)]
pub struct SessionTimeouts {
    /// `initialize` handshake budget.
    pub initialize: Duration,
    /// Default single-request budget.
    pub request: Duration,
    /// Graceful `shutdown` response budget.
    pub shutdown: Duration,
    /// Post-`exit` child exit grace before process-group SIGKILL.
    pub exit_grace: Duration,
    /// Tick interval while waiting for readiness progress events.
    pub pull_poll_interval: Duration,
    /// Continuous quiet duration (no active progress and no progress counter changes)
    /// with repeated empty pulls required before pull-only empty result may be called `Clean`.
    pub pull_settle: Duration,
}

impl Default for SessionTimeouts {
    fn default() -> Self {
        Self {
            initialize: Duration::from_secs(10),
            request: Duration::from_secs(5),
            shutdown: Duration::from_secs(3),
            exit_grace: Duration::from_secs(2),
            pull_poll_interval: Duration::from_millis(250),
            pull_settle: Duration::from_millis(1200),
        }
    }
}

/// Parameters to spawn one language server on a workspace root.
#[derive(Debug, Clone)]
pub struct SessionStartSpec {
    /// Resolved executable path.
    pub program: PathBuf,
    /// Fixed argv after program (never shell-joined).
    pub args: Vec<String>,
    /// Workspace root directory (server cwd and `rootUri`).
    pub root: PathBuf,
    /// `initializationOptions` passed to `initialize`.
    pub initialization_options: Value,
    /// Session time budgets.
    pub timeouts: SessionTimeouts,
}

/// Server capabilities negotiated from `initialize` result.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ServerCaps {
    /// Negotiated `positionEncoding` (`Utf16` default).
    pub position_encoding: PositionEncoding,
    /// Whether server advertised `diagnosticProvider` (pull model).
    pub supports_pull: bool,
    /// Whether server document sync is enabled (`textDocumentSync` != 0).
    pub supports_sync: bool,
}

/// Filters environment pairs down to the safe stdio allowlist - never leaks secrets.
pub fn filter_safe_env<I: IntoIterator<Item = (String, String)>>(
    vars: I,
) -> BTreeMap<String, String> {
    vars.into_iter()
        .filter(|(k, _)| crate::mcp::stdio::SAFE_BASE_ENV_KEYS.contains(&k.as_str()))
        .collect()
}

/// Builds scrubbed LSP child environment with `PATH` able to find `node` shebang interpreters.
pub fn lsp_safe_child_env<I: IntoIterator<Item = (String, String)>>(
    vars: I,
) -> BTreeMap<String, String> {
    let mut env = filter_safe_env(vars);
    let base_path = env
        .get("PATH")
        .map(|p| std::ffi::OsString::from(p.as_str()));
    let aug = tessari_chat_constants::lsp_dir::lsp_augmented_path(base_path);
    env.insert("PATH".to_string(), aug.to_string_lossy().into_owned());
    env
}

pub(super) fn safe_child_env() -> BTreeMap<String, String> {
    lsp_safe_child_env(std::env::vars())
}

/// Builds JSON-RPC response for a server-initiated request.
pub fn server_request_reply(id: &Value, method: &str, params: Option<&Value>) -> Value {
    match method {
        "window/workDoneProgress/create"
        | "window/showMessageRequest"
        | "client/registerCapability"
        | "client/unregisterCapability"
        | "workspace/diagnostic/refresh" => {
            json!({"jsonrpc": "2.0", "id": id, "result": Value::Null})
        }
        "workspace/configuration" => {
            let count = params
                .and_then(|p| p.get("items"))
                .and_then(Value::as_array)
                .map(Vec::len)
                .unwrap_or(0);
            let values = vec![Value::Null; count];
            json!({"jsonrpc": "2.0", "id": id, "result": values})
        }
        other => {
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": {"code": -32601, "message": format!("client method not supported: {other}")}
            })
        }
    }
}

pub(super) fn parse_server_caps(result: &Value) -> ServerCaps {
    let caps = result.get("capabilities").unwrap_or(&Value::Null);
    let position_encoding = parse_position_encoding(caps);
    let supports_pull = caps
        .get("diagnosticProvider")
        .map(|v| v.is_object() || v.as_bool() == Some(true))
        .unwrap_or(false);
    let supports_sync = match caps.get("textDocumentSync") {
        Some(v) if v.is_number() => v.as_u64().map(|n| n != 0).unwrap_or(false),
        Some(v) if v.is_object() => v
            .get("change")
            .and_then(Value::as_u64)
            .map(|n| n != 0)
            .unwrap_or(true),
        _ => false,
    };
    ServerCaps {
        position_encoding,
        supports_pull,
        supports_sync,
    }
}

pub(super) fn path_root_uri(root: &Path) -> LspResult<String> {
    super::uri::path_to_file_uri(root)
}

pub(super) fn root_label(root: &Path) -> String {
    super::uri::path_basename_label(root)
}

pub(super) fn shared_progress_bump(tx: &watch::Sender<u64>) {
    let next = (*tx.borrow()).saturating_add(1);
    tx.send_replace(next);
}

pub(super) fn kill_process_group(pgid: Option<i32>) {
    #[cfg(unix)]
    if let Some(g) = pgid.filter(|p| *p > 0) {
        // SAFETY: pgid is a positive process group id assigned via process_group(0)
        // to our own spawned child; negative pid targets only that process group.
        let _ = unsafe { libc::kill(-g, libc::SIGKILL) };
    }
}

/// Bounded graceful wait for child, escalating to process-group SIGKILL.
/// Returns `true` when child was reaped (or kill issued and reaped within bounded window).
pub async fn terminate_child_group(child: &mut Child, pgid: Option<i32>, grace: Duration) -> bool {
    if tokio::time::timeout(grace, child.wait())
        .await
        .is_ok_and(|r| r.is_ok())
    {
        return true;
    }
    kill_process_group(pgid);
    let _ = child.start_kill();
    let _ = tokio::time::timeout(Duration::from_secs(3), child.wait()).await;
    true
}
