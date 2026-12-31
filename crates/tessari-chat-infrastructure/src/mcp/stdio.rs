//! MCP stdio transport client (process spawn, framing, handshake, teardown).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Map, Value};
use tokio::process::Child;
use tokio::sync::{mpsc, watch, Mutex};

use super::client::{parse_tools_page, shape_tool_call_result, McpToolCallOutcome, McpToolInfo};
use super::error::{McpError, McpResult};
use super::stdio_io::{fail_all_pending, PendingMap, StderrRing, TaskList};

pub(super) const CLIENT_NAME: &str = "tessari-chat";
pub(super) const CLIENT_VERSION: &str = "0.0.1";
pub(super) const SUPPORTED_MODERN: [&str; 1] = ["2026-07-28"];
pub(super) const SUPPORTED_LEGACY: [&str; 3] = ["2025-11-25", "2025-06-18", "2025-03-26"];
pub(super) const DEFAULT_LEGACY_INIT_VERSION: &str = "2025-11-25";
const MAX_LIST_PAGES: usize = 20;
const MAX_LIST_TOOLS: usize = 500;
pub(super) const CHANNEL_CAP: usize = 64;

/// Timeout budgets for stdio probe, init, catalog, execution and shutdown grace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StdioTimeouts {
    /// `server/discover` probe budget (production default 5s).
    pub probe: Duration,
    /// Legacy `initialize` budget (production default 10s).
    pub init: Duration,
    /// `tools/list` per-page budget (production default 15s).
    pub list: Duration,
    /// `tools/call` default budget (production default 60s).
    pub call: Duration,
    /// Grace per stage during close escalation (production default 2s).
    pub close_grace: Duration,
}

impl Default for StdioTimeouts {
    fn default() -> Self {
        Self {
            probe: Duration::from_millis(5_000),
            init: Duration::from_millis(10_000),
            list: Duration::from_millis(15_000),
            call: Duration::from_millis(60_000),
            close_grace: Duration::from_millis(2_000),
        }
    }
}

/// Spawn configuration for a stdio MCP child process.
#[derive(Clone)]
pub struct StdioSpawnSpec {
    /// Executable path/name (executed directly, never via a shell).
    pub command: String,
    /// Literal argv items (never shell-concatenated).
    pub args: Vec<String>,
    /// Working directory override.
    pub cwd: Option<String>,
    /// Explicit configured env (expanded at connect time, overrides base allowlist).
    pub env: BTreeMap<String, String>,
    /// Protocol era selector: `auto` | `legacy` | `2026-07-28`.
    pub protocol: String,
}

impl std::fmt::Debug for StdioSpawnSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StdioSpawnSpec")
            .field("command", &self.command)
            .field("args", &self.args)
            .field("cwd", &self.cwd)
            .field("env_keys", &self.env.keys().collect::<Vec<_>>())
            .field("protocol", &self.protocol)
            .finish()
    }
}

/// Allowlist of safe host environment keys passed to stdio child processes.
pub const SAFE_BASE_ENV_KEYS: [&str; 7] =
    ["PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "TMPDIR"];

/// Safe base env map from current process environment filtered by allowlist.
pub fn safe_base_env() -> BTreeMap<String, String> {
    std::env::vars()
        .filter(|(k, _)| SAFE_BASE_ENV_KEYS.contains(&k.as_str()))
        .collect()
}

#[derive(Debug, Clone)]
pub(super) enum McpEra {
    Modern { version: String },
    Legacy { version: String },
}

pub(super) struct StdioInner {
    pub(super) writer_tx: mpsc::Sender<Vec<u8>>,
    pub(super) pending: PendingMap,
    pub(super) next_id: AtomicU64,
    pub(super) close_tx: watch::Sender<bool>,
    pub(super) child: Arc<Mutex<Child>>,
    pub(super) pgid: Option<i32>,
    pub(super) era: std::sync::Mutex<McpEra>,
    pub(super) timeouts: StdioTimeouts,
    pub(super) closed: AtomicBool,
    pub(super) stderr: Arc<StderrRing>,
    pub(super) stderr_done_rx: watch::Receiver<bool>,
    pub(super) tasks: TaskList,
}

impl StdioInner {
    pub(super) fn signal_group(&self, sig: i32) {
        #[cfg(unix)]
        if let Some(pgid) = self.pgid {
            // SAFETY: libc::killpg sends signal to a process group id (no pointers/memory access).
            unsafe {
                libc::killpg(pgid, sig);
            }
        }
        #[cfg(not(unix))]
        let _ = sig;
    }

    pub(super) fn current_era(&self) -> McpEra {
        match self.era.lock() {
            Ok(g) => g.clone(),
            Err(e) => e.into_inner().clone(),
        }
    }

    pub(super) fn set_era(&self, era: McpEra) {
        match self.era.lock() {
            Ok(mut g) => *g = era,
            Err(e) => *e.into_inner() = era,
        }
    }

    pub(super) fn group_alive(&self) -> bool {
        #[cfg(unix)]
        if let Some(pgid) = self.pgid {
            // SAFETY: killpg with signal 0 performs an existence/permission check only (no signal sent).
            return unsafe { libc::killpg(pgid, 0) } == 0;
        }
        false
    }

    pub(super) async fn wait_child_exit(&self, budget: Duration) -> bool {
        let mut guard = self.child.lock().await;
        if let Ok(Some(_)) = guard.try_wait() {
            return true;
        }
        matches!(tokio::time::timeout(budget, guard.wait()).await, Ok(Ok(_)))
    }
}

impl Drop for StdioInner {
    fn drop(&mut self) {
        self.close_tx.send_replace(true);
        self.tasks.abort_all();
        if !self.closed.swap(true, Ordering::SeqCst) {
            self.signal_group(libc::SIGKILL);
        }
    }
}

/// A connected MCP stdio session (clonable handle over one child process group).
#[derive(Clone)]
pub struct StdioClient {
    pub(super) inner: Arc<StdioInner>,
}

impl StdioClient {
    pub(super) fn modern_meta_version(&self) -> Option<String> {
        match self.inner.current_era() {
            McpEra::Modern { version } => Some(version),
            McpEra::Legacy { .. } => None,
        }
    }

    /// Negotiated protocol version string.
    pub fn protocol_version(&self) -> String {
        match self.inner.current_era() {
            McpEra::Modern { version } | McpEra::Legacy { version } => version,
        }
    }

    /// Whether session negotiated a modern per-request-metadata era.
    pub fn is_modern(&self) -> bool {
        matches!(self.inner.current_era(), McpEra::Modern { .. })
    }

    /// Last <=1000 bytes of child stderr with secret values redacted.
    pub fn stderr_tail(&self) -> String {
        self.inner.stderr.tail_text()
    }

    /// Lists all tools with bounded pagination (max 20 pages and max 500 tools).
    pub async fn list_tools(&self) -> McpResult<Vec<McpToolInfo>> {
        let meta_ver = self.modern_meta_version();
        let mut tools: Vec<McpToolInfo> = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_LIST_PAGES {
            let mut p = Map::new();
            if let Some(c) = &cursor {
                p.insert("cursor".to_string(), Value::String(c.clone()));
            }
            let res = self
                .raw_request(
                    "tools/list",
                    Value::Object(p),
                    meta_ver.as_deref(),
                    self.inner.timeouts.list,
                    watch::channel(false).1,
                )
                .await?;
            let (mut page_tools, next) = parse_tools_page(&res)?;
            tools.append(&mut page_tools);
            if tools.len() >= MAX_LIST_TOOLS {
                tools.truncate(MAX_LIST_TOOLS);
                return Ok(tools);
            }
            match next {
                Some(n) if cursor.as_deref() != Some(n.as_str()) => cursor = Some(n),
                _ => break,
            }
        }
        Ok(tools)
    }

    /// Calls a tool by original server tool name (`isError` returned in outcome, MRTR refused).
    pub async fn call_tool(
        &self,
        name: &str,
        arguments: Value,
        timeout_budget: Option<Duration>,
        cancel: watch::Receiver<bool>,
    ) -> McpResult<McpToolCallOutcome> {
        let mut p = Map::new();
        p.insert("name".to_string(), Value::String(name.to_string()));
        if !arguments.is_null() {
            // `arguments` is an arbitrary caller schema JSON value (M31 dynamic allowance).
            p.insert("arguments".to_string(), arguments);
        }
        let budget = timeout_budget.unwrap_or(self.inner.timeouts.call);
        let meta_ver = self.modern_meta_version();
        let res = self
            .raw_request(
                "tools/call",
                Value::Object(p),
                meta_ver.as_deref(),
                budget,
                cancel,
            )
            .await?;
        shape_tool_call_result(&res)
    }

    /// Graceful shutdown: close stdin -> grace -> process-group SIGTERM -> grace ->
    /// process-group SIGKILL -> reap child. Idempotent; never leaves grandchildren.
    pub async fn close(&self) -> McpResult<()> {
        if self.inner.closed.swap(true, Ordering::SeqCst) {
            return Ok(());
        }
        self.inner.close_tx.send_replace(true);
        // Remove any still-pending oneshots so callers wake immediately with Closed.
        fail_all_pending(&self.inner.pending, McpError::Closed).await;

        let grace = self.inner.timeouts.close_grace;
        let _ = self.inner.wait_child_exit(grace).await;
        // Leader exiting on stdin EOF does NOT mean process-group grandchildren exited:
        // always signal and verify the whole private process group is gone.
        if self.inner.group_alive() {
            self.inner.signal_group(libc::SIGTERM);
            let mut iv = tokio::time::interval(Duration::from_millis(15));
            let _ = tokio::time::timeout(grace, async {
                while self.inner.group_alive() {
                    iv.tick().await;
                }
            })
            .await;
        }
        if self.inner.group_alive() {
            self.inner.signal_group(libc::SIGKILL);
        }
        let _ = self.inner.wait_child_exit(Duration::from_secs(5)).await;
        self.inner.tasks.abort_all();
        Ok(())
    }
}
