//! In-memory MCP session manager, healthcheck orchestration and OAuth token lifecycle.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex as StdMutex};

use tessari_chat_infrastructure::mcp::client::McpToolInfo;
use tessari_chat_infrastructure::mcp::error::McpResult;
use tessari_chat_infrastructure::mcp::oauth::OAuthClient;
use tessari_chat_infrastructure::mcp::session::McpConnection;
use tessari_chat_infrastructure::mcp::stdio::StdioTimeouts;
use tessari_chat_storage::mcp_servers::{McpServerRecord, McpServersService};

#[path = "mcp_manager_connect.rs"]
mod connect;

type SessionMap = HashMap<String, Arc<McpConnection>>;

/// In-memory health state for one MCP server (not persisted in DB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpHealthState {
    Disabled,
    Connecting,
    Connected,
    NeedsAuth,
    Failed,
}

/// Health snapshot for one MCP server (text status never color-only; non-secret detail only).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpServerHealth {
    pub server_id: String,
    pub server_name: String,
    pub state: McpHealthState,
    pub tool_count: usize,
    pub latency_ms: u64,
    pub detail: String,
    pub updated_at_ms: u64,
}

impl McpServerHealth {
    /// Exact short status label (`Connected` | `Needs auth` | `Failed` | `Disabled` | `Connecting`).
    pub fn label(&self) -> &'static str {
        match self.state {
            McpHealthState::Connected => "Connected",
            McpHealthState::NeedsAuth => "Needs auth",
            McpHealthState::Failed => "Failed",
            McpHealthState::Disabled => "Disabled",
            McpHealthState::Connecting => "Connecting",
        }
    }

    /// Non-color status line (e.g. `Connected (3 tools, 12 ms)`).
    pub fn status_line(&self) -> String {
        match self.state {
            McpHealthState::Connected => format!(
                "Connected ({} tools, {} ms)",
                self.tool_count, self.latency_ms
            ),
            McpHealthState::NeedsAuth => "Needs auth".to_string(),
            McpHealthState::Failed => format!("Failed: {}", self.detail),
            McpHealthState::Disabled => "Disabled".to_string(),
            McpHealthState::Connecting => "Connecting".to_string(),
        }
    }
}

/// Owns live `McpConnection` sessions and in-memory health states; DB holds configs and OAuth tokens only.
pub struct McpManager {
    pub(super) servers: McpServersService,
    pub(super) oauth: OAuthClient,
    pub(super) timeouts: StdioTimeouts,
    pub(super) extra_bin_dirs: Vec<std::path::PathBuf>,
    // bgv-allow(shared-map-lock): short sync health snapshot insert/remove, never held across .await
    pub(super) health: StdMutex<HashMap<String, McpServerHealth>>,
    // bgv-allow(shared-map-lock): short sync live-session map clone/take, guard dropped before close .await
    pub(super) sessions: StdMutex<SessionMap>,
    // bgv-allow(shared-map-lock): short sync tools cache insert/remove on session lifecycle, never held across .await
    pub(super) tool_cache: StdMutex<HashMap<String, Vec<McpToolInfo>>>,
}

impl std::fmt::Debug for McpManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpManager").finish()
    }
}

impl McpManager {
    pub fn new(servers: McpServersService) -> Self {
        Self {
            servers,
            oauth: OAuthClient::new(),
            timeouts: StdioTimeouts::default(),
            extra_bin_dirs: tessari_chat_infrastructure::mcp::stdio_env::default_mcp_extra_bin_dirs(
            ),
            health: StdMutex::new(HashMap::new()),
            sessions: StdMutex::new(HashMap::new()),
            tool_cache: StdMutex::new(HashMap::new()),
        }
    }

    pub fn with_oauth_client(mut self, oauth: OAuthClient) -> Self {
        self.oauth = oauth;
        self
    }

    pub fn cached_tool_names_for_server(&self, server_id: &str) -> Vec<String> {
        let mut names: Vec<String> = self
            .tool_cache
            .lock()
            .ok()
            .and_then(|m| m.get(server_id).cloned())
            .unwrap_or_default()
            .into_iter()
            .map(|t| t.name)
            .collect();
        names.sort();
        names
    }

    pub fn with_timeouts(mut self, timeouts: StdioTimeouts) -> Self {
        self.timeouts = timeouts;
        self
    }

    pub fn with_extra_bin_dirs(mut self, dirs: Vec<std::path::PathBuf>) -> Self {
        self.extra_bin_dirs = dirs;
        self
    }

    pub fn get_health(&self, server_id: &str) -> Option<McpServerHealth> {
        self.health
            .lock()
            .ok()
            .and_then(|g| g.get(server_id).cloned())
    }

    /// Health snapshots keyed by server `id` (`BTreeMap` deterministic iteration).
    pub fn list_health(&self) -> BTreeMap<String, McpServerHealth> {
        match self.health.lock() {
            Ok(g) => g.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
            Err(e) => e
                .into_inner()
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        }
    }

    pub(super) fn set_health(&self, h: McpServerHealth) {
        if let Ok(mut g) = self.health.lock() {
            g.insert(h.server_id.clone(), h);
        }
    }

    pub(super) fn remove_health(&self, id: &str) {
        if let Ok(mut g) = self.health.lock() {
            g.remove(id);
        }
    }

    pub(super) async fn find_record(&self, id: &str) -> McpResult<McpServerRecord> {
        let rec = self.servers.get_record(id).await.map_err(|_| {
            tessari_chat_infrastructure::mcp::error::McpError::Transport {
                reason: "failed to read MCP server config".to_string(),
            }
        })?;
        rec.ok_or_else(
            || tessari_chat_infrastructure::mcp::error::McpError::InvalidParameter {
                reason: "MCP server not found".to_string(),
            },
        )
    }

    pub(super) fn take_session(&self, id: &str) -> Option<Arc<McpConnection>> {
        self.sessions.lock().ok().and_then(|mut g| g.remove(id))
    }

    pub(super) fn get_session(&self, id: &str) -> Option<Arc<McpConnection>> {
        self.sessions.lock().ok().and_then(|g| g.get(id).cloned())
    }

    pub(super) fn put_session(
        &self,
        id: &str,
        conn: Arc<McpConnection>,
    ) -> Option<Arc<McpConnection>> {
        self.sessions
            .lock()
            .ok()
            .and_then(|mut g| g.insert(id.to_string(), conn))
    }

    /// Closes live session for server (reaps stdio child process group), never blocks holding map lock.
    pub(super) async fn close_live_session(&self, id: &str) {
        if let Ok(mut g) = self.tool_cache.lock() {
            g.remove(id);
        }
        if let Some(conn) = self.take_session(id) {
            let _ = conn.close().await;
        }
    }

    /// Sets `enabled` flag in DB and closes (disable) or connects (enable) the live session.
    pub async fn set_enabled(&self, server_id: &str, enabled: bool) -> McpResult<McpServerHealth> {
        if !enabled {
            self.close_live_session(server_id).await;
        }
        let rec = self.find_record(server_id).await?;
        let mut draft = rec.to_draft();
        draft.enabled = enabled;
        self.servers.update(server_id, draft).await.map_err(|_| {
            tessari_chat_infrastructure::mcp::error::McpError::Transport {
                reason: "failed to update MCP server enabled flag".to_string(),
            }
        })?;
        if enabled {
            Ok(self.run_healthcheck(&rec).await)
        } else {
            let h = self.base_health(&rec, McpHealthState::Disabled, String::new());
            self.set_health(h.clone());
            Ok(h)
        }
    }

    /// Closes live session without changing DB `enabled` flag and resets health text.
    pub async fn close_server_session(&self, server_id: &str) -> McpResult<()> {
        self.close_live_session(server_id).await;
        if let Ok(rec) = self.find_record(server_id).await {
            let h = self.base_health(&rec, McpHealthState::Disabled, String::new());
            self.set_health(h);
        }
        Ok(())
    }

    pub async fn disable(&self, server_id: &str) -> McpResult<McpServerHealth> {
        self.set_enabled(server_id, false).await
    }

    pub async fn remove_server(&self, server_id: &str) -> McpResult<()> {
        self.close_live_session(server_id).await;
        self.servers.delete(server_id).await.map_err(|_| {
            tessari_chat_infrastructure::mcp::error::McpError::Transport {
                reason: "failed to delete MCP server".to_string(),
            }
        })?;
        self.remove_health(server_id);
        Ok(())
    }

    /// Interactive OAuth 2.1 sign-in: opens URL ONLY via caller-provided closure (never in tests unless closure does).
    pub async fn sign_in_oauth<F>(
        &self,
        server_id: &str,
        open_browser: F,
    ) -> McpResult<McpServerHealth>
    where
        F: FnOnce(&str) + Send,
    {
        let rec = self.find_record(server_id).await?;
        let url = rec.url.clone().ok_or_else(|| {
            tessari_chat_infrastructure::mcp::error::McpError::InvalidParameter {
                reason: "OAuth sign-in requires an HTTP server URL".to_string(),
            }
        })?;
        let flow = self
            .oauth
            .start_authorization(
                &url,
                &rec.oauth_config,
                None,
                rec.oauth_config.scope.as_deref(),
            )
            .await?;
        open_browser(flow.auth_url());
        let tokens = flow
            .complete_via_listener(std::time::Duration::from_secs(120))
            .await?;
        self.servers
            .set_oauth_tokens(server_id, Some(tokens))
            .await
            .map_err(
                |_| tessari_chat_infrastructure::mcp::error::McpError::Transport {
                    reason: "failed to persist OAuth tokens".to_string(),
                },
            )?;
        Ok(self.run_healthcheck(&rec).await)
    }

    /// Discovered tools of servers that are both DB `enabled` and currently `Connected` (deterministic order).
    pub async fn connected_tools_snapshot(&self) -> Vec<crate::mcp_tools::McpToolSource> {
        let records = self.servers.list_records().await.unwrap_or_default();
        let health = self.list_health();
        let cached: HashMap<String, Vec<McpToolInfo>> = match self.tool_cache.lock() {
            Ok(g) => g.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
            Err(e) => e
                .into_inner()
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        };
        let mut out: Vec<crate::mcp_tools::McpToolSource> = Vec::new();
        for rec in records {
            if !rec.enabled {
                continue;
            }
            let connected = health
                .get(&rec.id)
                .map(|h| h.state == McpHealthState::Connected)
                .unwrap_or(false);
            if !connected {
                continue;
            }
            out.push(crate::mcp_tools::McpToolSource {
                server_id: rec.id.clone(),
                server_name: rec.name.clone(),
                tools: cached.get(&rec.id).cloned().unwrap_or_default(),
            });
        }
        out.sort_by(|a, b| {
            a.server_name
                .cmp(&b.server_name)
                .then(a.server_id.cmp(&b.server_id))
        });
        out
    }

    /// Closes all live sessions and marks tracked health entries Disabled (DB `enabled` flags unchanged).
    pub async fn shutdown(&self) -> McpResult<()> {
        let conns: Vec<Arc<McpConnection>> = match self.sessions.lock() {
            Ok(mut g) => g.drain().map(|(_, v)| v).collect(),
            Err(e) => e.into_inner().drain().map(|(_, v)| v).collect(),
        };
        for c in conns {
            let _ = c.close().await;
        }
        if let Ok(mut g) = self.tool_cache.lock() {
            g.clear();
        }
        if let Ok(mut g) = self.health.lock() {
            for h in g.values_mut() {
                h.state = McpHealthState::Disabled;
                h.detail.clear();
            }
        }
        Ok(())
    }
}
