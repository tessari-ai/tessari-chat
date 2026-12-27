//! Connection building, bounded healthcheck probes and OAuth 401 refresh orchestration.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::Value;
use tessari_chat_infrastructure::mcp::client::{redact_secret_text, McpToolCallOutcome};
use tessari_chat_infrastructure::mcp::config::expand_string_template;
use tessari_chat_infrastructure::mcp::error::{McpError, McpResult};
use tessari_chat_infrastructure::mcp::http::{HttpClient, HttpConnectSpec, HttpTimeouts};
use tessari_chat_infrastructure::mcp::oauth::is_allowed_oauth_url;
use tessari_chat_infrastructure::mcp::oauth_pkce::canonical_resource_uri;
use tessari_chat_infrastructure::mcp::session::McpConnection;
use tessari_chat_infrastructure::mcp::stdio::{safe_base_env, StdioClient, StdioSpawnSpec};
use tessari_chat_storage::mcp_servers::McpServerRecord;
use tessari_chat_types::{McpAuthMode, McpTransport};
use tokio::sync::watch;

use super::{McpHealthState, McpManager, McpServerHealth};

struct AttemptSuccess {
    conn: McpConnection,
    tool_count: usize,
    tools: Vec<tessari_chat_infrastructure::mcp::client::McpToolInfo>,
    latency_ms: u64,
}

struct AttemptFailure {
    err: McpError,
    secrets: Vec<String>,
    stderr_tail: Option<String>,
}

pub(super) fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| u64::try_from(d.as_millis()).ok())
        .unwrap_or(0)
}

fn ms_u64(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

fn tail_chars(s: &str, max: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    let start = chars.len().saturating_sub(max);
    chars[start..].iter().collect()
}

impl McpManager {
    pub(super) fn base_health(
        &self,
        rec: &McpServerRecord,
        state: McpHealthState,
        detail: String,
    ) -> McpServerHealth {
        McpServerHealth {
            server_id: rec.id.clone(),
            server_name: rec.name.clone(),
            state,
            tool_count: 0,
            latency_ms: 0,
            detail,
            updated_at_ms: now_ms(),
        }
    }

    fn secret_values(
        &self,
        rec: &McpServerRecord,
        tokens_access: Option<&str>,
        tokens_refresh: Option<&str>,
    ) -> Vec<String> {
        let mut out: Vec<String> = rec
            .env
            .values()
            .chain(rec.headers.values())
            .filter(|v| v.chars().count() >= 4)
            .cloned()
            .collect();
        if let Some(t) = tokens_access {
            out.push(t.to_string());
        }
        if let Some(t) = tokens_refresh {
            out.push(t.to_string());
        }
        out
    }

    async fn build_connection(&self, rec: &McpServerRecord) -> McpResult<McpConnection> {
        let url_or_empty = rec.url.clone().unwrap_or_default();
        match rec.transport {
            McpTransport::Stdio => {
                let base_env = safe_base_env();
                let raw_command = rec.command.clone().unwrap_or_default();
                let (command, child_env) =
                    tessari_chat_infrastructure::mcp::stdio_env::mcp_stdio_env_and_command(
                        &raw_command,
                        &base_env,
                        &self.extra_bin_dirs,
                    );
                let sp = StdioSpawnSpec {
                    command,
                    args: rec.args.clone(),
                    cwd: rec.cwd.clone(),
                    env: rec.env.clone(),
                    protocol: rec.protocol.clone(),
                };
                let c = StdioClient::connect(sp, self.timeouts, child_env).await?;
                Ok(McpConnection::Stdio(Arc::new(c)))
            }
            McpTransport::Http => {
                let mut headers: BTreeMap<String, String> = rec
                    .headers
                    .iter()
                    .map(|(k, v)| {
                        (
                            k.clone(),
                            expand_string_template(v, &|name| std::env::var(name).ok(), true),
                        )
                    })
                    .collect();
                let tokens = self.servers.get_oauth_tokens(&rec.id).await.ok().flatten();
                let mut t_access = None;
                let mut t_refresh = None;
                if rec.auth_mode == McpAuthMode::OAuth {
                    if let Some(t) = &tokens {
                        let server_canonical =
                            canonical_resource_uri(&url_or_empty).unwrap_or_default();
                        if !server_canonical.is_empty() && t.resource == server_canonical {
                            headers.retain(|k, _| !k.eq_ignore_ascii_case("authorization"));
                            headers.insert(
                                "Authorization".to_string(),
                                format!("Bearer {}", t.access_token),
                            );
                            t_access = Some(t.access_token.clone());
                            if let Some(rt) = &t.refresh_token {
                                t_refresh = Some(rt.clone());
                            }
                        }
                    }
                }
                let secrets = self.secret_values(rec, t_access.as_deref(), t_refresh.as_deref());
                let ht = HttpTimeouts {
                    request: self.timeouts.list.max(self.timeouts.probe),
                    list: self.timeouts.list,
                    call: self.timeouts.call,
                };
                let c = HttpClient::connect(
                    HttpConnectSpec {
                        url: url_or_empty,
                        headers,
                        secrets: secrets.clone(),
                        protocol: rec.protocol.clone(),
                    },
                    ht,
                )
                .await?;
                Ok(McpConnection::Http(Arc::new(c)))
            }
        }
    }

    async fn try_once(&self, rec: &McpServerRecord) -> Result<AttemptSuccess, AttemptFailure> {
        let start = Instant::now();
        let conn = match self.build_connection(rec).await {
            Ok(v) => v,
            Err(e) => {
                return Err(AttemptFailure {
                    err: e,
                    secrets: self.secret_values(rec, None, None),
                    stderr_tail: None,
                });
            }
        };
        match conn.list_tools().await {
            Ok(tools) => {
                let tool_count = tools.len();
                Ok(AttemptSuccess {
                    conn,
                    tool_count,
                    tools,
                    latency_ms: ms_u64(start.elapsed()),
                })
            }
            Err(e) => {
                let tail = match &conn {
                    McpConnection::Stdio(c) => Some(c.stderr_tail()),
                    McpConnection::Http(_) => None,
                };
                let _ = conn.close().await;
                let all_secrets = self.secret_values(rec, None, None);
                Err(AttemptFailure {
                    err: e,
                    secrets: all_secrets,
                    stderr_tail: tail,
                })
            }
        }
    }

    /// Runs bounded era probe/handshake + `tools/list` and updates in-memory health; never flips `enabled` in DB.
    pub async fn healthcheck(&self, server_id: &str) -> McpResult<McpServerHealth> {
        let rec = self.find_record(server_id).await?;
        Ok(self.run_healthcheck(&rec).await)
    }

    pub async fn healthcheck_by_name(&self, name: &str) -> McpResult<McpServerHealth> {
        let recs = self
            .servers
            .list_records()
            .await
            .map_err(|_| McpError::Transport {
                reason: "failed to list MCP servers".to_string(),
            })?;
        let rec = recs.into_iter().find(|r| r.name == name).ok_or_else(|| {
            McpError::InvalidParameter {
                reason: "MCP server with that name not found".to_string(),
            }
        })?;
        Ok(self.run_healthcheck(&rec).await)
    }

    pub async fn connect_enabled(&self) -> McpResult<Vec<McpServerHealth>> {
        let recs = self
            .servers
            .list_records()
            .await
            .map_err(|_| McpError::Transport {
                reason: "failed to list MCP servers".to_string(),
            })?;
        let mut out = Vec::new();
        for rec in recs {
            if rec.enabled {
                out.push(self.run_healthcheck(&rec).await);
            } else {
                self.close_live_session(&rec.id).await;
                let h = self.base_health(&rec, McpHealthState::Disabled, String::new());
                self.set_health(h);
            }
        }
        Ok(out)
    }

    pub(super) async fn run_healthcheck(&self, rec: &McpServerRecord) -> McpServerHealth {
        let connecting =
            self.base_health(rec, McpHealthState::Connecting, "connecting".to_string());
        self.set_health(connecting);

        let mut can_refresh = true;
        loop {
            match self.try_once(rec).await {
                Ok(AttemptSuccess {
                    conn,
                    tool_count,
                    tools,
                    latency_ms,
                }) => {
                    if let Ok(mut g) = self.tool_cache.lock() {
                        g.insert(rec.id.clone(), tools);
                    }
                    let h = McpServerHealth {
                        server_id: rec.id.clone(),
                        server_name: rec.name.clone(),
                        state: McpHealthState::Connected,
                        tool_count,
                        latency_ms,
                        detail: format!("{tool_count} tools in {latency_ms} ms"),
                        updated_at_ms: now_ms(),
                    };
                    let old = self.put_session(&rec.id, Arc::new(conn));
                    self.set_health(h.clone());
                    if let Some(prev) = old {
                        // A replaced session's inner handle differs from the new one; close old session cleanly.
                        let _ = prev.close().await;
                    }
                    return h;
                }
                Err(fail) => {
                    let e = fail.err;
                    if let McpError::AuthRequired { .. } = &e {
                        if rec.auth_mode == McpAuthMode::OAuth {
                            if can_refresh {
                                can_refresh = false;
                                if let Some(next_h) = self.try_refresh_tokens(rec).await {
                                    if next_h {
                                        continue;
                                    } else {
                                        let h = self.base_health(
                                            rec,
                                            McpHealthState::NeedsAuth,
                                            "OAuth token refresh rejected; sign-in required"
                                                .to_string(),
                                        );
                                        self.set_health(h.clone());
                                        return h;
                                    }
                                }
                            }
                            let h = self.base_health(
                                rec,
                                McpHealthState::NeedsAuth,
                                "OAuth sign-in required".to_string(),
                            );
                            self.set_health(h.clone());
                            return h;
                        }
                        let has_static_auth = rec
                            .headers
                            .keys()
                            .any(|k| k.eq_ignore_ascii_case("authorization"));
                        if has_static_auth {
                            let h = self.base_health(
                                rec,
                                McpHealthState::Failed,
                                "static Authorization header rejected by server (HTTP 401/403)"
                                    .to_string(),
                            );
                            self.set_health(h.clone());
                            return h;
                        }
                        let h = self.base_health(
                            rec,
                            McpHealthState::NeedsAuth,
                            "authentication required by server".to_string(),
                        );
                        self.set_health(h.clone());
                        return h;
                    }
                    let detail = match &e {
                        McpError::Timeout { timeout_ms, .. } => {
                            format!("handshake timed out after {timeout_ms} ms")
                        }
                        _ => {
                            let mut base = redact_secret_text(&e.to_string(), &fail.secrets);
                            if let Some(t) = fail
                                .stderr_tail
                                .as_deref()
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                            {
                                let clean = tail_chars(&redact_secret_text(t, &fail.secrets), 140);
                                base.push_str(" | ");
                                base.push_str(&clean);
                            }
                            base
                        }
                    };
                    let safe_detail: String = detail.chars().take(300).collect();
                    let h = self.base_health(rec, McpHealthState::Failed, safe_detail);
                    self.set_health(h.clone());
                    return h;
                }
            }
        }
    }

    async fn try_refresh_tokens(&self, rec: &McpServerRecord) -> Option<bool> {
        let url = rec.url.as_deref()?;
        let server_canonical = canonical_resource_uri(url).ok()?;
        let tokens = self
            .servers
            .get_oauth_tokens(&rec.id)
            .await
            .ok()
            .flatten()?;
        if tokens
            .refresh_token
            .as_deref()
            .map(str::is_empty)
            .unwrap_or(true)
        {
            return None;
        }
        if tokens.resource.is_empty() || tokens.resource != server_canonical {
            return None;
        }
        if !is_allowed_oauth_url(&tokens.issuer, true) {
            return Some(false);
        }
        match self
            .oauth
            .refresh_tokens(&tokens, url, &rec.oauth_config)
            .await
        {
            Ok(new_tokens) => {
                let ok = self
                    .servers
                    .set_oauth_tokens(&rec.id, Some(new_tokens))
                    .await
                    .is_ok();
                Some(ok)
            }
            Err(_) => Some(false),
        }
    }

    pub async fn call_tool_by_route(
        &self,
        server_name: &str,
        tool_name: &str,
        arguments: Value,
        timeout_budget: Option<Duration>,
        cancel: watch::Receiver<bool>,
    ) -> McpResult<McpToolCallOutcome> {
        let recs = self
            .servers
            .list_records()
            .await
            .map_err(|_| McpError::Transport {
                reason: "failed to list MCP servers".to_string(),
            })?;
        let rec = recs
            .into_iter()
            .find(|r| r.name == server_name)
            .ok_or_else(|| McpError::InvalidParameter {
                reason: "MCP server with that name not found".to_string(),
            })?;
        if !rec.enabled {
            return Err(McpError::InvalidParameter {
                reason: "MCP server is disabled".to_string(),
            });
        }
        let session = match self.get_session(&rec.id) {
            Some(s) => s,
            None => {
                let h = self.run_healthcheck(&rec).await;
                if h.state != McpHealthState::Connected {
                    return Err(McpError::Transport {
                        reason: format!("MCP server not connected ({})", h.label()),
                    });
                }
                self.get_session(&rec.id).ok_or(McpError::Closed)?
            }
        };
        let effective_budget = timeout_budget.or(rec.timeout_ms.map(Duration::from_millis));
        session
            .call_tool(tool_name, arguments, effective_budget, cancel)
            .await
    }
}
