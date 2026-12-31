//! MCP stdio era negotiation, child process spawn and JSON-RPC request plumbing.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Map, Value};
use tokio::process::Command;
use tokio::sync::{mpsc, oneshot, watch, Mutex};

use super::config::expand_string_template;
use super::error::{McpError, McpResult};
use super::jsonrpc::{encode_line, merge_modern_meta, OutboundNotification, OutboundRequest};
use super::stdio::{
    McpEra, StdioClient, StdioInner, StdioSpawnSpec, StdioTimeouts, CHANNEL_CAP, CLIENT_NAME,
    CLIENT_VERSION, DEFAULT_LEGACY_INIT_VERSION, SAFE_BASE_ENV_KEYS, SUPPORTED_LEGACY,
    SUPPORTED_MODERN,
};
use super::stdio_io::{
    duration_ms_u64, run_reader, run_stderr, run_writer, PendingMap, StderrRing, TaskList,
};

impl StdioClient {
    /// Spawns the stdio child with scrubbed base env, starts IO pump tasks and performs
    /// era negotiation (`auto` modern `server/discover` probe with spec fallback matrix).
    pub async fn connect(
        spec: StdioSpawnSpec,
        timeouts: StdioTimeouts,
        base_env: BTreeMap<String, String>,
    ) -> McpResult<Self> {
        if !matches!(spec.protocol.as_str(), "auto" | "legacy" | "2026-07-28") {
            return Err(McpError::InvalidParameter {
                reason: "protocol must be auto, legacy or 2026-07-28".to_string(),
            });
        }
        let expanded_env: BTreeMap<String, String> = spec
            .env
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    expand_string_template(v, &|name| std::env::var(name).ok(), false),
                )
            })
            .collect();
        let mut resolved_spec = spec.clone();
        resolved_spec.env = expanded_env;
        let secrets: Vec<String> = resolved_spec
            .env
            .values()
            .filter(|v| v.chars().count() >= 4)
            .cloned()
            .collect();

        let client = Self::spawn_io(&resolved_spec, timeouts, &base_env, &secrets).await?;

        match spec.protocol.as_str() {
            "legacy" => {
                if let Err(e) = client.legacy_initialize().await {
                    client.close().await.ok();
                    return Err(e);
                }
                Ok(client)
            }
            "2026-07-28" => match client.modern_discover("2026-07-28").await {
                Ok(version) => {
                    client.inner.set_era(McpEra::Modern { version });
                    Ok(client)
                }
                Err(e) => {
                    client.close().await.ok();
                    Err(e)
                }
            },
            _ => {
                client
                    .connect_auto(resolved_spec, base_env, secrets, timeouts)
                    .await
            }
        }
    }

    async fn connect_auto(
        self,
        resolved_spec: StdioSpawnSpec,
        base_env: BTreeMap<String, String>,
        secrets: Vec<String>,
        timeouts: StdioTimeouts,
    ) -> McpResult<Self> {
        let probe = self
            .raw_request(
                "server/discover",
                Value::Object(Map::new()),
                Some("2026-07-28"),
                timeouts.probe,
                watch::channel(false).1,
            )
            .await;
        match probe {
            Ok(result) => {
                let versions: Vec<String> =
                    match result.get("supportedVersions").and_then(Value::as_array) {
                        Some(arr) => arr
                            .iter()
                            .filter_map(Value::as_str)
                            .map(str::to_string)
                            .collect(),
                        None => {
                            self.close().await.ok();
                            return Err(McpError::Protocol {
                                reason: "DiscoverResult missing supportedVersions array"
                                    .to_string(),
                            });
                        }
                    };
                match pick_mutual_modern(&versions) {
                    Some(ver) => {
                        self.inner.set_era(McpEra::Modern { version: ver });
                        Ok(self)
                    }
                    None => {
                        self.close().await.ok();
                        Err(McpError::UnsupportedProtocolVersion {
                            supported: versions,
                        })
                    }
                }
            }
            Err(McpError::Rpc {
                code: -32022,
                supported_versions,
                ..
            }) => {
                // Recognized modern UnsupportedProtocolVersionError: server is modern, NEVER initialize.
                if supported_versions
                    .iter()
                    .any(|s| SUPPORTED_MODERN.contains(&s.as_str()))
                {
                    let ver = "2026-07-28".to_string();
                    match self.modern_discover(&ver).await {
                        Ok(negotiated) => {
                            self.inner.set_era(McpEra::Modern {
                                version: negotiated,
                            });
                            Ok(self)
                        }
                        Err(e) => {
                            self.close().await.ok();
                            Err(e)
                        }
                    }
                } else {
                    self.close().await.ok();
                    Err(McpError::UnsupportedProtocolVersion {
                        supported: supported_versions,
                    })
                }
            }
            Err(e) => {
                // Any other error (`-32601`, `-32602`, etc.) or timeout -> legacy initialize.
                if matches!(e, McpError::ProcessExited | McpError::Closed) {
                    self.close().await.ok();
                    return self
                        .respawn_legacy(resolved_spec, base_env, secrets, timeouts)
                        .await;
                }
                match self.legacy_initialize().await {
                    Ok(()) => Ok(self),
                    Err(McpError::ProcessExited | McpError::Closed) => {
                        self.close().await.ok();
                        self.respawn_legacy(resolved_spec, base_env, secrets, timeouts)
                            .await
                    }
                    Err(le) => {
                        self.close().await.ok();
                        Err(le)
                    }
                }
            }
        }
    }

    async fn respawn_legacy(
        self,
        spec: StdioSpawnSpec,
        base_env: BTreeMap<String, String>,
        secrets: Vec<String>,
        timeouts: StdioTimeouts,
    ) -> McpResult<Self> {
        let fresh = Self::spawn_io(&spec, timeouts, &base_env, &secrets).await?;
        if let Err(e) = fresh.legacy_initialize().await {
            fresh.close().await.ok();
            return Err(e);
        }
        Ok(fresh)
    }

    async fn spawn_io(
        spec: &StdioSpawnSpec,
        timeouts: StdioTimeouts,
        base_env: &BTreeMap<String, String>,
        secrets: &[String],
    ) -> McpResult<Self> {
        let mut cmd = Command::new(&spec.command);
        cmd.args(&spec.args)
            .env_clear()
            .envs(
                base_env
                    .iter()
                    .filter(|(k, _)| SAFE_BASE_ENV_KEYS.contains(&k.as_str())),
            )
            .envs(&spec.env)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);
        if let Some(cwd) = &spec.cwd {
            if !cwd.trim().is_empty() {
                cmd.current_dir(cwd);
            }
        }
        #[cfg(unix)]
        cmd.process_group(0);

        let mut child = cmd.spawn().map_err(|e| McpError::Spawn {
            reason: e.to_string(),
        })?;
        let pid = child.id().ok_or(McpError::ProcessExited)?;
        let stdin = child.stdin.take().ok_or(McpError::ProcessExited)?;
        let stdout = child.stdout.take().ok_or(McpError::ProcessExited)?;
        let stderr = child.stderr.take().ok_or(McpError::ProcessExited)?;
        let pgid = i32::try_from(pid).ok();

        let (writer_tx, writer_rx) = mpsc::channel::<Vec<u8>>(CHANNEL_CAP);
        let (close_tx, close_rx) = watch::channel(false);
        let pending: PendingMap = Arc::new(Mutex::new(std::collections::HashMap::new()));
        let stderr_ring = Arc::new(StderrRing::new(secrets.to_vec()));
        let (stderr_done_tx, stderr_done_rx) = watch::channel(false);

        let inner = Arc::new(StdioInner {
            writer_tx,
            pending: Arc::clone(&pending),
            next_id: AtomicU64::new(1),
            close_tx: close_tx.clone(),
            child: Arc::new(Mutex::new(child)),
            pgid,
            era: std::sync::Mutex::new(McpEra::Legacy {
                version: DEFAULT_LEGACY_INIT_VERSION.to_string(),
            }),
            timeouts,
            closed: AtomicBool::new(false),
            stderr: Arc::clone(&stderr_ring),
            stderr_done_rx,
            tasks: TaskList::new(),
        });

        inner
            .tasks
            .push(tokio::spawn(run_writer(stdin, writer_rx, close_rx.clone())));
        inner.tasks.push(tokio::spawn(run_reader(
            stdout,
            Arc::clone(&pending),
            secrets.to_vec(),
            close_tx.clone(),
            close_rx.clone(),
        )));
        inner.tasks.push(tokio::spawn(run_stderr(
            stderr,
            stderr_ring,
            close_rx,
            stderr_done_tx,
        )));
        Ok(Self { inner })
    }

    async fn fail_with_stderr_drained(&self, err: McpError) -> McpError {
        if matches!(err, McpError::ProcessExited | McpError::Closed) {
            self.inner.close_tx.send_replace(true);
            let mut done_rx = self.inner.stderr_done_rx.clone();
            if !*done_rx.borrow_and_update() {
                let wait = async {
                    loop {
                        let finished = *done_rx.borrow_and_update();
                        if finished {
                            break;
                        }
                        if done_rx.changed().await.is_err() {
                            break;
                        }
                    }
                };
                let _ = tokio::time::timeout(Duration::from_millis(250), wait).await;
            }
        }
        err
    }

    pub(super) async fn raw_request(
        &self,
        method: &str,
        params: Value,
        meta_version: Option<&str>,
        budget: Duration,
        cancel: watch::Receiver<bool>,
    ) -> McpResult<Value> {
        if self.inner.closed.load(Ordering::SeqCst) {
            return Err(McpError::Closed);
        }
        let id = self.inner.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        {
            let mut g = self.inner.pending.lock().await;
            g.insert(id, tx);
        }
        let final_params = match meta_version {
            Some(ver) => merge_modern_meta(params, ver, CLIENT_NAME, CLIENT_VERSION),
            None => params,
        };
        let line = match encode_line(&OutboundRequest {
            jsonrpc: "2.0",
            id,
            method,
            params: final_params,
        }) {
            Ok(l) => l,
            Err(e) => {
                let mut g = self.inner.pending.lock().await;
                g.remove(&id);
                return Err(e);
            }
        };
        match tokio::time::timeout(budget, self.inner.writer_tx.send(line)).await {
            Ok(Ok(())) => {}
            Ok(Err(_)) => {
                let mut g = self.inner.pending.lock().await;
                g.remove(&id);
                return Err(self.fail_with_stderr_drained(McpError::ProcessExited).await);
            }
            Err(_) => {
                let mut g = self.inner.pending.lock().await;
                g.remove(&id);
                return Err(McpError::Timeout {
                    method: method.to_string(),
                    timeout_ms: duration_ms_u64(budget),
                });
            }
        }

        tokio::select! {
            biased;
            _ = never_cancelled(cancel) => {
                self.cancel_pending(id, "cancelled").await;
                Err(McpError::Cancelled)
            }
            res = tokio::time::timeout(budget, rx) => {
                match res {
                    Ok(Ok(outcome)) => match outcome {
                        Ok(v) => Ok(v),
                        Err(e) => Err(self.fail_with_stderr_drained(e).await),
                    },
                    Ok(Err(_)) => Err(self.fail_with_stderr_drained(McpError::Closed).await),
                    Err(_) => {
                        self.cancel_pending(id, "timeout").await;
                        Err(McpError::Timeout { method: method.to_string(), timeout_ms: duration_ms_u64(budget) })
                    }
                }
            }
        }
    }

    async fn cancel_pending(&self, id: u64, reason: &str) {
        {
            let mut g = self.inner.pending.lock().await;
            g.remove(&id);
        }
        let mut p = Map::new();
        p.insert("requestId".to_string(), Value::from(id));
        p.insert("reason".to_string(), Value::String(reason.to_string()));
        if let Ok(line) = encode_line(&OutboundNotification {
            jsonrpc: "2.0",
            method: "notifications/cancelled",
            params: Value::Object(p),
        }) {
            let _ =
                tokio::time::timeout(Duration::from_millis(200), self.inner.writer_tx.send(line))
                    .await;
        }
    }

    async fn send_notification(
        &self,
        method: &str,
        params: Value,
        meta_version: Option<&str>,
    ) -> McpResult<()> {
        let final_params = match meta_version {
            Some(ver) => merge_modern_meta(params, ver, CLIENT_NAME, CLIENT_VERSION),
            None => params,
        };
        let line = encode_line(&OutboundNotification {
            jsonrpc: "2.0",
            method,
            params: final_params,
        })?;
        tokio::time::timeout(Duration::from_secs(5), self.inner.writer_tx.send(line))
            .await
            .map_err(|_| McpError::Timeout {
                method: method.to_string(),
                timeout_ms: 5_000,
            })?
            .map_err(|_| McpError::Closed)
    }

    async fn modern_discover(&self, request_version: &str) -> McpResult<String> {
        let result = self
            .raw_request(
                "server/discover",
                Value::Object(Map::new()),
                Some(request_version),
                self.inner.timeouts.probe,
                watch::channel(false).1,
            )
            .await?;
        let versions: Vec<String> = result
            .get("supportedVersions")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .ok_or_else(|| McpError::Protocol {
                reason: "DiscoverResult missing supportedVersions array".to_string(),
            })?;
        pick_mutual_modern(&versions).ok_or(McpError::UnsupportedProtocolVersion {
            supported: versions,
        })
    }

    async fn legacy_initialize(&self) -> McpResult<()> {
        let mut info = Map::new();
        info.insert("name".to_string(), Value::String(CLIENT_NAME.to_string()));
        info.insert(
            "version".to_string(),
            Value::String(CLIENT_VERSION.to_string()),
        );
        let mut p = Map::new();
        p.insert(
            "protocolVersion".to_string(),
            Value::String(DEFAULT_LEGACY_INIT_VERSION.to_string()),
        );
        p.insert("capabilities".to_string(), Value::Object(Map::new()));
        p.insert("clientInfo".to_string(), Value::Object(info));
        let result = self
            .raw_request(
                "initialize",
                Value::Object(p),
                None,
                self.inner.timeouts.init,
                watch::channel(false).1,
            )
            .await?;
        let pv = result
            .get("protocolVersion")
            .and_then(Value::as_str)
            .ok_or_else(|| McpError::Protocol {
                reason: "InitializeResult missing protocolVersion".to_string(),
            })?;
        if !SUPPORTED_LEGACY.contains(&pv) {
            return Err(McpError::UnsupportedProtocolVersion {
                supported: vec![pv.to_string()],
            });
        }
        self.inner.set_era(McpEra::Legacy {
            version: pv.to_string(),
        });
        self.send_notification("notifications/initialized", Value::Object(Map::new()), None)
            .await
    }
}

pub(super) async fn never_cancelled(mut rx: watch::Receiver<bool>) {
    loop {
        if *rx.borrow_and_update() {
            return;
        }
        if rx.changed().await.is_err() {
            // Sender dropped while value is still false means "never cancelled".
            std::future::pending::<()>().await;
        }
    }
}

fn pick_mutual_modern(server_versions: &[String]) -> Option<String> {
    SUPPORTED_MODERN
        .iter()
        .find(|m| server_versions.iter().any(|sv| sv.as_str() == **m))
        .map(|m| (*m).to_string())
}
