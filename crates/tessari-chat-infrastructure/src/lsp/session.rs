//! LSP stdio session: lifecycle, request correlation, readiness-aware document diagnostics.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::Serialize;
use serde_json::{json, Value};
use tokio::process::Child;
use tokio::sync::{mpsc, oneshot, watch};

use super::diagnostics::{DiagnosticItem, DocumentCheckOutcome};
use super::error::{LspError, LspResult};
use super::position::PositionEncoding;
use super::session_io::{run_reader, run_writer, SessionShared};
use super::session_util::{
    kill_process_group, parse_server_caps, path_root_uri, root_label, safe_child_env,
};

pub use super::session_util::{
    filter_safe_env, server_request_reply, terminate_child_group, ServerCaps, SessionStartSpec,
    SessionTimeouts,
};

/// Maximum simultaneously outstanding client requests per session.
pub const MAX_PENDING_REQUESTS: usize = 32;
/// Maximum cached `publishDiagnostics` or `last_good` document URIs per session.
pub const MAX_TRACKED_URIS: usize = 64;

#[derive(Serialize)]
struct JsonRpcRequest<'a, P: Serialize + ?Sized> {
    jsonrpc: &'static str,
    id: u64,
    method: &'static str,
    params: &'a P,
}

#[derive(Serialize)]
struct JsonRpcNotification<'a, P: Serialize + ?Sized> {
    jsonrpc: &'static str,
    method: &'a str,
    params: &'a P,
}

struct DropGuard {
    close_tx: watch::Sender<bool>,
    child: Arc<tokio::sync::Mutex<Option<Child>>>,
    pgid: Option<i32>,
    group_alive: Arc<AtomicBool>,
    tasks: Arc<std::sync::Mutex<Vec<tokio::task::JoinHandle<()>>>>,
}

impl Drop for DropGuard {
    fn drop(&mut self) {
        let _ = self.close_tx.send(true);
        if self.group_alive.load(Ordering::SeqCst) {
            kill_process_group(self.pgid);
            if let Ok(mut g) = self.child.try_lock() {
                if let Some(c) = g.as_mut() {
                    let _ = c.start_kill();
                }
            }
        }
        if let Ok(mut ts) = self.tasks.lock() {
            for h in ts.drain(..) {
                h.abort();
            }
        }
    }
}

/// One LSP stdio session. Cloneable handle sharing the process, reader/writer tasks and caches.
#[derive(Clone)]
pub struct LspSession {
    pub(super) shared: Arc<SessionShared>,
    child: Arc<tokio::sync::Mutex<Option<Child>>>,
    _guard: Arc<DropGuard>,
}

impl LspSession {
    /// Spawns server child process with safe env allowlist, `process_group(0)` and `kill_on_drop(true)`.
    pub async fn spawn(spec: &SessionStartSpec) -> LspResult<Self> {
        let mut cmd = tokio::process::Command::new(&spec.program);
        cmd.args(&spec.args)
            .current_dir(&spec.root)
            .env_clear()
            .envs(safe_child_env())
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .kill_on_drop(true);
        #[cfg(unix)]
        cmd.process_group(0);
        let mut child = cmd
            .spawn()
            .map_err(|e| LspError::Spawn(format!("{}: {e}", spec.program.display())))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| LspError::Spawn("missing child stdin".to_string()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| LspError::Spawn("missing child stdout".to_string()))?;
        let pgid = child
            .id()
            .and_then(|p| i32::try_from(p).ok())
            .filter(|p| *p > 0);
        let child_cell = Arc::new(tokio::sync::Mutex::new(Some(child)));
        Self::from_parts(stdout, stdin, child_cell, pgid, spec.timeouts.clone())
    }

    #[cfg(test)]
    pub(crate) fn from_io<R, W>(reader: R, writer: W, timeouts: SessionTimeouts) -> Self
    where
        R: tokio::io::AsyncRead + Unpin + Send + 'static,
        W: tokio::io::AsyncWrite + Unpin + Send + 'static,
    {
        Self::from_parts(
            reader,
            writer,
            Arc::new(tokio::sync::Mutex::new(None)),
            None,
            timeouts,
        )
        .expect("in-memory LSP session parts never fail to construct")
    }

    fn from_parts<R, W>(
        reader: R,
        writer: W,
        child: Arc<tokio::sync::Mutex<Option<Child>>>,
        pgid: Option<i32>,
        timeouts: SessionTimeouts,
    ) -> LspResult<Self>
    where
        R: tokio::io::AsyncRead + Unpin + Send + 'static,
        W: tokio::io::AsyncWrite + Unpin + Send + 'static,
    {
        let (writer_tx, writer_rx) = mpsc::channel::<Vec<u8>>(64);
        let (close_tx, close_rx) = watch::channel(false);
        let (progress_tx, _progress_rx) = watch::channel(0_u64);
        let (refresh_tx, _refresh_rx) = watch::channel(0_u64);
        let (push_tx, _push_rx) = watch::channel(0_u64);
        let shared = Arc::new(SessionShared {
            writer_tx,
            pending: Arc::new(Mutex::new(HashMap::new())),
            closed: AtomicBool::new(false),
            shutdown_started: AtomicBool::new(false),
            next_id: AtomicU64::new(1),
            close_tx,
            caps: Mutex::new(None),
            progress_tokens: Mutex::new(BTreeSet::new()),
            progress_tx,
            refresh_tx,
            push_items: Mutex::new(HashMap::new()),
            push_tx,
            last_good: Mutex::new(HashMap::new()),
            docs: Mutex::new(HashMap::new()),
            pos_encoding: Mutex::new(PositionEncoding::Utf16),
            timeouts: timeouts.clone(),
        });
        let group_alive = Arc::new(AtomicBool::new(pgid.is_some()));
        let tasks = Arc::new(std::sync::Mutex::new(vec![
            tokio::spawn(run_writer(writer, writer_rx, close_rx.clone())),
            tokio::spawn(run_reader(reader, Arc::clone(&shared))),
        ]));
        let guard = Arc::new(DropGuard {
            close_tx: shared.close_tx.clone(),
            child: Arc::clone(&child),
            pgid,
            group_alive: Arc::clone(&group_alive),
            tasks: Arc::clone(&tasks),
        });
        Ok(Self {
            shared,
            child,
            _guard: guard,
        })
    }

    /// Sends `initialize`, stores negotiated capabilities, then sends `initialized`.
    pub async fn initialize(
        &self,
        root: &Path,
        init_options: Value,
        timeout: Duration,
    ) -> LspResult<ServerCaps> {
        let root_uri = path_root_uri(root)?;
        let name = root_label(root);
        let params = json!({
            "processId": std::process::id(),
            "rootUri": root_uri,
            "rootPath": root.to_string_lossy(),
            "workspaceFolders": [{"uri": root_uri, "name": name}],
            "initializationOptions": init_options,
            "capabilities": {
                "general": {"positionEncodings": ["utf-8", "utf-16"]},
                "textDocument": {
                    "synchronization": {"dynamicRegistration": false, "willSave": false, "didSave": false},
                    "publishDiagnostics": {"relatedInformation": false},
                    "diagnostic": {"dynamicRegistration": false, "relatedDocumentSupport": false}
                },
                "window": {"workDoneProgress": true},
                "workspace": {"workspaceFolders": true, "configuration": false}
            }
        });
        let bytes = self.request("initialize", &params, timeout).await?;
        // `capabilities` shape is server-dependent; one `Value` parse on cold init path only.
        #[derive(serde::Deserialize)]
        struct InitEnvelope {
            result: Value,
        }
        let env: InitEnvelope = serde_json::from_slice(&bytes)?;
        let caps = parse_server_caps(&env.result);
        if let Ok(mut g) = self.shared.caps.lock() {
            *g = Some(caps);
        }
        if let Ok(mut g) = self.shared.pos_encoding.lock() {
            *g = caps.position_encoding;
        }
        self.notify_typed("initialized", &json!({})).await?;
        Ok(caps)
    }

    pub(crate) fn current_caps(&self) -> LspResult<ServerCaps> {
        self.shared
            .caps
            .lock()
            .ok()
            .and_then(|g| *g)
            .ok_or_else(|| LspError::Protocol("session not initialized".to_string()))
    }

    /// Syncs full document text (`didOpen`/`didChange` with version bump) and obtains
    /// readiness-confirmed diagnostics (pull or push). Never reports false-clean early.
    pub async fn check_document(
        &self,
        uri: &str,
        language_id: &str,
        text: &str,
        budget: Duration,
    ) -> LspResult<DocumentCheckOutcome> {
        let caps = self.current_caps()?;
        if !caps.supports_sync {
            return Err(LspError::Protocol(
                "server textDocumentSync disabled".to_string(),
            ));
        }
        let gen_before = *self.shared.progress_tx.borrow();
        let refresh_before = *self.shared.refresh_tx.borrow();
        let push_before = *self.shared.push_tx.borrow();
        let prev_push: Option<Vec<DiagnosticItem>> = self
            .shared
            .push_items
            .lock()
            .ok()
            .and_then(|m| m.get(uri).cloned());

        let version = self.next_doc_version(uri)?;
        if version <= 1 {
            let params = json!({"textDocument": {"uri": uri, "languageId": language_id, "version": 1, "text": text}});
            self.notify_value("textDocument/didOpen", params).await?;
        } else {
            let params = json!({"textDocument": {"uri": uri, "version": version}, "contentChanges": [{"text": text}]});
            self.notify_value("textDocument/didChange", params).await?;
        }

        let deadline = tokio::time::Instant::now() + budget;
        if caps.supports_pull {
            self.pull_until_ready(uri, gen_before, refresh_before, push_before, deadline)
                .await
        } else {
            self.wait_for_push(uri, push_before, prev_push, deadline)
                .await
        }
    }

    fn next_doc_version(&self, uri: &str) -> LspResult<i32> {
        let mut g = self.shared.docs.lock().map_err(|_| LspError::Closed)?;
        let next = g
            .get(uri)
            .map(|v: &i32| v.checked_add(1).unwrap_or(i32::MAX))
            .unwrap_or(1);
        g.insert(uri.to_string(), next);
        Ok(next)
    }

    /// Last negotiated position encoding.
    pub fn position_encoding(&self) -> PositionEncoding {
        self.shared
            .pos_encoding
            .lock()
            .map(|g| *g)
            .unwrap_or_default()
    }

    /// Idempotent graceful teardown: `shutdown` -> `exit` -> bounded child exit or group SIGKILL.
    pub async fn shutdown(&self) {
        if self.shared.shutdown_started.swap(true, Ordering::SeqCst) {
            return;
        }
        let was_closed = self.shared.closed.load(Ordering::SeqCst);
        if !was_closed {
            let _: LspResult<Vec<u8>> = self
                .request_inner(
                    "shutdown",
                    &Value::Null,
                    self.shared.timeouts.shutdown,
                    true,
                )
                .await;
            let _ = self.notify_typed("exit", &Value::Null).await;
        }
        let _ = self.shared.close_tx.send(true);
        let child = { self.child.lock().await.take() };
        if let Some(mut c) = child {
            terminate_child_group(&mut c, self._guard.pgid, self.shared.timeouts.exit_grace).await;
        }
        self._guard.group_alive.store(false, Ordering::SeqCst);
        self.shared.closed.store(true, Ordering::SeqCst);
        let handles: Vec<tokio::task::JoinHandle<()>> = self
            ._guard
            .tasks
            .lock()
            .map(|mut v| v.drain(..).collect())
            .unwrap_or_default();
        for mut h in handles {
            if tokio::time::timeout(Duration::from_millis(500), &mut h)
                .await
                .is_err()
            {
                h.abort();
            }
        }
    }

    /// True once transport closed or shutdown completed.
    pub fn is_closed(&self) -> bool {
        self.shared.closed.load(Ordering::SeqCst)
    }

    pub(crate) async fn request<P: Serialize>(
        &self,
        method: &'static str,
        params: &P,
        budget: Duration,
    ) -> LspResult<Vec<u8>> {
        self.request_inner(method, params, budget, false).await
    }

    async fn request_inner<P: Serialize>(
        &self,
        method: &'static str,
        params: &P,
        budget: Duration,
        allow_in_shutdown: bool,
    ) -> LspResult<Vec<u8>> {
        if self.shared.closed.load(Ordering::SeqCst) {
            return Err(LspError::Closed);
        }
        if self.shared.shutdown_started.load(Ordering::SeqCst) && !allow_in_shutdown {
            return Err(LspError::Closed);
        }
        let id = self.shared.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        {
            let mut g = self.shared.pending.lock().map_err(|_| LspError::Closed)?;
            if g.len() >= MAX_PENDING_REQUESTS {
                return Err(LspError::Protocol(
                    "too many pending LSP requests".to_string(),
                ));
            }
            g.insert(id, tx);
        }
        let envelope = JsonRpcRequest {
            jsonrpc: "2.0",
            id,
            method,
            params,
        };
        let body = serde_json::to_vec(&envelope)?;
        let frame = super::framing::encode_frame(&body);
        let send_budget = budget.min(Duration::from_secs(5));
        match tokio::time::timeout(send_budget, self.shared.writer_tx.send(frame)).await {
            Ok(Ok(())) => {}
            Ok(Err(_)) => {
                self.remove_pending(id);
                self.shared.closed.store(true, Ordering::SeqCst);
                return Err(LspError::Closed);
            }
            Err(_) => {
                self.remove_pending(id);
                return Err(LspError::Timeout { op: method });
            }
        }
        match tokio::time::timeout(budget, rx).await {
            Ok(Ok(res)) => res,
            Ok(Err(_)) => {
                self.remove_pending(id);
                Err(LspError::Closed)
            }
            Err(_) => {
                self.remove_pending(id);
                let cancel =
                    json!({"jsonrpc": "2.0", "method": "$/cancelRequest", "params": {"id": id}});
                if let Ok(cb) = serde_json::to_vec(&cancel) {
                    let cf = super::framing::encode_frame(&cb);
                    let _ = tokio::time::timeout(
                        Duration::from_millis(200),
                        self.shared.writer_tx.send(cf),
                    )
                    .await;
                }
                Err(LspError::Timeout { op: method })
            }
        }
    }

    fn remove_pending(&self, id: u64) {
        if let Ok(mut g) = self.shared.pending.lock() {
            g.remove(&id);
        }
    }

    pub(crate) async fn notify_typed<P: Serialize + ?Sized>(
        &self,
        method: &str,
        params: &P,
    ) -> LspResult<()> {
        if self.shared.closed.load(Ordering::SeqCst) {
            return Err(LspError::Closed);
        }
        let env = JsonRpcNotification {
            jsonrpc: "2.0",
            method,
            params,
        };
        let body = serde_json::to_vec(&env)?;
        let frame = super::framing::encode_frame(&body);
        tokio::time::timeout(Duration::from_secs(5), self.shared.writer_tx.send(frame))
            .await
            .map_err(|_| LspError::Timeout { op: "notify" })?
            .map_err(|_| LspError::Closed)
    }

    async fn notify_value(&self, method: &str, params: Value) -> LspResult<()> {
        self.notify_typed(method, &params).await
    }

    #[cfg(test)]
    pub(crate) fn pending_count(&self) -> usize {
        self.shared.pending.lock().map(|g| g.len()).unwrap_or(0)
    }

    #[cfg(test)]
    pub(crate) fn active_progress_count(&self) -> usize {
        self.active_tokens_inner()
    }

    #[cfg(test)]
    pub(crate) fn progress_generation(&self) -> u64 {
        *self.shared.progress_tx.borrow()
    }

    #[cfg(test)]
    pub(crate) fn refresh_generation(&self) -> u64 {
        *self.shared.refresh_tx.borrow()
    }

    #[cfg(test)]
    pub(crate) fn process_group_alive(&self) -> bool {
        self._guard.group_alive.load(Ordering::SeqCst)
    }
}

#[cfg(test)]
#[path = "session_env_tests.rs"]
mod session_env_tests;

#[cfg(test)]
#[path = "session_test_support.rs"]
mod session_test_support;

#[cfg(test)]
#[path = "session_tests.rs"]
mod session_tests;

#[cfg(test)]
#[path = "session_poll_tests.rs"]
mod session_poll_tests;
