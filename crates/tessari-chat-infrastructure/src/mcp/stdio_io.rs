//! Internal IO pumps, bounded line reader and redaction helpers for stdio client.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use std::time::Duration;

use serde_json::Value;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{ChildStderr, ChildStdin, ChildStdout};
use tokio::sync::{mpsc, oneshot, watch, Mutex};

use super::error::{McpError, McpResult};
use super::jsonrpc::{decode_incoming, IncomingMessage, MAX_FRAME_BYTES};

pub const STDERR_RING_BYTES: usize = 1_000;

// bgv-allow(shared-map-lock): pending oneshot map locked only for synchronous single-key insert/remove, never across .await
pub type PendingMap = Arc<Mutex<HashMap<u64, oneshot::Sender<McpResult<Value>>>>>;

/// Bounded-length newline reader: never buffers more than `limit` bytes even if
/// a hostile child writes megabytes without a newline delimiter.
pub async fn read_bounded_line<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    limit: usize,
) -> std::io::Result<Option<Vec<u8>>> {
    let mut out = Vec::new();
    loop {
        let buf = reader.fill_buf().await?;
        if buf.is_empty() {
            return Ok(if out.is_empty() { None } else { Some(out) });
        }
        match buf.iter().position(|&b| b == b'\n') {
            Some(pos) => {
                out.extend_from_slice(&buf[..=pos]);
                reader.consume(pos.saturating_add(1));
                if out.len() > limit {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "MCP stdio frame exceeded byte limit",
                    ));
                }
                return Ok(Some(out));
            }
            None => {
                let n = buf.len();
                out.extend_from_slice(buf);
                reader.consume(n);
                if out.len() > limit {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "MCP stdio frame exceeded byte limit",
                    ));
                }
            }
        }
    }
}

/// Replaces non-trivial secret strings (>=4 chars) with `[redacted]`.
pub fn redact_secrets(text: &str, secrets: &[String]) -> String {
    let mut out = text.to_string();
    for secret in secrets {
        if secret.chars().count() >= 4 && out.contains(secret.as_str()) {
            out = out.replace(secret.as_str(), "[redacted]");
        }
    }
    out
}

pub fn redact_error(err: McpError, secrets: &[String]) -> McpError {
    match err {
        McpError::Rpc {
            code,
            message,
            supported_versions,
        } => McpError::Rpc {
            code,
            message: redact_secrets(&message, secrets),
            supported_versions,
        },
        other => other,
    }
}

/// Fails every pending request (used on EOF or fatal frame error).
pub async fn fail_all_pending(pending: &PendingMap, err: McpError) {
    let map: HashMap<u64, oneshot::Sender<McpResult<Value>>> = {
        let mut g = pending.lock().await;
        std::mem::take(&mut *g)
    };
    for (_, tx) in map {
        let _ = tx.send(Err(err.clone()));
    }
}

/// Stdin writer pump: bounded queue with backpressure, closes stdin on exit.
pub async fn run_writer(
    mut stdin: ChildStdin,
    mut rx: mpsc::Receiver<Vec<u8>>,
    mut close_rx: watch::Receiver<bool>,
) {
    loop {
        tokio::select! {
            biased;
            _ = close_rx.changed() => break,
            line = rx.recv() => {
                match line {
                    Some(l) => {
                        if stdin.write_all(&l).await.is_err() {
                            break;
                        }
                        if stdin.flush().await.is_err() {
                            break;
                        }
                    }
                    None => break,
                }
            }
        }
    }
    let _ = stdin.shutdown().await;
    drop(stdin);
}

/// Stdout reader pump: correlates responses by `id`, ignores late/unknown ids and
/// notifications, redacts server error messages before forwarding.
pub async fn run_reader(
    stdout: ChildStdout,
    pending: PendingMap,
    secrets: Vec<String>,
    close_tx: watch::Sender<bool>,
    mut close_rx: watch::Receiver<bool>,
) {
    let mut reader = BufReader::new(stdout);
    loop {
        tokio::select! {
            biased;
            _ = close_rx.changed() => break,
            line = read_bounded_line(&mut reader, MAX_FRAME_BYTES) => {
                match line {
                    Ok(Some(raw)) => match decode_incoming(&raw) {
                        Ok(IncomingMessage::Response(resp)) => {
                            let tx = {
                                let mut g = pending.lock().await;
                                g.remove(&resp.id)
                            };
                            if let Some(tx) = tx {
                                let outcome = resp.outcome.map_err(|e| redact_error(e, &secrets));
                                let _ = tx.send(outcome);
                            }
                        }
                        Ok(IncomingMessage::Notification(_)) => {}
                        Err(e) => {
                            fail_all_pending(&pending, e).await;
                            close_tx.send_replace(true);
                            break;
                        }
                    },
                    Ok(None) => {
                        close_tx.send_replace(true);
                        fail_all_pending(&pending, McpError::ProcessExited).await;
                        break;
                    }
                    Err(_) => {
                        fail_all_pending(
                            &pending,
                            McpError::FrameTooLarge {
                                size: MAX_FRAME_BYTES.saturating_add(1),
                                limit: MAX_FRAME_BYTES,
                            },
                        )
                        .await;
                        close_tx.send_replace(true);
                        break;
                    }
                }
            }
        }
    }
}

/// Stderr drain pump: keeps last 1000 bytes for redacted diagnostics, never treats
/// stderr text as a process failure and never lets pipe buffer fill/deadlock child.
pub async fn run_stderr(
    stderr: ChildStderr,
    ring: Arc<StderrRing>,
    mut close_rx: watch::Receiver<bool>,
    done_tx: watch::Sender<bool>,
) {
    let mut stderr = stderr;
    let mut chunk = [0_u8; 1024];
    let mut draining = false;
    loop {
        if draining {
            match tokio::time::timeout(Duration::from_millis(200), stderr.read(&mut chunk)).await {
                Ok(Ok(n)) if n > 0 => ring.push(&chunk[..n]),
                _ => break,
            }
        } else {
            tokio::select! {
                biased;
                _ = close_rx.changed() => {
                    draining = true;
                }
                n = stderr.read(&mut chunk) => {
                    match n {
                        Ok(0) | Err(_) => break,
                        Ok(n) => ring.push(&chunk[..n]),
                    }
                }
            }
        }
    }
    let _ = done_tx.send(true);
}

/// Bounded byte ring for child stderr with secret redaction on read.
pub struct StderrRing {
    // bgv-allow(shared-map-lock): sync-only ring push/read lock, never held across .await
    buf: StdMutex<Vec<u8>>,
    secrets: Vec<String>,
}

impl StderrRing {
    pub fn new(secrets: Vec<String>) -> Self {
        Self {
            buf: StdMutex::new(Vec::new()),
            secrets,
        }
    }

    pub fn push(&self, chunk: &[u8]) {
        if let Ok(mut g) = self.buf.lock() {
            g.extend_from_slice(chunk);
            if g.len() > STDERR_RING_BYTES {
                let drop_n = g.len().saturating_sub(STDERR_RING_BYTES);
                g.drain(..drop_n);
            }
        }
    }

    pub fn tail_text(&self) -> String {
        let raw = match self.buf.lock() {
            Ok(g) => g.clone(),
            Err(e) => e.into_inner().clone(),
        };
        let s = redact_secrets(&String::from_utf8_lossy(&raw), &self.secrets);
        if s.len() <= STDERR_RING_BYTES {
            return s;
        }
        let mut start = s.len() - STDERR_RING_BYTES;
        while start < s.len() && !s.is_char_boundary(start) {
            start = start.saturating_add(1);
        }
        s[start..].to_string()
    }
}

/// Owned JoinHandles (aborted on drop -- never fire-and-forget tasks).
pub struct TaskList {
    // bgv-allow(shared-map-lock): short sync list push/take for task handle ownership, never across await
    items: StdMutex<Vec<tokio::task::JoinHandle<()>>>,
}

impl TaskList {
    pub fn new() -> Self {
        Self {
            items: StdMutex::new(Vec::new()),
        }
    }

    pub fn push(&self, h: tokio::task::JoinHandle<()>) {
        match self.items.lock() {
            Ok(mut g) => g.push(h),
            Err(e) => e.into_inner().push(h),
        }
    }

    pub fn abort_all(&self) {
        let handles = match self.items.lock() {
            Ok(mut g) => std::mem::take(&mut *g),
            Err(e) => std::mem::take(&mut *e.into_inner()),
        };
        for h in handles {
            h.abort();
        }
    }
}

pub fn duration_ms_u64(d: std::time::Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}
