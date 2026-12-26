//! Reader/writer background loops for `LspSession` (single writer per pipe, nonblocking server replies).

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::Deserialize;
use serde_json::Value;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::sync::{mpsc, oneshot, watch};

use super::diagnostics::{parse_push_envelope, DiagnosticItem};
use super::error::{LspError, LspResult};
use super::framing::{encode_frame, FrameDecoder};
use super::position::PositionEncoding;
use super::session::MAX_TRACKED_URIS;
use super::session_util::{
    server_request_reply, shared_progress_bump, ServerCaps, SessionTimeouts,
};

pub(super) type PendingSenders = HashMap<u64, oneshot::Sender<LspResult<Vec<u8>>>>;

pub(super) struct SessionShared {
    pub writer_tx: mpsc::Sender<Vec<u8>>,
    // bgv-allow(shared-map-lock): pending JSON-RPC oneshot senders correlated by request id between reader and callers; guard held only for sync insert/remove, never across .await
    pub pending: Arc<Mutex<PendingSenders>>,
    pub closed: std::sync::atomic::AtomicBool,
    pub shutdown_started: std::sync::atomic::AtomicBool,
    pub next_id: std::sync::atomic::AtomicU64,
    pub close_tx: watch::Sender<bool>,
    pub caps: Mutex<Option<ServerCaps>>,
    pub progress_tokens: Mutex<BTreeSet<String>>,
    pub progress_tx: watch::Sender<u64>,
    pub refresh_tx: watch::Sender<u64>,
    // bgv-allow(shared-map-lock): latest push diagnostics cache bounded to MAX_TRACKED_URIS entries; guard held only for sync insert/remove, never across .await
    pub push_items: Mutex<HashMap<String, Vec<DiagnosticItem>>>,
    pub push_tx: watch::Sender<u64>,
    // bgv-allow(shared-map-lock): last non-empty pull results per URI bounded to MAX_TRACKED_URIS; sync-only guard never across .await
    pub last_good: Mutex<HashMap<String, Vec<DiagnosticItem>>>,
    // bgv-allow(shared-map-lock): monotonic document version per open URI; tiny sync counter update with guard dropped before send .await
    pub docs: Mutex<HashMap<String, i32>>,
    pub pos_encoding: Mutex<PositionEncoding>,
    pub timeouts: SessionTimeouts,
}

pub(super) fn mark_closed(shared: &SessionShared) {
    shared
        .closed
        .store(true, std::sync::atomic::Ordering::SeqCst);
    let _ = shared.close_tx.send(true);
    let drained: Vec<oneshot::Sender<LspResult<Vec<u8>>>> = match shared.pending.lock() {
        Ok(mut g) => g.drain().map(|(_, tx)| tx).collect(),
        Err(_) => Vec::new(),
    };
    for tx in drained {
        let _ = tx.send(Err(LspError::Closed));
    }
}

pub(super) async fn run_writer<W>(
    mut writer: W,
    mut rx: mpsc::Receiver<Vec<u8>>,
    mut close_rx: watch::Receiver<bool>,
) where
    W: AsyncWrite + Unpin,
{
    loop {
        tokio::select! {
            biased;
            _ = close_rx.changed() => {
                while let Ok(frame) = rx.try_recv() {
                    if writer.write_all(&frame).await.is_err() {
                        break;
                    }
                }
                let _ = writer.flush().await;
                break;
            }
            msg = rx.recv() => {
                let Some(frame) = msg else { break; };
                if writer.write_all(&frame).await.is_err() || writer.flush().await.is_err() {
                    break;
                }
            }
        }
    }
    let _ = writer.shutdown().await;
}

#[derive(Deserialize)]
struct RpcErrBody {
    code: i64,
    #[serde(default)]
    message: String,
}

#[derive(Deserialize)]
struct RpcPeek {
    #[serde(default)]
    id: Option<Value>,
    #[serde(default)]
    method: Option<String>,
    #[serde(default)]
    error: Option<RpcErrBody>,
}

#[derive(Deserialize)]
struct ProgressValue {
    kind: String,
}

#[derive(Deserialize)]
struct ProgressParams {
    token: Value,
    value: ProgressValue,
}

#[derive(Deserialize)]
struct ProgressEnvelope {
    params: ProgressParams,
}

fn token_key(v: &Value) -> String {
    if let Some(s) = v.as_str() {
        format!("s:{s}")
    } else if let Some(n) = v.as_i64() {
        format!("n:{n}")
    } else {
        format!("v:{v}")
    }
}

async fn writer_send_bounded(shared: &SessionShared, bytes: Vec<u8>) -> bool {
    tokio::time::timeout(Duration::from_secs(2), shared.writer_tx.send(bytes))
        .await
        .map(|r| r.is_ok())
        .unwrap_or(false)
}

fn handle_progress(shared: &SessionShared, body: &[u8]) {
    let Ok(env) = serde_json::from_slice::<ProgressEnvelope>(body) else {
        return;
    };
    let key = token_key(&env.params.token);
    let changed = match env.params.value.kind.as_str() {
        "begin" => shared
            .progress_tokens
            .lock()
            .map(|mut s| s.insert(key))
            .unwrap_or(false),
        "end" => shared
            .progress_tokens
            .lock()
            .map(|mut s| s.remove(&key))
            .unwrap_or(false),
        _ => false,
    };
    if changed {
        shared_progress_bump(&shared.progress_tx);
    }
}

fn handle_push(shared: &SessionShared, body: &[u8]) {
    let Ok((uri, items)) = parse_push_envelope(body) else {
        return;
    };
    if let Ok(mut m) = shared.push_items.lock() {
        if m.len() >= MAX_TRACKED_URIS && !m.contains_key(&uri) {
            if let Some(k) = m.keys().next().cloned() {
                m.remove(&k);
            }
        }
        m.insert(uri, items);
    }
    shared_progress_bump(&shared.push_tx);
}

async fn dispatch_frame(shared: &Arc<SessionShared>, body: Vec<u8>) -> bool {
    // Narrow routing parse: serde skips `params`/`result` bodies via IgnoredAny without building a Value tree.
    let Ok(peek) = serde_json::from_slice::<RpcPeek>(&body) else {
        return true;
    };
    if let Some(method) = peek.method.as_deref() {
        if let Some(id) = peek.id.as_ref() {
            let params_val: Option<Value> = serde_json::from_slice::<Value>(&body)
                .ok()
                .and_then(|v| v.get("params").cloned());
            let reply = server_request_reply(id, method, params_val.as_ref());
            if method == "workspace/diagnostic/refresh" {
                shared_progress_bump(&shared.refresh_tx);
            }
            if let Ok(rb) = serde_json::to_vec(&reply) {
                return writer_send_bounded(shared, encode_frame(&rb)).await;
            }
            return true;
        }
        if method == "$/progress" {
            handle_progress(shared, &body);
        } else if method == "textDocument/publishDiagnostics" {
            handle_push(shared, &body);
        }
        return true;
    }
    if let Some(id_val) = peek.id.as_ref() {
        let id = id_val
            .as_u64()
            .or_else(|| id_val.as_str().and_then(|s| s.parse::<u64>().ok()));
        if let Some(rid) = id {
            let sender = shared.pending.lock().ok().and_then(|mut g| g.remove(&rid));
            if let Some(tx) = sender {
                if let Some(err) = peek.error {
                    let _ = tx.send(Err(LspError::Rpc {
                        code: err.code,
                        message: err.message,
                    }));
                } else {
                    let _ = tx.send(Ok(body));
                }
            }
        }
    }
    true
}

pub(super) async fn run_reader<R>(mut reader: R, shared: Arc<SessionShared>)
where
    R: AsyncRead + Unpin,
{
    let mut dec = FrameDecoder::new();
    let mut close_rx = shared.close_tx.subscribe();
    let mut scratch = [0_u8; 8192];
    'outer: loop {
        tokio::select! {
            biased;
            _ = close_rx.changed() => break,
            n = reader.read(&mut scratch) => {
                let Ok(n) = n else { break; };
                if n == 0 { break; }
                dec.push(&scratch[..n]);
                loop {
                    match dec.next_frame() {
                        Ok(Some(body)) => {
                            if !dispatch_frame(&shared, body).await {
                                break 'outer;
                            }
                        }
                        Ok(None) => break,
                        Err(_) => break 'outer,
                    }
                }
            }
        }
    }
    mark_closed(&shared);
}
