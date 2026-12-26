use super::*;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

pub(super) fn mock_frame(value: &Value) -> Vec<u8> {
    let body = serde_json::to_vec(value).expect("serialize mock json");
    let mut out = format!("Content-Length: {}\r\n\r\n", body.len()).into_bytes();
    out.extend_from_slice(&body);
    out
}

pub(super) fn mock_diag(code: &str, msg: &str) -> Value {
    json!({
        "range": {"start": {"line": 0, "character": 26}, "end": {"line": 0, "character": 33}},
        "severity": 1,
        "code": code,
        "message": msg
    })
}

/// In-process mock LSP server over duplex with a background IO bridge.
pub(super) struct MockPeer {
    pub(super) rx: mpsc::Receiver<Value>,
    pub(super) raw_tx: mpsc::Sender<Vec<u8>>,
    pub(super) bridge_tasks: Vec<tokio::task::JoinHandle<()>>,
    pub(super) methods_seen: Arc<std::sync::Mutex<Vec<String>>>,
}

impl MockPeer {
    pub(super) fn new(stream: tokio::io::DuplexStream) -> Self {
        let (mut r, mut w) = tokio::io::split(stream);
        let (tx_in, rx) = mpsc::channel::<Value>(256);
        let (raw_tx, mut rx_out) = mpsc::channel::<Vec<u8>>(256);
        let methods_seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen_task = Arc::clone(&methods_seen);
        let reader_task = tokio::spawn(async move {
            let mut read_buf = Vec::with_capacity(8192);
            let mut scratch = [0u8; 4096];
            while let Ok(n) = r.read(&mut scratch).await {
                if n == 0 {
                    break;
                }
                read_buf.extend_from_slice(&scratch[..n]);
                while let Some(h_end) = read_buf.windows(4).position(|win| win == b"\r\n\r\n") {
                    let Ok(head) = std::str::from_utf8(&read_buf[..h_end]) else {
                        return;
                    };
                    let mut clen: Option<usize> = None;
                    for line in head.split("\r\n") {
                        if let Some((k, v)) = line.split_once(':') {
                            if k.eq_ignore_ascii_case("Content-Length") {
                                clen = v.trim().parse::<usize>().ok();
                            }
                        }
                    }
                    let Some(len) = clen else {
                        return;
                    };
                    let total = h_end + 4 + len;
                    if read_buf.len() < total {
                        break;
                    }
                    let body: Vec<u8> = read_buf.drain(..total).skip(h_end + 4).collect();
                    if let Ok(val) = serde_json::from_slice::<Value>(&body) {
                        if let Some(m) = val.get("method").and_then(Value::as_str) {
                            if let Ok(mut s) = seen_task.lock() {
                                s.push(m.to_string());
                            }
                        }
                        if tx_in.send(val).await.is_err() {
                            return;
                        }
                    }
                }
            }
        });
        let writer_task = tokio::spawn(async move {
            while let Some(bytes) = rx_out.recv().await {
                if w.write_all(&bytes).await.is_err() {
                    break;
                }
                if w.flush().await.is_err() {
                    break;
                }
            }
            let _ = w.shutdown().await;
        });
        Self {
            rx,
            raw_tx,
            bridge_tasks: vec![reader_task, writer_task],
            methods_seen,
        }
    }

    pub(super) async fn recv(&mut self) -> Value {
        tokio::time::timeout(Duration::from_secs(3), self.rx.recv())
            .await
            .expect("mock peer recv timed out")
            .expect("mock peer channel open")
    }

    pub(super) async fn try_recv(&mut self, wait: Duration) -> Option<Value> {
        tokio::time::timeout(wait, self.rx.recv())
            .await
            .ok()
            .flatten()
    }

    pub(super) async fn send_bytes(&self, bytes: Vec<u8>) {
        tokio::time::timeout(Duration::from_secs(3), self.raw_tx.send(bytes))
            .await
            .expect("send to mock writer timed out")
            .expect("mock writer open");
    }

    pub(super) async fn send_value(&self, v: Value) {
        self.send_bytes(mock_frame(&v)).await;
    }

    pub(super) async fn respond(&self, id: &Value, result: Value) {
        self.send_value(json!({"jsonrpc": "2.0", "id": id, "result": result}))
            .await;
    }

    pub(super) async fn notify(&self, method: &str, params: Value) {
        self.send_value(json!({"jsonrpc": "2.0", "method": method, "params": params}))
            .await;
    }

    pub(super) fn methods(&self) -> Vec<String> {
        self.methods_seen
            .lock()
            .map(|s| s.clone())
            .unwrap_or_default()
    }
}

impl Drop for MockPeer {
    fn drop(&mut self) {
        for h in self.bridge_tasks.drain(..) {
            h.abort();
        }
    }
}

pub(super) fn fast_timeouts() -> SessionTimeouts {
    SessionTimeouts {
        initialize: Duration::from_secs(3),
        request: Duration::from_secs(2),
        shutdown: Duration::from_secs(2),
        exit_grace: Duration::from_secs(1),
        pull_poll_interval: Duration::from_millis(15),
        pull_settle: Duration::from_millis(80),
    }
}

pub(super) fn new_duplex_session() -> (LspSession, MockPeer) {
    let (client, server) = tokio::io::duplex(262_144);
    let (cr, cw) = tokio::io::split(client);
    (
        LspSession::from_io(cr, cw, fast_timeouts()),
        MockPeer::new(server),
    )
}

pub(super) async fn peer_handshake(peer: &mut MockPeer, caps: Value) {
    let init = peer.recv().await;
    assert_eq!(
        init.get("method").and_then(Value::as_str),
        Some("initialize")
    );
    peer.respond(
        init.get("id").expect("init id"),
        json!({"capabilities": caps}),
    )
    .await;
    let initialized = peer.recv().await;
    assert_eq!(
        initialized.get("method").and_then(Value::as_str),
        Some("initialized")
    );
    assert!(
        initialized.get("id").is_none(),
        "initialized must be a notification without id"
    );
}

pub(super) fn pull_caps(enc: &str) -> Value {
    json!({
        "positionEncoding": enc,
        "diagnosticProvider": {"identifier": "mock"},
        "textDocumentSync": {"openClose": true, "change": 2}
    })
}
