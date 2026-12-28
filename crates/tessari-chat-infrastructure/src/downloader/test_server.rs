use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::hf::{DownloadProgress, DownloadStream};
use futures::StreamExt;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::Notify;
use tokio::task::JoinHandle;

use super::DownloadItem;
use super::DownloadSource;

pub(crate) struct LoopServer {
    pub(crate) base_url: String,
    pub(crate) reqs: Arc<Mutex<Vec<String>>>,
    pub(crate) stalled_eof: Arc<Notify>,
    handle: JoinHandle<()>,
}

impl Drop for LoopServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

async fn read_request_head(sock: &mut tokio::net::TcpStream) -> String {
    let mut buf = Vec::new();
    let mut chunk = [0_u8; 1024];
    while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
        match tokio::time::timeout(Duration::from_secs(3), sock.read(&mut chunk)).await {
            Ok(Ok(n)) if n > 0 => buf.extend_from_slice(&chunk[..n]),
            _ => break,
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

struct StallCfg {
    path: Option<String>,
    attempts: AtomicUsize,
    eof: Arc<Notify>,
}

async fn serve_conn(
    mut sock: tokio::net::TcpStream,
    bodies: BTreeMap<String, Vec<u8>>,
    reqs: Arc<Mutex<Vec<String>>>,
    stall: Arc<StallCfg>,
) {
    let head = read_request_head(&mut sock).await;
    let path = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .unwrap_or("")
        .to_string();
    let is_probe = head.to_ascii_lowercase().contains("range: bytes=0-0");
    if let Ok(mut g) = reqs.lock() {
        g.push(path.clone());
    }
    let Some(body) = bodies.get(&path).cloned() else {
        let _ = sock
            .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            .await;
        return;
    };
    let stall_me = !is_probe
        && stall.path.as_deref() == Some(path.as_str())
        && stall.attempts.fetch_add(1, Ordering::SeqCst) == 0;
    if stall_me {
        let declared = body.len().saturating_mul(4).max(body.len());
        let hdr =
            format!("HTTP/1.1 200 OK\r\nContent-Length: {declared}\r\nConnection: close\r\n\r\n");
        let mut out = hdr.into_bytes();
        let prefix = body.len().min(400_000);
        out.extend_from_slice(&body[..prefix]);
        if sock.write_all(&out).await.is_ok() {
            let mut scratch = [0_u8; 1024];
            let _ = tokio::time::timeout(Duration::from_secs(15), sock.read(&mut scratch)).await;
        }
        stall.eof.notify_one();
        return;
    }

    if is_probe && !body.is_empty() {
        let hdr = format!(
            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-0/{}\r\nContent-Length: 1\r\nConnection: close\r\n\r\n",
            body.len()
        );
        let mut out = hdr.into_bytes();
        out.push(body[0]);
        let _ = sock.write_all(&out).await;
        return;
    }
    let hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let mut out = hdr.into_bytes();
    out.extend_from_slice(&body);
    let _ = sock.write_all(&out).await;
}

pub(crate) async fn start_loop_server(
    bodies: BTreeMap<String, Vec<u8>>,
    stall_path_once: Option<String>,
) -> LoopServer {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let reqs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let stalled_eof = Arc::new(Notify::new());
    let stall = Arc::new(StallCfg {
        path: stall_path_once,
        attempts: AtomicUsize::new(0),
        eof: Arc::clone(&stalled_eof),
    });
    let reqs_task = Arc::clone(&reqs);
    let handle = tokio::spawn(async move {
        loop {
            let Ok(Ok((sock, _))) =
                tokio::time::timeout(Duration::from_secs(5), listener.accept()).await
            else {
                break;
            };
            tokio::spawn(serve_conn(
                sock,
                bodies.clone(),
                Arc::clone(&reqs_task),
                Arc::clone(&stall),
            ));
        }
    });
    LoopServer {
        base_url: format!("http://{addr}"),
        reqs,
        stalled_eof,
        handle,
    }
}

pub(crate) fn temp_root(tag: &str) -> PathBuf {
    static N: AtomicUsize = AtomicUsize::new(1);
    let n = N.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("dl-pack-{tag}-{}-{n}", std::process::id()))
}

pub(crate) fn count_requests(reqs: &Arc<Mutex<Vec<String>>>, needle: &str) -> usize {
    reqs.lock()
        .map(|g| g.iter().filter(|p| p.contains(needle)).count())
        .unwrap_or(usize::MAX)
}

pub(crate) async fn collect_stream(
    stream: DownloadStream,
) -> Vec<Result<DownloadProgress, String>> {
    tokio::time::timeout(Duration::from_secs(15), stream.collect::<Vec<_>>())
        .await
        .expect("stream finished before timeout")
}

pub(crate) fn fixture_bodies() -> BTreeMap<String, Vec<u8>> {
    let mut bodies = BTreeMap::new();
    bodies.insert("/files/trunk".to_string(), vec![11_u8; 10_000]);
    bodies.insert("/files/draft".to_string(), vec![22_u8; 6_000]);
    bodies.insert("/files/tokenizer.json".to_string(), vec![33_u8; 2_048]);
    bodies
}

pub(crate) fn http_items(base: &str) -> Vec<DownloadItem> {
    vec![
        DownloadItem {
            source: DownloadSource::Http {
                url: format!("{base}/files/trunk"),
            },
            relative_path: "iq3_xxs/trunk.q4iq".to_string(),
            size_bytes: 10_000,
        },
        DownloadItem {
            source: DownloadSource::Http {
                url: format!("{base}/files/draft"),
            },
            relative_path: "iq3_xxs/draft.q4iq".to_string(),
            size_bytes: 6_000,
        },
        DownloadItem {
            source: DownloadSource::Http {
                url: format!("{base}/files/tokenizer.json"),
            },
            relative_path: "tokenizer-compat/tokenizer.json".to_string(),
            size_bytes: 2_048,
        },
    ]
}
