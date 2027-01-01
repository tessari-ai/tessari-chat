//! Loopback HTTP integration tests for `PreviewServer` serving and lifecycle.

use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::time::Duration;

use super::codec::{mime_for_path, percent_decode_strict, percent_encode_path};
use super::PreviewServer;

pub(super) struct TempDir {
    pub(super) path: PathBuf,
}

impl TempDir {
    pub(super) fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "tc-preview-{label}-{}",
            uuid::Uuid::new_v4().simple()
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    pub(super) fn canonical(&self) -> PathBuf {
        fs::canonicalize(&self.path).expect("canonical temp dir")
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub(super) fn raw_http(addr: SocketAddr, request: &[u8]) -> std::io::Result<Vec<u8>> {
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(2))?;
    stream.set_read_timeout(Some(Duration::from_secs(4)))?;
    stream.set_write_timeout(Some(Duration::from_secs(4)))?;
    stream.write_all(request)?;
    stream.shutdown(std::net::Shutdown::Write)?;
    let mut out = Vec::new();
    stream.read_to_end(&mut out)?;
    Ok(out)
}

pub(super) fn status_of(resp: &[u8]) -> Option<u16> {
    let text = std::str::from_utf8(resp).ok()?;
    let line = text.split("\r\n").next()?;
    let code = line.strip_prefix("HTTP/1.1 ")?.split(' ').next()?;
    code.parse::<u16>().ok()
}

pub(super) fn header_of(resp: &[u8], name: &str) -> Option<String> {
    let end = resp.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = std::str::from_utf8(&resp[..end]).ok()?;
    for line in head.split("\r\n").skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case(name) {
                return Some(v.trim().to_string());
            }
        }
    }
    None
}

pub(super) fn body_of(resp: &[u8]) -> &[u8] {
    match resp.windows(4).position(|w| w == b"\r\n\r\n") {
        Some(idx) => &resp[idx + 4..],
        None => &[],
    }
}

pub(super) fn http_url(url: &str, method: &str, host_override: Option<&str>) -> Vec<u8> {
    let rest = url.strip_prefix("http://").expect("http url scheme");
    let (authority, tail) = match rest.split_once('/') {
        Some((a, t)) => (a, format!("/{t}")),
        None => (rest, "/".to_string()),
    };
    let addr: SocketAddr = authority.parse().expect("loopback socket addr in url");
    let host = host_override.unwrap_or(authority);
    let req = format!("{method} {tail} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n");
    raw_http(addr, req.as_bytes()).expect("http request completes")
}

pub(super) fn base_token_url(server: &PreviewServer, root: &Path) -> String {
    let u = server.url_for_entry(root, Path::new("index.html"));
    match u.rsplit_once('/') {
        Some((prefix, _)) => prefix.to_string(),
        None => u,
    }
}

#[test]
fn serves_html_with_mime_cache_and_security_headers() {
    let dir = TempDir::new("html");
    fs::write(
        dir.path.join("index.html"),
        "<!doctype html><title>Game</title><canvas id=c></canvas>",
    )
    .expect("write html");
    let server = PreviewServer::start().expect("start preview server");
    assert_eq!(
        server.local_addr().ip(),
        std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST)
    );

    let url = server.url_for_entry(&dir.canonical(), Path::new("index.html"));
    assert!(
        url.starts_with("http://127.0.0.1:"),
        "unexpected url: {url}"
    );
    assert!(
        url.contains("index.html"),
        "url should name entry file: {url}"
    );

    let resp = http_url(&url, "GET", None);
    assert_eq!(status_of(&resp), Some(200));
    assert_eq!(
        header_of(&resp, "Content-Type").as_deref(),
        Some("text/html; charset=utf-8")
    );
    assert_eq!(
        header_of(&resp, "Cache-Control").as_deref(),
        Some("no-store")
    );
    assert_eq!(
        header_of(&resp, "X-Content-Type-Options").as_deref(),
        Some("nosniff")
    );
    assert_eq!(
        header_of(&resp, "Access-Control-Allow-Origin").as_deref(),
        Some("*")
    );
    assert!(String::from_utf8_lossy(body_of(&resp)).contains("<canvas id=c></canvas>"));
}

#[test]
fn serves_relative_assets_with_correct_mime_types() {
    let dir = TempDir::new("assets");
    fs::create_dir_all(dir.path.join("js")).expect("mkdir js");
    fs::create_dir_all(dir.path.join("css")).expect("mkdir css");
    fs::write(
        dir.path.join("index.html"),
        "<script src=\"js/app.js\"></script>",
    )
    .expect("write html");
    fs::write(dir.path.join("js/app.js"), "export const ok = 42;").expect("write js");
    fs::write(
        dir.path.join("css/style.css"),
        "body { background: #123456; }",
    )
    .expect("write css");
    fs::write(dir.path.join("game.wasm"), [0u8, 97, 115, 109]).expect("write wasm");

    let server = PreviewServer::start().expect("start preview server");
    let root = dir.canonical();

    let js_url = server.url_for_entry(&root, Path::new("js/app.js"));
    let js_resp = http_url(&js_url, "GET", None);
    assert_eq!(status_of(&js_resp), Some(200));
    assert_eq!(
        header_of(&js_resp, "Content-Type").as_deref(),
        Some("text/javascript; charset=utf-8")
    );
    assert_eq!(body_of(&js_resp), b"export const ok = 42;");

    let css_url = server.url_for_entry(&root, Path::new("css/style.css"));
    let css_resp = http_url(&css_url, "GET", None);
    assert_eq!(status_of(&css_resp), Some(200));
    assert_eq!(
        header_of(&css_resp, "Content-Type").as_deref(),
        Some("text/css; charset=utf-8")
    );

    let wasm_url = server.url_for_entry(&root, Path::new("game.wasm"));
    let wasm_resp = http_url(&wasm_url, "GET", None);
    assert_eq!(status_of(&wasm_resp), Some(200));
    assert_eq!(
        header_of(&wasm_resp, "Content-Type").as_deref(),
        Some("application/wasm")
    );
}

#[test]
fn head_request_sends_headers_without_body_and_root_slash_serves_index() {
    let dir = TempDir::new("head");
    fs::write(dir.path.join("index.html"), "0123456789").expect("write html");
    let server = PreviewServer::start().expect("start preview server");
    let base = base_token_url(&server, &dir.canonical());

    let head_resp = http_url(&format!("{base}/index.html"), "HEAD", None);
    assert_eq!(status_of(&head_resp), Some(200));
    assert_eq!(
        header_of(&head_resp, "Content-Length").as_deref(),
        Some("10")
    );
    assert_eq!(body_of(&head_resp), b"");

    let slash_resp = http_url(&format!("{base}/"), "GET", None);
    assert_eq!(status_of(&slash_resp), Some(200));
    assert_eq!(body_of(&slash_resp), b"0123456789");
}

#[test]
fn query_string_ignored_and_literal_percent3f_filename_preserved() {
    let dir = TempDir::new("query");
    fs::write(dir.path.join("app.js"), "console.log('fresh');").expect("write app.js");
    fs::write(dir.path.join("q?mark.html"), "literal question mark").expect("write q?mark.html");
    let server = PreviewServer::start().expect("start preview server");
    let root = dir.canonical();

    let js_url = server.url_for_entry(&root, Path::new("app.js"));
    let resp = http_url(&format!("{js_url}?v=12345#frag"), "GET", None);
    assert_eq!(status_of(&resp), Some(200));
    assert_eq!(body_of(&resp), b"console.log('fresh');");

    let special_url = server.url_for_entry(&root, Path::new("q?mark.html"));
    assert!(
        special_url.contains("%3F"),
        "question mark must be encoded: {special_url}"
    );
    let special_resp = http_url(&special_url, "GET", None);
    assert_eq!(status_of(&special_resp), Some(200));
    assert_eq!(body_of(&special_resp), b"literal question mark");
}

#[test]
fn parallel_requests_are_served_concurrently() {
    let dir = TempDir::new("parallel");
    fs::write(dir.path.join("index.html"), "parallel-ok").expect("write html");
    let server = PreviewServer::start().expect("start preview server");
    let url = server.url_for_entry(&dir.canonical(), Path::new("index.html"));
    assert!(
        url.starts_with("http://127.0.0.1:"),
        "unexpected url: {url}"
    );

    let mut workers = Vec::new();
    for _ in 0..12 {
        let u = url.clone();
        workers.push(
            std::thread::Builder::new()
                .name("preview-test-client".to_string())
                .spawn(move || {
                    let resp = http_url(&u, "GET", None);
                    (status_of(&resp), body_of(&resp).to_vec())
                })
                .expect("spawn test client thread"),
        );
    }
    for w in workers {
        let (status, body) = w.join().expect("join client thread");
        assert_eq!(status, Some(200));
        assert_eq!(body, b"parallel-ok");
    }
}

#[test]
fn drop_shuts_down_server_and_frees_loopback_port() {
    let dir = TempDir::new("drop");
    fs::write(dir.path.join("index.html"), "bye").expect("write html");
    let server = PreviewServer::start().expect("start preview server");
    let addr = server.local_addr();
    let url = server.url_for_entry(&dir.canonical(), Path::new("index.html"));
    let before = http_url(&url, "GET", None);
    assert_eq!(status_of(&before), Some(200));

    drop(server);

    assert!(
        TcpStream::connect_timeout(&addr, Duration::from_millis(500)).is_err(),
        "server must stop accepting connections after drop"
    );
    let rebound = TcpListener::bind(addr);
    assert!(
        rebound.is_ok(),
        "loopback port must be rebindable after drop"
    );
}

#[test]
fn codec_percent_and_mime_helpers_behave_precisely() {
    assert_eq!(
        percent_encode_path(Path::new("sub dir/app.js")),
        "sub%20dir/app.js"
    );
    assert_eq!(
        percent_decode_strict("sub%20dir/app.js"),
        Some("sub dir/app.js".to_string())
    );
    assert_eq!(percent_decode_strict("bad%2"), None);
    assert_eq!(percent_decode_strict("bad%ZZ"), None);
    assert_eq!(percent_decode_strict("nul%00byte"), None);
    assert_eq!(percent_decode_strict("ctrl%1Fchar"), None);
    assert_eq!(
        mime_for_path(Path::new("index.html")),
        "text/html; charset=utf-8"
    );
    assert_eq!(
        mime_for_path(Path::new("app.mjs")),
        "text/javascript; charset=utf-8"
    );
    assert_eq!(
        mime_for_path(Path::new("style.css")),
        "text/css; charset=utf-8"
    );
}
