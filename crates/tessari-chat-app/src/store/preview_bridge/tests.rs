//! Integration tests for `StorageStore` preview server bridge and `ChatStore` override.

use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use futures::stream::{self, BoxStream};
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_storage::Storage;
use tessari_chat_types::EngineId;
use tessari_chat_ui::views::ChatStore;

use crate::store::{StorageServices, StorageStore};

struct NoopEngine;

impl Engine for NoopEngine {
    fn stream_chat(
        &self,
        _request: ChatRequest,
    ) -> BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        Box::pin(stream::iter(vec![Ok(EngineEvent::Done)]))
    }
    fn context_window(&self) -> Option<u64> {
        Some(4096)
    }
}

struct CleanupDir(PathBuf);

impl Drop for CleanupDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

async fn open_storage(dir: &Path) -> Storage {
    Storage::open_tessarikv(dir)
        .await
        .expect("open isolated test storage")
}

fn build_store(storage: &Storage, base: &Path) -> StorageStore {
    let services = StorageServices {
        chats: storage.chats(),
        skills: storage.skills(),
        engines: storage.engines(),
        model_settings: storage.model_settings(),
        settings: storage.settings(),
        mcp_servers: storage.mcp_servers(),
        cloud_providers: storage.cloud_providers(),
    };
    StorageStore::new(
        services,
        base.join("engines"),
        vec![("installed", base.join("skills"))],
        std::sync::Arc::new(NoopEngine),
        EngineId::new("fake"),
        "fake".to_string(),
        tessari_chat_infrastructure::models_discovery::ModelDiscovery::default(),
    )
}

fn fetch_loopback(url: &str) -> (u16, String) {
    let rest = url.strip_prefix("http://").expect("http url");
    let (authority, tail) = rest.split_once('/').unwrap_or((rest, ""));
    let addr: std::net::SocketAddr = authority.parse().expect("socket addr");
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(2)).expect("connect");
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .expect("read timeout");
    let req = format!("GET /{tail} HTTP/1.1\r\nHost: {authority}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).expect("write request");
    stream.shutdown(std::net::Shutdown::Write).ok();
    let mut out = Vec::new();
    stream.read_to_end(&mut out).expect("read response");
    let text = String::from_utf8_lossy(&out).to_string();
    let code = text
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    let body = text
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_string())
        .unwrap_or_default();
    (code, body)
}

#[test]
fn storage_store_preview_bridge_serves_html_and_relative_assets_over_loopback() {
    crate::runtime::tokio_runtime().block_on(async {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let base =
            std::env::temp_dir().join(format!("tc-store-preview-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&base).expect("create base dir");
        let _guard = CleanupDir(base.clone());

        {
            let storage = open_storage(&base.join("db")).await;
            let store = build_store(&storage, &base);
            let site = base.join("site");
            fs::create_dir_all(&site).expect("mkdir site");
            fs::write(
                site.join("index.html"),
                "<h1>PreviewBridgeOK</h1><script src=\"app.js\"></script>",
            )
            .expect("write index.html");
            fs::write(site.join("app.js"), "window.__bridgeLoaded = 1;").expect("write app.js");
            let html_path = site.join("index.html");
            let html_str = html_path.to_string_lossy().to_string();

            let inherent = store.preview_html_url(&html_str).await;
            assert!(
                inherent.is_ok(),
                "expected preview URL for html file, got {inherent:?}"
            );
            let url = inherent.unwrap_or_default();
            assert!(url.starts_with("http://127.0.0.1:"), "loopback only: {url}");

            let trait_url = ChatStore::preview_url_for_html_file(&store, &html_str).await;
            assert!(
                trait_url.is_ok(),
                "ChatStore override must resolve preview URL, got {trait_url:?}"
            );

            let (code, body) = tokio::task::spawn_blocking({
                let u = url.clone();
                move || fetch_loopback(&u)
            })
            .await
            .expect("spawn fetch task");
            assert_eq!(code, 200, "entry HTML served with 200");
            assert!(body.contains("<h1>PreviewBridgeOK</h1>"), "body: {body}");

            let js_url = url.replace("index.html", "app.js");
            let (js_code, js_body) = tokio::task::spawn_blocking(move || fetch_loopback(&js_url))
                .await
                .expect("spawn js fetch task");
            assert_eq!(js_code, 200);
            assert!(js_body.contains("window.__bridgeLoaded = 1;"));

            // Non-HTML entry and missing files are refused cleanly.
            let txt_path = site.join("readme.txt");
            fs::write(&txt_path, "not html").expect("write txt");
            let non_html = store.preview_html_url(&txt_path.to_string_lossy()).await;
            assert!(non_html.is_err(), "non-.html entry refused");
            let missing = store
                .preview_html_url(&site.join("missing.html").to_string_lossy())
                .await;
            assert!(missing.is_err(), "missing html entry refused");
        }
    });
}
