//! StorageStore cloud engine activation and stream_reply integration tests.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use futures::StreamExt;
use serde_json::Value;
use tessari_chat_core::chats::Role;
use tessari_chat_types::CloudModelOption;
use tessari_chat_ui::views::{ChatStore, StreamEvent};
use tessari_chat_ui::{ComposerEffort, ComposerMode};

use crate::mcp_manager_http_fixture::{LHttpResp, LoopbackHttp};

use super::cloud_engine_test_support::{
    make_store, ok_or_panic, run_text_stream, sse_chunk, sse_reply_raw, KEY,
};

struct TwoPhaseSse {
    base_url: String,
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    gate_tx: mpsc::Sender<()>,
}

impl TwoPhaseSse {
    fn start(first: String, second: String) -> Self {
        let listener =
            std::net::TcpListener::bind("127.0.0.1:0").unwrap_or_else(|e| panic!("bind: {e}"));
        listener
            .set_nonblocking(false)
            .unwrap_or_else(|e| panic!("blocking listener: {e}"));
        let addr = listener
            .local_addr()
            .unwrap_or_else(|e| panic!("local addr: {e}"));
        let stop = Arc::new(AtomicBool::new(false));
        let (tx_gate, rx_gate) = mpsc::channel::<()>();
        let st = Arc::clone(&stop);
        // bgv-allow(raw-thread-spawn): test-only blocking loopback SSE server with channel gate for Stop test
        let handle = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
                use std::io::{Read, Write};
                let mut head = Vec::new();
                let mut b = [0_u8; 1];
                while !head.ends_with(b"\r\n\r\n") && head.len() < 65_536 {
                    match stream.read(&mut b) {
                        Ok(1) => head.push(b[0]),
                        _ => break,
                    }
                }
                let hs = String::from_utf8_lossy(&head).into_owned();
                let cl = hs
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        if k.eq_ignore_ascii_case("content-length") {
                            v.trim().parse::<usize>().ok()
                        } else {
                            None
                        }
                    })
                    .unwrap_or(0);
                let mut body = vec![0_u8; cl];
                let _ = stream.read_exact(&mut body);
                let total = first.len().saturating_add(second.len());
                let hdr = format!("HTTP/1.1 200 OK\r\nContent-Length: {total}\r\nConnection: close\r\nContent-Type: text/event-stream\r\n\r\n");
                let _ = stream.write_all(hdr.as_bytes());
                let _ = stream.write_all(first.as_bytes());
                let _ = stream.flush();
                let deadline = std::time::Instant::now() + Duration::from_secs(10);
                while !st.load(Ordering::SeqCst) && std::time::Instant::now() < deadline {
                    match rx_gate.recv_timeout(Duration::from_millis(25)) {
                        Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    }
                }
                let _ = stream.write_all(second.as_bytes());
                let _ = stream.flush();
            }
        });
        Self {
            base_url: format!("http://127.0.0.1:{}", addr.port()),
            addr,
            stop,
            handle: Some(handle),
            gate_tx: tx_gate,
        }
    }

    fn release(&self) {
        let _ = self.gate_tx.send(());
    }
}

impl Drop for TwoPhaseSse {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = std::net::TcpStream::connect_timeout(&self.addr, Duration::from_millis(100));
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cloud_connect_openai_stream_reply_persists_text_and_preserves_last_model_path() {
    let srv = LoopbackHttp::start(|_| {
        sse_reply_raw(format!(
            "{}data: [DONE]\n\n",
            sse_chunk("CLOUD_REPLY_OK", Some("stop"))
        ))
    });
    let (store, storage, tmp) = make_store().await;
    let seed_settings = serde_json::json!({"last_model_path": "/tmp/original-local.gguf"});
    storage
        .settings()
        .set("app_settings", &seed_settings)
        .await
        .unwrap_or_else(|e| panic!("seed settings: {e}"));
    let before_settings = storage
        .settings()
        .get::<Value>("app_settings")
        .await
        .unwrap_or_else(|e| panic!("get settings: {e}"));

    let rows = ok_or_panic(
        store
            .cloud_save({
                let mut f =
                    tessari_chat_ui::cloud_state::CloudProviderFormDraft::for_preset("moonshot");
                f.base_url = srv.url("/v1");
                f.api_key = KEY.to_string();
                f
            })
            .await,
    )
    .await;
    let id = rows[0].id.clone();
    storage
        .cloud_providers()
        .replace_models_cache(
            &id,
            vec![CloudModelOption {
                id: "kimi-k2".to_string(),
                label: "k2".to_string(),
                context_length: Some(131072),
                owned_by: None,
                supports_images: None,
            }],
        )
        .await
        .unwrap_or_else(|e| panic!("seed models: {e}"));

    let label = ok_or_panic(store.cloud_connect(id.clone(), "kimi-k2".to_string()).await).await;
    assert!(
        label.ends_with(" / kimi-k2"),
        "label is `<display> / <model_id>`: {label}"
    );

    let chat = ok_or_panic(store.create_chat(None).await).await;
    let chat_id = chat.id();
    let events = run_text_stream(&store, chat_id, "hello cloud").await;
    let errs: Vec<&String> = events.iter().filter_map(|e| e.as_ref().err()).collect();
    assert!(errs.is_empty(), "no stream errors: {errs:?}");

    let saved_chat = storage
        .chats()
        .get_chat(chat_id)
        .await
        .unwrap_or_else(|e| panic!("get chat: {e}"));
    let assistant_text: String = saved_chat
        .messages()
        .iter()
        .filter(|m| m.role() == Role::Assistant)
        .map(|m| m.content())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        assistant_text.contains("CLOUD_REPLY_OK"),
        "assistant reply persisted from cloud stream: {assistant_text}"
    );

    assert_eq!(
        srv.snapshot().len(),
        1,
        "exactly 1 chat POST hit loopback cloud"
    );
    let reqs = srv.snapshot();
    let r0 = &reqs[0];
    assert_eq!(r0.path, "/v1/chat/completions");
    assert_eq!(
        r0.headers.get("authorization").map(String::as_str),
        Some("Bearer test-key-0001")
    );
    assert!(
        !r0.headers.contains_key("x-api-key"),
        "no x-api-key on OpenAI chat"
    );
    let body: Value =
        serde_json::from_str(&r0.raw_body).unwrap_or_else(|e| panic!("req json: {e}"));
    assert_eq!(
        body.get("model").and_then(Value::as_str),
        Some("kimi-k2"),
        "wire model is bound model id, not label: {body}"
    );

    let snap = ok_or_panic(store.server_snapshot().await).await;
    assert_eq!(
        snap.context_window,
        Some(131072),
        "Server snapshot context_window reads active cloud engine"
    );

    let after_settings = storage
        .settings()
        .get::<Value>("app_settings")
        .await
        .unwrap_or_else(|e| panic!("get settings 2: {e}"));
    assert_eq!(
        before_settings, after_settings,
        "cloud_connect never writes app_settings / last_model_path"
    );
    let log_file = tmp.0.join("logs/events.log");
    if log_file.exists() {
        let log_body = std::fs::read_to_string(&log_file).unwrap_or_default();
        assert!(
            !log_body.contains(KEY),
            "events.log must never contain API key"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cloud_connect_anthropic_stream_reply_uses_messages_wire() {
    let anth_sse = concat!(
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":4,\"output_tokens\":1}}}\n\n",
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\"}}\n\n",
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ANTH_CLOUD_OK\"}}\n\n",
        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":8}}\n\n",
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
    );
    let body_s = anth_sse.to_string();
    let srv = LoopbackHttp::start(move |_| sse_reply_raw(body_s.clone()));
    let (store, storage, _tmp) = make_store().await;
    let rows = ok_or_panic(
        store
            .cloud_save({
                let mut f =
                    tessari_chat_ui::cloud_state::CloudProviderFormDraft::for_preset("anthropic");
                f.base_url = srv.url("/v1");
                f.api_key = KEY.to_string();
                f
            })
            .await,
    )
    .await;
    let id = rows[0].id.clone();
    let _ = ok_or_panic(store.cloud_connect(id, "claude-k2-test".to_string()).await).await;
    let chat = ok_or_panic(store.create_chat(None).await).await;
    let chat_id = chat.id();
    let events = run_text_stream(&store, chat_id, "hi").await;
    assert!(
        events.iter().all(|e| e.is_ok()),
        "no stream errors on anthropic: {events:?}"
    );
    let saved = storage
        .chats()
        .get_chat(chat_id)
        .await
        .unwrap_or_else(|e| panic!("get chat: {e}"));
    let text: String = saved
        .messages()
        .iter()
        .filter(|m| m.role() == Role::Assistant)
        .map(|m| m.content())
        .collect();
    assert!(
        text.contains("ANTH_CLOUD_OK"),
        "anthropic assistant text persisted: {text}"
    );
    assert_eq!(srv.snapshot().len(), 1);
    let r = &srv.snapshot()[0];
    assert_eq!(r.path, "/v1/messages");
    assert_eq!(
        r.headers.get("x-api-key").map(String::as_str),
        Some("test-key-0001")
    );
    assert!(
        !r.headers.contains_key("authorization"),
        "no Bearer on Anthropic chat"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cloud_connect_401_error_never_logs_key_to_events_log_or_file() {
    let body = format!("{{\"error\":\"token {KEY} rejected\"}}");
    let srv = LoopbackHttp::start(move |_| LHttpResp::Raw {
        status: 401,
        headers: vec![("Content-Type".to_string(), "application/json".to_string())],
        body: body.clone().into_bytes(),
    });
    let (store, _storage, tmp) = make_store().await;
    let rows = ok_or_panic(
        store
            .cloud_save({
                let mut f =
                    tessari_chat_ui::cloud_state::CloudProviderFormDraft::for_preset("moonshot");
                f.base_url = srv.url("/v1");
                f.api_key = KEY.to_string();
                f
            })
            .await,
    )
    .await;
    let id = rows[0].id.clone();
    let _ = ok_or_panic(store.cloud_connect(id, "k2".to_string()).await).await;
    let chat = ok_or_panic(store.create_chat(None).await).await;
    let events = run_text_stream(&store, chat.id(), "trigger 401").await;
    let err_texts: Vec<String> = events
        .iter()
        .filter_map(|e| e.as_ref().err().cloned())
        .collect();
    assert!(
        !err_texts.is_empty(),
        "401 produced at least one stream Err: {events:?}"
    );
    for et in &err_texts {
        assert!(!et.contains(KEY), "stream Err leaked key: {et}");
    }
    let activity = ok_or_panic(store.event_log().await).await;
    let joined = activity.join("\n");
    assert!(
        !joined.contains(KEY),
        "activity event_log leaked key: {joined}"
    );
    let file_path = tmp.0.join("logs/events.log");
    if file_path.exists() {
        let content = std::fs::read_to_string(&file_path).unwrap_or_default();
        assert!(
            !content.contains(KEY),
            "events.log file leaked key: {content}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cloud_connect_cancel_persists_only_partial_text() {
    let first = sse_chunk("PARTIAL_", None);
    let second = format!(
        "{}\ndata: [DONE]\n\n",
        sse_chunk("SHOULD_NOT_PERSIST", Some("stop"))
    );
    let two = TwoPhaseSse::start(first, second);
    let (store, storage, _tmp) = make_store().await;
    let rows = ok_or_panic(
        store
            .cloud_save({
                let mut f =
                    tessari_chat_ui::cloud_state::CloudProviderFormDraft::for_preset("moonshot");
                f.base_url = two.base_url.clone();
                f.api_key = KEY.to_string();
                f
            })
            .await,
    )
    .await;
    let id = rows[0].id.clone();
    let _ = ok_or_panic(store.cloud_connect(id, "m-cancel".to_string()).await).await;
    let chat = ok_or_panic(store.create_chat(None).await).await;
    let chat_id = chat.id();

    let mut stream = store.stream_reply(
        chat_id,
        "cancel test".to_string(),
        Vec::new(),
        ComposerMode::ChatOnly,
        ComposerEffort::High,
        None,
    );
    let got_partial = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            match stream.next().await {
                Some(Ok(StreamEvent::Token(t))) if t.contains("PARTIAL_") => break true,
                Some(Err(e)) => panic!("unexpected stream error before partial token: {e}"),
                Some(Ok(_)) => continue,
                None => break false,
            }
        }
    })
    .await
    .unwrap_or_else(|_| panic!("timed out waiting for PARTIAL_ token"));
    assert!(got_partial, "received partial token");

    store.cancel_reply();
    two.release();

    tokio::time::timeout(Duration::from_secs(5), async {
        while stream.next().await.is_some() {}
    })
    .await
    .unwrap_or_else(|_| panic!("stream did not finish after cancel"));
    drop(stream);

    let saved = storage
        .chats()
        .get_chat(chat_id)
        .await
        .unwrap_or_else(|e| panic!("get chat: {e}"));
    let assistant_text: String = saved
        .messages()
        .iter()
        .filter(|m| m.role() == Role::Assistant)
        .map(|m| m.content())
        .collect::<Vec<_>>()
        .join("");
    assert!(
        assistant_text.contains("PARTIAL_"),
        "partial text persisted: {assistant_text}"
    );
    assert!(
        !assistant_text.contains("SHOULD_NOT_PERSIST"),
        "post-cancel text never persisted: {assistant_text}"
    );
}
