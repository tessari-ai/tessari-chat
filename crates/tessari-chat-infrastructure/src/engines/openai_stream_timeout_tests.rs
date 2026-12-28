//! Loopback tests for local OpenAI-compatible chat stream timeouts and error cause chains.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::mpsc;
use std::time::Duration;

use futures::StreamExt;
use tessari_chat_core::chats::{ChatMessage, Role};
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_types::{ChatId, EngineId, MessageId};

fn chat_request() -> ChatRequest {
    ChatRequest::new(
        ChatId::new(),
        EngineId::new("test-local"),
        vec![ChatMessage::new(
            MessageId::new(),
            ChatId::new(),
            Role::User,
            "hi".to_string(),
            std::time::SystemTime::now(),
        )
        .expect("valid user message")],
        "test-model",
    )
    .expect("valid chat request")
}

fn sse_content(text: &str) -> String {
    format!(
        "data: {{\"id\":\"x\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{text}\"}}}}]}}\n\n"
    )
}

async fn collect_events(
    engine: &super::OpenAiCompatibleEngine,
) -> Vec<tessari_chat_core::Result<EngineEvent>> {
    let stream = engine.stream_chat(chat_request());
    tokio::time::timeout(Duration::from_secs(10), stream.collect::<Vec<_>>())
        .await
        .expect("stream completes within 10s outer guard")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_truncated_stream_body_error_includes_source_chain_not_bare_decode_text() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().expect("addr").port();
    let server = std::thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut buf = [0u8; 8192];
            let _ = stream.read(&mut buf);
            let head = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 9999\r\nConnection: close\r\n\r\n";
            let _ = stream.write_all(head);
            let _ =
                stream.write_all(b"data: {\"id\":\"x\",\"choices\":[{\"delta\":{\"content\":\"par");
            let _ = stream.flush();
            let _ = stream.shutdown(std::net::Shutdown::Both);
        }
    });

    let engine = super::OpenAiCompatibleEngine::new(
        EngineId::new("test-local"),
        format!("http://127.0.0.1:{port}/v1"),
        "test-model",
    )
    .expect("engine");
    let events = collect_events(&engine).await;
    server.join().expect("mock server thread finished");

    let msg = events
        .iter()
        .filter_map(|e| e.as_ref().err())
        .map(ToString::to_string)
        .find(|m| m.contains("engine error:"))
        .unwrap_or_else(|| panic!("truncated body must produce engine error event: {events:?}"));
    assert!(
        msg.contains("local model stream read failed:"),
        "error names stream read failure, got: {msg}"
    );
    assert!(
        msg.contains("error decoding response body:"),
        "error includes reqwest source() chain after top decode text, got: {msg}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_stream_survives_long_pause_between_sse_chunks_without_total_or_idle_timeout() {
    // Sender `keepalive_tx` stays alive until after collect finishes, so server's
    // recv_timeout(650ms) elapses for the full 650ms without any sleep call.
    let (keepalive_tx, hold_rx) = mpsc::channel::<()>();
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().expect("addr").port();
    let handle = std::thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut buf = [0u8; 8192];
            let _ = stream.read(&mut buf);
            let first = sse_content("PART_ONE");
            let tail = format!("{}data: [DONE]\n\n", sse_content("PART_TWO"));
            let total = first.len().saturating_add(tail.len());
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {total}\r\nConnection: close\r\n\r\n"
            );
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(first.as_bytes());
            let _ = stream.flush();
            let _ = hold_rx.recv_timeout(Duration::from_millis(650));
            let tail_send = tail;
            let _ = stream.write_all(tail_send.as_bytes());
            let _ = stream.flush();
            let _ = stream.shutdown(std::net::Shutdown::Both);
        }
    });

    let engine = super::OpenAiCompatibleEngine::new(
        EngineId::new("test-local"),
        format!("http://127.0.0.1:{port}/v1"),
        "test-model",
    )
    .expect("engine");
    let events = collect_events(&engine).await;
    drop(keepalive_tx);
    handle.join().expect("server thread finished");

    let errs: Vec<String> = events
        .iter()
        .filter_map(|e| e.as_ref().err())
        .map(ToString::to_string)
        .collect();
    assert!(
        errs.is_empty(),
        "650ms pause between chunks must not abort stream: {errs:?}"
    );
    let tokens: String = events
        .iter()
        .filter_map(|e| match e {
            Ok(EngineEvent::Token { delta }) => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(
        tokens, "PART_ONEPART_TWO",
        "both SSE chunks delivered as tokens"
    );
}
