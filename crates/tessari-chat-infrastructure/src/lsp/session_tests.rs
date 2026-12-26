use super::session_test_support::*;
use super::*;
use crate::lsp::CheckStatus;
use serde_json::{json, Value};

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn initialize_handshake_negotiates_encodings_and_capabilities() {
    let (s1, mut p1) = new_duplex_session();
    let root = std::env::temp_dir();
    let peer_task = tokio::spawn(async move {
        let init = p1.recv().await;
        assert_eq!(
            init.pointer("/params/capabilities/general/positionEncodings")
                .cloned(),
            Some(json!(["utf-8", "utf-16"]))
        );
        assert!(init
            .pointer("/params/capabilities/textDocument/diagnostic")
            .is_some());
        assert_eq!(
            init.pointer("/params/workspaceFolders/0/uri"),
            init.pointer("/params/rootUri")
        );
        p1.respond(
            init.get("id").expect("id"),
            json!({"capabilities": pull_caps("utf-8")}),
        )
        .await;
        let _ = p1.recv().await;
    });
    let caps = s1
        .initialize(&root, json!({}), Duration::from_secs(2))
        .await
        .expect("initialize ok");
    peer_task.await.expect("peer task ok");
    assert_eq!(caps.position_encoding, PositionEncoding::Utf8);
    assert!(caps.supports_pull);
    assert!(caps.supports_sync);
    s1.shutdown().await;

    let (s2, mut p2) = new_duplex_session();
    let peer_task2 = tokio::spawn(async move {
        peer_handshake(&mut p2, json!({"textDocumentSync": 0})).await;
    });
    let caps2 = s2
        .initialize(&root, Value::Null, Duration::from_secs(2))
        .await
        .expect("initialize 2 ok");
    peer_task2.await.expect("peer task 2 ok");
    assert_eq!(caps2.position_encoding, PositionEncoding::Utf16);
    assert!(!caps2.supports_pull);
    assert!(!caps2.supports_sync);
    s2.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn server_requests_answered_correctly_with_fragmented_io() {
    let (s, mut p) = new_duplex_session();
    let refresh_before_init = s.refresh_generation();
    let peer_task = tokio::spawn(async move {
        let init = p.recv().await;
        let id = init.get("id").expect("id").clone();
        let body = serde_json::to_vec(&json!({"jsonrpc":"2.0","id":id,"result":{"capabilities":{"diagnosticProvider":{"identifier":"m"},"positionEncoding":"utf-16","textDocumentSync":1}}})).expect("ser");
        let mut frame = format!("Content-Length: {}\r\n\r\n", body.len()).into_bytes();
        frame.extend_from_slice(&body);
        for part in frame.chunks(3) {
            p.send_bytes(part.to_vec()).await;
            tokio::task::yield_now().await;
        }
        p.send_value(json!({"jsonrpc":"2.0","id":1001,"method":"window/workDoneProgress/create","params":{"token":"t1"}})).await;
        p.send_value(json!({"jsonrpc":"2.0","id":1002,"method":"window/showMessageRequest","params":{"type":3,"message":"привет 🚀"}})).await;
        p.send_value(json!({"jsonrpc":"2.0","id":1003,"method":"client/registerCapability","params":{"registrations":[]}})).await;
        p.send_value(json!({"jsonrpc":"2.0","id":1004,"method":"workspace/configuration","params":{"items":[{},{}]}})).await;
        p.send_value(
            json!({"jsonrpc":"2.0","id":1005,"method":"workspace/diagnostic/refresh","params":{}}),
        )
        .await;
        p.send_value(json!({"jsonrpc":"2.0","id":1006,"method":"custom/unsupported","params":{}}))
            .await;
        let mut replies = Vec::new();
        for _ in 0..7 {
            replies.push(p.recv().await);
        }
        (replies, p)
    });
    let caps = s
        .initialize(&std::env::temp_dir(), Value::Null, Duration::from_secs(3))
        .await
        .expect("init ok");
    let (replies, _p) = peer_task.await.expect("peer task ok");
    assert_eq!(caps.position_encoding, PositionEncoding::Utf16);
    for rid in 1001..=1005u64 {
        let r = replies
            .iter()
            .find(|r| r.get("id") == Some(&json!(rid)))
            .unwrap_or_else(|| panic!("missing reply {rid}"));
        assert!(
            r.get("error").is_none(),
            "reply {rid} must not be error: {r}"
        );
        assert!(
            r.get("result").is_some(),
            "reply {rid} must carry result: {r}"
        );
        if rid != 1004 {
            assert!(
                r.get("result").is_some_and(Value::is_null),
                "reply {rid} result must be null"
            );
        }
    }
    assert_eq!(
        s.refresh_generation(),
        refresh_before_init.saturating_add(1)
    );
    s.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_requests_match_by_id_and_timeout_removes_pending() {
    let (s, mut p) = new_duplex_session();
    let init_p = tokio::spawn(async move {
        peer_handshake(&mut p, pull_caps("utf-8")).await;
        p
    });
    s.initialize(&std::env::temp_dir(), Value::Null, Duration::from_secs(2))
        .await
        .expect("init");
    let mut p = init_p.await.expect("init peer");

    let mut handles = Vec::new();
    for i in 0..8u32 {
        let s_clone = s.clone();
        handles.push(tokio::spawn(async move {
            s_clone
                .request("test/op", &json!({"n": i}), Duration::from_secs(2))
                .await
        }));
    }
    let mut reqs = Vec::new();
    for _ in 0..8 {
        reqs.push(p.recv().await);
    }
    for req in reqs.iter().rev() {
        let id = req.get("id").expect("req id").clone();
        let n = req.pointer("/params/n").and_then(Value::as_u64).expect("n");
        p.respond(&id, json!({"echo_n": n})).await;
    }
    let mut echoed = Vec::new();
    for h in handles {
        let raw = h.await.expect("join").expect("request result ok");
        let v: Value = serde_json::from_slice(&raw).expect("parse result");
        echoed.push(
            v.get("result")
                .and_then(|r| r.get("echo_n"))
                .and_then(Value::as_u64)
                .expect("echo_n u64"),
        );
    }
    echoed.sort_unstable();
    assert_eq!(
        echoed,
        vec![0, 1, 2, 3, 4, 5, 6, 7],
        "every concurrent caller receives its own response by id"
    );

    let slow_s = s.clone();
    let slow_handle = tokio::spawn(async move {
        slow_s
            .request("test/slow", &json!({}), Duration::from_millis(80))
            .await
    });
    let _slow_req = p.recv().await;
    let slow_res = tokio::time::timeout(Duration::from_secs(2), slow_handle)
        .await
        .expect("slow timeout wrapper")
        .expect("join");
    assert!(
        matches!(slow_res, Err(LspError::Timeout { .. })),
        "expected Timeout error, got {slow_res:?}"
    );
    assert_eq!(
        s.pending_count(),
        0,
        "timed-out request must be removed from pending map"
    );
    s.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn framing_corruption_closes_session_and_wakes_pending_callers() {
    let (s, mut p) = new_duplex_session();
    let init_p = tokio::spawn(async move {
        peer_handshake(&mut p, pull_caps("utf-8")).await;
        p
    });
    s.initialize(&std::env::temp_dir(), Value::Null, Duration::from_secs(2))
        .await
        .expect("init");
    let mut p = init_p.await.expect("init peer");

    let s_wait = s.clone();
    let waiter = tokio::spawn(async move {
        s_wait
            .request(
                "textDocument/diagnostic",
                &json!({}),
                Duration::from_secs(30),
            )
            .await
    });
    let _req = p.recv().await;
    p.send_bytes(b"Content-Length: not-a-number\r\n\r\n".to_vec())
        .await;

    let res = tokio::time::timeout(Duration::from_secs(2), waiter)
        .await
        .expect("pending caller must wake promptly on framing corruption, not wait 30s")
        .expect("join ok");
    assert!(
        res.is_err(),
        "pending request after framing corruption must be Err"
    );
    assert!(s.is_closed());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn progress_tokens_and_refresh_requests_are_tracked() {
    let (s, mut p) = new_duplex_session();
    let init_p = tokio::spawn(async move {
        peer_handshake(&mut p, pull_caps("utf-8")).await;
        p
    });
    s.initialize(&std::env::temp_dir(), Value::Null, Duration::from_secs(2))
        .await
        .expect("init");
    let p = init_p.await.expect("init peer");
    tokio::task::yield_now().await;

    p.notify(
        "$/progress",
        json!({"token": "t1", "value": {"kind": "begin", "title": "indexing"}}),
    )
    .await;
    tokio::time::timeout(Duration::from_secs(2), async {
        while s.active_progress_count() == 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("progress begin observed");
    assert_eq!(s.active_progress_count(), 1);
    let gen1 = s.progress_generation();

    p.notify(
        "$/progress",
        json!({"token": "t1", "value": {"kind": "end"}}),
    )
    .await;
    tokio::time::timeout(Duration::from_secs(2), async {
        while s.active_progress_count() != 0 || s.progress_generation() == gen1 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("progress end observed");
    assert_eq!(s.active_progress_count(), 0);
    s.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pull_false_clean_trap_waits_and_then_returns_items_and_clean() {
    let (s, mut p) = new_duplex_session();
    let root = std::env::temp_dir();
    let uri = super::super::uri::path_to_file_uri(&root.join("lsp_probe_a.rs")).expect("uri");

    let s_check = s.clone();
    let text1 = "    let привет_мир: u32 = \"мир🚀\";\n".to_string();
    let t1_for_peer = text1.clone();
    let text_for_client = text1.clone();

    let server_job = async move {
        peer_handshake(&mut p, pull_caps("utf-16")).await;
        let open_msg = p.recv().await;
        assert_eq!(
            open_msg.get("method").and_then(Value::as_str),
            Some("textDocument/didOpen")
        );
        assert_eq!(
            open_msg
                .pointer("/params/textDocument/version")
                .and_then(Value::as_i64),
            Some(1)
        );
        assert_eq!(
            open_msg
                .pointer("/params/textDocument/text")
                .and_then(Value::as_str),
            Some(t1_for_peer.as_str())
        );

        p.notify(
            "$/progress",
            json!({"token": "warm", "value": {"kind": "begin", "title": "cargo metadata"}}),
        )
        .await;

        let mut pulls = 0;
        loop {
            let m = p.recv().await;
            if m.get("method").and_then(Value::as_str) == Some("textDocument/diagnostic") {
                pulls += 1;
                assert!(
                    m.pointer("/params/previousResultId").is_none(),
                    "client must not send previousResultId"
                );
                if pulls < 3 {
                    // False-clean trap: items=[] while progress token is still active.
                    p.respond(
                        m.get("id").expect("id"),
                        json!({"kind": "full", "items": []}),
                    )
                    .await;
                } else {
                    p.notify(
                        "$/progress",
                        json!({"token": "warm", "value": {"kind": "end"}}),
                    )
                    .await;
                    // Small yield so client may see either progress end or 3rd pull; 3rd pull returns non-empty items regardless.
                    tokio::task::yield_now().await;
                    p.respond(m.get("id").expect("id"), json!({"kind": "full", "items": [mock_diag("E0308", "expected u32, found str")]})).await;
                    break;
                }
            }
        }

        // Second check on same URI must be didChange with version 2 -> clean after progress.
        let change_msg = p.recv().await;
        assert_eq!(
            change_msg.get("method").and_then(Value::as_str),
            Some("textDocument/didChange")
        );
        assert_eq!(
            change_msg
                .pointer("/params/textDocument/version")
                .and_then(Value::as_i64),
            Some(2)
        );
        p.notify(
            "$/progress",
            json!({"token": "warm2", "value": {"kind": "begin"}}),
        )
        .await;
        // Answer first pull while warm2 token is active (must not yield Clean), then emit end and answer subsequent pulls [].
        loop {
            let m = p.recv().await;
            if m.get("method").and_then(Value::as_str) == Some("textDocument/diagnostic") {
                p.respond(
                    m.get("id").expect("pull id"),
                    json!({"kind": "full", "items": []}),
                )
                .await;
                break;
            }
        }
        p.notify(
            "$/progress",
            json!({"token": "warm2", "value": {"kind": "end"}}),
        )
        .await;
        // Keep answering diagnostic pulls [] and ignoring $/cancelRequest or other notifications until client returns Clean.
        loop {
            let m = match p.try_recv(Duration::from_millis(700)).await {
                Some(m) => m,
                None => break,
            };
            if m.get("method").and_then(Value::as_str) == Some("textDocument/diagnostic") {
                p.respond(
                    m.get("id").expect("pull id"),
                    json!({"kind": "full", "items": []}),
                )
                .await;
            }
        }
        (p, pulls)
    };
    let client_job = async move {
        s_check
            .initialize(&std::env::temp_dir(), Value::Null, Duration::from_secs(3))
            .await
            .expect("init before check");
        let out1 = s_check
            .check_document(&uri, "rust", &text_for_client, Duration::from_secs(4))
            .await
            .expect("check 1 ok");
        let out2 = s_check
            .check_document(
                &uri,
                "rust",
                "    let привет_мир: u32 = 7;\n",
                Duration::from_secs(4),
            )
            .await
            .expect("check 2 ok");
        (out1, out2)
    };
    let ((out1, out2), (peer_done, pulls)) = tokio::join!(client_job, server_job);
    assert!(
        peer_done
            .methods()
            .contains(&"textDocument/didChange".to_string()),
        "session sent didChange on second check"
    );
    assert_eq!(
        out1.status,
        CheckStatus::Ready,
        "must return Ready items, never false-clean"
    );
    assert_eq!(out1.items.len(), 1);
    assert_eq!(out1.items[0].code.as_deref(), Some("E0308"));
    assert!(
        pulls >= 3,
        "must have polled past false-clean empty pulls, got {pulls} pulls"
    );
    assert_eq!(
        out2.status,
        CheckStatus::Clean,
        "confirmed empty after progress end is Clean"
    );
    assert!(out2.items.is_empty());
    s.shutdown().await;
}
