use super::session_test_support::*;
use super::*;
use crate::lsp::BinaryOverrides;
use crate::lsp::CheckStatus;
use crate::lsp::LanguageFamily;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, BufReader};

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unconfirmed_empty_pull_never_reports_clean_and_times_out_to_pending() {
    let (s, mut p) = new_duplex_session();
    let server_job = async move {
        peer_handshake(&mut p, pull_caps("utf-16")).await;
        // Send a long-running progress token that NEVER ends before budget expires.
        let _ = p.recv().await; // didOpen
        p.notify(
            "$/progress",
            json!({"token": "stuck-index", "value": {"kind": "begin", "title": "indexing"}}),
        )
        .await;
        loop {
            let Some(m) = p.try_recv(Duration::from_millis(900)).await else {
                break;
            };
            if m.get("method").and_then(Value::as_str) == Some("textDocument/diagnostic") {
                // Always empty, never any progress/refresh/push signal.
                p.respond(
                    m.get("id").expect("id"),
                    json!({"kind": "full", "items": []}),
                )
                .await;
            }
        }
    };
    let client_job = async {
        s.initialize(&std::env::temp_dir(), Value::Null, Duration::from_secs(3))
            .await
            .expect("init unconfirmed");
        tokio::time::timeout(
            Duration::from_secs(3),
            s.check_document(
                "file:///tmp/unconfirmed.rs",
                "rust",
                "fn a() {}",
                Duration::from_millis(350),
            ),
        )
        .await
    };
    let (res, _) = tokio::join!(client_job, server_job);
    let out = res
        .expect("check must finish well within 3s")
        .expect("check ok");
    assert_eq!(
        out.status,
        CheckStatus::PendingTimeout,
        "unconfirmed empty pull must be PendingTimeout, got {:?}",
        out.status
    );
    s.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pull_error_after_prior_success_returns_stale_with_cached_items() {
    let (s, mut p) = new_duplex_session();
    let uri = "file:///tmp/stale_probe.rs".to_string();
    let server_job2 = async move {
        peer_handshake(&mut p, pull_caps("utf-16")).await;
        // First pull -> non-empty.
        loop {
            let m = p.recv().await;
            if m.get("method").and_then(Value::as_str) == Some("textDocument/diagnostic") {
                p.respond(
                    m.get("id").expect("id"),
                    json!({"kind": "full", "items": [mock_diag("E0308", "cached err")]}),
                )
                .await;
                break;
            }
        }
        // Drain until next pull -> JSON-RPC error (then keep answering errors for any retries until timeout).
        let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        loop {
            let now = tokio::time::Instant::now();
            if now >= deadline {
                break;
            }
            let Some(m) = p.try_recv(deadline.saturating_duration_since(now)).await else {
                break;
            };
            if m.get("method").and_then(Value::as_str) == Some("textDocument/diagnostic") {
                p.send_value(json!({"jsonrpc":"2.0","id":m.get("id").expect("id"),"error":{"code":-32603,"message":"analysis failed"}})).await;
            }
        }
        p
    };
    let s_client = s.clone();
    let client_job = async move {
        s_client
            .initialize(&std::env::temp_dir(), Value::Null, Duration::from_secs(3))
            .await
            .expect("init stale");
        let out1 = s_client
            .check_document(&uri, "rust", "let a = 1;", Duration::from_secs(2))
            .await
            .expect("check1");
        assert_eq!(out1.status, CheckStatus::Ready);
        s_client
            .check_document(&uri, "rust", "let a = ;", Duration::from_secs(1))
            .await
            .expect("check2")
    };
    let (out2, _p) = tokio::join!(client_job, server_job2);
    assert_eq!(
        out2.status,
        CheckStatus::Stale,
        "pull error after prior items must return Stale, got {:?}",
        out2.status
    );
    assert_eq!(out2.items.len(), 1);
    assert_eq!(out2.items[0].code.as_deref(), Some("E0308"));
    s.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn push_only_server_supported_via_publish_diagnostics() {
    let (s, mut p) = new_duplex_session();
    let uri = "file:///tmp/push_probe.py".to_string();
    let uri_p = uri.clone();
    let server_job = async move {
        peer_handshake(&mut p, json!({"textDocumentSync": 2})).await;
        let mut first_uri = String::new();
        loop {
            let Some(m) = p.try_recv(Duration::from_secs(2)).await else {
                break;
            };
            match m.get("method").and_then(Value::as_str) {
                Some("textDocument/didOpen") => {
                    first_uri = m
                        .pointer("/params/textDocument/uri")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    p.notify("textDocument/publishDiagnostics", json!({"uri": first_uri, "version": 1, "diagnostics": [mock_diag("reportGeneralTypeIssues", "type mismatch")]})).await;
                }
                Some("textDocument/didChange") => {
                    p.notify(
                        "textDocument/publishDiagnostics",
                        json!({"uri": first_uri, "version": 2, "diagnostics": []}),
                    )
                    .await;
                    break;
                }
                _ => {}
            }
        }
        let _ = uri_p;
        p
    };
    let s_client = s.clone();
    let client_job = async move {
        s_client
            .initialize(&std::env::temp_dir(), Value::Null, Duration::from_secs(3))
            .await
            .expect("init push");
        let out1 = s_client
            .check_document(&uri, "python", "x: int = 'a'\n", Duration::from_secs(2))
            .await
            .expect("push1");
        let out2 = s_client
            .check_document(&uri, "python", "x: int = 1\n", Duration::from_secs(2))
            .await
            .expect("push2");
        (out1, out2)
    };
    let ((out1, out2), _p) = tokio::join!(client_job, server_job);
    assert_eq!(out1.status, CheckStatus::Ready);
    assert_eq!(out1.items.len(), 1);
    assert_eq!(out2.status, CheckStatus::Clean);
    s.shutdown().await;

    // textDocumentSync = 0 -> check_document must refuse sync cleanly.
    let (s2, mut p2) = new_duplex_session();
    let peer2 = tokio::spawn(async move {
        peer_handshake(&mut p2, json!({"textDocumentSync": 0})).await;
        p2
    });
    s2.initialize(&std::env::temp_dir(), Value::Null, Duration::from_secs(2))
        .await
        .expect("init2");
    let _p2 = peer2.await.expect("peer2");
    let out = s2
        .check_document(
            "file:///tmp/x.rs",
            "rust",
            "fn x() {}",
            Duration::from_millis(300),
        )
        .await;
    assert!(
        out.is_err(),
        "sync disabled server must return error from check_document"
    );
    s2.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn graceful_shutdown_order_shutdown_then_exit_and_idempotent() {
    let (s, mut p) = new_duplex_session();
    let server_job = async move {
        peer_handshake(&mut p, pull_caps("utf-8")).await;
        let sh = p.recv().await;
        assert_eq!(sh.get("method").and_then(Value::as_str), Some("shutdown"));
        assert!(sh.get("id").is_some());
        p.respond(sh.get("id").expect("id"), Value::Null).await;
        let exit = p.recv().await;
        assert_eq!(exit.get("method").and_then(Value::as_str), Some("exit"));
        assert!(exit.get("id").is_none(), "exit must be a notification");
        // After exit notification client must close its side of transport (no extra requests before EOF).
        let extra = p.try_recv(Duration::from_millis(300)).await;
        assert!(
            extra.is_none(),
            "no further client messages after exit expected, got {extra:?}"
        );
    };
    let client_job = async {
        s.initialize(&std::env::temp_dir(), Value::Null, Duration::from_secs(2))
            .await
            .expect("init before shutdown");
        s.shutdown().await;
        s.shutdown().await;
    };
    tokio::join!(client_job, server_job);
    assert!(s.is_closed());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn process_group_termination_kills_grandchildren_and_reaps() {
    let mut cmd = tokio::process::Command::new("/bin/sh");
    cmd.args(["-c", "tail -f /dev/null & echo $!; exec tail -f /dev/null"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true);
    #[cfg(unix)]
    cmd.process_group(0);
    let mut child = cmd.spawn().expect("spawn sh fixture");
    let pid = child.id().expect("child pid");
    let pgid = i32::try_from(pid).expect("pgid fits");
    let mut stdout = BufReader::new(child.stdout.take().expect("stdout"));
    let mut line = String::new();
    tokio::time::timeout(Duration::from_secs(3), stdout.read_line(&mut line))
        .await
        .expect("read line timeout")
        .expect("read line ok");
    let gpid: i32 = line.trim().parse().expect("grandchild pid line");

    #[cfg(unix)]
    {
        // SAFETY: signal 0 performs existence check only on positive pids of processes we just spawned.
        assert_eq!(
            unsafe { libc::kill(gpid, 0) },
            0,
            "grandchild must exist before kill"
        );
    }

    let ok = terminate_child_group(&mut child, Some(pgid), Duration::from_millis(100)).await;
    assert!(ok, "child must be reaped after group termination");

    #[cfg(unix)]
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            // SAFETY: signal 0 only probes existence of our spawned grandchild pid.
            let rc = unsafe { libc::kill(gpid, 0) };
            if rc != 0 {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("grandchild must be dead after process group SIGKILL");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn real_rust_analyzer_live_pull_and_clean_shutdown_on_synthetic_crate() {
    let outer = async {
        let root_base =
            std::env::temp_dir().join(format!("tessari-lsp-live-test-{}", std::process::id()));
        let _ = tokio::fs::remove_dir_all(&root_base).await;
        tokio::fs::create_dir_all(root_base.join("src"))
            .await
            .expect("create fixture src");
        tokio::fs::write(
            root_base.join("Cargo.toml"),
            b"[package]\nname = \"lsp_live_fixture\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .await
        .expect("write Cargo.toml");
        let text = "pub fn f() -> u32 {\n    let привет_мир: u32 = \"мир🚀\";\n    привет_мир\n}\n";
        let lib_path = root_base.join("src/lib.rs");
        tokio::fs::write(&lib_path, text.as_bytes())
            .await
            .expect("write lib.rs");

        let mut lock_cmd = tokio::process::Command::new("cargo");
        lock_cmd
            .args(["generate-lockfile", "--offline"])
            .current_dir(&root_base)
            .env_clear()
            .envs(crate::mcp::stdio::safe_base_env())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);
        #[cfg(unix)]
        lock_cmd.process_group(0);
        let lock_out = tokio::time::timeout(Duration::from_secs(20), lock_cmd.output())
            .await
            .expect("lockfile timeout")
            .expect("run cargo generate-lockfile");
        assert!(
            lock_out.status.success(),
            "generate-lockfile failed: {}",
            String::from_utf8_lossy(&lock_out.stderr)
        );

        let root_canon = tokio::fs::canonicalize(&root_base)
            .await
            .expect("canonical root");
        let lib_canon = tokio::fs::canonicalize(&lib_path)
            .await
            .expect("canonical lib.rs");
        let binary = super::super::servers::resolve_server_binary(
            LanguageFamily::Rust,
            &BinaryOverrides::default(),
            &root_canon,
        )
        .expect("rust-analyzer must be installed for live LSP integration test");
        let spec = SessionStartSpec {
            program: binary,
            args: vec![],
            root: root_canon.clone(),
            initialization_options: json!({
                "checkOnSave": false,
                "cargo": {"buildScripts": {"enable": false}},
                "procMacro": {"enable": false}
            }),
            timeouts: SessionTimeouts {
                pull_poll_interval: Duration::from_millis(150),
                pull_settle: Duration::from_millis(2000),
                ..SessionTimeouts::default()
            },
        };
        let session = LspSession::spawn(&spec).await.expect("spawn rust-analyzer");
        let caps = session
            .initialize(
                &root_canon,
                spec.initialization_options.clone(),
                Duration::from_secs(20),
            )
            .await
            .expect("RA initialize");
        assert!(caps.supports_pull);
        let uri = super::super::uri::path_to_file_uri(&lib_canon).expect("lib uri");
        let mut outcome = session
            .check_document(&uri, "rust", text, Duration::from_secs(25))
            .await
            .expect("RA check_document");
        for _ in 0..2 {
            if outcome.status != CheckStatus::Clean {
                break;
            }
            outcome = session
                .check_document(&uri, "rust", text, Duration::from_secs(25))
                .await
                .expect("RA check_document retry");
        }
        assert_eq!(
            outcome.status,
            CheckStatus::Ready,
            "RA must return non-empty diagnostics after readiness, got status {:?}",
            outcome.status
        );
        assert!(
            outcome
                .items
                .iter()
                .any(|d| d.code.as_deref() == Some("E0308")),
            "expected E0308 diagnostic in {:?}",
            outcome
                .items
                .iter()
                .map(|d| (&d.code, &d.message))
                .collect::<Vec<_>>()
        );
        session.shutdown().await;
        assert!(
            !session.process_group_alive(),
            "process group must be marked clean-exited after graceful shutdown"
        );
        drop(session);
        let _ = tokio::fs::remove_dir_all(&root_base).await;
    };
    tokio::time::timeout(Duration::from_secs(75), outer)
        .await
        .expect("live RA test overall timeout");
}
