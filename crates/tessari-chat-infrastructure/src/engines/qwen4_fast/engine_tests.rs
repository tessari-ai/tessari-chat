//! Stderr capture and context window tests for Qwen4FastEngine sidecar.

use std::path::Path;
use std::time::Duration;

use tessari_chat_core::engines::Engine;
use tessari_chat_types::EngineId;

use super::Qwen4FastEngine;

#[cfg(unix)]
#[tokio::test]
async fn test_serve_early_exit_error_includes_stderr_tail_marker() {
    let dir = std::env::temp_dir().join(format!("q4f-err-tail-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir temp");
    let script = dir.join("fake_serve.py");
    std::fs::write(
        &script,
        "#!/usr/bin/env python3\nimport sys\nsys.stderr.write('Q4FAST_STDERR_MARKER_773: tokenizers broken\\n')\nsys.stderr.flush()\nsys.exit(1)\n",
    )
    .expect("write fake serve.py");

    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .expect("bind")
        .local_addr()
        .expect("addr")
        .port();
    let engine = Qwen4FastEngine::new(
        EngineId::new("q4f-test"),
        "python3",
        &script,
        &dir,
        port,
        "metal",
    )
    .expect("construct engine")
    .with_ready_timeout(Duration::from_secs(15));

    let res = tokio::time::timeout(Duration::from_secs(25), engine.start()).await;
    let _ = std::fs::remove_dir_all(&dir);
    let outer = res.expect("start finished before outer timeout");
    let err = match outer {
        Ok(()) => panic!("script exiting 1 must not start engine"),
        Err(e) => format!("{e}"),
    };
    assert!(
        err.contains("Q4FAST_STDERR_MARKER_773"),
        "error message surfaces stderr tail from serve.py, got: {err}"
    );
}

#[cfg(unix)]
fn write_exec(path: &Path, content: &str) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::write(path, content).expect("write script");
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).expect("chmod script");
}

#[cfg(unix)]
async fn spawn_fake_serve_and_read_context() -> (Option<u64>, Vec<String>) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("q4f-ctx-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir temp");
    let argv_file = dir.join("argv.txt");
    let py = r#"
import sys, json
from http.server import BaseHTTPRequestHandler, HTTPServer
open(sys.argv[sys.argv.index("--argv-out") + 1], "w").write("\n".join(sys.argv[1:]))
port = int(sys.argv[sys.argv.index("--port") + 1])
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"status": "ok"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a):
        pass
HTTPServer(("127.0.0.1", port), H).serve_forever()
"#;
    let script = format!(
        "#!/bin/sh\nexec /usr/bin/python3 -u -c '{}' \"$@\" --argv-out '{}'\n",
        py.replace('\'', "'\\''"),
        argv_file.display()
    );
    let fake_py = dir.join("fake_python");
    write_exec(&fake_py, &script);
    let serve_py = dir.join("serve.py");
    std::fs::write(&serve_py, b"# fake\n").expect("write serve.py");
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .expect("bind")
        .local_addr()
        .expect("addr")
        .port();

    let engine = Qwen4FastEngine::new(
        EngineId::new("qwen4_fast"),
        &fake_py,
        &serve_py,
        &dir,
        port,
        "metal",
    )
    .expect("construct engine")
    .with_ready_timeout(Duration::from_secs(20));
    tokio::time::timeout(Duration::from_secs(25), engine.start())
        .await
        .expect("start within deadline")
        .expect("fake sidecar healthy");
    let cw = engine.context_window();
    engine.stop().await;
    let argv: Vec<String> = std::fs::read_to_string(&argv_file)
        .expect("argv file written by fake script")
        .lines()
        .map(str::to_string)
        .collect();
    let _ = std::fs::remove_dir_all(&dir);
    (cw, argv)
}

#[cfg(unix)]
#[tokio::test]
async fn test_q4fast_context_window_is_reported_not_none() {
    let (cw, _argv) = spawn_fake_serve_and_read_context().await;
    assert_eq!(
        cw,
        Some(65_536),
        "qwen4_fast context_window must be Some(65536) matching server default, got {cw:?}"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn test_q4fast_serve_receives_max_seq_equal_to_reported_context_window() {
    let (cw, argv) = spawn_fake_serve_and_read_context().await;
    assert_eq!(
        cw,
        Some(65_536),
        "reported context window pinned to literal"
    );
    let pos = argv.iter().position(|a| a == "--max-seq");
    let val = pos.and_then(|i| argv.get(i + 1)).map(String::as_str);
    assert_eq!(
        val,
        Some("65536"),
        "serve.py must receive --max-seq equal to reported window: argv={argv:?}"
    );
}
