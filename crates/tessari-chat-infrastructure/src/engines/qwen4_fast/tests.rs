//! Unit and loopback integration tests for qwen4_fast pure helpers and sidecar engine.

use std::path::{Path, PathBuf};
use std::time::Duration;

use tessari_chat_core::engines::Engine;
use tessari_chat_types::EngineId;

use super::*;

fn temp_dir(tag: &str) -> PathBuf {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!("tessari-q4f-{tag}-{}-{n}", std::process::id()))
}

#[test]
fn q4fast_archive_names_cover_only_published_platform_assets() {
    assert_eq!(
        q4fast_archive_name("macos", "aarch64"),
        Some("qwen4_fast-macos-arm64.tar.gz")
    );
    assert_eq!(
        q4fast_archive_name("macos", "arm64"),
        Some("qwen4_fast-macos-arm64.tar.gz")
    );
    assert_eq!(
        q4fast_archive_name("linux", "x86_64"),
        Some("qwen4_fast-linux-x86_64.tar.gz")
    );
    assert_eq!(
        q4fast_archive_name("windows", "x86_64"),
        Some("qwen4_fast-windows-x86_64.zip")
    );
    assert_eq!(q4fast_archive_name("linux", "aarch64"), None);
    assert_eq!(q4fast_archive_name("macos", "x86_64"), None);
}

#[test]
fn sha256sums_parser_finds_named_asset_and_rejects_bad_hashes() {
    let good = "ec030b136d8df02c99c614483ea93e99725e5ccbea5914637676ae5bfb9807aa";
    let text = format!(
        "{good}  qwen4_fast-macos-arm64.tar.gz\n\
         77b9cc3bf633e5110e28a7c99a9a8a1cc746b2bb06b2d421cf1583c0e0928d89 *SHA256SUMS-other\n\
         deadbeef  qwen4_fast-linux-x86_64.tar.gz\n"
    );
    assert_eq!(
        parse_sha256sums(&text, "qwen4_fast-macos-arm64.tar.gz").as_deref(),
        Some(good)
    );
    assert_eq!(
        parse_sha256sums(&text, "qwen4_fast-linux-x86_64.tar.gz"),
        None,
        "short non-64-hex hash refused"
    );
    assert_eq!(parse_sha256sums(&text, "missing-asset.zip"), None);
    assert_eq!(
        parse_sha256sums(
            "aa  qwen4_fast-macos-arm64.tar.gz",
            "qwen4_fast-macos-arm64.tar.gz"
        ),
        None
    );
}

#[test]
fn release_tag_newer_compares_numeric_segments_not_strings() {
    assert!(release_tag_is_newer("v0.4.9", "v0.4.10"));
    assert!(release_tag_is_newer("v0.4.1", "v0.5.0"));
    assert!(!release_tag_is_newer("v0.4.1", "v0.4.1"));
    assert!(!release_tag_is_newer("v0.4.2", "v0.4.1"));
    assert!(!release_tag_is_newer("v0.4.10", "v0.4.2"));
}

#[test]
fn serve_args_bind_loopback_metal_and_never_open_browser() {
    let args = q4fast_serve_args(48123, Path::new("/models/q4 pack"), "metal");
    let joined = args.join(" ");
    assert_eq!(q4fast_track_for_os("macos"), "metal");
    assert_eq!(q4fast_track_for_os("linux"), "auto");
    assert!(
        args.windows(2)
            .any(|w| w[0] == "--host" && w[1] == "127.0.0.1"),
        "{joined}"
    );
    assert!(
        args.windows(2).any(|w| w[0] == "--port" && w[1] == "48123"),
        "{joined}"
    );
    assert!(
        args.windows(2)
            .any(|w| w[0] == "--models-dir" && w[1] == "/models/q4 pack"),
        "{joined}"
    );
    assert!(
        args.windows(2)
            .any(|w| w[0] == "--track" && w[1] == "metal"),
        "{joined}"
    );
    assert!(
        args.windows(2)
            .any(|w| w[0] == "--model-id" && w[1] == Q4FAST_MODEL_ID),
        "{joined}"
    );
    assert!(
        !args.iter().any(|a| a == "--open"),
        "must never pass --open: {joined}"
    );
}

#[test]
fn pack_dir_detection_requires_trunk_and_tokenizer_files() {
    let dir = temp_dir("pack");
    std::fs::create_dir_all(dir.join("iq3_xxs")).expect("mkdir iq");
    std::fs::write(dir.join("iq3_xxs/qwen4_iq.q4iq"), b"q4").expect("trunk");
    assert!(!is_q4fast_pack_dir(&dir), "without tokenizer must be false");
    std::fs::create_dir_all(dir.join("tokenizer-compat")).expect("mkdir tok");
    std::fs::write(dir.join("tokenizer-compat/tokenizer.json"), b"{}").expect("tok json");
    assert!(is_q4fast_pack_dir(&dir), "complete pack recognized");
    assert_eq!(q4fast_track_for_os("linux"), "auto");
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
fn write_exec(path: &Path, content: &str) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::write(path, content).expect("write script");
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).expect("chmod");
}

#[cfg(unix)]
fn pid_alive(pid: i32) -> bool {
    // SAFETY: kill with signal 0 performs existence/permission probe without sending a signal.
    unsafe { libc::kill(pid, 0) == 0 }
}

#[cfg(unix)]
#[tokio::test]
async fn q4fast_sidecar_serves_openai_health_never_passes_open_and_reaps_process_group() {
    let dir = temp_dir("sidecar");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let pack = dir.join("pack");
    std::fs::create_dir_all(pack.join("iq3_xxs")).expect("mkdir pack");
    let argv_file = dir.join("serve-argv.txt");
    let grand_pid_file = dir.join("grandchild.pid");
    let py_code = r#"
import sys, json, subprocess
from http.server import BaseHTTPRequestHandler, HTTPServer
port = int(sys.argv[sys.argv.index("--port") + 1])
g = subprocess.Popen([sys.executable, "-c", "import threading; threading.Event().wait(120)"])
open(sys.argv[sys.argv.index("--grand-pid") + 1], "w").write(str(g.pid))
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"status": "ok", "service": "qwen4_fast"}).encode()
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
        "#!/bin/sh\nprintf '%s\\n' \"$@\" > {}\nexec /usr/bin/python3 -u -c '{}' \"$@\" --grand-pid {}\n",
        argv_file.display(),
        py_code.replace('\'', "'\\''"),
        grand_pid_file.display()
    );
    let fake_python = dir.join("fake_python");
    write_exec(&fake_python, &script);
    std::fs::create_dir_all(dir.join("tools")).expect("mkdir tools");
    std::fs::write(
        dir.join("tools/serve.py"),
        b"# official serve.py placeholder in fake test\n",
    )
    .expect("write serve.py");
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind free port");
    let port = listener.local_addr().expect("local addr").port();
    drop(listener);

    let engine = Qwen4FastEngine::new(
        EngineId::new("qwen4_fast"),
        &fake_python,
        dir.join("tools/serve.py"),
        &pack,
        port,
        "metal",
    )
    .expect("engine new")
    .with_ready_timeout(Duration::from_secs(20));
    engine.start().await.expect("sidecar becomes healthy");
    let argv_text = std::fs::read_to_string(&argv_file).expect("argv file");
    assert!(argv_text.lines().any(|l| l == "--host"), "{argv_text}");
    assert!(argv_text.lines().any(|l| l == "127.0.0.1"), "{argv_text}");
    assert!(argv_text.lines().any(|l| l == "--track"), "{argv_text}");
    assert!(argv_text.lines().any(|l| l == "metal"), "{argv_text}");
    assert!(
        !argv_text.lines().any(|l| l == "--open"),
        "never --open: {argv_text}"
    );
    assert!(
        !<Qwen4FastEngine as Engine>::supports_images(&engine),
        "Metal text-only"
    );

    let grand_pid: i32 = std::fs::read_to_string(&grand_pid_file)
        .expect("grand pid file")
        .trim()
        .parse()
        .expect("pid int");
    assert!(
        pid_alive(grand_pid),
        "helper grandchild running before stop"
    );
    engine.stop().await;
    assert!(
        !pid_alive(grand_pid),
        "owned process-group child reaped on stop"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[tokio::test]
async fn q4fast_sidecar_fails_fast_when_serve_process_exits_early() {
    let dir = temp_dir("early-exit");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let bad_python = dir.join("bad_python");
    write_exec(&bad_python, "#!/bin/sh\nexit 7\n");
    let missing_engine = Qwen4FastEngine::new(
        EngineId::new("qwen4_fast"),
        &bad_python,
        dir.join("missing-serve.py"),
        &dir,
        47919,
        "metal",
    )
    .expect("engine new")
    .with_ready_timeout(Duration::from_secs(5));
    let missing_err = missing_engine
        .start()
        .await
        .expect_err("missing serve.py refused");
    assert!(
        missing_err.to_string().contains("serve.py"),
        "names missing serve.py: {missing_err}"
    );

    std::fs::write(
        dir.join("serve.py"),
        b"# dummy present script for early-exit test\n",
    )
    .expect("write serve.py");
    let engine = Qwen4FastEngine::new(
        EngineId::new("qwen4_fast"),
        &bad_python,
        dir.join("serve.py"),
        &dir,
        47919,
        "metal",
    )
    .expect("engine new")
    .with_ready_timeout(Duration::from_secs(30));
    let outcome = tokio::time::timeout(Duration::from_secs(25), engine.start()).await;
    let err = outcome
        .expect("must not hang until full ready timeout")
        .expect_err("early exit must error");
    assert!(
        err.to_string().contains("exited"),
        "names early exit: {err}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn release_download_base_uses_github_releases_download_segment() {
    assert!(Q4FAST_RELEASES_BASE.ends_with("/releases/download"));
    assert_eq!(
        format!("{Q4FAST_RELEASES_BASE}/{Q4FAST_DEFAULT_TAG}/SHA256SUMS.txt"),
        "https://github.com/chenwainuo/qwen4_fast/releases/download/v0.4.1/SHA256SUMS.txt"
    );
}
