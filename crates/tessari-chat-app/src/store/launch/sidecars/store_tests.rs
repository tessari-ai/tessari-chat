//! Store sidecar launch and pack download destination tests.

use std::path::{Path, PathBuf};
use std::time::Duration;

use super::{engine_label_for_route, launch_q4fast_pack, pack_download_dest_dir};
use crate::store::LoadRoute;

fn temp_dir(tag: &str) -> PathBuf {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "tessari-store-sidecar-{tag}-{}-{n}",
        std::process::id()
    ))
}

#[test]
fn engine_label_for_route_covers_all_five_routes() {
    assert_eq!(engine_label_for_route(LoadRoute::LlamaCpp), "llama.cpp");
    assert_eq!(engine_label_for_route(LoadRoute::Mlx), "MLX");
    assert_eq!(engine_label_for_route(LoadRoute::Strata), "Strata");
    assert_eq!(engine_label_for_route(LoadRoute::Qwen4Fast), "qwen4_fast");
    assert_eq!(engine_label_for_route(LoadRoute::Basalt), "Basalt");
}

#[test]
fn pack_download_dest_dir_honors_default_and_override_roots_and_refuses_traversal() {
    use tessari_chat_constants::models_dir::models_root;

    let base = Path::new("/data/tessari-chat");
    let default_root = models_root(base, "");
    let custom_root = models_root(base, "/Volumes/FastModels");
    let sub = "qwen4-fast/Qwen4-35B-A3B-iq3_xxs";
    assert_eq!(
        pack_download_dest_dir(&default_root, sub).ok(),
        Some(PathBuf::from(
            "/data/tessari-chat/models/qwen4-fast/Qwen4-35B-A3B-iq3_xxs"
        ))
    );
    assert_eq!(
        pack_download_dest_dir(&custom_root, sub).ok(),
        Some(PathBuf::from(
            "/Volumes/FastModels/qwen4-fast/Qwen4-35B-A3B-iq3_xxs"
        )),
        "override models_dir root receives pack downloads"
    );
    let err = pack_download_dest_dir(&custom_root, "../escape")
        .expect_err("parent traversal in dest_subdir refused");
    assert!(
        err.contains("relative") || err.contains("unsafe"),
        "clear reason: {err}"
    );
    assert!(pack_download_dest_dir(&custom_root, "/abs/sub").is_err());
}

#[cfg(unix)]
#[tokio::test]
async fn launch_q4fast_pack_uses_managed_venv_python_and_serve_py_sidecar() {
    use std::os::unix::fs::PermissionsExt;
    let root = temp_dir("q4run");
    let engines_root = root.join("engines");
    let pack = root.join("models/qwen4-fast/PackA");
    std::fs::create_dir_all(pack.join("iq3_xxs")).expect("mkdir iq");
    std::fs::create_dir_all(pack.join("tokenizer-compat")).expect("mkdir tok");
    std::fs::write(pack.join("iq3_xxs/qwen4_iq.q4iq"), b"fake q4iq").expect("write trunk");
    std::fs::write(pack.join("tokenizer-compat/tokenizer.json"), b"{}").expect("write tok");
    let serve_py = engines_root.join("qwen4-fast/current/tools/serve.py");
    std::fs::create_dir_all(serve_py.parent().expect("parent")).expect("mkdir current tools");
    std::fs::write(&serve_py, b"# fake serve.py marker\n").expect("write serve.py");

    // Managed venv python stand-in that runs a tiny OpenAI-compatible HTTP server on --port.
    let venv_py = engines_root.join("qwen4-fast-venv/bin/python3");
    std::fs::create_dir_all(venv_py.parent().expect("venv parent")).expect("mkdir venv bin");
    let argv_file = engines_root.join("serve-argv.txt");
    let py = r#"
import sys, json
from http.server import BaseHTTPRequestHandler, HTTPServer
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
        "#!/bin/sh\nif [ \"$1\" = \"-c\" ]; then\n  exit 0\nfi\nprintf '%s\\n' \"$@\" > '{}'\nexec /usr/bin/python3 -u -c '{}' \"$@\"\n",
        argv_file.display(),
        py.replace('\'', "'\\''")
    );
    std::fs::write(&venv_py, script).expect("write fake venv python");
    std::fs::set_permissions(&venv_py, std::fs::Permissions::from_mode(0o755)).expect("chmod");

    let (engine, label) = tokio::time::timeout(
        Duration::from_secs(25),
        launch_q4fast_pack(&pack.to_string_lossy(), &engines_root, 49_152),
    )
    .await
    .expect("launch completes within deadline")
    .expect("q4fast store launch starts sidecar");
    assert_eq!(label, "PackA", "label is pack folder name");
    assert!(
        !engine.supports_images(),
        "qwen4_fast Metal sidecar is text-only"
    );
    assert_eq!(
        engine.context_window(),
        Some(49_152),
        "store launch reports chosen non-default context window to UI"
    );
    let argv: Vec<String> = std::fs::read_to_string(&argv_file)
        .expect("fake server recorded argv")
        .lines()
        .map(str::to_string)
        .collect();
    let max_seq = argv
        .iter()
        .position(|a| a == "--max-seq")
        .and_then(|i| argv.get(i + 1))
        .map(String::as_str);
    assert_eq!(
        max_seq,
        Some("49152"),
        "serve.py launched with --max-seq matching chosen context: {argv:?}"
    );
    engine.shutdown().await;
    drop(engine);
    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn launch_q4fast_pack_without_installed_runtime_or_venv_gives_actionable_error() {
    let root = temp_dir("q4missing");
    std::fs::create_dir_all(&root).expect("mkdir root");
    let res = launch_q4fast_pack("/tmp/nonexistent-pack", &root, 65_536).await;
    let err = res
        .map(|_| ())
        .expect_err("uninstalled runtime must refuse");
    assert!(
        err.contains("qwen4_fast") && err.contains("Install"),
        "actionable install hint: {err}"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn launch_basalt_pack_refuses_macos_platform_with_explanation() {
    if cfg!(target_os = "macos") {
        let root = temp_dir("bmac");
        let err = super::launch_basalt_pack("/tmp/model.basalt", &root, 8192)
            .await
            .map(|_| ())
            .expect_err("Basalt launch on macOS must be refused");
        assert!(
            err.contains("Windows") || err.contains("Blackwell") || err.contains("macOS"),
            "names platform restriction: {err}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
