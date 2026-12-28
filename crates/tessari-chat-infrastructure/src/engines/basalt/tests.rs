//! Basalt pure predicate/config/platform and sidecar health tests.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use super::*;

fn temp_dir(tag: &str) -> PathBuf {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!("tessari-basalt-{tag}-{}-{n}", std::process::id()))
}

#[test]
fn basalt_supported_platform_is_windows_and_linux_only() {
    assert!(basalt_supported_platform("windows"));
    assert!(basalt_supported_platform("linux"));
    assert!(
        !basalt_supported_platform("macos"),
        "Basalt has no macOS build"
    );
    assert!(
        !basalt_supported_platform("darwin"),
        "macOS alias also false"
    );
    assert!(!basalt_supported_platform("freebsd"));
}

#[test]
fn basalt_archive_and_pinned_sha_match_verified_v0110_digests() {
    assert_eq!(
        basalt_archive_name("v0.11.0", "windows", "x86_64").as_deref(),
        Some("basalt-v0.11.0-windows-x64.zip")
    );
    assert_eq!(
        basalt_archive_name("v0.11.0", "linux", "x86_64").as_deref(),
        Some("basalt-v0.11.0-linux-x64.tar.gz")
    );
    assert_eq!(
        basalt_archive_name("v0.11.0", "windows", "aarch64").as_deref(),
        Some("basalt-v0.11.0-windows-arm64.zip")
    );
    assert_eq!(
        basalt_archive_name("v0.11.0", "linux", "aarch64").as_deref(),
        Some("basalt-v0.11.0-linux-arm64.tar.gz")
    );
    assert_eq!(basalt_archive_name("v0.11.0", "macos", "aarch64"), None);
    assert_eq!(
        basalt_pinned_sha256("v0.11.0", "basalt-v0.11.0-linux-x64.tar.gz"),
        Some("393250d0c20e77e64867fb1edc11b9703d5d31d4ea129343b500070515854fdc")
    );
    assert_eq!(
        basalt_pinned_sha256("v0.11.0", "basalt-v0.11.0-windows-x64.zip"),
        Some("9858b53058cb57808cb44b49049cc90360767dee3efe430eceeefa06fdb1db65")
    );
    assert_eq!(
        basalt_pinned_sha256("v0.11.0", "basalt-v0.11.0-windows-arm64.zip"),
        Some("ea50cdd760b3433482ca5d22a0e5e05864d06523fc2e59cc18e4d6fd2f894dfc")
    );
    assert_eq!(
        basalt_pinned_sha256("v0.11.0", "basalt-v0.11.0-linux-arm64.tar.gz"),
        Some("bb0a8b880d118b54238ae6a092bdcb74f05839545360c92849776731c3321bdb")
    );
    assert_eq!(
        basalt_pinned_sha256("v9.9.9", "basalt-v0.11.0-linux-x64.tar.gz"),
        None
    );
}

#[test]
fn release_json_parser_reads_matching_asset_sha_and_size_only() {
    let doc = r#"{"schema":1,"tag":"v0.11.0","assets":[{"name":"basalt-v0.11.0-linux-x64.tar.gz","platform":"linux-x64","size":111094181,"sha256":"393250d0c20e77e64867fb1edc11b9703d5d31d4ea129343b500070515854fdc","cuda_version":"13.0"},{"name":"basalt-v0.11.0-windows-x64.zip","platform":"windows-x64","size":106434979,"sha256":"9858b53058cb57808cb44b49049cc90360767dee3efe430eceeefa06fdb1db65","cuda_version":"13.0"}]}"#;
    assert_eq!(
        parse_release_json_sha(doc, "basalt-v0.11.0-linux-x64.tar.gz"),
        Some((
            "393250d0c20e77e64867fb1edc11b9703d5d31d4ea129343b500070515854fdc".to_string(),
            111094181
        ))
    );
    assert_eq!(parse_release_json_sha(doc, "missing.zip"), None);
    assert_eq!(parse_release_json_sha("not json", "missing.zip"), None);
}

#[test]
fn basalt_config_json_uses_version2_loopback_and_context_floor() {
    let abs_model = Path::new("/tmp/models/Qwen4-NVFP4.basalt");
    let json =
        build_basalt_config_json(abs_model, BASALT_MODEL_ALIAS, 41234, 4096).expect("valid config");
    let v: serde_json::Value = serde_json::from_str(&json).expect("json parse");
    assert_eq!(v["version"], 2);
    assert_eq!(v["models"].as_array().map(Vec::len), Some(1));
    assert_eq!(
        v["models"][0]["model"],
        abs_model.to_string_lossy().as_ref()
    );
    assert_eq!(v["models"][0]["alias"], "qwen4-basalt");
    assert_eq!(v["models"][0]["gpu"], 0);
    assert_eq!(v["models"][0]["kv"], "int8");
    assert_eq!(v["models"][0]["max-context"], BASALT_MIN_CONTEXT);
    assert_eq!(v["server"]["host"], "127.0.0.1");
    assert_eq!(v["server"]["port"], 41234);

    let big = build_basalt_config_json(abs_model, "qwen4-basalt", 41235, 32768).expect("config");
    let vb: serde_json::Value = serde_json::from_str(&big).expect("json");
    assert_eq!(vb["models"][0]["max-context"], 32768);

    let rel_err =
        build_basalt_config_json(Path::new("relative/p.basalt"), "qwen4-basalt", 41236, 8192)
            .expect_err("relative model path must be refused for config");
    assert!(
        rel_err.contains("absolute"),
        "clear absolute-path error: {rel_err}"
    );
    assert!(build_basalt_config_json(abs_model, "  ", 41237, 8192).is_err());
}

#[test]
fn resolve_uv_finds_local_bin_and_augments_gui_path() {
    let home = temp_dir("uvhome");
    let local_bin = home.join(".local/bin");
    std::fs::create_dir_all(&local_bin).expect("mkdir local bin");
    let uv_file = local_bin.join("uv");
    std::fs::write(&uv_file, b"#!/bin/sh\n").expect("write uv");
    assert_eq!(
        resolve_uv_with(Some(&home), Some(OsStr::new("/usr/bin:/bin"))),
        Some(uv_file.clone())
    );
    assert_eq!(
        resolve_uv_with(None, Some(OsStr::new("/usr/bin:/bin"))),
        None
    );
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn is_basalt_pack_file_only_true_for_existing_basalt_files() {
    let dir = temp_dir("packfile");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let f = dir.join("M.basalt");
    std::fs::write(&f, b"pack").expect("write pack");
    assert!(is_basalt_pack_file(&f));
    assert!(!is_basalt_pack_file(&dir.join("missing.basalt")));
    let other = dir.join("M.gguf");
    std::fs::write(&other, b"gguf").expect("write gguf");
    assert!(!is_basalt_pack_file(&other));
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[tokio::test]
async fn basalt_sidecar_waits_for_health_loaded_true_not_mere_liveness() {
    use std::os::unix::fs::PermissionsExt;
    let dir = temp_dir("health");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let counter = dir.join("hits.txt");
    // Fake basalt binary reads --config JSON for server.port and serves health.
    let script = format!(
        "#!/usr/bin/python3\n\
         import sys, json\n\
         cfg = json.load(open(sys.argv[sys.argv.index('--config') + 1]))\n\
         port = int(cfg['server']['port'])\n\
         counter = {counter:?}\n\
         from http.server import BaseHTTPRequestHandler, HTTPServer\n\
         class H(BaseHTTPRequestHandler):\n\
         \x20   def do_GET(self):\n\
         \x20       n = int(open(counter).read()) + 1 if __import__('os').path.exists(counter) else 1\n\
         \x20       open(counter, 'w').write(str(n))\n\
         \x20       body = json.dumps({{'loaded': n >= 2, 'service': 'basalt'}}).encode()\n\
         \x20       self.send_response(200)\n\
         \x20       self.send_header('Content-Type', 'application/json')\n\
         \x20       self.send_header('Content-Length', str(len(body)))\n\
         \x20       self.end_headers()\n\
         \x20       self.wfile.write(body)\n\
         \x20   def log_message(self, *a):\n\
         \x20       pass\n\
         HTTPServer(('127.0.0.1', port), H).serve_forever()\n",
    );
    let bin = dir.join("basalt");
    std::fs::write(&bin, script).expect("write fake basalt");
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    drop(listener);
    let cfg = build_basalt_config_json(&dir.join("p.basalt"), BASALT_MODEL_ALIAS, port, 8192)
        .expect("cfg");
    let cfg_path = dir.join("basalt_config.json");
    std::fs::write(&cfg_path, cfg).expect("write cfg");

    let engine = BasaltEngine::new(
        tessari_chat_types::EngineId::new("basalt"),
        &bin,
        &cfg_path,
        port,
    )
    .expect("engine")
    .with_ready_timeout(Duration::from_secs(20));
    engine
        .start()
        .await
        .expect("becomes healthy once loaded=true");
    let hits: u32 = std::fs::read_to_string(&counter)
        .expect("counter")
        .trim()
        .parse()
        .expect("u32");
    assert!(
        hits >= 2,
        "polled /health until loaded=true at least twice, got {hits}"
    );
    engine.stop().await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn basalt_release_download_base_uses_github_releases_download_segment() {
    assert!(BASALT_RELEASES_BASE.ends_with("/releases/download"));
    assert_eq!(
        format!("{BASALT_RELEASES_BASE}/{BASALT_DEFAULT_TAG}/release.json"),
        "https://github.com/jesdga95/basalt/releases/download/v0.11.0/release.json"
    );
}
