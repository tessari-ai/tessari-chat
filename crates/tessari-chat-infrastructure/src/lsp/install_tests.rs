//! Offline unit/integration tests for `install.rs` (no network or real npm registry).

use std::ffi::OsString;
use std::io::Write;
use std::sync::Mutex;

use async_trait::async_trait;

use super::*;
use crate::lsp::install_recipe::probe_server_binary_in;
use crate::lsp::BinaryOverrides;

static NEXT_TMP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = NEXT_TMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("tessari-lsp-inst-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("create temp dir");
        Self(p)
    }

    fn write_exec(&self, name: &str, body: &str) -> PathBuf {
        let p = self.0.join(name);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).expect("mkdir exec parent");
        }
        std::fs::write(&p, body).expect("write exec file");
        set_executable_mode(&p).expect("chmod exec file");
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn gz_bytes(raw: &[u8]) -> Vec<u8> {
    use flate2::write::GzEncoder;
    let mut enc = GzEncoder::new(Vec::new(), flate2::Compression::default());
    enc.write_all(raw).expect("gzip write");
    enc.finish().expect("gzip finish")
}

struct FakeFetcher {
    body: Vec<u8>,
    fail: bool,
    urls: Mutex<Vec<String>>,
}

impl FakeFetcher {
    fn ok(body: Vec<u8>) -> Self {
        Self {
            body,
            fail: false,
            urls: Mutex::new(Vec::new()),
        }
    }
}

#[async_trait]
impl LspArchiveFetcher for FakeFetcher {
    async fn fetch(&self, url: &str, max_bytes: usize) -> LspResult<Vec<u8>> {
        self.urls.lock().expect("urls lock").push(url.to_string());
        if self.fail {
            return Err(LspError::Protocol(
                "fetch offline simulated error".to_string(),
            ));
        }
        if self.body.len() > max_bytes {
            return Err(LspError::Protocol("body over max".to_string()));
        }
        Ok(self.body.clone())
    }
}

fn assert_no_tmp_leftovers(dir: &Path) {
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd {
            let p = e.expect("entry").path();
            assert!(
                !p.to_string_lossy().contains(".tmp"),
                "leftover temp file found: {p:?}"
            );
        }
    }
}

#[test]
fn server_kinds_metadata_and_ids_round_trip() {
    assert_eq!(LspServerKind::ALL.len(), 3);
    for kind in LspServerKind::ALL {
        assert_eq!(LspServerKind::from_id(kind.id()), Some(kind));
        assert!(!kind.language_label().is_empty());
        assert!(!kind.server_label().is_empty());
    }
    assert_eq!(LspServerKind::from_id("go"), None);
    assert_eq!(
        LspServerKind::RustAnalyzer.managed_binary_rel(),
        PathBuf::from("rust-analyzer/rust-analyzer")
    );
    assert_eq!(
        LspServerKind::TypeScript.managed_binary_rel(),
        PathBuf::from("typescript/node_modules/.bin/typescript-language-server")
    );
    assert_eq!(
        LspServerKind::Pyright.managed_binary_rel(),
        PathBuf::from("python/node_modules/.bin/pyright-langserver")
    );
    assert_eq!(LspServerKind::Pyright.npm_packages(), &["pyright"]);
    assert_eq!(
        LspServerKind::TypeScript.npm_packages(),
        &["typescript@5.9.3", "typescript-language-server"],
        "typescript must stay on 5.x classic tsserver line (npm latest 7.x drops lib/tsserver.js)"
    );
}

#[test]
fn npm_install_args_disable_scripts_and_use_prefix_without_shell() {
    let prefix = Path::new("/tmp/lsp root/py");
    let args = npm_install_args(prefix, LspServerKind::TypeScript);
    assert_eq!(args[0], "install");
    let pos = args
        .iter()
        .position(|a| a == "--prefix")
        .expect("--prefix arg");
    assert_eq!(args[pos + 1], "/tmp/lsp root/py");
    assert!(args.iter().any(|a| a == "--ignore-scripts"));
    assert!(args.iter().any(|a| a == "--no-audit"));
    assert!(args.iter().any(|a| a == "--no-fund"));
    assert_eq!(
        args.last().map(String::as_str),
        Some("typescript-language-server")
    );
    for a in &args {
        assert!(
            !a.contains("&&") && !a.contains(';'),
            "no shell operators in argv"
        );
    }
}

#[test]
fn rust_analyzer_asset_urls_cover_supported_arches_and_reject_unknown() {
    assert_eq!(
        rust_analyzer_download_url("aarch64").expect("arm64 url"),
        "https://github.com/rust-lang/rust-analyzer/releases/latest/download/rust-analyzer-aarch64-apple-darwin.gz"
    );
    assert_eq!(
        rust_analyzer_download_url("x86_64").expect("x64 url"),
        "https://github.com/rust-lang/rust-analyzer/releases/latest/download/rust-analyzer-x86_64-apple-darwin.gz"
    );
    assert!(rust_analyzer_download_url("riscv64").is_err());
}

#[test]
fn gunzip_bounded_round_trips_and_refuses_corrupt_or_oversized() {
    let raw = b"#!/bin/sh\necho rust-analyzer binary payload\n".repeat(200);
    let gz = gz_bytes(&raw);
    let out = gunzip_bounded(&gz, raw.len()).expect("valid gzip decompresses");
    assert_eq!(out, raw, "byte-exact gunzip output");

    assert!(
        gunzip_bounded(b"not gzip bytes", 1024).is_err(),
        "corrupt gzip refused"
    );
    assert!(
        gunzip_bounded(&gz, raw.len().saturating_sub(1)).is_err(),
        "expanding beyond cap refused"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rust_install_writes_executable_atomically_and_probe_finds_managed_binary() {
    let t = TempDir::new("ra-ok");
    let payload = b"#!/bin/sh\necho fake-rust-analyzer\n";
    let fetcher = Arc::new(FakeFetcher::ok(gz_bytes(payload)));
    let deps = LspInstallDeps {
        npm_program: None,
        fetcher: fetcher.clone(),
        runner: Arc::new(ProcessCommandRunner),
        path_env: Some(OsString::new()),
    };
    let managed_root = t.0.join("lsp-servers");
    let installed = install_lsp_server_with(LspServerKind::RustAnalyzer, &managed_root, &deps)
        .await
        .expect("rust-analyzer install succeeds from gz fixture");
    assert_eq!(
        installed,
        managed_binary_path(&managed_root, LspServerKind::RustAnalyzer)
    );
    assert_eq!(std::fs::read(&installed).expect("read installed"), payload);
    assert!(
        is_executable_file(&installed),
        "installed binary has exec bit"
    );
    assert_no_tmp_leftovers(&managed_root.join("rust-analyzer"));

    let urls = fetcher.urls.lock().expect("urls lock");
    assert_eq!(urls.len(), 1);
    assert!(urls[0].contains(&rust_analyzer_asset_name(std::env::consts::ARCH).expect("asset")));

    let overrides = BinaryOverrides::default();
    let probed = probe_server_binary_in(
        LspServerKind::RustAnalyzer,
        &overrides,
        &managed_root,
        Some(OsString::new()),
        None,
    );
    assert_eq!(
        probed.as_deref(),
        Some(installed.as_path()),
        "managed binary probed"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rust_install_corrupt_or_failed_fetch_leaves_no_binary_or_tmp_files() {
    let t = TempDir::new("ra-bad");
    let managed_root = t.0.join("lsp-servers");
    let bad_gz = LspInstallDeps {
        npm_program: None,
        fetcher: Arc::new(FakeFetcher::ok(b"corrupt".to_vec())),
        runner: Arc::new(ProcessCommandRunner),
        path_env: Some(OsString::new()),
    };
    assert!(
        install_lsp_server_with(LspServerKind::RustAnalyzer, &managed_root, &bad_gz)
            .await
            .is_err()
    );

    let failed_fetch = LspInstallDeps {
        npm_program: None,
        fetcher: Arc::new(FakeFetcher {
            body: Vec::new(),
            fail: true,
            urls: Mutex::new(Vec::new()),
        }),
        runner: Arc::new(ProcessCommandRunner),
        path_env: Some(OsString::new()),
    };
    assert!(
        install_lsp_server_with(LspServerKind::RustAnalyzer, &managed_root, &failed_fetch)
            .await
            .is_err()
    );

    let target = managed_binary_path(&managed_root, LspServerKind::RustAnalyzer);
    assert!(
        !target.exists(),
        "failed install leaves no binary at target"
    );
    assert_no_tmp_leftovers(&managed_root.join("rust-analyzer"));
}

fn fake_npm_script(t: &TempDir, bin_name: &str, exit_code: i32) -> (PathBuf, PathBuf) {
    let log = t.0.join(format!("npm-{bin_name}-args.txt"));
    let script = format!(
        "#!/bin/sh\nprintf '%s\\n' \"$@\" > '{}'\nprefix=''\nwhile [ \"$#\" -gt 0 ]; do\n  if [ \"$1\" = \"--prefix\" ]; then\n    shift\n    prefix=\"$1\"\n    break\n  fi\n  shift\ndone\nmkdir -p \"$prefix/node_modules/.bin\"\nprintf '#!/bin/sh\\n' > \"$prefix/node_modules/.bin/{bin_name}\"\nchmod 755 \"$prefix/node_modules/.bin/{bin_name}\"\necho 'registry boom' >&2\nexit {exit_code}\n",
        log.display()
    );
    let p = t.write_exec("fake-npm", &script);
    (p, log)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn typescript_install_runs_real_npm_argv_with_ignore_scripts_and_creates_server() {
    let t = TempDir::new("ts-ok");
    let (npm, log) = fake_npm_script(&t, "typescript-language-server", 0);
    let deps = LspInstallDeps {
        npm_program: Some(npm),
        fetcher: Arc::new(FakeFetcher::ok(Vec::new())),
        runner: Arc::new(ProcessCommandRunner),
        path_env: Some(OsString::new()),
    };
    let managed_root = t.0.join("lsp-servers");
    let bin = install_lsp_server_with(LspServerKind::TypeScript, &managed_root, &deps)
        .await
        .expect("typescript install via fake npm script");
    assert!(is_executable_file(&bin));
    assert_eq!(
        bin.file_name().and_then(|s| s.to_str()),
        Some("typescript-language-server")
    );
    let recorded = std::fs::read_to_string(&log).expect("read recorded npm argv");
    assert!(
        recorded.lines().any(|l| l == "--ignore-scripts"),
        "args recorded: {recorded}"
    );
    assert!(
        recorded.lines().any(|l| l == "typescript@5.9.3"),
        "typescript peer installed: {recorded}"
    );

    let probed = probe_server_binary_in(
        LspServerKind::TypeScript,
        &BinaryOverrides::default(),
        &managed_root,
        Some(OsString::new()),
        None,
    );
    assert_eq!(probed.as_deref(), Some(bin.as_path()));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pyright_install_via_npm_creates_pyright_langserver_and_probe_finds_it() {
    let t = TempDir::new("py-ok");
    let (npm, _) = fake_npm_script(&t, "pyright-langserver", 0);
    let deps = LspInstallDeps {
        npm_program: Some(npm),
        fetcher: Arc::new(FakeFetcher::ok(Vec::new())),
        runner: Arc::new(ProcessCommandRunner),
        path_env: Some(OsString::new()),
    };
    let managed_root = t.0.join("lsp-servers");
    let bin = install_lsp_server_with(LspServerKind::Pyright, &managed_root, &deps)
        .await
        .expect("pyright install");
    assert_eq!(
        bin,
        managed_root.join("python/node_modules/.bin/pyright-langserver")
    );
    assert!(is_executable_file(&bin));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn npm_nonzero_exit_surfaces_stderr_and_missing_npm_is_actionable() {
    let t = TempDir::new("npm-fail");
    let (npm, _) = fake_npm_script(&t, "pyright-langserver", 7);
    let managed_root = t.0.join("lsp-servers");
    let failing = LspInstallDeps {
        npm_program: Some(npm),
        fetcher: Arc::new(FakeFetcher::ok(Vec::new())),
        runner: Arc::new(ProcessCommandRunner),
        path_env: Some(OsString::new()),
    };
    let err = install_lsp_server_with(LspServerKind::Pyright, &managed_root, &failing)
        .await
        .expect_err("exit code 7 must fail install");
    assert!(
        err.to_string().contains("registry boom"),
        "stderr surfaced: {err}"
    );
    assert!(!managed_binary_path(&managed_root, LspServerKind::Pyright).exists());

    let empty_bin_dir = t.0.join("empty-bin");
    std::fs::create_dir_all(&empty_bin_dir).expect("mkdir empty bin");
    let no_npm = LspInstallDeps {
        npm_program: None,
        fetcher: Arc::new(FakeFetcher::ok(Vec::new())),
        runner: Arc::new(ProcessCommandRunner),
        path_env: Some(OsString::from(&empty_bin_dir)),
    };
    let err2 = install_lsp_server_with(LspServerKind::TypeScript, &t.0.join("m2"), &no_npm)
        .await
        .expect_err("missing npm fails with clear message");
    let msg = err2.to_string();
    assert!(
        msg.contains("npm") && msg.contains("Node"),
        "actionable npm error: {msg}"
    );
}

#[test]
fn invalid_explicit_override_fails_closed_without_fallback_in_probe() {
    let t = TempDir::new("override-gate");
    let managed_root = t.0.join("lsp-servers");
    let managed = managed_binary_path(&managed_root, LspServerKind::RustAnalyzer);
    if let Some(parent) = managed.parent() {
        std::fs::create_dir_all(parent).expect("mkdir managed");
    }
    t.write_exec("lsp-servers/rust-analyzer/rust-analyzer", "#!/bin/sh\n");
    assert!(is_executable_file(&managed), "managed binary exists");

    let bad_override = BinaryOverrides {
        rust: managed_root
            .join("missing-ra")
            .to_string_lossy()
            .into_owned(),
        typescript: String::new(),
        python: String::new(),
    };
    assert!(bad_override.rust.starts_with('/'));
    let probed = probe_server_binary_in(
        LspServerKind::RustAnalyzer,
        &bad_override,
        &managed_root,
        Some(OsString::new()),
        None,
    );
    assert_eq!(
        probed, None,
        "invalid explicit override never falls back to managed copy"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn npm_script_with_env_node_shebang_finds_node_from_augmented_path() {
    let t = TempDir::new("npm-env-node");
    let node_dir = t.0.join("custom-node-bin");
    let node_log = t.0.join("node-ran.log");
    let node_script = format!(
        "#!/bin/sh\necho \"node-ran PATH=$PATH\" > '{}'\nprefix=''\nwhile [ \"$#\" -gt 0 ]; do\n  if [ \"$1\" = \"--prefix\" ]; then shift; prefix=\"$1\"; break; fi\n  shift\ndone\nmkdir -p \"$prefix/node_modules/.bin\"\nprintf '#!/bin/sh\\n' > \"$prefix/node_modules/.bin/pyright-langserver\"\nchmod 755 \"$prefix/node_modules/.bin/pyright-langserver\"\nexit 0\n",
        node_log.display()
    );
    let fake_node = node_dir.join("node");
    std::fs::create_dir_all(&node_dir).expect("mkdir custom node dir");
    std::fs::write(&fake_node, node_script).expect("write fake node");
    set_executable_mode(&fake_node).expect("chmod fake node");

    // npm-style script whose interpreter comes from `#!/usr/bin/env node` (not `/bin/sh`).
    let npm_shim = t.write_exec(
        "npm-env-node",
        "#!/usr/bin/env node\nconsole.log('real node should not parse this as sh');\n",
    );
    let deps = LspInstallDeps {
        npm_program: Some(npm_shim),
        fetcher: Arc::new(FakeFetcher::ok(Vec::new())),
        runner: Arc::new(ProcessCommandRunner),
        path_env: Some(node_dir.as_os_str().to_os_string()),
    };
    let managed_root = t.0.join("managed-lsp");
    let bin = install_lsp_server_with(LspServerKind::Pyright, &managed_root, &deps)
        .await
        .expect("npm script with env node shebang must find node via augmented PATH");
    assert!(is_executable_file(&bin));
    let log = std::fs::read_to_string(&node_log).expect("fake node marker written");
    assert!(
        log.contains(&node_dir.to_string_lossy().into_owned()),
        "child PATH must include custom node dir first: {log}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn npm_exit_zero_without_binary_artifact_is_reported_as_error() {
    let t = TempDir::new("npm-empty");
    let script = "#!/bin/sh\nexit 0\n";
    let npm = t.write_exec("noop-npm", script);
    let deps = LspInstallDeps {
        npm_program: Some(npm),
        fetcher: Arc::new(FakeFetcher::ok(Vec::new())),
        runner: Arc::new(ProcessCommandRunner),
        path_env: Some(OsString::new()),
    };
    assert!(
        install_lsp_server_with(LspServerKind::TypeScript, &t.0.join("m"), &deps)
            .await
            .is_err()
    );
}
