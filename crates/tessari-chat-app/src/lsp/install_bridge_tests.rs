//! Subprocess regression guard: `install_lsp_server` runs on shared tokio runtime from a non-tokio executor.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use tessari_chat_infrastructure::lsp::install::{LspArchiveFetcher, ProcessCommandRunner};
use tessari_chat_infrastructure::lsp::{LspInstallDeps, LspResult};
use tessari_chat_ui::views::ChatStore;

use crate::hook_test_support::{build_store, open_storage, RecordingEngine, TempDir};

const CHILD_ENV: &str = "TESSARI_LSP_INSTALL_CHILD";
const CHILD_MARKER: &str = "LSP_INSTALL_CHILD_DONE";
const TEST_NAME: &str =
    "lsp::install_bridge_tests::test_install_lsp_server_from_non_tokio_executor_completes_on_shared_runtime";

/// Pre-compressed gzip of `#!/bin/sh\nexit 0\n` (deterministic `mtime=0`).
const RA_GZ: &[u8] = &[
    31, 139, 8, 0, 0, 0, 0, 0, 2, 19, 83, 86, 212, 79, 202, 204, 211, 47, 206, 224, 74, 173, 200,
    44, 81, 48, 224, 2, 0, 226, 134, 69, 195, 17, 0, 0, 0,
];

struct ReactorProbeFetcher {
    calls: AtomicUsize,
}

#[async_trait::async_trait]
impl LspArchiveFetcher for ReactorProbeFetcher {
    async fn fetch(&self, url: &str, _max_bytes: usize) -> LspResult<Vec<u8>> {
        assert!(
            url.starts_with("https://github.com/rust-lang/rust-analyzer/releases/"),
            "rust install must request official rust-analyzer release URL, got {url}"
        );
        self.calls.fetch_add(1, Ordering::Relaxed);
        // Real tokio timer: panics with `no reactor running` if polled off tokio runtime.
        tokio::time::sleep(Duration::from_millis(2)).await;
        Ok(RA_GZ.to_vec())
    }
}

fn write_fake_npm(dir: &Path, binary_rel: &str) -> PathBuf {
    let script = dir.join("fake-npm.sh");
    let bin_dir = Path::new(binary_rel)
        .parent()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    let body = format!(
        "#!/bin/sh\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = \"--prefix\" ]; then\n    shift\n    mkdir -p \"$1/{bin_dir}\"\n    printf '#!/bin/sh\\nexit 0\\n' > \"$1/{binary_rel}\"\n    chmod 755 \"$1/{binary_rel}\"\n    exit 0\n  fi\n  shift\ndone\nexit 1\n",
    );
    std::fs::write(&script, body).unwrap_or_else(|e| panic!("write fake npm: {e}"));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
            .unwrap_or_else(|e| panic!("chmod fake npm: {e}"));
    }
    script
}

fn run_child_body() {
    assert!(
        tokio::runtime::Handle::try_current().is_err(),
        "outer child thread must not run inside a tokio runtime (GPUI-like executor)"
    );
    let dir = TempDir::new("lsp-install-bridge");
    let (store, storage, fetcher, managed_root) = crate::runtime::tokio_runtime().block_on(async {
        let storage = open_storage(&dir.0).await;
        let engine = RecordingEngine::new(Vec::new());
        let store = build_store(&dir.0, &storage, engine);
        let managed_root = store
            .lsp_managed_root()
            .unwrap_or_else(|| panic!("StorageStore must report lsp_managed_root"));
        (
            store,
            storage,
            Arc::new(ReactorProbeFetcher {
                calls: AtomicUsize::new(0),
            }),
            managed_root,
        )
    });

    assert!(
        tokio::runtime::Handle::try_current().is_err(),
        "install must be driven from a non-tokio executor like GPUI cx.spawn"
    );
    assert_eq!(
        managed_root,
        dir.0.join("lsp"),
        "managed LSP folder must be app data root + lsp"
    );

    // Arrange: offline fetcher whose body genuinely needs a tokio reactor.
    let rust_deps = LspInstallDeps {
        npm_program: None,
        fetcher: fetcher.clone(),
        runner: Arc::new(ProcessCommandRunner),
        path_env: Some(std::ffi::OsString::new()),
    };
    // Act
    let rust_result =
        futures::executor::block_on(store.install_lsp_server_with_deps("rust", rust_deps));
    // Assert
    let expected_ra = dir.0.join("lsp/rust-analyzer/rust-analyzer");
    assert_eq!(
        rust_result,
        Ok(expected_ra.to_string_lossy().into_owned()),
        "rust install from non-tokio executor must succeed"
    );
    assert_eq!(
        std::fs::read(&expected_ra).unwrap_or_default(),
        b"#!/bin/sh\nexit 0\n",
        "installed rust-analyzer payload must match fetched archive"
    );
    assert_eq!(
        fetcher.calls.load(Ordering::Relaxed),
        1,
        "archive fetcher must actually run once (control against early-return)"
    );

    // npm branch with REAL ProcessCommandRunner (tokio::process + tokio::time::timeout) and local script.
    let npm_script = write_fake_npm(&dir.0, "node_modules/.bin/pyright-langserver");
    let npm_deps = LspInstallDeps {
        npm_program: Some(npm_script),
        fetcher: fetcher.clone(),
        runner: Arc::new(ProcessCommandRunner),
        path_env: Some(std::ffi::OsString::new()),
    };
    let py_result =
        futures::executor::block_on(store.install_lsp_server_with_deps("python", npm_deps));
    let expected_py = dir
        .0
        .join("lsp/python/node_modules/.bin/pyright-langserver");
    assert_eq!(
        py_result,
        Ok(expected_py.to_string_lossy().into_owned()),
        "python npm install via real ProcessCommandRunner must succeed from non-tokio executor"
    );
    assert!(
        expected_py.is_file(),
        "npm-installed pyright binary written"
    );

    drop(store);
    drop(storage);
    println!("{CHILD_MARKER}");
    let _ = std::io::stdout().flush();
}

#[test]
fn test_install_lsp_server_from_non_tokio_executor_completes_on_shared_runtime() {
    if std::env::var_os(CHILD_ENV).is_some() {
        run_child_body();
        return;
    }

    let exe = std::env::current_exe().unwrap_or_else(|e| panic!("current_exe: {e}"));
    let out = std::process::Command::new(exe)
        .arg("--exact")
        .arg(TEST_NAME)
        .arg("--nocapture")
        .arg("--test-threads=1")
        .env(CHILD_ENV, "1")
        .output()
        .unwrap_or_else(|e| panic!("spawn current_exe child: {e}"));
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();

    assert!(
        out.status.success(),
        "LSP install child process must exit cleanly (no reactor panic / SIGABRT); status={:?}\nstdout={stdout}\nstderr={stderr}",
        out.status.code()
    );
    assert!(
        !stderr.contains("no reactor running") && !stderr.contains("Handle::current"),
        "install_lsp_server must not look up tokio reactor on GPUI-like executor; stderr={stderr}"
    );
    assert!(
        stdout.contains(CHILD_MARKER),
        "child marker {CHILD_MARKER} must be printed (install really completed); stdout={stdout}"
    );
}
