//! Off-tokio store bridge tests for managed Strata engine install/update seam.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use tessari_chat_infrastructure::engines::strata_engine::{
    managed_strata_cli, sha256_hex_bytes, StrataCmdOut, StrataInstallIo,
};

use crate::hook_test_support::{build_store, open_storage, RecordingEngine, TempDir};

struct StoreFakeIo {
    version: String,
}

#[async_trait]
impl StrataInstallIo for StoreFakeIo {
    async fn fetch_to_file(
        &self,
        url: &str,
        dest: &Path,
        _max_bytes: u64,
        _timeout_secs: u64,
    ) -> Result<(), String> {
        // Real tokio timer: panics if store did not bridge onto shared tokio runtime.
        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        if url.ends_with("install-manifest.txt") {
            let archive = format!("strata-control-{}-macos-arm64.tar.gz", self.version);
            let bytes = format!("archive-{}", self.version);
            let sha = sha256_hex_bytes(bytes.as_bytes());
            fs::write(
                dest,
                format!("macos-arm64 {} {archive} {sha} 100\n", self.version),
            )
            .map_err(|e| e.to_string())?;
            return Ok(());
        }
        let bytes = format!("archive-{}", self.version);
        fs::write(dest, bytes).map_err(|e| e.to_string())
    }

    async fn run_program(
        &self,
        _program: &Path,
        args: &[String],
        _extra_env: &BTreeMap<String, String>,
        _timeout_secs: u64,
    ) -> Result<StrataCmdOut, String> {
        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        if args.first().map(String::as_str) == Some("-xzf") {
            let dest = args
                .windows(2)
                .find(|w| w[0] == "-C")
                .map(|w| PathBuf::from(&w[1]))
                .ok_or_else(|| "missing -C".to_string())?;
            let bin = dest.join("bin/strata");
            fs::create_dir_all(dest.join("bin")).map_err(|e| e.to_string())?;
            fs::write(&bin, b"#!/bin/sh\nexit 0\n").map_err(|e| e.to_string())?;
            return Ok(StrataCmdOut {
                success: true,
                stderr_tail: String::new(),
            });
        }
        Ok(StrataCmdOut {
            success: true,
            stderr_tail: String::new(),
        })
    }
}

#[test]
fn test_store_managed_strata_install_bridges_from_non_tokio_executor() {
    assert!(tokio::runtime::Handle::try_current().is_err());
    let dir = TempDir::new("store-strata-engine-bridge");
    let (store, storage) = crate::runtime::tokio_runtime().block_on(async {
        let storage = open_storage(&dir.0.join("db")).await;
        let engine = RecordingEngine::new(Vec::new());
        let store = build_store(&dir.0, &storage, engine);
        (store, storage)
    });

    let label =
        futures::executor::block_on(store.install_strata_engine_with_io(Arc::new(StoreFakeIo {
            version: "0.1.96".to_string(),
        })))
        .expect("managed install via store bridge succeeds");
    assert!(
        label.contains("0.1.96"),
        "outcome names installed version: {label}"
    );
    let cli = managed_strata_cli(&dir.0.join("engines"));
    assert!(
        cli.is_file(),
        "managed CLI written under store engines root: {cli:?}"
    );

    drop(store);
    drop(storage);
}

#[test]
fn test_store_check_strata_update_reads_managed_symlink_and_offers_only_newer() {
    use async_trait::async_trait;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tessari_chat_infrastructure::engines::strata_engine::{
        sha256_hex_bytes, StrataCmdOut, StrataInstallIo,
    };

    struct FeedOnlyIo {
        version: String,
        calls: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl StrataInstallIo for FeedOnlyIo {
        async fn fetch_to_file(
            &self,
            url: &str,
            dest: &Path,
            _max_bytes: u64,
            _timeout_secs: u64,
        ) -> Result<(), String> {
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
            self.calls.fetch_add(1, Ordering::SeqCst);
            assert!(
                url.ends_with("install-manifest.txt"),
                "check fetches only manifest, got {url}"
            );
            let archive = format!("strata-control-{}-macos-arm64.tar.gz", self.version);
            let sha = sha256_hex_bytes(self.version.as_bytes());
            fs::write(
                dest,
                format!("macos-arm64 {} {archive} {sha} 100\n", self.version),
            )
            .map_err(|e| e.to_string())
        }

        async fn run_program(
            &self,
            _program: &Path,
            _args: &[String],
            _extra_env: &BTreeMap<String, String>,
            _timeout_secs: u64,
        ) -> Result<StrataCmdOut, String> {
            Err("update check must not run installer or subprocess programs".to_string())
        }
    }

    assert!(tokio::runtime::Handle::try_current().is_err());
    let dir = TempDir::new("store-strata-update-check");
    let (store, storage) = crate::runtime::tokio_runtime().block_on(async {
        let storage = open_storage(&dir.0.join("db")).await;
        let engine = RecordingEngine::new(Vec::new());
        let store = build_store(&dir.0, &storage, engine);
        (store, storage)
    });

    // Not installed: no network fetch needed, offers no update.
    let un_calls = Arc::new(AtomicUsize::new(0));
    let un = futures::executor::block_on(store.check_strata_engine_update_with_io(Arc::new(
        FeedOnlyIo {
            version: "0.1.96".to_string(),
            calls: un_calls.clone(),
        },
    )))
    .expect("check on uninstalled machine succeeds offline");
    assert!(!un.installed_managed);
    assert!(!un.update_available);
    assert_eq!(
        un_calls.load(Ordering::SeqCst),
        0,
        "uninstalled check must not fetch"
    );

    // Install 0.1.96 into temp managed engines root via the real install path.
    futures::executor::block_on(store.install_strata_engine_with_io(Arc::new(StoreFakeIo {
        version: "0.1.96".to_string(),
    })))
    .expect("initial managed install 0.1.96");

    // Same version on feed -> Up to date, no update offer.
    let same_calls = Arc::new(AtomicUsize::new(0));
    let same = futures::executor::block_on(store.check_strata_engine_update_with_io(Arc::new(
        FeedOnlyIo {
            version: "0.1.96".to_string(),
            calls: same_calls.clone(),
        },
    )))
    .expect("check same version");
    assert!(same.installed_managed);
    assert_eq!(same.current_version.as_deref(), Some("0.1.96"));
    assert_eq!(same.available_version, "0.1.96");
    assert!(!same.update_available, "same version must not offer update");
    assert!(
        same.status_text.contains("Up to date"),
        "status note: {}",
        same.status_text
    );
    assert_eq!(same_calls.load(Ordering::SeqCst), 1);

    // Newer version on feed -> update offered with both versions in status note.
    let new_calls = Arc::new(AtomicUsize::new(0));
    let newer = futures::executor::block_on(store.check_strata_engine_update_with_io(Arc::new(
        FeedOnlyIo {
            version: "0.1.100".to_string(),
            calls: new_calls.clone(),
        },
    )))
    .expect("check newer version");
    assert!(newer.installed_managed);
    assert_eq!(newer.current_version.as_deref(), Some("0.1.96"));
    assert_eq!(newer.available_version, "0.1.100");
    assert!(newer.update_available, "newer version must be offered");
    assert!(newer.status_text.contains("0.1.96") && newer.status_text.contains("0.1.100"));
    assert_eq!(new_calls.load(Ordering::SeqCst), 1);

    drop(store);
    drop(storage);
}
