//! Hermetic offline tests for managed Strata install, update and rollback on failures.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use async_trait::async_trait;
use sha2::{Digest, Sha256};

use super::{
    install_managed_strata_engine_with, managed_strata_cli, managed_strata_root, StrataCmdOut,
    StrataInstallIo,
};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn temp_dir(tag: &str) -> TempDir {
    let n = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "strata-engine-flow-{tag}-{}-{n}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).expect("mkdir temp dir");
    TempDir(p)
}

fn sha_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn manifest_line(version: &str, archive: &str, sha: &str) -> String {
    format!("macos-arm64 {version} {archive} {sha} 1024\n")
}

fn touch_file(path: &Path) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("mkdir parent");
    }
    fs::write(path, b"#!/bin/sh\nexit 0\n").expect("write fake file");
}

struct FakeIo {
    version: String,
    archive_bytes: Vec<u8>,
    manifest_sha: String,
    check_ok: bool,
    single_top_folder: bool,
}

impl FakeIo {
    fn new(version: &str, payload_tag: &str, check_ok: bool, single_top_folder: bool) -> Self {
        let archive_bytes = format!("fake-archive-{payload_tag}").into_bytes();
        let manifest_sha = sha_hex(&archive_bytes);
        Self {
            version: version.to_string(),
            archive_bytes,
            manifest_sha,
            check_ok,
            single_top_folder,
        }
    }
}

#[async_trait]
impl StrataInstallIo for FakeIo {
    async fn fetch_to_file(
        &self,
        url: &str,
        dest: &Path,
        _max_bytes: u64,
        _timeout_secs: u64,
    ) -> Result<(), String> {
        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        if url.ends_with("/install-manifest.txt") {
            let archive = format!("strata-control-{}-macos-arm64.tar.gz", self.version);
            fs::write(
                dest,
                manifest_line(&self.version, &archive, &self.manifest_sha),
            )
            .map_err(|e| e.to_string())?;
            return Ok(());
        }
        if url.ends_with(".tar.gz") {
            fs::write(dest, &self.archive_bytes).map_err(|e| e.to_string())?;
            return Ok(());
        }
        Err(format!("unexpected fetch url: {url}"))
    }

    async fn run_program(
        &self,
        _program: &Path,
        args: &[String],
        extra_env: &BTreeMap<String, String>,
        _timeout_secs: u64,
    ) -> Result<StrataCmdOut, String> {
        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        if args.first().map(String::as_str) == Some("-xzf") {
            let dest = args
                .windows(2)
                .find(|w| w[0] == "-C")
                .map(|w| PathBuf::from(&w[1]))
                .ok_or_else(|| "tar args missing -C".to_string())?;
            let root = if self.single_top_folder {
                dest.join("strata-control-extract")
            } else {
                dest
            };
            touch_file(&root.join("bin/strata"));
            fs::write(
                root.join("bin/strata"),
                format!("fake version {}\n", self.version),
            )
            .map_err(|e| e.to_string())?;
            return Ok(StrataCmdOut {
                success: true,
                stderr_tail: String::new(),
            });
        }
        if args.first().map(String::as_str) == Some("update") {
            let settings_ok = extra_env
                .get("STRATA_SETTINGS_FILE")
                .map(|s| !s.contains(".local/share/strata") && !s.contains(".config/strata"))
                .unwrap_or(false);
            if !settings_ok {
                return Ok(StrataCmdOut {
                    success: false,
                    stderr_tail: "missing isolated STRATA_SETTINGS_FILE".to_string(),
                });
            }
            if self.check_ok {
                return Ok(StrataCmdOut {
                    success: true,
                    stderr_tail: String::new(),
                });
            }
            return Ok(StrataCmdOut {
                success: false,
                stderr_tail: "bad signature from feed".to_string(),
            });
        }
        Ok(StrataCmdOut {
            success: false,
            stderr_tail: format!("unexpected args: {args:?}"),
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_managed_install_update_swaps_current_and_keeps_old_on_bad_checksum_or_signature() {
    let root = temp_dir("install-flow");
    let engines_root = root.0.join("engines");
    let feed = "https://example.invalid/feed";

    let io1 = FakeIo::new("0.1.95", "v1", true, true);
    let out1 = install_managed_strata_engine_with(&engines_root, feed, &io1)
        .await
        .expect("first install succeeds");
    assert_eq!(out1.version, "0.1.95");
    let managed_cli = managed_strata_cli(&engines_root);
    assert!(
        managed_cli.is_file(),
        "managed CLI must exist at current/bin/strata"
    );
    assert_eq!(out1.cli, managed_cli);

    let io2 = FakeIo::new("0.1.96", "v2", true, false);
    let out2 = install_managed_strata_engine_with(&engines_root, feed, &io2)
        .await
        .expect("update to newer version succeeds");
    assert_eq!(out2.version, "0.1.96");
    let content = fs::read_to_string(&managed_cli).expect("read current cli via symlink");
    assert!(
        content.contains("0.1.96"),
        "current symlink switched to 0.1.96, got: {content}"
    );

    // Bad checksum download must NOT touch current working install.
    let mut io_bad_sha = FakeIo::new("0.1.99", "corrupted-bytes", true, false);
    io_bad_sha.manifest_sha = "0".repeat(64);
    let err_sha = install_managed_strata_engine_with(&engines_root, feed, &io_bad_sha)
        .await
        .expect_err("checksum mismatch must fail");
    assert!(
        err_sha.to_lowercase().contains("checksum") || err_sha.to_lowercase().contains("sha"),
        "checksum error names cause: {err_sha}"
    );
    assert!(
        fs::read_to_string(&managed_cli)
            .unwrap_or_default()
            .contains("0.1.96"),
        "previous working version stays current on checksum failure"
    );

    // Signed-feed verification failure must NOT touch current working install.
    let io_bad_sig = FakeIo::new("0.1.98", "bad-sig", false, false);
    let err_sig = install_managed_strata_engine_with(&engines_root, feed, &io_bad_sig)
        .await
        .expect_err("signature check failure must fail install");
    assert!(
        err_sig.contains("bad signature"),
        "signature failure surfaces verifier stderr tail: {err_sig}"
    );
    assert!(
        fs::read_to_string(&managed_cli)
            .unwrap_or_default()
            .contains("0.1.96"),
        "previous working version stays current on signature failure"
    );

    let entries: Vec<String> = fs::read_dir(managed_strata_root(&engines_root))
        .expect("read managed root")
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        !entries
            .iter()
            .any(|n| n.starts_with(".incoming") || n.starts_with(".work")),
        "temporary incoming/work dirs cleaned up: {entries:?}"
    );
}
