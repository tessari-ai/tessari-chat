//! Managed qwen4_fast install, SHA-256 verification, rollback and update-check tests.

use std::path::PathBuf;

use crate::engines::install_test_io::{build_tar_gz, FakeInstallIo};
use crate::engines::strata_engine::sha256_hex_bytes;

use super::*;

const TAG: &str = "v0.4.1";
const ARCHIVE: &str = "qwen4_fast-macos-arm64.tar.gz";

fn temp_dir(label: &str) -> PathBuf {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!("tessari-q4fi-{label}-{}-{n}", std::process::id()))
}

fn seed_release(io: &FakeInstallIo, archive_bytes: &[u8], sum_override: Option<&str>, base: &str) {
    let sha = sum_override
        .map(str::to_string)
        .unwrap_or_else(|| sha256_hex_bytes(archive_bytes));
    let sums = format!("{sha}  {ARCHIVE}\n");
    io.put(&format!("{base}/{TAG}/SHA256SUMS.txt"), sums.into_bytes());
    io.put(&format!("{base}/{TAG}/{ARCHIVE}"), archive_bytes.to_vec());
    io.put(
        &format!("{RAW}/{TAG}/tools/serve.py"),
        b"# qwen4_fast serve.py official script\n".to_vec(),
    );
}

const RAW: &str = "https://raw.example.test/q4f";
const BASE: &str = "https://github.example.test/q4f";

#[cfg(unix)]
#[tokio::test]
async fn q4fast_install_verifies_sha_publishes_current_serve_py_and_python_deps() {
    let engines_root = temp_dir("ok");
    let io = FakeInstallIo::new();
    let tar = build_tar_gz(&[("qwen4_fast_metal", b"FAKE-METAL-BINARY")]);
    seed_release(&io, &tar, None, BASE);
    let out = install_q4fast_with(&engines_root, TAG, BASE, RAW, "macos", "aarch64", &io)
        .await
        .expect("qwen4_fast install succeeds with matching sha");
    assert_eq!(out.version, TAG);
    assert_eq!(
        installed_q4fast_version(&engines_root).as_deref(),
        Some(TAG),
        "current symlink points at v0.4.1"
    );
    let current = q4fast_current_dir(&engines_root);
    assert_eq!(
        std::fs::read(current.join("qwen4_fast_metal")).expect("binary present"),
        b"FAKE-METAL-BINARY"
    );
    assert_eq!(
        std::fs::read(current.join("tools/serve.py")).expect("serve.py present"),
        b"# qwen4_fast serve.py official script\n"
    );
    let calls = io.recorded_calls();
    assert!(
        calls.iter().any(|c| c.contains("pip")
            && c.contains("install")
            && c.contains("tokenizers")
            && c.contains("jinja2")),
        "installs tokenizers and jinja2 into managed venv: {calls:?}"
    );
    let _ = std::fs::remove_dir_all(&engines_root);
}

#[cfg(unix)]
#[tokio::test]
async fn q4fast_install_skips_pip_when_venv_already_imports_deps() {
    let engines_root = temp_dir("idem");
    let io = FakeInstallIo::new().with_probe_ok(true);
    let tar = build_tar_gz(&[("qwen4_fast_metal", b"BIN2")]);
    seed_release(&io, &tar, None, BASE);
    install_q4fast_with(&engines_root, TAG, BASE, RAW, "macos", "aarch64", &io)
        .await
        .expect("install ok");
    let calls = io.recorded_calls();
    assert!(
        q4fast_current_dir(&engines_root)
            .join("qwen4_fast_metal")
            .is_file(),
        "install must actually publish binary before idempotence check"
    );
    assert!(
        calls.iter().any(|c| c.contains(" -c ")),
        "venv dependency import probe must run: {calls:?}"
    );
    assert!(
        !calls
            .iter()
            .any(|c| c.contains("pip") && c.contains("install")),
        "already-importable deps do not run pip install: {calls:?}"
    );
    let _ = std::fs::remove_dir_all(&engines_root);
}

#[cfg(unix)]
#[tokio::test]
async fn q4fast_checksum_mismatch_keeps_previous_current_and_refuses_publish() {
    let engines_root = temp_dir("badsha");
    let managed = q4fast_managed_root(&engines_root);
    let old_dir = managed.join("versions/v0.4.0");
    std::fs::create_dir_all(&old_dir).expect("mkdir old");
    std::fs::write(old_dir.join("qwen4_fast_metal"), b"OLD-BIN").expect("old bin");
    std::os::unix::fs::symlink(&old_dir, managed.join("current")).expect("seed current symlink");

    let io = FakeInstallIo::new();
    let tar = build_tar_gz(&[("qwen4_fast_metal", b"TAMPERED")]);
    let wrong = "f".repeat(64);
    seed_release(&io, &tar, Some(&wrong), BASE);
    let res = install_q4fast_with(&engines_root, TAG, BASE, RAW, "macos", "aarch64", &io).await;
    let err = res.expect_err("checksum mismatch must be refused");
    assert!(
        err.to_ascii_lowercase().contains("sha-256"),
        "names sha-256 refusal: {err}"
    );
    assert_eq!(
        installed_q4fast_version(&engines_root).as_deref(),
        Some("v0.4.0"),
        "previous current version stays active after failed install"
    );
    assert!(!managed.join("versions/v0.4.1").exists());
    assert_eq!(
        std::fs::read(old_dir.join("qwen4_fast_metal")).expect("old bin still there"),
        b"OLD-BIN"
    );
    let _ = std::fs::remove_dir_all(&engines_root);
}

#[cfg(unix)]
#[tokio::test]
async fn q4fast_update_check_compares_github_latest_tag_without_downloading_archive() {
    let engines_root = temp_dir("upd");
    let managed = q4fast_managed_root(&engines_root);
    let vdir = managed.join("versions/v0.4.1");
    std::fs::create_dir_all(vdir.join("tools")).expect("mkdir tools");
    std::fs::write(vdir.join("qwen4_fast_metal"), b"BIN").expect("bin");
    std::fs::write(vdir.join("tools/serve.py"), b"# serve").expect("serve");
    std::os::unix::fs::symlink(&vdir, managed.join("current")).expect("symlink");

    let io = FakeInstallIo::new();
    io.put(Q4FAST_LATEST_API, br#"{"tag_name":"v0.4.2"}"#.to_vec());
    let check = check_q4fast_update_with(&engines_root, Q4FAST_LATEST_API, &io)
        .await
        .expect("update check ok");
    assert!(check.installed, "installed true");
    assert_eq!(check.current_version.as_deref(), Some("v0.4.1"));
    assert_eq!(check.available_version, "v0.4.2");
    assert!(release_tag_is_newer(
        check.current_version.as_deref().unwrap_or_default(),
        &check.available_version
    ));
    let calls = io.recorded_calls();
    assert!(
        !calls.iter().any(|c| c.contains("tar.gz")),
        "no archive run"
    );
    let _ = std::fs::remove_dir_all(&engines_root);
}

#[tokio::test]
async fn q4fast_linux_archive_install_stages_cuda_iq_binary() {
    let engines_root = temp_dir("linux");
    let io = FakeInstallIo::new();
    let larch = "qwen4_fast-linux-x86_64.tar.gz";
    let tar = build_tar_gz(&[("qwen4_fast_iq", b"CUDA-IQ-BIN")]);
    let sha = sha256_hex_bytes(&tar);
    let sums = format!("{sha}  {larch}\n");
    io.put(&format!("{BASE}/{TAG}/SHA256SUMS.txt"), sums.into_bytes());
    io.put(&format!("{BASE}/{TAG}/{larch}"), tar);
    io.put(
        &format!("{RAW}/{TAG}/tools/serve.py"),
        b"# official serve.py\n".to_vec(),
    );
    install_q4fast_with(&engines_root, TAG, BASE, RAW, "linux", "x86_64", &io)
        .await
        .expect("linux install stages qwen4_fast_iq");
    let cur = q4fast_current_dir(&engines_root);
    assert_eq!(
        std::fs::read(cur.join("qwen4_fast_iq")).expect("iq binary"),
        b"CUDA-IQ-BIN"
    );
    assert!(
        !cur.join("qwen4_fast_metal").exists(),
        "no Metal binary on Linux"
    );
    let _ = std::fs::remove_dir_all(&engines_root);
}
