//! Basalt install tests: SHA/size from release.json, uv sync, license preservation, refusals.

use std::path::PathBuf;

use crate::engines::install_test_io::{build_tar_gz, FakeInstallIo};
use crate::engines::strata_engine::sha256_hex_bytes;

use super::*;

const TAG: &str = "v9.99.0-test";
const BASE: &str = "https://github.example.test/basalt";

fn temp_dir(label: &str) -> PathBuf {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!("tessari-bi-{label}-{}-{n}", std::process::id()))
}

fn seed_bundle(
    io: &FakeInstallIo,
    archive: &[u8],
    sha_for_manifest: Option<String>,
    size_for_manifest: Option<u64>,
    top: &str,
) {
    let asset_name = format!("basalt-{TAG}-linux-x64.tar.gz");
    let sha = sha_for_manifest.unwrap_or_else(|| sha256_hex_bytes(archive));
    let size = size_for_manifest.unwrap_or_else(|| u64::try_from(archive.len()).unwrap_or(0));
    let rel = format!(
        "{{\"schema\":1,\"tag\":\"{TAG}\",\"assets\":[{{\"name\":\"{asset_name}\",\"platform\":\"linux-x64\",\"size\":{size},\"sha256\":\"{sha}\"}}]}}"
    );
    io.put(&format!("{BASE}/{TAG}/release.json"), rel.into_bytes());
    io.put(&format!("{BASE}/{TAG}/{asset_name}"), archive.to_vec());
    let _ = top;
}

#[tokio::test]
async fn basalt_install_unpacks_licenses_runs_uv_sync_and_publishes_current() {
    let root = temp_dir("ok");
    let io = FakeInstallIo::new();
    let top = format!("basalt-{TAG}-linux-x64");
    let tar = build_tar_gz(&[
        (&format!("{top}/bin/basalt"), b"ELF-BASALT"),
        (&format!("{top}/pyproject.toml"), b"[project]"),
        (&format!("{top}/uv.lock"), b"version = 1"),
        (&format!("{top}/LICENSE"), b"MIT LICENSE TEXT"),
        (&format!("{top}/THIRD_PARTY_LICENSES"), b"THIRD PARTY TEXT"),
    ]);
    seed_bundle(&io, &tar, None, None, &top);
    let uv = PathBuf::from("/fake/uv");
    let out = install_basalt_with(&root, TAG, BASE, "linux", "x86_64", &uv, &io)
        .await
        .expect("basalt install ok");
    assert_eq!(out.version, TAG);
    assert_eq!(installed_basalt_version(&root).as_deref(), Some(TAG));
    let current = basalt_current_dir(&root);
    assert_eq!(
        std::fs::read(current.join("bin/basalt")).expect("basalt bin"),
        b"ELF-BASALT"
    );
    assert_eq!(
        std::fs::read_to_string(current.join("LICENSE")).expect("LICENSE preserved"),
        "MIT LICENSE TEXT"
    );
    assert_eq!(
        std::fs::read_to_string(current.join("THIRD_PARTY_LICENSES"))
            .expect("THIRD_PARTY_LICENSES preserved"),
        "THIRD PARTY TEXT"
    );
    let calls = io.recorded_calls();
    assert!(
        calls.iter().any(|c| c.contains("uv")
            && c.contains("sync")
            && (c.contains("--directory") || c.contains("--project"))),
        "runs uv sync targeted at version dir: {calls:?}"
    );
    assert!(
        calls.iter().any(|c| c.contains("doctor")),
        "runs basalt doctor check after uv sync: {calls:?}"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn basalt_install_refuses_sha_mismatch_and_size_mismatch_before_current_swap() {
    let root = temp_dir("mismatch");
    let io = FakeInstallIo::new();
    let top = format!("basalt-{TAG}-linux-x64");
    let tar = build_tar_gz(&[
        (&format!("{top}/bin/basalt"), b"ELF"),
        (&format!("{top}/pyproject.toml"), b"[project]"),
    ]);
    let wrong_sha = "a".repeat(64);
    seed_bundle(&io, &tar, Some(wrong_sha), None, &top);
    let uv = PathBuf::from("/fake/uv");
    let err = install_basalt_with(&root, TAG, BASE, "linux", "x86_64", &uv, &io)
        .await
        .expect_err("sha mismatch refused");
    assert!(
        err.to_ascii_lowercase().contains("sha-256"),
        "names sha-256: {err}"
    );
    assert_eq!(installed_basalt_version(&root), None);

    let io2 = FakeInstallIo::new();
    seed_bundle(&io2, &tar, None, Some(999), &top);
    let err2 = install_basalt_with(&root, TAG, BASE, "linux", "x86_64", &uv, &io2)
        .await
        .expect_err("size mismatch refused");
    assert!(err2.contains("size"), "names size mismatch: {err2}");
    assert_eq!(installed_basalt_version(&root), None);
    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn basalt_install_refuses_unsupported_macos_platform_and_missing_release_json() {
    let root = temp_dir("macos");
    let io = FakeInstallIo::new();
    let uv = PathBuf::from("/fake/uv");
    let err = install_basalt_with(&root, TAG, BASE, "macos", "aarch64", &uv, &io)
        .await
        .expect_err("macos install must be refused");
    assert!(
        err.contains("Windows") || err.contains("macOS") || err.contains("not supported"),
        "clear platform refusal: {err}"
    );
    let err_linux_missing = install_basalt_with(&root, TAG, BASE, "linux", "x86_64", &uv, &io)
        .await
        .expect_err("missing release.json refused");
    assert!(
        err_linux_missing.contains("release.json") || err_linux_missing.contains("404"),
        "names release.json fetch failure: {err_linux_missing}"
    );
    let _ = std::fs::remove_dir_all(&root);
}
