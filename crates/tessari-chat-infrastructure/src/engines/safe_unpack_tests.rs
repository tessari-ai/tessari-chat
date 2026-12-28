//! Tests for safe full-tree archive unpacking and bundle root location.

use std::path::PathBuf;

use super::{locate_bundle_root, unpack_full_archive};
use crate::engines::install_test_io::{build_tar_gz, build_zip};

fn temp_dir(tag: &str) -> PathBuf {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!("tessari-unpack-{tag}-{}-{n}", std::process::id()))
}

#[tokio::test]
async fn unpacks_clean_zip_and_locates_single_top_folder_root() {
    let base = temp_dir("zip-clean");
    let dest = base.join("incoming");
    std::fs::create_dir_all(&base).expect("mkdir base");
    let bytes = build_zip(&[
        ("basalt-v9.99.0-test-linux-x64/bin/basalt", b"ELF-BIN"),
        ("basalt-v9.99.0-test-linux-x64/pyproject.toml", b"[project]"),
        ("basalt-v9.99.0-test-linux-x64/LICENSE", b"MIT"),
    ]);
    let archive = base.join("pkg.zip");
    std::fs::write(&archive, &bytes).expect("write zip");
    let out = tokio::task::spawn_blocking(move || unpack_full_archive(&archive, &dest))
        .await
        .expect("join unpack")
        .expect("clean zip must unpack");
    let root = locate_bundle_root(&out, "pyproject.toml").expect("bundle root");
    assert_eq!(
        root,
        out.join("basalt-v9.99.0-test-linux-x64"),
        "locates nested top folder"
    );
    assert_eq!(
        std::fs::read(root.join("bin/basalt")).expect("read binary"),
        b"ELF-BIN"
    );
    let _ = std::fs::remove_dir_all(&base);
}

#[tokio::test]
async fn rejects_zip_slip_traversal_and_symlink_entries() {
    let base = temp_dir("zip-slip");
    std::fs::create_dir_all(&base).expect("mkdir base");
    let slip = build_zip(&[("../escaped.txt", b"pwned")]);
    let slip_path = base.join("slip.zip");
    std::fs::write(&slip_path, &slip).expect("write slip");
    let slip_dest = base.join("slip-in");
    let slip_copy = slip_dest.clone();
    let err = tokio::task::spawn_blocking(move || unpack_full_archive(&slip_path, &slip_copy))
        .await
        .expect("join")
        .expect_err("zip-slip must be refused");
    assert!(
        err.contains("escape") || err.contains("unsafe"),
        "specific refusal: {err}"
    );
    assert!(
        !base.join("escaped.txt").exists(),
        "nothing written outside dest"
    );
    assert!(!slip_dest.join("..").join("escaped.txt").exists());

    let mut link_builder = tar::Builder::new(Vec::new());
    let mut hdr = tar::Header::new_gnu();
    hdr.set_entry_type(tar::EntryType::Symlink);
    hdr.set_size(0);
    hdr.set_mode(0o777);
    hdr.set_cksum();
    link_builder
        .append_link(&mut hdr, "bin/evil-link", "/etc/passwd")
        .expect("append symlink");
    let raw = link_builder.into_inner().expect("tar inner");
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    std::io::Write::write_all(&mut gz, &raw).expect("gz write");
    let tgz = gz.finish().expect("gz finish");
    let link_path = base.join("link.tar.gz");
    std::fs::write(&link_path, &tgz).expect("write tgz");
    let link_dest = base.join("link-in");
    let link_copy = link_dest.clone();
    let lerr = tokio::task::spawn_blocking(move || unpack_full_archive(&link_path, &link_copy))
        .await
        .expect("join")
        .expect_err("symlink archive entry must be refused");
    assert!(
        lerr.contains("link") || lerr.contains("symlink"),
        "link refusal: {lerr}"
    );
    assert!(!link_dest.join("bin/evil-link").exists());
    let _ = std::fs::remove_dir_all(&base);
}

#[tokio::test]
async fn unpacks_clean_tar_gz_flat_binary() {
    let base = temp_dir("tar-clean");
    std::fs::create_dir_all(&base).expect("mkdir base");
    let bytes = build_tar_gz(&[("qwen4_fast_metal", b"MACHO-BIN")]);
    let archive = base.join("q.tar.gz");
    std::fs::write(&archive, &bytes).expect("write tgz");
    let dest = base.join("out");
    let out = tokio::task::spawn_blocking(move || unpack_full_archive(&archive, &dest))
        .await
        .expect("join")
        .expect("clean tar unpack");
    let root = locate_bundle_root(&out, "qwen4_fast_metal").expect("flat root");
    assert_eq!(
        std::fs::read(root.join("qwen4_fast_metal")).expect("binary"),
        b"MACHO-BIN"
    );
    let _ = std::fs::remove_dir_all(&base);
}
